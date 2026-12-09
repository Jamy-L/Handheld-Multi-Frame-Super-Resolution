#include "local_stats_warp_filter.slang"

uniform float2 noise_offset_uv;
uniform float2 noise_scale_uv;
uniform float green_variance_threshold;

[shader("compute")]
[numthreads(8, 8, 1)]
void computeGuide(uint3 tid: SV_DispatchThreadID, Texture2D<float> sourceRaw, Texture2D<float4> noise_lut,
                  SamplerState noiseSampler, RWTexture2D<float4> out, uniform bool is_reference)
{
    uint width, height;
    out.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    int2 maxTexel = int2(width - 1, height - 1);
    int2 outTexel = int2(tid.xy);
    float3 avg_rgb = 0.;
    float3 m0_rgb = float3(0.);
    float3 m1_rgb = float3(0.);
    float m0_green = 0.0;
    float m1_green = 0.0;
    float center_green = 0.0;

    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 quad = clamp(outTexel + int2(x, y), int2(0, 0), maxTexel);
            float r = sourceRaw.Load(int3(2 * quad.x, 2 * quad.y, 0));
            float g1 = sourceRaw.Load(int3(2 * quad.x + 1, 2 * quad.y, 0));
            float g2 = sourceRaw.Load(int3(2 * quad.x, 2 * quad.y + 1, 0));
            float b = sourceRaw.Load(int3(2 * quad.x + 1, 2 * quad.y + 1, 0));

            float4 rggb = float4(r, g1, g2, b);
            rggb = sqrt(max(0., rggb));
            float3 rgb = float3(rggb.x, 0.5 * (rggb.y + rggb.z), rggb.w);
            m0_rgb += rgb;
            m1_rgb += rgb * rgb;
            m0_green += rggb.y + rggb.z;
            m1_green += rggb.y * rggb.y + rggb.z * rggb.z;
            float wx = x == 0. ? .5 : .25;
            float wy = y == 0. ? .5 : .25;
            float w = wx * wy;
            avg_rgb += rgb * w;
            if (x == 0 && y == 0)
            {
                center_green = rgb.y;
            }
        }
    }
    m0_rgb /= 9.;
    m1_rgb /= 9.;
    float3 rgb_var = m1_rgb - m0_rgb * m0_rgb;

    m0_green /= 18;
    m1_green /= 18;
    float green_var = max(0.0, m1_green - m0_green * m0_green);

    float avg_luma = 0.25 * (avg_rgb.r + avg_rgb.b) + 0.5 * avg_rgb.g;
    float2 noiseUV = (float2(avg_luma, 0.) - noise_offset_uv) * noise_scale_uv;
    // The LUT models two averaged greens. Recover single-green variance.
    float green_var_noise = 2.0 * noise_lut.SampleLevel(noiseSampler, noiseUV, 0.0).y;
    float3 reference_color;
    float guide_var;
    bool use_green = green_var >= green_variance_threshold * green_var_noise;
    if (use_green)
    {
        reference_color = float3(avg_rgb.x, center_green, avg_rgb.z);
        guide_var = max(rgb_var.y, green_var);
    }
    else
    {
        reference_color = avg_rgb;
        guide_var = (rgb_var.x + rgb_var.y + rgb_var.z) / 3.;
    }

    guide_var = max(0.0, guide_var);
    // Do not save the sign flag for non-ref. It simplfies the warp. Only the ref flag is used
    if (is_reference && use_green)
        guide_var = -guide_var;
    out[outTexel] = float4(reference_color, guide_var);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void blurLocalStats(uint3 tid: SV_DispatchThreadID, Texture2D<float4> stats, RWTexture2D<float4> out,
                    uniform LocalStatsWarpFilter local_stats_warp_filter)
{
    uint width, height;
    out.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    int2 texel = int2(tid.xy);
    float4 center = stats.Load(int3(texel, 0));
    if (local_stats_warp_filter == LocalStatsWarpFilter.Bilinear)
    {
        out[texel] = center;
        return;
    }

    // At zero flow, both filters reduce to separable, symmetric three-tap kernels.
    float side_weight = local_stats_warp_filter == LocalStatsWarpFilter.Bezier ? 1.0 / 6.0 : 1.0 / 8.0;
    float center_weight = 1.0 - 2.0 * side_weight;
    int2 max_texel = int2(width - 1, height - 1);
    float4 filtered = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        float wy = y == 0 ? center_weight : side_weight;
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            float wx = x == 0 ? center_weight : side_weight;
            int2 neighbor = clamp(texel + int2(x, y), int2(0, 0), max_texel);
            float4 tap = (x == 0 && y == 0) ? center : stats.Load(int3(neighbor, 0));
            tap.w = abs(tap.w); // Interpolate the var, discard the flag carried by the sign.
            filtered += tap * (wx * wy);
        }
    }

    // Read the center texel's sign bit so negative zero keeps the flag.
    bool use_green = asint(center.w) < 0;
    filtered.w = use_green ? -filtered.w : filtered.w;
    out[texel] = filtered;
}
