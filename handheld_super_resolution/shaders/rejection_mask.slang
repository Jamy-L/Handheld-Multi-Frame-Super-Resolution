#include "local_stats_warp_filter.slang"

uniform float2 noise_offset_uv;
uniform float2 noise_scale_uv;
uniform float4 rejection_params;
uniform float R_boost;
uniform float unblocker_motion_threshold;

[shader("compute")]
[numthreads(8, 8, 1)]
void computeRejectionCoeff(uint3 tid: SV_DispatchThreadID, Texture2D<float4> sourceLocalStats,
                           Texture2D<float4> localStats, SamplerState linearSampler, Texture2D<float4> flow,
                           SamplerState flowSampler, uniform float2 flow_scale_uv, uniform float2 flow_offset_uv,
                           Texture2D<float4> noise_lut, SamplerState noiseSampler, RWTexture2D<float> out,
                           Texture2D<float> unblocker_texture, SamplerState unblocker_sampler,
                           uniform float2 unblocker_offset_uv, uniform float2 unblocker_scale_uv,
                           uniform LocalStatsWarpFilter local_stats_warp_filter)
{
    uint width, height;
    out.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    int2 outTexel = int2(tid.xy);
    float2 texel_size = 1.0 / float2(width, height);
    float2 uv = (outTexel + 0.5) * texel_size;
    float2 uv_flow = (uv - flow_offset_uv) * flow_scale_uv;
    float3 local_flow = flow.SampleLevel(flowSampler, uv_flow, 0.0).xyz; // z is local flow magnitude
    float2 uv_mov = uv + local_flow.xy;

    // refStats is pre-filtered.
    float4 refStats = sourceLocalStats.Load(int3(outTexel, 0));
    bool is_green = asint(refStats.w) < 0;
    refStats.w = abs(refStats.w);

    float4 movStats = warpLocalStats(uv_mov, texel_size, localStats, linearSampler, local_stats_warp_filter);

    float ref_luma;
    if (is_green)
    {
        ref_luma = refStats.y; // green
    }
    else
    {
        ref_luma = (refStats.x + refStats.y + refStats.z) * (1. / 3.);
    }
    float2 noiseUV = (float2(ref_luma, 0.0) - noise_offset_uv) * noise_scale_uv;
    float3 noise_var = noise_lut.SampleLevel(noiseSampler, noiseUV, 0.0).xyz;

    // Correct the noise variance to account for the [1 2 1] filter (used when averaging the guide rgb)
    // As well as the local stat warp. Techincally, the warp-induced noise variance loss depends on the exact filter
    // coeffs, And therefore the flow. Here we simplify and take a "worst case scenario" of a half pixel warping (ie
    // warp exactly between 4 pixels). That is: the blurriest possible. Note that the Ref is prefiltered by applying
    // these filters centered on each pixel: this correction is therefore an approximation.
    float k_variance;
    switch (local_stats_warp_filter)
    {
    case LocalStatsWarpFilter.Bezier: {
        k_variance = is_green ? 0.211665 : 0.0898866;
        break;
    }
    case LocalStatsWarpFilter.Biquadratic: {
        k_variance = is_green ? 0.25 : 0.0976597;
        break;
    }
    case LocalStatsWarpFilter.Bilinear:
    default:
        k_variance = is_green ? 0.25 : 0.0976597;
    }

    noise_var *= k_variance;
    refStats.w *= k_variance;
    movStats.w *= k_variance;

    float local_var = min(refStats.w, movStats.w);
    float noise_floor = is_green ? noise_var.y : (noise_var.x + noise_var.y + noise_var.z) * (1. / 3.);

    noise_var *= 2; // Difference of two noise realisations
    local_var *= 2;
    float3 color_distances = refStats.xyz - movStats.xyz;
    color_distances *= color_distances;
    color_distances = max(color_distances - noise_var, float3(0.));
    color_distances /= max(max(float3(local_var), noise_var), float3(1e-30));

    float color_distance =
        is_green ? color_distances.y * rejection_params.y
                 : rejection_params.x * (color_distances.x + color_distances.y + color_distances.z) * (1. / 3.);

    // Boost rejection for large motion, in textured areas
    if (local_flow.z > rejection_params.z && refStats.w > rejection_params.w * noise_floor)
    {
        color_distance *= R_boost;
    }

    float weight = exp2(min(-color_distance, 0.));

    float unblocker = 0.0;
    float2 uv_unblocker = (uv - unblocker_offset_uv) * unblocker_scale_uv;
    if (local_flow.z >= unblocker_motion_threshold)
        unblocker = unblocker_texture.SampleLevel(unblocker_sampler, uv_unblocker, 0.0);
    out[outTexel] = min(1.0 - unblocker, weight);
}
