enum StructureTensorSource
{
    Gray = 0,
    Green = 1,
    GreenFull = 2
};
uniform StructureTensorSource structure_tensor_source;
uniform bool is_isotropic;
enum GreenStrengthFloor
{
    Off = 0,
    PairDifference = 1,
    StdDev = 2
};
uniform GreenStrengthFloor green_strength_floor;
uniform bool noise_correction;
uniform float2 noise_offset_uv;
uniform float2 noise_scale_uv;
uniform float4 precision_parameters1;
uniform float4 precision_parameters2;

float3 rotateStructTensor(float3 T)
{
    // In image coordinates (+y down), the NE and SE axes are
    // (1, -1)/sqrt(2) and (1, 1)/sqrt(2), respectively.
    // Apply R * T * transpose(R) and return (Txx, Tyy, Txy).
    float trace = T.x + T.y;
    return float3(0.5 * trace + T.z, 0.5 * trace - T.z, 0.5 * (T.y - T.x));
}

void analyzeStructTensor(float3 tensor, float var_noise, float green_signal, out float2 e1, out float2 e2,
                         out float strength, out float coherence)
{
    float txx = tensor.x;
    float tyy = tensor.y;
    float txy = tensor.z;
    float trace = txx + tyy;
    float delta = txx - tyy;
    float gap = length(float2(delta, 2.0 * txy));
    // Clip for numerical inaccuracies. Theoretically >= 0
    float l1 = max(0.0, 0.5 * (trace + gap));
    float l2 = max(0.0, 0.5 * (trace - gap));

    // Pick the form that avoids subtracting nearly equal terms.
    if (gap > 0.0)
    {
        float2 direction = delta >= 0.0 ? float2(gap + delta, 2.0 * tensor.z) : float2(2.0 * txy, gap - delta);
        e1 = normalize(direction);
    }
    else
    {
        e1 = float2(1.0, 0.0);
    }
    e2 = float2(-e1.y, e1.x);

    float s1 = sqrt(l1);
    float s2 = sqrt(l2);

    coherence = (s1 - s2) / (s1 + s2 + 1e-6);
    // Wiener shrinkeage for strength only
    if (noise_correction && l1 > 0.0)
        l1 *= l1 / (l1 + var_noise);
    strength = max(sqrt(l1), green_signal);
}

float3 buildPrecisionMatrix(float strength, float coherence, float2 e1, float2 e2)
{
    float inv_sigma_shrink = precision_parameters1.x;
    float inv_sigma_stretch = precision_parameters1.y;
    float inv_sigma_base = precision_parameters1.w;
    float inv_sigma_blurr = precision_parameters2.x;

    float gradient_clip = precision_parameters1.z;
    float gradient_transition = precision_parameters2.y;

    float t_blurr = clamp(1. - gradient_transition * (strength - gradient_clip), 0., 1.);

    float tshrink = min(coherence, 5. * strength);
    float s1 = lerp(inv_sigma_base, inv_sigma_shrink, tshrink);
    float s2 = lerp(inv_sigma_base, inv_sigma_stretch, coherence);

    float k1 = lerp(s1, inv_sigma_blurr, t_blurr);
    float k2 = lerp(s2, inv_sigma_blurr, coherence);

    // Pack k1² * e1 * transpose(e1) + k2² * e2 * transpose(e2) as (xx, yy, xy).
    float3 outer1 = float3(e1.x * e1.x, e1.y * e1.y, e1.x * e1.y);
    float3 outer2 = float3(e2.x * e2.x, e2.y * e2.y, e2.x * e2.y);
    return (k1 * k1) * outer1 + (k2 * k2) * outer2;
}

// Pack (Txx, Tyy, Txy, noise coefficient). Multiply w by single-green variance.
float4 computeStructureTensor(float luma[3][3])
{
    float tnene = 0.;
    float tsese = 0.;
    float tnese = 0.;
    for (int y = 0; y <= 1; ++y)
    {
        for (int x = 0; x <= 1; ++x)
        {
            float gne = luma[y][x + 1] - luma[y + 1][x];
            float gse = luma[y + 1][x + 1] - luma[y][x];
            tnene += gne * gne;
            tsese += gse * gse;
            tnese += gse * gne;
        }
    }
    // 4 gradients spots
    float3 tensor = rotateStructTensor(float3(tnene, tsese, tnese) / 4.0);
    // quad luma has variance roughly
    // Var[g]/4. Differencing two lumas gives the gray noise coefficient 2/4.
    return float4(tensor, 0.5);
}

float3 diagonalTensor(float ne, float se)
{
    return float3(ne * ne, se * se, ne * se);
}

float4 computeStructureTensor(float green1[3][3], float green2[3][3])
{
    float3 tensor = 0.0;
    for (int y = 0; y < 2; ++y)
    {
        for (int x = 0; x < 2; ++x)
        {
            float g00 = green1[y][x], g01 = green1[y][x + 1];
            float g10 = green2[y][x], g11 = green2[y][x + 1];
            float g20 = green1[y + 1][x], g21 = green1[y + 1][x + 1];
            float g30 = green2[y + 1][x], g31 = green2[y + 1][x + 1];

            if (structure_tensor_source == StructureTensorSource::GreenFull)
            {
                tensor += diagonalTensor(0.5 * ((g00 - g10) + (g11 - g20)), 0.5 * ((g11 - g00) + (g20 - g10)));
                tensor += diagonalTensor(0.5 * ((g21 - g31) + (g11 - g20)), 0.5 * ((g21 - g11) + (g31 - g20)));
            }
            tensor += diagonalTensor(0.5 * (g01 - g20), 0.5 * (g21 - g00));
            tensor += diagonalTensor(0.5 * (g11 - g30), 0.5 * (g31 - g10));
        }
    }
    // Greenfull normalisation: 4 times 4 gradients = 16 gradient spots.
    // Green normalisation: 4 times 2 gradient = 8 gradient spots
    // A green-sit 0.75e
    // derivative uses two samples with weights +/-1/2, giving Var[g]/2.
    // GreenFull adds eight red/blue sites. Their four weights of magnitude
    // 1/2 give Var[g], so the mean coefficient is (8 * 0.5 + 8 * 1) / 16 = 12/16 = 0.75.
    if (structure_tensor_source == StructureTensorSource::GreenFull)
        return float4(rotateStructTensor(tensor / 16.0), 0.75);
    return float4(rotateStructTensor(tensor / 8.0), 0.5);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computePrecisionMatrices(uint3 tid: SV_DispatchThreadID, Texture2D<float> sourceRaw, Texture2D<float4> noise_lut,
                              SamplerState noiseSampler, RWTexture2D<float4> out)
{
    uint width, height;
    out.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    int2 outTexel = int2(tid.xy);
    if (is_isotropic)
    {
        float invSigma = precision_parameters1.w;
        float precision = invSigma * invSigma;
        out[outTexel] = float4(precision, precision, 0.0, 0.0);
        return;
    }

    float luma[3][3];
    float green1[3][3], green2[3][3];
    float meanLuma = 0.0;
    float green_diff = 0.0;
    float m0_green = 0.0;
    float m1_green = 0.0;

    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 quad = clamp(outTexel + int2(x, y), int2(0, 0), int2(width - 1, height - 1));
            float r = sourceRaw.Load(int3(2 * quad.x, 2 * quad.y, 0));
            float g1 = sourceRaw.Load(int3(2 * quad.x + 1, 2 * quad.y, 0));
            float g2 = sourceRaw.Load(int3(2 * quad.x, 2 * quad.y + 1, 0));
            float b = sourceRaw.Load(int3(2 * quad.x + 1, 2 * quad.y + 1, 0));

            float4 rggb = float4(r, g1, g2, b);
            rggb = sqrt(max(0., rggb));
            green1[y + 1][x + 1] = rggb.y;
            green2[y + 1][x + 1] = rggb.z;
            luma[y + 1][x + 1] = 0.25 * (rggb.x + rggb.y + rggb.z + rggb.w);
            float weight = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0) / 16.0;
            meanLuma += weight * luma[y + 1][x + 1];
            green_diff += abs(rggb.y - rggb.z) * weight;
            m0_green += rggb.y + rggb.z;
            m1_green += rggb.y * rggb.y + rggb.z * rggb.z;
        }
    }
    m0_green /= 18;
    m1_green /= 18;
    float green_var = m1_green - m0_green * m0_green;

    float4 structTensor;
    if (structure_tensor_source != StructureTensorSource::Gray)
        structTensor = computeStructureTensor(green1, green2);
    else
        structTensor = computeStructureTensor(luma);
    float strength, coherence;
    float2 e1, e2;
    float tensor_noise_variance = 0.0;
    if (noise_correction)
    {
        float2 noiseUV = (float2(meanLuma, 1.0) - noise_offset_uv) * noise_scale_uv;
        float4 noiseParam = noise_lut.SampleLevel(noiseSampler, noiseUV, 0.0);
        if (green_diff > 0.0)
            green_diff *= green_diff / (green_diff + noiseParam.x);
        float2 greenUV = (float2(m0_green, 2.0) - noise_offset_uv) * noise_scale_uv;
        // The LUT models the average of two greens. Recover single-green variance.
        float greenNoiseMSE = 2.0 * noise_lut.SampleLevel(noiseSampler, greenUV, 0.0).y;
        // tensor.w is by construction the right factor
        tensor_noise_variance = structTensor.w * greenNoiseMSE;
        green_var = max(green_var, greenNoiseMSE);
    }
    float green_std = sqrt(max(0.0, green_var));
    float green_signal = 0.0;
    switch (green_strength_floor)
    {
    case GreenStrengthFloor::Off:
        break;
    case GreenStrengthFloor::PairDifference:
        green_signal = green_diff;
        break;
    case GreenStrengthFloor::StdDev:
        green_signal = green_std;
        break;
    }
    analyzeStructTensor(structTensor.xyz, tensor_noise_variance, green_signal, e1, e2, strength, coherence);
    float3 precisionMatrix = buildPrecisionMatrix(strength, coherence, e1, e2);
    out[outTexel] = float4(precisionMatrix, 0.0);
}
