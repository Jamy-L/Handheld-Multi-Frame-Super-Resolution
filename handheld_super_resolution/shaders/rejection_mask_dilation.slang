float dilatedWeight(int2 pixel, uint2 outputSize, Texture2D<float> source, bool softDilation)
{
    uint width, height;
    source.GetDimensions(width, height);
    int2 lastPixel = int2(width, height) - 1;
    int2 center = 2 * pixel; // Compute dilation at even positions only.
    if (softDilation)
    {
        float rejection = 0.0;
        for (int y = -2; y <= 2; ++y)
        {
            for (int x = -2; x <= 2; ++x)
            {
                int2 tap = clamp(center + int2(x, y), int2(0, 0), lastPixel);
                rejection += 1.0 - source.Load(int3(tap, 0));
            }
        }
        return saturate(1.0 - (rejection - 0.2) * 0.5);
    }

    float minimum = source.Load(int3(center, 0));
    for (int y = -2; y <= 2; ++y)
    {
        for (int x = -2; x <= 2; ++x)
        {
            int2 tap = clamp(center + int2(x, y), int2(0, 0), lastPixel);
            minimum = min(minimum, source.Load(int3(tap, 0)));
        }
    }
    return minimum;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void dilateRejectionMask(uint3 tid: SV_DispatchThreadID, Texture2D<float> source, RWTexture2D<float> out,
                         uniform bool softDilation)
{
    uint width, height;
    out.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    int2 pixel = int2(tid.xy);
    out[pixel] = dilatedWeight(pixel, uint2(width, height), source, softDilation);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void dilateRejectionMaskAndAccumulate(uint3 tid: SV_DispatchThreadID, Texture2D<float> source, RWTexture2D<float> out,
                                      RWTexture2D<float> accumulated_rejection, uniform bool softDilation)
{
    uint width, height;
    out.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    int2 pixel = int2(tid.xy);
    float weight = dilatedWeight(pixel, uint2(width, height), source, softDilation);
    out[pixel] = weight;
    accumulated_rejection[pixel] += weight;
}
