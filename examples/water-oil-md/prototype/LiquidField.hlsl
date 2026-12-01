#ifndef WATER_OIL_PROBE_LIQUID_FIELD
#define WATER_OIL_PROBE_LIQUID_FIELD

Texture2D<float4> _Particles;
static const float3 ProbeHalfSize = float3(2.2, 3.0, 1.4);
static const float3 ProbeWaterColor = float3(0.05, 0.45, 0.86);
static const float3 ProbeOilColor = float3(0.88, 0.46, 0.06);

float2 ProbeDensity(float3 position)
{
    float2 density = 0.0;
    for (int i = 0; i < 16; ++i)
    {
        float4 particle = _Particles.Load(int3(i, 0, 0));
        float3 offset = position - particle.xyz;
        float weight = saturate(1.0 - dot(offset, offset) / 1.75);
        density += weight * weight * float2(1.0 - particle.w, particle.w);
    }
    return density;
}

float4 ProbeLiquid(float3 origin, float3 direction)
{
    // Intersect the proxy box regardless of the camera's eye position.
    float3 signRay = step(0.0, direction) * 2.0 - 1.0;
    float3 reciprocal = signRay / max(abs(direction), 0.00001);
    float3 endA = (-ProbeHalfSize - origin) * reciprocal;
    float3 endB = (ProbeHalfSize - origin) * reciprocal;
    float3 nearPlane = min(endA, endB);
    float3 farPlane = max(endA, endB);
    float entry = max(0.0, max(nearPlane.x, max(nearPlane.y, nearPlane.z)));
    float exit = min(farPlane.x, min(farPlane.y, farPlane.z));
    if (exit <= entry)
        return 0.0;

    const int sampleCount = 24;
    float stride = (exit - entry) / sampleCount;
    float4 result = 0.0;
    for (int i = 0; i < sampleCount; ++i)
    {
        float3 position = origin + direction * (entry + (i + 0.5) * stride);
        float2 density = ProbeDensity(position);
        float total = density.x + density.y;
        float opacity = 1.0 - exp(-2.4 * smoothstep(0.16, 0.65, total) * stride);
        float oil = density.y / max(total, 0.00001);
        float3 color = lerp(ProbeWaterColor, ProbeOilColor, oil);
        result.rgb += (1.0 - result.a) * opacity * color;
        result.a += (1.0 - result.a) * opacity;
    }
    return result;
}

#endif
