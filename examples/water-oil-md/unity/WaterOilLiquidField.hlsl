#ifndef WATER_OIL_LIQUID_FIELD
#define WATER_OIL_LIQUID_FIELD

Texture2D<float4> _DensityField;
static const float3 HalfBox = float3(4.4, 6.0, 2.8);
static const int3 FieldSize = int3(12, 16, 8);
static const float3 WaterColor = float3(0.037, 0.38, 0.83);
static const float3 OilColor = float3(0.92, 0.46, 0.043);

float2 FieldTexel(int3 p)
{
    int index = p.x + FieldSize.x * (p.y + FieldSize.y * p.z);
    return _DensityField.Load(int3(index, 0, 0)).xy;
}

float2 LiquidDensity(float3 position)
{
    float3 coordinate = saturate(0.5 + 0.5 * position / HalfBox) * (FieldSize - 1);
    int3 lo = int3(coordinate);
    int3 hi = min(lo + 1, FieldSize - 1);
    float3 f = coordinate - lo;

    float2 front0 = lerp(FieldTexel(lo), FieldTexel(int3(hi.x, lo.yz)), f.x);
    float2 front1 = lerp(FieldTexel(int3(lo.x, hi.y, lo.z)), FieldTexel(int3(hi.xy, lo.z)), f.x);
    float2 back0 = lerp(FieldTexel(int3(lo.xy, hi.z)), FieldTexel(int3(hi.x, lo.y, hi.z)), f.x);
    float2 back1 = lerp(FieldTexel(int3(lo.x, hi.yz)), FieldTexel(hi), f.x);
    return lerp(lerp(front0, front1, f.y), lerp(back0, back1, f.y), f.z);
}

float4 TraceLiquid(float3 origin, float3 direction)
{
    float3 reciprocal = (2.0 * step(0.0, direction) - 1.0) / max(abs(direction), 0.00001);
    float3 a = (-HalfBox - origin) * reciprocal;
    float3 b = ( HalfBox - origin) * reciprocal;
    float3 nearPlane = min(a, b);
    float3 farPlane = max(a, b);
    float entry = max(0.0, max(nearPlane.x, max(nearPlane.y, nearPlane.z)));
    float exit = min(farPlane.x, min(farPlane.y, farPlane.z));
    if (exit <= entry)
        return 0.0;

    // Spatial interpolation yields smooth boundaries even when the atlas
    // is refreshed at a lower cadence than the particle simulation.
    const int samples = 24;
    float stride = (exit - entry) / samples;
    float4 color = 0.0;
    float previous = 0.0;
    for (int i = 0; i < samples; ++i)
    {
        float3 position = origin + (entry + (i + 0.5) * stride) * direction;
        float2 density = LiquidDensity(position);
        float total = density.x + density.y;
        float opacity = 1.0 - exp(-1.6 * smoothstep(0.24, 0.84, total) * stride);
        float oilShare = density.y / max(total, 0.00001);
        float3 tint = lerp(WaterColor, OilColor, smoothstep(0.25, 0.75, oilShare));
        float edge = saturate((total - previous) * 0.65);
        tint = lerp(tint, float3(0.80, 0.91, 1.0), (0.20 + 0.16 * oilShare) * edge);
        color.rgb += (1.0 - color.a) * opacity * tint;
        color.a += (1.0 - color.a) * opacity;
        previous = total;
        if (color.a > 0.996)
            break;
    }
    return color;
}

#endif
