// Draws the 4096 molecules of the water MD example (examples/water-md) as
// camera-facing discs, straight from the Device buffers of its binding:
// _Particles is GetParticlesTexture() (state A, 8 float words per molecule:
// x, y, z, 0, vx, vy, vz, 0 in angstrom and angstrom/fs) and _Order is
// GetOrderTexture() (4 float words per molecule: q, n, 0, 0 of the last
// measurement). Both are word-packed rgba32_float textures: texel t holds
// words 4 t .. 4 t + 3 and lies at (t % width, t / width).
//
// The mesh is 4096 quads of 4 vertices whose positions are ignored: vertex
// v draws corner v % 4 of molecule v / 4 (WaterMd builds it). The box
// [0, 108] x [0, 112] x [0, 72] angstrom maps to object space by
// _AngstromScale (metres per angstrom).
Shader "UdonCL/Samples/Water MD Particles"
{
    Properties
    {
        [NoScaleOffset] _Particles ("Particles (GetParticlesTexture)", 2D) = "black" {}
        [NoScaleOffset] _Order ("Order (GetOrderTexture)", 2D) = "black" {}
        _ParticlesWidth ("Particles texture width", Float) = 2048
        _OrderWidth ("Order texture width", Float) = 2048
        _OrderValid ("Order measured (0 or 1)", Float) = 0
        _AngstromScale ("Metres per angstrom", Float) = 0.01
        _Radius ("Molecule radius (angstrom)", Float) = 1.3
        _IceColor ("Ice (q >= 0.85)", Color) = (0.85, 0.95, 1.0, 1)
        _LiquidColor ("Liquid (q <= 0.7)", Color) = (0.05, 0.3, 0.9, 1)
        _UnmeasuredColor ("Before the first measurement", Color) = (0.6, 0.8, 0.95, 1)
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Cull Off
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            Texture2D<float4> _Particles;
            Texture2D<float4> _Order;
            float _ParticlesWidth;
            float _OrderWidth;
            float _OrderValid;
            float _AngstromScale;
            float _Radius;
            float4 _IceColor;
            float4 _LiquidColor;
            float4 _UnmeasuredColor;

            struct appdata
            {
                uint vertex : SV_VertexID;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 position : SV_POSITION;
                float2 corner : TEXCOORD0;
                float3 color : TEXCOORD1;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            float4 Texel(Texture2D<float4> words, uint width, uint texel)
            {
                return words.Load(int3(texel % width, texel / width, 0));
            }

            v2f vert(appdata input)
            {
                v2f output;
                // Single-pass instanced stereo selects the eye's matrices.
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                uint molecule = input.vertex >> 2;
                uint corner = input.vertex & 3u;
                float3 position =
                    Texel(_Particles, (uint)_ParticlesWidth, 2u * molecule).xyz * _AngstromScale;
                float2 offset = float2(
                    corner == 1u || corner == 2u ? 1.0 : -1.0,
                    corner >= 2u ? 1.0 : -1.0
                );
                // The disc keeps its size in world units under the object's scale.
                float scale = length(unity_ObjectToWorld._m00_m10_m20);
                float radius = _Radius * _AngstromScale * scale;
                float3 view = UnityObjectToViewPos(position) + float3(offset * radius, 0.0);

                output.position = mul(UNITY_MATRIX_P, float4(view, 1.0));
                output.corner = offset;
                float q = Texel(_Order, (uint)_OrderWidth, molecule).x;
                // q below 0.8 counts as liquid (water_md.h); the colour
                // turns from blue to white across it.
                float ice = smoothstep(0.7, 0.85, q);
                float3 measured = lerp(_LiquidColor.rgb, _IceColor.rgb, ice);
                output.color = _OrderValid > 0.5 ? measured : _UnmeasuredColor.rgb;
                return output;
            }

            float4 frag(v2f input) : SV_Target
            {
                float r2 = dot(input.corner, input.corner);
                if (r2 > 1.0)
                    discard;
                // A sphere lit from the camera.
                float shade = 0.45 + 0.55 * sqrt(1.0 - r2);
                return float4(input.color * shade, 1.0);
            }
            ENDCG
        }
    }
}
