// Shows the decoded image of the sd-vae library: assign
// binding.GetSampleTexture() to _Sample. The texture is the public sample
// buffer as RGBA32 float texels of four words each, row-major in the
// texture's width; the buffer is the NCHW image 1 x 3 x _Side x _Side in
// [-1, 1], which this shader maps to (x + 1) / 2 as diffusers does.
Shader "UdonCL/SD VAE Image"
{
    Properties
    {
        _Sample ("Sample buffer texture", 2D) = "black" {}
        _Side ("Image side", Int) = 512
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" }
        Pass
        {
            CGPROGRAM
            #pragma target 5.0
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            Texture2D<float4> _Sample;
            float4 _Sample_TexelSize;
            int _Side;
            struct Attributes { float4 vertex : POSITION; float2 uv : TEXCOORD0; };
            struct Varyings { float4 position : SV_POSITION; float2 uv : TEXCOORD0; };
            Varyings vert(Attributes v)
            {
                Varyings o;
                o.position = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                return o;
            }
            // Word `word` of the buffer: lane word % 4 of texel word / 4.
            float Word(uint word)
            {
                uint width = (uint)_Sample_TexelSize.z;
                uint texel = word >> 2u;
                float4 value = _Sample.Load(int3(texel % width, texel / width, 0));
                uint lane = word & 3u;
                return lane == 0u ? value.x : lane == 1u ? value.y : lane == 2u ? value.z : value.w;
            }
            float4 frag(Varyings input) : SV_Target
            {
                uint side = (uint)_Side;
                uint x = min((uint)(input.uv.x * side), side - 1u);
                // Image row 0 is the top of the picture.
                uint y = min((uint)((1.0 - input.uv.y) * side), side - 1u);
                uint plane = side * side;
                uint pixel = y * side + x;
                float3 color = float3(Word(pixel), Word(plane + pixel), Word(2u * plane + pixel));
                return float4(saturate((color + 1.0) * 0.5), 1.0);
            }
            ENDCG
        }
    }
}
