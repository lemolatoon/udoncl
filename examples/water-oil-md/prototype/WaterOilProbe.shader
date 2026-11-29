Shader "UdonCL/Water Oil Android Probe"
{
    Properties
    {
        _Particles ("Particles", 2D) = "black" {}
    }
    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Pass
        {
            Cull Front
            ZWrite Off
            Blend One OneMinusSrcAlpha

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "LiquidField.hlsl"

            struct Attributes
            {
                float4 vertex : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Interpolants
            {
                float4 position : SV_POSITION;
                float3 objectPosition : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Interpolants vert(Attributes input)
            {
                Interpolants output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_OUTPUT(Interpolants, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.position = UnityObjectToClipPos(input.vertex);
                output.objectPosition = input.vertex.xyz;
                return output;
            }

            float4 frag(Interpolants input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                float3 camera = mul(unity_WorldToObject, float4(_WorldSpaceCameraPos, 1.0)).xyz;
                float3 scale = 2.0 * ProbeHalfSize;
                float3 origin = camera * scale;
                float3 direction = normalize((input.objectPosition - camera) * scale);
                return ProbeLiquid(origin, direction);
            }
            ENDHLSL
        }
    }
}
