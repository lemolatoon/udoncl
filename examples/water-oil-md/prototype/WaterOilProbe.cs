using Lemolatoon.Udoncl.Generated;
using UdonSharp;
using UnityEngine;

[UdonBehaviourSyncMode(BehaviourSyncMode.None)]
public class WaterOilProbe : UdonSharpBehaviour
{
    [SerializeField]
    private UdonclWaterOilProbeBinding binding;

    [SerializeField]
    private Material liquidMaterial;

    [SerializeField]
    private Renderer liquidRenderer;

    private float[] output = new float[64];

    private void Start()
    {
        liquidRenderer.enabled = false;
        SendCustomEventDelayedFrames(nameof(InitializeProbe), 1);
    }

    public void InitializeProbe()
    {
        int status = binding.TryInitialize(out int result);
        if (status != 0 || result != 0)
        {
            Debug.LogError($"Water/oil probe initialize failed: {status}, {result}");
            return;
        }

        var input = new float[64];
        for (int i = 0; i < 16; i++)
        {
            int layer = i / 4;
            input[4 * i] = (i % 2 == 0 ? -0.56f : 0.56f) + (layer % 2 == 0 ? -0.12f : 0.12f);
            input[4 * i + 1] = -2.4f + layer * 1.1f;
            input[4 * i + 2] = i % 4 < 2 ? -0.54f : 0.54f;
            input[4 * i + 3] = layer < 2 ? 0f : 1f;
        }

        status = binding.TryWriteSource(input);
        if (status != 0)
        {
            Debug.LogError($"Water/oil probe upload failed: {status}");
            return;
        }

        status = binding.StartRunProbe(this, nameof(OnProbeDisplaced));
        if (status != 0)
            Debug.LogError($"Water/oil probe launch failed: {status}");
    }

    public void OnProbeDisplaced()
    {
        int status = binding.GetRunProbeStatus();
        int resultStatus = binding.TryGetRunProbeResult(out int result);
        if (status != 0 || resultStatus != 0 || result != 0)
        {
            Debug.LogError($"Water/oil probe dispatch failed: {status}, {resultStatus}, {result}");
            return;
        }

        status = binding.StartReadParticles(output, this, nameof(OnParticlesRead));
        if (status != 0)
            Debug.LogError($"Water/oil probe read launch failed: {status}");
    }

    public void OnParticlesRead()
    {
        int status = binding.GetLastReadbackStatus();
        if (status != 0)
        {
            Debug.LogError($"Water/oil probe read failed: {status}");
            return;
        }

        for (int i = 0; i < 16; i++)
        {
            int start = i * 4;
            float species = i < 8 ? 0f : 1f;
            if (
                output[start + 3] != species
                || !(Mathf.Abs(output[start]) < 2.2f)
                || !(Mathf.Abs(output[start + 1]) < 3f)
                || !(Mathf.Abs(output[start + 2]) < 1.4f)
            )
            {
                Debug.LogError($"Water/oil probe returned invalid particle {i}");
                return;
            }
        }

        if (
            Mathf.Abs(output[0] - (-0.6798143f)) > 0.00001f
            || Mathf.Abs(output[1] - (-2.4001024f)) > 0.00001f
            || Mathf.Abs(output[2] - (-0.5403644f)) > 0.00001f
        )
        {
            Debug.LogError($"Water/oil probe displacement mismatch: {output[1]}");
            return;
        }

        liquidMaterial.SetTexture("_Particles", binding.GetParticlesTexture());
        liquidRenderer.enabled = true;
        Debug.Log("Water/oil probe completed upload, dispatch, and readback.");
    }
}
