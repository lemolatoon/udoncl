# Water and oil Android compatibility probe

This isolated graphics probe uploads 16 particles and applies a single
Lennard–Jones displacement with two species. It reads the output back and
uses that same output texture to draw separate water and oil density fields.
The probe uses a one-row texture and normal floating-point particle values.

## Build the UdonCL artifact

Build UdonCL first. From the repository root, run:

```powershell
cmake -S examples/water-oil-md/prototype -B build/water-oil-md-probe -G Ninja -DUdonCL_DIR="$PWD/cmake"
cmake --build build/water-oil-md-probe --target water-oil-md-android-probe
```

The import directory is
`build/water-oil-md-probe/udoncl/water-oil-md-android-probe/artifact`.

## Run the software GLES 3.1 check

On Linux with EGL/GLES, install PyOpenGL, glslang and SPIRV-Cross. For example,
the packages on Ubuntu are `python3-opengl`, `glslang-tools`,
`spirv-cross` and `libegl-mesa0`.

```sh
LIBGL_ALWAYS_SOFTWARE=1 MESA_GLES_VERSION_OVERRIDE=3.1 python3 \
  examples/water-oil-md/prototype/gles_probe.py \
  build/water-oil-md-probe/udoncl/water-oil-md-android-probe/artifact \
  build/water-oil-md-probe/gles
```

The check cross-compiles the generated kernel, its three transfer passes and
the liquid shader's density and ray integration code. It uses the software GLES
driver to verify a float texture upload/copy/readback, compare particle
displacement with a numerical reference and draw two different camera
positions. On Mesa llvmpipe GLES 3.1, the 64 particle words survived the
round trip exactly, the maximum displacement error was `6.78e-8` and
both views showed distinct water and oil with transparent headspace.

The generated gather and transfer passes use Unity shader target 5.0, which
adds GLES feature requirements beyond the operations in this probe.
The software test compiles ES 3.1 translations without Unity's target
filter. Verify the generated Unity variants on Android before changing the
emitter or choosing a lower target. See
[Unity shader compile targets](https://docs.unity3d.com/2022.3/Documentation/Manual/SL-ShaderCompileTargets.html).
Quest VRCGraphics behaviour, Unity's single-pass stereo variant and Quest
frame time also require their own checks.

## Wire an isolated Unity scene

In a separate VRChat project copy with Android Build Support, import the
artifact through **Tools → udoncl → Import Artifacts…** and instantiate its
binding prefab. Copy `WaterOilProbe.cs`, `WaterOilProbe.shader` and
`LiquidField.hlsl` into one asset directory. Make a material from
`UdonCL/Water Oil Android Probe` and assign it to a default-cube mesh renderer
with its collider removed and its scale set to 0.22 × 0.30 × 0.14 m.
Assign the binding, material and renderer to a `WaterOilProbe` component.

Check the Android player uses OpenGLES3 before building the isolated scene.
The probe logs when the Udon upload, dispatch and readback succeed. Inspect
the transparent headspace and both colored layers in each eye. Confirm
the generated passes survived Android shader compilation and that the
binding's depthless render textures work with Quest's Blit requirements.
Measure the full implementation with comparable exhibit-on and exhibit-off
captures on the target Quest hardware.
