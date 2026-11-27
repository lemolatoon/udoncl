"""Build a Unity library whose public Device buffers are UDONCL_PUBLIC Host
variables, and compile variants of its Host that must be rejected."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

# The Host flags of udoncl_add_host_library (UdonCLConfig.cmake).
HOST_FLAGS = [
    '-target', 'spir-unknown-unknown', '-x', 'c', '-std=c11', '-nostdlibinc',
    '-Xclang', '-fdefault-calling-conv=cdecl', '-O1', '-fno-inline',
    '-fno-discard-value-names', '-fomit-frame-pointer', '-ffp-contract=off',
    '-emit-llvm', '-c',
]


def run(command):
    subprocess.run([str(item) for item in command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--project-build', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cmake', required=True)
    parser.add_argument('--generator', required=True)
    parser.add_argument('--make-program', required=True)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--llvm-link', required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    install = output / 'install'
    consumer = output / 'consumer'
    run([args.cmake, '--install', args.project_build.resolve(), '--prefix',
         install, '--component', 'UdonCLCompiler'])
    source = root / 'tests/build/public_buffers'
    run([
        args.cmake, '-S', source, '-B', consumer, '-G', args.generator,
        f'-DCMAKE_MAKE_PROGRAM={args.make_program}',
        f'-DUdonCL_DIR={install / "lib/cmake/UdonCL"}',
        f'-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}',
        f'-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}',
    ])
    run([args.cmake, '--build', consumer, '--target', 'public_buffers'])

    suffix = '.exe' if sys.platform == 'win32' else ''
    compiler = install / 'bin' / f'udonclc{suffix}'
    target = consumer / 'udoncl/public_buffers'
    artifact = target / 'artifact'
    manifest = json.loads(
        (artifact / 'manifest.json').read_text(encoding='utf-8'))

    # No config lists a buffer: the three variables are the public
    # buffers, named after them, with their annotated element type and the
    # direction of their clCreateBuffer flags. Every Device buffer resolves at
    # compile time to its own Unity Texture.
    buffers = manifest['device']['buffers']
    public = {
        buffer['name']: buffer for buffer in buffers
        if 'public_access' in buffer
    }
    assert set(public) == {'x', 'y', 'result'}, buffers
    assert [public[name]['public_access'] for name in ['x', 'y', 'result']] \
        == ['input', 'input', 'output'], public
    for name, buffer in public.items():
        assert buffer['element_type'] == 'float32', buffer
        assert buffer['capacity_bytes'] == 128, buffer
        assert buffer['logical_bytes'] == 128, buffer
        # The manifest states the Host variable a public buffer holds.
        assert buffer['source'] == {
            'kind': 'host_variable', 'symbol': name}, buffer
    assert len(buffers) == 3, buffers
    # Each public buffer has a texture accessor and the constants of its
    # shape; the accessor returns the buffer's entry in deviceBuffers, which
    # EnsureDeviceBuffersCreated, now public, creates.
    binding = (artifact / 'binding.cs').read_text(encoding='utf-8')
    assert (
        '        /// <summary>\n'
        '        /// Creates the RenderTexture of every Device buffer that is '
        'not created yet.\n'
        '        /// Call it before reading or sampling the texture of a '
        'public Device buffer.\n'
        '        /// </summary>\n'
        '        public int EnsureDeviceBuffersCreated()\n') in binding, binding
    for index, buffer in enumerate(buffers):
        name = buffer['name']
        suffix = name[0].upper() + name[1:]
        accessor = f'<see cref="Get{suffix}Texture"/>'
        assert (
            f'        /// <summary>Elements of {accessor}.</summary>\n'
            f'        public const int {suffix}ElementCount = 32;\n'
            f'        /// <summary>Width in texels of {accessor}.</summary>\n'
            f'        public const int {suffix}TextureWidth = '
            f'{buffer["width"]};\n'
            f'        /// <summary>Height in texels of {accessor}.</summary>\n'
            f'        public const int {suffix}TextureHeight = '
            f'{buffer["height"]};\n') in binding, (name, binding)
        assert (
            '        /// <summary>\n'
            '        /// The RenderTexture of the Device buffer of the Host '
            f'variable <c>{name}</c> (UDONCL_PUBLIC): 32 float elements '
            '(float32).\n'
            '        /// Its texels are word-packed, not an image: each '
            'rgba8_unorm texel holds one 32-bit word, its bytes in r, g, b '
            'and a (low byte first), and the words run row-major from '
            'texel 0.\n'
            '        /// The contents are valid only while no command is in '
            'flight: no export or readback of this binding reports '
            'StatusBusy.\n'
            '        /// Call EnsureDeviceBuffersCreated first. A write from '
            'outside the binding races with the Host.\n'
            '        /// </summary>\n'
            f'        public RenderTexture Get{suffix}Texture()\n'
            '        {\n'
            '            if (deviceBuffers == null || deviceBuffers.Length '
            f'<= {index})\n'
            '                return null;\n'
            f'            return deviceBuffers[{index}];\n'
            '        }\n') in binding, (name, binding)
    # An editor-only Inspector follows the binding class: UdonSharp and
    # player builds skip it. It tabulates the public buffers from constants,
    # summarizes the Host and selects it, and never draws the binding's
    # serialized arrays.
    class_end = binding.index('\n    }\n\n#if !COMPILER_UDONSHARP && UNITY_EDITOR\n')
    inspector = binding[class_end:]
    assert inspector.endswith('\n#endif\n}\n'), inspector
    assert inspector.count('#if ') == 1 and inspector.count('#endif') == 1
    for fragment in [
        '    [UnityEditor.CustomEditor(typeof(UdonclPublicBuffersBinding))]\n'
        '    internal sealed class UdonclPublicBuffersBindingEditor : '
        'UnityEditor.Editor\n',
        'if (UdonSharpEditor.UdonSharpGUI.'
        'DrawDefaultUdonSharpBehaviourHeader(target))\n',
        'private const int SynchronousExports = 2;\n',
        'private const int AsynchronousExports = 1;\n',
        'private const int DeviceBuffers = 3;\n',
        'private static readonly string[] PublicBufferNames = '
        '{ "x", "y", "result" };\n',
        'private static readonly string[] PublicBufferElementTypes = '
        '{ "float32", "float32", "float32" };\n',
        'private static readonly int[] PublicBufferElementCounts = '
        '{ 32, 32, 32 };\n',
        'private static readonly string[] PublicBufferAccess = '
        '{ "input", "input", "output" };\n',
        'private static readonly string[] PublicBufferTexelFormats = '
        '{ "rgba8_unorm", "rgba8_unorm", "rgba8_unorm" };\n',
        'private static readonly int[] PublicBufferIndices = { 0, 1, 2 };\n',
        'serializedObject.FindProperty("program")',
        'serializedObject.FindProperty("deviceBuffers")',
        'UnityEngine.GUILayout.Button("Select Host program")',
        'UnityEditor.Selection.activeObject = host.gameObject;',
    ]:
        assert fragment in inspector, (fragment, inspector)
    for drawn in ['DrawDefaultInspector', 'staticTensors', 'PropertyField',
                  'deviceBufferLogicalBytes']:
        assert drawn not in inspector, (drawn, inspector)
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    readiness = next(
        line for line in recovered.splitlines()
        if 'vrc.static_unity_resource_lowering_readiness' in line)
    assert 'applied = true' in readiness, readiness
    for symbol in ['x', 'y', 'result']:
        line = next(line for line in recovered.splitlines()
                    if f'sym_name = "{symbol}"' in line
                    and 'udonhl.global' in line)
        assert 'udoncl.public = "float32"' in line, line

    def compile_variant(name, host_source, *extra):
        """Compiles a variant of host.c against the built runtime."""
        host = output / f'{name}.c'
        host.write_text(host_source, encoding='utf-8')
        module = output / f'{name}.bc'
        run([args.clang, *HOST_FLAGS, host, f'-I{install / "include"}',
             '-DCL_TARGET_OPENCL_VERSION=120', '-o', module])
        return subprocess.run([
            str(compiler), '--emit-unity-library-bundle',
            '--host-llvm', str(module),
            '--host-library-llvm',
            str(target / 'modules/host/capacity_runtime.bc'),
            '--device-llvm', str(target / 'device.bc'),
            '--no-runtime-validation', *extra,
            '-o', str(output / f'{name}-artifact'),
        ], text=True, capture_output=True)

    host = (source / 'host.c').read_text(encoding='utf-8')
    report = compile_variant('report', host, '--report-static-resources')
    assert report.returncode == 0, report.stderr
    assert ('udonclc-static-resources: static Unity resource lowering '
            'applied') in report.stderr, report.stderr
    assert 'blocker' not in report.stderr, report.stderr

    # A constant-trip loop of clCreateBuffer calls has one allocation context
    # per iteration: the buffers are the same three public buffers.
    creations = '''\
  x = create(CL_MEM_READ_ONLY, &status);
  if (status != CL_SUCCESS)
    return status;
  y = create(CL_MEM_READ_ONLY, &status);
  if (status != CL_SUCCESS)
    return status;
  result = create(CL_MEM_WRITE_ONLY, &status);
  return status;'''
    assert creations in host
    loop = compile_variant('loop', host.replace(creations, '''\
  for (int i = 0; i < 3; ++i) {
    cl_mem buffer =
        create(i == 2 ? CL_MEM_WRITE_ONLY : CL_MEM_READ_ONLY, &status);
    if (status != CL_SUCCESS)
      return status;
    if (i == 0)
      x = buffer;
    else if (i == 1)
      y = buffer;
    else
      result = buffer;
  }
  return status;'''), '--report-static-resources')
    assert loop.returncode == 0, loop.stderr
    assert ('udonclc-static-resources: static Unity resource lowering '
            'applied') in loop.stderr, loop.stderr
    loop_manifest = json.loads((output / 'loop-artifact/manifest.json')
                               .read_text(encoding='utf-8'))
    assert [(buffer['name'], buffer['public_access'])
            for buffer in loop_manifest['device']['buffers']] == [
        ('x', 'input'), ('y', 'input'), ('result', 'output')], loop_manifest

    def rejected(name, host_source, diagnostic):
        result = compile_variant(name, host_source)
        assert result.returncode != 0, (name, result.stderr)
        assert diagnostic in result.stderr, (name, diagnostic, result.stderr)

    # A CL_MEM_READ_WRITE public buffer is one U# both writes and reads: its
    # access is inout, and the binding has both transfer methods.
    read_write = compile_variant(
        'read-write',
        host.replace('result = create(CL_MEM_WRITE_ONLY',
                     'result = create(CL_MEM_READ_WRITE'))
    assert read_write.returncode == 0, read_write.stderr
    read_write_artifact = output / 'read-write-artifact'
    read_write_manifest = json.loads(
        (read_write_artifact / 'manifest.json').read_text(encoding='utf-8'))
    assert [(buffer['name'], buffer['public_access'])
            for buffer in read_write_manifest['device']['buffers']] == [
        ('x', 'input'), ('y', 'input'), ('result', 'inout')
    ], read_write_manifest
    read_write_binding = (read_write_artifact / 'binding.cs').read_text(
        encoding='utf-8')
    for method in ['public int TryWriteResult(float[] source)',
                   'public int StartReadResult(float[] destination, '
                   'UdonSharpBehaviour receiver, string completionEvent)']:
        assert ('        /// Device buffer of the Host variable <c>result</c> '
                '(UDONCL_PUBLIC): 32 float elements (float32).\n'
                '        /// U# writes and reads it; so does the Device.\n'
                '        /// </summary>\n'
                f'        {method}') in read_write_binding, read_write_binding
    # An inout buffer has one texture accessor.
    assert read_write_binding.count(
        'public RenderTexture GetResultTexture()') == 1, read_write_binding
    # Public buffers whose names differ only in case have the same
    # accessor: the binding rejects the collision.
    rejected(
        'texture-collision', re.sub(r'\bresult\b', 'X', host),
        'generated U# member collision: GetXTexture')
    # A variable must hold the buffer of exactly one clCreateBuffer.
    rejected(
        'two-sites',
        host.replace('UDONCL_EXPORT int dispose(void) {', '''\
UDONCL_EXPORT int recreate(void) {
  cl_int status;
  x = create(CL_MEM_READ_ONLY, &status);
  return status;
}

UDONCL_EXPORT int dispose(void) {'''),
        'UDONCL_PUBLIC variable x holds the Device buffers of 2 allocation '
        'contexts')
    rejected(
        'no-buffer',
        host.replace('UDONCL_PUBLIC(float) cl_mem result;',
                     'UDONCL_PUBLIC(float) cl_mem result;\n'
                     'UDONCL_PUBLIC(int) cl_mem unused;'),
        'UDONCL_PUBLIC variable unused holds no Device buffer')
    # The annotation names the element type; a kernel argument of another
    # type the variable is passed to is a conflict.
    rejected(
        'kernel-type',
        host.replace('UDONCL_PUBLIC(float) cl_mem result;',
                     'UDONCL_PUBLIC(int) cl_mem result;'),
        'UDONCL_PUBLIC(int) variable result is passed to argument 2 of '
        'OpenCL kernel saxpy, a float buffer')
    # Every Device buffer, private ones too, must resolve at compile time to
    # one assigned buffer: a buffer of a run-time size cannot, and the static
    # Device resource analysis rejects it.
    rejected(
        'dynamic-size',
        host.replace('UDONCL_EXPORT int dispose(void) {', '''\
UDONCL_EXPORT int scratch(int bytes) {
  cl_int status;
  cl_mem buffer =
      clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)bytes, 0, &status);
  if (buffer)
    clReleaseMemObject(buffer);
  return status;
}

UDONCL_EXPORT int dispose(void) {'''),
        'static allocation flags and capacity must be constant and valid')
    print(f'public_buffers=passed buffers={len(buffers)}')


if __name__ == '__main__':
    main()
