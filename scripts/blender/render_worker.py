r"""Render saved mesh objects in a temporary Blender studio scene.

Run via the stdio MCP server in mcp_render.py. It selects a fresh Blender
4.2+ background process and passes an inspection or render request:

    blender --background --factory-startup --disable-autoexec art.blend \
        --python-exit-code 1 --python render_worker.py -- request.json response.json

The MCP server supplies the request and waits for the response. Inspection
reports authored geometry and material slots. Rendering creates cameras,
lighting and a backdrop only in memory, then writes PNGs and a manifest.
Blender errors cause a nonzero exit and are recorded by the caller. The input
file and its objects are never saved.
"""

import json
from pathlib import Path
import re
import sys

import bpy
from mathutils import Matrix, Vector


VIEWS = {
    "front": (0, 1, 0.18),
    "three-quarter": (1, 1.5, 0.6),
    "rear": (-0.6, -1, 0.3),
    "high": (-1, 1.4, 1.5),
}


def describe(obj):
    obj.data.calc_loop_triangles()
    return {
        "name": obj.name,
        "dimensions": list(obj.dimensions),
        "location": list(obj.location),
        "rotation": list(obj.rotation_euler),
        "vertices": len(obj.data.vertices),
        "triangles": len(obj.data.loop_triangles),
        "materials": [slot.name for slot in obj.material_slots],
    }


def studio():
    scene = bpy.data.scenes.new("MCP model studio")
    try:
        scene.render.engine = "BLENDER_EEVEE"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 16
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.world = bpy.data.worlds.new("MCP studio world")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    camera = bpy.data.objects.new("MCP studio camera", bpy.data.cameras.new("MCP studio camera"))
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    scene.camera = camera

    plane = bpy.data.meshes.new("MCP studio floor")
    plane.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    floor = bpy.data.objects.new("MCP studio floor", plane)
    scene.collection.objects.link(floor)
    surface = bpy.data.materials.new("MCP studio floor material")
    surface.diffuse_color = (0.24, 0.22, 0.20, 1)
    surface.use_nodes = True
    bsdf = surface.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = surface.diffuse_color
    bsdf.inputs["Roughness"].default_value = 0.83
    plane.materials.append(surface)

    lights = []
    for name, direction, energy, color in [
        ("key", (1.5, 2, 2.5), 380, (1.0, 0.92, 0.82)),
        ("fill", (-1.8, 0.8, 1.3), 215, (0.84, 0.92, 1.0)),
        ("rim", (0.9, -1.7, 2.0), 280, (1.0, 0.95, 0.87)),
    ]:
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        scene.collection.objects.link(light)
        light.data.color = color
        lights.append((light, Vector(direction), energy))
    return scene, floor, lights


def frame(camera, points, center, direction, span):
    offset = Vector(direction).normalized()
    camera.location = center + offset * (span * 4 + 1)
    rotation = (-offset).to_track_quat("-Z", "Y")
    camera.rotation_euler = rotation.to_euler()
    local = [rotation.inverted() @ (point - center) for point in points]
    camera.data.ortho_scale = 2.35 * max(max(abs(point.x), abs(point.y)) for point in local)
    camera.data.clip_end = 30 * span + 10


def render(objects, output, size):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene, floor, lights = studio()
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    results = []
    for index, source in enumerate(objects, 1):
        mesh = bpy.data.meshes.new_from_object(
            source.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph
        )
        model = bpy.data.objects.new("MCP render subject", mesh)
        scene.collection.objects.link(model)
        mesh.transform(Matrix.Diagonal((*source.matrix_world.to_scale(), 1)))
        points = [vertex.co.copy() for vertex in mesh.vertices]
        if not points:
            raise ValueError(f"No evaluated vertices for {source.name}")
        lower = Vector(min(point[axis] for point in points) for axis in range(3))
        upper = Vector(max(point[axis] for point in points) for axis in range(3))
        center = (lower + upper) / 2
        span = max(upper - lower)
        if span <= 0:
            raise ValueError(f"Cannot frame a zero-size mesh: {source.name}")
        floor.location = (center.x, center.y, lower.z - span * 0.003)
        floor.scale = (span * 10, span * 10, 1)
        for light, direction, energy in lights:
            light.location = center + direction * span
            light.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
            light.data.energy = energy * span * span
            light.data.size = span * 1.75
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", source.name).strip("-")[:80]
        folder = output / f"{index:02d}-{slug}"
        folder.mkdir()
        views = {}
        for name, direction in VIEWS.items():
            frame(scene.camera, points, center, direction, span)
            image = folder / f"{name}.png"
            scene.render.filepath = str(image)
            bpy.ops.render.render(write_still=True, scene=scene.name)
            views[name] = image.relative_to(output).as_posix()
        results.append({**describe(source), "views": views})
        bpy.data.objects.remove(model, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    return results


def main():
    request_file, response_file = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    request = json.loads(request_file.read_text(encoding="utf-8"))
    result = {"blender": bpy.app.version_string, "file": bpy.data.filepath}
    meshes = {obj.name: obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.vertices}
    if request["operation"] == "inspect":
        result["objects"] = [describe(obj) for obj in sorted(meshes.values(), key=lambda obj: obj.name)]
    else:
        names = request["objects"]
        missing = sorted(set(names) - meshes.keys())
        if missing or len(set(names)) != len(names):
            raise ValueError(f"Missing or duplicate mesh names. Missing: {missing}")
        output = Path(request["output"])
        result.update(
            size=request["size"],
            objects=render([meshes[name] for name in names], output, request["size"]),
        )
        (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    response_file.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
