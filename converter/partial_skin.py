"""Carry pinned neutral UVs through the anatomical cut and its FBX round trip."""

import gzip
import json
import math

from converter.skin_spec import checked_uv, manifest, weights_hash

SCOPES = frozenset({"half", "bust"})
SOURCE_LAYER = "StandinCroppedSkinUV_v1"
MAX_UV_BYTES = 16 * 1024 * 1024


def install_uv(arm, meshes, character_id, character_sha256):
    """Return false when a body has no compatible skin. Its normal crop still works."""
    asset = manifest()["models"].get(character_id)
    if not asset or asset["character_sha256"] != character_sha256 or len(meshes) != 1:
        return False
    mesh = meshes[0]
    data = mesh.data
    if (data.uv_layers or len(arm.data.bones) != asset["bones"]
            or len(data.vertices) != asset["vertices"] or weights_hash(mesh) != asset["weights_sha256"]):
        return False
    try:
        uv = checked_uv(asset)
    except (OSError, ValueError):
        return False
    faces = uv["triangles"]
    corners = uv["uv"]
    if (uv["source_sha256"] != character_sha256 or len(faces) != len(data.polygons)
            or len(corners) != len(faces) * 3):
        return False
    values = [None] * len(data.loops)
    for i, (polygon, face) in enumerate(zip(data.polygons, faces)):
        if len(face) != 3 or len(polygon.loop_indices) != 3 or set(face) != set(polygon.vertices):
            return False
        for index in polygon.loop_indices:
            xy = corners[i * 3 + face.index(data.loops[index].vertex_index)]
            if len(xy) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in xy):
                return False
            values[index] = xy
    if any(xy is None for xy in values):
        return False
    layer = data.uv_layers.new(name=SOURCE_LAYER)
    layer.data.foreach_set("uv", [value for xy in values for value in xy])
    return True


def preview_uv(mesh, character_sha256, expected_faces):
    """Read evaluated face corners in the exact order the app uses to draw the snapshot."""
    data = mesh.data
    layer = data.uv_layers.get(SOURCE_LAYER)
    if layer is None:
        raise ValueError("SKIN_UV_INCOMPATIBLE")
    data.calc_loop_triangles()
    faces = [list(t.vertices) for t in data.loop_triangles]
    if faces != expected_faces:
        raise ValueError("SKIN_UV_INCOMPATIBLE")
    corners = [list(layer.data[i].uv) for t in data.loop_triangles for i in t.loops]
    if not corners or any(not all(math.isfinite(v) and 0 <= v <= 1 for v in xy) for xy in corners):
        raise ValueError("SKIN_UV_INCOMPATIBLE")
    raw = gzip.compress(json.dumps({"source_sha256": character_sha256, "triangles": faces,
                                   "uv": corners}, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    if len(raw) > MAX_UV_BYTES:
        raise ValueError("SKIN_UV_INCOMPATIBLE")
    return raw
