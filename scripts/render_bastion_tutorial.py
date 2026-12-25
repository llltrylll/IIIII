#!/usr/bin/env python3
"""Render Blockbench Bastion animation poses as textured, transparent tutorial sprites.

The editor uses only the resulting PNGs. Keyframe evaluation, mesh transforms and
texture projection happen at build time, so there is no runtime model animation.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "assets/tutorial/bastion/bastion_v13.bbmodel"
OUT = ROOT / "assets/tutorial/generated"
RENDER_SIZE = 720
FINAL_SIZE = (480, 512)

# Tutorial-specific acting layers on top of Bastion's authored idle/expression
# clips. These are small additional joint rotations, not transformed PNG cutouts.
POSES = {
    "bastion_idle.png": {
        "clips": [("idle", 2.15)],
        "acting": {"cabeca": (0.0, -5.0, 0.0), "braco_e": (0.0, 0.0, -12.0), "braco_d": (0.0, 0.0, 12.0)},
    },
    "bastion_happy.png": {
        "clips": [("idle", 2.15), ("parado_feliz", 1.35), ("olhos_feliz", 0.8)],
        "acting": {"cabeca": (-7.0, 0.0, -4.0), "braco_e": (0.0, 0.0, -62.0), "braco_d": (0.0, 0.0, 28.0)},
    },
    "bastion_surprised.png": {
        "clips": [("idle", 2.15), ("parado_surpreso", 0.95), ("olhos_surpreso", 0.8)],
        "acting": {"cabeca": (-16.0, 0.0, 0.0), "braco_e": (0.0, 0.0, -72.0), "braco_d": (0.0, 0.0, 72.0)},
    },
    "bastion_annoyed.png": {
        "clips": [("idle", 2.15), ("parado_raiva", 0.9), ("olhos_raiva", 0.65)],
        "acting": {"cabeca": (2.0, 5.0, 10.0), "braco_e": (0.0, 0.0, -18.0), "braco_d": (0.0, 0.0, 18.0)},
    },
}


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def add(a, b):
    return [a[i] + b[i] for i in range(3)]


def norm(a):
    length = math.sqrt(dot(a, a))
    return [v / length for v in a] if length > 1e-9 else [0.0, 1.0, 0.0]


def rotate_xyz(point, degrees):
    x, y, z = [math.radians(float(v)) for v in degrees]
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    p = [point[0], point[1] * cx - point[2] * sx, point[1] * sx + point[2] * cx]
    p = [p[0] * cy + p[2] * sy, p[1], -p[0] * sy + p[2] * cy]
    return [p[0] * cz - p[1] * sz, p[0] * sz + p[1] * cz, p[2]]


def transform_point(point, origin, rotation, translation, scale):
    p = sub(point, origin)
    p = rotate_xyz(p, rotation)
    p = [p[i] * scale[i] for i in range(3)]
    return add(add(p, origin), translation)


def solve_3x3(matrix, rhs):
    rows = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(3)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-10:
            raise ValueError("Degenerate texture projection triangle")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [v / divisor for v in rows[column]]
        for row in range(3):
            if row == column:
                continue
            factor = rows[row][column]
            rows[row] = [rows[row][i] - factor * rows[column][i] for i in range(4)]
    return [rows[i][3] for i in range(3)]


def affine_coefficients(destination, source, bbox):
    # Return Pillow's output->input transform, with destination points relative
    # to the cropped output image and source points in atlas pixel coordinates.
    matrix = [[p[0] - bbox[0], p[1] - bbox[1], 1.0] for p in destination]
    u = solve_3x3(matrix, [p[0] for p in source])
    v = solve_3x3(matrix, [p[1] for p in source])
    return (u[0], u[1], u[2], v[0], v[1], v[2])


def interpolate_channel(keyframes, time_value):
    frames = sorted(keyframes, key=lambda k: float(k.get("time", 0.0)))
    if not frames:
        return [0.0, 0.0, 0.0]

    def value(frame):
        points = frame.get("data_points") or []
        point = points[0] if points else {}
        return [float(point.get(axis, default)) for axis, default in (("x", 0.0), ("y", 0.0), ("z", 0.0))]

    if time_value <= float(frames[0].get("time", 0.0)):
        return value(frames[0])
    if time_value >= float(frames[-1].get("time", 0.0)):
        return value(frames[-1])

    for before, after in zip(frames, frames[1:]):
        start = float(before.get("time", 0.0))
        end = float(after.get("time", 0.0))
        if start <= time_value <= end:
            a, b = value(before), value(after)
            if before.get("interpolation") == "step" or end <= start:
                return a
            amount = (time_value - start) / (end - start)
            return [a[i] + (b[i] - a[i]) * amount for i in range(3)]
    return value(frames[-1])


def evaluate_animations(model, clips):
    evaluated: dict[str, dict[str, list[float]]] = {}
    animations = {animation.get("name"): animation for animation in model.get("animations", [])}
    for name, requested_time in clips:
        animation = animations.get(name)
        if animation is None:
            raise RuntimeError(f"Expected Blockbench animation '{name}' is missing")
        duration = max(float(animation.get("length", 0.0)), 0.001)
        time_value = requested_time % duration if animation.get("loop") == "loop" else min(requested_time, duration)
        for group_id, animator in (animation.get("animators") or {}).items():
            channels = evaluated.setdefault(group_id, {})
            by_channel: dict[str, list[dict[str, Any]]] = {}
            for keyframe in animator.get("keyframes", []):
                by_channel.setdefault(keyframe.get("channel", ""), []).append(keyframe)
            for channel, keyframes in by_channel.items():
                if channel in ("rotation", "position", "scale"):
                    channels[channel] = interpolate_channel(keyframes, time_value)
    return evaluated


def hierarchy(model):
    parents: dict[str, str | None] = {}

    def walk(node, parent=None):
        if isinstance(node, str):
            parents[node] = parent
            return
        if not isinstance(node, dict):
            return
        uid = node.get("uuid")
        if uid:
            parents[uid] = parent
        next_parent = uid or parent
        for child in node.get("children", []):
            walk(child, next_parent)

    for node in model.get("outliner", []):
        walk(node, None)
    groups = {group["uuid"]: group for group in model.get("groups", []) if group.get("uuid")}
    return parents, groups


def parent_chain(uid, parents, groups):
    chain = []
    visited = set()
    parent = parents.get(uid)
    while parent and parent not in visited:
        visited.add(parent)
        group = groups.get(parent)
        if group is not None:
            chain.append(group)
        parent = parents.get(parent)
    chain.reverse()
    return chain


def pose_point(point, cube, chain, animated, acting):
    cube_origin = cube.get("origin") or [0.0, 0.0, 0.0]
    result = transform_point(
        point,
        cube_origin,
        cube.get("rotation") or [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    )
    for group in chain:
        group_id = group.get("uuid", "")
        channels = animated.get(group_id, {})
        rest_rotation = group.get("rotation") or [0.0, 0.0, 0.0]
        animated_rotation = channels.get("rotation", [0.0, 0.0, 0.0])
        acting_rotation = acting.get(group.get("name", ""), (0.0, 0.0, 0.0))
        rotation = [rest_rotation[i] + animated_rotation[i] + acting_rotation[i] for i in range(3)]
        translation = channels.get("position", [0.0, 0.0, 0.0])
        scale = channels.get("scale", [1.0, 1.0, 1.0])
        result = transform_point(
            result,
            group.get("origin") or [0.0, 0.0, 0.0],
            rotation,
            translation,
            scale,
        )
    return result


FACE_CORNERS = {
    "north": [0, 1, 2, 3],
    "east": [1, 5, 6, 2],
    "south": [5, 4, 7, 6],
    "west": [4, 0, 3, 7],
    "up": [3, 2, 6, 7],
    "down": [4, 5, 1, 0],
}


def source_uv_corners(face):
    uv = face.get("uv")
    if not uv:
        return None
    u0, v0, u1, v1 = [float(value) for value in uv]
    corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    rotation = int(face.get("rotation", 0) or 0) // 90
    if rotation:
        rotation %= 4
        corners = corners[-rotation:] + corners[:-rotation]
    return corners


def warp_textured_triangle(canvas, atlas, destination, source):
    left = max(0, int(math.floor(min(p[0] for p in destination))))
    top = max(0, int(math.floor(min(p[1] for p in destination))))
    right = min(canvas.width, int(math.ceil(max(p[0] for p in destination))) + 1)
    bottom = min(canvas.height, int(math.ceil(max(p[1] for p in destination))) + 1)
    width, height = right - left, bottom - top
    if width < 2 or height < 2:
        return
    bbox = (left, top, right, bottom)
    try:
        coefficients = affine_coefficients(destination, source, bbox)
    except ValueError:
        return
    warped = atlas.transform(
        (width, height),
        Image.Transform.AFFINE,
        coefficients,
        resample=Image.Resampling.BILINEAR,
    )
    mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.polygon([(p[0] - left, p[1] - top) for p in destination], fill=255)
    alpha = warped.getchannel("A")
    warped.putalpha(ImageChops.multiply(alpha, mask))
    canvas.alpha_composite(warped, (left, top))


def render_pose(model, atlas, clips, acting, output_path):
    parents, groups = hierarchy(model)
    animated = evaluate_animations(model, clips)
    # Three-quarter front camera, with a slight downward angle.
    target = [0.0, 15.5, 0.0]
    camera = [30.0, 28.0, -58.0]
    forward = norm(sub(target, camera))
    right = norm([forward[1] * 0.0 - forward[2], -forward[0] * 0.0, forward[0]])
    up = norm([
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    ])
    render_faces = []
    all_points = []
    hierarchy_coverage = {"braco_e": False, "braco_d": False, "cabeca": False}

    for cube in model.get("elements", []):
        if cube.get("type", "cube") != "cube":
            continue
        lo, hi = cube.get("from"), cube.get("to")
        if not lo or not hi:
            continue
        x0, y0, z0 = [float(value) for value in lo]
        x1, y1, z1 = [float(value) for value in hi]
        dimensions = sorted((abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)))
        # Blockbench facial details are intentionally zero-thickness cuboids.
        # Keep a flat plane (two non-zero dimensions); reject only point/line
        # remnants that cannot produce a surface.
        if dimensions[1] < 0.001:
            continue
        corners = [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ]
        chain = parent_chain(cube.get("uuid", ""), parents, groups)
        chain_names = {group.get("name") for group in chain}
        for name in hierarchy_coverage:
            hierarchy_coverage[name] |= name in chain_names
        transformed = [pose_point(point, cube, chain, animated, acting) for point in corners]
        all_points.extend(transformed)
        for face_name, indices in FACE_CORNERS.items():
            face = (cube.get("faces") or {}).get(face_name)
            if not face or face.get("texture") is None:
                continue
            uv_corners = source_uv_corners(face)
            if uv_corners is None:
                continue
            points = [transformed[index] for index in indices]
            normal = [
                (points[1][1] - points[0][1]) * (points[2][2] - points[0][2]) - (points[1][2] - points[0][2]) * (points[2][1] - points[0][1]),
                (points[1][2] - points[0][2]) * (points[2][0] - points[0][0]) - (points[1][0] - points[0][0]) * (points[2][2] - points[0][2]),
                (points[1][0] - points[0][0]) * (points[2][1] - points[0][1]) - (points[1][1] - points[0][1]) * (points[2][0] - points[0][0]),
            ]
            if dot(normal, normal) < 1e-8:
                continue
            depth = sum(sum((points[k][i] - camera[i]) * forward[i] for i in range(3)) for k in range(4)) / 4.0
            render_faces.append((depth, points, uv_corners, normal))

    if not all_points:
        raise RuntimeError("Bastion model contains no renderable cuboids")
    if not all(hierarchy_coverage.values()):
        missing = [name for name, present in hierarchy_coverage.items() if not present]
        raise RuntimeError(f"Bastion animation hierarchy did not reach expected body groups: {missing}")

    projected = []
    for point in all_points:
        rel = sub(point, target)
        projected.append((dot(rel, right), dot(rel, up)))
    min_x = min(point[0] for point in projected)
    max_x = max(point[0] for point in projected)
    min_y = min(point[1] for point in projected)
    max_y = max(point[1] for point in projected)
    span_x = max(max_x - min_x, 0.001)
    span_y = max(max_y - min_y, 0.001)
    scale = min((RENDER_SIZE - 110) / span_x, (RENDER_SIZE - 130) / span_y)
    offset_x = (RENDER_SIZE - span_x * scale) * 0.5 - min_x * scale
    offset_y = (RENDER_SIZE - span_y * scale) * 0.5 + max_y * scale + 12

    def screen(point):
        rel = sub(point, target)
        return (offset_x + dot(rel, right) * scale, offset_y - dot(rel, up) * scale)

    image = Image.new("RGBA", (RENDER_SIZE, RENDER_SIZE), (0, 0, 0, 0))
    ground_y = int(min(RENDER_SIZE - 28, offset_y - min_y * scale + 8))
    shadow = Image.new("RGBA", (RENDER_SIZE, RENDER_SIZE), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).ellipse(
        (RENDER_SIZE * 0.20, ground_y - 14, RENDER_SIZE * 0.80, ground_y + 20),
        fill=(0, 0, 0, 75),
    )
    image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(12)))

    render_faces.sort(key=lambda item: item[0])
    for _, points, uv_corners, normal in render_faces:
        lighting = 0.48 + 0.52 * max(0.0, dot(norm(normal), norm([0.35, 0.85, -0.45])))
        destination = [screen(point) for point in points]
        # A quad is split consistently into two triangles and textured directly
        # from the embedded Blockbench atlas. This preserves the model's actual
        # colors, eye markings and metallic detail instead of averaging UV cells.
        for tri in ((0, 1, 2), (0, 2, 3)):
            warp_textured_triangle(
                image,
                atlas,
                [destination[i] for i in tri],
                [uv_corners[i] for i in tri],
            )
        if lighting < 0.999:
            overlay = Image.new("RGBA", image.size, (0, 0, 0, int((1.0 - lighting) * 110)))
            mask = Image.new("L", image.size, 0)
            ImageDraw.Draw(mask).polygon(destination, fill=255)
            overlay.putalpha(ImageChops.multiply(overlay.getchannel("A"), mask))
            image.alpha_composite(overlay)
        ImageDraw.Draw(image).line(destination + [destination[0]], fill=(14, 18, 23, 230), width=2, joint="curve")

    image = image.resize(FINAL_SIZE, Image.Resampling.LANCZOS)
    image.save(output_path, optimize=True)


def main():
    if not MODEL.is_file():
        raise FileNotFoundError(f"Missing uploaded Bastion model: {MODEL}")
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    texture = next((item for item in model.get("textures", []) if item.get("source", "").startswith("data:image/")), None)
    if texture is None:
        raise RuntimeError("Bastion model has no embedded texture")
    atlas = Image.open(BytesIO(base64.b64decode(texture["source"].split(",", 1)[1]))).convert("RGBA")
    OUT.mkdir(parents=True, exist_ok=True)

    outputs = []
    for filename, settings in POSES.items():
        destination = OUT / filename
        render_pose(model, atlas, settings["clips"], settings["acting"], destination)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        outputs.append((destination, digest))
        print(f"Rendered {destination.relative_to(ROOT)} · {destination.stat().st_size} bytes · sha256={digest}")

    unique = {digest for _, digest in outputs}
    if len(unique) != len(outputs):
        raise RuntimeError("Bastion tutorial poses are byte-identical; refusing to package a static/T-pose set")
    print(f"Validated {len(unique)} distinct animated Bastion poses from {len(model.get('animations', []))} authored clips")


if __name__ == "__main__":
    main()
