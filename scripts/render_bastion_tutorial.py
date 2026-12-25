#!/usr/bin/env python3
"""Render small, transparent Bastion poses from the uploaded Blockbench model.

This is a build-time asset generator. It evaluates the model's own Blockbench
bone keyframes and renders static comic poses; the editor does not animate the
model or spend GPU time on it at runtime.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "assets/tutorial/bastion/bastion_v13.bbmodel"
OUT = ROOT / "assets/tutorial/generated"
SIZE = 640
FINAL_SIZE = (480, 512)


def vadd(a, b): return [a[i] + b[i] for i in range(3)]
def vsub(a, b): return [a[i] - b[i] for i in range(3)]
def vmul(a, s): return [a[i] * s for i in range(3)]
def dot(a, b): return sum(a[i] * b[i] for i in range(3))
def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def norm(a):
    n = math.sqrt(dot(a, a))
    return [x / n for x in a] if n > 1e-9 else [0.0, 1.0, 0.0]


def rotate_xyz(p, degrees):
    x, y, z = [math.radians(float(v)) for v in degrees]
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    # Blockbench's cube/group Euler order: X, then Y, then Z.
    p = [p[0], p[1]*cx-p[2]*sx, p[1]*sx+p[2]*cx]
    p = [p[0]*cy+p[2]*sy, p[1], -p[0]*sy+p[2]*cy]
    p = [p[0]*cz-p[1]*sz, p[0]*sz+p[1]*cz, p[2]]
    return p


def apply_transform(point, origin, rotation, position, scale):
    p = vsub(point, origin)
    p = rotate_xyz(p, rotation)
    p = [p[i] * scale[i] for i in range(3)]
    return vadd(vadd(p, origin), position)


def interpolate_channel(keyframes, time_value):
    frames = sorted(keyframes, key=lambda k: float(k.get("time", 0.0)))
    if not frames:
        return [0.0, 0.0, 0.0]
    def data(k):
        pts = k.get("data_points") or []
        p = pts[0] if pts else {}
        return [float(p.get(axis, default)) for axis, default in (("x", 0.0), ("y", 0.0), ("z", 0.0))]
    if time_value <= float(frames[0].get("time", 0.0)):
        return data(frames[0])
    if time_value >= float(frames[-1].get("time", 0.0)):
        return data(frames[-1])
    for a, b in zip(frames, frames[1:]):
        ta, tb = float(a.get("time", 0.0)), float(b.get("time", 0.0))
        if ta <= time_value <= tb:
            va, vb = data(a), data(b)
            if a.get("interpolation") == "step" or tb <= ta:
                return va
            t = (time_value - ta) / (tb - ta)
            return [va[i] + (vb[i] - va[i]) * t for i in range(3)]
    return data(frames[-1])


def animation_values(model, names_and_times):
    groups: dict[str, dict[str, list[float]]] = {}
    for name, time_value in names_and_times:
        animation = next((a for a in model.get("animations", []) if a.get("name") == name), None)
        if not animation:
            continue
        length = max(float(animation.get("length", 0.0)), 0.001)
        t = float(time_value) % length if animation.get("loop") == "loop" else min(float(time_value), length)
        for group_id, animator in (animation.get("animators") or {}).items():
            channels = groups.setdefault(group_id, {})
            grouped_frames: dict[str, list[dict[str, Any]]] = {}
            for keyframe in animator.get("keyframes", []):
                grouped_frames.setdefault(keyframe.get("channel", ""), []).append(keyframe)
            for channel, frames in grouped_frames.items():
                if channel in ("rotation", "position", "scale"):
                    value = interpolate_channel(frames, t)
                    if channel == "scale" and not frames:
                        value = [1.0, 1.0, 1.0]
                    channels[channel] = value
    return groups


def build_hierarchy(model):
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
    groups = {g["uuid"]: g for g in model.get("groups", []) if g.get("uuid")}
    return parents, groups


def group_chain(uid, parents, groups):
    chain = []
    seen = set()
    parent = parents.get(uid)
    while parent and parent not in seen:
        seen.add(parent)
        group = groups.get(parent)
        if group:
            chain.append(group)
        parent = parents.get(parent)
    chain.reverse()
    return chain


def pose_point(point, cube, chain, animated):
    p = list(point)
    origin = cube.get("origin") or [0.0, 0.0, 0.0]
    p = apply_transform(p, origin, cube.get("rotation") or [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    for group in chain:
        gid = group.get("uuid", "")
        anim = animated.get(gid, {})
        rest_rotation = group.get("rotation") or [0.0, 0.0, 0.0]
        extra_rotation = anim.get("rotation", [0.0, 0.0, 0.0])
        rotation = [rest_rotation[i] + extra_rotation[i] for i in range(3)]
        position = anim.get("position", [0.0, 0.0, 0.0])
        scale = anim.get("scale", [1.0, 1.0, 1.0])
        p = apply_transform(p, group.get("origin") or [0.0, 0.0, 0.0], rotation, position, scale)
    return p


FACES = {
    "north": [0, 1, 2, 3],
    "east":  [1, 5, 6, 2],
    "south": [5, 4, 7, 6],
    "west":  [4, 0, 3, 7],
    "up":    [3, 2, 6, 7],
    "down":  [4, 5, 1, 0],
}


def sample_face_color(face, atlas, fallback):
    if face.get("texture") is None or not face.get("uv"):
        return fallback
    uv = face["uv"]
    x0, x1 = sorted((int(round(uv[0])), int(round(uv[2]))))
    y0, y1 = sorted((int(round(uv[1])), int(round(uv[3]))))
    x0 = max(0, min(atlas.width - 1, x0))
    x1 = max(x0 + 1, min(atlas.width, x1))
    y0 = max(0, min(atlas.height - 1, y0))
    y1 = max(y0 + 1, min(atlas.height, y1))
    # A small grid avoids selecting a transparent corner of a UV rectangle.
    samples = []
    for sy in (0.2, 0.5, 0.8):
        for sx in (0.2, 0.5, 0.8):
            px = min(atlas.width - 1, x0 + int((x1 - x0 - 1) * sx))
            py = min(atlas.height - 1, y0 + int((y1 - y0 - 1) * sy))
            rgba = atlas.getpixel((px, py))
            if rgba[3] > 32:
                samples.append(rgba)
    if not samples:
        return fallback
    rgb = [sum(c[i] for c in samples) / len(samples) for i in range(3)]
    alpha = sum(c[3] for c in samples) / len(samples)
    return tuple(int(max(0, min(255, value))) for value in (*rgb, alpha))


def shade(color, normal, light_dir):
    intensity = 0.40 + 0.60 * max(0.0, dot(norm(normal), light_dir))
    return tuple(int(max(0, min(255, c * intensity))) for c in color[:3]) + (color[3],)


def render_pose(model, atlas, spec, output_path):
    parents, groups = build_hierarchy(model)
    animated = animation_values(model, spec)
    faces_to_draw = []
    all_points = []

    for cube in model.get("elements", []):
        if cube.get("type", "cube") != "cube":
            continue
        lo, hi = cube.get("from"), cube.get("to")
        if not lo or not hi:
            continue
        x0, y0, z0 = [float(x) for x in lo]
        x1, y1, z1 = [float(x) for x in hi]
        if min(abs(x1-x0), abs(y1-y0), abs(z1-z0)) < 0.001:
            continue
        corners = [
            [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
            [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
        ]
        chain = group_chain(cube.get("uuid", ""), parents, groups)
        transformed = [pose_point(p, cube, chain, animated) for p in corners]
        all_points.extend(transformed)
        fallback = (75, 82, 91, 255)
        for face_name, indices in FACES.items():
            face = (cube.get("faces") or {}).get(face_name, {})
            if not face:
                continue
            pts = [transformed[i] for i in indices]
            n = cross(vsub(pts[1], pts[0]), vsub(pts[2], pts[0]))
            if dot(n, n) < 1e-8:
                continue
            color = sample_face_color(face, atlas, fallback)
            faces_to_draw.append((pts, color, n))

    if not all_points:
        raise RuntimeError("Bastion model contains no renderable cuboids")

    # Three-quarter front view, looking slightly down at the character.
    target = [0.0, 15.5, 0.0]
    camera = [30.0, 28.0, -58.0]
    forward = norm(vsub(target, camera))
    right = norm(cross(forward, [0.0, 1.0, 0.0]))
    up = norm(cross(right, forward))
    light_dir = norm([0.35, 0.85, -0.45])

    projected = []
    depths = []
    for p in all_points:
        rel = vsub(p, target)
        projected.append((dot(rel, right), dot(rel, up)))
        depths.append(dot(vsub(p, camera), forward))
    min_x = min(p[0] for p in projected)
    max_x = max(p[0] for p in projected)
    min_y = min(p[1] for p in projected)
    max_y = max(p[1] for p in projected)
    span_x = max(max_x - min_x, 0.001)
    span_y = max(max_y - min_y, 0.001)
    scale = min((SIZE - 100) / span_x, (SIZE - 120) / span_y)
    offset_x = (SIZE - span_x * scale) * 0.5 - min_x * scale
    offset_y = (SIZE - span_y * scale) * 0.5 + max_y * scale + 12

    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image, "RGBA")
    # Contact shadow anchors the otherwise transparent cutout.
    ground_y = int(min(SIZE - 28, offset_y - min_y * scale + 8))
    shadow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).ellipse((SIZE*0.22, ground_y-16, SIZE*0.78, ground_y+18), fill=(0, 0, 0, 65))
    shadow = shadow.filter(ImageFilter.GaussianBlur(12))
    image.alpha_composite(shadow)
    draw = ImageDraw.Draw(image, "RGBA")

    render_faces = []
    for pts, color, normal in faces_to_draw:
        depth = sum(dot(vsub(p, camera), forward) for p in pts) / len(pts)
        shaded = shade(color, normal, light_dir)
        poly = []
        for p in pts:
            rel = vsub(p, target)
            sx = offset_x + dot(rel, right) * scale
            sy = offset_y - dot(rel, up) * scale
            poly.append((int(round(sx)), int(round(sy))))
        render_faces.append((depth, poly, shaded))
    # Painter's algorithm: far faces first, then near faces.
    render_faces.sort(key=lambda item: item[0])
    for _, poly, color in render_faces:
        draw.polygon(poly, fill=color)
        draw.line(poly + [poly[0]], fill=(14, 18, 23, 200), width=2, joint="curve")

    image = image.resize(FINAL_SIZE, Image.Resampling.LANCZOS)
    image.save(output_path, optimize=True)


def main():
    if not MODEL.is_file():
        raise FileNotFoundError(f"Missing uploaded Bastion model: {MODEL}")
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    texture = next((t for t in model.get("textures", []) if t.get("source", "").startswith("data:image/")), None)
    if not texture:
        raise RuntimeError("Bastion model has no embedded texture")
    encoded = texture["source"].split(",", 1)[1]
    from io import BytesIO
    atlas = Image.open(BytesIO(base64.b64decode(encoded))).convert("RGBA")
    OUT.mkdir(parents=True, exist_ok=True)

    poses = {
        "bastion_idle.png": [("idle", 2.15)],
        "bastion_happy.png": [("idle", 2.15), ("parado_feliz", 1.35), ("olhos_feliz", 0.8)],
        "bastion_surprised.png": [("idle", 2.15), ("parado_surpreso", 0.95), ("olhos_surpreso", 0.8)],
        "bastion_annoyed.png": [("idle", 2.15), ("parado_raiva", 0.9), ("olhos_raiva", 0.65)],
    }
    for filename, spec in poses.items():
        destination = OUT / filename
        render_pose(model, atlas, spec, destination)
        print(f"Rendered {destination.relative_to(ROOT)} ({destination.stat().st_size} bytes)")
    print(f"Model: {model.get('name')} · {len(model.get('elements', []))} cuboids · {len(model.get('animations', []))} animation clips")


if __name__ == "__main__":
    main()
