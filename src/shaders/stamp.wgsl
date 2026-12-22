// Brush stamping. Runs once per frame over the texture set in UV space and
// accumulates coverage from all stamps laid down this frame into the stroke
// mask with dst = dst + src * (1 - dst), i.e. flow build-up. How a stamp
// reaches a texel depends on the brush projection:
// - Screen: every texel projects its world position to the screen and tests
//   visibility against the viewport depth buffer (paint from the camera).
// - Surface: the stamp is a disc lying on the surface under the cursor, sized
//   in world units, so it doesn't stretch at grazing angles and wraps around
//   edges the camera can't see.
// - UV: the stamp is a disc in texture space around the cursor's UV.
// A stencil (an image fixed on the screen) masks the coverage where the texel
// shows on screen; `fs_stencil_color` writes the image's colors per texel, for
// painting it as a decal.

struct StampU {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    view: vec4<f32>,    // width, height, mode (0 = 3D, 1 = 2D), stamp count
    view2d: vec4<f32>,  // zoom (px per uv), pan x, pan y, unused
    brush: vec4<f32>,   // radius px, hardness, flow, mirror axis (0 none, 1 x, 2 y, 3 z; screen projection only)
    clip: vec4<f32>,    // near, far, brush tip (1 = sample alpha_tex), unused
    proj: vec4<f32>,    // projection (0 screen, 1 surface, 2 uv), paint through, cos of the angle limit, unused
};

struct Stamp {
    screen: vec4<f32>,  // screen xy, radius scale, rotation (radians)
    center: vec4<f32>,  // world position under the stamp, world radius (0: missed the mesh)
    normal: vec4<f32>,  // surface normal there, uv radius
    tangent: vec4<f32>, // the tip's x axis on the surface (the screen's right), unused
    uv: vec4<f32>,      // uv under the stamp, flow scale (pen pressure), unused
};

@group(0) @binding(0) var<uniform> u: StampU;
@group(0) @binding(1) var<storage, read> stamps: array<Stamp>;
@group(0) @binding(2) var pos_map: texture_2d<f32>;
@group(0) @binding(3) var nrm_map: texture_2d<f32>;
@group(0) @binding(4) var depth_map: texture_depth_multisampled_2d;
@group(0) @binding(5) var alpha_tex: texture_2d<f32>;
@group(0) @binding(6) var alpha_samp: sampler;
// The stencil: rgb its colors, a how much paint passes.
@group(0) @binding(7) var stencil_tex: texture_2d<f32>;
struct StencilU {
    a: vec4<f32>,  // center (view px), half width, half height (view px)
    b: vec4<f32>,  // cos and sin of its rotation, on (1), unused
};
@group(0) @binding(8) var<uniform> st: StencilU;

fn stencil_on() -> bool {
    return st.b.z > 0.5;
}

// Where a view pixel falls on the stencil image (0..1 inside it).
fn stencil_uv(screen: vec2<f32>) -> vec2<f32> {
    let d = screen - st.a.xy;
    let q = vec2<f32>(d.x * st.b.x + d.y * st.b.y, -d.x * st.b.y + d.y * st.b.x);
    return q / (2.0 * max(st.a.zw, vec2<f32>(1e-3))) + 0.5;
}

// How much paint the stencil lets through at a view pixel (none outside the image).
fn stencil_at(screen: vec2<f32>) -> f32 {
    if (!stencil_on()) {
        return 1.0;
    }
    let t = stencil_uv(screen);
    if (any(t < vec2<f32>(0.0)) || any(t > vec2<f32>(1.0))) {
        return 0.0;
    }
    return textureSampleLevel(stencil_tex, alpha_samp, t, 0.0).a;
}

fn lin_depth(z: f32) -> f32 {
    let n = u.clip.x;
    let f = u.clip.y;
    return n * f / (f - z * (f - n));
}

// Fades paint out on surfaces turned away from the brush by more than the
// angle limit, so it doesn't smear at grazing angles.
fn facing(cos_angle: f32) -> f32 {
    let lim = u.proj.z;
    return smoothstep(lim, min(lim + 0.15, 1.0), cos_angle);
}

// Where a surface point lands on screen, if the 3D camera sees it (z = how
// squarely it faces the camera, 0 when hidden).
fn project(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let clip = u.view_proj * vec4<f32>(p, 1.0);
    if (clip.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0) {
        return vec3<f32>(0.0);
    }
    let screen = (ndc.xy * vec2<f32>(0.5, -0.5) + 0.5) * u.view.xy;
    let face = facing(dot(n, normalize(u.cam_pos.xyz - p)));
    if (face <= 0.0) {
        return vec3<f32>(0.0);
    }
    if (u.proj.y < 0.5) {
        let sp = clamp(vec2<i32>(screen), vec2<i32>(0), vec2<i32>(u.view.xy) - 1);
        let scene = textureLoad(depth_map, sp, 0);
        if (lin_depth(ndc.z) > lin_depth(scene) * 1.01 + 0.005) {
            return vec3<f32>(0.0);
        }
    }
    return vec3<f32>(screen, face);
}

// Brush falloff at `off` (in brush radii from the stamp center), with the tip
// image turned by the stamp angle.
fn falloff(off: vec2<f32>, angle: f32) -> f32 {
    let d = length(off);
    if (d >= 1.0) {
        return 0.0;
    }
    if (u.clip.z > 0.5) {
        let cs = vec2<f32>(cos(angle), sin(angle));
        let q = vec2<f32>(off.x * cs.x + off.y * cs.y, -off.x * cs.y + off.y * cs.x);
        return textureSampleLevel(alpha_tex, alpha_samp, q * 0.5 + 0.5, 0.0).r;
    }
    return 1.0 - smoothstep(u.brush.y, 1.0, d);
}

fn flow(s: Stamp) -> f32 {
    return u.brush.z * s.uv.z;
}

// Coverage this frame's stamps give a screen position.
fn coverage_screen(screen: vec2<f32>) -> f32 {
    var keep = 1.0;
    let count = u32(u.view.w);
    for (var i = 0u; i < count; i++) {
        let s = stamps[i];
        let fall = falloff((screen - s.screen.xy) / (u.brush.x * max(s.screen.z, 1e-3)), s.screen.w);
        keep *= 1.0 - clamp(fall * flow(s), 0.0, 1.0);
    }
    return 1.0 - keep;
}

// One disc lying on the surface: the texel's offset from the stamp center,
// measured in the stamp's tangent plane.
fn stamp_surface(s: Stamp, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let r = s.center.w;
    if (r <= 0.0) {
        return 0.0;
    }
    let d = p - s.center.xyz;
    let nc = s.normal.xyz;
    // A slab one radius thick, so paint can't reach the far side of a thin wall.
    if (abs(dot(d, nc)) > r) {
        return 0.0;
    }
    let face = facing(dot(n, nc));
    if (face <= 0.0) {
        return 0.0;
    }
    let x = s.tangent.xyz;
    let y = cross(x, nc);
    return clamp(falloff(vec2<f32>(dot(d, x), dot(d, y)) / r, s.screen.w) * face * flow(s), 0.0, 1.0);
}

// One disc in texture space.
fn stamp_uv(s: Stamp, uv: vec2<f32>) -> f32 {
    if (s.center.w <= 0.0) {
        return 0.0;
    }
    return clamp(falloff((uv - s.uv.xy) / max(s.normal.w, 1e-6), s.screen.w) * flow(s), 0.0, 1.0);
}

// Coverage of discs lying on the surface.
fn coverage_surface(p: vec3<f32>, n: vec3<f32>) -> f32 {
    var keep = 1.0;
    let count = u32(u.view.w);
    for (var i = 0u; i < count; i++) {
        keep *= 1.0 - stamp_surface(stamps[i], p, n);
    }
    return 1.0 - keep;
}

// Coverage of discs in texture space.
fn coverage_uv(uv: vec2<f32>) -> f32 {
    var keep = 1.0;
    let count = u32(u.view.w);
    for (var i = 0u; i < count; i++) {
        keep *= 1.0 - stamp_uv(stamps[i], uv);
    }
    return 1.0 - keep;
}

// A texel's view pixel in the 2D view (the screen is the texture).
fn view2d_px(uv: vec2<f32>) -> vec2<f32> {
    return u.view.xy * 0.5 + u.view2d.yz + (uv - 0.5) * u.view2d.x;
}

// The stencil for surface and UV stamps in the 3D view: read where the texel
// shows on screen; texels the camera doesn't see get none.
fn stencil_3d(p: vec3<f32>, c: vec2<i32>) -> f32 {
    if (!stencil_on()) {
        return 1.0;
    }
    let s = project(p, normalize(textureLoad(nrm_map, c, 0).xyz * 2.0 - 1.0));
    if (s.z <= 0.0) {
        return 0.0;
    }
    return stencil_at(s.xy);
}

// The stencil image's color at each texel the view shows (decals: the brush
// paints these colors instead of its own).
@fragment
fn fs_stencil_color(in: FsOut) -> @location(0) vec4<f32> {
    let c = vec2<i32>(in.pos.xy);
    let p = textureLoad(pos_map, c, 0);
    if (p.a < 0.5) {
        discard;
    }
    let uv = in.pos.xy / vec2<f32>(textureDimensions(pos_map));
    var screen: vec2<f32>;
    if (u.view.z > 0.5) {
        screen = view2d_px(uv);
    } else {
        let s = project(p.xyz, normalize(textureLoad(nrm_map, c, 0).xyz * 2.0 - 1.0));
        if (s.z <= 0.0) {
            discard;
        }
        screen = s.xy;
    }
    let t = clamp(stencil_uv(screen), vec2<f32>(0.0), vec2<f32>(1.0));
    return vec4<f32>(textureSampleLevel(stencil_tex, alpha_samp, t, 0.0).rgb, 1.0);
}

@fragment
fn fs_stamp(in: FsOut) -> @location(0) vec4<f32> {
    let c = vec2<i32>(in.pos.xy);
    let p = textureLoad(pos_map, c, 0);
    if (p.a < 0.5) {
        discard;
    }
    let dims = vec2<f32>(textureDimensions(pos_map));
    let uv = in.pos.xy / dims;
    var a = 0.0;
    if (u.view.z > 0.5) {
        // 2D view: the screen is the texture.
        let screen = view2d_px(uv);
        a = coverage_screen(screen) * stencil_at(screen);
    } else if (u.proj.x > 1.5) {
        a = coverage_uv(uv) * stencil_3d(p.xyz, c);
    } else {
        let n = normalize(textureLoad(nrm_map, c, 0).xyz * 2.0 - 1.0);
        if (u.proj.x > 0.5) {
            a = coverage_surface(p.xyz, n) * stencil_3d(p.xyz, c);
        } else {
            let s = project(p.xyz, n);
            if (s.z > 0.0) {
                a = coverage_screen(s.xy) * s.z * stencil_at(s.xy);
            }
            // Symmetry: a texel also takes paint where its mirror image, across
            // the mesh's center plane, is painted on screen. (The other
            // projections get mirrored stamps instead.)
            let axis = i32(u.brush.w);
            if (axis > 0) {
                // (Built with select: writing a vector element by a runtime index
                // doesn't compile on every backend.)
                let flip = select(vec3<f32>(1.0), vec3<f32>(-1.0), vec3<i32>(1, 2, 3) == vec3<i32>(axis));
                let m = project(p.xyz * flip, n * flip);
                if (m.z > 0.0) {
                    a = max(a, coverage_screen(m.xy) * m.z * stencil_at(m.xy));
                }
            }
        }
    }
    if (a <= 0.0) {
        discard;
    }
    return vec4<f32>(a, 0.0, 0.0, 1.0);
}
