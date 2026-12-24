// Writes the current stroke into a paint layer (or mask) using the snapshot
// taken at stroke start as the base, so stroke opacity caps the build-up.
// Paint channels store (value, alpha) pairs; color stores rgb + alpha.

struct ApplyU {
    color: vec4<f32>,   // sRGB-encoded rgb, opacity
    rmh: vec4<f32>,     // roughness, metallic, height, mask value
    ch: vec4<f32>,      // channel enabled flags: color, roughness, metallic, height
    p: vec4<f32>,       // stroke opacity, erase, opacity channel enabled, unused
    g: vec4<f32>,       // grain strength (0 off), tiling, in uv (else tri-planar world), invert
    e: vec4<f32>,       // sRGB-encoded emission, emission channel enabled
    s: vec4<f32>,       // specular level, specular channel enabled, normal channel enabled (paints flat), unused
    k: vec4<f32>,       // mode (0 paint, 2 smear), source offset in UV
};

@group(0) @binding(0) var<uniform> u: ApplyU;
@group(0) @binding(1) var stroke: texture_2d<f32>;
@group(0) @binding(2) var b_color: texture_2d<f32>;
@group(0) @binding(3) var b_rough: texture_2d<f32>;
@group(0) @binding(4) var b_metal: texture_2d<f32>;
@group(0) @binding(5) var b_height: texture_2d<f32>;
@group(0) @binding(6) var pos_map: texture_2d<f32>;
@group(0) @binding(7) var nrm_map: texture_2d<f32>;
@group(0) @binding(8) var grain_tex: texture_2d<f32>;
@group(0) @binding(9) var grain_samp: sampler;
@group(0) @binding(10) var b_opacity: texture_2d<f32>;
@group(0) @binding(11) var b_emission: texture_2d<f32>;
@group(0) @binding(12) var b_normal: texture_2d<f32>;
@group(0) @binding(13) var b_spec: texture_2d<f32>;


// Bilinear read at a texel position (texel centers are integer positions).
// Smear offsets are continuous in UV space, so nearest textureLoad leaves
// visible stepping at diagonal/slow strokes.
fn bilerp(t: texture_2d<f32>, q: vec2<f32>) -> vec4<f32> {
    let hi = vec2<i32>(textureDimensions(t)) - 1;
    let f = q - floor(q);
    let i = vec2<i32>(floor(q));
    let a = textureLoad(t, clamp(i, vec2<i32>(0), hi), 0);
    let b = textureLoad(t, clamp(i + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
    let c = textureLoad(t, clamp(i + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
    let d = textureLoad(t, clamp(i + vec2<i32>(1, 1), vec2<i32>(0), hi), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn smear_source(t: texture_2d<f32>, c: vec2<i32>) -> vec4<f32> {
    return bilerp(t, vec2<f32>(c) + u.k.yz * vec2<f32>(textureDimensions(t)));
}

// Mix value/coverage pairs by coverage. Empty texels contribute no color,
// rather than pulling the painted value toward black.
fn smear2(base: vec2<f32>, source: vec2<f32>, amount: f32) -> vec2<f32> {
    let coverage = mix(base.y, source.y, amount);
    if (coverage < 1e-5) {
        return vec2<f32>(source.x, 0.0);
    }
    return vec2<f32>(mix(base.x * base.y, source.x * source.y, amount) / coverage, coverage);
}

fn smear4(base: vec4<f32>, source: vec4<f32>, amount: f32) -> vec4<f32> {
    let coverage = mix(base.a, source.a, amount);
    if (coverage < 1e-5) {
        return vec4<f32>(source.rgb, 0.0);
    }
    return vec4<f32>(mix(base.rgb * base.a, source.rgb * source.a, amount) / coverage, coverage);
}

fn grain_at(q: vec2<f32>) -> f32 {
    return textureSampleLevel(grain_tex, grain_samp, q, 0.0).r;
}

// Brush grain: a texture fixed to the surface that caps how much paint each
// texel takes, so strokes build up a broken, textured look (scratchy, dusty,
// chipped) instead of a flat one. Tri-planar in world space, or in UV space
// for the UV projection.
fn grain(c: vec2<i32>) -> f32 {
    if (u.g.x <= 0.0) {
        return 1.0;
    }
    var v: f32;
    if (u.g.z > 0.5) {
        let uv = (vec2<f32>(c) + 0.5) / vec2<f32>(textureDimensions(stroke));
        v = grain_at(uv * u.g.y);
    } else {
        let p = textureLoad(pos_map, c, 0).xyz * u.g.y;
        let n = textureLoad(nrm_map, c, 0).xyz * 2.0 - 1.0;
        var w = pow(abs(n), vec3<f32>(4.0));
        w /= max(w.x + w.y + w.z, 1e-4);
        v = grain_at(vec2<f32>(p.z, -p.y)) * w.x + grain_at(p.xz) * w.y + grain_at(vec2<f32>(p.x, -p.y)) * w.z;
    }
    if (u.g.w > 0.5) {
        v = 1.0 - v;
    }
    return mix(1.0, v, u.g.x);
}

fn over(base: vec2<f32>, v: f32, m: f32, erase: bool) -> vec2<f32> {
    if (erase) {
        return vec2<f32>(base.x, base.y * (1.0 - m));
    }
    let a = m + base.y * (1.0 - m);
    if (a < 1e-5) {
        return vec2<f32>(v, 0.0);
    }
    return vec2<f32>((v * m + base.x * base.y * (1.0 - m)) / a, a);
}

struct PaintOut {
    @location(0) color: vec4<f32>,
    @location(1) rough: vec4<f32>,
    @location(2) metal: vec4<f32>,
    @location(3) height: vec4<f32>,
    @location(4) opacity: vec4<f32>,
    @location(5) emission: vec4<f32>,
    @location(6) normal: vec4<f32>,
    @location(7) spec: vec4<f32>,
};

// A color channel's (rgb, coverage) with `v` laid over it by `m` (or erased).
fn over_rgb(b: vec4<f32>, v: vec3<f32>, m: f32, erase: bool) -> vec4<f32> {
    if (erase) {
        return vec4<f32>(b.rgb, b.a * (1.0 - m));
    }
    let a = m + b.a * (1.0 - m);
    if (a > 1e-5) {
        return vec4<f32>((v * m + b.rgb * b.a * (1.0 - m)) / a, a);
    }
    return vec4<f32>(v, a);
}


 // Repair isolated screen-brush coverage gaps after UV rasterization.
 // Original island texels have position alpha 1; dilated padding stays below 0.9.
 // Neighbours must also be original island texels with a similar surface normal.
 fn effective_stroke(c: vec2<i32>) -> f32 {
     let center = textureLoad(stroke, c, 0).r;
     if (u.k.w < 0.5 || center > 1e-4) {
         return center;
     }
     let dimensions = vec2<i32>(textureDimensions(stroke));
     let center_pos = textureLoad(pos_map, c, 0);
     if (center_pos.a < 0.9) {
         return center;
     }
     let center_normal = normalize(textureLoad(nrm_map, c, 0).xyz * 2.0 - 1.0);
     var coverage_sum = 0.0;
     var neighbours = 0u;
     for (var y = -1; y <= 1; y++) {
         for (var x = -1; x <= 1; x++) {
             if (x == 0 && y == 0) { continue; }
             let q = c + vec2<i32>(x, y);
             if (any(q < vec2<i32>(0)) || any(q >= dimensions)) { continue; }
             let neighbour_coverage = textureLoad(stroke, q, 0).r;
             if (neighbour_coverage <= 1e-4) { continue; }
             let neighbour_pos = textureLoad(pos_map, q, 0);
             if (neighbour_pos.a < 0.9) { continue; }
             let neighbour_normal = normalize(textureLoad(nrm_map, q, 0).xyz * 2.0 - 1.0);
             if (dot(center_normal, neighbour_normal) >= 0.82) {
                 coverage_sum += neighbour_coverage;
                 neighbours += 1u;
             }
         }
     }
     if (neighbours >= 5u) {
         return coverage_sum / f32(neighbours);
     }
     return center;
 }
 
@fragment
fn fs_paint(in: FsOut) -> PaintOut {
    let c = vec2<i32>(in.pos.xy);
    let m = effective_stroke(c) * u.p.x * grain(c);
    let erase = u.p.y > 0.5;
    var out: PaintOut;
    if (u.ch.x > 0.5) {
        let base = textureLoad(b_color, c, 0);
        if (u.k.x > 1.5) {
            out.color = smear4(base, smear_source(b_color, c), m);
        } else {
            out.color = over_rgb(base, u.color.rgb, m, erase);
        }
    }
    if (u.e.w > 0.5) {
        let base = textureLoad(b_emission, c, 0);
        if (u.k.x > 1.5) {
            out.emission = smear4(base, smear_source(b_emission, c), m);
        } else {
            out.emission = over_rgb(base, u.e.rgb, m, erase);
        }
    }
    if (u.ch.y > 0.5) {
        let base = textureLoad(b_rough, c, 0).rg;
        if (u.k.x > 1.5) {
            out.rough = vec4<f32>(smear2(base, smear_source(b_rough, c).rg, m), 0.0, 0.0);
        } else {
            out.rough = vec4<f32>(over(base, u.rmh.x, m, erase), 0.0, 0.0);
        }
    }
    if (u.ch.z > 0.5) {
        let base = textureLoad(b_metal, c, 0).rg;
        if (u.k.x > 1.5) {
            out.metal = vec4<f32>(smear2(base, smear_source(b_metal, c).rg, m), 0.0, 0.0);
        } else {
            out.metal = vec4<f32>(over(base, u.rmh.y, m, erase), 0.0, 0.0);
        }
    }
    if (u.ch.w > 0.5) {
        let base = textureLoad(b_height, c, 0).rg;
        if (u.k.x > 1.5) {
            out.height = vec4<f32>(smear2(base, smear_source(b_height, c).rg, m), 0.0, 0.0);
        } else {
            out.height = vec4<f32>(over(base, u.rmh.z, m, erase), 0.0, 0.0);
        }
    }
    if (u.p.z > 0.5) {
        let base = textureLoad(b_opacity, c, 0).rg;
        if (u.k.x > 1.5) {
            out.opacity = vec4<f32>(smear2(base, smear_source(b_opacity, c).rg, m), 0.0, 0.0);
        } else {
            out.opacity = vec4<f32>(over(base, u.color.w, m, erase), 0.0, 0.0);
        }
    }
    if (u.s.z > 0.5) {
        let base = textureLoad(b_normal, c, 0);
        if (u.k.x > 1.5) {
            out.normal = smear4(base, smear_source(b_normal, c), m);
        } else {
            // A brush lays flat normals: it smooths away the layer's normal detail.
            out.normal = over_rgb(base, vec3<f32>(0.5, 0.5, 1.0), m, erase);
        }
    }
    if (u.s.y > 0.5) {
        let base = textureLoad(b_spec, c, 0).rg;
        if (u.k.x > 1.5) {
            out.spec = vec4<f32>(smear2(base, smear_source(b_spec, c).rg, m), 0.0, 0.0);
        } else {
            out.spec = vec4<f32>(over(base, u.s.x, m, erase), 0.0, 0.0);
        }
    }
    return out;
}

@fragment
fn fs_mask(in: FsOut) -> @location(0) vec4<f32> {
    let c = vec2<i32>(in.pos.xy);
    let m = effective_stroke(c) * u.p.x * grain(c);
    let base = textureLoad(b_color, c, 0).r;
    if (u.k.x > 1.5) {
        // Mask paint is a single-channel R8 target.
        return vec4<f32>(mix(base, smear_source(b_color, c).r, m), 0.0, 0.0, 1.0);
    }
    let target_value = select(u.rmh.w, 0.0, u.p.y > 0.5);
    return vec4<f32>(mix(base, target_value, m), 0.0, 0.0, 1.0);
}
