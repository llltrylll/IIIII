//! Dead-pixel audit for one stationary screen stamp.
//!
//! The reference is computed on the CPU, independently of the GPU pipeline:
//! every texel whose center lies inside a UV triangle, inside the brush disc,
//! clearly facing the camera and reached first by a ray from the eye must get
//! paint. Texels hidden well behind other geometry must not.

use crate::app::{BrushProjection, resolve_stamps, screen_stroke_plan};
use crate::engine::{BrushPaint, Content, Engine, MatValues, StampUniform};
use crate::mesh::{Mesh, Primitive};
use crate::undo::{StrokeTarget, UndoStack};
use crate::viewport::{OrbitCam, ViewRenderer, ViewSettings};
use glam::{Vec2, Vec3};
use std::sync::Arc;

struct Case {
    mesh: Arc<Mesh>,
    yaw: f32,
    pitch: f32,
    dist: f32,
    res: u32,
    view: u32,
    radius: f32,
}

#[derive(Default, Clone, Copy)]
struct Audit {
    expected: usize,
    dead: usize,
    weak: usize,
    hidden: usize,
    leaked: usize,
}

fn audit(rs: &eframe::egui_wgpu::RenderState, case: &Case, name: &str) -> Audit {
    let mesh = case.mesh.clone();
    let bvh = crate::bvh::Bvh::from_mesh(&mesh);
    let gpu_mesh = crate::gpu::GpuMesh::new(&rs.device, &mesh);
    let cam = OrbitCam { yaw: case.yaw, pitch: case.pitch, dist: case.dist, target: Vec3::ZERO, fov_y: 38f32.to_radians() };
    let size = [case.view, case.view];
    let fsize = Vec2::splat(case.view as f32);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let mut views = ViewRenderer::new(rs);
    let mut engine = Engine::new(rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), case.res);
    let mut undo = UndoStack::default();
    engine.add_paint_layer(0, None, None, &mut undo);
    engine.composite();
    views.render_3d(rs, size, &[&engine], &env, &gpu_mesh, &cam, &ViewSettings::default(), None);

    let paint = BrushPaint {
        mat: MatValues { enabled: [true, false, false, false, false, false, false, false], color: [1.0, 0.02, 0.01], ..Default::default() },
        mask_value: 1.0,
        opacity: 1.0,
        erase: false,
        grain: [0.0; 4],
    };
    let center = fsize * 0.5;
    let raw = [([center.x, center.y, 1.0, 0.0], 1.0)];
    let stamps = resolve_stamps(&mesh, &bvh, 0..mesh.triangle_count() as u32, &cam, fsize, BrushProjection::Screen, 0, case.radius, &raw);
    let (near, far) = cam.clip_planes();
    let su = StampUniform {
        view_proj: cam.view_proj(1.0).to_cols_array_2d(),
        cam_pos: cam.eye().extend(1.0).to_array(),
        view: [fsize.x, fsize.y, 0.0, 0.0],
        view2d: [0.0; 4],
        brush: [case.radius, 0.99, 1.0, 0.0],
        clip: [near, far, 0.0, 0.0],
        proj: [BrushProjection::Screen as u32 as f32, 0.0, 85f32.to_radians().cos(), 0.0],
    };
    assert!(engine.begin_stroke(0, StrokeTarget::Content, paint.mat.enabled, false));
    let (region, candidates) = screen_stroke_plan(&mesh, &bvh, engine.triangles(), &cam, fsize, 0, case.radius, &stamps);
    engine.stroke_step_screen_culled(&gpu_mesh, &candidates, &stamps, su, views.view3d.paint_depth_view(), &paint, region);
    engine.end_stroke();
    engine.composite();
    let Content::Paint(channels) = &engine.layers[0].content else { panic!("expected paint layer") };
    let pixels = crate::gpu::read_texture(&rs.device, &rs.queue, channels[0].as_ref().expect("painted channel"));

    let res = case.res as usize;
    let vp = cam.view_proj(1.0);
    let inv = vp.inverse();
    let eye = cam.eye();
    // Distance to the first surface seen through a screen position.
    let first_hit = |screen: Vec2| -> Option<f32> {
        let ndc = Vec2::new(screen.x / fsize.x * 2.0 - 1.0, 1.0 - screen.y / fsize.y * 2.0);
        let target = inv.project_point3(Vec3::new(ndc.x, ndc.y, 0.5));
        bvh.raycast(eye, (target - eye).normalize()).map(|h| h.pos.distance(eye))
    };
    let mut result = Audit::default();
    let mut map = vec![0u8; res * res * 4];
    for tri in mesh.indices.chunks_exact(3) {
        let v = [0, 1, 2].map(|i| &mesh.vertices[tri[i] as usize]);
        let p = v.map(|v| Vec3::from_array(v.pos));
        let n = v.map(|v| Vec3::from_array(v.normal));
        let t = v.map(|v| Vec2::from_array(v.uv) * case.res as f32);
        let area = (t[1] - t[0]).perp_dot(t[2] - t[0]);
        if area.abs() < 1e-9 {
            continue;
        }
        let lo = t[0].min(t[1]).min(t[2]).floor().max(Vec2::ZERO);
        let hi = t[0].max(t[1]).max(t[2]).ceil().min(Vec2::splat(case.res as f32));
        for y in lo.y as usize..hi.y as usize {
            for x in lo.x as usize..hi.x as usize {
                let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let b1 = (c - t[0]).perp_dot(t[2] - t[0]) / area;
                let b2 = (t[1] - t[0]).perp_dot(c - t[0]) / area;
                let b0 = 1.0 - b1 - b2;
                if b0.min(b1).min(b2) < 1e-3 {
                    continue;
                }
                let world = p[0] * b0 + p[1] * b1 + p[2] * b2;
                let normal = (n[0] * b0 + n[1] * b1 + n[2] * b2).normalize_or_zero();
                let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
                let to_eye = (eye - world).normalize();
                let ndc = vp.project_point3(world);
                let screen = Vec2::new((ndc.x * 0.5 + 0.5) * fsize.x, (0.5 - ndc.y * 0.5) * fsize.y);
                if screen.distance(center) > case.radius * 0.85 || normal.dot(to_eye) < 0.3 || face.dot(to_eye).abs() < 0.2 {
                    continue;
                }
                let dist = world.distance(eye);
                // Rays one pixel around the texel tell silhouettes (where
                // fractional coverage is legitimate) from open surface.
                let around: Vec<Option<f32>> = [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
                    .iter()
                    .map(|&(dx, dy)| first_hit(screen + Vec2::new(dx, dy)))
                    .collect();
                let alpha = pixels[(y * res + x) * 4 + 3];
                let i = (y * res + x) * 4;
                if around.iter().all(|h| h.is_some_and(|d| d < dist - 0.06)) {
                    result.hidden += 1;
                    if alpha > 0 {
                        result.leaked += 1;
                        map[i..i + 4].copy_from_slice(&[255, 0, 255, 255]);
                    }
                } else if around[0].is_some_and(|d| d > dist - 0.002) && around.iter().all(|h| h.is_none_or(|d| d > dist - 0.04)) {
                    result.expected += 1;
                    let color = if alpha == 0 {
                        result.dead += 1;
                        [255, 0, 0, 255]
                    } else if alpha < 200 {
                        result.weak += 1;
                        [255, 180, 0, 255]
                    } else {
                        [60, 160, 60, 255]
                    };
                    map[i..i + 4].copy_from_slice(&color);
                }
            }
        }
    }
    let dir = std::path::Path::new("target/bake_test/brush_coverage");
    std::fs::create_dir_all(dir).unwrap();
    image::save_buffer(dir.join(format!("{name}.png")), &map, case.res, case.res, image::ExtendedColorType::Rgba8).unwrap();
    result
}

/// Flat-shaded quads with their own UV chart each: the hard creases of
/// low-poly hard-surface models.
fn quads(name: &str, faces: &[[Vec3; 4]]) -> Arc<Mesh> {
    let (mut positions, mut normals, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, q) in faces.iter().enumerate() {
        let base = positions.len() as u32;
        let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize();
        let x = i as f32 / faces.len() as f32;
        let w = 0.9 / faces.len() as f32;
        positions.extend_from_slice(q);
        normals.extend([n; 4]);
        uvs.extend([Vec2::new(x, 0.02), Vec2::new(x + w, 0.02), Vec2::new(x + w, 0.98), Vec2::new(x, 0.98)]);
        indices.extend([0, 1, 2, 0, 2, 3].map(|k| base + k));
    }
    Arc::new(Mesh::from_parts(name.into(), positions, Some(normals), uvs, indices))
}

/// Floor and back wall meeting at a concave right angle.
fn inner_corner() -> Arc<Mesh> {
    let v = Vec3::new;
    quads("inner corner", &[
        [v(-1.0, 0.0, 2.0), v(1.0, 0.0, 2.0), v(1.0, 0.0, 0.0), v(-1.0, 0.0, 0.0)],
        [v(-1.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(1.0, 2.0, 0.0), v(-1.0, 2.0, 0.0)],
    ])
}

/// Front, top and side of a box: convex right angles.
fn outer_corner() -> Arc<Mesh> {
    let v = Vec3::new;
    quads("outer corner", &[
        [v(-1.0, -1.0, 1.0), v(1.0, -1.0, 1.0), v(1.0, 1.0, 1.0), v(-1.0, 1.0, 1.0)],
        [v(-1.0, 1.0, 1.0), v(1.0, 1.0, 1.0), v(1.0, 1.0, -1.0), v(-1.0, 1.0, -1.0)],
        [v(1.0, -1.0, 1.0), v(1.0, -1.0, -1.0), v(1.0, 1.0, -1.0), v(1.0, 1.0, 1.0)],
    ])
}

#[test]
#[ignore]
fn single_stamp_has_no_dead_texels() {
    let rs = crate::preview_test::render_state();
    let meshes = [
        ("sphere", Arc::new(Primitive::Sphere.build())),
        ("cube", Arc::new(Primitive::RoundedCube.build())),
        ("torus", Arc::new(Primitive::Torus.build())),
        ("cylinder", Arc::new(Primitive::Cylinder.build())),
        ("ball", Arc::new(Primitive::MaterialBall.build())),
        ("plane", Arc::new(Primitive::Plane.build())),
        ("inner", inner_corner()),
        ("outer", outer_corner()),
    ];
    // yaw, pitch, camera distance, texture size, viewport size, brush radius
    let views: [(f32, f32, f32, u32, u32, f32); 7] = [
        (0.0, 0.0, 4.0, 1024, 900, 120.0),
        (0.6, 0.45, 4.0, 2048, 900, 80.0),
        (1.1, 0.9, 2.2, 1024, 900, 160.0),
        (0.3, 1.25, 4.0, 1024, 700, 120.0),
        (0.8, 0.35, 12.0, 1024, 900, 60.0),
        (0.5, 0.2, 1.6, 2048, 900, 200.0),
        (1.3, 0.12, 5.0, 1024, 800, 140.0),
    ];
    let mut total = Audit::default();
    let mut contact_dead = 0;
    for (mesh_name, mesh) in meshes {
        for (k, &(yaw, pitch, dist, res, view, radius)) in views.iter().enumerate() {
            let case = Case { mesh: mesh.clone(), yaw, pitch, dist, res, view, radius };
            let a = audit(&rs, &case, &format!("{mesh_name}_{k}"));
            println!(
                "  {mesh_name:8} view {k}: expected {:7}  dead {:6}  weak {:6}  hidden {:7}  leaked {:5}",
                a.expected, a.dead, a.weak, a.hidden, a.leaked
            );
            total.expected += a.expected;
            // The material ball's parts intersect: on a single-sample target a
            // texel on the contact line can be covered by the other part
            // within its own screen pixel.
            if mesh_name == "ball" {
                contact_dead += a.dead;
            } else {
                total.dead += a.dead;
            }
            total.weak += a.weak;
            total.hidden += a.hidden;
            total.leaked += a.leaked;
        }
    }
    println!("  ball contact line: dead {contact_dead}");
    println!(
        "  TOTAL: expected {} dead {} weak {} hidden {} leaked {}",
        total.expected, total.dead, total.weak, total.hidden, total.leaked
    );
    assert!(total.expected > 10_000, "the audit must cover a meaningful area");
    assert_eq!(total.dead, 0, "a stationary stamp left unpainted texels inside its visible area");
    assert!(contact_dead < 20, "too many holes where the material ball's parts intersect: {contact_dead}");
    assert_eq!(total.leaked, 0, "paint reached hidden surfaces");
}
