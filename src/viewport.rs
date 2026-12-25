//! Offscreen viewport rendering (3D PBR view and 2D UV view) into textures
//! that egui displays.

use crate::engine::Engine;
use crate::environment::{Environment, RADIANCE_MIPS, env_sampler};
use crate::gpu::{self, GpuMesh, Tex};
use crate::post::{HDR_FORMAT, PostFx, PostSettings};
use eframe::{egui, egui_wgpu, wgpu};
use glam::{Mat4, Vec2, Vec3, Vec4};

pub const NEAR: f32 = 0.02;
pub const FAR: f32 = 100.0;
const MSAA: u32 = 4;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Camera orbit distance is no longer tied to a small fixed 40-unit ceiling.
pub const CAMERA_MIN_DISTANCE: f32 = 0.001;
pub const CAMERA_MAX_DISTANCE: f32 = 1_000_000.0;
pub const MAX_POINT_LIGHTS: usize = 8;
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// What the viewports display. Discriminants match `shade()` in view.wgsl;
/// `Map(i)` shows baked map `engine::MAPS[i]`, `Custom(id)` a custom bake map.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode {
    Material,
    BaseColor,
    Roughness,
    Metallic,
    Height,
    Opacity,
    Emission,
    Specular,
    Normal,
    Map(usize),
    Custom(u32),
    WorldNormal,
    Position,
    MissedRays,
    /// Raw 0..1 directional-key shadow visibility (black = shadow, white = lit).
    ShadowVisibility,
}

impl ViewMode {
    pub const CHANNELS: [ViewMode; 9] = [
        ViewMode::Material,
        ViewMode::BaseColor,
        ViewMode::Roughness,
        ViewMode::Metallic,
        ViewMode::Height,
        ViewMode::Opacity,
        ViewMode::Emission,
        ViewMode::Specular,
        ViewMode::Normal,
    ];

    pub fn all() -> Vec<ViewMode> {
        let mut v = Self::CHANNELS.to_vec();
        v.extend((0..crate::engine::MAPS.len()).map(ViewMode::Map));
        v.extend([ViewMode::WorldNormal, ViewMode::Position, ViewMode::MissedRays, ViewMode::ShadowVisibility]);
        v
    }

    pub fn index(self) -> u32 {
        match self {
            ViewMode::Material => 0,
            ViewMode::BaseColor => 1,
            ViewMode::Roughness => 2,
            ViewMode::Metallic => 3,
            ViewMode::Height => 4,
            ViewMode::Opacity => 23,
            ViewMode::Emission => 24,
            ViewMode::Specular => 25,
            ViewMode::Normal => 5,
            ViewMode::Map(i) => 6 + i as u32,
            // Which custom map rides in the globals (see `base_globals`).
            ViewMode::Custom(_) => 22,
            ViewMode::WorldNormal => 19,
            ViewMode::Position => 20,
            ViewMode::MissedRays => 21,
            ViewMode::ShadowVisibility => 26,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ViewMode::Material => "Material",
            ViewMode::BaseColor => "Base Color",
            ViewMode::Roughness => "Roughness",
            ViewMode::Metallic => "Metallic",
            ViewMode::Height => "Height",
            ViewMode::Opacity => "Opacity",
            ViewMode::Emission => "Emission",
            ViewMode::Specular => "Specular",
            ViewMode::Normal => "Normal (final)",
            ViewMode::Map(i) => crate::engine::MAPS[i].name,
            // The app names it after the map (see `PainterApp::mode_name`).
            ViewMode::Custom(_) => "Custom map",
            ViewMode::WorldNormal => "World Space Normal",
            ViewMode::Position => "Position",
            ViewMode::MissedRays => "Missed Rays",
            ViewMode::ShadowVisibility => "Shadow Visibility",
        }
    }
}

/// Right-handed perspective with [0, 1] depth (wgpu convention).
fn perspective_rh(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y * 0.5).tan();
    let r = far / (near - far);
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * near, 0.0),
    )
}

fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

#[derive(Clone, Copy, PartialEq)]
pub struct OrbitCam {
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub target: Vec3,
    pub fov_y: f32,
}

impl Default for OrbitCam {
    fn default() -> Self {
        Self { yaw: 0.6, pitch: 0.35, dist: 5.2, target: Vec3::ZERO, fov_y: 38f32.to_radians() }
    }
}

impl OrbitCam {
    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + Vec3::new(cp * sy, sp, cp * cy) * self.dist
    }
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let (near, far) = self.clip_planes();
        let fov = self.fov_y.clamp(10.0_f32.to_radians(), 120.0_f32.to_radians());
        perspective_rh(fov, aspect.max(1e-3), near, far) * look_at_rh(self.eye(), self.target, Vec3::Y)
    }

    /// Keeps clipping precision useful both for close surface inspection and
    /// for orbiting far beyond the old 40-unit ceiling.
    pub fn clip_planes(&self) -> (f32, f32) {
        let distance = if self.dist.is_finite() { self.dist.max(CAMERA_MIN_DISTANCE) } else { 5.2 };
        // Avoid shrinking the near plane too aggressively at ordinary
        // working distances: that wastes depth precision and encourages
        // z-fighting. Keep a smaller floor for close-up inspection.
        let near = (distance * 0.005).clamp(0.0001, CAMERA_MAX_DISTANCE * 0.0005);
        // Keep the ordinary scene's far plane at the historical FAR value;
        // only extend it when the camera actually needs a longer view.
        // Preserve the old 100-unit view at normal distances, but shorten
        // the far plane for extreme close-ups so far/near stays bounded.
        let far = (distance * 4.0).max(FAR).min(near * 10_000.0);
        (near, far.max(near + 1.0))
    }

    pub fn set_distance(&mut self, distance: f32) {
        if distance.is_finite() {
            self.dist = distance.clamp(CAMERA_MIN_DISTANCE, CAMERA_MAX_DISTANCE);
        }
    }

    /// Aim at the actual normalized mesh bounds and fit the entire bounding
    /// sphere inside the narrower viewport axis. This replaces the old fixed
    /// origin reset, which could leave imported projects looking into empty space.
    pub fn frame_bounds(&mut self, bounds_min: Vec3, bounds_max: Vec3, aspect: f32) {
        if !bounds_min.is_finite() || !bounds_max.is_finite() || !aspect.is_finite() {
            return;
        }
        let lo = bounds_min.min(bounds_max);
        let hi = bounds_min.max(bounds_max);
        let center = (lo + hi) * 0.5;
        let radius = ((hi - lo) * 0.5).length().max(0.05);
        let fov = self.fov_y.clamp(10.0_f32.to_radians(), 120.0_f32.to_radians());
        let half_vertical = fov * 0.5;
        let half_horizontal = (half_vertical.tan() * aspect.max(0.1)).atan();
        let half_fov = half_vertical.min(half_horizontal).max(0.05);
        let distance = radius * 1.14 / half_fov.sin();
        if !center.is_finite() || !distance.is_finite() {
            return;
        }
        self.target = center;
        self.fov_y = fov;
        self.set_distance(distance);
    }

    pub fn basis(&self) -> (Vec3, Vec3) {
        let fwd = (self.target - self.eye()).normalize();
        let right = fwd.cross(Vec3::Y).normalize();
        (right, right.cross(fwd))
    }

    /// Rotate in first-person mode without moving the camera position.
    /// Sensitivity follows the vertical FOV so screen-space look speed is
    /// consistent as the camera lens changes. A per-frame angular cap rejects
    /// large cursor-lock/warp deltas instead of snapping the view.
    pub fn walk_look(&mut self, delta: Vec2, sensitivity: f32) {
        if !delta.is_finite() || !sensitivity.is_finite() {
            return;
        }
        let eye = self.eye();
        let reference_fov = 38.0_f32.to_radians();
        let fov = if self.fov_y.is_finite() {
            self.fov_y.clamp(10.0_f32.to_radians(), 120.0_f32.to_radians())
        } else {
            reference_fov
        };
        let fov_scale = (fov * 0.5).tan() / (reference_fov * 0.5).tan();
        const MAX_LOOK_STEP_RADIANS: f32 = 0.22;
        let yaw_delta = (delta.x * sensitivity * fov_scale).clamp(
            -MAX_LOOK_STEP_RADIANS,
            MAX_LOOK_STEP_RADIANS,
        );
        let pitch_delta = (delta.y * sensitivity * fov_scale).clamp(
            -MAX_LOOK_STEP_RADIANS,
            MAX_LOOK_STEP_RADIANS,
        );

        self.yaw -= yaw_delta;
        self.pitch = (self.pitch + pitch_delta).clamp(-1.55, 1.55);
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let forward = Vec3::new(-cp * sy, -sp, -cp * cy);
        self.target = eye + forward * self.dist;
    }

    /// Re-anchor the orbit pivot while preserving the camera's current eye.
    /// Used after first-person navigation and when the user explicitly picks a
    /// new orbit focus with Alt+double-click.
    pub fn focus_on(&mut self, focus: Vec3) {
        if !focus.is_finite() {
            return;
        }
        let eye = self.eye();
        let offset = eye - focus;
        let distance = offset.length();
        if !distance.is_finite() || distance < CAMERA_MIN_DISTANCE {
            return;
        }

        let direction = offset / distance;
        self.yaw = direction.x.atan2(direction.z);
        self.pitch = direction.y.clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55);
        // Keep the exact eye-to-focus distance. Clamping here would teleport
        // the camera whenever a picked focus lies outside the orbit range.
        self.set_distance(distance);
        self.target = focus;
    }

    /// Move in first-person mode: WASD on the horizontal plane, E/Q vertically.
    pub fn walk_move(&mut self, forward: f32, right: f32, vertical: f32, dt: f32, speed: f32) {
        let look = (self.target - self.eye()).normalize_or_zero();
        let forward_dir = Vec3::new(look.x, 0.0, look.z).normalize_or_zero();
        let right_dir = forward_dir.cross(Vec3::Y).normalize_or_zero();
        let mut movement = forward_dir * forward + right_dir * right + Vec3::Y * vertical;
        if movement.length_squared() > 1.0 {
            movement = movement.normalize();
        }
        self.target += movement * (speed * dt.max(0.0));
    }

    /// World-space ray through a pixel of a viewport of `size` pixels.
    pub fn ray(&self, px: Vec2, size: Vec2) -> (Vec3, Vec3) {
        let ndc = Vec2::new(px.x / size.x * 2.0 - 1.0, 1.0 - px.y / size.y * 2.0);
        let inv = self.view_proj(size.x / size.y).inverse();
        let far = inv.project_point3(ndc.extend(1.0));
        let eye = self.eye();
        (eye, (far - eye).normalize())
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Cam2d {
    /// Pixels per UV unit.
    pub zoom: f32,
    /// Pixel offset of the UV square center from the view center.
    pub pan: Vec2,
}

impl Default for Cam2d {
    fn default() -> Self {
        Self { zoom: 0.0, pan: Vec2::ZERO }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Background {
    /// The environment HDRI, optionally blurred.
    Environment,
    Color,
    /// Nothing behind the model (thumbnails, renders for compositing).
    Transparent,
}

impl Background {
    pub const ALL: [Background; 3] = [Background::Environment, Background::Color, Background::Transparent];

    pub fn name(self) -> &'static str {
        match self {
            Background::Environment => "Environment",
            Background::Color => "Solid color",
            Background::Transparent => "Transparent",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PointLight {
    pub on: bool,
    pub position: Vec3,
    pub color: [f32; 3],
    /// Radiant intensity scale for the physically attenuated point source.
    pub intensity: f32,
    /// The light fades smoothly to zero at this world-space radius.
    pub range: f32,
}

impl PointLight {
    pub fn new(position: Vec3) -> Self {
        Self { on: true, position, color: [1.0, 0.94, 0.86], intensity: 28.0, range: 6.0 }
    }
}

impl Default for PointLight {
    fn default() -> Self {
        Self::new(Vec3::new(2.0, 2.0, 2.0))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ViewSettings {
    /// Display mode for the 3D material viewport.
    pub mode: ViewMode,
    /// Independent display mode for the 2D UV viewport.
    pub uv_mode: ViewMode,
    pub exposure: f32,
    pub env_rotation: f32,
    /// Strength of the environment lighting.
    pub env_intensity: f32,
    pub background: Background,
    /// 0 sharp .. 1 fully blurred environment backdrop.
    pub bg_blur: f32,
    pub bg_intensity: f32,
    /// Linear RGB.
    pub bg_color: [f32; 3],
    pub height_strength: f32,
    pub show_wire: bool,
    /// Mesh wireframe over the 3D view.
    pub show_wire_3d: bool,
    /// UV seams over the 3D view.
    pub show_seams_3d: bool,
    /// UV seams (island borders) in the 2D view.
    pub show_seams_2d: bool,
    /// Opacity of the 2D view's polygon edges.
    pub uv_wire_opacity: f32,
    pub use_baked_normal: bool,
    /// How much the baked ambient occlusion darkens the 3D view's lighting
    /// (display only: bakes and exports keep the full map).
    pub ao_strength: f32,
    /// How bright emission shows in the 3D view and the path tracer
    /// (display only: exports keep the 0-1 emission color).
    pub emission: f32,
    pub post: PostSettings,
    pub key: KeyLight,
    /// Additional local point sources; a fixed-size array keeps viewport
    /// settings cheap to copy and straightforward to cache.
    pub point_lights: [PointLight; MAX_POINT_LIGHTS],
    pub point_light_count: usize,
    /// Temporary interaction preview: render only this light, without its
    /// specular lobe, while the user drags or edits it. None renders all lights.
    pub point_light_preview: Option<usize>,
}

/// A directional key light with shadows, on top of the environment. Its
/// direction turns with the environment rotation.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct KeyLight {
    pub on: bool,
    /// Degrees around the up axis.
    pub azimuth: f32,
    /// Degrees above the horizon.
    pub elevation: f32,
    pub intensity: f32,
    /// Linear RGB.
    pub color: [f32; 3],
}

impl Default for KeyLight {
    fn default() -> Self {
        Self { on: true, azimuth: 40.0, elevation: 45.0, intensity: 2.2, color: [1.0, 0.96, 0.9] }
    }
}

impl KeyLight {
    /// Unit direction toward the light, with the environment's rotation.
    pub fn direction(&self, env_rotation: f32) -> Vec3 {
        let (az, el) = ((self.azimuth.to_radians() + env_rotation), self.elevation.to_radians());
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize()
    }
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            mode: ViewMode::Material,
            uv_mode: ViewMode::BaseColor,
            exposure: 1.0,
            env_rotation: 0.0,
            env_intensity: 1.0,
            background: Background::Environment,
            bg_blur: 0.6,
            bg_intensity: 0.55,
            bg_color: [0.05, 0.05, 0.055],
            height_strength: 1.0,
            show_wire: true,
            show_wire_3d: false,
            show_seams_3d: false,
            show_seams_2d: true,
            uv_wire_opacity: 0.45,
            use_baked_normal: true,
            ao_strength: 0.6,
            emission: 2.0,
            post: PostSettings::default(),
            key: KeyLight::default(),
            point_lights: [PointLight::default(); MAX_POINT_LIGHTS],
            point_light_count: 0,
            point_light_preview: None,
        }
    }
}

/// A vertex of a 3D view overlay: world position and sRGB color with alpha.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OverlayVertex {
    pub pos: [f32; 3],
    pub color: [u8; 4],
}

/// Parameters for the vertex-ID overlay. The fragment shader evaluates the
/// same interpolated color and tolerance as the texture compositor.
#[derive(Clone, Copy)]
struct VertexIdOverlayMask {
    id_color: [f32; 4],
    id_more: [[f32; 4]; 7],
}

impl VertexIdOverlayMask {
    fn new(ids: &[[f32; 3]], tolerance: f32) -> Self {
        let mut id_color = [0.0; 4];
        id_color[3] = tolerance.max(1e-3);
        if let Some(first) = ids.first() {
            id_color[..3].copy_from_slice(first);
        }
        let mut id_more = [[0.0; 4]; 7];
        for (slot, color) in id_more.iter_mut().zip(ids.iter().skip(1)) {
            slot[..3].copy_from_slice(color);
            slot[3] = 1.0;
        }
        Self { id_color, id_more }
    }
}

/// Independent overlays drawn over the 3D view.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OverlaySlot {
    /// Bake cage preview.
    Cage = 0,
    /// Imported per-corner vertex colors for the ID-map preview.
    VertexColors = 1,
    /// Polygon fill: the faces under the cursor (drawn over the ID preview).
    Selection = 2,
}

/// Triangles and lines of one overlay slot.
#[derive(Default)]
struct OverlayBuffers {
    tris: Option<(wgpu::Buffer, u32)>,
    lines: Option<(wgpu::Buffer, u32)>,
}

/// Geometry drawn over the 3D view, owned by the app so every renderer
/// (viewport, MCP renders) shows the same.
#[derive(Default)]
pub struct Overlays {
    slots: [OverlayBuffers; 3],
    vertex_id_mask: Option<VertexIdOverlayMask>,
    /// Changes only when overlay geometry or its mask parameters are replaced or removed.
    generation: u64,
}

impl Overlays {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn set_geometry(&mut self, device: &wgpu::Device, slot: OverlaySlot, tris: &[OverlayVertex], lines: &[OverlayVertex]) {
        use wgpu::util::DeviceExt;
        let upload = |label, v: &[OverlayVertex]| {
            (!v.is_empty()).then(|| {
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(v),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                (buffer, v.len() as u32)
            })
        };
        self.slots[slot as usize] = OverlayBuffers {
            tris: upload("overlay tris", tris),
            lines: upload("overlay lines", lines),
        };
    }

    /// Replaces ordinary overlay geometry. The Vertex Colors slot uses the
    /// standard sRGB-color shader unless the dedicated ID-mask setter is used.
    pub fn set(&mut self, device: &wgpu::Device, slot: OverlaySlot, tris: &[OverlayVertex], lines: &[OverlayVertex]) {
        self.set_geometry(device, slot, tris, lines);
        if slot == OverlaySlot::VertexColors {
            self.vertex_id_mask = None;
        }
        self.generation = self.generation.wrapping_add(1);
    }

    /// Replaces the vertex-color overlay with an exact per-fragment ID preview.
    /// Raw corner colors are interpolated first; the shader then performs the
    /// same color-distance test as the baked texture mask.
    pub fn set_vertex_id_mask(
        &mut self,
        device: &wgpu::Device,
        tris: &[OverlayVertex],
        ids: &[[f32; 3]],
        tolerance: f32,
    ) {
        self.set_geometry(device, OverlaySlot::VertexColors, tris, &[]);
        self.vertex_id_mask = Some(VertexIdOverlayMask::new(ids, tolerance));
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn clear(&mut self, slot: OverlaySlot) {
        let had_mask = slot == OverlaySlot::VertexColors && self.vertex_id_mask.is_some();
        if self.is_set(slot) || had_mask {
            self.slots[slot as usize] = OverlayBuffers::default();
            if slot == OverlaySlot::VertexColors {
                self.vertex_id_mask = None;
            }
            self.generation = self.generation.wrapping_add(1);
        }
    }

    pub fn is_set(&self, slot: OverlaySlot) -> bool {
        let s = &self.slots[slot as usize];
        s.tris.is_some() || s.lines.is_some()
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    light: [f32; 4],
    params: [f32; 4],
    view2d: [f32; 4],
    size: [f32; 4],
    extra: [f32; 4],
    bmin: [f32; 4],
    bsize: [f32; 4],
    bg: [f32; 4],
    bg2: [f32; 4],
    light_vp: [[f32; 4]; 4],
    sun: [f32; 4],
    sun_c: [f32; 4],
    clip: [f32; 4],
    /// Two vec4 slots per point light: position/intensity and color/range.
    point_lights: [[f32; 4]; MAX_POINT_LIGHTS * 2],
    /// Vertex-ID overlay test, kept identical to the texture compositor.
    id_color: [f32; 4],
    id_more: [[f32; 4]; 7],
}

/// OpenGL adapters commonly expose only 16 sampled fragment textures.
/// OpenGL exposes fewer sampled fragment textures. Its directional shadow
/// depth is packed into the existing world-position binding for Material and
/// Shadow Visibility modes.
fn view_shader_source(gl_depth_color: bool, manual_srgb_decode: bool) -> String {
    let mut source = include_str!("shaders/view.wgsl").to_owned();
    if !gl_depth_color {
        return source;
    }

    const SHADOW_MAP: &str = "@group(0) @binding(16) var shadow_map: texture_depth_2d;\n";
    const SHADOW_SAMPLER: &str = "@group(0) @binding(17) var shadow_samp: sampler_comparison;\n";
    assert_eq!(source.matches(SHADOW_MAP).count(), 1, "view shadow map binding must remain unique");
    assert_eq!(source.matches(SHADOW_SAMPLER).count(), 1, "view shadow sampler binding must remain unique");
    source = source.replacen(SHADOW_MAP, "", 1);
    source = source.replacen(SHADOW_SAMPLER, "", 1);

    // Only adapters without alternate view-format support need shader-side
    // sRGB decoding; GL drivers that do support the views keep hardware decode.
    if manual_srgb_decode {
        // `gpu::shader` prepends common.wgsl, which already defines srgb_to_linear.
        const ALBEDO_ASSIGN: &str = "        s.albedo = col.rgb;\n";
        const EMISSION_ASSIGN: &str = "        s.emission = textureSampleLevel(t_emission, samp, uv, 0.0).rgb;\n";
        assert_eq!(source.matches(ALBEDO_ASSIGN).count(), 1, "viewport albedo sample must remain unique");
        assert_eq!(source.matches(EMISSION_ASSIGN).count(), 1, "viewport emission sample must remain unique");
        source = source.replacen(ALBEDO_ASSIGN, "        s.albedo = srgb_to_linear(col.rgb);\n", 1);
        source = source.replacen(
            EMISSION_ASSIGN,
            "        s.emission = srgb_to_linear(textureSampleLevel(t_emission, samp, uv, 0.0).rgb);\n",
            1,
        );
    }

    const SHADOW_START: &str = "fn key_shadow(p: vec3<f32>, gn: vec3<f32>) -> f32 {";
    const SHADOW_END: &str = "\n}\n\n// GGX specular and Lambert diffuse from a directional light.";
    let start = source.find(SHADOW_START).expect("key shadow function must exist");
    let tail = &source[start..];
    let end = tail.find(SHADOW_END).expect("key shadow function terminator must exist") + 2;
    let packed_shadow = r#"fn key_shadow(p: vec3<f32>, gn: vec3<f32>) -> f32 {
    // Custom graph previews keep the real world-position map in this slot.
    // Shadow Visibility uses the built-in diagnostic shader, so it must still
    // sample the packed map even when a custom graph is loaded.
    if (g.bg2.w > 0.5 && i32(g.params.x) != 26) {
        return 1.0;
    }
    let dimensions = textureDimensions(t_wpos);
    let light_dir = normalize(g.sun.xyz);
    let slope = 1.0 - clamp(dot(gn, light_dir), 0.0, 1.0);
    let q = g.light_vp * vec4<f32>(p + gn * (0.004 + 0.01 * slope), 1.0);
    let ndc = q.xyz / q.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let base = vec2<i32>(uv * vec2<f32>(dimensions));
    let max_coord = vec2<i32>(dimensions) - 1;
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let coord = clamp(base + vec2<i32>(x, y), vec2<i32>(0), max_coord);
            let encoded = textureLoad(t_wpos, coord, 0).rgb;
            let bytes = vec3<u32>(round(clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0));
            let packed = (bytes.x << 16u) | (bytes.y << 8u) | bytes.z;
            let stored_depth = f32(packed) / 16777215.0;
            lit += select(0.0, 1.0, ndc.z <= stored_depth + 0.0008);
        }
    }
    return lit / 9.0;
}"#;
    source.replace_range(start..start + end, packed_shadow);
    source
}

const SHADOW_SIZE: u32 = 2048;

/// The 3D view renders scene-linear HDR with MSAA, resolves it, and post
/// writes the displayed image; the 2D view draws straight to the display.
struct Targets {
    color: Tex,
    resolve: Option<Tex>,
    depth: Option<Tex>,
    /// Cached depth for screen painting; only front-facing imported normals occlude.
    paint_depth: Option<Tex>,
    /// GL-sampleable depth encoded in an RGBA8 multisampled color target.
    paint_depth_color: Option<Tex>,
    display: Option<Tex>,
}

pub struct ViewTarget {
    color: Tex,
    resolve: Option<Tex>,
    depth: Option<Tex>,
    paint_depth: Option<Tex>,
    paint_depth_color: Option<Tex>,
    display: Option<Tex>,
    gl_depth_color: bool,
    pub egui_id: egui::TextureId,
    pub size: [u32; 2],
}

impl ViewTarget {
    #[cfg(test)]
    pub(crate) fn display_texture(&self) -> &Tex {
        self.display.as_ref().expect("the 3D viewport has a display texture")
    }

    fn create(device: &wgpu::Device, size: [u32; 2], hdr: bool, gl_depth_color: bool) -> Targets {
        let [w, h] = size;
        // COPY_SRC lets tests and MCP read rendered images back.
        let display = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        if hdr {
            let paint_depth_usage = if gl_depth_color {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            };
            let samples = if gl_depth_color { 1 } else { MSAA };
            // OpenGL reads packed depth as an ordinary texture; keep this auxiliary target single-sampled.
            // Vulkan can sample native multisampled depth directly and retains the 4x coverage path.
            let paint_depth_samples = if gl_depth_color { 1 } else { MSAA };
            let color = if samples == 1 {
                // Single-sample HDR is both the render target and the post input.
                Tex::new(device, "view hdr single sample", w, h, HDR_FORMAT, display)
            } else {
                Tex::new_ms(device, "view msaa", w, h, HDR_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT, samples)
            };
            let resolve = (samples > 1).then(|| Tex::new(device, "view hdr resolve", w, h, HDR_FORMAT, display));
            let depth = if samples == 1 {
                Tex::new(device, "view depth single sample", w, h, DEPTH_FORMAT, display)
            } else {
                Tex::new_ms(device, "view depth", w, h, DEPTH_FORMAT, display, samples)
            };
            Targets {
                color,
                resolve,
                depth: Some(depth),
                // Vulkan samples native 4x depth. OpenGL uses a single-sample packed color target.
                paint_depth: Some(if paint_depth_samples == 1 {
                    Tex::new(device, "screen paint depth", w, h, DEPTH_FORMAT, paint_depth_usage)
                } else {
                    Tex::new_ms(device, "screen paint depth", w, h, DEPTH_FORMAT, paint_depth_usage, paint_depth_samples)
                }),
                paint_depth_color: gl_depth_color.then(|| Tex::new_without_srgb_view(
                    device, "screen paint packed depth", w, h,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                )),
                display: Some(Tex::new(device, "view", w, h, COLOR_FORMAT, display)),
            }
        } else {
            Targets {
                color: Tex::new(device, "view 2d", w, h, COLOR_FORMAT, display),
                resolve: None,
                depth: None,
                paint_depth: None,
                paint_depth_color: None,
                display: None,
            }
        }
    }

    fn shown(t: &Targets) -> &Tex {
        t.display.as_ref().unwrap_or(&t.color)
    }

    fn new(rs: &egui_wgpu::RenderState, hdr: bool, gl_depth_color: bool) -> ViewTarget {
        let size = [64, 64];
        let t = Self::create(&rs.device, size, hdr, gl_depth_color);
        let egui_id = rs.renderer.write().register_native_texture(&rs.device, &Self::shown(&t).view, wgpu::FilterMode::Linear);
        ViewTarget {
            color: t.color,
            resolve: t.resolve,
            depth: t.depth,
            paint_depth: t.paint_depth,
            paint_depth_color: t.paint_depth_color,
            display: t.display,
            gl_depth_color,
            egui_id,
            size,
        }
    }

    fn ensure_size(&mut self, rs: &egui_wgpu::RenderState, size: [u32; 2]) -> bool {
        let size = [size[0].clamp(16, 8192), size[1].clamp(16, 8192)];
        if size == self.size {
            return false;
        }
        let t = Self::create(&rs.device, size, self.display.is_some(), self.gl_depth_color);
        rs.renderer.write().update_egui_texture_from_wgpu_texture(
            &rs.device,
            &Self::shown(&t).view,
            wgpu::FilterMode::Linear,
            self.egui_id,
        );
        self.color = t.color;
        self.resolve = t.resolve;
        self.depth = t.depth;
        self.paint_depth = t.paint_depth;
        self.paint_depth_color = t.paint_depth_color;
        self.display = t.display;
        self.size = size;
        true
    }

    /// The displayed image.
    pub fn image(&self) -> &Tex {
        self.display.as_ref().unwrap_or(&self.color)
    }

    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth.as_ref().expect("3D view has depth").view
    }

    /// Texture sampled by the stamp shader for screen-paint visibility.
    /// OpenGL reads packed color depth; Vulkan reads the native depth texture.
    pub fn paint_depth_view(&self) -> &wgpu::TextureView {
        if let Some(color) = &self.paint_depth_color {
            &color.view
        } else {
            &self.paint_depth.as_ref().expect("3D view has screen paint depth").view
        }
    }

    #[cfg(test)]
    pub(crate) fn paint_depth_color_texture(&self) -> Option<&Tex> {
        self.paint_depth_color.as_ref()
    }

    /// Actual depth attachment used while rasterizing the visibility pass.
    fn paint_depth_attachment_view(&self) -> &wgpu::TextureView {
        &self.paint_depth.as_ref().expect("3D view has screen paint depth").view
    }
}

/// Parameter slots (vec4 each) of a custom preview shader.
pub const CUSTOM_PARAMS: usize = 128;

fn custom_param_bits(values: &[[f32; 4]]) -> [[u32; 4]; CUSTOM_PARAMS] {
    let mut bits = [[0u32; 4]; CUSTOM_PARAMS];
    for (dst, src) in bits.iter_mut().zip(values.iter()) {
        *dst = src.map(f32::to_bits);
    }
    bits
}

/// How the 3D view draws one texture set.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct SetLook {
    /// Not drawn at all.
    pub hidden: bool,
    /// 0..1: tints the set to show which part of the mesh it is.
    pub highlight: f32,
}

/// Packs only primitives whose source object is visible. Ranges are expressed
/// in primitive units, and the returned draw ranges are in index units.
fn filter_indices_by_object(
    indices: &[u32],
    owners: &[u32],
    source_ranges: &[std::ops::Range<u32>],
    stride: usize,
    hidden: &[bool],
) -> (Vec<u32>, Vec<std::ops::Range<u32>>) {
    let mut packed = Vec::with_capacity(indices.len());
    let mut ranges = Vec::with_capacity(source_ranges.len());
    for source_range in source_ranges {
        let start = packed.len() as u32;
        for primitive in source_range.clone() {
            let owner = owners.get(primitive as usize).copied().unwrap_or(u32::MAX);
            let first = primitive as usize * stride;
            let is_hidden = owner != u32::MAX && hidden.get(owner as usize).copied().unwrap_or(false);
            if !is_hidden && first + stride <= indices.len() {
                packed.extend_from_slice(&indices[first..first + stride]);
            }
        }
        ranges.push(start..packed.len() as u32);
    }
    (packed, ranges)
}

/// Compact per-object index buffers used when one or more imported objects are hidden.
/// They are rebuilt only when the hidden-object set changes, not every frame.
struct ObjectDrawBuffers {
    triangles: wgpu::Buffer,
    triangle_ranges: Vec<std::ops::Range<u32>>,
    edges: wgpu::Buffer,
    edge_ranges: Vec<std::ops::Range<u32>>,
    seams: wgpu::Buffer,
    seam_ranges: Vec<std::ops::Range<u32>>,
}

impl ObjectDrawBuffers {
    fn index_buffer(device: &wgpu::Device, label: &str, indices: &[u32]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        let fallback = [0u32];
        let data = if indices.is_empty() { &fallback[..] } else { indices };
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::INDEX,
        })
    }

    fn new(device: &wgpu::Device, mesh: &GpuMesh, source: &crate::mesh::Mesh, hidden: &[bool]) -> Self {
        let mut edge_owner_by_vertices = std::collections::HashMap::new();
        if source.tri_object.len() == source.triangle_count() {
            for (tri, ids) in source.indices.chunks_exact(3).enumerate() {
                let object = source.tri_object[tri];
                for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    edge_owner_by_vertices.entry(key).or_insert(object);
                }
            }
        }
        let edge_owners = |pairs: &[u32]| -> Vec<u32> {
            pairs.chunks_exact(2).map(|pair| {
                let key = if pair[0] < pair[1] { (pair[0], pair[1]) } else { (pair[1], pair[0]) };
                edge_owner_by_vertices.get(&key).copied().unwrap_or(u32::MAX)
            }).collect()
        };
        let edge_object = edge_owners(&source.uv_edges);
        let seam_object = edge_owners(&source.seam_edges);

        let triangle_source_ranges: Vec<_> = mesh.sets.iter().map(|set| set.tris.clone()).collect();
        let edge_source_ranges: Vec<_> = mesh.sets.iter().map(|set| set.edges.start / 2..set.edges.end / 2).collect();
        let seam_source_ranges: Vec<_> = mesh.sets.iter().map(|set| set.seams.start / 2..set.seams.end / 2).collect();
        let (triangles, triangle_ranges) =
            filter_indices_by_object(&source.indices, &source.tri_object, &triangle_source_ranges, 3, hidden);
        let (edges, edge_ranges) =
            filter_indices_by_object(&source.uv_edges, &edge_object, &edge_source_ranges, 2, hidden);
        let (seams, seam_ranges) =
            filter_indices_by_object(&source.seam_edges, &seam_object, &seam_source_ranges, 2, hidden);

        Self {
            triangles: Self::index_buffer(device, "visible object triangles", &triangles),
            triangle_ranges,
            edges: Self::index_buffer(device, "visible object edges", &edges),
            edge_ranges,
            seams: Self::index_buffer(device, "visible object seams", &seams),
            seam_ranges,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewBindGroupKey {
    engine: (u64, u32, [usize; crate::engine::ACCUM], u64, u64),
    environment: u64,
    slot: usize,
    gl_shadow: bool,
}

struct CachedViewBindGroup {
    key: ViewBindGroupKey,
    bind_group: wgpu::BindGroup,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewEngineStamp {
    binding: (u64, u32, [usize; crate::engine::ACCUM], u64, u64),
    generation: u64,
}

impl ViewEngineStamp {
    fn new(engine: &Engine) -> Self {
        Self { binding: engine.viewport_binding_identity(), generation: engine.generation }
    }
}

/// Complete visual inputs for the 3D raster viewport.
/// Reusing the image is safe only while every input that affects its pixels
/// remains unchanged. Custom shader and parameter changes invalidate the key.
#[derive(Clone, PartialEq)]
struct View3dCacheKey {
    size: [u32; 2],
    mesh_id: u64,
    environment: u64,
    camera: OrbitCam,
    settings: ViewSettings,
    engines: Vec<ViewEngineStamp>,
    looks: Vec<SetLook>,
    hidden_objects: Vec<bool>,
    overlay_generation: u64,
    update_screen_paint_depth: bool,
    has_source_mesh: bool,
}

impl View3dCacheKey {
    fn matches(
        &self,
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        mesh: &GpuMesh,
        cam: &OrbitCam,
        settings: &ViewSettings,
        looks: &[SetLook],
        hidden_objects: &[bool],
        overlay_generation: u64,
        update_screen_paint_depth: bool,
        has_source_mesh: bool,
    ) -> bool {
        self.size == size
            && self.mesh_id == mesh.mesh_id
            && self.environment == env.id
            && self.camera == *cam
            && self.settings == *settings
            && self.engines.len() == engines.len()
            && self.engines.iter().zip(engines).all(|(old, current)| *old == ViewEngineStamp::new(current))
            && self.looks.as_slice() == looks
            && self.hidden_objects.as_slice() == hidden_objects
            && self.overlay_generation == overlay_generation
            && self.update_screen_paint_depth == update_screen_paint_depth
            && self.has_source_mesh == has_source_mesh
    }

    fn update(
        &mut self,
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        mesh: &GpuMesh,
        cam: &OrbitCam,
        settings: &ViewSettings,
        looks: &[SetLook],
        hidden_objects: &[bool],
        overlay_generation: u64,
        update_screen_paint_depth: bool,
        has_source_mesh: bool,
    ) {
        self.size = size;
        self.mesh_id = mesh.mesh_id;
        self.environment = env.id;
        self.camera = *cam;
        self.settings = *settings;
        self.engines.clear();
        self.engines.extend(engines.iter().map(|engine| ViewEngineStamp::new(engine)));
        self.looks.clear();
        self.looks.extend_from_slice(looks);
        self.hidden_objects.clear();
        self.hidden_objects.extend_from_slice(hidden_objects);
        self.overlay_generation = overlay_generation;
        self.update_screen_paint_depth = update_screen_paint_depth;
        self.has_source_mesh = has_source_mesh;
    }

    fn new(
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        mesh: &GpuMesh,
        cam: &OrbitCam,
        settings: &ViewSettings,
        looks: &[SetLook],
        hidden_objects: &[bool],
        overlay_generation: u64,
        update_screen_paint_depth: bool,
        has_source_mesh: bool,
    ) -> Self {
        let mut key = Self {
            size,
            mesh_id: mesh.mesh_id,
            environment: env.id,
            camera: *cam,
            settings: *settings,
            engines: Vec::with_capacity(engines.len()),
            looks: Vec::with_capacity(looks.len()),
            hidden_objects: Vec::with_capacity(hidden_objects.len()),
            overlay_generation,
            update_screen_paint_depth,
            has_source_mesh,
        };
        key.update(
            size, engines, env, mesh, cam, settings, looks, hidden_objects,
            overlay_generation, update_screen_paint_depth, has_source_mesh,
        );
        key
    }
}

#[derive(Clone, Copy, PartialEq)]
struct View2dCacheKey {
    size: [u32; 2],
    mesh_id: u64,
    set: usize,
    engine: ViewEngineStamp,
    environment: u64,
    camera: Cam2d,
    settings: ViewSettings,
}

pub struct ViewRenderer {
    /// Per texture set (missing entries: shown, no highlight).
    pub set_looks: Vec<SetLook>,
    layout: wgpu::PipelineLayout,
    /// The mesh drawn with a custom preview shader (a compiled shading graph).
    custom_mesh: Option<wgpu::RenderPipeline>,
    custom_params: wgpu::Buffer,
    /// Exact parameter values last uploaded; stable values let custom preview
    /// shaders reuse the cached viewport image on idle frames.
    custom_param_bits: [[u32; 4]; CUSTOM_PARAMS],
    post: PostFx,
    env_sampler: wgpu::Sampler,
    sky: wgpu::RenderPipeline,
    mesh: wgpu::RenderPipeline,
    /// Depth-only pass that lets correctly oriented surfaces occlude screen paint.
    paint_depth: wgpu::RenderPipeline,
    /// The mesh's see-through texels, blended after the opaque ones.
    mesh_t: wgpu::RenderPipeline,
    quad: wgpu::RenderPipeline,
    wire: wgpu::RenderPipeline,
    wire3d: wgpu::RenderPipeline,
    seam2d: wgpu::RenderPipeline,
    seam3d: wgpu::RenderPipeline,
    overlay_tris: wgpu::RenderPipeline,
    overlay_id_tris: wgpu::RenderPipeline,
    overlay_lines: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_map: Tex,
    /// OpenGL's packed depth color map; Vulkan samples the native depth texture.
    shadow_color: Option<Tex>,
    shadow_sampler: wgpu::Sampler,
    /// GL uses a single-sample 3D target on integrated GPUs; Vulkan keeps 4x MSAA.
    view_samples: u32,
    /// Key-light shadows depend on the mesh, visible texture sets and light transform,
    /// not on the camera or material textures. Reuse the map until one of those changes.
    shadow_key: Option<Vec<u32>>,
    shadow_key_scratch: Vec<u32>,
    /// Explicit user request to rebuild even when the cached light/mesh key is unchanged.
    force_shadow_rebuild: bool,
    #[cfg(test)]
    shadow_rebuild_count: u64,
    /// Cached inputs for the normal-aware screen-paint depth pass.
    paint_depth_key: Option<Vec<u32>>,
    paint_depth_key_scratch: Vec<u32>,
    /// Cached compact draw indices for per-object visibility.
    object_draw: Option<ObjectDrawBuffers>,
    object_draw_key: Option<Vec<u32>>,
    object_draw_key_scratch: Vec<u32>,
    bgl: wgpu::BindGroupLayout,
    /// Per-draw uniforms: the 2D view's, then one per texture set in the 3D
    /// view (each set has its own resolution, bake and custom maps).
    globals: Vec<wgpu::Buffer>,
    /// View bind groups reference texture views and are rebuilt only when an
    /// Engine replaces a bound resource, the environment changes, or its slot changes.
    view_bind_groups: Vec<Option<CachedViewBindGroup>>,
    /// The UV view has a separate uniform buffer and one persistent bind group.
    view2d_bind_group: Option<CachedViewBindGroup>,
    /// Skip raster work when the complete set of visible inputs is unchanged.
    view3d_cache_key: Option<View3dCacheKey>,
    view2d_cache_key: Option<View2dCacheKey>,
    /// Test-only counters prove the cache hits unchanged frames and misses changed ones.
    #[cfg(test)]
    pub(crate) view3d_cache_hits: u64,
    #[cfg(test)]
    pub(crate) view2d_cache_hits: u64,
    /// Reused visibility scratch storage; avoids a fresh Vec on every viewport frame.
    shown_sets: Vec<usize>,
    sampler: wgpu::Sampler,
    manual_srgb_decode: bool,
    pub view3d: ViewTarget,
    pub view2d: ViewTarget,
}

impl ViewRenderer {
    pub fn new(rs: &egui_wgpu::RenderState) -> ViewRenderer {
        let device = &rs.device;
        let gl_depth_color = rs.adapter.get_info().backend == wgpu::Backend::Gl;
        let view_samples = if gl_depth_color { 1 } else { MSAA };
        let manual_srgb_decode = gl_depth_color
            && !rs
                .adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::VIEW_FORMATS);
        let view_source = view_shader_source(gl_depth_color, manual_srgb_decode);
        let module = gpu::shader(device, "view", &view_source);
        let mut view_entries = vec![
            gpu::uniform_entry(0, false),
            gpu::tex_entry(1, true),
            gpu::tex_entry(2, true),
            gpu::tex_entry(3, true),
            gpu::tex_entry(4, true),
            gpu::tex_entry(5, true),
            gpu::tex_entry(6, true),
            gpu::tex_entry(7, true),
            gpu::tex_entry(8, true),
            gpu::tex_entry(9, true),
            wgpu::BindGroupLayoutEntry {
                binding: 19,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            gpu::sampler_entry(10),
            gpu::tex_entry(11, true),
            gpu::tex_entry(12, true),
            gpu::tex_entry(13, true),
            gpu::sampler_entry(14),
            gpu::uniform_entry(15, false),
            wgpu::BindGroupLayoutEntry {
                binding: 16,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 17,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            gpu::uniform_entry(18, false),
            gpu::tex_entry(20, true),
            gpu::tex_entry(21, true),
            gpu::tex_entry(22, true),
        ];
        if gl_depth_color {
            view_entries.retain(|entry| entry.binding != 16 && entry.binding != 17);
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view"),
            entries: &view_entries,
        });
        let layout = gpu::layout(device, &bgl);
        let depth = |write: bool, compare| {
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(write),
                depth_compare: Some(compare),
                stencil: Default::default(),
                bias: Default::default(),
            })
        };
        let ms = |count| wgpu::MultisampleState { count, ..Default::default() };
        let color = Some(wgpu::ColorTargetState {
            format: COLOR_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });
        let hdr = Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL });
        let blended = Some(wgpu::ColorTargetState {
            format: COLOR_FORMAT,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let pipeline = |label: &str,
                        vs: &str,
                        fs: &str,
                        buffers: &[Option<wgpu::VertexBufferLayout>],
                        topology,
                        depth_stencil,
                        samples,
                        target: &Option<wgpu::ColorTargetState>| {
            let _trace = crate::startup_trace::span_d("viewport render pipeline", format!("{label} | vs={vs} fs={fs}"));
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                depth_stencil,
                multisample: ms(samples),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: std::slice::from_ref(target),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let tri = wgpu::PrimitiveTopology::TriangleList;
        let vb = [Some(gpu::vertex_layout())];
        let sky = pipeline("sky", "vs_fullscreen", "fs_sky", &[], tri, depth(false, wgpu::CompareFunction::Always), view_samples, &hdr);
        let mesh = pipeline("mesh", "vs_mesh", "fs_mesh", &vb, tri, depth(true, wgpu::CompareFunction::Less), view_samples, &hdr);
        let paint_depth_target = if gl_depth_color {
            vec![Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })]
        } else {
            Vec::new()
        };
        let paint_depth_entry = if gl_depth_color { "fs_paint_depth_gl" } else { "fs_paint_depth" };
        let paint_depth = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if gl_depth_color { "screen paint packed depth (OpenGL)" } else { "screen paint depth (Vulkan)" }),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &vb,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth(true, wgpu::CompareFunction::Less),
            multisample: ms(if gl_depth_color { 1 } else { MSAA }),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(paint_depth_entry),
                compilation_options: Default::default(),
                targets: &paint_depth_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let hdr_over = Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let mesh_t = pipeline("mesh (see-through)", "vs_mesh", "fs_mesh_t", &vb, tri, depth(true, wgpu::CompareFunction::Less), view_samples, &hdr_over);
        let quad = pipeline("quad", "vs_quad", "fs_quad", &[], tri, None, 1, &color);
        let wire = pipeline("wire", "vs_wire", "fs_wire", &vb, wgpu::PrimitiveTopology::LineList, None, 1, &blended);
        // Overlays test against the mesh depth but never write it.
        let hdr_blended = Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let over = || depth(false, wgpu::CompareFunction::LessEqual);
        let line = wgpu::PrimitiveTopology::LineList;
        let wire3d = pipeline("wire 3d", "vs_wire3d", "fs_overlay", &vb, line, over(), view_samples, &hdr_blended);
        let seam2d = pipeline("seams 2d", "vs_wire", "fs_seam", &vb, line, None, 1, &blended);
        let seam3d = pipeline("seams 3d", "vs_seam3d", "fs_overlay", &vb, line, over(), view_samples, &hdr_blended);
        const OVERLAY_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Unorm8x4];
        let ob = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<OverlayVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &OVERLAY_ATTRS,
        })];
        let overlay_tris = pipeline("overlay tris", "vs_overlay", "fs_overlay", &ob, tri, over(), view_samples, &hdr_blended);
        let overlay_id_tris = pipeline("overlay vertex ID mask", "vs_overlay_id", "fs_overlay_id", &ob, tri, over(), view_samples, &hdr_blended);
        let overlay_lines = pipeline("overlay lines", "vs_overlay", "fs_overlay", &ob, line, over(), view_samples, &hdr_blended);
        // Key light shadow map: depth only, both faces (meshes may be open),
        // with slope-scaled bias against acne. Its own layout holds just the
        // globals: the view's bind group samples the shadow map it writes.
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("key shadow"),
            entries: &[gpu::uniform_entry(0, false)],
        });
        let shadow_color_target = Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });
        let shadow_targets = [shadow_color_target];
        let shadow_fragment = gl_depth_color.then_some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_shadow_gl"),
            compilation_options: Default::default(),
            targets: &shadow_targets,
        });
        let shadow = {
            let _trace = crate::startup_trace::span("viewport render pipeline: key shadow");
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("key shadow"),
                layout: Some(&gpu::layout(device, &shadow_bgl)),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_shadow"),
                    compilation_options: Default::default(),
                    buffers: &vb,
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
                }),
                multisample: Default::default(),
                fragment: shadow_fragment,
                multiview_mask: None,
                cache: None,
            })
        };
        let shadow_size = if gl_depth_color { 1024 } else { SHADOW_SIZE };
        let shadow_depth_usage = if gl_depth_color {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
        };
        let shadow_map = Tex::new(
            device,
            "key shadow map",
            shadow_size,
            shadow_size,
            DEPTH_FORMAT,
            shadow_depth_usage,
        );
        let shadow_color = gl_depth_color.then(|| Tex::new_without_srgb_view(
            device,
            "key shadow packed OpenGL",
            shadow_size,
            shadow_size,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        ));
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("key shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let globals = vec![Self::globals_buffer(device), Self::globals_buffer(device)];
        let custom_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview shader params"),
            size: (CUSTOM_PARAMS * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ViewRenderer {
            layout,
            set_looks: Vec::new(),
            custom_mesh: None,
            custom_params,
            custom_param_bits: [[0; 4]; CUSTOM_PARAMS],
            post: PostFx::new(rs, COLOR_FORMAT),
            env_sampler: env_sampler(device),
            sky,
            mesh,
            paint_depth,
            mesh_t,
            quad,
            wire,
            wire3d,
            seam2d,
            seam3d,
            overlay_tris,
            overlay_id_tris,
            overlay_lines,
            shadow,
            shadow_bgl,
            shadow_map,
            shadow_color,
            shadow_sampler,
            view_samples,
            shadow_key: None,
            shadow_key_scratch: Vec::new(),
            force_shadow_rebuild: false,
            #[cfg(test)]
            shadow_rebuild_count: 0,
            paint_depth_key: None,
            paint_depth_key_scratch: Vec::new(),
            object_draw: None,
            object_draw_key: None,
            object_draw_key_scratch: Vec::new(),
            bgl,
            globals,
            view_bind_groups: Vec::new(),
            view2d_bind_group: None,
            view3d_cache_key: None,
            view2d_cache_key: None,
            #[cfg(test)]
            view3d_cache_hits: 0,
            #[cfg(test)]
            view2d_cache_hits: 0,
            shown_sets: Vec::new(),
            sampler: gpu::linear_sampler(device, wgpu::AddressMode::ClampToEdge),
            manual_srgb_decode,
            view3d: ViewTarget::new(rs, true, gl_depth_color),
            view2d: ViewTarget::new(rs, false, gl_depth_color),
        }
    }

    /// Uses `code` (a generated `custom_shade(c: Shade) -> vec3<f32>`) to
    /// shade the mesh in Material mode, or the built-in look when `None`.
    /// On a compile error the previous shader stays and the error is returned.
    pub fn set_custom_shader(&mut self, device: &wgpu::Device, code: Option<&str>) -> Result<(), String> {
        let Some(code) = code else {
            self.custom_mesh = None;
            self.view3d_cache_key = None;
            return Ok(());
        };
        let src = format!(
            "{}\n{code}\n@fragment\nfn fs_mesh_custom(in: MeshOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {{\n    // Custom preview is cut out at 50% opacity; reject those fragments before\n    // building the full Surface input set or evaluating custom lighting.\n    if (textureSampleLevel(t_color, samp, in.uv, 0.0).a < 0.5) {{ discard; }}\n    let c = mesh_shade_inputs(in, front);\n    if (view_alpha(c.s) < 0.5) {{\n        discard;\n    }}\n    return vec4<f32>(highlighted(max(custom_shade(c), vec3<f32>(0.0))), 1.0);\n}}\n",
            view_shader_source(
                self.view3d.gl_depth_color,
                self.manual_srgb_decode,
            )
        );
        let (pipeline, err) = crate::graph::runtime::validation_scope(device, || {
            let module = gpu::shader(device, "preview shader", &src);
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("mesh (preview shader)"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_mesh"),
                    compilation_options: Default::default(),
                    buffers: &[Some(gpu::vertex_layout())],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: self.view_samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_mesh_custom"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        if let Some(e) = err {
            return Err(e);
        }
        self.custom_mesh = Some(pipeline);
        self.view3d_cache_key = None;
        Ok(())
    }

    /// The custom preview shader's parameter values (see `CUSTOM_PARAMS`).
    /// Identical values are not uploaded again; changed values invalidate the
    /// 3D image cache before the next render.
    pub fn set_custom_params(&mut self, queue: &wgpu::Queue, values: &[[f32; 4]]) {
        let next = custom_param_bits(values);
        if self.custom_param_bits != next {
            self.custom_param_bits = next;
            queue.write_buffer(&self.custom_params, 0, bytemuck::cast_slice(&self.custom_param_bits));
            self.view3d_cache_key = None;
        }
    }

    pub fn has_custom_shader(&self) -> bool {
        self.custom_mesh.is_some()
    }

    /// Forces both viewport textures to be regenerated after a camera reset or
    /// an explicit recovery action.
    pub(crate) fn invalidate_view_cache(&mut self) {
        self.view3d_cache_key = None;
        self.view2d_cache_key = None;
        self.paint_depth_key = None;
    }

    /// Releases stale bind groups immediately when a parked Engine drops its
    /// surface maps. Hidden sets skip bind-group refresh in the render loop.
    pub(crate) fn invalidate_texture_set_binding(&mut self, set: usize) {
        if let Some(binding) = self.view_bind_groups.get_mut(set) {
            *binding = None;
        }
        self.view3d_cache_key = None;
    }

    #[cfg(test)]
    pub(crate) fn has_texture_set_binding(&self, set: usize) -> bool {
        self.view_bind_groups.get(set).is_some_and(Option::is_some)
    }

    fn globals_buffer(device: &wgpu::Device) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn bind_group(&self, device: &wgpu::Device, engine: &Engine, env: &Environment, globals: &wgpu::Buffer, gl_shadow: bool) -> wgpu::BindGroup {
        fn v(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::TextureView(view)
        }
        let world_position_view = if gl_shadow {
            &self.shadow_color.as_ref().expect("OpenGL shadow color target exists").view
        } else {
            &engine.surface_maps().0.view
        };
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: v(engine.final_tex(0).srgb()) },
            wgpu::BindGroupEntry { binding: 2, resource: v(&engine.final_tex(1).view) },
            wgpu::BindGroupEntry { binding: 3, resource: v(&engine.final_tex(2).view) },
            wgpu::BindGroupEntry { binding: 4, resource: v(&engine.final_tex(3).view) },
            wgpu::BindGroupEntry { binding: 5, resource: v(&engine.map_tex(0).view) },
            wgpu::BindGroupEntry { binding: 6, resource: v(&engine.map_tex(1).view) },
            wgpu::BindGroupEntry { binding: 7, resource: v(&engine.map_tex(2).view) },
            wgpu::BindGroupEntry { binding: 8, resource: v(&engine.map_tex(3).view) },
            wgpu::BindGroupEntry { binding: 9, resource: v(&engine.map_tex(4).view) },
            wgpu::BindGroupEntry { binding: 19, resource: v(engine.custom_maps_view()) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            wgpu::BindGroupEntry { binding: 11, resource: v(&engine.surface_maps().1.view) },
            wgpu::BindGroupEntry { binding: 12, resource: v(world_position_view) },
            wgpu::BindGroupEntry { binding: 13, resource: v(&env.radiance) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
            wgpu::BindGroupEntry { binding: 15, resource: env.sh.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 18, resource: self.custom_params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 20, resource: v(engine.final_tex(crate::engine::FINAL_EMISSION).srgb()) },
            wgpu::BindGroupEntry { binding: 21, resource: v(&engine.final_tex(crate::engine::FINAL_NORMAL).view) },
            wgpu::BindGroupEntry { binding: 22, resource: v(&engine.final_tex(crate::engine::FINAL_SPECULAR).view) },
        ];
        if !self.view3d.gl_depth_color {
            entries.push(wgpu::BindGroupEntry { binding: 16, resource: v(&self.shadow_map.view) });
            entries.push(wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view"),
            layout: &self.bgl,
            entries: &entries,
        })
    }

    fn base_globals(engine: &Engine, s: &ViewSettings, size: [u32; 2], mode: ViewMode) -> Globals {
        let res = engine.res as f32;
        Globals {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            cam_pos: [0.0; 4],
            light: [s.env_rotation, s.exposure, s.env_intensity, (RADIANCE_MIPS - 1) as f32],
            params: [mode.index() as f32, s.height_strength, 1.0 / res, res],
            view2d: [0.0; 4],
            size: [size[0] as f32, size[1] as f32, s.ao_strength, 0.0],
            extra: [
                if s.use_baked_normal && engine.has_bake { 1.0 } else { 0.0 },
                if engine.has_bake { 1.0 } else { 0.0 },
                // The custom map shown, by index among the baked ones.
                match mode {
                    ViewMode::Custom(id) => engine.custom_index(id).map_or(-1.0, |i| i as f32),
                    _ => 0.0,
                },
                // 3D wireframe opacity.
                0.35,
            ],
            bmin: engine.bounds().0.extend(0.0).to_array(),
            bsize: (engine.bounds().1 - engine.bounds().0).extend(0.0).to_array(),
            bg: [s.bg_color[0], s.bg_color[1], s.bg_color[2], s.bg_intensity],
            bg2: [s.bg_blur, s.background as u32 as f32, s.emission, 0.0],
            light_vp: Self::light_view_proj_from_bounds(engine.bounds(), s).to_cols_array_2d(),
            sun: s.key.direction(s.env_rotation).extend(s.key.intensity).to_array(),
            sun_c: [s.key.color[0], s.key.color[1], s.key.color[2], if s.key.on { 1.0 } else { 0.0 }],
            clip: [
                NEAR,
                FAR,
                if s.point_light_preview.is_some_and(|index| index < s.point_light_count.min(MAX_POINT_LIGHTS)) {
                    1.0
                } else {
                    s.point_light_count.min(MAX_POINT_LIGHTS) as f32
                },
                if s.point_light_preview.is_some_and(|index| index < s.point_light_count.min(MAX_POINT_LIGHTS)) { 1.0 } else { 0.0 },
            ],
            point_lights: std::array::from_fn(|slot| {
                let preview = s.point_light_preview.filter(|&index| index < s.point_light_count.min(MAX_POINT_LIGHTS));
                let index = preview.unwrap_or(slot / 2);
                let light = s.point_lights[index];
                if slot % 2 == 0 {
                    let enabled = preview.is_some() || index < s.point_light_count.min(MAX_POINT_LIGHTS);
                    let intensity = if enabled && light.on { light.intensity.max(0.0) } else { 0.0 };
                    [light.position.x, light.position.y, light.position.z, intensity]
                } else {
                    [light.color[0], light.color[1], light.color[2], light.range.max(0.0)]
                }
            }),
            id_color: [0.0; 4],
            id_more: [[0.0; 4]; 7],
        }
    }

    /// Orthographic projection from the key light covering only the geometry
    /// currently visible in the 3D viewport.
    fn light_view_proj_from_bounds(bounds: (Vec3, Vec3), s: &ViewSettings) -> Mat4 {
        let (lo, hi) = bounds;
        let center = (lo + hi) * 0.5;
        let r = ((hi - lo).length() * 0.5).max(1e-3) * 1.05;
        let l = s.key.direction(s.env_rotation);
        let up = if l.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let view = look_at_rh(center + l * r * 2.0, center, up);
        // Right-handed ortho with [0, 1] depth over [near, far] = [r, 3r].
        let (near, far) = (r * 0.5, r * 3.5);
        let proj = Mat4::from_cols(
            Vec4::new(1.0 / r, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / r, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -1.0 / (far - near), 0.0),
            Vec4::new(0.0, 0.0, -near / (far - near), 1.0),
        );
        proj * view
    }

    fn visible_mesh_bounds(
        vertices: &[crate::mesh::Vertex],
        indices: &[u32],
        sets: &[crate::mesh::MeshSet],
        tri_object: &[u32],
        shown: &[usize],
        hidden_objects: &[bool],
    ) -> Option<(Vec3, Vec3)> {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut found = false;

        for &set_index in shown {
            let Some(set) = sets.get(set_index) else { continue };
            for triangle in set.tris.clone() {
                if tri_object
                    .get(triangle as usize)
                    .and_then(|object| hidden_objects.get(*object as usize))
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
                let first = triangle as usize * 3;
                let Some(corners) = indices.get(first..first.saturating_add(3)) else { continue };
                for &index in corners {
                    let Some(vertex) = vertices.get(index as usize) else { continue };
                    let position = Vec3::from_array(vertex.pos);
                    if !position.is_finite() {
                        continue;
                    }
                    lo = lo.min(position);
                    hi = hi.max(position);
                    found = true;
                }
            }
        }

        found.then_some((lo, hi))
    }

    #[cfg(test)]
    pub(crate) fn gl_shadow_texture(&self) -> Option<&Tex> {
        self.shadow_color.as_ref()
    }

    /// Invalidates cached view resources after replacing the mesh buffers.
    pub fn invalidate_shadow(&mut self) {
        self.shadow_key = None;
        self.paint_depth_key = None;
        self.view3d_cache_key = None;
    }

    /// Queues an explicit shadow rebuild. The request survives frames where the
    /// 3D viewport is hidden and is consumed only after a shadow pass is encoded.
    #[allow(dead_code)] // The Project button performs the AO mesh-map bake instead.
    pub fn request_shadow_recalculation(&mut self) {
        self.force_shadow_rebuild = true;
        self.shadow_key = None;
        self.view3d_cache_key = None;
    }

    pub fn shadow_recalculation_pending(&self) -> bool {
        self.force_shadow_rebuild
    }

    #[cfg(test)]
    pub(crate) fn shadow_rebuild_count(&self) -> u64 {
        self.shadow_rebuild_count
    }

    fn screen_paint_depth_key(vp: Mat4, size: [u32; 2], mesh: &GpuMesh, shown: &[usize], key: &mut Vec<u32>) {
        key.clear();
        key.extend(vp.to_cols_array().into_iter().map(f32::to_bits));
        key.extend([size[0], size[1], mesh.index_count, mesh.sets.len() as u32, shown.len() as u32]);
        for &set in shown {
            let range = mesh.sets[set].index_range();
            key.extend([set as u32, range.start, range.end]);
        }
    }

    /// Stable key for the shadow map. The light view-projection includes its
    /// direction and the mesh bounds; visible index ranges account for hidden sets
    /// and imported objects.
    fn shadow_cache_key(
        mesh: &GpuMesh,
        shown: &[usize],
        light_view_proj: Mat4,
        hidden_objects: &[bool],
        key: &mut Vec<u32>,
    ) {
        make_shadow_cache_key(light_view_proj, mesh.index_count, &mesh.sets, shown, key);
        key.extend([mesh.mesh_id as u32, (mesh.mesh_id >> 32) as u32]);
        key.extend(hidden_objects.iter().map(|hidden| if *hidden { 1 } else { 0 }));
    }

    fn ensure_object_draw_buffers(
        &mut self,
        device: &wgpu::Device,
        mesh: &GpuMesh,
        source: Option<&crate::mesh::Mesh>,
        hidden: &[bool],
    ) {
        self.object_draw_key_scratch.clear();
        self.object_draw_key_scratch.extend([mesh.mesh_id as u32, (mesh.mesh_id >> 32) as u32, hidden.len() as u32]);
        self.object_draw_key_scratch.extend(hidden.iter().map(|value| if *value { 1 } else { 0 }));
        let key_changed = self.object_draw_key.as_ref() != Some(&self.object_draw_key_scratch);
        let valid_object_map = source.is_some_and(|source| {
            source.tri_object.len() == mesh.index_count as usize / 3 && !source.tri_object.is_empty()
        });
        let has_hidden = hidden.iter().any(|value| *value);
        if !valid_object_map || !has_hidden {
            if self.object_draw.is_some() {
                self.object_draw = None;
                self.paint_depth_key = None;
                self.shadow_key = None;
                self.view3d_cache_key = None;
            }
            self.object_draw_key.get_or_insert_with(Vec::new).clone_from(&self.object_draw_key_scratch);
            return;
        }
        if !key_changed {
            return;
        }
        self.object_draw = Some(ObjectDrawBuffers::new(device, mesh, source.expect("validated object map"), hidden));
        self.object_draw_key.get_or_insert_with(Vec::new).clone_from(&self.object_draw_key_scratch);
        self.paint_depth_key = None;
        self.shadow_key = None;
        self.view3d_cache_key = None;
    }

    /// Draws the mesh using the current texture-set visibility.
    /// Kept as a wrapper for offscreen callers that do not manage object visibility.
    pub fn render_3d(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        mesh: &GpuMesh,
        cam: &OrbitCam,
        settings: &ViewSettings,
        overlays: Option<&Overlays>,
    ) {
        self.render_3d_internal(rs, size, engines, env, mesh, cam, settings, overlays, None, &[], true);
    }

    /// Draws the mesh while excluding hidden imported objects from color, depth,
    /// shadow, wire and seam passes. The compact index buffers are rebuilt only
    /// when visibility changes.
    pub fn render_3d_with_object_visibility(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        mesh: &GpuMesh,
        source_mesh: &crate::mesh::Mesh,
        cam: &OrbitCam,
        settings: &ViewSettings,
        overlays: Option<&Overlays>,
        hidden_objects: &[bool],
    ) {
        self.render_3d_internal(rs, size, engines, env, mesh, cam, settings, overlays, Some(source_mesh), hidden_objects, true);
    }

    /// Same draw, with optional refresh of the auxiliary depth target sampled
    /// by screen-projected brush strokes. Callers must refresh it before the
    /// next screen-projected stroke after deferring an update.
    pub fn render_3d_with_object_visibility_and_paint_depth(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        mesh: &GpuMesh,
        source_mesh: &crate::mesh::Mesh,
        cam: &OrbitCam,
        settings: &ViewSettings,
        overlays: Option<&Overlays>,
        hidden_objects: &[bool],
        update_screen_paint_depth: bool,
    ) {
        self.render_3d_internal(
            rs, size, engines, env, mesh, cam, settings, overlays, Some(source_mesh),
            hidden_objects, update_screen_paint_depth,
        );
    }

    fn render_3d_internal(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        mesh: &GpuMesh,
        cam: &OrbitCam,
        settings: &ViewSettings,
        overlays: Option<&Overlays>,
        source_mesh: Option<&crate::mesh::Mesh>,
        hidden_objects: &[bool],
        update_screen_paint_depth: bool,
    ) {
        if self.view3d.ensure_size(rs, size) {
            self.post.invalidate_targets();
        }
        {
            let _s = crate::startup_trace::span("viewport 3D: object visibility cache");
            self.ensure_object_draw_buffers(&rs.device, mesh, source_mesh, hidden_objects);
        }
        let size = self.view3d.size;
        let overlay_generation = overlays.map_or(0, Overlays::generation);
        // The custom pipeline is deterministic for the complete key too:
        // set_custom_shader() and set_custom_params() clear this key on change.
        let cacheable = true;
        let cache_hit = {
            let _s = crate::startup_trace::span("viewport 3D: frame cache comparison");
            // A manual shadow rebuild is a render request, not merely a
            // cache invalidation hint. Never let a frame-cache hit consume the
            // frame before the pending shadow pass has been encoded.
            if cacheable && !self.force_shadow_rebuild {
                self.view3d_cache_key.as_ref().is_some_and(|key| {
                    key.matches(
                        size, engines, env, mesh, cam, settings, &self.set_looks, hidden_objects,
                        overlay_generation, update_screen_paint_depth, source_mesh.is_some(),
                    )
                })
            } else {
                self.view3d_cache_key = None;
                false
            }
        };
        if cache_hit {
            crate::startup_trace::count("viewport 3D cache hits", 1);
            #[cfg(test)]
            { self.view3d_cache_hits = self.view3d_cache_hits.saturating_add(1); }
            return;
        }
        crate::startup_trace::count("viewport 3D cache misses", 1);
        let _render = crate::startup_trace::span("viewport 3D: encode and submit");
        let vp = cam.view_proj(size[0] as f32 / size[1] as f32);
        while self.globals.len() < engines.len() + 1 {
            self.globals.push(Self::globals_buffer(&rs.device));
        }
        self.shown_sets.clear();
        self.shown_sets.extend(
            (0..mesh.sets.len()).filter(|&k| !self.set_looks.get(k).is_some_and(|l| l.hidden))
        );
        let shown = &self.shown_sets;
        let visible_bounds = source_mesh.and_then(|source| {
            Self::visible_mesh_bounds(
                &source.vertices,
                &source.indices,
                &source.sets,
                &source.tri_object,
                shown,
                hidden_objects,
            )
        });
        let light_view_proj = visible_bounds
            .map(|bounds| Self::light_view_proj_from_bounds(bounds, settings))
            .unwrap_or_else(|| Self::light_view_proj_from_bounds(engines[0].bounds(), settings));

        // The material textures and environment usually remain unchanged across
        // frames. Recreating these bind groups every frame forces repeated driver
        // validation/allocation for every visible Texture Set. Keep them until one
        // of the actual texture-view generations changes.
        self.view_bind_groups.resize_with(engines.len(), || None);
        for (k, engine) in engines.iter().enumerate() {
            // Slot zero also supplies the sky and shared light uniforms. Other
            // hidden sets need no binding until they become visible again.
            if k != 0 && self.set_looks.get(k).is_some_and(|look| look.hidden) {
                continue;
            }
            let mut g = Self::base_globals(engine, settings, size, settings.mode);
            g.light_vp = light_view_proj.to_cols_array_2d();
            if let Some(mask) = overlays.and_then(|o| o.vertex_id_mask) {
                g.id_color = mask.id_color;
                g.id_more = mask.id_more;
            }
            // The custom preview shader can consume every Surface input. The
            // built-in material path uses only its PBR channels and selected maps.
            g.bg2[3] = if self.custom_mesh.is_some() && settings.mode == ViewMode::Material { 1.0 } else { 0.0 };
            g.size[3] = self.set_looks.get(k).map_or(0.0, |l| l.highlight);
            g.view_proj = vp.to_cols_array_2d();
            g.inv_view_proj = vp.inverse().to_cols_array_2d();
            g.cam_pos = cam.eye().extend(1.0).to_array();
            let (camera_near, camera_far) = cam.clip_planes();
            g.clip[0] = camera_near;
            g.clip[1] = camera_far;
            rs.queue.write_buffer(&self.globals[k + 1], 0, bytemuck::bytes_of(&g));

            let gl_shadow = self.view3d.gl_depth_color
                && settings.key.on
                && matches!(settings.mode, ViewMode::Material | ViewMode::ShadowVisibility)
                // ShadowVisibility always uses the built-in diagnostic shader,
                // even when a custom material shader is loaded but inactive.
                && (self.custom_mesh.is_none() || settings.mode == ViewMode::ShadowVisibility);
            let key = ViewBindGroupKey {
                engine: engine.viewport_binding_identity(),
                environment: env.id,
                slot: k,
                gl_shadow,
            };
            let stale = self.view_bind_groups[k].as_ref().is_none_or(|cached| cached.key != key);
            if stale {
                let bind_group = self.bind_group(&rs.device, engine, env, &self.globals[k + 1], gl_shadow);
                self.view_bind_groups[k] = Some(CachedViewBindGroup { key, bind_group });
            }
        }
        let bg = &self.view_bind_groups[0].as_ref().expect("the viewport needs at least one Texture Set").bind_group;
        let transparent = settings.background == Background::Transparent;
        let t = &self.view3d;
        let mut encoder = rs.device.create_command_encoder(&Default::default());

        if update_screen_paint_depth {
            // This buffer is separate from viewport depth: a surface whose imported
            // normal points away from the camera must not block screen painting.
            // Camera, mesh and visibility changes invalidate it; material edits do not.
            Self::screen_paint_depth_key(vp, size, mesh, shown, &mut self.paint_depth_key_scratch);
            self.paint_depth_key_scratch.extend([mesh.mesh_id as u32, (mesh.mesh_id >> 32) as u32]);
            self.paint_depth_key_scratch.extend(hidden_objects.iter().map(|hidden| if *hidden { 1 } else { 0 }));
            if self.paint_depth_key.as_ref() != Some(&self.paint_depth_key_scratch) {
                self.paint_depth_key.get_or_insert_with(Vec::new).clone_from(&self.paint_depth_key_scratch);
                let paint_depth_color_attachments = t.paint_depth_color.as_ref().map(|color| {
                    vec![Some(wgpu::RenderPassColorAttachment {
                        view: &color.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    })]
                }).unwrap_or_default();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("screen paint depth"),
                    color_attachments: &paint_depth_color_attachments,
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: t.paint_depth_attachment_view(),
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.paint_depth);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                if let Some(draw) = self.object_draw.as_ref() {
                    pass.set_index_buffer(draw.triangles.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        if let (Some(bg), Some(range)) = (self.view_bind_groups.get(k).and_then(Option::as_ref).map(|cached| &cached.bind_group), draw.triangle_ranges.get(k))
                            && range.start < range.end {
                            pass.set_bind_group(0, bg, &[]);
                            pass.draw_indexed(range.clone(), 0, 0..1);
                        }
                    }
                } else {
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        if let Some(bg) = self.view_bind_groups.get(k).and_then(Option::as_ref).map(|cached| &cached.bind_group) {
                            pass.set_bind_group(0, bg, &[]);
                            pass.draw_indexed(mesh.sets[k].index_range(), 0, 0..1);
                        }
                    }
                }
                drop(pass);
            }
    
    
        } else {
            // Camera navigation cannot paint. Invalidate the key so the target
            // is regenerated on the first interactive frame after navigation.
            self.paint_depth_key = None;
        }

        let mut shadow_rebuilt = false;
        if settings.key.on {
            Self::shadow_cache_key(mesh, shown, light_view_proj, hidden_objects, &mut self.shadow_key_scratch);
            if self.force_shadow_rebuild || self.shadow_key.as_ref() != Some(&self.shadow_key_scratch) {
                self.shadow_key.get_or_insert_with(Vec::new).clone_from(&self.shadow_key_scratch);
                let shadow_bg = rs.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("key shadow"),
                    layout: &self.shadow_bgl,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: self.globals[1].as_entire_binding() }],
                });
                let shadow_color_attachments = self.shadow_color.as_ref().map(|color| {
                    vec![Some(wgpu::RenderPassColorAttachment {
                        view: &color.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    })]
                }).unwrap_or_default();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("key shadow"),
                    color_attachments: &shadow_color_attachments,
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_map.view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &shadow_bg, &[]);
                pass.set_pipeline(&self.shadow);
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                if let Some(draw) = self.object_draw.as_ref() {
                    pass.set_index_buffer(draw.triangles.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        if let Some(range) = draw.triangle_ranges.get(k).filter(|range| range.start < range.end) {
                            pass.draw_indexed(range.clone(), 0, 0..1);
                        }
                    }
                } else {
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        pass.draw_indexed(mesh.sets[k].index_range(), 0, 0..1);
                    }
                }
                drop(pass);
                shadow_rebuilt = true;
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3d view"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.color.view,
                    depth_slice: None,
                    resolve_target: t.resolve.as_ref().map(|r| &r.view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(if transparent { wgpu::Color::TRANSPARENT } else { wgpu::Color::BLACK }),
                        // MSAA output is resolved into a separate texture, so its source may be discarded.
                        // On OpenGL the HDR target is single-sample and is read directly by post; it must be stored.
                        store: if t.resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: t.depth_view(),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, bg, &[]);
            if !transparent {
                pass.set_pipeline(&self.sky);
                pass.draw(0..3, 0..1);
            }
            pass.set_pipeline(self.custom_mesh.as_ref().filter(|_| settings.mode == ViewMode::Material).unwrap_or(&self.mesh));
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            if let Some(draw) = self.object_draw.as_ref() {
                pass.set_index_buffer(draw.triangles.slice(..), wgpu::IndexFormat::Uint32);
                for &k in shown {
                    if let (Some(bg), Some(range)) = (self.view_bind_groups.get(k).and_then(Option::as_ref).map(|cached| &cached.bind_group), draw.triangle_ranges.get(k))
                        && range.start < range.end {
                        pass.set_bind_group(0, bg, &[]);
                        pass.draw_indexed(range.clone(), 0, 0..1);
                    }
                }
            } else {
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                for &k in shown {
                    if let Some(bg) = self.view_bind_groups.get(k).and_then(Option::as_ref).map(|cached| &cached.bind_group) {
                        pass.set_bind_group(0, bg, &[]);
                        pass.draw_indexed(mesh.sets[k].index_range(), 0, 0..1);
                    }
                }
            }
            // See-through texels, over everything opaque (the built-in look
            // only; a preview shader cuts them out at half opacity).
            if settings.mode == ViewMode::Material && self.custom_mesh.is_none() {
                pass.set_pipeline(&self.mesh_t);
                if let Some(draw) = self.object_draw.as_ref() {
                    pass.set_index_buffer(draw.triangles.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        if let (Some(bg), Some(e), Some(range)) =
                            (self.view_bind_groups.get(k).and_then(Option::as_ref).map(|cached| &cached.bind_group), engines.get(k), draw.triangle_ranges.get(k))
                            && e.uses_opacity() && range.start < range.end {
                            pass.set_bind_group(0, bg, &[]);
                            pass.draw_indexed(range.clone(), 0, 0..1);
                        }
                    }
                } else {
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        if let (Some(bg), Some(e)) = (self.view_bind_groups.get(k).and_then(Option::as_ref).map(|cached| &cached.bind_group), engines.get(k))
                            && e.uses_opacity() {
                            pass.set_bind_group(0, bg, &[]);
                            pass.draw_indexed(mesh.sets[k].index_range(), 0, 0..1);
                        }
                    }
                }
            }
            pass.set_bind_group(0, bg, &[]);
            if settings.show_wire_3d {
                pass.set_pipeline(&self.wire3d);
                if let Some(draw) = self.object_draw.as_ref() {
                    pass.set_index_buffer(draw.edges.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        if let Some(range) = draw.edge_ranges.get(k).filter(|range| range.start < range.end) {
                            pass.draw_indexed(range.clone(), 0, 0..1);
                        }
                    }
                } else {
                    pass.set_index_buffer(mesh.edges.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        pass.draw_indexed(mesh.sets[k].edges.clone(), 0, 0..1);
                    }
                }
            }
            if settings.show_seams_3d && mesh.seam_count > 0 {
                pass.set_pipeline(&self.seam3d);
                if let Some(draw) = self.object_draw.as_ref() {
                    pass.set_index_buffer(draw.seams.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        if let Some(range) = draw.seam_ranges.get(k).filter(|range| range.start < range.end) {
                            pass.draw_indexed(range.clone(), 0, 0..1);
                        }
                    }
                } else {
                    pass.set_index_buffer(mesh.seams.slice(..), wgpu::IndexFormat::Uint32);
                    for &k in shown {
                        pass.draw_indexed(mesh.sets[k].seams.clone(), 0, 0..1);
                    }
                }
            }
            if let Some(overlays) = overlays {
                for (slot, o) in overlays.slots.iter().enumerate() {
                    if let Some((buffer, count)) = &o.tris {
                        let id_mask = slot == OverlaySlot::VertexColors as usize && overlays.vertex_id_mask.is_some();
                        pass.set_pipeline(if id_mask { &self.overlay_id_tris } else { &self.overlay_tris });
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..*count, 0..1);
                    }
                    if let Some((buffer, count)) = &o.lines {
                        pass.set_pipeline(&self.overlay_lines);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..*count, 0..1);
                    }
                }
            }
        }
        let t = &self.view3d;
        let hdr = t.resolve.as_ref().unwrap_or(&t.color);
        let display = t.display.as_ref().expect("3D view has a display image");
        let raw = settings.mode != ViewMode::Material;
        self.post.record(rs, &mut encoder, hdr, &display.view, &settings.post, settings.exposure, raw);
        rs.queue.submit([encoder.finish()]);
        if shadow_rebuilt {
            self.force_shadow_rebuild = false;
            #[cfg(test)]
            { self.shadow_rebuild_count = self.shadow_rebuild_count.saturating_add(1); }
        }
        if cacheable {
            match self.view3d_cache_key.as_mut() {
                Some(key) => key.update(
                    size, engines, env, mesh, cam, settings, &self.set_looks, hidden_objects,
                    overlay_generation, update_screen_paint_depth, source_mesh.is_some(),
                ),
                None => {
                    self.view3d_cache_key = Some(View3dCacheKey::new(
                        size, engines, env, mesh, cam, settings, &self.set_looks, hidden_objects,
                        overlay_generation, update_screen_paint_depth, source_mesh.is_some(),
                    ));
                }
            }
        }
    }

    /// Draws texture set `set` of the mesh, painted by `engine`, flat.
    pub fn render_2d(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: [u32; 2],
        engine: &Engine,
        env: &Environment,
        mesh: &GpuMesh,
        set: usize,
        cam: &Cam2d,
        settings: &ViewSettings,
    ) {
        self.view2d.ensure_size(rs, size);
        let size = self.view2d.size;
        let cache_key = View2dCacheKey {
            size,
            mesh_id: mesh.mesh_id,
            set,
            engine: ViewEngineStamp::new(engine),
            environment: env.id,
            camera: *cam,
            settings: *settings,
        };
        if self.view2d_cache_key == Some(cache_key) {
            crate::startup_trace::count("viewport 2D cache hits", 1);
            #[cfg(test)]
            { self.view2d_cache_hits = self.view2d_cache_hits.saturating_add(1); }
            return;
        }
        crate::startup_trace::count("viewport 2D cache misses", 1);
        let _render = crate::startup_trace::span("viewport 2D: encode and submit");
        let mut g = Self::base_globals(engine, settings, size, settings.uv_mode);
        g.view2d = [cam.zoom, cam.pan.x, cam.pan.y, 0.0];
        g.extra[3] = settings.uv_wire_opacity;
        rs.queue.write_buffer(&self.globals[0], 0, bytemuck::bytes_of(&g));
        let bind_key = ViewBindGroupKey {
            engine: engine.viewport_binding_identity(),
            environment: env.id,
            slot: usize::MAX,
            gl_shadow: false,
        };
        let stale = self.view2d_bind_group.as_ref().is_none_or(|cached| cached.key != bind_key);
        if stale {
            let bind_group = self.bind_group(&rs.device, engine, env, &self.globals[0], false);
            self.view2d_bind_group = Some(CachedViewBindGroup { key: bind_key, bind_group });
        }
        let bg = &self.view2d_bind_group.as_ref().expect("the UV view needs a bind group").bind_group;
        let (edges, seams) = mesh.sets.get(set).map_or((0..mesh.edge_count, 0..mesh.seam_count), |s| (s.edges.clone(), s.seams.clone()));

        let mut encoder = rs.device.create_command_encoder(&Default::default());
        {
            let bg_color = wgpu::Color { r: 0.018, g: 0.018, b: 0.02, a: 1.0 };
            let mut pass = gpu::pass(
                &mut encoder,
                "2d view",
                &[gpu::color_attachment(&self.view2d.color.view, wgpu::LoadOp::Clear(bg_color))],
            );
            pass.set_bind_group(0, bg, &[]);
            pass.set_pipeline(&self.quad);
            pass.draw(0..6, 0..1);
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            if settings.show_wire {
                pass.set_pipeline(&self.wire);
                pass.set_index_buffer(mesh.edges.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(edges, 0, 0..1);
            }
            if settings.show_seams_2d && !seams.is_empty() {
                pass.set_pipeline(&self.seam2d);
                pass.set_index_buffer(mesh.seams.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(seams, 0, 0..1);
            }
        }
        rs.queue.submit([encoder.finish()]);
        self.view2d_cache_key = Some(cache_key);
    }
}

/// A camera-independent shadow cache key. Geometry replacement is handled by
/// explicit invalidation at the app's mesh-load boundary; this key covers all
/// mutable inputs that affect the shadow pass itself.
#[cfg(test)]
mod object_visibility_index_tests {
    use super::filter_indices_by_object;

    #[test]
    fn hidden_object_is_removed_without_reordering_other_sets() {
        let indices = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let owners = [0, 1, 0];
        let ranges = [0..2, 2..3];
        let (packed, draw_ranges) = filter_indices_by_object(&indices, &owners, &ranges, 3, &[false, true]);
        assert_eq!(packed, [0, 1, 2, 6, 7, 8]);
        assert_eq!(draw_ranges, vec![0..3, 3..6]);
    }

    #[test]
    fn a_single_imported_object_can_be_fully_hidden() {
        let indices = [0, 1, 2, 3, 4, 5];
        let owners = [0, 0];
        let ranges = [0..2];
        let (packed, draw_ranges) =
            filter_indices_by_object(&indices, &owners, &ranges, 3, &[true]);
        assert!(packed.is_empty());
        assert_eq!(draw_ranges, vec![0..0]);
    }

    #[test]
    fn unowned_edges_remain_visible_while_hidden_object_edges_are_removed() {
        let indices = [0, 1, 2, 3, 4, 5];
        let owners = [0, 1, u32::MAX];
        let ranges = [0..3];
        let (packed, draw_ranges) = filter_indices_by_object(&indices, &owners, &ranges, 2, &[false, true]);
        assert_eq!(packed, [0, 1, 4, 5]);
        assert_eq!(draw_ranges, vec![0..4]);
    }
}

#[cfg(test)]
mod visible_shadow_bounds_tests {
    use super::ViewRenderer;
    use crate::mesh::{MeshSet, Vertex};
    use glam::Vec3;

    fn vertex(pos: [f32; 3]) -> Vertex {
        Vertex { pos, normal: [0.0, 1.0, 0.0], uv: [0.0; 2], tangent: [1.0, 0.0, 0.0, 1.0] }
    }

    fn set(start: u32, end: u32) -> MeshSet {
        MeshSet { name: "test".into(), tris: start..end, edges: 0..0, seams: 0..0 }
    }

    #[test]
    fn shadow_bounds_only_include_shown_sets_and_unhidden_objects() {
        let vertices = [
            vertex([0.0, 0.0, 0.0]),
            vertex([1.0, 0.0, 0.0]),
            vertex([0.0, 1.0, 0.0]),
            vertex([100.0, 100.0, 100.0]),
            vertex([101.0, 100.0, 100.0]),
            vertex([100.0, 101.0, 100.0]),
        ];
        let indices = [0, 1, 2, 3, 4, 5];
        let sets = [set(0, 1), set(1, 2)];
        let owners = [0, 1];

        let bounds = ViewRenderer::visible_mesh_bounds(
            &vertices, &indices, &sets, &owners, &[0, 1], &[false, true],
        ).expect("the visible triangle should produce bounds");

        assert_eq!(bounds.0, Vec3::ZERO);
        assert_eq!(bounds.1, Vec3::new(1.0, 1.0, 0.0));
    }

    #[test]
    fn shadow_bounds_follow_visible_texture_sets() {
        let vertices = [
            vertex([0.0, 0.0, 0.0]),
            vertex([1.0, 0.0, 0.0]),
            vertex([0.0, 1.0, 0.0]),
            vertex([8.0, 8.0, 8.0]),
            vertex([9.0, 8.0, 8.0]),
            vertex([8.0, 9.0, 8.0]),
        ];
        let indices = [0, 1, 2, 3, 4, 5];
        let sets = [set(0, 1), set(1, 2)];
        let bounds = ViewRenderer::visible_mesh_bounds(
            &vertices, &indices, &sets, &[], &[1], &[],
        ).expect("the shown texture set should produce bounds");

        assert_eq!(bounds.0, Vec3::new(8.0, 8.0, 8.0));
        assert_eq!(bounds.1, Vec3::new(9.0, 9.0, 8.0));
    }
}

fn make_shadow_cache_key(
    light_view_proj: Mat4,
    index_count: u32,
    sets: &[crate::mesh::MeshSet],
    shown: &[usize],
    key: &mut Vec<u32>,
) {
    key.clear();
    key.extend(light_view_proj.to_cols_array().into_iter().map(f32::to_bits));
    key.extend([index_count, sets.len() as u32, shown.len() as u32]);
    for &set in shown {
        let range = sets[set].index_range();
        key.extend([set as u32, range.start, range.end]);
    }
}

#[cfg(test)]
mod walk_navigation_tests {
    use super::*;

    #[test]
    fn walk_look_rotates_without_moving_the_camera() {
        let mut cam = OrbitCam::default();
        let eye_before = cam.eye();
        let forward_before = (cam.target - eye_before).normalize();
        cam.walk_look(Vec2::new(120.0, -30.0), 0.0025);
        let eye_after = cam.eye();
        let forward_after = (cam.target - eye_after).normalize();

        assert!(eye_before.distance(eye_after) < 1e-5);
        assert!(forward_before.distance(forward_after) > 0.05);
        assert!((forward_after.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn walk_look_scales_with_fov_without_moving_the_eye() {
        let mut narrow = OrbitCam::default();
        let mut wide = OrbitCam { fov_y: 90.0_f32.to_radians(), ..OrbitCam::default() };
        let narrow_eye = narrow.eye();
        let wide_eye = wide.eye();

        narrow.walk_look(Vec2::new(20.0, 10.0), 0.0025);
        wide.walk_look(Vec2::new(20.0, 10.0), 0.0025);

        assert!(narrow.eye().distance(narrow_eye) < 1e-5);
        assert!(wide.eye().distance(wide_eye) < 1e-5);
        let narrow_rotation = (narrow.yaw - 0.6).abs();
        let wide_rotation = (wide.yaw - 0.6).abs();
        assert!(wide_rotation > narrow_rotation);
    }

    #[test]
    fn walk_look_clamps_extreme_mouse_delta_without_teleporting() {
        let mut cam = OrbitCam::default();
        let eye_before = cam.eye();

        cam.walk_look(Vec2::splat(1_000_000.0), 0.0025);

        assert!(cam.eye().distance(eye_before) < 1e-5);
        assert!((cam.target - eye_before).length() > 0.0);
        assert!(cam.yaw.abs() < 1.0);
    }

    #[test]
    fn walk_look_ignores_non_finite_mouse_delta() {
        let mut cam = OrbitCam::default();
        let eye_before = cam.eye();
        let target_before = cam.target;

        cam.walk_look(Vec2::new(f32::NAN, 0.0), 0.0025);

        assert!(cam.eye().distance(eye_before) < 1e-5);
        assert_eq!(cam.target, target_before);
    }

    #[test]
    fn focus_on_accepts_far_focus_and_preserves_camera_position() {
        let mut cam = OrbitCam::default();
        let eye_before = cam.eye();
        let focus = eye_before + Vec3::Z * 100.0;

        cam.focus_on(focus);

        assert!(cam.eye().distance(eye_before) < 1e-5);
        assert_eq!(cam.target, focus);
        assert!((cam.dist - 100.0).abs() < 1e-4);
        assert!(cam.clip_planes().1 > cam.dist);
    }

    #[test]
    fn focus_on_surface_preserves_eye_and_looks_at_exact_hit() {
        let mut cam = OrbitCam::default();
        cam.walk_look(Vec2::new(135.0, -42.0), 0.0025);
        cam.walk_move(1.0, 0.2, 0.0, 2.0, 2.0);
        let eye_before = cam.eye();
        let forward_before = (cam.target - eye_before).normalize();
        let focus = eye_before + forward_before * 2.75;

        cam.focus_on(focus);

        let eye_after = cam.eye();
        let forward_after = (cam.target - eye_after).normalize();
        assert!(eye_before.distance(eye_after) < 1e-5);
        assert!(forward_before.distance(forward_after) < 1e-5);
        assert!(cam.target.distance(focus) < 1e-5);
        assert!((cam.dist - 2.75).abs() < 1e-5);
    }

    #[test]
    fn close_surface_focus_is_not_pushed_away_from_hit() {
        let mut cam = OrbitCam::default();
        cam.walk_look(Vec2::new(25.0, -10.0), 0.0025);
        cam.walk_move(0.0, 0.0, 0.0, 0.0, 1.0);
        let eye_before = cam.eye();
        let forward = (cam.target - eye_before).normalize();
        let close_hit = eye_before + forward * 0.466;

        cam.focus_on(close_hit);

        assert!(eye_before.distance(cam.eye()) < 1e-5);
        assert!(cam.target.distance(close_hit) < 1e-5);
        assert!((cam.dist - 0.466).abs() < 1e-5);
    }

    #[test]
    fn walk_move_translates_camera_and_target_together() {
        let mut cam = OrbitCam::default();
        let eye_before = cam.eye();
        let target_before = cam.target;
        let forward_before = (cam.target - eye_before).normalize();

        cam.walk_move(1.0, 0.0, 0.0, 1.0, 3.0);

        let eye_after = cam.eye();
        let forward_after = (cam.target - eye_after).normalize();
        assert!(eye_before.distance(eye_after) > 2.9);
        assert!(target_before.distance(cam.target) > 2.9);
        assert!(forward_before.distance(forward_after) < 1e-5);
    }
}

#[cfg(test)]
mod shadow_cache_tests {
    use super::*;
    use crate::mesh::MeshSet;

    fn set(name: &str, start: u32, end: u32) -> MeshSet {
        MeshSet { name: name.into(), tris: start..end, edges: 0..0, seams: 0..0 }
    }

    #[test]
    fn shadow_cache_key_is_stable_for_unchanged_inputs() {
        let sets = [set("Body", 0, 2), set("Rotor", 2, 4)];
        let shown = [0, 1];
        let mut first = Vec::new();
        let mut second = Vec::new();
        make_shadow_cache_key(Mat4::IDENTITY, 12, &sets, &shown, &mut first);
        make_shadow_cache_key(Mat4::IDENTITY, 12, &sets, &shown, &mut second);
        assert_eq!(first, second);
    }

    #[test]
    fn shadow_cache_key_changes_with_light_or_visible_texture_sets() {
        let sets = [set("Body", 0, 2), set("Rotor", 2, 4)];
        let both = [0, 1];
        let body_only = [0];
        let mut original = Vec::new();
        let mut moved_light = Vec::new();
        let mut hidden_set = Vec::new();
        let mut changed_ranges = Vec::new();
        make_shadow_cache_key(Mat4::IDENTITY, 12, &sets, &both, &mut original);
        make_shadow_cache_key(Mat4::from_translation(Vec3::X), 12, &sets, &both, &mut moved_light);
        make_shadow_cache_key(Mat4::IDENTITY, 12, &sets, &body_only, &mut hidden_set);
        let changed_mesh_ranges = [set("Body", 0, 3), set("Rotor", 3, 4)];
        make_shadow_cache_key(Mat4::IDENTITY, 12, &changed_mesh_ranges, &both, &mut changed_ranges);
        assert_ne!(original, moved_light);
        assert_ne!(original, hidden_set);
        assert_ne!(original, changed_ranges);
    }
}


#[cfg(test)]
mod gl_view_shader_tests {
    use super::view_shader_source;

    #[test]
    fn gl_view_shader_omits_shadow_texture_and_keeps_material_features() {
        let gl = view_shader_source(true, true);
        assert!(!gl.contains("@binding(16) var shadow_map"));
        assert!(!gl.contains("@binding(17) var shadow_samp"));
        assert!(gl.contains("fn key_shadow(p: vec3<f32>, gn: vec3<f32>) -> f32 {"));
        assert!(gl.contains("if (g.bg2.w > 0.5 && i32(g.params.x) != 26) {"),
            "custom preview must not suppress the Shadow Visibility diagnostic");
        assert!(gl.contains("let encoded = textureLoad(t_wpos, coord, 0).rgb;"));
        assert!(gl.contains("return lit / 9.0;"));
        assert!(gl.contains("var t_spec: texture_2d<f32>"));
        assert!(gl.contains("var t_wnrm: texture_2d<f32>"));
        assert!(gl.contains("var t_wpos: texture_2d<f32>"));

        let vk = view_shader_source(false, false);
        assert!(vk.contains("@binding(16) var shadow_map"));
        assert!(vk.contains("textureSampleCompareLevel(shadow_map"));
    }
}


#[cfg(test)]
mod custom_param_cache_tests {
    use super::{CUSTOM_PARAMS, custom_param_bits};

    #[test]
    fn identical_custom_preview_parameters_have_identical_cache_keys() {
        let values = [[0.25, 0.5, 0.75, 1.0], [2.0, 3.0, 4.0, 5.0]];
        assert_eq!(custom_param_bits(&values), custom_param_bits(&values));
    }

    #[test]
    fn changed_custom_preview_parameter_changes_cache_key() {
        let first = [[0.25, 0.5, 0.75, 1.0]];
        let second = [[0.25, 0.5, 0.75, 0.9]];
        assert_ne!(custom_param_bits(&first), custom_param_bits(&second));
    }

    #[test]
    fn shorter_parameter_list_clears_stale_values() {
        let longer = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
        let short = [[1.0, 2.0, 3.0, 4.0]];
        let bits = custom_param_bits(&short);
        assert_eq!(bits[0], longer[0].map(f32::to_bits));
        assert_eq!(bits[1], [0; 4]);
        assert_eq!(bits.len(), CUSTOM_PARAMS);
    }
}

#[cfg(test)]
mod camera_frame_tests {
    use super::{OrbitCam, CAMERA_MIN_DISTANCE};
    use glam::Vec3;

    #[test]
    fn frame_bounds_centers_the_camera_on_the_mesh() {
        let mut cam = OrbitCam::default();
        cam.frame_bounds(Vec3::new(-1.0, -0.5, -0.25), Vec3::new(1.0, 0.5, 0.25), 1.0);
        assert!((cam.target - Vec3::ZERO).length() < 1e-6);
        assert!(cam.dist > 2.0 && cam.dist < 10.0);
    }

    #[test]
    fn frame_bounds_accounts_for_narrow_docked_viewports() {
        let bounds_min = Vec3::splat(-1.0);
        let bounds_max = Vec3::splat(1.0);
        let mut portrait = OrbitCam::default();
        let mut landscape = OrbitCam::default();
        portrait.frame_bounds(bounds_min, bounds_max, 0.7);
        landscape.frame_bounds(bounds_min, bounds_max, 1.6);
        assert!(portrait.dist > landscape.dist);
    }

    #[test]
    fn frame_bounds_ignores_non_finite_inputs() {
        let mut cam = OrbitCam::default();
        let original = cam;
        cam.frame_bounds(Vec3::splat(f32::NAN), Vec3::ONE, 1.0);
        assert!(cam == original);
    }

    #[test]
    fn orbit_distance_can_move_beyond_the_old_40_unit_limit() {
        let mut cam = OrbitCam::default();
        cam.set_distance(250.0);
        assert_eq!(cam.dist, 250.0);
        let (near, far) = cam.clip_planes();
        assert!(near > 0.0 && far > 250.0);

        cam.set_distance(0.0);
        assert_eq!(cam.dist, super::CAMERA_MIN_DISTANCE);
    }

    #[test]
    fn focus_on_keeps_a_far_orbit_distance() {
        let mut cam = OrbitCam::default();
        let focus = cam.eye() + Vec3::new(0.0, 0.0, 500.0);
        cam.focus_on(focus);
        assert!((cam.target - focus).length() < 1e-5);
        assert!(cam.dist > 400.0);
        assert!(cam.clip_planes().1 > cam.dist);
    }

    #[test]
    fn near_clip_scales_with_camera_distance_for_depth_precision() {
        let mut close = OrbitCam::default();
        close.set_distance(10.0);
        let mut far = OrbitCam::default();
        far.set_distance(1_000.0);
        let (close_near, close_far) = close.clip_planes();
        let (far_near, far_far) = far.clip_planes();
        assert!(far_near > close_near);
        assert!(far_far > close_far);
        assert!(far_far / far_near < 20_000.0);
    }

    #[test]
    fn default_camera_keeps_depth_precision_close_to_original() {
        let cam = OrbitCam::default();
        let (near, far) = cam.clip_planes();
        assert!(near >= 0.02);
        assert!(far / near < 10_000.0, "depth ratio unexpectedly wide: {}", far / near);
    }

    #[test]
    fn close_camera_keeps_a_small_but_safe_near_plane() {
        let mut cam = OrbitCam::default();
        cam.set_distance(CAMERA_MIN_DISTANCE);
        let (near, far) = cam.clip_planes();
        assert!(near >= 0.0001);
        assert!(far > near);
        assert!(far / near <= 10_001.0, "close-up depth ratio unexpectedly wide: {}", far / near);
        assert!(far < 2.0, "extreme close-up should not retain the 100-unit far plane: {far}");
    }

    #[test]
    fn frame_bounds_preserves_wide_field_of_view() {
        let mut cam = OrbitCam { fov_y: 110.0_f32.to_radians(), ..OrbitCam::default() };
        cam.frame_bounds(Vec3::splat(-1.0), Vec3::splat(1.0), 1.0);
        assert!((cam.fov_y.to_degrees() - 110.0).abs() < 1e-4);
    }
}



#[cfg(test)]
mod vertex_id_overlay_shader_tests {
    const SHADER: &str = include_str!("shaders/view.wgsl");

    #[test]
    fn vertex_id_preview_tests_interpolated_rgb_in_the_fragment_shader() {
        assert!(SHADER.contains("distance(in.color.rgb, g.id_color.rgb)"));
        assert!(SHADER.contains("distance(in.color.rgb, g.id_more[k].xyz)"));
        assert!(SHADER.contains("let tolerance = max(g.id_color.w, 1e-3)"));
    }

    #[test]
    fn categorical_id_view_uses_exact_texels_without_changing_custom_map_filtering() {
        assert!(SHADER.contains("s.e = textureLoad(map_e, coord, 0)"));
        assert!(SHADER.contains("if (custom_preview) {"));
        assert!(SHADER.contains("s.e = textureSampleLevel(map_e, samp, uv, 0.0)"));
        assert!(SHADER.contains("} else if (mode == 18) {"));
    }
}
