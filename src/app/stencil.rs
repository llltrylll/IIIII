//! A screen-space image stencil for masking brush strokes or painting decals.
//! The image stays editable in the viewport; its mask is packed into alpha.

use super::{PainterApp, ViewKind, labeled, section, slider, theme};
use crate::engine::Stencil;
use crate::gpu::{self, Tex};
use eframe::{egui, wgpu};
use egui::{Color32, Rect, Stroke, pos2, vec2};
use glam::Vec2;
use std::sync::Arc;

const MAX_EDGE: u32 = 4096;
const STENCIL_EXT: [&str; 7] = ["png", "jpg", "jpeg", "tga", "bmp", "tif", "tiff"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StencilSource {
    Auto,
    Alpha,
    Brightness,
    Red,
    Green,
    Blue,
}

impl StencilSource {
    const ALL: [Self; 6] = [Self::Auto, Self::Alpha, Self::Brightness, Self::Red, Self::Green, Self::Blue];

    fn name(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Alpha => "Alpha",
            Self::Brightness => "Brightness",
            Self::Red => "Red",
            Self::Green => "Green",
            Self::Blue => "Blue",
        }
    }

    fn tip(self) -> &'static str {
        match self {
            Self::Auto => "Use alpha when the image has transparency; otherwise use brightness.",
            Self::Alpha => "The image's alpha channel controls where paint passes.",
            Self::Brightness => "Bright pixels pass paint; dark pixels block it.",
            Self::Red => "Use the red channel as the stencil mask.",
            Self::Green => "Use the green channel as the stencil mask.",
            Self::Blue => "Use the blue channel as the stencil mask.",
        }
    }

}

struct StencilImage {
    name: String,
    file: image::RgbaImage,
    tex: Arc<Tex>,
    handle: egui::TextureHandle,
}

pub(super) struct StencilState {
    image: Option<StencilImage>,
    pub on: bool,
    pub colors: bool,
    source: StencilSource,
    center: Vec2,
    scale: f32,
    angle: f32,
    overlay: f32,
    /// Changes when the image asset is replaced, even if its name and dimensions match.
    revision: u64,
}

impl Default for StencilState {
    fn default() -> Self {
        Self {
            image: None,
            on: true,
            colors: false,
            source: StencilSource::Auto,
            center: Vec2::splat(0.5),
            scale: 0.6,
            angle: 0.0,
            overlay: 0.35,
            revision: 0,
        }
    }
}

impl StencilState {
    /// Inputs that change how a painted path samples the stencil.
    pub(super) fn paint_signature(&self) -> String {
        format!(
            "{:?}",
            (self.revision, self.on, self.colors, self.source, self.center, self.scale, self.angle,
                self.image.as_ref().map(|image| (image.name.as_str(), image.file.width(), image.file.height())))
        )
    }

    fn active(&self) -> Option<&StencilImage> {
        self.image.as_ref().filter(|_| self.on)
    }

    fn aspect(&self) -> f32 {
        self.image.as_ref().map_or(1.0, |img| img.file.width() as f32 / img.file.height().max(1) as f32)
    }

    fn frame(&self, size: Vec2) -> (Vec2, Vec2, f32) {
        let half_h = self.scale * size.y * 0.5;
        (self.center * size, Vec2::new(half_h * self.aspect(), half_h), self.angle.to_radians())
    }
}

/// Keeps the source image's RGB and stores the chosen mask in alpha.
fn stencil_pixels(file: &image::RgbaImage, source: StencilSource) -> image::RgbaImage {
    let has_transparency = file.pixels().any(|p| p[3] < 255);
    let mut out = file.clone();
    for (dst, src) in out.pixels_mut().zip(file.pixels()) {
        let mask = match source {
            StencilSource::Auto if has_transparency => src[3],
            StencilSource::Auto | StencilSource::Brightness => {
                ((src[0] as f32 * 0.2126 + src[1] as f32 * 0.7152 + src[2] as f32 * 0.0722).round()) as u8
            }
            StencilSource::Alpha => src[3],
            StencilSource::Red => src[0],
            StencilSource::Green => src[1],
            StencilSource::Blue => src[2],
        };
        dst[3] = mask;
    }
    out
}

impl PainterApp {
    fn load_stencil(&mut self, path: &std::path::Path, ctx: &egui::Context) {
        let name = path.file_name().map_or("image".into(), |n| n.to_string_lossy().into_owned());
        let file = match image::open(path) {
            Ok(img) => {
                let img = if img.width().max(img.height()) > MAX_EDGE {
                    img.resize(MAX_EDGE, MAX_EDGE, image::imageops::FilterType::Triangle)
                } else {
                    img
                };
                img.into_rgba8()
            }
            Err(e) => {
                self.status = format!("Couldn't read {name}: {e}");
                return;
            }
        };
        let previous_source = self.stencil.source;
        self.stencil.source = StencilSource::Auto;
        match self.upload_stencil(name, file, ctx) {
            Ok(image) => {
                self.stencil.revision = self.stencil.revision.wrapping_add(1);
                self.stencil.image = Some(image);
                self.stencil.on = true;
                self.status = "Stencil loaded. Hold S over the view: drag to move, right-drag to scale and turn.".into();
            }
            Err(e) => {
                self.stencil.source = previous_source;
                self.status = format!("Stencil couldn't be uploaded to the GPU: {e}");
            }
        }
    }

    fn upload_stencil(&self, name: String, file: image::RgbaImage, ctx: &egui::Context) -> Result<StencilImage, String> {
        let pixels = stencil_pixels(&file, self.stencil.source);
        let size = [pixels.width() as usize, pixels.height() as usize];
        let handle = ctx.load_texture(
            format!("stencil {name}"),
            egui::ColorImage::from_rgba_unmultiplied(size, pixels.as_raw()),
            egui::TextureOptions::LINEAR,
        );
        let tex = Arc::new(crate::gpu::capture(&self.rs.device, || {
            crate::gpu::upload_mips(
                &self.rs.device,
                &self.rs.queue,
                pixels,
                wgpu::TextureFormat::Rgba8Unorm,
                "stencil",
            )
        })?);
        Ok(StencilImage { name, file, tex, handle })
    }

    /// The mask for a stroke in this view; None means no active stencil.
    pub(super) fn stencil_for(&self, kind: ViewKind) -> Option<Stencil> {
        let img = self.stencil.active()?;
        let [w, h] = match kind {
            ViewKind::V3d => self.views.view3d.size,
            ViewKind::V2d => self.views.view2d.size,
        };
        let (center, half, angle) = self.stencil.frame(Vec2::new(w as f32, h as f32));
        Some(Stencil {
            tex: img.tex.clone(),
            uniform: [center.x, center.y, half.x, half.y, angle.cos(), angle.sin(), 1.0, 0.0],
            colors: self.stencil.colors,
        })
    }

    /// Holding S captures input for moving, scaling and rotating the stencil.
    pub(super) fn stencil_input(&mut self, ui: &egui::Ui, rect: Rect, resp: &egui::Response) -> bool {
        if self.stencil.active().is_none() || !resp.hovered() || ui.ctx().egui_wants_keyboard_input() {
            return false;
        }
        let (held, delta) = ui.input(|i| (i.key_down(egui::Key::S), i.pointer.delta()));
        if !held {
            return false;
        }
        let size = Vec2::new(rect.width(), rect.height()).max(Vec2::ONE);
        if resp.dragged_by(egui::PointerButton::Primary) {
            self.stencil.center += Vec2::new(delta.x, delta.y) / size;
        } else if resp.dragged_by(egui::PointerButton::Secondary) {
            self.stencil.scale = (self.stencil.scale * (-delta.y * 0.01).exp()).clamp(0.02, 20.0);
            self.stencil.angle = (self.stencil.angle + delta.x * 0.4 + 180.0).rem_euclid(360.0) - 180.0;
        }
        ui.ctx().set_cursor_icon(egui::CursorIcon::Move);
        true
    }

    pub(super) fn draw_stencil(&self, painter: &egui::Painter, rect: Rect) {
        let Some(img) = self.stencil.active() else { return };
        let (center, half, angle) = self.stencil.frame(Vec2::new(rect.width(), rect.height()));
        let (cos, sin) = (angle.cos(), angle.sin());
        let at = |x: f32, y: f32| {
            let (dx, dy) = (x * half.x, y * half.y);
            rect.min + vec2(center.x + dx * cos - dy * sin, center.y + dx * sin + dy * cos)
        };
        let tint = Color32::from_white_alpha((self.stencil.overlay * 255.0) as u8);
        let mut mesh = egui::Mesh::with_texture(img.handle.id());
        for (x, y, u, v) in [(-1.0, -1.0, 0.0, 0.0), (1.0, -1.0, 1.0, 0.0), (1.0, 1.0, 1.0, 1.0), (-1.0, 1.0, 0.0, 1.0)] {
            mesh.vertices.push(egui::epaint::Vertex { pos: at(x, y), uv: pos2(u, v), color: tint });
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3]);
        painter.add(egui::Shape::mesh(mesh));
        let outline = vec![at(-1.0, -1.0), at(1.0, -1.0), at(1.0, 1.0), at(-1.0, 1.0)];
        painter.add(egui::Shape::closed_line(outline, Stroke::new(1.0, theme::ACCENT.gamma_multiply(0.7))));
    }

    pub(super) fn stencil_section(&mut self, ui: &mut egui::Ui) {
        section(ui, "Stencil");
        labeled(ui, "Image", |ui| {
            if let Some(img) = &self.stencil.image {
                let name = img.name.clone();
                ui.add(egui::Label::new(name.as_str()).truncate()).on_hover_text(name);
                if ui.small_button("✕").on_hover_text("Remove the stencil").clicked() {
                    self.stencil.image = None;
                }
            }
            let label = if self.stencil.image.is_some() { "Replace…" } else { "Load image…" };
            if ui.button(theme::with_icon(crate::icons::IMAGES, label)).clicked()
                && let Some(path) = rfd::FileDialog::new().add_filter("Image", &STENCIL_EXT).pick_file()
            {
                self.load_stencil(&path, ui.ctx());
            }
        });
        if self.stencil.image.is_none() {
            ui.label(
                egui::RichText::new("An image held over the view that the brush paints through: logos, decals, patterns.")
                    .small()
                    .color(theme::TEXT_DIM),
            );
            return;
        }
        labeled(ui, "Use", |ui| ui.checkbox(&mut self.stencil.on, "").on_hover_text("Paint through the stencil (off: hide it)"));
        labeled(ui, "Paint its colors", |ui| {
            ui.checkbox(&mut self.stencil.colors, "")
                .on_hover_text("The brush lays down the image's colors instead of the brush color: decals. Other channels still use the brush.")
        });
        let before = self.stencil.source;
        labeled(ui, "Mask source", |ui| {
            egui::ComboBox::from_id_salt("stencil_source")
                .selected_text(before.name())
                .show_ui(ui, |ui| {
                    for source in StencilSource::ALL {
                        ui.selectable_value(&mut self.stencil.source, source, source.name()).on_hover_text(source.tip());
                    }
                });
        });
        if self.stencil.source != before
            && let Some(img) = self.stencil.image.take()
        {
            match self.upload_stencil(img.name.clone(), img.file.clone(), ui.ctx()) {
                Ok(reloaded) => {
                    self.stencil.revision = self.stencil.revision.wrapping_add(1);
                    self.stencil.image = Some(reloaded);
                }
                Err(e) => {
                    self.stencil.source = before;
                    self.stencil.image = Some(img);
                    self.status = format!("Stencil mask couldn't be changed: {e}");
                }
            }
        }
        slider(ui, "Scale", &mut self.stencil.scale, 0.02..=20.0);
        slider(ui, "Rotation", &mut self.stencil.angle, -180.0..=180.0);
        slider(ui, "Show", &mut self.stencil.overlay, 0.0..=1.0);
        ui.horizontal(|ui| {
            if ui.button("Center").on_hover_text("Back to the middle of the view, upright").clicked() {
                (self.stencil.center, self.stencil.angle) = (Vec2::splat(0.5), 0.0);
            }
            if ui.button("Fit").on_hover_text("As tall as 60% of the view").clicked() {
                self.stencil.scale = 0.6;
            }
        });
        ui.label(egui::RichText::new("Hold S over the view: drag to move, right-drag to scale and turn.").small().color(theme::TEXT_DIM));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stencil_preserves_colors_and_uses_selected_mask_channel() {
        let mut file = image::RgbaImage::new(2, 1);
        file.put_pixel(0, 0, image::Rgba([255, 0, 0, 255]));
        file.put_pixel(1, 0, image::Rgba([0, 0, 255, 0]));
        let auto = stencil_pixels(&file, StencilSource::Auto);
        assert_eq!(auto.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(auto.get_pixel(1, 0).0, [0, 0, 255, 0]);
        let blue = stencil_pixels(&file, StencilSource::Blue);
        assert_eq!(blue.get_pixel(0, 0)[3], 0);
        assert_eq!(blue.get_pixel(1, 0)[3], 255);
    }

    #[test]
    fn stencil_frame_uses_view_dimensions_and_image_aspect() {
        let state = StencilState { scale: 0.5, center: Vec2::new(0.25, 0.5), ..Default::default() };
        let (center, half, _) = state.frame(Vec2::new(800.0, 400.0));
        assert_eq!(center, Vec2::new(200.0, 200.0));
        assert_eq!(half, Vec2::new(100.0, 100.0));
    }
}
