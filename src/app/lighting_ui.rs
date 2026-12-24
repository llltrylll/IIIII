//! Camera lens and editable viewport lighting controls.
use super::*;
use crate::viewport::{OrbitCam, PointLight, MAX_POINT_LIGHTS};
use glam::Vec3;

/// Keep auto-created lights near the model focus even when the camera is zoomed far out.
fn camera_light_position(cam: &OrbitCam, horizontal_offset: f32, vertical_offset: f32) -> Vec3 {
    let (right, up) = cam.basis();
    let forward = (cam.target - cam.eye()).normalize_or_zero();
    let in_front_distance = (cam.dist * 0.4).clamp(0.25, 3.0);
    cam.target - forward * in_front_distance + right * horizontal_offset + up * vertical_offset
}

impl PainterApp {
    pub(super) fn toggle_point_light_move(&mut self) {
        self.drag_point_light = None;
        self.point_light_pointer_capture = false;
        let count = self.view.point_light_count.min(MAX_POINT_LIGHTS);
        if count == 0 {
            self.move_point_light = false;
            self.status = "Add a point light before moving it.".into();
            return;
        }
        self.selected_point_light = self.selected_point_light.min(count - 1);
        self.move_point_light = !self.move_point_light;
        self.status = if self.move_point_light {
            format!("Move Point {}: click a surface in the 3D view. Press Esc to cancel.", self.selected_point_light + 1)
        } else {
            "Point-light move mode cancelled.".into()
        };
    }

    pub(super) fn lighting_panel(&mut self, ui: &mut egui::Ui) {
        ui.label(
            egui::RichText::new("Lighting controls now live in Project Settings → Scene Lighting.")
                .small()
                .color(theme::TEXT_DIM),
        );
        if ui.button("Open Project Settings").clicked() {
            self.project_panel_open = true;
            self.technical_ui.open = false;
            self.technical_ui.save();
        }
    }

    pub(super) fn lighting_settings(&mut self, ui: &mut egui::Ui) {
        let mut selected_light_dragging = false;
        ui.label(
            egui::RichText::new("Environment, directional key and local point lights for the 3D viewport.")
                .small()
                .color(theme::TEXT_DIM),
        );
        ui.label(
            egui::RichText::new("Lighting affects the Material view; raw map views remain unlit.")
                .small()
                .color(theme::TEXT_DIM),
        );

        section(ui, "Environment");
        slider(ui, "Intensity", &mut self.view.env_intensity, 0.0..=5.0);
        let mut rotation = self.view.env_rotation.to_degrees();
        if slider(ui, "Rotation", &mut rotation, -180.0..=180.0) {
            self.view.env_rotation = rotation.to_radians();
        }

        section(ui, "Directional key");
        ui.checkbox(
            &mut self.view.key.on,
            theme::with_icon(icons::SUN, "Directional light with shadows"),
        )
        .on_hover_text("A sun-like light with shadows. Its direction turns with the environment rotation.");
        slider(ui, "Azimuth", &mut self.view.key.azimuth, -180.0..=180.0);
        slider(ui, "Elevation", &mut self.view.key.elevation, -89.0..=89.0);
        slider(ui, "Intensity", &mut self.view.key.intensity, 0.0..=8.0);
        labeled(ui, "Color", |ui| color_edit(ui, &mut self.view.key.color));
        if ui.button("Recalculate lighting").on_hover_text(
            "Forces the directional shadow map and 3D lighting preview to be rebuilt on the next frame.",
        ).clicked() {
            self.views.invalidate_shadow();
            self.status = "Directional lighting and shadow map queued for recalculation.".into();
            ui.ctx().request_repaint();
        }

        section(ui, "Point lights");
        ui.checkbox(&mut self.show_point_light_markers, "Show light markers in 3D view");
        let existing = self.view.point_light_count.min(MAX_POINT_LIGHTS);
        ui.horizontal(|ui| {
            if ui.button("＋ Add point light").clicked() && existing < MAX_POINT_LIGHTS {
                let offset = existing as f32 * 0.65;
                let position = camera_light_position(&self.cam, offset, 1.5);
                self.view.point_lights[existing] = PointLight::new(position);
                self.view.point_light_count = existing + 1;
                self.selected_point_light = existing;
            }
            let move_label = if self.move_point_light { "Cancel placement" } else { "Place with click" };
            if ui.add_enabled(existing > 0, egui::Button::new(move_label)).clicked() {
                self.toggle_point_light_move();
            }
            if ui.add_enabled(existing > 0, egui::Button::new("Remove")).clicked() {
                let selected = self.selected_point_light.min(existing - 1);
                self.drag_point_light = None;
                self.point_light_pointer_capture = false;
                for index in selected..(existing - 1) {
                    self.view.point_lights[index] = self.view.point_lights[index + 1];
                }
                self.view.point_lights[existing - 1] = PointLight::default();
                self.view.point_light_count = existing - 1;
                self.selected_point_light = selected.min(existing.saturating_sub(2));
                self.move_point_light = false;
            }
        });
        let count = self.view.point_light_count.min(MAX_POINT_LIGHTS);
        if count == 0 {
            ui.label(egui::RichText::new("No point lights. Add one to create a local light source.").small().color(theme::TEXT_DIM));
        } else {
            self.selected_point_light = self.selected_point_light.min(count - 1);
            ui.horizontal_wrapped(|ui| {
                for index in 0..count {
                    let label = format!("Point {}", index + 1);
                    if ui.selectable_label(self.selected_point_light == index, label).clicked() {
                        self.selected_point_light = index;
                    }
                }
            });

            let selected = self.selected_point_light;
            section(ui, &format!("Point light {}", selected + 1));
            ui.horizontal(|ui| {
                let move_button = egui::Button::new(if self.move_point_light { "Cancel placement" } else { "Place with click" })
                    .min_size(vec2(150.0, 26.0));
                if ui.add(move_button).clicked() {
                    self.toggle_point_light_move();
                }
                if ui.button(if self.view.point_lights[selected].on { "Turn off" } else { "Turn on" }).clicked() {
                    self.view.point_lights[selected].on = !self.view.point_lights[selected].on;
                }
            });
            ui.label(
                egui::RichText::new("Drag the marker to move it. While editing, only this light is previewed for speed; all lights return on release. Right-click toggles it. Any enabled point light keeps the viewport in raster mode; turn all point lights off to resume ray tracing.")
                    .small()
                    .color(theme::TEXT_DIM),
            );
            let light = &mut self.view.point_lights[selected];
            labeled(ui, "Enabled", |ui| ui.checkbox(&mut light.on, ""));
            let color_changed = labeled(ui, "Color", |ui| color_edit(ui, &mut light.color));
            selected_light_dragging |= color_changed && ui.input(|i| i.pointer.any_down());
            let intensity = labeled(ui, "Intensity", |ui| {
                ui.add(egui::Slider::new(&mut light.intensity, 0.0..=200.0).max_decimals(2))
            });
            selected_light_dragging |= intensity.dragged();
            let range = labeled(ui, "Range", |ui| {
                ui.add(egui::Slider::new(&mut light.range, 0.1..=1_000.0).max_decimals(2))
            });
            selected_light_dragging |= range.dragged();

            section(ui, "Position");
            let x = ui.add(egui::DragValue::new(&mut light.position.x).speed(0.1).range(-1_000_000.0..=1_000_000.0).prefix("X "));
            let y = ui.add(egui::DragValue::new(&mut light.position.y).speed(0.1).range(-1_000_000.0..=1_000_000.0).prefix("Y "));
            let z = ui.add(egui::DragValue::new(&mut light.position.z).speed(0.1).range(-1_000_000.0..=1_000_000.0).prefix("Z "));
            selected_light_dragging |= x.dragged() || y.dragged() || z.dragged();
        }

        ui.add_space(8.0);
        if self.move_point_light {
            ui.label(
                egui::RichText::new(format!("Placement mode: click a surface in the 3D view to place Point {}. Esc cancels.", self.selected_point_light + 1))
                    .small()
                    .color(theme::ACCENT),
            );
        }
        ui.label(
            egui::RichText::new(format!("{} / {} point lights. Local point lights do not cast shadows.", count, MAX_POINT_LIGHTS))
                .small()
                .color(theme::TEXT_DIM),
        );


        // Keep the selected source in a low-cost single-light preview while
        // one of its numeric controls is being dragged. This also handles the
        // panel interaction path, not only direct marker drags.
        self.view.point_light_preview = if let Some((index, _, _, _)) = self.drag_point_light {
            Some(index)
        } else if selected_light_dragging {
            Some(self.selected_point_light.min(self.view.point_light_count.saturating_sub(1)))
        } else {
            None
        };
    }
}


#[cfg(test)]
mod tests {
    use super::camera_light_position;
    use crate::viewport::OrbitCam;

    #[test]
    fn auto_placed_light_stays_near_focus_when_camera_is_far_away() {
        let mut cam = OrbitCam::default();
        cam.set_distance(500.0);
        let position = camera_light_position(&cam, 0.0, 0.0);
        assert!((position.distance(cam.target) - 3.0).abs() < 1e-4);
    }

    #[test]
    fn auto_placed_light_stays_far_enough_from_focus_for_close_camera() {
        let mut cam = OrbitCam::default();
        cam.set_distance(0.01);
        let position = camera_light_position(&cam, 0.0, 0.0);
        assert!((position.distance(cam.target) - 0.25).abs() < 1e-4);
    }

    #[test]
    fn auto_placed_light_tracks_normal_camera_distance() {
        let cam = OrbitCam::default();
        let position = camera_light_position(&cam, 0.0, 0.0);
        assert!((position.distance(cam.target) - cam.dist * 0.4).abs() < 1e-4);
    }
}
