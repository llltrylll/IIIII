//! First-run, skippable comic tutorial featuring pre-rendered Blockbench poses.
use super::{PainterApp, Workspace};
use eframe::egui;
use egui::{Color32, Id, LayerId, Order, Pos2, Rect, Stroke, Vec2, pos2, vec2};
use std::time::Duration;

const SPRITES: [&[u8]; 4] = [
    include_bytes!("../../assets/tutorial/generated/bastion_idle.png"),
    include_bytes!("../../assets/tutorial/generated/bastion_happy.png"),
    include_bytes!("../../assets/tutorial/generated/bastion_surprised.png"),
    include_bytes!("../../assets/tutorial/generated/bastion_annoyed.png"),
];

const GOLD: Color32 = Color32::from_rgb(255, 196, 76);
const CYAN: Color32 = Color32::from_rgb(88, 205, 255);
const INK: Color32 = Color32::from_rgb(13, 18, 25);

struct TutorialStep {
    title: &'static str,
    text: &'static str,
    aside: &'static str,
}

const STEPS: [TutorialStep; 4] = [
    TutorialStep {
        title: "ENTRADA EM SERVIÇO",
        text: "Eu sou Bastion. Vou mostrar o essencial para você começar a pintar. Sem palestra, sem contrato de 40 páginas.",
        aside: "Se algo explodir, provavelmente foi uma configuração. Provavelmente.",
    },
    TutorialStep {
        title: "ESCOLHA A FERRAMENTA",
        text: "A barra vertical à esquerda guarda o Pincel e a Borracha. Use 1 para pintar e 2 para apagar.",
        aside: "Apagar é fácil. Explicar depois por que apagou tudo é que costuma dar trabalho.",
    },
    TutorialStep {
        title: "CONTROLE O PINCEL",
        text: "Os controles de tamanho e opacidade ficam na barra superior. No próprio viewport: X + botão direito ajusta o tamanho; Z + botão direito ajusta a opacidade.",
        aside: "Arraste na horizontal. Não precisa fazer um ritual em volta do mouse.",
    },
    TutorialStep {
        title: "AGORA É COM VOCÊ",
        text: "Segure o botão esquerdo e arraste sobre o modelo ou a UV para pintar. Botão direito orbita a câmera; botão do meio move a vista.",
        aside: "Pronto. Você já sabe o suficiente para causar danos estéticos controlados.",
    },
];

impl PainterApp {
    fn finish_first_run_tutorial(&mut self) {
        self.first_run_tutorial_open = false;
        self.prefs.tutorial_seen = true;
        self.prefs_applied.tutorial_seen = true;
        if let Err(error) = self.prefs.save() {
            self.status = format!("Tutorial fechado, mas a preferência não pôde ser salva: {error}");
        } else {
            self.status = "Tutorial concluído. Hora de pintar.".into();
        }
    }

    fn first_run_tutorial(&mut self, ctx: &egui::Context) {
        if !self.first_run_tutorial_open || self.workspace != Workspace::Paint {
            return;
        }

        // Load the four small cutouts once. All model pose work was done at
        // package time; this path only uploads static images to egui.
        for (index, bytes) in SPRITES.iter().enumerate() {
            if self.tutorial_images[index].is_none() {
                if let Ok(image) = image::load_from_memory(bytes) {
                    let rgba = image.into_rgba8();
                    let size = [rgba.width() as usize, rgba.height() as usize];
                    let pixels = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                    self.tutorial_images[index] = Some(ctx.load_texture(
                        format!("bastion tutorial pose {index}"),
                        pixels,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
        }

        let screen = ctx.content_rect();
        let step = self.first_run_tutorial_step.min(STEPS.len() - 1);
        let target = match step {
            1 => self.tutorial_tool_target,
            2 => match (self.tutorial_size_target, self.tutorial_opacity_target) {
                (Some(a), Some(b)) => Some(a.union(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                _ => None,
            },
            3 => self.tutorial_view_target,
            _ => None,
        }
        .map(|r| r.expand(7.0).intersect(screen));

        let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::new("bastion_tutorial_dim")));
        let dim = Color32::from_black_alpha(174);
        if let Some(target) = target.filter(|r| r.is_positive()) {
            // Four rectangles make a real transparent cut-out around the
            // control being explained, without covering the control itself.
            let top = Rect::from_min_max(screen.min, pos2(screen.right(), target.top()));
            let bottom = Rect::from_min_max(pos2(screen.left(), target.bottom()), screen.max);
            let left = Rect::from_min_max(pos2(screen.left(), target.top()), pos2(target.left(), target.bottom()));
            let right = Rect::from_min_max(pos2(target.right(), target.top()), pos2(screen.right(), target.bottom()));
            for rect in [top, bottom, left, right] {
                if rect.is_positive() {
                    painter.rect_filled(rect, 0.0, dim);
                }
            }
            let pulse = 2.2 + (ctx.input(|i| i.time) as f32 * 4.2).sin().abs() * 1.4;
            painter.rect_stroke(
                target,
                9.0,
                Stroke::new(pulse, GOLD),
                egui::StrokeKind::Outside,
            );
            painter.rect_stroke(
                target.expand(4.0),
                12.0,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(88, 205, 255, 155)),
                egui::StrokeKind::Outside,
            );
        } else {
            painter.rect_filled(screen, 0.0, dim);
        }

        let width = (screen.width() - 28.0).clamp(300.0, 570.0);
        let height = 226.0;
        let bubble_pos = if step == 0 {
            screen.center() - vec2(width * 0.5, height * 0.5)
        } else {
            pos2(
                (screen.right() - width - 18.0).max(screen.left() + 12.0),
                (screen.bottom() - height - 18.0).max(screen.top() + 12.0),
            )
        };
        let bubble_rect = Rect::from_min_size(bubble_pos, vec2(width, height));

        if let Some(target) = target {
            let target_center = target.center();
            let mut from = bubble_rect.center();
            if target_center.x < bubble_rect.center().x {
                from.x = bubble_rect.left();
            } else {
                from.x = bubble_rect.right();
            }
            if target_center.y < bubble_rect.top() {
                from.y = bubble_rect.top() + 36.0;
            } else if target_center.y > bubble_rect.bottom() {
                from.y = bubble_rect.bottom() - 36.0;
            }
            painter.line_segment([from, target_center], Stroke::new(3.0, GOLD));
            painter.circle_filled(target_center, 5.0, GOLD);
            painter.circle_stroke(target_center, 10.0, Stroke::new(1.5, CYAN));
        }

        let step_info = &STEPS[step];
        egui::Area::new(Id::new("bastion_first_run_comic"))
            .order(Order::Foreground)
            .fixed_pos(bubble_pos)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgb(24, 31, 42))
                    .stroke(Stroke::new(2.0, GOLD))
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width(width - 24.0);
                        ui.horizontal(|ui| {
                            let sprite_index = match step {
                                0 => 0,
                                1 => 1,
                                2 => 2,
                                _ => 3,
                            };
                            if let Some(texture) = self.tutorial_images[sprite_index].as_ref() {
                                ui.add(
                                    egui::Image::new((texture.id(), vec2(132.0, 166.0)))
                                        .fit_to_contain(),
                                );
                            } else {
                                ui.allocate_ui(vec2(132.0, 166.0), |ui| {
                                    ui.centered_and_justified(|ui| {
                                        ui.label(egui::RichText::new("B").size(64.0).strong().color(GOLD));
                                    });
                                });
                            }
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new("BASTION").strong().size(12.0).color(CYAN));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.label(egui::RichText::new(format!("{}/{}", step + 1, STEPS.len())).small().color(Color32::from_gray(160)));
                                    });
                                });
                                ui.add_space(4.0);
                                ui.label(egui::RichText::new(step_info.title).strong().size(18.0).color(GOLD));
                                ui.add_space(5.0);
                                ui.label(egui::RichText::new(step_info.text).size(14.0).color(Color32::from_rgb(235, 239, 244)));
                                ui.add_space(7.0);
                                egui::Frame::new()
                                    .fill(Color32::from_rgb(36, 47, 62))
                                    .inner_margin(egui::Margin::symmetric(8, 6))
                                    .show(ui, |ui| {
                                        ui.label(egui::RichText::new(step_info.aside).italics().size(12.0).color(CYAN));
                                    });
                            });
                        });
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            if ui.button(egui::RichText::new("Pular tutorial").color(Color32::from_gray(190))).clicked() {
                                self.finish_first_run_tutorial();
                            }
                            if step > 0 && ui.button("← Voltar").clicked() {
                                self.first_run_tutorial_step = self.first_run_tutorial_step.saturating_sub(1);
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let label = if step + 1 == STEPS.len() { "Começar a pintar ✓" } else { "Próximo →" };
                                if ui.add(
                                    egui::Button::new(egui::RichText::new(label).strong().color(INK))
                                        .fill(GOLD),
                                ).clicked() {
                                    if step + 1 == STEPS.len() {
                                        self.finish_first_run_tutorial();
                                    } else {
                                        self.first_run_tutorial_step += 1;
                                    }
                                }
                            });
                        });
                    });
            });

        ctx.request_repaint_after(Duration::from_millis(90));
    }
}
