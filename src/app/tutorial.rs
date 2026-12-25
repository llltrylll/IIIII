//! Minimal first-run comic tutorial. Bastion is a static 2D portrait.
use super::{PainterApp, Workspace};
use eframe::egui;
use egui::{Color32, Id, LayerId, Order, Rect, Stroke, pos2, vec2};
use std::time::Duration;

const BASTION_PORTRAIT: &[u8] =
    include_bytes!("../../assets/tutorial/bastion/bastion_portrait.png");

const GOLD: Color32 = Color32::from_rgb(255, 196, 76);
const CYAN: Color32 = Color32::from_rgb(88, 205, 255);
const INK: Color32 = Color32::from_rgb(13, 18, 25);

struct TutorialStep {
    title: &'static str,
    text: &'static str,
    aside: &'static str,
}

const STEPS: [TutorialStep; 3] = [
    TutorialStep {
        title: "E AÍ. SOU BASTION.",
        text: "Vou te mostrar o básico para começar a pintar. Sem manual de 200 páginas.",
        aside: "Prometo não julgar sua primeira pintura. Muito.",
    },
    TutorialStep {
        title: "ESCOLHA A FERRAMENTA",
        text: "Na barra à esquerda: aperte 1 para usar o Pincel e 2 para usar a Borracha.",
        aside: "Apagar é fácil. Explicar depois é outra história.",
    },
    TutorialStep {
        title: "CONTROLE O PINCEL",
        text: "X + botão direito muda o tamanho. Z + botão direito muda a opacidade. Depois, clique e arraste sobre o modelo ou a UV.",
        aside: "Pronto. Pode fazer arte. Ou chamar de arte depois.",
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

    pub(super) fn first_run_tutorial(&mut self, ctx: &egui::Context) {
        if !self.first_run_tutorial_open || self.workspace != Workspace::Paint {
            return;
        }

        if self.tutorial_image.is_none() {
            if let Ok(image) = image::load_from_memory(BASTION_PORTRAIT) {
                let rgba = image.into_rgba8();
                let size = [rgba.width() as usize, rgba.height() as usize];
                let pixels = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                self.tutorial_image = Some(ctx.load_texture(
                    "bastion tutorial portrait",
                    pixels,
                    egui::TextureOptions::LINEAR,
                ));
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
            _ => None,
        }
        .map(|r| r.expand(6.0).intersect(screen));

        let painter = ctx.layer_painter(LayerId::new(
            Order::Foreground,
            Id::unique("bastion_tutorial_dim"),
        ));
        let dim = Color32::from_black_alpha(150);

        if let Some(target) = target.filter(|r| r.is_positive()) {
            let top = Rect::from_min_max(screen.min, pos2(screen.right(), target.top()));
            let bottom = Rect::from_min_max(pos2(screen.left(), target.bottom()), screen.max);
            let left = Rect::from_min_max(
                pos2(screen.left(), target.top()),
                pos2(target.left(), target.bottom()),
            );
            let right = Rect::from_min_max(
                pos2(target.right(), target.top()),
                pos2(screen.right(), target.bottom()),
            );
            for rect in [top, bottom, left, right] {
                if rect.is_positive() {
                    painter.rect_filled(rect, 0.0, dim);
                }
            }
            painter.rect_stroke(
                target,
                7.0,
                Stroke::new(2.5, GOLD),
                egui::StrokeKind::Outside,
            );
        } else {
            painter.rect_filled(screen, 0.0, dim);
        }

        let width = (screen.width() - 28.0).clamp(300.0, 520.0);
        let height = 204.0;
        let bubble_pos = if step == 0 {
            screen.center() - vec2(width * 0.5, height * 0.5)
        } else {
            pos2(
                (screen.right() - width - 16.0).max(screen.left() + 10.0),
                (screen.bottom() - height - 16.0).max(screen.top() + 10.0),
            )
        };
        let bubble_rect = Rect::from_min_size(bubble_pos, vec2(width, height));

        if let Some(target) = target {
            let center = target.center();
            let from = pos2(
                if center.x < bubble_rect.center().x { bubble_rect.left() } else { bubble_rect.right() },
                bubble_rect.center().y,
            );
            painter.line_segment([from, center], Stroke::new(2.0, GOLD));
            painter.circle_filled(center, 4.0, GOLD);
        }

        let step_info = &STEPS[step];
        egui::Area::new(Id::unique("bastion_first_run_comic"))
            .order(Order::Foreground)
            .fixed_pos(bubble_pos)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgb(24, 31, 42))
                    .stroke(Stroke::new(1.5, GOLD))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(width - 20.0);
                        ui.horizontal(|ui| {
                            if let Some(texture) = self.tutorial_image.as_ref() {
                                ui.add(egui::Image::new((texture.id(), vec2(108.0, 168.0))));
                            }
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new("BASTION").strong().color(CYAN));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.label(egui::RichText::new(format!("{}/{}", step + 1, STEPS.len())).small().color(Color32::from_gray(165)));
                                    });
                                });
                                ui.label(egui::RichText::new(step_info.title).strong().size(17.0).color(GOLD));
                                ui.add_space(4.0);
                                ui.label(egui::RichText::new(step_info.text).size(13.0).color(Color32::from_rgb(235, 239, 244)));
                                ui.add_space(6.0);
                                egui::Frame::new()
                                    .fill(Color32::from_rgb(36, 47, 62))
                                    .inner_margin(egui::Margin::symmetric(7, 5))
                                    .show(ui, |ui| {
                                        ui.label(egui::RichText::new(step_info.aside).italics().size(11.0).color(CYAN));
                                    });
                            });
                        });
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            if ui.button("Pular tutorial").clicked() {
                                self.finish_first_run_tutorial();
                            }
                            if step > 0 && ui.button("← Voltar").clicked() {
                                self.first_run_tutorial_step = self.first_run_tutorial_step.saturating_sub(1);
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let label = if step + 1 == STEPS.len() { "Começar a pintar ✓" } else { "Próximo →" };
                                if ui.add(egui::Button::new(
                                    egui::RichText::new(label).strong().color(INK)
                                ).fill(GOLD)).clicked() {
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

        ctx.request_repaint_after(Duration::from_millis(120));
    }
}
