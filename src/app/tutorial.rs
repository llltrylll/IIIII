//! Four-page first-run comic tutorial. Bastion is a bundled 2D character portrait.
use super::{PainterApp, Workspace};
use eframe::egui;
use egui::{Color32, Id, LayerId, Order, Rect, Stroke, pos2, vec2};
use std::time::Duration;

pub(super) const TUTORIAL_VERSION: u32 = 6;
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

const STEPS: [TutorialStep; 4] = [
    TutorialStep {
        title: "PRIMEIRO: TRAGA SUA MALHA",
        text: "Antes de pintar, abra um projeto ou importe um FBX/OBJ. Na tela Welcome, escolha “Import a mesh…”; dentro do editor, use File > Import mesh (FBX, OBJ)… . Quando o modelo aparecer na vista 3D e as ilhas aparecerem na vista UV, aí sim você começa a pintar.",
        aside: "Não adianta eu mandar pintar se você ainda não trouxe o modelo. Até eu tenho limites.",
    },
    TutorialStep {
        title: "ESCOLHA A FERRAMENTA",
        text: "Na barra à esquerda: tecla 1 ativa o Pincel e tecla 2 ativa a Borracha. O pincel aplica o material configurado; a borracha remove a pintura da camada selecionada.",
        aside: "Apagar é fácil. Explicar depois é outra história.",
    },
    TutorialStep {
        title: "TAMANHO E TRANSPARÊNCIA",
        text: "Ajuste o tamanho na barra do pincel. No topo, ao lado de Roughness e Metallic, o controle Opacity define a transparência do material: 0% é totalmente transparente e 100% é opaco. A caixa Opacity liga o canal; mover o controle também o ativa automaticamente. X + botão direito ajusta o tamanho; Z + botão direito ajusta a força do traço.",
        aside: "O modelo não vai fugir da mesa. Pode caprichar.",
    },
    TutorialStep {
        title: "CONTROLES DO TOPO",
        text: "FOV muda o campo de visão da câmera; ↺ restaura o padrão. Roughness define o quanto a pintura fica fosca ou brilhante. Metallic controla a resposta metálica. Opacity define a transparência do material: 0% transparente, 100% opaco. A força do traço é independente e continua ajustável com Z + botão direito. Stabilizer atrasa o pincel em relação ao cursor para suavizar o traço; 0 ou ↺ desativa.",
        aside: "O estabilizador suaviza o traço. Não faz o trabalho no seu lugar.",
    },
];

impl PainterApp {
    fn finish_first_run_tutorial(&mut self) {
        self.first_run_tutorial_open = false;
        self.show_welcome = false;
        self.prefs.tutorial_seen = true;
        self.prefs.tutorial_version = TUTORIAL_VERSION;
        self.prefs_applied.tutorial_seen = true;
        self.prefs_applied.tutorial_version = TUTORIAL_VERSION;
        if let Err(error) = self.prefs.save() {
            self.status = format!("Tutorial fechado, mas a preferência não pôde ser salva: {error}");
        } else {
            self.status = "Tutorial concluído. Importe uma malha ou abra um projeto para começar.".into();
        }
    }

    /// Reopens the guided first-run flow from Help.
    pub(super) fn open_tutorial(&mut self) {
        self.workspace = Workspace::Paint;
        self.first_run_tutorial_open = true;
        self.first_run_tutorial_step = 0;
        self.show_welcome = true;
        self.tutorial_import_target = None;
        self.tutorial_tool_target = None;
        self.tutorial_size_target = None;
        self.tutorial_opacity_target = None;
        self.tutorial_top_controls_target = None;
    }

    pub(super) fn first_run_tutorial(&mut self, ctx: &egui::Context) {
        if !self.first_run_tutorial_open || self.workspace != Workspace::Paint {
            return;
        }

        if self.tutorial_image.is_none() {
            match image::load_from_memory(BASTION_PORTRAIT) {
                Ok(image) => {
                    let rgba = image.into_rgba8();
                    let size = [rgba.width() as usize, rgba.height() as usize];
                    let pixels = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                    self.tutorial_image = Some(ctx.load_texture(
                        "bastion tutorial portrait",
                        pixels,
                        egui::TextureOptions::LINEAR,
                    ));
                }
                Err(error) => {
                    self.status = format!("Falha ao carregar o retrato de Bastion: {error}");
                }
            }
        }

        let screen = ctx.content_rect();
        let step = self.first_run_tutorial_step.min(STEPS.len() - 1);
        let target = match step {
            0 => self.tutorial_import_target,
            1 => self.tutorial_tool_target,
            2 => self.tutorial_size_target,
            3 => self.tutorial_top_controls_target,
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

        let width = (screen.width() - 28.0).clamp(300.0, 560.0);
        let height = 238.0;
        let bubble_pos = if step == 0 {
            pos2(
                (screen.right() - width - 14.0).max(screen.left() + 10.0),
                screen.top() + 12.0,
            )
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
                if center.x < bubble_rect.center().x {
                    bubble_rect.left()
                } else {
                    bubble_rect.right()
                },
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
                    .stroke(Stroke::new(1.8, GOLD))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(width - 20.0);
                        ui.horizontal(|ui| {
                            egui::Frame::new()
                                .fill(Color32::from_rgb(67, 82, 99))
                                .stroke(Stroke::new(2.0, CYAN))
                                .inner_margin(egui::Margin::same(4))
                                .show(ui, |ui| {
                                    if let Some(texture) = self.tutorial_image.as_ref() {
                                        ui.add(egui::Image::new((texture.id(), vec2(108.0, 178.0))));
                                    } else {
                                        ui.set_min_size(vec2(108.0, 178.0));
                                        ui.vertical_centered(|ui| {
                                            ui.add_space(44.0);
                                            ui.label(egui::RichText::new("BASTION").strong().color(GOLD));
                                            ui.label(egui::RichText::new("portrait unavailable").small().color(Color32::WHITE));
                                        });
                                    }
                                });
                            egui::Frame::new()
                                .fill(Color32::from_rgb(37, 52, 70))
                                .stroke(Stroke::new(1.0, Color32::from_rgb(72, 126, 154)))
                                .inner_margin(egui::Margin::same(10))
                                .show(ui, |ui| {
                                    // Dedicated reading surface, distinct from the comic frame.
                                    ui.set_width((width - 164.0).max(136.0));
                                    ui.vertical(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(egui::RichText::new("BASTION").strong().color(CYAN));
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.label(egui::RichText::new(format!("{}/{}", step + 1, STEPS.len())).small().color(Color32::from_gray(190)));
                                            });
                                        });
                                        ui.add_space(3.0);
                                        ui.label(egui::RichText::new(step_info.title).strong().size(16.0).color(GOLD));
                                        ui.add_space(5.0);
                                        ui.label(egui::RichText::new(step_info.text).size(12.5).color(Color32::from_rgb(242, 245, 249)));
                                        ui.add_space(7.0);
                                        egui::Frame::new()
                                            .fill(Color32::from_rgb(26, 39, 54))
                                            .stroke(Stroke::new(1.0, Color32::from_rgb(57, 86, 108)))
                                            .inner_margin(egui::Margin::symmetric(7, 5))
                                            .show(ui, |ui| {
                                                ui.label(egui::RichText::new(step_info.aside).italics().size(10.5).color(CYAN));
                                            });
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
                                let label = if step + 1 == STEPS.len() { "Concluir ✓" } else { "Próximo →" };
                                if ui.add(egui::Button::new(
                                    egui::RichText::new(label).strong().color(INK)
                                ).fill(GOLD)).clicked() {
                                    if step + 1 == STEPS.len() {
                                        self.finish_first_run_tutorial();
                                    } else {
                                        self.first_run_tutorial_step += 1;
                                        if step == 0 {
                                            self.show_welcome = false;
                                        }
                                    }
                                }
                            });
                        });
                    });
            });

        ctx.request_repaint_after(Duration::from_millis(120));
    }
}
