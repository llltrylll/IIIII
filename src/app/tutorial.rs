//! Four-page first-run comic tutorial. Bastion is a bundled 2D character portrait.
use super::{PainterApp, Workspace};
use eframe::egui;
use egui::{Color32, Id, LayerId, Order, Rect, Stroke, pos2, vec2};
use std::time::Duration;

pub(super) const TUTORIAL_VERSION: u32 = 7;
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

const STEPS: [TutorialStep; 7] = [
    TutorialStep {
        title: "PRIMEIRO: TRAGA SUA MALHA",
        text: "Na tela Welcome, clique em “Import a mesh…” e escolha um arquivo FBX ou OBJ. Dentro do editor, use File > Import mesh (FBX, OBJ)… . Você precisa ver o modelo na vista 3D e as ilhas na vista UV antes de começar a pintar.",
        aside: "Sem malha, não existe superfície para pintar.",
    },
    TutorialStep {
        title: "ESCOLHA O TEXTURE SET E A CAMADA",
        text: "No painel Layers, o seletor Texture set escolhe qual parte/material do modelo você está editando. Cada Texture Set tem sua própria pilha de camadas e seus próprios mapas. Abaixo, clique na linha da camada Paint que deseja usar. Confira o nome e o contorno de seleção; clique na miniatura principal, não na miniatura de máscara.",
        aside: "A camada selecionada é o destino da pintura. Confira antes de traçar.",
    },
    TutorialStep {
        title: "ESCOLHA A COR ATIVA",
        text: "A primeira amostra colorida na barra do pincel é a cor ativa. Clique nela para escolher outra. A amostra ao lado é a segunda cor; S troca as duas. G abre o painel Color para ajustes mais precisos. Em uma camada Paint, a amostra muda a cor do pincel; em uma camada Fill, muda a cor do próprio Fill.",
        aside: "A amostra define a cor aplicada; não é a cor da iluminação do viewport.",
    },
    TutorialStep {
        title: "SELECIONE A FERRAMENTA",
        text: "Paint (tecla 1) aplica o material. Eraser (tecla 2) remove a pintura da camada selecionada. Para pintura normal, confira se o alvo está em Content, e não em Mask ou Bake Fix. A projeção define como o traço é aplicado à superfície.",
        aside: "Ferramenta e destino são coisas diferentes. Confira os dois.",
    },
    TutorialStep {
        title: "AJUSTE O PINCEL",
        text: "Size controla o diâmetro; Flow controla quanto material se acumula; Hardness controla a dureza da borda; Spacing controla a distância entre carimbos. X + botão direito ajusta o tamanho durante a pintura. Esses controles mudam o traço, não a transparência do material.",
        aside: "Comece grande e reduza o tamanho para detalhes.",
    },
    TutorialStep {
        title: "TRANSPARÊNCIA DO MATERIAL",
        text: "No topo, ao lado de Roughness e Metallic, marque Opacity para habilitar o canal e ajuste o percentual. 0% é totalmente transparente; 100% é opaco. Isso altera o alpha do material aplicado pelo pincel. Não confunda com Flow ou com a opacidade do traço: são controles diferentes. O canal também precisa estar habilitado em Project > Channels.",
        aside: "Opacity controla o material. Flow controla a aplicação do pincel.",
    },
    TutorialStep {
        title: "OUTROS CONTROLES DO TOPO",
        text: "FOV muda o campo de visão da câmera; ↺ restaura o padrão. Roughness define o quanto a superfície é fosca ou brilhante. Metallic controla a resposta metálica. Stabilizer atrasa o pincel em relação ao cursor para suavizar o traço; 0 ou ↺ desativa.",
        aside: "Os ajustes do material não são os mesmos que os ajustes da câmera.",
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
        self.docks.show_pane(Workspace::Paint, super::dock::Pane::Layers);
        self.tool = super::Tool::Paint;
        self.target = crate::undo::StrokeTarget::Content;
        self.first_run_tutorial_open = true;
        self.first_run_tutorial_step = 0;
        self.show_welcome = true;
        self.tutorial_import_target = None;
        self.tutorial_texture_set_target = None;
        self.tutorial_layer_target = None;
        self.tutorial_color_target = None;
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
            1 => match (self.tutorial_texture_set_target, self.tutorial_layer_target) {
                (Some(set), Some(layer)) => Some(set.union(layer)),
                (Some(set), None) => Some(set),
                (None, Some(layer)) => Some(layer),
                (None, None) => None,
            },
            2 => self.tutorial_color_target,
            3 => self.tutorial_tool_target,
            4 => self.tutorial_size_target,
            5 => self.tutorial_opacity_target,
            6 => self.tutorial_top_controls_target,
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
        let height = (screen.height() * 0.40).clamp(260.0, 310.0);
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
