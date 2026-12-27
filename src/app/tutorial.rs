//! Guided painting tutorial for Material Painter. It highlights the real controls
//! in the current Paint workspace and does not depend on a fictional helper or portrait.
use super::{PainterApp, Workspace};
use eframe::egui;
use egui::{Color32, Id, LayerId, Order, Rect, Stroke, pos2, vec2};
use std::time::Duration;

pub(super) const TUTORIAL_VERSION: u32 = 8;

const ACCENT: Color32 = Color32::from_rgb(255, 196, 76);
const ACCENT_SOFT: Color32 = Color32::from_rgb(88, 205, 255);
const PANEL: Color32 = Color32::from_rgb(24, 31, 42);
const PANEL_INNER: Color32 = Color32::from_rgb(37, 52, 70);
const TEXT: Color32 = Color32::from_rgb(242, 245, 249);

struct TutorialStep {
    title: &'static str,
    text: &'static str,
    aside: &'static str,
}

const STEPS: [TutorialStep; 7] = [
    TutorialStep {
        title: "1. IMPORTAR A MALHA",
        text: "Na tela Welcome, clique em “Import a mesh…” e escolha um arquivo FBX ou OBJ. Dentro do editor, use File > Import mesh (FBX, OBJ)… . Antes de pintar, confira se o modelo aparece na vista 3D e se as ilhas UV aparecem na vista 2D.",
        aside: "Sem uma malha importada, não há superfície para pintar.",
    },
    TutorialStep {
        title: "2. ESCOLHER TEXTURE SET E CAMADA",
        text: "No painel Layers, o seletor Texture set escolhe o material do modelo que será editado. Cada Texture Set tem sua própria pilha e seus próprios mapas. Abaixo do seletor, clique na linha da camada Paint desejada. Confira o nome e o contorno de seleção. Clique na miniatura principal, não na miniatura da máscara.",
        aside: "A camada selecionada recebe a pintura. Verifique o nome antes de traçar.",
    },
    TutorialStep {
        title: "3. ESCOLHER A COR",
        text: "A primeira amostra colorida na barra do pincel é a cor ativa. Clique nela para escolher outra. A amostra ao lado é a segunda cor; S troca as duas. G abre o painel Color para ajustes precisos. Em uma camada Paint, a amostra define a cor do pincel. Em uma camada Fill, ela altera a cor do próprio Fill.",
        aside: "A cor da amostra não é a cor da iluminação do viewport.",
    },
    TutorialStep {
        title: "4. FERRAMENTA E DESTINO",
        text: "Paint (tecla 1) aplica o material. Eraser (tecla 2) remove a pintura da camada selecionada. Para pintura normal, o destino deve estar em Content, não em Mask ou Bake Fix. Ferramenta e destino são controles diferentes: confira os dois.",
        aside: "Paint + Content é a combinação normal para pintar uma camada.",
    },
    TutorialStep {
        title: "5. AJUSTAR O PINCEL",
        text: "Size controla o diâmetro; Flow controla o acúmulo do material; Hardness controla a dureza da borda; Spacing controla a distância entre carimbos. X + botão direito ajusta o tamanho durante a pintura. Esses controles alteram o traço, não a transparência do material.",
        aside: "Comece com um pincel maior e reduza o tamanho para os detalhes.",
    },
    TutorialStep {
        title: "6. OPACITY DO MATERIAL",
        text: "Na barra superior, marque Opacity para habilitar o canal e ajuste o percentual ao lado. 0% é totalmente transparente; 100% é opaco. Esse valor altera o alpha do material aplicado pelo pincel. Não confunda Opacity com Flow nem com a opacidade da camada. O canal também precisa estar habilitado em Project > Channels.",
        aside: "Opacity controla o alpha do material. Flow controla o acúmulo do pincel.",
    },
    TutorialStep {
        title: "7. OUTROS CONTROLES SUPERIORES",
        text: "FOV altera o campo de visão da câmera; ↺ restaura o padrão. Roughness define o quanto a superfície é fosca ou brilhante. Metallic controla a resposta metálica. Stabilizer suaviza o movimento do pincel ao atrasá-lo em relação ao cursor.",
        aside: "FOV é câmera. Roughness e Metallic são propriedades do material.",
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

    /// Reopens the guided painting flow from Help.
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
        .map(|rect| rect.expand(6.0).intersect(screen));

        let painter = ctx.layer_painter(LayerId::new(
            Order::Foreground,
            Id::unique("material_painter_tutorial_dim"),
        ));
        let dim = Color32::from_black_alpha(150);
        if let Some(target) = target.filter(|rect| rect.is_positive()) {
            let regions = [
                Rect::from_min_max(screen.min, pos2(screen.right(), target.top())),
                Rect::from_min_max(pos2(screen.left(), target.bottom()), screen.max),
                Rect::from_min_max(pos2(screen.left(), target.top()), pos2(target.left(), target.bottom())),
                Rect::from_min_max(pos2(target.right(), target.top()), pos2(screen.right(), target.bottom())),
            ];
            for rect in regions {
                if rect.is_positive() {
                    painter.rect_filled(rect, 0.0, dim);
                }
            }
            painter.rect_stroke(
                target,
                7.0,
                Stroke::new(2.5, ACCENT),
                egui::StrokeKind::Outside,
            );
        } else {
            painter.rect_filled(screen, 0.0, dim);
        }

        let width = (screen.width() - 28.0).clamp(300.0, 560.0);
        let height = (screen.height() * 0.40).clamp(250.0, 310.0);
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
            painter.line_segment([from, center], Stroke::new(2.0, ACCENT));
            painter.circle_filled(center, 4.0, ACCENT);
        }

        let current = &STEPS[step];
        egui::Area::new(Id::unique("material_painter_first_run_tutorial"))
            .order(Order::Foreground)
            .fixed_pos(bubble_pos)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(Stroke::new(1.8, ACCENT))
                    .inner_margin(egui::Margin::same(14))
                    .corner_radius(8.0)
                    .show(ui, |ui| {
                        ui.set_width(width - 28.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("MATERIAL PAINTER").strong().color(ACCENT_SOFT));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(egui::RichText::new(format!("{} / {}", step + 1, STEPS.len()))
                                    .small().color(Color32::from_gray(190)));
                            });
                        });
                        ui.add_space(5.0);
                        ui.label(egui::RichText::new(current.title).strong().size(17.0).color(ACCENT));
                        ui.add_space(5.0);
                        egui::ScrollArea::vertical()
                            .max_height((height - 126.0).max(86.0))
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new(current.text).size(13.0).color(TEXT));
                            });
                        ui.add_space(7.0);
                        egui::Frame::new()
                            .fill(PANEL_INNER)
                            .stroke(Stroke::new(1.0, Color32::from_rgb(72, 126, 154)))
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .corner_radius(5.0)
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new(current.aside).italics().size(11.0).color(ACCENT_SOFT));
                            });
                        ui.add_space(9.0);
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
                                    egui::RichText::new(label).strong().color(Color32::from_rgb(13, 18, 25))
                                ).fill(ACCENT)).clicked() {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tutorial_has_all_required_painting_topics() {
        assert_eq!(STEPS.len(), 7);
        assert!(STEPS[1].text.contains("Texture set"));
        assert!(STEPS[1].text.contains("camada Paint"));
        assert!(STEPS[2].text.contains("cor ativa"));
        assert!(STEPS[5].text.contains("0%"));
        assert!(STEPS[5].text.contains("100%"));
        assert!(STEPS[5].text.contains("Project > Channels"));
        assert!(STEPS.iter().all(|step| !step.text.contains("Bastion")));
    }
}
