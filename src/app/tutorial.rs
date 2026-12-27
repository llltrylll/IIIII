//! Guided painting tutorial for Material Painter, presented by Bastion.
use super::{PainterApp, Workspace};
use eframe::egui;
use egui::{Color32, Id, LayerId, Order, Rect, Stroke, pos2, vec2};
use std::time::Duration;

pub(super) const TUTORIAL_VERSION: u32 = 11;
const BASTION_PORTRAIT: &[u8] =
    include_bytes!("../../assets/tutorial/bastion/bastion_portrait.png");

const ACCENT: Color32 = Color32::from_rgb(255, 196, 76);
const ACCENT_SOFT: Color32 = Color32::from_rgb(88, 205, 255);
const PANEL: Color32 = Color32::from_rgb(24, 31, 42);
const PANEL_INNER: Color32 = Color32::from_rgb(37, 52, 70);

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
        title: "2. TEXTURE SET E CAMADA ATIVA",
        text: "Em Layers, o seletor Texture set escolhe qual material será editado. A faixa destacada abaixo identifica a camada Paint selecionada. O nome mostrado no quadro verde é exatamente a camada que receberá o próximo traço. Para mudar, clique na linha de outra camada Paint. Não clique no olho nem na miniatura da máscara.",
        aside: "Confira o nome destacado antes de pintar. Esse é o destino do próximo traço.",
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

        // The layer callout must point at an actual Paint layer, not a Fill or
        // Folder that happened to be selected before Help was opened.
        let selected_is_visible_paint = self.selected < self.engine.layers.len()
            && self.engine.layers[self.selected].visible
            && matches!(&self.engine.layers[self.selected].content, crate::engine::Content::Paint(_));
        let paint_layer = if selected_is_visible_paint {
            Some(self.selected)
        } else {
            self.engine.layers.iter().enumerate().rev()
                .find(|(_, layer)| layer.visible && matches!(&layer.content, crate::engine::Content::Paint(_)))
                .map(|(index, _)| index)
                .or_else(|| self.engine.layers.iter().enumerate().rev()
                    .find(|(_, layer)| matches!(&layer.content, crate::engine::Content::Paint(_)))
                    .map(|(index, _)| index))
        };
        if let Some(index) = paint_layer {
            self.selected = index;
            let ancestors: Vec<usize> = self.engine.ancestors(index).collect();
            for ancestor in ancestors {
                if let crate::engine::Content::Folder(folder) = &mut self.engine.layers[ancestor].content {
                    folder.open = true;
                }
            }
        }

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
        self.tutorial_layer_name = None;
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
        if step == 1 {
            self.tutorial_layer_name = self.engine.layers.get(self.selected)
                .filter(|layer| matches!(&layer.content, crate::engine::Content::Paint(_)))
                .map(|layer| layer.name.clone());
        }
        // Step 2 has two independent targets. Keep separate cutouts so the
        // Texture Set selector and the actual selected Paint row are both
        // visible; a union rectangle leaves a large, misleading dark gap.
        let texture_set_target = self.tutorial_texture_set_target
            .map(|rect| rect.expand(6.0).intersect(screen));
        let layer_target = self.tutorial_layer_target
            .map(|rect| rect.expand(6.0).intersect(screen));
        let target = match step {
            0 => self.tutorial_import_target,
            1 => layer_target.or(texture_set_target),
            2 => self.tutorial_color_target,
            3 => self.tutorial_tool_target,
            4 => self.tutorial_size_target,
            5 => self.tutorial_opacity_target,
            6 => self.tutorial_top_controls_target,
            _ => None,
        }
        .map(|rect| rect.expand(6.0).intersect(screen));
        let spotlight_targets: Vec<Rect> = if step == 1 {
            [texture_set_target, layer_target].into_iter().flatten().collect()
        } else {
            target.into_iter().collect()
        };

        // Same layer as the card and painted before it. A layer of its own
        // would be drawn after every window and darken the card too.
        let card_id = Id::unique("material_painter_first_run_tutorial");
        let painter = ctx.layer_painter(LayerId::new(Order::Foreground, card_id));
        let dim = Color32::from_black_alpha(150);
        let mut dim_regions = vec![screen];
        for cutout in &spotlight_targets {
            let mut remaining = Vec::with_capacity(dim_regions.len() + 3);
            for region in dim_regions {
                let overlap = region.intersect(*cutout);
                if !overlap.is_positive() {
                    remaining.push(region);
                    continue;
                }
                let pieces = [
                    Rect::from_min_max(region.min, pos2(region.right(), overlap.top())),
                    Rect::from_min_max(pos2(region.left(), overlap.bottom()), region.max),
                    Rect::from_min_max(pos2(region.left(), overlap.top()), pos2(overlap.left(), overlap.bottom())),
                    Rect::from_min_max(pos2(overlap.right(), overlap.top()), pos2(region.right(), overlap.bottom())),
                ];
                for piece in pieces {
                    if piece.is_positive() {
                        remaining.push(piece);
                    }
                }
            }
            dim_regions = remaining;
        }
        for region in dim_regions {
            painter.rect_filled(region, 0.0, dim);
        }
        for cutout in &spotlight_targets {
            painter.rect_stroke(
                *cutout,
                7.0,
                Stroke::new(3.5, ACCENT),
                egui::StrokeKind::Outside,
            );
            painter.rect_stroke(
                cutout.shrink(3.0),
                5.0,
                Stroke::new(1.5, Color32::from_rgb(120, 255, 200)),
                egui::StrokeKind::Inside,
            );
        }

        let width = (screen.width() - 28.0).clamp(300.0, 560.0);
        // The card grows with its text, so it hangs from a screen corner and
        // this height only serves to choose the corner.
        let height = 340.0;
        let corners = [
            egui::Align2::RIGHT_BOTTOM,
            egui::Align2::LEFT_BOTTOM,
            egui::Align2::RIGHT_TOP,
            egui::Align2::LEFT_TOP,
        ];
        let area = screen.shrink(12.0);
        let rect_at = |corner: egui::Align2| corner.align_size_within_rect(vec2(width, height), area);
        // The Layers panel often sits on the right. Move Bastion's card to the
        // corner that least overlaps the active layer, so the callout never hides it.
        let corner = if step == 0 {
            egui::Align2::RIGHT_TOP
        } else if let Some(avoid) = layer_target.or(target) {
            let covered = |corner| {
                let overlap = rect_at(corner).intersect(avoid);
                if overlap.is_positive() { overlap.area() } else { 0.0 }
            };
            corners.into_iter().min_by(|&a, &b| covered(a).total_cmp(&covered(b))).unwrap_or(corners[0])
        } else {
            corners[0]
        };
        let offset = vec2(
            if corner.x() == egui::Align::Max { -12.0 } else { 12.0 },
            if corner.y() == egui::Align::Max { -12.0 } else { 12.0 },
        );
        // Last frame's size: what the callout line has to start from.
        let measured = ctx.memory(|m| m.area_rect(card_id)).map(|r| r.size());
        let bubble_rect = corner.align_size_within_rect(measured.unwrap_or(vec2(width, height)), area);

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
        egui::Area::new(card_id)
            .order(Order::Foreground)
            .anchor(corner, offset)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(Stroke::new(2.0, ACCENT))
                    .inner_margin(egui::Margin::same(10))
                    .corner_radius(8.0)
                    .show(ui, |ui| {
                        ui.set_width(width - 20.0);
                        ui.horizontal(|ui| {
                            egui::Frame::new()
                                .fill(Color32::from_rgb(58, 76, 96))
                                .stroke(Stroke::new(2.0, ACCENT_SOFT))
                                .inner_margin(egui::Margin::same(4))
                                .corner_radius(6.0)
                                .show(ui, |ui| {
                                    if let Some(texture) = self.tutorial_image.as_ref() {
                                        ui.add(egui::Image::new((texture.id(), vec2(108.0, 178.0))));
                                    } else {
                                        ui.set_min_size(vec2(108.0, 178.0));
                                        ui.vertical_centered(|ui| {
                                            ui.add_space(42.0);
                                            ui.label(egui::RichText::new("BASTION").strong().color(ACCENT));
                                            ui.label(egui::RichText::new("retrato indisponível").small().color(Color32::WHITE));
                                        });
                                    }
                                });
                            ui.add_space(7.0);
                            egui::Frame::new()
                                .fill(PANEL_INNER)
                                .stroke(Stroke::new(1.5, Color32::from_rgb(90, 155, 190)))
                                .inner_margin(egui::Margin::same(10))
                                .corner_radius(6.0)
                                // A frame inherits its parent's layout, here
                                // horizontal: the card body must stack downward.
                                .show(ui, |ui| ui.vertical(|ui| {
                                    ui.set_width((width - 164.0).max(120.0));
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new("BASTION").strong().color(ACCENT_SOFT));
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(egui::RichText::new(format!("{} / {}", step + 1, STEPS.len()))
                                                .small().strong().color(Color32::WHITE));
                                        });
                                    });
                                    ui.add_space(4.0);
                                    ui.label(egui::RichText::new(current.title).strong().size(17.0).color(ACCENT));
                                    if step == 1 {
                                        ui.add_space(4.0);
                                        egui::Frame::new()
                                            .fill(Color32::from_rgb(10, 82, 51))
                                            .stroke(Stroke::new(2.5, Color32::from_rgb(85, 255, 170)))
                                            .inner_margin(egui::Margin::symmetric(7, 5))
                                            .corner_radius(4.0)
                                            .show(ui, |ui| {
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.label(egui::RichText::new("CAMADA QUE RECEBERÁ A PINTURA:").strong().size(11.5).color(Color32::from_rgb(155, 255, 205)));
                                                    if let Some(name) = self.tutorial_layer_name.as_deref() {
                                                        ui.label(egui::RichText::new(name).strong().size(18.0).color(Color32::WHITE));
                                                    } else {
                                                        ui.label(egui::RichText::new("NENHUMA CAMADA PAINT ENCONTRADA").strong().size(12.0).color(Color32::from_rgb(255, 220, 130)));
                                                    }
                                                });
                                            });
                                    }
                                    ui.add_space(5.0);
                                    // Scrolls only in a window too short for it.
                                    // The minimum matters: without it the area
                                    // stays at the previous step's height.
                                    let tallest = (screen.height() - 220.0).max(76.0);
                                    egui::ScrollArea::vertical()
                                        .max_height(tallest)
                                        .min_scrolled_height(tallest)
                                        .auto_shrink([false, true])
                                        .show(ui, |ui| {
                                            ui.label(egui::RichText::new(current.text).size(14.5).strong().color(Color32::WHITE));
                                        });
                                    ui.add_space(6.0);
                                    egui::Frame::new()
                                        .fill(Color32::from_rgb(22, 42, 58))
                                        .stroke(Stroke::new(1.0, Color32::from_rgb(83, 145, 178)))
                                        .inner_margin(egui::Margin::symmetric(8, 6))
                                        .corner_radius(5.0)
                                        .show(ui, |ui| {
                                            ui.label(egui::RichText::new(current.aside).italics().size(11.5).strong().color(Color32::from_rgb(135, 224, 255)));
                                        });
                                }));
                        });
                        ui.add_space(8.0);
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
        assert_eq!(TUTORIAL_VERSION, 11);
        assert!(STEPS[1].text.contains("Texture set"));
        assert!(STEPS[1].text.contains("faixa destacada"));
        assert!(STEPS[1].text.contains("camada Paint selecionada"));
        assert!(STEPS[1].text.contains("próximo traço"));
        assert!(STEPS[2].text.contains("cor ativa"));
        assert!(BASTION_PORTRAIT.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(STEPS[5].text.contains("0%"));
        assert!(STEPS[5].text.contains("100%"));
        assert!(STEPS[5].text.contains("Project > Channels"));
        assert!(STEPS.iter().any(|step| step.title.contains("CAMADA")));
        assert!(STEPS.iter().all(|step| !step.text.contains("portrait unavailable")));
    }
}
