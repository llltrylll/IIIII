//! File > Update model: swaps in a changed FBX/OBJ while the painted work
//! stays. Layers live in UV space and follow their texture set by name, so
//! this refuses to drop a set and says when painted UVs moved.

use std::collections::HashSet;
use std::sync::Arc;

use glam::Vec3;

use super::*;
use crate::mesh::Mesh;

/// The set of `new` that takes over set `k` of `old`: the same name, and the
/// same place among sets sharing it (`rebuild_sets` matches the same way).
fn counterpart(old: &Mesh, new: &Mesh, k: usize) -> Option<usize> {
    let name = &old.sets[k].name;
    let nth = old.sets[..k].iter().filter(|s| &s.name == name).count();
    new.sets.iter().enumerate().filter(|(_, s)| &s.name == name).nth(nth).map(|(i, _)| i)
}

/// The first texture set whose layers the new model would have nowhere to put.
fn lost_set<'a>(old: &'a Mesh, new: &Mesh) -> Option<&'a str> {
    (0..old.sets.len()).find(|&k| counterpart(old, new, k).is_none()).map(|k| old.sets[k].name.as_str())
}

/// The UV corners of a set's triangles that can hold paint.
fn uv_triangles(mesh: &Mesh, set: usize) -> impl Iterator<Item = [[i64; 2]; 3]> + '_ {
    mesh.sets[set].tris.clone().filter_map(|t| {
        let mut uv = [0, 1, 2].map(|c| {
            let uv = mesh.vertices[mesh.indices[t as usize * 3 + c] as usize].uv;
            [(uv[0] * 4096.0).round() as i64, (uv[1] * 4096.0).round() as i64]
        });
        uv.sort_unstable();
        (uv[0] != uv[1] && uv[1] != uv[2]).then_some(uv)
    })
}

/// Sets where some of the old UV layout is gone, with the share of triangles.
/// Added geometry doesn't count: paint on the old parts still lines up.
fn moved_uvs(old: &Mesh, new: &Mesh) -> Vec<(String, f32)> {
    let mut moved = Vec::new();
    for k in 0..old.sets.len() {
        let Some(j) = counterpart(old, new, k) else { continue };
        let now: HashSet<_> = uv_triangles(new, j).collect();
        let (mut total, mut gone) = (0u32, 0u32);
        for triangle in uv_triangles(old, k) {
            total += 1;
            gone += u32::from(!now.contains(&triangle));
        }
        if gone > 0 {
            moved.push((old.sets[k].name.clone(), 100.0 * gone as f32 / total as f32));
        }
    }
    moved
}

/// Puts the new model in the old one's space. Import fits every model into the
/// same box, so adding a part would otherwise shrink and shift everything that
/// is projected in 3D. Only when the two files share geometry: a model that was
/// moved, rescaled or replaced is fitted like a fresh import.
fn keep_placement(old: &Mesh, new: &mut Mesh) {
    let ratio = old.scale / new.scale;
    let shift = (new.center - old.center) * old.scale;
    let place = |p: Vec3| p * ratio + shift;
    let key = |p: Vec3| (p * 1000.0).round().as_ivec3();
    let mut missing: HashSet<_> = old.vertices.iter().map(|v| key(Vec3::from_array(v.pos))).collect();
    let total = missing.len();
    for v in &new.vertices {
        missing.remove(&key(place(Vec3::from_array(v.pos))));
    }
    // A tenth of the old points back where they were is no coincidence.
    if (total - missing.len()) * 10 < total {
        return;
    }
    for v in &mut new.vertices {
        v.pos = place(Vec3::from_array(v.pos)).to_array();
    }
    new.bounds_min = place(new.bounds_min);
    new.bounds_max = place(new.bounds_max);
    new.center = old.center;
    new.scale = old.scale;
}

impl PainterApp {
    pub(super) fn update_model(&mut self, mut mesh: Mesh, ctx: &egui::Context) {
        if let Some(name) = lost_set(&self.mesh, &mesh) {
            self.update_notice = Some(format!(
                "Nothing was changed.\n\nThe new model has no material named \"{name}\", so its layers would be lost. \
                 Give the material that name again and update once more, or use File > Import mesh to replace the model anyway."
            ));
            return;
        }
        let moved = moved_uvs(&self.mesh, &mesh);
        keep_placement(&self.mesh, &mut mesh);
        let camera = self.cam;
        let hidden_objects: Vec<String> =
            self.mesh.objects.iter().zip(&self.hidden_objects).filter(|(_, h)| **h).map(|(n, _)| n.clone()).collect();
        let hidden_sets: Vec<String> =
            self.mesh.sets.iter().zip(&self.sets.hidden).filter(|(_, h)| **h).map(|(s, _)| s.name.clone()).collect();

        let bvh = Arc::new(Bvh::from_mesh(&mesh));
        // Not a fresh import: every set keeps its own ID source.
        self.load_mesh_sized_with_bvh(mesh, bvh, ctx, &[], false);

        self.cam = camera;
        self.hidden_objects = self.mesh.objects.iter().map(|n| hidden_objects.contains(n)).collect();
        for (hidden, set) in self.sets.hidden.iter_mut().zip(&self.mesh.sets) {
            *hidden = hidden_sets.contains(&set.name);
        }
        self.start_bake_all_preserving_sources(ctx);

        if !moved.is_empty() {
            let list: Vec<String> = moved.iter().map(|(name, share)| format!("• {name}: {:.0}% of its triangles", share.max(1.0))).collect();
            self.update_notice = Some(format!(
                "The model was updated, but UVs changed here, so paint on those parts may be out of place:\n\n{}\n\n\
                 Updating again with the previous file puts it back.",
                list.join("\n")
            ));
        }
    }

    pub(super) fn update_notice_window(&mut self, ctx: &egui::Context) {
        let Some(text) = &self.update_notice else { return };
        let mut close = false;
        egui::Window::new("Update model")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.set_max_width(440.0);
                ui.label(text);
                ui.add_space(6.0);
                close = ui.button("OK").clicked();
            });
        if close {
            self.update_notice = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Primitive;
    use glam::Vec2;

    /// One quad per entry, side by side in space and in UV.
    fn quads(count: u32, width: f32) -> Mesh {
        let (mut positions, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new());
        for q in 0..count {
            let (x, u, base) = (q as f32 * 2.0, q as f32 * 0.25, positions.len() as u32);
            for (dx, dy) in [(0.0, 0.0), (width, 0.0), (width, 1.0), (0.0, 1.0)] {
                positions.push(Vec3::new(x + dx, dy, 0.0));
                uvs.push(Vec2::new(u + dx * 0.2, dy * 0.2));
            }
            indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
        }
        Mesh::from_parts("quads".into(), positions, None, uvs, indices)
    }

    #[test]
    fn adding_a_part_leaves_the_painted_uvs_and_placement_alone() {
        let old = quads(1, 1.0);
        let mut new = quads(3, 1.0);
        assert!(lost_set(&old, &new).is_none());
        assert!(moved_uvs(&old, &new).is_empty());

        assert!(new.scale < old.scale, "the bigger model is fitted smaller on import");
        keep_placement(&old, &mut new);
        assert_eq!(new.scale, old.scale);
        for v in &old.vertices {
            let p = Vec3::from_array(v.pos);
            assert!(new.vertices.iter().any(|w| Vec3::from_array(w.pos).distance(p) < 1e-4), "{p} moved");
        }
    }

    #[test]
    fn a_rescaled_model_is_fitted_like_a_fresh_import() {
        let old = quads(1, 1.0);
        let mut new = quads(1, 1.0);
        new.scale = old.scale / 100.0;
        new.center = old.center + Vec3::splat(50.0);
        let fitted = new.scale;
        keep_placement(&old, &mut new);
        assert_eq!(new.scale, fitted);
    }

    #[test]
    fn removed_or_rearranged_uvs_are_reported() {
        let old = quads(2, 1.0);
        let fewer = quads(1, 1.0);
        let moved = moved_uvs(&old, &fewer);
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[0].1, 50.0);
        assert_eq!(moved_uvs(&old, &quads(2, 0.5))[0].1, 100.0);
    }

    #[test]
    fn a_renamed_material_is_not_given_another_sets_layers() {
        let old = Primitive::Plane.build();
        let mut new = old.clone();
        new.sets[0].name = "renamed".into();
        assert_eq!(lost_set(&old, &new), Some(old.sets[0].name.as_str()));
    }
}
