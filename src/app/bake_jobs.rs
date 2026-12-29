//! Starting, queueing and collecting mesh-map bakes.
/// Plans the full-map and low-poly ID-only stages needed to restore saved sources.
/// Vertex Color IDs cannot be projected through a high-poly mesh, so those sets
/// use a valid interim source for the full pass and get a separate ID-only pass.
fn project_bake_source_plan(
    saved: &[IdSource],
    set_count: usize,
    active: usize,
    high_poly: bool,
    has_vertex_colors: bool,
    fallback: IdSource,
) -> (Vec<IdSource>, std::collections::VecDeque<usize>) {
    let mut sources = saved.iter().copied().take(set_count).collect::<Vec<_>>();
    sources.resize(set_count, fallback);
    let mut followups = std::collections::VecDeque::new();
    if high_poly {
        let ordered_sets = std::iter::once(active)
            .chain((0..set_count).filter(|&k| k != active));
        for set in ordered_sets {
            if sources[set] == IdSource::VertexColors {
                sources[set] = fallback;
                if has_vertex_colors {
                    followups.push_back(set);
                }
            }
        }
    } else if !has_vertex_colors {
        // Legacy projects may remember Vertex Colors without having serialized
        // that attribute. Keep the rest of the maps bakeable until the user
        // reimports the original FBX/OBJ through the Vertex ID panel.
        sources.iter_mut().for_each(|source| {
            if *source == IdSource::VertexColors {
                *source = fallback;
            }
        });
    }
    (sources, followups)
}

use super::*;

/// Triangles the viewport currently hides, through their Texture Set or their
/// imported object.
fn hidden_triangles(mesh: &crate::mesh::Mesh, hidden_sets: &[bool], hidden_objects: &[bool]) -> Vec<bool> {
    let triangle_count = mesh.indices.len() / 3;
    let mut hidden = vec![false; triangle_count];
    for (set_index, set) in mesh.sets.iter().enumerate() {
        if hidden_sets.get(set_index).copied().unwrap_or(false) {
            for triangle in set.tris.clone() {
                if let Some(flag) = hidden.get_mut(triangle as usize) {
                    *flag = true;
                }
            }
        }
    }
    if mesh.tri_object.len() == triangle_count {
        for (flag, object) in hidden.iter_mut().zip(&mesh.tri_object) {
            *flag |= hidden_objects.get(*object as usize).copied().unwrap_or(false);
        }
    }
    hidden
}

/// The geometry "Recalculate shadows" bakes: what the viewport shows. Hidden
/// triangles neither receive nor cast shadows. They are collapsed to a point
/// instead of removed, so triangle and Texture Set ranges stay valid. `None`
/// when nothing is hidden: the full bake's geometry applies as it is.
fn visible_shadow_bake_mesh(source: &crate::mesh::Mesh, hidden: &[bool]) -> Option<crate::mesh::Mesh> {
    if !hidden.contains(&true) {
        return None;
    }
    let mut mesh = source.clone();
    for (corners, _) in mesh.indices.chunks_exact_mut(3).zip(hidden).filter(|(_, hidden)| **hidden) {
        corners[1] = corners[0];
        corners[2] = corners[0];
    }
    Some(mesh)
}

/// The Texture Sets "Recalculate shadows" updates: every visible one that
/// already has a full bake, the active one first.
fn shadow_recalculation_targets(active: usize, hidden: &[bool], has_bake: &[bool]) -> Vec<usize> {
    std::iter::once(active)
        .chain((0..has_bake.len()).filter(|&set| set != active))
        .filter(|&set| has_bake.get(set).copied().unwrap_or(false) && !hidden.get(set).copied().unwrap_or(false))
        .collect()
}

/// Counts triangles in one Texture Set whose UV triangle has no usable area.
/// Such faces cannot generate texels in the bake's UV raster pass.
pub(super) fn degenerate_uv_triangles(mesh: &crate::mesh::Mesh, set: usize) -> (usize, usize) {
    let total_triangles = (mesh.indices.len() / 3) as u32;
    let range = mesh.sets.get(set).map_or(0..total_triangles, |texture_set| texture_set.tris.clone());
    let total = range.end.saturating_sub(range.start) as usize;
    let mut degenerate = 0usize;

    for triangle in range {
        let first = triangle as usize * 3;
        let Some(indices) = mesh.indices.get(first..first + 3) else { continue };
        let Some(a) = mesh.vertices.get(indices[0] as usize) else { continue };
        let Some(b) = mesh.vertices.get(indices[1] as usize) else { continue };
        let Some(c) = mesh.vertices.get(indices[2] as usize) else { continue };
        let [ax, ay] = a.uv;
        let [bx, by] = b.uv;
        let [cx, cy] = c.uv;
        let twice_area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if !twice_area.is_finite() || twice_area.abs() < 1e-10 {
            degenerate += 1;
        }
    }
    (degenerate, total)
}
/// Counts exact, usable UV overlaps in one Texture Set using the same key
/// and tolerance as the diagnostic report.
pub(super) fn exact_uv_stack_stats(mesh: &crate::mesh::Mesh, set: usize) -> (u32, u32, u32) {
    let total_triangles = (mesh.indices.len() / 3) as u32;
    let range = mesh.sets.get(set).map_or(0..total_triangles, |texture_set| texture_set.tris.clone());
    let mut uv_triangles = Vec::with_capacity(range.end.saturating_sub(range.start) as usize);
    for triangle in range {
        let first = triangle as usize * 3;
        let Some(indices) = mesh.indices.get(first..first + 3) else { continue };
        let Some(a) = mesh.vertices.get(indices[0] as usize) else { continue };
        let Some(b) = mesh.vertices.get(indices[1] as usize) else { continue };
        let Some(c) = mesh.vertices.get(indices[2] as usize) else { continue };
        uv_triangles.push([
            glam::Vec2::from_array(a.uv),
            glam::Vec2::from_array(b.uv),
            glam::Vec2::from_array(c.uv),
        ]);
    }
    super::exact_valid_uv_stack_stats(&uv_triangles)
}


/// Settings for a categorical ID-only pass. When used as a high-poly follow-up,
/// the caller supplies the immutable full-bake snapshot so changes made in the
/// Bake window while the full pass runs cannot leak into the follow-up cache key.
fn id_only_settings(mut settings: bake::BakeSettings) -> bake::BakeSettings {
    settings.id_source = IdSource::VertexColors;
    settings.maps = 0;
    settings.custom.clear();
    settings.high_poly = None;
    settings.cage = None;
    settings.cage_paint = None;
    settings
}

/// Rebuild the AO channel with the same ray-traversal mode as the ordinary bake.
/// Cavity shares the AO ray set and changes the early-hit cutoff; preserve its
/// enabled state even though the existing cavity output is not replaced.
fn ambient_occlusion_only_settings(mut settings: bake::BakeSettings) -> bake::BakeSettings {
    settings.maps = (settings.maps & (1 << 2)) | (1 << 0);
    settings.custom.clear();
    settings
}

/// The regular bake source must remain valid for the selected projection.
/// Vertex Colors is applied only as the ID-only job's per-set override when a
/// high-poly source is selected; after that job, the next full bake still uses
/// Mesh Parts or Materials.
fn next_full_bake_id_source(current: IdSource, high_poly: bool, has_vertex_colors: bool) -> IdSource {
    if high_poly || !has_vertex_colors {
        if current == IdSource::VertexColors { IdSource::MeshParts } else { current }
    } else {
        IdSource::VertexColors
    }
}

/// Applies an explicit source selection to all Texture Sets, filling any
/// missing legacy entries from the supplied active-set fallback.
fn set_id_source_preferences(
    preferences: &mut Vec<IdSource>,
    set_count: usize,
    fallback: IdSource,
    source: IdSource,
) -> bool {
    preferences.resize(set_count, fallback);
    let mut changed = false;
    for preference in preferences {
        if *preference != source {
            *preference = source;
            changed = true;
        }
    }
    changed
}

/// Adds a deferred per-set ID pass once. Requests for the set already running
/// or already queued in the current ID-only batch do not need another pass.
fn vertex_id_rebake_already_scheduled(
    force_running: bool,
    already_running: bool,
    already_queued: bool,
    already_planned_followup: bool,
) -> bool {
    (!force_running && already_running) || already_queued || already_planned_followup
}

pub(super) fn vertex_color_rebake_targets(
    active: usize,
    set_count: usize,
    baked_sources: &[IdSource],
    preferences: &[IdSource],
) -> Vec<usize> {
    let mut targets = Vec::new();
    if active < set_count {
        targets.push(active);
    }
    for set in 0..set_count {
        if baked_sources.get(set) == Some(&IdSource::VertexColors)
            || preferences.get(set) == Some(&IdSource::VertexColors)
        {
            if !targets.contains(&set) {
                targets.push(set);
            }
        }
    }
    targets
}

fn queue_deferred_id_rebake(
    queue: &mut std::collections::VecDeque<usize>,
    set: usize,
    already_scheduled: bool,
) -> bool {
    if already_scheduled || queue.contains(&set) {
        return false;
    }
    queue.push_back(set);
    true
}

impl PainterApp {
    /// Keep the full-bake source valid for the selected projection.
    /// Vertex Colors is applied later as a per-set ID-only override.
    fn ensure_valid_full_bake_id_source(&mut self) {
        if (self.bake_settings.high_poly.is_some() || !vertex_id::has_colors(&self.mesh))
            && self.bake_settings.id_source == IdSource::VertexColors
        {
            self.bake_settings.id_source = IdSource::MeshParts;
            self.project_settings_serial = self.project_settings_serial.wrapping_add(1);
        }
    }

    /// Builds the GPU bake pipeline only when a bake is requested.
    pub(super) fn ensure_baker(&mut self) {
        if self.baker.is_none() {
            let _s = crate::startup_trace::span("baker: lazy GpuBaker::new");
            self.baker = Some(GpuBaker::new_for_adapter(&self.rs.device, &self.rs.adapter));
        }
    }

    /// Settings for the next bake. ID-only jobs retain only the categorical ID map.
    pub(super) fn job_bake_settings(&self) -> bake::BakeSettings {
        let settings = self.bake_settings.clone();
        if self.bake_id_only {
            id_only_settings(settings)
        } else if self.bake_ao_only {
            ambient_occlusion_only_settings(settings)
        } else {
            settings
        }
    }

    /// Starts a full bake of the active Texture Set.
    pub(super) fn start_bake(&mut self, ctx: &egui::Context) {
        if self.bake_job.is_some() {
            self.status = "A bake is already running; the new request was not started.".into();
            return;
        }
        self.ensure_valid_full_bake_id_source();
        self.bake_id_only = false;
        self.bake_ao_only = false;
        self.sets.bake_queue.clear();
        self.bake_batch_settings = Some(self.job_bake_settings());
        self.bake_batch_id_sources = None;
        self.bake_batch_followup_id_sets.clear();
        self.start_bake_set(self.sets.active, ctx);
    }

    /// Rebuilds the Ambient Occlusion shadow map of every visible Texture Set
    /// that has a full bake. The completed AO channel is merged into the current
    /// packed map texture, preserving curvature, cavity, thickness, ID and all
    /// painted map fixes.
    pub(super) fn start_bake_ambient_occlusion(&mut self, ctx: &egui::Context) {
        if self.bake_job.is_some() {
            self.status = "A bake is already running; the AO update was not started.".into();
            return;
        }
        let has_bake: Vec<bool> = self.set_engines().iter().map(|engine| engine.has_bake).collect();
        let hidden = hidden_triangles(&self.mesh, &self.sets.hidden, &self.hidden_objects);
        let mut targets = shadow_recalculation_targets(self.sets.active, &self.sets.hidden, &has_bake);
        // A set whose objects are all hidden has nothing to receive shadows.
        targets.retain(|&set| {
            self.mesh.sets.get(set).is_some_and(|set| {
                !set.tris.clone().all(|t| hidden.get(t as usize).copied().unwrap_or(false))
            })
        });
        if targets.is_empty() {
            self.status = "Nothing to recalculate: show a Texture Set that already has a full mesh-map bake.".into();
            return;
        }

        self.ensure_valid_full_bake_id_source();
        self.bake_id_only = false;
        self.bake_ao_only = true;
        self.sets.bake_queue = targets.iter().skip(1).copied().collect();
        let settings = ambient_occlusion_only_settings(self.bake_settings.clone());
        self.bake_batch_settings = Some(settings);
        self.bake_batch_id_sources = None;
        self.bake_batch_followup_id_sets.clear();
        self.status = "Recalculating Ambient Occlusion shadow map…".into();
        self.start_bake_set(targets[0], ctx);
    }

    /// Recalculate shadows on every visible Texture Set. If the active one has
    /// never had a complete map bake, create its initial maps first; otherwise
    /// bake only AO and merge it into the existing packed map textures.
    pub(super) fn start_recalculate_shadows(&mut self, ctx: &egui::Context) {
        if self.bake_job.is_some() {
            self.pending_shadow_recalculation = true;
            self.status = "Shadow recalculation queued; it will start when the current bake batch finishes.".into();
            return;
        }

        let active_hidden = self.sets.hidden.get(self.sets.active).copied().unwrap_or(false);
        if self.engine.has_bake || active_hidden {
            self.start_bake_ambient_occlusion(ctx);
        } else {
            let set_name = self.mesh.sets.get(self.sets.active)
                .map_or_else(|| "active Texture Set".to_owned(), |set| set.name.clone());
            let others_baked = self.set_engines().iter().enumerate().any(|(set, engine)| {
                engine.has_bake && !self.sets.hidden.get(set).copied().unwrap_or(false)
            });
            self.start_bake(ctx);
            // The other sets' shadows follow once the active one has its maps.
            self.pending_shadow_recalculation = others_baked;
            self.status = format!(
                "{set_name} has no previous mesh-map bake; generating its initial maps before shadows can be recalculated."
            );
        }
    }

    /// An explicit ID source selection in the Bake window applies to every
    /// Texture Set for subsequent full bakes. The source actually baked stays
    /// per-set and is updated only when a bake completes.
    pub(super) fn prefer_id_source_for_all_sets(&mut self, source: IdSource) -> bool {
        set_id_source_preferences(
            &mut self.sets.id_source_preferences,
            self.mesh.sets.len(),
            self.baked_id_source,
            source,
        )
    }

    /// Records the requested Vertex Color source for a set list. A currently
    /// running full bake can finish after a request and write its older source
    /// back, so deferred targets are reasserted immediately before their batch.
    fn prefer_vertex_colors_for_id_sets(&mut self, sets: &[usize]) -> bool {
        self.sets.id_source_preferences.resize(self.mesh.sets.len(), self.baked_id_source);
        let mut changed = false;
        for &set in sets {
            if let Some(source) = self.sets.id_source_preferences.get_mut(set) {
                if *source != IdSource::VertexColors {
                    *source = IdSource::VertexColors;
                    changed = true;
                }
            }
        }
        changed
    }

    /// Rebuilds the active Texture Set's ID map from the loaded low-poly colors.
    pub(super) fn start_bake_id_only(&mut self, ctx: &egui::Context) {
        let active = self.sets.active;
        self.start_bake_id_only_for_sets(&[active], false, ctx);
    }

    /// Rebuilds only the ID maps for the requested sets. A global vertex-color
    /// reimport uses this to refresh every set whose current or preferred source
    /// is Vertex Colors, while a normal panel action passes only the active set.
    /// `force_running` is used after replacing mesh colors: a running ID-only job
    /// may already own a preparation snapshot made from the previous Mesh Arc.
    pub(super) fn start_bake_id_only_for_sets(&mut self, requested: &[usize], force_running: bool, ctx: &egui::Context) {
        if !vertex_id::has_colors(&self.mesh) {
            self.status = "Vertex ID rebake requires per-corner vertex colors. Import them from the original FBX/OBJ first.".into();
            return;
        }

        let mut targets = Vec::new();
        for &set in requested {
            if set < self.mesh.sets.len() && !targets.contains(&set) {
                targets.push(set);
            }
        }
        if targets.is_empty() {
            self.status = "No Texture Sets were selected for the Vertex ID rebake.".into();
            return;
        }

        let next_source = next_full_bake_id_source(
            self.bake_settings.id_source,
            self.bake_settings.high_poly.is_some(),
            vertex_id::has_colors(&self.mesh),
        );
        let mut project_settings_changed = self.bake_settings.id_source != next_source;
        self.bake_settings.id_source = next_source;
        project_settings_changed |= self.prefer_vertex_colors_for_id_sets(&targets);
        if project_settings_changed {
            self.project_settings_serial = self.project_settings_serial.wrapping_add(1);
        }

        if let Some(job) = &self.bake_job {
            let mut added = 0usize;
            for &set in &targets {
                let already_running = match job {
                    BakeJob::Preparing { set: running_set, id_only, settings, .. }
                    | BakeJob::Running { set: running_set, id_only, settings, .. } => {
                        *running_set == set && *id_only && settings.id_source == IdSource::VertexColors
                    }
                };
                let already_queued_in_id_batch = self.bake_id_only && self.sets.bake_queue.contains(&set);
                let already_planned_as_high_poly_followup = self.bake_batch_followup_id_sets.contains(&set);
                if already_queued_in_id_batch {
                    if let Some(source) = self.bake_batch_id_sources.as_mut().and_then(|sources| sources.get_mut(set)) {
                        *source = IdSource::VertexColors;
                    }
                }
                let already_scheduled = vertex_id_rebake_already_scheduled(
                    force_running,
                    already_running,
                    already_queued_in_id_batch,
                    already_planned_as_high_poly_followup,
                );
                if queue_deferred_id_rebake(
                    &mut self.deferred_id_rebake_sets,
                    set,
                    already_scheduled,
                ) {
                    added += 1;
                }
            }
            self.status = if added == 0 {
                "The requested Texture Sets already have Vertex Color ID bakes running or queued.".into()
            } else {
                format!("Queued Vertex Color ID rebakes for {added} Texture Set(s); the current bake will finish first.")
            };
            return;
        }

        let first = targets[0];
        self.bake_id_only = true;
        self.bake_ao_only = false;
        let mut queued = std::mem::take(&mut self.deferred_id_rebake_sets);
        for &set in targets.iter().skip(1) {
            queue_deferred_id_rebake(&mut queued, set, false);
        }
        queued.retain(|&queued_set| queued_set != first);
        self.sets.bake_queue = queued;
        self.bake_batch_settings = Some(self.job_bake_settings());
        self.bake_batch_id_sources = Some(self.sets.id_source_preferences.clone());
        self.bake_batch_followup_id_sets.clear();
        self.start_bake_set(first, ctx);
    }

    /// Bakes every Texture Set, the edited one first.
    pub(super) fn start_bake_all(&mut self, ctx: &egui::Context) {
        if self.bake_job.is_some() {
            self.status = "A bake is already running; the new request was not started.".into();
            return;
        }
        self.ensure_valid_full_bake_id_source();
        self.bake_id_only = false;
        self.bake_ao_only = false;
        let active = self.sets.active;
        self.sets.bake_queue = (0..self.mesh.sets.len()).filter(|&k| k != active).collect();
        self.bake_batch_settings = Some(self.job_bake_settings());
        self.bake_batch_id_sources = None;
        self.bake_batch_followup_id_sets.clear();
        self.start_bake_set(active, ctx);
    }

    /// Restores each Texture Set's saved ID source when opening a project.
    /// The baked maps are rebuilt from the cache or rebaked, since .mpp stores
    /// mesh geometry and layer data rather than duplicating the map textures.
    pub(super) fn start_bake_all_preserving_sources(&mut self, ctx: &egui::Context) {
        if self.bake_job.is_some() {
            self.status = "A bake is already running; the saved-source bake was not started.".into();
            return;
        }
        self.bake_ao_only = false;
        // This batch applies each saved per-set source explicitly. Keep the
        // project's global next-bake preference unchanged during restoration;
        // manual full bakes normalize it when a real job is requested.
        self.bake_id_only = false;
        let active = self.sets.active;
        self.sets.bake_queue = (0..self.mesh.sets.len()).filter(|&k| k != active).collect();
        let high_poly = self.bake_settings.high_poly.is_some();
        let fallback = if self.bake_settings.id_source == IdSource::VertexColors {
            IdSource::MeshParts
        } else {
            self.bake_settings.id_source
        };
        let has_vertex_colors = vertex_id::has_colors(&self.mesh);
        self.bake_batch_settings = Some(self.job_bake_settings());
        let (sources, followups) = project_bake_source_plan(
            &self.sets.id_source_preferences,
            self.mesh.sets.len(),
            active,
            high_poly,
            has_vertex_colors,
            fallback,
        );
        self.bake_batch_id_sources = Some(sources);
        self.bake_batch_followup_id_sets = followups;
        self.start_bake_set(active, ctx);
    }

    fn start_deferred_id_rebake(&mut self, ctx: &egui::Context) {
        if self.bake_job.is_some() {
            return;
        }
        let Some(set) = self.deferred_id_rebake_sets.pop_front() else { return };
        let mut requested_sets = Vec::with_capacity(self.deferred_id_rebake_sets.len() + 1);
        requested_sets.push(set);
        requested_sets.extend(self.deferred_id_rebake_sets.iter().copied());
        let mut project_settings_changed = self.prefer_vertex_colors_for_id_sets(&requested_sets);
        let next_source = next_full_bake_id_source(
            self.bake_settings.id_source,
            self.bake_settings.high_poly.is_some(),
            vertex_id::has_colors(&self.mesh),
        );
        if self.bake_settings.id_source != next_source {
            self.bake_settings.id_source = next_source;
            project_settings_changed = true;
        }
        if project_settings_changed {
            self.project_settings_serial = self.project_settings_serial.wrapping_add(1);
        }
        self.bake_id_only = true;
        self.bake_ao_only = false;
        self.sets.bake_queue = std::mem::take(&mut self.deferred_id_rebake_sets);
        self.bake_batch_settings = Some(self.job_bake_settings());
        self.bake_batch_id_sources = Some(self.sets.id_source_preferences.clone());
        self.bake_batch_followup_id_sets.clear();
        self.start_bake_set(set, ctx);
    }

    /// Cancels the remaining sets after a failed batch member, preserving the
    /// per-set source metadata of any sets that did finish successfully.
    fn abort_bake_batch(&mut self, ctx: &egui::Context) {
        self.bake_job = None;
        self.sets.bake_queue.clear();
        self.bake_batch_settings = None;
        self.bake_batch_id_sources = None;
        self.bake_batch_followup_id_sets.clear();
        self.bake_id_only = false;
        self.bake_ao_only = false;
        self.pending_shadow_recalculation = false;
        self.start_deferred_id_rebake(ctx);
    }

    pub(super) fn start_bake_set(&mut self, set: usize, ctx: &egui::Context) {
        self.ensure_baker();
        if set == self.sets.active {
            self.preview_full_bake_started();
        }
        let Some(res) = self.set_engine_mut(set).map(|e| e.res.min(bake::MAX_BAKE_RES)) else {
            self.abort_bake_batch(ctx);
            return;
        };
        self.sets.baking = set;
        let (uv_degenerate, uv_total) = degenerate_uv_triangles(&self.mesh, set);
        let (uv_stack_groups, uv_stack_faces, uv_stack_max) = exact_uv_stack_stats(&self.mesh, set);
        let uv_set_name = self.mesh.sets.get(set).map_or_else(
            || "active Texture Set".to_owned(),
            |texture_set| texture_set.name.clone(),
        );

        // This snapshot is retained by the BakeJob and reused for every later
        // Texture Set in the batch. Cache key, CPU preparation and GPU uniforms
        // therefore always describe the same settings.
        let mut settings = self.bake_batch_settings.clone().unwrap_or_else(|| self.job_bake_settings());
        if let Some(sources) = &self.bake_batch_id_sources {
            if let Some(source) = sources.get(set) {
                settings.id_source = *source;
            }
        }
        let worker_settings = settings.clone();
        let id_only = self.bake_id_only;
        // Ordinary bakes use the whole mesh. "Recalculate shadows" follows the
        // viewport, so hidden parts stop casting onto the visible ones. The
        // job keeps that snapshot: the UV raster must match the traced scene
        // even if visibility changes while it prepares.
        let visible = self.bake_ao_only
            .then(|| hidden_triangles(&self.mesh, &self.sets.hidden, &self.hidden_objects))
            .and_then(|hidden| visible_shadow_bake_mesh(&self.mesh, &hidden))
            .map(Arc::new);
        // With nothing hidden, the full bake already holds this exact AO.
        let full_bake_cache_settings = (self.bake_ao_only && visible.is_none()).then(|| self.bake_settings.clone());
        let mesh = visible.clone().unwrap_or_else(|| Arc::clone(&self.mesh));
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let prepared = match bake::validate_settings(&worker_settings) {
                Err(error) => Err(error),
                Ok(()) if worker_cancel.load(std::sync::atomic::Ordering::Relaxed) => {
                    Err("Bake preparation cancelled".into())
                }
                Ok(()) => {
                    let key = bake_cache::key(&mesh, &worker_settings, res, set);
                    let full_bake_cache = full_bake_cache_settings.as_ref()
                        .and_then(|full_settings| {
                            let full_key = bake_cache::key(&mesh, full_settings, res, set);
                            bake_cache::load(&full_key)
                        });
                    let cached = full_bake_cache.or_else(|| bake_cache::load(&key));
                    match cached {
                        Some(entry) if !worker_cancel.load(std::sync::atomic::Ordering::Relaxed) => Ok(Prepared::Cached(entry)),
                        Some(_) => Err("Bake preparation cancelled".into()),
                        None => bake::prepare_cancellable(&mesh, &worker_settings, set, &worker_cancel)
                            .map(|scene| Prepared::Scene(scene, key)),
                    }
                }
            };
            let _ = tx.send(prepared);
            ctx.request_repaint();
        });
        self.bake_job = Some(BakeJob::Preparing {
            rx,
            cancel,
            settings,
            id_only,
            set,
            visible,
            phase_started: Instant::now(),
        });
        self.status = if self.bake_ao_only {
            let name = self.mesh.sets.get(set).map_or("active Texture Set", |set| set.name.as_str());
            format!("Preparing shadow update of {name} ({} more after it)…", self.sets.bake_queue.len())
        } else if self.mesh.sets.len() > 1 {
            format!("Preparing bake of {}…", self.mesh.sets[set].name)
        } else {
            "Preparing bake…".into()
        };
        if uv_degenerate > 0 || uv_stack_groups > 0 {
            let mut warnings = Vec::new();
            if uv_degenerate > 0 {
                warnings.push(format!(
                    "{uv_degenerate}/{uv_total} zero-area UV triangles cannot receive texels"
                ));
            }
            if uv_stack_groups > 0 {
                warnings.push(format!(
                    "{uv_stack_faces} triangles in {uv_stack_groups} exact UV stacks share coordinates (max stack {uv_stack_max})"
                ));
            }
            self.status = format!(
                "{} UV warning for {uv_set_name}: {}. Different surfaces sharing exact UVs cannot store different bake values; repack or separate these overlaps when distinct results are required.",
                self.status,
                warnings.join("; "),
            );
        }
    }

    /// Installs one completed result and updates the persisted source metadata
    /// for exactly the Texture Set that owns those maps.
    fn install_baked_maps(
        &mut self,
        set: usize,
        id_only: bool,
        id_source: IdSource,
        maps: bake::BakedMaps,
        report: Arc<bake::BakeReport>,
    ) -> bool {
        let ao_only = self.bake_ao_only;
        {
            let Some(engine) = self.set_engine_mut(set) else { return false };
            if id_only {
                engine.replace_id_map(maps, report);
            } else if ao_only {
                if !engine.replace_ambient_occlusion_map(maps, report) {
                    return false;
                }
            } else {
                engine.set_maps(maps, report);
            }
        }
        if ao_only {
            return true;
        }
        self.sets.baked_id_sources.resize(self.mesh.sets.len(), self.baked_id_source);
        let mut metadata_changed = self.sets.baked_id_sources[set] != id_source;
        self.sets.baked_id_sources[set] = id_source;
        // A project-restore batch can temporarily use Mesh Parts/Materials
        // for the full high-poly pass, then replace only the ID map from the
        // low-poly Vertex Colors. Do not overwrite the saved preferred source
        // until an ordinary user-requested bake commits a new choice.
        if self.bake_batch_id_sources.is_none() {
            self.sets.id_source_preferences.resize(self.mesh.sets.len(), self.baked_id_source);
            metadata_changed |= self.sets.id_source_preferences[set] != id_source;
            self.sets.id_source_preferences[set] = id_source;
        }
        if set == self.sets.active {
            self.baked_id_source = id_source;
        }
        // Only the per-set source metadata is serialized; the transient GPU
        // textures are regenerated from the project bake cache when reopened.
        if metadata_changed {
            self.project_settings_serial = self.project_settings_serial.wrapping_add(1);
        }
        if id_source == IdSource::VertexColors {
            self.vertex_id.mark_id_bake_complete(set);
        }
        true
    }

    /// A bake finished successfully: start the next set or the deferred ID batch.
    pub(super) fn bake_next(&mut self, ctx: &egui::Context) {
        self.bake_job = None;
        if let Some(set) = self.sets.bake_queue.pop_front() {
            self.start_bake_set(set, ctx);
        } else if let Some(set) = self.bake_batch_followup_id_sets.pop_front() {
            // The full high-poly pass is done. Rebuild only the ID map for the
            // saved Vertex Color sets, keeping AO/normal/height and all other
            // high-poly maps from the just-completed pass.
            self.bake_id_only = true;
            let base_settings = self.bake_batch_settings.clone().unwrap_or_else(|| self.bake_settings.clone());
            self.bake_batch_settings = Some(id_only_settings(base_settings));
            self.bake_batch_id_sources = Some(vec![IdSource::VertexColors; self.mesh.sets.len()]);
            self.sets.bake_queue = std::mem::take(&mut self.bake_batch_followup_id_sets);
            self.start_bake_set(set, ctx);
        } else if self.pending_shadow_recalculation {
            self.pending_shadow_recalculation = false;
            self.bake_batch_settings = None;
            self.bake_batch_id_sources = None;
            self.bake_batch_followup_id_sets.clear();
            self.bake_id_only = false;
            self.bake_ao_only = false;
            self.start_recalculate_shadows(ctx);
        } else {
            self.bake_batch_settings = None;
            self.bake_batch_id_sources = None;
            self.bake_id_only = false;
            self.bake_ao_only = false;
            self.start_deferred_id_rebake(ctx);
        }
    }

    pub(super) fn poll_bake(&mut self, ctx: &egui::Context) {
        // Take the job out while advancing it. This permits failure handling to
        // clear a whole batch without overlapping borrows of PainterApp.
        let Some(job) = self.bake_job.take() else { return };
        match job {
            BakeJob::Preparing { rx, cancel, settings, id_only, set, visible, phase_started } => match rx.try_recv() {
                Ok(Ok(Prepared::Cached(entry))) => {
                    let uploaded = {
                        let rs = &self.rs;
                        out_of_memory_guard(&rs.device, || {
                            if self.bake_ao_only {
                                entry.upload_ao_only(&rs.device, &rs.queue)
                            } else {
                                entry.upload(&rs.device, &rs.queue)
                            }
                        })
                    };
                    match uploaded {
                        Ok((maps, report)) => {
                            let message = if self.bake_ao_only && visible.is_none() {
                                "Shadows restored from the full bake: nothing is hidden, so there is nothing else to remove.".to_owned()
                            } else if self.bake_ao_only {
                                format!("Loaded cached shadows for the visible geometry ({}², from {}).", report.resolution, report.source)
                            } else {
                                format!(
                                    "Loaded {} cached mesh maps ({}², from {}).",
                                    report.baked.count_ones(), report.resolution, report.source
                                )
                            };
                            if self.install_baked_maps(set, id_only, settings.id_source, maps, Arc::new(report)) {
                                self.status = message;
                                self.bake_next(ctx);
                            } else {
                                self.fail_mcp_bake("The Texture Set for this cached bake no longer exists.");
                                self.status = "Cached bake could not be assigned to its Texture Set.".into();
                                self.abort_bake_batch(ctx);
                            }
                        }
                        Err(e) => {
                            self.fail_mcp_bake(&e);
                            self.status = e;
                            self.abort_bake_batch(ctx);
                        }
                    }
                }
                Ok(Ok(Prepared::Scene(mut scene, key))) => {
                    let res = self.set_engines().get(set).map_or(self.engine.res, |e| e.res);
                    // Hidden triangles must not be rasterized into the UV maps either.
                    let visible_gpu_mesh = visible.as_ref().map(|mesh| GpuMesh::new(&self.rs.device, mesh));
                    let started = {
                        let (baker, rs) = (
                            self.baker.as_ref().expect("a bake job initializes the GPU baker"),
                            &self.rs,
                        );
                        let gpu_mesh = visible_gpu_mesh.as_ref().unwrap_or(&self.gpu_mesh);
                        out_of_memory_guard(&rs.device, || baker.start_owned(&rs.device, &rs.queue, gpu_mesh, &mut scene, &settings, res))
                    };
                    match started {
                        Ok(run) => {
                            self.bake_job = Some(BakeJob::Running {
                                run,
                                key,
                                settings,
                                id_only,
                                set,
                                phase_started: Instant::now(),
                            });
                            ctx.request_repaint();
                        }
                        Err(e) => {
                            self.fail_mcp_bake(&e);
                            self.status = e;
                            self.abort_bake_batch(ctx);
                        }
                    }
                }
                Ok(Err(e)) => {
                    self.fail_mcp_bake(&e);
                    self.status = e;
                    self.abort_bake_batch(ctx);
                }
                Err(mpsc::TryRecvError::Empty) => {
                    self.bake_job = Some(BakeJob::Preparing {
                        rx,
                        cancel,
                        settings,
                        id_only,
                        set,
                        visible,
                        phase_started,
                    });
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.fail_mcp_bake("The bake preparation stopped unexpectedly.");
                    self.status = "Bake preparation stopped unexpectedly.".into();
                    self.abort_bake_batch(ctx);
                }
            },
            BakeJob::Running { mut run, key, settings, id_only, set, phase_started } => {
                let pumped = {
                    let (baker, rs) = (
                        self.baker.as_ref().expect("a running bake owns an initialized GPU baker"),
                        &self.rs,
                    );
                    out_of_memory_guard(&rs.device, || baker.pump(&mut run, &rs.device, &rs.queue, ctx))
                };
                match pumped {
                    Err(e) => {
                        self.fail_mcp_bake(&e);
                        self.status = e;
                        self.abort_bake_batch(ctx);
                    }
                    Ok(None) => {
                        self.bake_job = Some(BakeJob::Running {
                            run,
                            key,
                            settings,
                            id_only,
                            set,
                            phase_started,
                        });
                    }
                    Ok(Some(maps)) => {
                        let report = run.report.clone();
                        let matched = match report.matched_names {
                            0 => String::new(),
                            n => format!(", {n} parts matched by name"),
                        };
                        let set_res = self.set_engines().get(set).map_or(self.engine.res, |e| e.res);
                        let upscaled = if report.resolution < set_res { format!(", upscaled to {set_res}²") } else { String::new() };
                        let set_name = match self.mesh.sets.get(set) {
                            Some(s) if self.mesh.sets.len() > 1 => format!(" for {}", s.name),
                            _ => String::new(),
                        };
                        let message = format!(
                            "Baked {} mesh maps{set_name} from {} ({} tris, {} parts{matched}{}) at {}²{upscaled}.",
                            report.baked.count_ones(),
                            report.source,
                            report.triangles,
                            report.parts,
                            if report.used_cage { ", cage" } else { "" },
                            report.resolution
                        );
                        // GPU readback is staged asynchronously on the UI thread.
                        // The returned worker receives only CPU bytes for compression.
                        if let Some(pending) = bake_cache::store(key, &maps, report.clone(), &self.rs.device, &self.rs.queue) {
                            self.bake_cache_writes.push(pending);
                            ctx.request_repaint();
                        }
                        let ao_only = self.bake_ao_only;
                        if self.install_baked_maps(set, id_only, settings.id_source, maps, report) {
                            self.status = if id_only {
                                "Baked the ID map from the vertex colors.".into()
                            } else if ao_only {
                                "Recalculated shadows from the visible geometry; other mesh maps were preserved.".into()
                            } else {
                                message
                            };
                            self.bake_next(ctx);
                        } else {
                            self.fail_mcp_bake("The Texture Set for this bake no longer exists.");
                            self.status = "Bake result could not be assigned to its Texture Set.".into();
                            self.abort_bake_batch(ctx);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn bake_progress(&self) -> Option<(f32, &'static str)> {
        match &self.bake_job {
            None => None,
            Some(BakeJob::Preparing { .. }) => Some((0.0, "Preparing")),
            Some(BakeJob::Running { run, .. }) => Some((run.progress(), "Baking")),
        }
    }
}

#[cfg(test)]
mod project_bake_source_plan_tests {
    use super::{
        ambient_occlusion_only_settings, hidden_triangles, id_only_settings, next_full_bake_id_source,
        project_bake_source_plan, queue_deferred_id_rebake, set_id_source_preferences, shadow_recalculation_targets,
        vertex_color_rebake_targets, vertex_id_rebake_already_scheduled, visible_shadow_bake_mesh,
    };
    use crate::bake::IdSource;
    use std::collections::VecDeque;

    #[test]
    fn shadow_recalculation_drops_only_hidden_geometry() {
        let mesh = crate::mesh::Primitive::Plane.build();
        let triangles = mesh.indices.len() / 3;
        let nothing = hidden_triangles(&mesh, &[], &[]);
        assert!(visible_shadow_bake_mesh(&mesh, &nothing).is_none(), "nothing hidden: reuse the full bake");

        let mut hidden = nothing;
        hidden[1] = true;
        let visible = visible_shadow_bake_mesh(&mesh, &hidden).expect("something is hidden");
        assert_eq!(visible.indices.len(), mesh.indices.len(), "triangle ranges stay valid");
        for t in 0..triangles {
            let corners = &visible.indices[t * 3..t * 3 + 3];
            if t == 1 {
                assert!(corners.iter().all(|&c| c == mesh.indices[3]));
            } else {
                assert_eq!(corners, &mesh.indices[t * 3..t * 3 + 3]);
            }
        }
    }

    #[test]
    fn shadow_recalculation_updates_every_visible_baked_set() {
        let has_bake = [true, true, false, true];
        assert_eq!(shadow_recalculation_targets(1, &[], &has_bake), vec![1, 0, 3]);
        // Hidden and never-baked sets are left alone, the active one included.
        assert_eq!(shadow_recalculation_targets(1, &[false, true], &has_bake), vec![0, 3]);
        assert_eq!(shadow_recalculation_targets(2, &[], &has_bake), vec![0, 1, 3]);
    }

    #[test]
    fn ao_only_bake_preserves_the_normal_bakes_cavity_ray_mode() {
        let mut settings = crate::bake::BakeSettings::default();
        let ao = ambient_occlusion_only_settings(settings.clone());
        assert_eq!(ao.maps, (1 << 0) | (1 << 2));
        assert!(ao.custom.is_empty());

        settings.maps &= !(1 << 2);
        let ao_without_cavity = ambient_occlusion_only_settings(settings);
        assert_eq!(ao_without_cavity.maps, 1 << 0);
    }

    #[test]
    fn explicit_id_source_selection_updates_all_texture_set_preferences_once() {
        let mut preferences = vec![
            IdSource::Materials,
            IdSource::VertexColors,
            IdSource::MeshParts,
        ];
        assert!(set_id_source_preferences(
            &mut preferences,
            4,
            IdSource::Materials,
            IdSource::VertexColors,
        ));
        assert_eq!(preferences, vec![IdSource::VertexColors; 4]);
        assert!(!set_id_source_preferences(
            &mut preferences,
            4,
            IdSource::Materials,
            IdSource::VertexColors,
        ));
    }

    #[test]
    fn high_poly_vertex_color_followup_changes_only_id_only_fields_on_snapshot() {
        let mut snapshot = crate::bake::BakeSettings {
            quality: crate::bake::Quality::High,
            maps: crate::bake::ALL_MAPS,
            high_poly: Some(std::path::PathBuf::from("project-high.fbx")),
            cage: Some(std::path::PathBuf::from("project-cage.fbx")),
            ..Default::default()
        };
        snapshot.ao_rays = 73;
        snapshot.ao_distance = 0.41;
        snapshot.custom.push(crate::bake::CustomKind::Flow.default_map());

        let followup = id_only_settings(snapshot.clone());

        assert_eq!(followup.id_source, IdSource::VertexColors);
        assert_eq!(followup.maps, 0);
        assert!(followup.custom.is_empty());
        assert!(followup.high_poly.is_none());
        assert!(followup.cage.is_none());
        assert!(followup.cage_paint.is_none());
        assert_eq!(followup.quality, snapshot.quality);
        assert_eq!(followup.ao_rays, snapshot.ao_rays);
        assert_eq!(followup.ao_distance, snapshot.ao_distance);
    }

    #[test]
    fn id_only_vertex_color_pass_keeps_the_next_full_bake_source_valid() {
        assert_eq!(
            next_full_bake_id_source(IdSource::MeshParts, false, true),
            IdSource::VertexColors,
        );
        assert_eq!(
            next_full_bake_id_source(IdSource::Materials, false, true),
            IdSource::VertexColors,
        );
        assert_eq!(
            next_full_bake_id_source(IdSource::MeshParts, true, true),
            IdSource::MeshParts,
        );
        assert_eq!(
            next_full_bake_id_source(IdSource::Materials, true, true),
            IdSource::Materials,
        );
        assert_eq!(
            next_full_bake_id_source(IdSource::VertexColors, true, true),
            IdSource::MeshParts,
        );
        assert_eq!(
            next_full_bake_id_source(IdSource::VertexColors, false, false),
            IdSource::MeshParts,
        );
    }

    #[test]
    fn forced_color_reimport_requeues_only_a_running_snapshot() {
        assert!(vertex_id_rebake_already_scheduled(false, true, false, false));
        assert!(!vertex_id_rebake_already_scheduled(true, true, false, false));
        assert!(vertex_id_rebake_already_scheduled(true, true, true, false));
        assert!(vertex_id_rebake_already_scheduled(true, false, false, true));
    }

    #[test]
    fn global_vertex_color_reimport_targets_only_active_and_vertex_color_sets() {
        let baked = [
            IdSource::MeshParts,
            IdSource::VertexColors,
            IdSource::Materials,
            IdSource::MeshParts,
        ];
        let preferred = [
            IdSource::Materials,
            IdSource::Materials,
            IdSource::VertexColors,
            IdSource::MeshParts,
        ];
        assert_eq!(
            vertex_color_rebake_targets(0, 4, &baked, &preferred),
            vec![0, 1, 2],
        );
    }

    #[test]
    fn deferred_vertex_id_queue_deduplicates_per_set_without_merging_targets() {
        let mut queue = VecDeque::from([2, 0]);
        assert!(!queue_deferred_id_rebake(&mut queue, 2, false));
        assert!(!queue_deferred_id_rebake(&mut queue, 1, true));
        assert!(queue_deferred_id_rebake(&mut queue, 3, false));
        assert_eq!(queue.into_iter().collect::<Vec<_>>(), vec![2, 0, 3]);
    }


    #[test]
    fn low_poly_project_restores_each_saved_id_source_without_extra_passes() {
        let saved = [IdSource::VertexColors, IdSource::Materials, IdSource::MeshParts];
        let (sources, followups) = project_bake_source_plan(
            &saved, 3, 1, false, true, IdSource::MeshParts,
        );
        assert_eq!(sources, saved.to_vec());
        assert!(followups.is_empty());
    }

    #[test]
    fn high_poly_project_defers_only_vertex_color_id_maps_in_active_first_order() {
        let saved = [
            IdSource::VertexColors,
            IdSource::Materials,
            IdSource::VertexColors,
            IdSource::MeshParts,
        ];
        let (sources, followups) = project_bake_source_plan(
            &saved, 4, 2, true, true, IdSource::Materials,
        );
        assert_eq!(
            sources,
            vec![
                IdSource::Materials,
                IdSource::Materials,
                IdSource::Materials,
                IdSource::MeshParts,
            ]
        );
        assert_eq!(followups.into_iter().collect::<Vec<_>>(), vec![2, 0]);
    }

    #[test]
    fn missing_legacy_vertex_colors_fall_back_without_aborting_other_texture_sets() {
        let (sources, followups) = project_bake_source_plan(
            &[IdSource::VertexColors, IdSource::Materials],
            2,
            0,
            false,
            false,
            IdSource::MeshParts,
        );
        assert_eq!(sources, vec![IdSource::MeshParts, IdSource::Materials]);
        assert!(followups.is_empty());
    }

    #[test]
    fn high_poly_project_without_vertex_colors_keeps_maps_bakeable_without_followup() {
        let saved = [
            IdSource::VertexColors,
            IdSource::Materials,
            IdSource::VertexColors,
        ];
        let (sources, followups) = project_bake_source_plan(
            &saved,
            3,
            1,
            true,
            false,
            IdSource::MeshParts,
        );
        assert_eq!(
            sources,
            vec![
                IdSource::MeshParts,
                IdSource::Materials,
                IdSource::MeshParts,
            ]
        );
        assert!(followups.is_empty());
    }

    #[test]
    fn legacy_short_source_lists_are_padded_to_the_texture_set_count() {
        let (sources, followups) = project_bake_source_plan(
            &[IdSource::VertexColors],
            3,
            0,
            true,
            true,
            IdSource::MeshParts,
        );
        assert_eq!(sources, vec![IdSource::MeshParts; 3]);
        assert_eq!(followups.into_iter().collect::<Vec<_>>(), vec![0]);
    }
}
