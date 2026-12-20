// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Aligning every view of a point to its reference render, in one pass.
//!
//! The template is the point's stored bitmap as the views' starting keypoints
//! render it: the reference observation's `R×R` render at its own keypoint.
//! Each other view is searched once against it. The reference observation's
//! keypoint is not moved. Where the point has no reference observation and the
//! reference-view rule finds no eligible view, there is nothing to align to.
//! For a measured point the sub-pixel step reads the surface
//! ([`super::surface`]). Every score's weights follow the renders it reads
//! ([`PatchWindow::for_render`]): the integer search reads renders on the flat
//! square with the round window, the step through the surface reads the
//! surface's mask. See `specs/core/patch/patch-keypoint-localization.md`.

use super::search::{
    search_shift, search_shift_plus_descent, window_reading, SearchScratch, ShiftResult,
};
use super::surface::{
    step_from_scores, surface_scores, surface_subpixel, SurfaceTemplate, SurfaceView,
};
use super::{
    below_absolute_floor, extract_core, member_self_similarity_radius, prof, project,
    render_context, seed_frame, shifted_center, ContextTile, KeypointLocalization,
    KeypointLocalizeParams, LocalizeError, SearchStrategy,
};
use std::borrow::BorrowMut;

use crate::camera::sampler::{RegionPool, Sampler, ViewRegions};
use crate::camera::PhotographReadError;
use crate::numeric::median_in_place;
use crate::patch::cloud::OrientedPatch;
use crate::patch::keypoint_subpixel::render_core_on_surface;
use crate::patch::normal_refine::{
    build_render_support, build_support, znormalize_into_kept, PatchWindow, ProjectedImage,
    SamplerChoice, Support, TileRender, MIN_MASK_PIXELS,
};
use crate::patch::reference_view::ReferenceViewOptions;
use crate::patch::stored_bitmap::{
    bitmap_from_tile, bitmap_planes, render_observation_tile, render_reference, BitmapScorer,
    BitmapSurface,
};
use crate::progress::Progress;

/// Whether `view` sees `patch` at least `min_grazing_cos` away from edge-on:
/// the absolute cosine between the viewing direction (camera to point, or the
/// direction itself for a point at infinity, to which every ray is parallel)
/// and the patch normal. The localizer drops a view that fails this, and the
/// reference-view rule in [`resolve_reference`] never picks one.
pub(in crate::patch) fn faces_view(
    patch: &OrientedPatch,
    view: &ProjectedImage<'_>,
    min_grazing_cos: f64,
) -> bool {
    let d = if patch.w == 0.0 {
        patch.center.coords
    } else {
        patch.center - view.cam_from_world.inverse_translation_origin()
    };
    let dn = d.norm();
    dn > 1e-12 && (d.dot(&patch.normal()) / dn).abs() >= min_grazing_cos
}

/// Decide what the views are aligned to: the position among them of the
/// reference observation, or `None` where there is none. The localizer and the
/// sub-pixel refiner both call this, so given the same views and keypoints they
/// align to the same reference render.
///
/// Each entry of `patch_views` is an image with what reads its photograph (a [`ViewRegions`]
/// or a mutable reference to one), and `seeds` is parallel to it; `given` is the position in
/// them of the caller's reference, which is the reference. With none, only views that pass the
/// grazing pre-filter ([`faces_view`] at `min_grazing_cos`) are candidates: the reference-view
/// rule, run with `reference_view`, reads the facing views' renders at their starting keypoints
/// (a view with no seed rendered through the patch itself) and its pick is the reference, as
/// [`render_patch_bitmap`](crate::patch::stored_bitmap::render_patch_bitmap) stores it. `surface`
/// gives, for a position in `patch_views`, the point's measured surface as that view sees it:
/// each tile the rule reads follows it, and the rule's scores weight the tiles as they are
/// rendered ([`PatchWindow::for_render`]). Where the
/// rule finds no eligible view there is no reference, and so where the facing views'
/// photographs differ in channel count, since the rule compares their tiles with each other.
/// [`localize_patch_keypoints`](super::localize_patch_keypoints) and
/// [`refine_patch_keypoints`](crate::patch::keypoint_subpixel::refine_patch_keypoints)
/// refuse such views before they get here. A read of a photograph that fails is
/// returned as its error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_reference<'r, 's>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    patch_views: &mut [(u32, impl BorrowMut<ViewRegions<'r>>)],
    seeds: &[Option<[f64; 2]>],
    surface: impl Fn(usize) -> Option<&'s BitmapSurface>,
    given: Option<usize>,
    min_grazing_cos: f64,
    resolution: u32,
    sampler: SamplerChoice,
    reference_view: &ReferenceViewOptions,
    progress: &Progress<'_>,
) -> Result<Option<usize>, PhotographReadError> {
    let facing: Vec<usize> = (0..patch_views.len())
        .filter(|&k| faces_view(patch, &views[patch_views[k].0 as usize], min_grazing_cos))
        .collect();
    if given.is_some() || facing.len() < 2 {
        return Ok(given.or((facing.len() == 1).then(|| facing[0])));
    }
    let channels = |k: usize| views[patch_views[k].0 as usize].source.channels();
    if facing.iter().any(|&k| channels(k) != channels(facing[0])) {
        return Ok(None);
    }
    let seeds: Vec<Option<[f64; 2]>> = facing.iter().map(|&k| seeds[k]).collect();
    let mut facing_views: Vec<(u32, &mut ViewRegions<'r>)> = patch_views
        .iter_mut()
        .enumerate()
        .filter(|(k, _)| facing.binary_search(k).is_ok())
        .map(|(_, (v, r))| (*v, r.borrow_mut()))
        .collect();
    let render = render_reference(
        patch,
        views,
        &mut facing_views,
        &seeds,
        |j| surface(facing[j]),
        resolution,
        sampler,
        reference_view,
        progress,
    )
    .map_err(|e| {
        e.expect_photograph(
            "each facing view's image indexed `views` in `faces_view`, and `seeds` is taken \
             parallel to the facing views",
        )
    })?;
    Ok(render.reading.choice.reference.map(|anchor| facing[anchor]))
}

/// One view of the point that survived the pre-filter.
struct AlignedView<'r, 's> {
    /// Image index into the caller's `views`.
    idx: u32,
    /// What every read of the view goes through.
    regions: ViewRegions<'r>,
    /// The view's starting keypoint, as given (`None` starts at the projection).
    seed: Option<[f64; 2]>,
    /// The patch slid onto `seed` ([`seed_frame`]): the frame the view's tiles
    /// are rendered through and its offsets are read on.
    patch_frame: OrientedPatch,
    /// Whether `patch_frame` is at `seed`: no seed was given, or the seed's ray could
    /// be followed. When it could not, `patch_frame` is the patch and the view starts
    /// at the projection instead.
    start_is_seed: bool,
    /// The point's projection into the view, source px.
    proj: [f64; 2],
    /// The sampler every render of the view on the flat square uses.
    sampler: Sampler,
    /// The patch's measured surface as this view sees it, or `None` for the
    /// flat square. A view whose surface is not flat gets no integer search;
    /// any other view's integer search reads the flat square.
    surface: Option<&'s BitmapSurface>,
    /// The sampler every render of the view through `surface` uses, chosen
    /// from the map through it; `sampler` where `surface` is `None`.
    surface_sampler: Sampler,
    /// The offset of `patch_frame`'s centre from the view's start, grid px:
    /// zero until a search made again moves the frame onto the keypoint it
    /// found.
    frame_offset: [f64; 2],
    /// The integer peak of the search that placed the view, `[col, row]` grid
    /// px on `patch_frame`, and that search's `±margin`.
    peak: Option<([i64; 2], i64)>,
    /// The final offset from `patch_frame`'s centre on its grid, `[u, v]` in grid px.
    off: [f64; 2],
    /// The plain ZNCC against the template at the integer peak, through the
    /// surface where the sub-pixel step read it there.
    zncc: f64,
    /// Whether the view was placed: the anchor, a view the search scored, or
    /// every view where there was no template to search against.
    placed: bool,
    /// Whether the view passed the member self-similarity gate.
    localizable: bool,
    /// Whether the step through the surface, run alone for a view of a
    /// non-flat measured surface, held the view at its reach.
    clamped_at_reach: bool,
}

/// The template the views are aligned to: z-normalized, `kept · n` long with
/// `√w` folded in, and which of the original channels it keeps.
pub(in crate::patch) struct Template {
    pub(in crate::patch) values: Vec<f32>,
    pub(in crate::patch) mask: Vec<bool>,
}

impl Template {
    /// The template from a raw `channels · n` core over the support. `None`
    /// when no channel carries texture.
    pub(in crate::patch) fn from_raw(
        raw: &[f32],
        channels: usize,
        support: &Support,
    ) -> Option<Self> {
        let n = support.pixels.len();
        let mut values = Vec::new();
        let (_, mask) = znormalize_into_kept(
            raw,
            1,
            channels,
            n,
            &support.weights,
            support.total_weight,
            &support.sqrt_weights,
            &mut values,
        )?;
        Some(Self { values, mask })
    }

    /// The template from an `R×R` bitmap of `channels` interleaved `u8`
    /// values, of which the leading three are read, so an RGBA bitmap's alpha
    /// (a confidence, not a colour) is not scored. `None` when the bitmap is
    /// not on the support's grid or no channel carries texture.
    pub(in crate::patch) fn from_bitmap(
        bitmap: &[u8],
        channels: usize,
        resolution: usize,
        support: &Support,
    ) -> Option<Self> {
        if channels == 0 || bitmap.len() != resolution * resolution * channels {
            return None;
        }
        let colour = channels.min(3);
        let n = support.pixels.len();
        let mut raw = vec![0f32; colour * n];
        for (k, &p) in support.pixels.iter().enumerate() {
            for c in 0..colour {
                raw[c * n + k] = f32::from(bitmap[p * channels + c]);
            }
        }
        Self::from_raw(&raw, colour, support)
    }
}

/// Align every view of `patch_views` to the point's reference render, once.
///
/// See [`super::localize_patch_keypoints`], which this is the body of.
/// Each view kept past the pre-filter is read through one [`ViewRegions`]
/// made from `pool`, which every read of it shares.
#[allow(clippy::too_many_arguments)]
pub(super) fn align_to_reference<'r, 's>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'r>],
    pool: &'r RegionPool,
    patch_views: &[u32],
    patch_keypoints: Option<&[Option<[f64; 2]>]>,
    reference: Option<usize>,
    surface: &dyn Fn(usize) -> Option<&'s BitmapSurface>,
    params: &KeypointLocalizeParams,
    progress: &Progress<'_>,
) -> Result<KeypointLocalization, LocalizeError> {
    let resolution = params.resolution.max(2);
    let r = resolution as usize;
    let margin = params.search.ceil().max(1.0) as i64;
    let wpp_u = 2.0 * patch.half_extent[0] / resolution as f64;
    let wpp_v = 2.0 * patch.half_extent[1] / resolution as f64;
    // The window follows the render: the template and the integer search read
    // renders on the flat square, so they keep the round window whether or
    // not the point is measured. The steps through the surface take their
    // weights from the renders they pair (`surface_template`,
    // `surface_subpixel`, `finish`).
    let support = build_support(params.window, resolution);
    let n = support.pixels.len();

    // Dedup (a point can carry two observations in one image), the grazing
    // pre-filter and the projection, in the patch views' order.
    let mut seen = std::collections::HashSet::new();
    let mut states: Vec<AlignedView> = Vec::new();
    for (slot, &i) in patch_views.iter().enumerate() {
        if !seen.insert(i) {
            continue;
        }
        let view = &views[i as usize];
        if !faces_view(patch, view, params.min_grazing_cos) {
            continue;
        }
        let Some(proj) = project(view, &patch.center, patch.w) else {
            continue;
        };
        let seed = patch_keypoints.and_then(|seeds| seeds[slot]);
        let (patch_frame, start_is_seed) = seed_frame(patch, view, seed);
        let sampler = params.sampler.for_observation(
            patch,
            view.camera,
            view.cam_from_world,
            seed,
            resolution,
        );
        let view_surface = surface(slot);
        let surface_sampler = match view_surface {
            Some(s) => params.sampler.for_observation_on_surface(
                patch,
                Some(&s.heights),
                view.camera,
                view.cam_from_world,
                seed,
                resolution,
            ),
            None => sampler,
        };
        states.push(AlignedView {
            idx: i,
            regions: ViewRegions::new(view.source, pool),
            seed,
            patch_frame,
            start_is_seed,
            proj: [proj.0, proj.1],
            sampler,
            surface: view_surface,
            surface_sampler,
            frame_offset: [0.0; 2],
            peak: None,
            off: [0.0; 2],
            zncc: f64::NAN,
            placed: false,
            localizable: true,
            clamped_at_reach: false,
        });
    }

    // The reference: the caller's, where it survived the pre-filter, else the
    // rule's pick from the renders at the starting keypoints. It is matched by
    // image, so a reference given at a repeated image's dropped slot is kept.
    let given = reference
        .and_then(|k| patch_views.get(k))
        .and_then(|&img| states.iter().position(|st| st.idx == img));
    let anchor = prof::REFERENCE.time(|| {
        let seeds: Vec<Option<[f64; 2]>> = states.iter().map(|st| st.seed).collect();
        let surfaces: Vec<Option<&BitmapSurface>> = states.iter().map(|st| st.surface).collect();
        let mut set: Vec<(u32, &mut ViewRegions<'r>)> = states
            .iter_mut()
            .map(|st| (st.idx, &mut st.regions))
            .collect();
        resolve_reference(
            patch,
            views,
            &mut set,
            &seeds,
            |k| surfaces[k],
            given,
            params.min_grazing_cos,
            resolution,
            params.sampler,
            &ReferenceViewOptions::default(),
            progress,
        )
    })?;
    progress.check_cancel()?;

    // The template, never blurred. The reference's tile is rendered at its
    // keypoint; one whose keypoint the slide refuses has no
    // tile there, and so no template. Its raw core is kept for the sub-pixel
    // step through a measured surface.
    let template = match anchor {
        Some(a) if !states[a].start_is_seed => None,
        Some(a) => {
            let st = &mut states[a];
            prof::count(&prof::N_RENDER, 1);
            let tile = prof::RENDER.time(|| {
                render_context(
                    &st.patch_frame,
                    &views[st.idx as usize],
                    &mut st.regions,
                    0.0,
                    0.0,
                    wpp_u,
                    wpp_v,
                    resolution,
                    resolution,
                    st.sampler,
                    progress,
                )
            })?;
            let mut raw = vec![0f32; tile.channels * n];
            if extract_core(&tile, &support, r, 0, 0, &mut raw) {
                Template::from_raw(&raw, tile.channels, &support)
                    .map(|template| (template, raw, tile.channels))
            } else {
                None
            }
        }
        None => None,
    };
    // For a measured point, the reference's core over the texels its render
    // through its surface shows: the template the sub-pixel step reads each
    // view against. A reference whose surface shows too few texels, or whose
    // render through it leaves the photograph or the surface, has nothing to
    // align to there, as a reference with no tile has nothing on the flat
    // square.
    let surface_step = states.iter().any(|st| st.surface.is_some());
    let reference_on_surface = anchor.is_some_and(|a| states[a].surface.is_some());
    let (template, surface_template) = match (template, anchor) {
        (Some((template, raw, channels)), Some(a)) if surface_step => {
            match surface_template(
                &mut states[a],
                views,
                &support,
                params.window,
                raw,
                channels,
                wpp_u,
                wpp_v,
                resolution,
                progress,
            )? {
                Some(surface_template) => (Some(template), Some(surface_template)),
                None => (None, None),
            }
        }
        (template, _) => (template.map(|(template, _, _)| template), None),
    };

    let Some(template) = template else {
        // Nothing to align to (the reference's tile leaves the frame, is flat
        // or cannot be placed at its keypoint, or the rule finds no eligible
        // view): there is no reference, every view stays at its start,
        // unscored, and the keypoints mean what they meant before.
        for st in &mut states {
            st.placed = true;
        }
        return Ok(finish(
            patch,
            views,
            states,
            None,
            None,
            TileRender::FlatSquare,
            wpp_u,
            wpp_v,
            params,
            progress,
        )?);
    };
    if let Some(a) = anchor {
        states[a].zncc = 1.0;
        states[a].placed = true;
    }

    let mut scratch = SearchScratch::default();
    // The shift grids, reserved once and fallibly: they are `(2 · margin + 1)²`
    // per grid and the search resizes into them, so reserving the capacity here
    // means every later `resize` sits inside it and cannot be the allocation
    // that aborts.
    scratch.try_reserve_grids((2 * margin + 1) as usize)?;
    let context_res = resolution + 2 * margin as u32;
    // The context tile is centred on the view's frame, slid onto its start, so
    // the `(0, 0)` shift reads its core at `margin`. The other shifts read the
    // same render: a sub-window at `d` is the frame moved by `d` within its own
    // plane, where the patch slid onto that sub-window's keypoint sits on the
    // same ray at the depth of the plane facing the camera. The two differ by
    // about `|d|·sin θ / depth` of the depth (`θ` the viewing angle), which
    // grows with the shift: past `REANCHOR_MIN_SHIFT` the view is rendered
    // again through the patch slid onto the keypoint the search found, and
    // searched again within `REANCHOR_MARGIN` of it (`reanchor`).
    let c0 = margin as usize;
    let mut member_scratch: Vec<f32> = Vec::new();
    for (si, st) in states.iter_mut().enumerate() {
        if Some(si) == anchor {
            continue;
        }
        // The cancel flag is polled per view: the render is the expensive half
        // of a wide search.
        progress.check_cancel()?;
        let view = &views[st.idx as usize];
        // A view of a measured surface that is not flat gets the step through
        // the surface alone, about its starting keypoint: the flat square's
        // search found that keypoint's lock, and the surface refines it.
        if let (Some(surface_template), true) = (
            &surface_template,
            st.surface.is_some_and(|s| !s.heights.is_flat()),
        ) {
            surface_step_alone(
                st,
                view,
                surface_template,
                wpp_u,
                wpp_v,
                resolution,
                params,
                &mut member_scratch,
                progress,
            )?;
            continue;
        }
        prof::count(&prof::N_RENDER, 1);
        let tile = prof::RENDER.time(|| {
            render_context(
                &st.patch_frame,
                view,
                &mut st.regions,
                0.0,
                0.0,
                wpp_u,
                wpp_v,
                resolution,
                context_res,
                st.sampler,
                progress,
            )
        })?;
        // Member self-similarity gate: a view whose own tile fixes no 2D
        // position matches itself a few pixels away and correlates to noise
        // against anything, so it is refused before it is searched.
        if params.member_self_similarity_gate_is_on() {
            let radius = member_self_similarity_radius(&tile, r, c0, c0, &mut member_scratch);
            if !params.admits_member_zncc_self_similarity_radius(radius) {
                prof::count(&prof::N_DROP_UNLOCALIZABLE, 1);
                st.localizable = false;
                continue;
            }
        }
        if let Some(sh) = search_tile(
            &tile,
            &mut scratch,
            &support,
            &template,
            r,
            margin,
            c0,
            params.search_strategy,
        ) {
            st.off = [sh.dx, sh.dy];
            st.zncc = sh.peak;
            st.peak = Some(([sh.ix, sh.iy], margin));
            st.placed = true;
            if sh.dx.hypot(sh.dy) > REANCHOR_MIN_SHIFT {
                reanchor(
                    patch,
                    view,
                    st,
                    wpp_u,
                    wpp_v,
                    resolution,
                    &mut scratch,
                    &support,
                    &template,
                    r,
                    params,
                    margin,
                    progress,
                )?;
            }
            // Through a measured surface, the sub-pixel step is fitted to
            // scores read through the surface about the integer peak. A view
            // with no surface of a point whose reference has none keeps the
            // flat step.
            let on_surface = st.surface.is_some() || reference_on_surface;
            if let (Some(surface_template), Some((peak, search_margin)), true) =
                (&surface_template, st.peak, on_surface)
            {
                let frame_offset = st.frame_offset;
                let allowed = |col: i64, row: i64| {
                    col.abs() <= search_margin
                        && row.abs() <= search_margin
                        && window_reading(
                            [frame_offset[0] + col as f64, frame_offset[1] + row as f64],
                            margin,
                        )
                        .is_some()
                };
                let target = SurfaceView {
                    view,
                    regions: &mut st.regions,
                    patch_frame: &st.patch_frame,
                    surface: st.surface,
                    sampler: st.surface_sampler,
                };
                match surface_subpixel(
                    surface_template,
                    target,
                    peak,
                    allowed,
                    wpp_u,
                    wpp_v,
                    resolution,
                    progress,
                )? {
                    Some((off, score)) => {
                        st.off = off;
                        st.zncc = score;
                    }
                    // Its score cannot be read through the surface: the view
                    // is not placed, as a view no shift could be scored for
                    // is not on the flat square.
                    None => st.placed = false,
                }
            }
        }
    }

    let reference = anchor.map(|a| states[a].idx);
    // The template as a stored bitmap, which the agreement gates read each
    // placed view against blur-matched: the reference's render at its
    // keypoint, as a stored bitmap renders it. Only built where a gate is on.
    let gates_on = gate_is_on(params.min_absolute_zncc) || gate_is_on(params.min_relative_zncc);
    // A measured reference's bitmap is its tile through its surface, and each
    // view is read through its own, as the bench reads a measured track's
    // rows. With no surface both are the flat tiles.
    let bitmap = match anchor.filter(|_| gates_on) {
        Some(a) => {
            let st = &mut states[a];
            let keypoint = st.seed.unwrap_or(st.proj);
            Some(bitmap_from_tile(&render_observation_tile(
                patch,
                st.surface,
                &views[st.idx as usize],
                &mut st.regions,
                Some(keypoint),
                r,
                params.sampler,
                progress,
            )?))
        }
        None => None,
    };
    states.retain(|st| st.localizable);
    let clamped_at_reach: Vec<u32> = states
        .iter()
        .filter(|st| st.clamped_at_reach)
        .map(|st| st.idx)
        .collect();
    // The gates read the reference's bitmap and every kept view's tile under
    // one set of weights, so they read them as through the surface only
    // where each of those renders is.
    let gate_render = TileRender::all(
        states
            .iter()
            .map(|st| TileRender::through(st.surface.is_some())),
    );
    let mut out = finish(
        patch,
        views,
        states,
        reference,
        bitmap.as_deref(),
        gate_render,
        wpp_u,
        wpp_v,
        params,
        progress,
    )?;
    out.reference = reference.filter(|idx| out.views.contains(idx));
    out.clamped_at_reach = clamped_at_reach
        .into_iter()
        .filter(|idx| out.views.contains(idx))
        .collect();
    Ok(out)
}

/// Place `st`, a view of a point whose measured surface is not flat, by the
/// step through the surface alone, with no search on the flat square: the
/// start, the cell `(0, 0)` of its frame, and its eight neighbours are scored
/// through the surface ([`surface_scores`]) and the view is placed where
/// [`step_from_scores`] puts it, held at the step's reach where its answer
/// lies at or past it, which marks it clamped. The member self-similarity
/// gate reads the view's own core on the flat square at its start, as for
/// every view. Where the start's score cannot be read the view is not
/// placed.
#[allow(clippy::too_many_arguments)]
fn surface_step_alone<'r>(
    st: &mut AlignedView<'r, '_>,
    view: &ProjectedImage<'r>,
    template: &SurfaceTemplate,
    wpp_u: f64,
    wpp_v: f64,
    resolution: u32,
    params: &KeypointLocalizeParams,
    member_scratch: &mut Vec<f32>,
    progress: &Progress<'_>,
) -> Result<(), LocalizeError> {
    if params.member_self_similarity_gate_is_on() {
        prof::count(&prof::N_RENDER, 1);
        let core = prof::RENDER.time(|| {
            render_context(
                &st.patch_frame,
                view,
                &mut st.regions,
                0.0,
                0.0,
                wpp_u,
                wpp_v,
                resolution,
                resolution,
                st.sampler,
                progress,
            )
        })?;
        let radius =
            member_self_similarity_radius(&core, resolution as usize, 0, 0, member_scratch);
        if !params.admits_member_zncc_self_similarity_radius(radius) {
            prof::count(&prof::N_DROP_UNLOCALIZABLE, 1);
            st.localizable = false;
            return Ok(());
        }
    }
    let target = SurfaceView {
        view,
        regions: &mut st.regions,
        patch_frame: &st.patch_frame,
        surface: st.surface,
        sampler: st.surface_sampler,
    };
    let scores = surface_scores(
        template,
        target,
        [0, 0],
        |col: i64, row: i64| col.abs() <= 1 && row.abs() <= 1,
        wpp_u,
        wpp_v,
        resolution,
        progress,
    )?;
    if let Some(step) = scores.as_ref().and_then(step_from_scores) {
        if step.at_reach {
            prof::count(&prof::N_CLAMPED_AT_REACH, 1);
        }
        st.off = step.offset;
        st.zncc = step.score;
        st.peak = Some(([0, 0], 1));
        st.placed = true;
        st.clamped_at_reach = step.at_reach;
    }
    Ok(())
}

/// A search shift, in grid px, past which the localizer renders the view again
/// through the patch slid onto the keypoint it found and searches there.
///
/// A shift read as a sub-window of one render is the frame moved within its own
/// plane; the patch slid onto that keypoint sits on the same ray at another
/// depth. At the tile's corners the two part by at most 0.05 px at the 95th
/// percentile for shifts under 1 grid px, 0.28 px from 1 to 3 and 0.76 px from
/// 3 to 10, as measured on three ground truths with their keypoints as stored
/// and moved 3 to 25 px off the projections
/// (`specs/core/patch/patch-keypoint-localization.md`).
pub(super) const REANCHOR_MIN_SHIFT: f64 = 1.0;

/// The half-width, in grid px, of the search made again about a found keypoint.
pub(super) const REANCHOR_MARGIN: i64 = 2;

/// Render `st`'s view again through the patch slid onto the keypoint its
/// search found and search `±REANCHOR_MARGIN` about it, taking that frame and
/// shift where the search finds a peak that is still within `±margin` of the
/// view's start on both axes, the window the first search covered, so the
/// search never reaches past `±search`. One render and one small search per
/// view; the shift left is under `REANCHOR_MARGIN`, where the sub-window's
/// departure from the slid patch is at most the bounds [`REANCHOR_MIN_SHIFT`]
/// states for shifts under 3 grid px.
#[allow(clippy::too_many_arguments)]
fn reanchor(
    patch: &OrientedPatch,
    view: &ProjectedImage<'_>,
    st: &mut AlignedView<'_, '_>,
    wpp_u: f64,
    wpp_v: f64,
    resolution: u32,
    scratch: &mut SearchScratch,
    support: &Support,
    template: &Template,
    r: usize,
    params: &KeypointLocalizeParams,
    margin: i64,
    progress: &Progress<'_>,
) -> Result<(), LocalizeError> {
    let centre = shifted_center(&st.patch_frame, st.off[0], st.off[1], wpp_u, wpp_v);
    let Some((x, y)) = project(view, &centre, patch.w) else {
        return Ok(());
    };
    let (frame, followed) = seed_frame(patch, view, Some([x, y]));
    if !followed {
        return Ok(());
    }
    prof::count(&prof::N_RENDER, 1);
    let tile = prof::RENDER.time(|| {
        render_context(
            &frame,
            view,
            &mut st.regions,
            0.0,
            0.0,
            wpp_u,
            wpp_v,
            resolution,
            resolution + 2 * REANCHOR_MARGIN as u32,
            st.sampler,
            progress,
        )
    })?;
    let c0 = REANCHOR_MARGIN as usize;
    if let Some(sh) = search_tile(
        &tile,
        scratch,
        support,
        template,
        r,
        REANCHOR_MARGIN,
        c0,
        params.search_strategy,
    ) {
        if window_reading([st.off[0] + sh.dx, st.off[1] + sh.dy], margin).is_none() {
            return Ok(());
        }
        // The frame is now the one slid onto this keypoint, which stands as
        // the view's start: a zero shift from it is that keypoint.
        st.patch_frame = frame;
        st.seed = Some([x, y]);
        st.frame_offset = [
            st.frame_offset[0] + st.off[0],
            st.frame_offset[1] + st.off[1],
        ];
        st.off = [sh.dx, sh.dy];
        st.zncc = sh.peak;
        st.peak = Some(([sh.ix, sh.iy], REANCHOR_MARGIN));
    }
    Ok(())
}

/// The template the sub-pixel step through a measured surface reads, from the
/// reference `st` and its flat template's raw core `raw` (`channels` planar
/// over `flat`, the support of flat renders): where the reference has a
/// surface, its core rendered through it at its keypoint over the texels it
/// shows, each weighing `1` ([`PatchWindow::for_render`]); otherwise `raw`
/// over the whole round window `window`. `None` where its surface shows fewer
/// than [`MIN_MASK_PIXELS`] texels or the render leaves the photograph or the
/// surface.
#[allow(clippy::too_many_arguments)]
fn surface_template(
    st: &mut AlignedView<'_, '_>,
    views: &[ProjectedImage<'_>],
    flat: &Support,
    window: PatchWindow,
    raw: Vec<f32>,
    channels: usize,
    wpp_u: f64,
    wpp_v: f64,
    resolution: u32,
    progress: &Progress<'_>,
) -> Result<Option<SurfaceTemplate>, LocalizeError> {
    let Some(surface) = st.surface else {
        return Ok(Some(SurfaceTemplate {
            support: flat.subset(|_| true).0,
            raw,
            channels,
            window,
        }));
    };
    let r = resolution as usize;
    let shown = build_render_support(window, TileRender::ThroughSurface, resolution)
        .subset(|p| surface.shows_sample(p, r))
        .0;
    if shown.pixels.len() < MIN_MASK_PIXELS {
        return Ok(None);
    }
    let mut values = vec![0f32; channels * shown.pixels.len()];
    prof::count(&prof::N_RENDER, 1);
    let rendered = prof::RENDER.time(|| {
        render_core_on_surface(
            &st.patch_frame,
            Some(&surface.heights),
            &views[st.idx as usize],
            &mut st.regions,
            0.0,
            0.0,
            wpp_u,
            wpp_v,
            resolution,
            st.surface_sampler,
            &shown,
            channels,
            &mut values,
            progress,
        )
    })?;
    Ok(rendered.then_some(SurfaceTemplate {
        support: shown,
        raw: values,
        channels,
        window,
    }))
}

/// Search one context tile against the template over `±margin` around the
/// core at `(c0, c0)`: the integer peak, its sub-pixel shift in grid px and
/// the ZNCC at the integer peak, or `None` when no shift could be scored in
/// frame or no channel the template scores on is in the tile.
///
/// **Mixed channel counts.** [`localize_patch_keypoints`](super::localize_patch_keypoints)
/// refuses views whose photographs differ in channel count, so a tile here is
/// as wide as the template. The mask is truncated to the tile's own width all
/// the same, which could only remove trailing kept channels, as
/// `TrackReferences::search` does for a view narrower than its template.
#[allow(clippy::too_many_arguments)]
fn search_tile(
    tile: &ContextTile,
    scratch: &mut SearchScratch,
    support: &Support,
    template: &Template,
    r: usize,
    margin: i64,
    c0: usize,
    strategy: SearchStrategy,
) -> Option<ShiftResult> {
    let n = support.pixels.len();
    let mask = &template.mask[..template.mask.len().min(tile.channels)];
    let kept = mask.iter().filter(|&&k| k).count();
    if kept == 0 {
        return None;
    }
    scratch.tmpl.clear();
    scratch.tmpl.extend_from_slice(&template.values[..kept * n]);
    prof::count(&prof::N_SEARCH, 1);
    prof::SEARCH.time(|| match strategy {
        SearchStrategy::Exhaustive => {
            search_shift(tile, scratch, support, mask, kept, r, margin, c0, c0)
        }
        SearchStrategy::PlusDescent => {
            search_shift_plus_descent(tile, scratch, support, mask, kept, r, margin, c0, c0)
        }
    })
}

/// Whether an agreement gate's bar turns it on: finite and above `0`.
fn gate_is_on(bar: f64) -> bool {
    bar.is_finite() && bar > 0.0
}

/// Map the final offsets to keypoints and apply the gates that read them:
/// a view the search could not place is dropped, as is one whose keypoint
/// leaves the frame, sits more than `max_shift_px` from the projection, or
/// scores below the absolute or relative bar. The reference observation,
/// `anchor`, keeps the keypoint it was given and faces no gate.
///
/// The two agreement gates read each placed view's **blur-matched score**
/// against `bitmap`, the template as a stored bitmap: the view's tile rendered
/// at its final keypoint, through its surface where it has one
/// ([`render_observation_tile`]), and read by [`BitmapScorer`],
/// the bitmap blurred to the tile's sharpness where blur matching selects it,
/// as the bench reads a row against the stored bitmap. The alignment itself
/// read the unblurred template. `bitmap` is `None` where neither gate is on,
/// and then no view is scored this way. `render` is how the bitmap and the
/// tiles are rendered, which their weights follow
/// ([`PatchWindow::for_render`]). A read of a photograph that fails is
/// returned as its error.
#[allow(clippy::too_many_arguments)]
fn finish(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    states: Vec<AlignedView<'_, '_>>,
    anchor: Option<u32>,
    bitmap: Option<&[u8]>,
    render: TileRender,
    wpp_u: f64,
    wpp_v: f64,
    params: &KeypointLocalizeParams,
    progress: &Progress<'_>,
) -> Result<KeypointLocalization, PhotographReadError> {
    // Each view's keypoint, before any gate.
    let mut placed: Vec<(AlignedView<'_, '_>, Option<[f64; 2]>)> = states
        .into_iter()
        .map(|st| {
            let view = &views[st.idx as usize];
            let is_anchor = Some(st.idx) == anchor;
            let keypoint = if is_anchor || (st.placed && st.off == [0.0; 2] && st.start_is_seed) {
                // The reference's keypoint, and any view's that did not move
                // (there was nothing to align it to), is returned exactly as
                // it was given rather than through a round trip through its
                // frame.
                Some(st.seed.unwrap_or(st.proj))
            } else if st.placed {
                let center = shifted_center(&st.patch_frame, st.off[0], st.off[1], wpp_u, wpp_v);
                project(view, &center, patch.w).map(|(x, y)| [x, y])
            } else {
                None
            };
            (st, keypoint)
        })
        .collect();

    // The blur-matched score of every searched view at its keypoint.
    let resolution = params.resolution.max(2) as usize;
    let planes = bitmap.and_then(|b| bitmap_planes(b, resolution).ok());
    let mut scorer = planes
        .as_ref()
        .map(|p| BitmapScorer::for_render(p, params.window, render));
    let mut blur_matched: Vec<f64> = Vec::with_capacity(placed.len());
    for (st, kp) in &mut placed {
        if Some(st.idx) == anchor {
            blur_matched.push(1.0);
            continue;
        }
        blur_matched.push(match (scorer.as_mut(), kp) {
            (Some(scorer), Some(kp)) if st.zncc.is_finite() => {
                prof::count(&prof::N_RENDER, 1);
                let tile = prof::RENDER.time(|| {
                    render_observation_tile(
                        patch,
                        st.surface,
                        &views[st.idx as usize],
                        &mut st.regions,
                        Some(*kp),
                        resolution,
                        params.sampler,
                        &progress.silenced(),
                    )
                })?;
                scorer
                    .score_tile(&tile, None)
                    .expect("the tile is rendered at `resolution`, the bitmap's side")
                    .blur_matched_zncc
            }
            _ => f64::NAN,
        });
    }

    let mut others: Vec<f64> = placed
        .iter()
        .zip(&blur_matched)
        .filter(|((st, _), _)| Some(st.idx) != anchor)
        .map(|(_, &z)| z)
        .filter(|z| z.is_finite())
        .collect();
    let median = median_in_place(&mut others);
    let relative = params.min_relative_zncc;
    let bar = if gate_is_on(relative) && median.is_finite() {
        relative * median
    } else {
        f64::NEG_INFINITY
    };
    let mut out = KeypointLocalization::default();
    for ((st, keypoint), bz) in placed.into_iter().zip(blur_matched) {
        let is_anchor = Some(st.idx) == anchor;
        let Some(kp) = keypoint else {
            continue;
        };
        let shift = (kp[0] - st.proj[0]).hypot(kp[1] - st.proj[1]);
        if !is_anchor {
            if shift > params.max_shift_px {
                prof::count(&prof::N_DROP_SHIFT, 1);
                continue;
            }
            if below_absolute_floor(bz, params.min_absolute_zncc) {
                prof::count(&prof::N_DROP_ABS_ZNCC, 1);
                continue;
            }
            if bz.is_finite() && bz < bar {
                prof::count(&prof::N_DROP_REL_ZNCC, 1);
                continue;
            }
        }
        out.views.push(st.idx);
        out.keypoints.push(kp);
        out.offsets_px.push(shift);
        out.zncc.push(st.zncc);
        out.blur_matched_zncc.push(bz);
    }
    Ok(out)
}
