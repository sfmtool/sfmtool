// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Aligning one new view of a point to the point's reference render, without
//! moving its existing observations.
//!
//! Every kernel that places a view aligns it to the point's reference render,
//! and this is that alignment for a view the point does not have yet. The
//! template is the point's stored bitmap where the caller supplies one, else
//! the bitmap the point would store: its reference observation rendered at its
//! own keypoint, or, where it has none, the reference-view rule's pick from the
//! existing observations rendered at theirs. Where the rule finds no eligible
//! view there is no template. The new view is searched once against the template and
//! scored. Nothing about the existing observations moves. See
//! `specs/core/reconstruction/add-image-to-tracks.md`, which is the operation
//! built on it.
//!
//! The numbers it reports are all one kind of measurement: the search's plain
//! windowed ZNCC of a core rendered on the patch grid at a given keypoint,
//! against the template or another core. An existing observation's score and
//! the new view's are therefore comparable: each is one view's plain ZNCC
//! against the template. They are not the scores that judge: Add Image to
//! Tracks, the caller, reads the references' and the new view's scores against
//! the template blur-matched, as the bench reads a row against the stored
//! bitmap, and keeps only the pairwise ZNCCs from here for its pair rule.
//!
//! For a measured point, whose references are given their surfaces, every
//! render of a reference and of the new view at its keypoint goes through the
//! patch's surface, and a template texel with no colour (excluded, unseen by
//! the reference, or with alpha `0` in a stored bitmap) takes no part: the
//! search's integer peak is found on the new view's flat context tile against
//! the template over the texels it shows, with the round window, since the
//! tile is a render on the flat square, and the sub-pixel step about that
//! peak and every score are read through the surface, over the texels both
//! renders show, each weighing the same. A score that reads a render on the
//! flat square reads the round window
//! ([`PatchWindow::for_render`](crate::patch::normal_refine::PatchWindow::for_render)).
//! A new view has no keypoint of its own yet to refine, so it is searched on
//! the flat square even where the point's surface is measured. See `specs/core/reconstruction/add-image-to-tracks.md` §
//! "Through a measured patch surface".
//!
//! A stored bitmap's texels whose alpha is `0` carry no colour and take no
//! part for any point: on the flat square, a stored bitmap with such a texel
//! in the window is searched over its texels with colour, and the new view's
//! and each reference's ZNCC against it are read over those texels. See
//! `specs/core/reconstruction/add-image-to-tracks.md` § "What happens to one
//! point".

use std::borrow::BorrowMut;

use super::align::{Template, REANCHOR_MARGIN, REANCHOR_MIN_SHIFT};
use super::search::{
    search_shift, search_shift_plus_descent, window_reading, SearchScratch, ShiftResult,
};
use super::surface::{surface_subpixel, SurfaceTemplate, SurfaceView};
use super::{
    extract_core, member_self_similarity_radius, project, project_unclipped, render_context,
    resolve_reference, seed_frame, shifted_center, KeypointLocalizeParams, LocalizeError,
};
use crate::camera::sampler::ViewRegions;
use crate::camera::PhotographReadError;
use crate::patch::cloud::OrientedPatch;
use crate::patch::keypoint_subpixel::{render_core_on_surface, ReferenceTemplate};
use crate::patch::normal_refine::{
    build_render_support, build_support, window_weights, znormalize_into_kept, PatchWindow,
    ProjectedImage, Sampler, Support, TileRender, MIN_MASK_PIXELS,
};
use crate::patch::reference_view::ReferenceViewOptions;
use crate::patch::stored_bitmap::{colours_whole_support, texel_has_colour, BitmapSurface};
use crate::patch::{PatchInputError, PatchKernelError};
use crate::progress::Progress;

/// Below this windowed norm² a channel of one core is flat and contributes `0`
/// to a ZNCC rather than a normalised noise pattern. The value the localizer's
/// own z-normalisation drops a channel at.
const FLAT_NORM_SQ: f64 = 1e-6;

/// What the template of a [`TrackReferences`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateKind {
    /// The point's stored patch bitmap, as the caller supplied it.
    StoredBitmap,
    /// One reference, the point's reference observation, rendered at its own
    /// keypoint: the point's stored reference observation, or the
    /// reference-view rule's pick where it has none.
    ReferenceObservation,
}

/// Why [`TrackReferences::build`] settled no template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoTemplate {
    /// Fewer than two references render in frame, no channel is textured in
    /// all of them, or the reference observation's render is flat.
    TooFewReferences,
    /// The point has no reference observation and the reference-view rule
    /// finds no eligible view among the references (none passes the grazing
    /// pre-filter, none is eligible, or the photographs of those that pass it
    /// differ in channel count, so the rule cannot compare their renders).
    NoReferenceView,
}

/// A point's existing observations (its references), each rendered on the
/// patch grid at its own keypoint, and the template a new view is aligned to,
/// with each reference's plain ZNCC against it as the search reads it
/// ([`Self::zncc`]). A caller that judges reads its own scores against the
/// template; Add Image to Tracks reads them blur-matched.
///
/// Built by [`TrackReferences::build`]. The per-reference cores are kept so
/// that a new view can also be scored against each reference on its own.
pub struct TrackReferences {
    /// The image index of each reference that rendered in frame, in the order
    /// given (a reference whose core leaves its frame is left out).
    pub references: Vec<u32>,
    /// What the template is.
    pub template_kind: TemplateKind,
    /// The position in [`Self::references`] of the point's reference
    /// observation: the one whose render is the template under
    /// [`TemplateKind::ReferenceObservation`], or under
    /// [`TemplateKind::StoredBitmap`] the caller's reference observation where
    /// it rendered. `None` otherwise. A bar judging a new view leaves its
    /// score out, since it is the template or what the template was rendered
    /// from.
    pub reference: Option<usize>,
    /// Per reference, its plain ZNCC against the template at its own keypoint
    /// as the search reads it, parallel to [`Self::references`]. The reference
    /// observation reads exactly `1.0` where the template is its render. No
    /// bar of Add Image to Tracks reads it; it reads its own blur-matched
    /// scores. Where the references were read through their surfaces, or the
    /// template is a stored bitmap with a texel of the window that carries no
    /// colour, it is read over the texels both the reference and the template
    /// show.
    pub zncc: Vec<f64>,
    /// The pairwise ZNCC between references, row-major `n × n` with `1.0` on the
    /// diagonal; where the references were read through their surfaces, each
    /// over the texels both show (`NaN` where fewer than eight are).
    pub pair_zncc: Vec<f64>,
    resolution: u32,
    /// The support the references' cores and the template's core are laid
    /// out over: the whole square, each texel weighing `1`, where a reference
    /// was given a surface; the round window's otherwise.
    support: Support,
    /// The round window's weights at each of [`Self::support`]'s pixels,
    /// `0` where it gives none: what a score that reads a render on the flat
    /// square weights its samples with ([`TileRender::pair`]).
    flat_weights: Vec<f64>,
    /// The round window of renders on the flat square.
    window: PatchWindow,
    wpp: [f64; 2],
    /// Which of the references' original channels are textured in all of them.
    core_mask: Vec<bool>,
    /// The z-normalised reference cores over the kept channels, one per
    /// reference, each `kept · n` long with `√w` folded in.
    cores: Vec<Vec<f32>>,
    /// The template, never blurred, over the texels of the window it shows
    /// (the whole window, or, through a measured surface or for a stored
    /// bitmap with a texel of the window that carries no colour, the texels
    /// with colour), with the weights of its own render: the channels it
    /// keeps are those a score against it reads.
    template: Template,
    /// The template as the integer search reads it against a view's context
    /// tile, a render on the flat square: over the texels it shows, with the
    /// round window's weights. `None` where no channel carries texture there
    /// or it shows fewer than [`MIN_MASK_PIXELS`] of the window's texels.
    search_template: Option<(Template, Support)>,
    /// The `R×R` RGBA bitmap the template was read from, where it is a stored
    /// bitmap.
    bitmap: Option<Vec<u8>>,
    /// The reference observation's image index and keypoint, where the
    /// template is its render.
    anchor: Option<(u32, [f64; 2])>,
    /// Whether a reference was given a measured surface: the references are
    /// then read through their surfaces and the template over the texels it
    /// shows.
    on_surface: bool,
    /// Whether the template is read over the texels it shows rather than the
    /// whole window: the references were read through their surfaces, or the
    /// template is a stored bitmap with a texel of the window that carries no
    /// colour.
    template_masked: bool,
    /// The reference observation's surface, where the template is its render
    /// through it.
    anchor_surface: Option<BitmapSurface>,
    /// Per reference, its raw core with the texels its render shows, parallel
    /// to [`Self::references`]: what a score through a surface pairs a view
    /// with.
    shown_cores: Vec<ShownCore>,
    /// The template's raw core with the texels it shows.
    template_core: ShownCore,
}

/// One render's raw core over the window's support, `channels` planar
/// `[c · n + k]`, with the texels it shows: every texel on the flat square,
/// those its surface shows through one. A texel it does not show holds `0`
/// and is never read.
struct ShownCore {
    channels: usize,
    raw: Vec<f32>,
    /// Per sample of the `R×R` grid, row-major, whether the render shows it.
    shown: Vec<bool>,
    /// How the core was rendered, which the weights of a score of it follow.
    render: TileRender,
}

impl ShownCore {
    /// A render on the flat square that shows every texel of the window.
    fn whole(channels: usize, raw: Vec<f32>, resolution: usize) -> Self {
        Self {
            channels,
            raw,
            shown: vec![true; resolution * resolution],
            render: TileRender::FlatSquare,
        }
    }

    /// The texels shown, as a part of `support`, the support the raw core is
    /// laid out over, with the weights of a score of this render against one
    /// made as `other` ([`Support::paired_with`], `window` the round window of
    /// flat renders), and the raw core over them.
    fn paired_over_shown(
        &self,
        support: &Support,
        other: TileRender,
        window: PatchWindow,
        resolution: u32,
    ) -> (Support, Vec<f32>) {
        let (paired, paired_positions) =
            support.paired_with(self.render.pair(other), window, resolution);
        let (part, kept) = paired.subset(|p| self.shown[p]);
        let (n, m) = (support.pixels.len(), part.pixels.len());
        let mut raw = vec![0f32; self.channels * m];
        for c in 0..self.channels {
            for (k, &kept_k) in kept.iter().enumerate() {
                raw[c * m + k] = self.raw[c * n + paired_positions[kept_k]];
            }
        }
        (part, raw)
    }

    /// [`Self::paired_over_shown`] with the weights of this render's own.
    fn over_shown(
        &self,
        support: &Support,
        window: PatchWindow,
        resolution: u32,
    ) -> (Support, Vec<f32>) {
        self.paired_over_shown(support, self.render, window, resolution)
    }
}

/// One searched view: where its correlation peak put the keypoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewSearch {
    /// The point's projection into the view, source px. `NaN` where the
    /// search had no place to start, or started at a seed and the point does
    /// not project into the view's camera.
    pub projection: [f64; 2],
    /// The keypoint at the correlation peak (the integer peak plus the
    /// sub-pixel step of the 3×3 quadratic fit), source px. `None` when no shift of the window
    /// could be scored in frame, or the shifted centre does not project.
    pub keypoint: Option<[f64; 2]>,
    /// The ZNCC at the integer peak, against the template. `NaN` without a
    /// peak.
    pub peak_zncc: f64,
    /// Whether the peak sits on the edge of the searched window, where the true
    /// maximum may lie outside it: the final peak, after the search made again
    /// at a found keypoint, placed in the window the first search covered.
    pub at_edge: bool,
    /// Whether the window's highest peak was on its edge and the keypoint is
    /// instead the local maximum an ascent from the start reached (see
    /// [`TrackReferences::search`]'s `ascend_on_edge`).
    pub ascended: bool,
    /// The ZNCC self-similarity radius of the view's own core at the search's
    /// start, in patch-grid px: the number the member gate
    /// ([`KeypointLocalizeParams::max_member_zncc_self_similarity_radius`])
    /// judges. `NaN` when the point does not project into the view.
    pub zncc_self_similarity_radius: f64,
}

/// One view scored at a given keypoint.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewScore {
    /// Plain ZNCC against the template.
    pub zncc: f64,
    /// ZNCC against each reference on its own, parallel to
    /// [`TrackReferences::references`].
    pub pair_zncc: Vec<f64>,
}

impl TrackReferences {
    /// Render each of `references` at its keypoint and settle the template.
    ///
    /// `views` is indexed by image index. Each entry of `references` is an
    /// image with what reads its photograph (a [`ViewRegions`] or a mutable
    /// reference to one), and `keypoints` is parallel to it, in source px.
    /// `reference` is the position in `references` of the point's stored
    /// reference observation, `None` where it has none.
    /// `bitmap` is the point's stored `R×R` RGBA bitmap on the grid of
    /// `params.resolution`, row-major as a `.sfmr` stores it; where it is given
    /// and textured it is the template. Otherwise the template is the bitmap
    /// the point would store ([`TemplateKind`]): the reference observation's
    /// render at its keypoint where it rendered, else the reference-view rule's
    /// pick from the references' renders at their keypoints. Of `params`,
    /// `resolution`, `window`, `sampler` and `min_grazing_cos` are read.
    ///
    /// `surface` gives, for the reference at a position in `references`, the
    /// point's measured surface as that observation sees it
    /// ([`BitmapSurface::of_observation`]), or `None` for the flat square.
    /// Where it gives one for any reference, each reference with a surface is
    /// rendered through it over the texels it shows, and one whose render
    /// through it leaves the photograph or the surface, or shows fewer than
    /// eight texels, is left out, as one whose core leaves the frame; the
    /// template is then read over the texels it shows: a stored bitmap's
    /// texels whose alpha is above `0`, or the texels the reference
    /// observation's render through its surface shows. The pairwise ZNCCs and
    /// each reference's ZNCC against the template are read over the texels
    /// both renders show. Where it gives none, everything is read on the flat
    /// square over the whole window, but for a stored bitmap template with a
    /// texel of the window whose alpha is `0`: it is read over its texels with
    /// colour, and each reference's ZNCC against it over those texels. The
    /// reference-view rule's pick ranks the flat tiles either way.
    ///
    /// # Errors
    ///
    /// [`PatchKernelError::Photograph`] with the error of a read of a
    /// reference's photograph that failed; before reading anything,
    /// [`PatchKernelError::Input`] when `keypoints` is not parallel to
    /// `references` or a reference's image is past `views`. Otherwise `Ok` of
    /// the template's refusal where none was settled:
    /// [`NoTemplate::TooFewReferences`] when fewer than two references render
    /// in frame, no channel is textured in all of them, or the reference
    /// observation's render is flat; [`NoTemplate::NoReferenceView`] when there
    /// is no stored bitmap or reference observation to use and the rule finds
    /// no eligible view, as where the photographs of the references that pass
    /// its grazing pre-filter differ in channel count.
    #[allow(clippy::too_many_arguments)]
    pub fn build<'r, 's>(
        patch: &OrientedPatch,
        views: &[ProjectedImage<'_>],
        references: &mut [(u32, impl BorrowMut<ViewRegions<'r>>)],
        keypoints: &[[f64; 2]],
        reference: Option<usize>,
        bitmap: Option<&[u8]>,
        surface: impl Fn(usize) -> Option<&'s BitmapSurface>,
        params: &KeypointLocalizeParams,
        progress: &Progress<'_>,
    ) -> Result<Result<Self, NoTemplate>, PatchKernelError> {
        PatchInputError::check_length(
            keypoints.len(),
            references.len(),
            || "keypoints".into(),
            || "references".into(),
        )?;
        PatchInputError::check_views(references.iter().map(|(v, _)| *v), views.len(), || {
            "references".into()
        })?;
        let resolution = params.resolution.max(2);
        let r = resolution as usize;
        let wpp = [
            2.0 * patch.half_extent[0] / resolution as f64,
            2.0 * patch.half_extent[1] / resolution as f64,
        ];
        // The window follows the render. The references' renders on the flat
        // square are read over `flat`, the round window. Where a reference is
        // given a surface, the cores are laid out over the whole square, a
        // score of two renders through the surface weights each texel `1`,
        // and a score that reads a flat render weights them by
        // `flat_weights`, the round window.
        let on_surface = (0..references.len()).any(|k| surface(k).is_some());
        let flat = build_support(params.window, resolution);
        let nf = flat.pixels.len();
        let support = if on_surface {
            build_render_support(params.window, TileRender::ThroughSurface, resolution)
        } else {
            build_support(params.window, resolution)
        };
        let round = window_weights(params.window, resolution);
        let flat_weights: Vec<f64> = support.pixels.iter().map(|&p| round[p]).collect();

        let mut kept_refs = Vec::with_capacity(references.len());
        // The position in `references` of each kept reference.
        let mut kept_slots = Vec::with_capacity(references.len());
        let mut kept_keypoints = Vec::with_capacity(references.len());
        let mut given = None;
        let mut raws: Vec<(usize, Vec<f32>)> = Vec::with_capacity(references.len());
        let mut shown_cores: Vec<ShownCore> = Vec::with_capacity(references.len());
        for (k, ((image, regions), &kp)) in references.iter_mut().zip(keypoints).enumerate() {
            let image = *image;
            let view = &views[image as usize];
            let (patch_frame, followed) = seed_frame(patch, view, Some(kp));
            if !followed {
                continue;
            }
            let tile = match render_context(
                &patch_frame,
                view,
                regions.borrow_mut(),
                0.0,
                0.0,
                wpp[0],
                wpp[1],
                resolution,
                resolution,
                params.sampler.for_observation(
                    patch,
                    view.camera,
                    view.cam_from_world,
                    Some(kp),
                    resolution,
                ),
                &progress.silenced(),
            ) {
                Ok(tile) => tile,
                Err(LocalizeError::Photograph(e)) => return Err(e.into()),
                Err(LocalizeError::Cancelled) => return Err(PhotographReadError::Cancelled.into()),
                Err(LocalizeError::Input(e)) => {
                    unreachable!("a context render takes no index or list to refuse: {e}")
                }
                // A tile too large to allocate leaves the reference out.
                Err(LocalizeError::OutOfMemory { .. }) => continue,
            };
            let mut raw = vec![0f32; tile.channels * nf];
            if extract_core(&tile, &flat, r, 0, 0, &mut raw) {
                // Through a measured surface, the reference's core is its
                // render through its surface over the texels it shows. A
                // reference with none, among references that have one, is
                // its render on the flat square over the whole square.
                let view_surface = surface(k);
                let shown_core = if on_surface {
                    let sampler = params.sampler.for_observation_on_surface(
                        patch,
                        view_surface.map(|s| &s.heights),
                        view.camera,
                        view.cam_from_world,
                        Some(kp),
                        resolution,
                    );
                    match render_shown(
                        &patch_frame,
                        view_surface,
                        view,
                        regions.borrow_mut(),
                        wpp,
                        resolution,
                        sampler,
                        &support,
                        progress,
                    )? {
                        Some(core) => core,
                        None => continue,
                    }
                } else {
                    ShownCore::whole(tile.channels, raw.clone(), r)
                };
                if reference == Some(k) {
                    given = Some(kept_refs.len());
                }
                kept_refs.push(image);
                kept_slots.push(k);
                kept_keypoints.push(kp);
                raws.push((tile.channels, raw));
                shown_cores.push(shown_core);
            }
        }
        if raws.len() < 2 {
            return Ok(Err(NoTemplate::TooFewReferences));
        }
        // The renders on the flat square, z-normalized with the round window:
        // the channels textured in all of them, and the cores the flat path
        // scores.
        let channels = raws.iter().map(|(c, _)| *c).min().unwrap();
        let mut stack = vec![0f32; raws.len() * channels * nf];
        for (v, (_, raw)) in raws.iter().enumerate() {
            stack[v * channels * nf..][..channels * nf].copy_from_slice(&raw[..channels * nf]);
        }
        let mut xs = Vec::new();
        let Some((kept, core_mask)) = znormalize_into_kept(
            &stack,
            raws.len(),
            channels,
            nf,
            &flat.weights,
            flat.total_weight,
            &flat.sqrt_weights,
            &mut xs,
        ) else {
            return Ok(Err(NoTemplate::TooFewReferences));
        };
        let views_n = raws.len();
        let cn = kept * nf;
        let cores: Vec<Vec<f32>> = (0..views_n).map(|v| xs[v * cn..][..cn].to_vec()).collect();

        // Whether a stored bitmap template is read over the texels it shows
        // rather than the whole window: where the references are read through
        // their surfaces, or a texel of the window carries no colour.
        let reads_bitmap_shown = |b: &[u8]| on_surface || !colours_whole_support(b, &support);
        // The template: the stored bitmap, else the bitmap the point would
        // store, rendered from the references at their keypoints. Through a
        // measured surface, over the texels it shows. A stored bitmap shows
        // its texels with colour, and is read over them alone wherever a
        // texel of the window carries none.
        let stored = bitmap.and_then(|b| {
            if b.len() != r * r * 4 {
                return None;
            }
            let shown: Vec<bool> = (0..r * r).map(|p| texel_has_colour(b, p)).collect();
            let raw = (0..3)
                .flat_map(|c| {
                    let shown = &shown;
                    support.pixels.iter().map(move |&p| {
                        if shown[p] {
                            f32::from(b[p * 4 + c])
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            // A measured point's stored bitmap is its reference's render
            // through its surface.
            let core = ShownCore {
                channels: 3,
                raw,
                shown,
                render: TileRender::through(on_surface),
            };
            let template = if reads_bitmap_shown(b) {
                let (part, raw) = core.over_shown(&support, params.window, resolution);
                if part.pixels.len() < MIN_MASK_PIXELS {
                    return None;
                }
                Template::from_raw(&raw, 3, &part)?
            } else {
                Template::from_bitmap(b, 4, r, &support)?
            };
            Some((template, b.to_vec(), core))
        });
        let (template, template_kind, reference, bitmap, template_core) = match stored {
            Some((template, b, core)) => {
                (template, TemplateKind::StoredBitmap, given, Some(b), core)
            }
            None => {
                let seeds: Vec<Option<[f64; 2]>> =
                    kept_keypoints.iter().copied().map(Some).collect();
                let mut kept: Vec<(u32, &mut ViewRegions<'r>)> = references
                    .iter_mut()
                    .enumerate()
                    .filter(|(k, _)| kept_slots.binary_search(k).is_ok())
                    .map(|(_, (v, r))| (*v, r.borrow_mut()))
                    .collect();
                let Some(a) = resolve_reference(
                    patch,
                    views,
                    &mut kept,
                    &seeds,
                    |k| surface(kept_slots[k]),
                    given,
                    params.min_grazing_cos,
                    resolution,
                    params.sampler,
                    &ReferenceViewOptions::default(),
                    &progress.silenced(),
                )?
                else {
                    return Ok(Err(NoTemplate::NoReferenceView));
                };
                let core = &shown_cores[a];
                let template = if on_surface {
                    let (part, raw) = core.over_shown(&support, params.window, resolution);
                    Template::from_raw(&raw, core.channels, &part)
                } else {
                    let (ch, raw) = &raws[a];
                    Template::from_raw(raw, *ch, &support)
                };
                let Some(template) = template else {
                    return Ok(Err(NoTemplate::TooFewReferences));
                };
                let core = ShownCore {
                    channels: core.channels,
                    raw: core.raw.clone(),
                    shown: core.shown.clone(),
                    render: core.render,
                };
                (
                    template,
                    TemplateKind::ReferenceObservation,
                    Some(a),
                    None,
                    core,
                )
            }
        };
        let rendered_from =
            |v: usize| template_kind == TemplateKind::ReferenceObservation && reference == Some(v);
        let template_masked = on_surface || bitmap.as_deref().is_some_and(reads_bitmap_shown);

        // The integer search reads a view's context tile, a render on the
        // flat square, so it reads the template with the round window.
        let search_template = {
            let (part, raw) = template_core.paired_over_shown(
                &support,
                TileRender::FlatSquare,
                params.window,
                resolution,
            );
            (part.pixels.len() >= MIN_MASK_PIXELS)
                .then(|| Template::from_raw(&raw, template_core.channels, &part))
                .flatten()
                .map(|template| (template, part))
        };

        let zncc = (0..views_n)
            .map(|v| {
                if rendered_from(v) {
                    1.0
                } else if template_masked {
                    shared_zncc(
                        &template_core,
                        &shown_cores[v],
                        &template.mask,
                        &support,
                        &flat_weights,
                    )
                } else {
                    let (ch, raw) = &raws[v];
                    let core = znorm_masked(raw, *ch, &template.mask, &support);
                    masked_zncc(&core, &template.values, nf)
                }
            })
            .collect();
        let mut pair_zncc = vec![1.0; views_n * views_n];
        for a in 0..views_n {
            for b in (a + 1)..views_n {
                let z = if on_surface {
                    shared_zncc(
                        &shown_cores[a],
                        &shown_cores[b],
                        &core_mask,
                        &support,
                        &flat_weights,
                    )
                } else {
                    dot(&cores[a], &cores[b]) / kept as f64
                };
                pair_zncc[a * views_n + b] = z;
                pair_zncc[b * views_n + a] = z;
            }
        }
        let anchor = reference
            .filter(|&a| rendered_from(a))
            .map(|a| (kept_refs[a], kept_keypoints[a]));
        let anchor_surface = reference
            .filter(|&a| rendered_from(a))
            .and_then(|a| surface(kept_slots[a]).cloned());
        Ok(Ok(Self {
            references: kept_refs,
            template_kind,
            reference,
            zncc,
            pair_zncc,
            resolution,
            support,
            flat_weights,
            window: params.window,
            wpp,
            core_mask,
            cores,
            template,
            search_template,
            bitmap,
            anchor,
            on_surface,
            template_masked,
            anchor_surface,
            shown_cores,
            template_core,
        }))
    }

    /// The template as the sub-pixel refiner
    /// ([`refine_view_against_reference`](crate::patch::keypoint_subpixel::refine_view_against_reference))
    /// takes it: the bitmap the template was read from, read over its texels
    /// with colour where the references were read through their surfaces, or
    /// the reference observation at its keypoint, with the surface its render
    /// follows.
    pub fn refine_template(&self) -> ReferenceTemplate<'_> {
        match (&self.bitmap, self.anchor) {
            (Some(bitmap), _) => ReferenceTemplate::Bitmap {
                bitmap,
                through_surface: self.on_surface,
            },
            (None, Some((image, keypoint))) => ReferenceTemplate::Observation {
                image,
                keypoint,
                surface: self.anchor_surface.as_ref(),
            },
            (None, None) => unreachable!("a template is a bitmap or an observation's render"),
        }
    }

    /// The number of references.
    pub fn len(&self) -> usize {
        self.references.len()
    }

    /// Whether there are no references (never true of a built value).
    pub fn is_empty(&self) -> bool {
        self.references.is_empty()
    }

    /// Whether a view whose renders follow `surface` is read through the
    /// surface: it has one, or the references were read through theirs.
    fn reads_surface(&self, surface: Option<&BitmapSurface>) -> bool {
        self.on_surface || surface.is_some()
    }

    /// Search `view` once for the shift that best matches the template, over
    /// `±params.search` patch-grid px around `seed` (source px; `None` starts
    /// at the point's projection).
    ///
    /// The view's context tile is rendered once centred on the start, its own
    /// core's ZNCC self-similarity radius is read there, and every shift of the
    /// window is correlated with the template. It is run exhaustively because
    /// it is one view per point. No gate is applied; the caller reads
    /// [`ViewSearch::zncc_self_similarity_radius`], [`ViewSearch::at_edge`] and
    /// the peak and decides. `Ok` with no keypoint when there is no place to
    /// start: no `seed`, or one the slide refuses, and a point that does not
    /// project into the view's frame.
    ///
    /// With `ascend_on_edge`, a window whose highest peak sits on its edge is
    /// searched again by the "+"-descent from the start, which stops at the
    /// local maximum nearest the start. Where that maximum is inside the window
    /// it is the answer (and [`ViewSearch::ascended`] says so): a repeated
    /// texture can put a stronger correlation a pattern period away, and the
    /// start (the projection) is the evidence for which period is meant.
    ///
    /// `surface` is the point's measured surface as the view sees it
    /// ([`BitmapSurface::of_new_observation`] for a view the point does not
    /// have), or `None` for the flat square. The integer search reads the flat
    /// context tile either way, against the template over the texels it shows
    /// with the round window.
    /// Where the view has a surface, or the references were read through
    /// theirs, the sub-pixel step about the integer peak is the localizer's
    /// through the surface: the peak and its eight neighbours rendered through
    /// the view's surface carried by its frame slid to each, scored over the
    /// texels both it and the template show, and the vertex of the quadratic
    /// through those scores; [`ViewSearch::peak_zncc`] is the score at the
    /// peak there. A peak that cannot be scored through the surface leaves no
    /// keypoint. Otherwise the step is the flat search's own quadratic.
    ///
    /// `regions` reads `view`'s photograph; a read that fails is
    /// [`LocalizeError::Photograph`].
    #[allow(clippy::too_many_arguments)]
    pub fn search<'r>(
        &self,
        patch: &OrientedPatch,
        view: &ProjectedImage<'r>,
        regions: &mut ViewRegions<'r>,
        surface: Option<&BitmapSurface>,
        seed: Option<[f64; 2]>,
        ascend_on_edge: bool,
        params: &KeypointLocalizeParams,
        progress: &Progress<'_>,
    ) -> Result<ViewSearch, LocalizeError> {
        let mut out = ViewSearch {
            projection: [f64::NAN; 2],
            keypoint: None,
            peak_zncc: f64::NAN,
            at_edge: false,
            ascended: false,
            zncc_self_similarity_radius: f64::NAN,
        };
        let (patch_frame, followed) = seed_frame(patch, view, seed);
        // The search needs a start: the seed, or a projection in the frame.
        let started_at_seed = seed.is_some() && followed;
        if !started_at_seed && project(view, &patch.center, patch.w).is_none() {
            return Ok(out);
        }
        if let Some((x, y)) = project_unclipped(view, &patch.center, patch.w) {
            out.projection = [x, y];
        }
        let r = self.resolution as usize;
        let margin = params.search.ceil().max(1.0) as i64;
        let tile = render_context(
            &patch_frame,
            view,
            regions,
            0.0,
            0.0,
            self.wpp[0],
            self.wpp[1],
            self.resolution,
            self.resolution + 2 * margin as u32,
            params.sampler.for_observation(
                patch,
                view.camera,
                view.cam_from_world,
                seed,
                self.resolution,
            ),
            &progress.silenced(),
        )?;
        let c0 = margin as usize;
        out.zncc_self_similarity_radius =
            member_self_similarity_radius(&tile, r, c0, c0, &mut Vec::new());

        let Some((template, support)) = &self.search_template else {
            return Ok(out);
        };
        let mask = &template.mask[..template.mask.len().min(tile.channels)];
        let kept = mask.iter().filter(|&&k| k).count();
        if kept == 0 {
            return Ok(out);
        }
        let mut scratch = SearchScratch::default();
        scratch.try_reserve_grids((2 * margin + 1) as usize)?;
        scratch.tmpl.clear();
        scratch
            .tmpl
            .extend_from_slice(&template.values[..kept * support.pixels.len()]);
        let Some(mut sh) =
            search_shift(&tile, &mut scratch, support, mask, kept, r, margin, c0, c0)
        else {
            return Ok(out);
        };
        if ascend_on_edge && sh.on_edge(margin) {
            if let Some(local) = search_shift_plus_descent(
                &tile,
                &mut scratch,
                support,
                mask,
                kept,
                r,
                margin,
                c0,
                c0,
            ) {
                if !local.on_edge(margin) {
                    sh = local;
                    out.ascended = true;
                }
            }
        }
        out.peak_zncc = sh.peak;
        out.at_edge = sh.on_edge(margin);
        let center = shifted_center(&patch_frame, sh.dx, sh.dy, self.wpp[0], self.wpp[1]);
        out.keypoint = project(view, &center, patch.w).map(|(x, y)| [x, y]);
        // The search that placed the peak: the frame its shifts are read on,
        // its integer peak, that frame's offset from the start in grid px and
        // the search's `±margin`.
        let mut placed = (patch_frame.clone(), sh, [0.0; 2], margin);
        // As the localizer does: past `REANCHOR_MIN_SHIFT` the shift was read
        // as a sub-window of a render about the seed, so the view is rendered
        // again through the patch slid onto the keypoint found and searched
        // within `REANCHOR_MARGIN` of it. The second peak is taken where
        // `second_search_reading` takes it, and `at_edge` is its reading.
        if let Some(found) = out
            .keypoint
            .filter(|_| sh.dx.hypot(sh.dy) > REANCHOR_MIN_SHIFT)
        {
            let (frame, followed) = seed_frame(patch, view, Some(found));
            if followed {
                let tile = render_context(
                    &frame,
                    view,
                    regions,
                    0.0,
                    0.0,
                    self.wpp[0],
                    self.wpp[1],
                    self.resolution,
                    self.resolution + 2 * REANCHOR_MARGIN as u32,
                    params.sampler.for_observation(
                        patch,
                        view.camera,
                        view.cam_from_world,
                        Some(found),
                        self.resolution,
                    ),
                    &progress.silenced(),
                )?;
                let c = REANCHOR_MARGIN as usize;
                if let Some(again) = search_shift(
                    &tile,
                    &mut scratch,
                    support,
                    mask,
                    kept,
                    r,
                    REANCHOR_MARGIN,
                    c,
                    c,
                ) {
                    if let Some(at_edge) = second_search_reading(&sh, &again, margin, out.ascended)
                    {
                        out.peak_zncc = again.peak;
                        out.at_edge = at_edge;
                        let center =
                            shifted_center(&frame, again.dx, again.dy, self.wpp[0], self.wpp[1]);
                        out.keypoint = project(view, &center, patch.w).map(|(x, y)| [x, y]);
                        placed = (frame, again, [sh.dx, sh.dy], REANCHOR_MARGIN);
                    }
                }
            }
        }
        if out.keypoint.is_some() && self.reads_surface(surface) {
            // Through the surface, the quadratic is fitted to scores read
            // through it about the integer peak, within the search that placed
            // it and the first search's window.
            let (frame, peak, frame_offset, peak_margin) = placed;
            let allowed = |col: i64, row: i64| {
                col.abs() <= peak_margin
                    && row.abs() <= peak_margin
                    && window_reading(
                        [frame_offset[0] + col as f64, frame_offset[1] + row as f64],
                        margin,
                    )
                    .is_some()
            };
            let target = SurfaceView {
                view,
                regions,
                patch_frame: &frame,
                surface,
                sampler: params.sampler.for_observation_on_surface(
                    patch,
                    surface.map(|s| &s.heights),
                    view.camera,
                    view.cam_from_world,
                    seed,
                    self.resolution,
                ),
            };
            let template = self.surface_template();
            match surface_subpixel(
                &template,
                target,
                [peak.ix, peak.iy],
                allowed,
                self.wpp[0],
                self.wpp[1],
                self.resolution,
                progress,
            )? {
                Some((off, score)) => {
                    out.peak_zncc = score;
                    let center = shifted_center(&frame, off[0], off[1], self.wpp[0], self.wpp[1]);
                    out.keypoint = project(view, &center, patch.w).map(|(x, y)| [x, y]);
                }
                None => {
                    out.peak_zncc = f64::NAN;
                    out.keypoint = None;
                }
            }
        }
        Ok(out)
    }

    /// The template as the localizer's sub-pixel step through a surface reads
    /// it: its raw core over the texels it shows, with the weights of its own
    /// render.
    fn surface_template(&self) -> SurfaceTemplate {
        let (support, raw) =
            self.template_core
                .over_shown(&self.support, self.window, self.resolution);
        SurfaceTemplate {
            support,
            raw,
            channels: self.template_core.channels,
            window: self.window,
        }
    }

    /// Score `view` at `keypoint` (source px): render its core there and take
    /// its plain ZNCC against the template and against each reference.
    ///
    /// The same measurement [`Self::build`] took of each reference, so the
    /// numbers are comparable with [`Self::zncc`] and [`Self::pair_zncc`].
    /// `surface` is the view's, as [`Self::search`] takes it: where the view
    /// has one, or the references were read through theirs, the core is
    /// rendered through it over the texels it shows, and each ZNCC is read
    /// over the texels both renders show (`NaN` where fewer than eight are).
    /// On the flat square, the ZNCC against a stored bitmap template with a
    /// texel of the window that carries no colour is read over its texels
    /// with colour.
    /// `Ok(None)` when the slide refuses the keypoint (`seed_frame`), the core
    /// leaves the frame (or the surface) or its tile is too large to allocate.
    ///
    /// # Errors
    ///
    /// The [`PhotographReadError`] of a read of `view`'s photograph, through
    /// `regions`, that failed.
    #[allow(clippy::too_many_arguments)]
    pub fn score(
        &self,
        patch: &OrientedPatch,
        view: &ProjectedImage<'_>,
        regions: &mut ViewRegions<'_>,
        surface: Option<&BitmapSurface>,
        keypoint: [f64; 2],
        params: &KeypointLocalizeParams,
        progress: &Progress<'_>,
    ) -> Result<Option<ViewScore>, PhotographReadError> {
        let r = self.resolution as usize;
        let n = self.support.pixels.len();
        let (patch_frame, followed) = seed_frame(patch, view, Some(keypoint));
        if !followed {
            return Ok(None);
        }
        if self.reads_surface(surface) {
            let sampler = params.sampler.for_observation_on_surface(
                patch,
                surface.map(|s| &s.heights),
                view.camera,
                view.cam_from_world,
                Some(keypoint),
                self.resolution,
            );
            let Some(core) = render_shown(
                &patch_frame,
                surface,
                view,
                regions,
                self.wpp,
                self.resolution,
                sampler,
                &self.support,
                progress,
            )?
            else {
                return Ok(None);
            };
            let zncc = shared_zncc(
                &self.template_core,
                &core,
                &self.template.mask,
                &self.support,
                &self.flat_weights,
            );
            let pair_zncc = self
                .shown_cores
                .iter()
                .map(|reference| {
                    shared_zncc(
                        reference,
                        &core,
                        &self.core_mask,
                        &self.support,
                        &self.flat_weights,
                    )
                })
                .collect();
            return Ok(Some(ViewScore { zncc, pair_zncc }));
        }
        let tile = match render_context(
            &patch_frame,
            view,
            regions,
            0.0,
            0.0,
            self.wpp[0],
            self.wpp[1],
            self.resolution,
            self.resolution,
            params.sampler.for_observation(
                patch,
                view.camera,
                view.cam_from_world,
                Some(keypoint),
                self.resolution,
            ),
            &progress.silenced(),
        ) {
            Ok(tile) => tile,
            Err(LocalizeError::Photograph(e)) => return Err(e),
            Err(LocalizeError::Cancelled) => return Err(PhotographReadError::Cancelled),
            Err(LocalizeError::Input(e)) => {
                unreachable!("a context render takes no index or list to refuse: {e}")
            }
            // A tile too large to allocate scores nothing.
            Err(LocalizeError::OutOfMemory { .. }) => return Ok(None),
        };
        let mut raw = vec![0f32; tile.channels * n];
        if !extract_core(&tile, &self.support, r, 0, 0, &mut raw) {
            return Ok(None);
        }
        let against_cores = znorm_masked(&raw, tile.channels, &self.core_mask, &self.support);
        let pair_zncc = self
            .cores
            .iter()
            .map(|core| masked_zncc(&against_cores, core, n))
            .collect();
        let zncc = if self.template_masked {
            let core = ShownCore::whole(tile.channels, raw, r);
            shared_zncc(
                &self.template_core,
                &core,
                &self.template.mask,
                &self.support,
                &self.flat_weights,
            )
        } else {
            let against_template =
                znorm_masked(&raw, tile.channels, &self.template.mask, &self.support);
            masked_zncc(&against_template, &self.template.values, n)
        };
        Ok(Some(ViewScore { zncc, pair_zncc }))
    }
}

/// The raw core of `patch_frame` in `view` over `support`, rendered directly
/// through `surface` over the texels it shows (every texel where it is
/// `None`), with what it shows. `Ok(None)` where it shows fewer than
/// [`MIN_MASK_PIXELS`] texels or its render leaves the photograph or the
/// surface.
#[allow(clippy::too_many_arguments)]
fn render_shown(
    patch_frame: &OrientedPatch,
    surface: Option<&BitmapSurface>,
    view: &ProjectedImage<'_>,
    regions: &mut ViewRegions<'_>,
    wpp: [f64; 2],
    resolution: u32,
    sampler: Sampler,
    support: &Support,
    progress: &Progress<'_>,
) -> Result<Option<ShownCore>, PhotographReadError> {
    let r = resolution as usize;
    let shown: Vec<bool> = (0..r * r)
        .map(|p| surface.is_none_or(|s| s.shows_sample(p, r)))
        .collect();
    let (part, positions) = support.subset(|p| shown[p]);
    let m = part.pixels.len();
    if m < MIN_MASK_PIXELS {
        return Ok(None);
    }
    let channels = view.source.channels() as usize;
    let mut values = vec![0f32; channels * m];
    if !render_core_on_surface(
        patch_frame,
        surface.map(|s| &s.heights),
        view,
        regions,
        0.0,
        0.0,
        wpp[0],
        wpp[1],
        resolution,
        sampler,
        &part,
        channels,
        &mut values,
        &progress.silenced(),
    )? {
        return Ok(None);
    }
    let n = support.pixels.len();
    let mut raw = vec![0f32; channels * n];
    for c in 0..channels {
        for (k, &q) in positions.iter().enumerate() {
            raw[c * n + q] = values[c * m + k];
        }
    }
    Ok(Some(ShownCore {
        channels,
        raw,
        shown,
        render: TileRender::through(surface.is_some()),
    }))
}

/// The channel-averaged windowed ZNCC of two renders over the texels both
/// show, each channel `mask` keeps z-normalized over those texels alone. A
/// channel either render lacks is skipped; one flat in either counts `0`, as
/// on the flat square. `NaN` where fewer than [`MIN_MASK_PIXELS`] texels are
/// shown by both, or no channel is compared.
///
/// The weights follow the two renders ([`TileRender::pair`]): `support`'s
/// own where both renders and `support` are through the surface, and
/// otherwise `flat_weights`, the round window's at each of `support`'s
/// pixels, the texels it gives no weight taking no part.
fn shared_zncc(
    a: &ShownCore,
    b: &ShownCore,
    mask: &[bool],
    support: &Support,
    flat_weights: &[f64],
) -> f64 {
    let n = support.pixels.len();
    let weights = match support.render.pair(a.render).pair(b.render) {
        TileRender::ThroughSurface => &support.weights,
        TileRender::FlatSquare => flat_weights,
    };
    let shared: Vec<usize> = (0..n)
        .filter(|&k| a.shown[support.pixels[k]] && b.shown[support.pixels[k]] && weights[k] > 0.0)
        .collect();
    if shared.len() < MIN_MASK_PIXELS {
        return f64::NAN;
    }
    let total: f64 = shared.iter().map(|&k| weights[k]).sum();
    let moments = |raw: &[f32]| {
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for &k in &shared {
            let (w, x) = (weights[k], f64::from(raw[k]));
            s1 += w * x;
            s2 += w * x * x;
        }
        let mean = s1 / total;
        (mean, s2 - s1 * mean)
    };
    let (mut sum, mut count) = (0.0, 0usize);
    for (c, &keep) in mask.iter().enumerate() {
        if !keep || c >= a.channels || c >= b.channels {
            continue;
        }
        count += 1;
        let (ra, rb) = (&a.raw[c * n..][..n], &b.raw[c * n..][..n]);
        let ((ma, na), (mb, nb)) = (moments(ra), moments(rb));
        if na < FLAT_NORM_SQ || nb < FLAT_NORM_SQ {
            continue;
        }
        let cross: f64 = shared
            .iter()
            .map(|&k| weights[k] * (f64::from(ra[k]) - ma) * (f64::from(rb[k]) - mb))
            .sum();
        sum += cross / (na * nb).sqrt();
    }
    if count == 0 {
        f64::NAN
    } else {
        sum / count as f64
    }
}

/// A raw core z-normalised over the channels `mask` keeps (the leading
/// `mask.len()` channels of `raw`, truncated to the ones `raw` has), each
/// channel with `√w` folded in. A kept channel flat in this core comes back as
/// zeros. Each kept channel is `Some(values)`, or `None` where `raw` has no such
/// channel, so the caller can skip the template's rows for it.
fn znorm_masked(
    raw: &[f32],
    raw_channels: usize,
    mask: &[bool],
    support: &Support,
) -> Vec<Option<Vec<f32>>> {
    let n = support.pixels.len();
    let mut out = Vec::new();
    for (c, &keep) in mask.iter().enumerate() {
        if !keep {
            continue;
        }
        if c >= raw_channels {
            out.push(None);
            continue;
        }
        let col = &raw[c * n..][..n];
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for (&x, &w) in col.iter().zip(&support.weights) {
            s1 += w * f64::from(x);
            s2 += w * f64::from(x) * f64::from(x);
        }
        let mean = s1 / support.total_weight;
        let norm_sq = s2 - s1 * mean;
        let values = if norm_sq < FLAT_NORM_SQ {
            vec![0.0; n]
        } else {
            let inv = 1.0 / norm_sq.sqrt();
            col.iter()
                .zip(&support.sqrt_weights)
                .map(|(&x, &sw)| (f64::from(sw) * (f64::from(x) - mean) * inv) as f32)
                .collect()
        };
        out.push(Some(values));
    }
    out
}

/// The channel-averaged ZNCC of a masked core against a template laid out
/// `[kept_channel · n + k]`, over the channels the core has.
fn masked_zncc(core: &[Option<Vec<f32>>], template: &[f32], n: usize) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (kc, channel) in core.iter().enumerate() {
        if let Some(values) = channel {
            sum += dot(values, &template[kc * n..][..n]);
            count += 1;
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        sum / count as f64
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

/// Whether `TrackReferences::search` takes a second search's peak `again`,
/// made at the keypoint the first search's peak `first` found, and if so
/// whether it lies on the edge of the `±margin` window the first covered.
///
/// `None` where the total shift is past that window ([`window_reading`]), and
/// where the first peak came from the ascent (`ascended`) and the second lies
/// on the window's edge: the ascent is taken only off the edge, so a view it
/// placed is never reported at the edge, which would refuse a peak the ascent
/// accepted. Otherwise `Some(at_edge)`, the total read by [`window_reading`].
pub(super) fn second_search_reading(
    first: &ShiftResult,
    again: &ShiftResult,
    margin: i64,
    ascended: bool,
) -> Option<bool> {
    let at_edge = window_reading([first.dx + again.dx, first.dy + again.dy], margin)?;
    (!(ascended && at_edge)).then_some(at_edge)
}
