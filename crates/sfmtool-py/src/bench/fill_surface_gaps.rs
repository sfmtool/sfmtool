// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for filling surface gaps: a patch measured from the
//! photographs between each pair of neighbouring measured patches that look
//! like one surface and overlap little, added to a new value.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::bench::{
    fill_surface_gaps as core_fill_surface_gaps, FillInDrop, FillOutcome, FillSurfaceGapsOptions,
    FillSurfaceGapsReport, MaskedPlaneNormalOptions,
};
use sfmtool_core::camera::sampler::RegionPool;

use super::views_of;
use crate::helpers::kernel_err;
use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::PySfmrReconstruction;

/// Add a patch between each pair of neighbouring measured patches of `recon`
/// that look like one surface and overlap little or not at all, and give back
/// a new reconstruction that holds the added points after its own.
///
/// `recon` holds patch surfaces (``patch_surface_status`` is not ``None``),
/// and the patches a fill-in goes between are the measured ones. A pair is a
/// **site** when the two patches are of similar size (``max_size_ratio``),
/// their centres are ``min_separation`` to ``max_separation`` half-extents
/// apart, at least ``min_shared_share`` of the images of the patch with fewer
/// of them observe both, their measured surfaces, each extended toward the
/// other, meet at the midpoint within the noise bar (``noise_bar_sigmas``
/// standard deviations of ``keypoint_sigma_px``, a keypoint's localization
/// noise in source-image pixels) and without a crease
/// (``max_slope_difference``), and no other patch is already in the gap.
///
/// A site's fill-in takes from its neighbours the place where their surfaces
/// meet, their mean half-extent and the images that observe both. It is then
/// measured from the photographs as a track made on the bench: a pixel seed
/// per image, :func:`set_stage` to the track stage, which frames it at the
/// mean viewing direction and fits it, :func:`evaluate`,
/// :func:`search_geometry` for more images, :func:`masked_plane_normal`,
/// which measures its patch surface, and :func:`fit` until one fit moves its
/// centre by under ``settled_half_extents`` half-extents (at most
/// ``max_fits``), each at its defaults. It is written when that fit settled,
/// at least ``min_views`` of its observations are ``in`` (or as many as the
/// site has shared images, where that is fewer), it is localizable, its
/// measured surface includes at least ``min_included_share`` of its texels,
/// and its centre is still in the gap. A fill-in is an ordinary point, with
/// no mark that says where it came from.
///
/// `recon` itself is not changed, its points keep their indexes and every
/// column, and points at infinity are skipped. A second run over the answer
/// fills no gap the first one filled. A keyword left ``None`` takes the Rust
/// default (``keypoint_sigma_px`` 0.1, ``noise_bar_sigmas`` 3,
/// ``max_size_ratio`` 1.5, ``min_separation`` 1.5, ``max_separation`` 3,
/// ``min_shared_share`` 0.5, ``max_slope_difference`` 0.39, ``min_views`` 3,
/// ``min_included_share`` 0.5, ``settled_half_extents`` 0.05, ``max_fits``
/// 3). ``colour_reading`` is :func:`masked_plane_normal`'s, ``False`` by
/// default: ``True`` reads a fill-in by colour where the colour test judges
/// every view the masked-plane normal reads of it, and leaves out of its fit
/// a view the test flags over the limit.
///
/// ``images`` is one decoded image per image of `recon`, or a prebuilt
/// :class:`ImagePyramidSet`, as :func:`fit` takes them. ``progress``, a
/// :class:`sfmtool.progress.Progress`, receives the phases ``find sites``,
/// ``measure fill-ins`` and ``write back``, a count of ``pairs`` in the first
/// and of ``sites`` in the second, and an info message with the run's totals;
/// cancelling it stops the run. The fill-ins are measured in parallel with
/// the GIL released, while the calling thread takes the GIL every 50 ms to
/// run Python's signal handlers and deliver the events.
///
/// ``colour_test`` says how the visibility bits of the surfaces the run
/// measured were decided: ``"applied"`` where the reconstruction's colour
/// test decided the bits of each view of a calibrated image,
/// ``"not_available"`` where no colour test can be read from the
/// reconstruction (its colour model calibrates no image, it has no inline
/// keypoints, or its patch frames or colour records cannot be read) and every
/// view's bits are by its cell shift.
///
/// Returns ``(SfmrReconstruction, report)``. The report carries
/// ``colour_test``, ``points_at_infinity`` and ``unmeasured_points``
/// (points that are no neighbour of a site), ``candidate_pairs`` (the pairs
/// of measured patches
/// within ``max_separation``), ``refusals`` (a dict of the pairs refused, by
/// the first test each failed: ``dissimilar_size``, ``too_close``,
/// ``too_few_shared_images``, ``too_few_edge_texels``, ``depth_edge``,
/// ``crease``, ``covered`` and ``next_to_site``), ``accepted`` and
/// ``dropped`` (the sites whose fill-in was written and was not), ``drops``
/// (a dict of the dropped sites by reason: ``step``, ``no_finite_position``,
/// ``not_converged``, ``too_few_views``, ``not_localizable``,
/// ``mask_too_small`` and ``moved_off_site``) and ``sites``, a list with one
/// dict per site in the order the fill-ins were written, by ``gap_px`` and
/// then by neighbours, so ``candidate_pairs`` is the refusals plus
/// ``len(sites)``. Each site has ``neighbours`` (the two point indexes),
/// ``centre`` and ``half_extent`` (where and how large the fill-in was
/// placed), ``gap_px`` (how far apart the neighbours' surfaces are at the
/// midpoint, as pixels of parallax) and ``outcome``: ``"accepted"`` or the
/// drop's reason. An accepted site adds ``point`` (the fill-in's index in the
/// value returned), ``views``, ``added_by_search``, ``included_share``,
/// ``moved_half_extents`` (how far its centre ended from ``centre``),
/// ``agreement`` (one entry per neighbour, ``None`` where the two surfaces do
/// not overlap, else a dict with ``parallax_px``, the median distance of the
/// fill-in's surface from the neighbour's along the neighbour's normal as
/// pixels of parallax, ``z``, the same over the noise of the pair, and
/// ``texels``, the fill-in's texels on the neighbour's surface) and
/// ``worst_abs_z`` (the larger ``|z|`` of the two, ``None`` with neither). A
/// dropped site adds ``reason``, the drop as a sentence.
///
/// Raises ``ValueError`` with the reason when the run as a whole is refused: a
/// ``sift_files`` reconstruction, one with no patch frames, no patch surface
/// or no posed image, or a keyword outside what the run takes. Raises the
/// exception a signal handler or ``on_event`` raised while the run went, or
/// ``InterruptedError`` where ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (
    recon,
    images,
    *,
    keypoint_sigma_px = None,
    noise_bar_sigmas = None,
    max_size_ratio = None,
    min_separation = None,
    max_separation = None,
    min_shared_share = None,
    max_slope_difference = None,
    min_views = None,
    min_included_share = None,
    settled_half_extents = None,
    max_fits = None,
    colour_reading = None,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
fn fill_surface_gaps(
    py: Python<'_>,
    recon: &PySfmrReconstruction,
    images: &Bound<'_, PyAny>,
    keypoint_sigma_px: Option<f64>,
    noise_bar_sigmas: Option<f64>,
    max_size_ratio: Option<f64>,
    min_separation: Option<f64>,
    max_separation: Option<f64>,
    min_shared_share: Option<f64>,
    max_slope_difference: Option<f64>,
    min_views: Option<usize>,
    min_included_share: Option<f64>,
    settled_half_extents: Option<f64>,
    max_fits: Option<u32>,
    colour_reading: Option<bool>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PySfmrReconstruction, Py<PyDict>)> {
    let d = FillSurfaceGapsOptions::default();
    let options = FillSurfaceGapsOptions {
        keypoint_sigma_px: keypoint_sigma_px.unwrap_or(d.keypoint_sigma_px),
        noise_bar_sigmas: noise_bar_sigmas.unwrap_or(d.noise_bar_sigmas),
        max_size_ratio: max_size_ratio.unwrap_or(d.max_size_ratio),
        min_separation: min_separation.unwrap_or(d.min_separation),
        max_separation: max_separation.unwrap_or(d.max_separation),
        min_shared_share: min_shared_share.unwrap_or(d.min_shared_share),
        max_slope_difference: max_slope_difference.unwrap_or(d.max_slope_difference),
        min_views: min_views.unwrap_or(d.min_views),
        min_included_share: min_included_share.unwrap_or(d.min_included_share),
        settled_half_extents: settled_half_extents.unwrap_or(d.settled_half_extents),
        max_fits: max_fits.unwrap_or(d.max_fits),
        masked_plane: MaskedPlaneNormalOptions {
            colour_reading: colour_reading.unwrap_or(d.masked_plane.colour_reading),
            ..d.masked_plane.clone()
        },
        ..d
    };
    // Refuse the settings before the photographs are decoded.
    options.check().map_err(value_err)?;
    let posed = PosedViews::from_reconstruction(recon.inner());
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    // The fill-ins are measured on the rayon pool, whose workers cannot run
    // Python's signal handlers, so the run goes on a thread of its own while
    // the calling thread runs them every 50 ms.
    let recon = recon.inner();
    let result = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let pool = RegionPool::for_kernel_call();
        core_fill_surface_gaps(recon, &views, &pool, &options, progress)
    })?;
    let (next, report) = result.map_err(kernel_err)?;
    let d = report_dict(py, &report)?;
    Ok((PySfmrReconstruction::new(next), d.unbind()))
}

/// The dict form of a run's report: the counts, and one dict per site.
fn report_dict<'py>(
    py: Python<'py>,
    report: &FillSurfaceGapsReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("points_at_infinity", report.points_at_infinity)?;
    d.set_item("unmeasured_points", report.unmeasured_points)?;
    d.set_item("candidate_pairs", report.candidate_pairs)?;
    d.set_item("colour_test", report.colour_test.map(|c| c.name()))?;
    let refusals = PyDict::new(py);
    let r = &report.refusals;
    refusals.set_item("dissimilar_size", r.dissimilar_size)?;
    refusals.set_item("too_close", r.too_close)?;
    refusals.set_item("too_few_shared_images", r.too_few_shared_images)?;
    refusals.set_item("too_few_edge_texels", r.too_few_edge_texels)?;
    refusals.set_item("depth_edge", r.depth_edge)?;
    refusals.set_item("crease", r.crease)?;
    refusals.set_item("covered", r.covered)?;
    refusals.set_item("next_to_site", r.next_to_site)?;
    d.set_item("refusals", refusals)?;
    d.set_item("accepted", report.accepted())?;
    d.set_item("dropped", report.dropped())?;
    let drops = PyDict::new(py);
    for name in FillInDrop::NAMES {
        drops.set_item(name, report.dropped_as(name))?;
    }
    d.set_item("drops", drops)?;
    let sites = PyList::empty(py);
    for site in &report.sites {
        let s = PyDict::new(py);
        s.set_item("neighbours", (site.neighbours[0], site.neighbours[1]))?;
        s.set_item("centre", (site.centre[0], site.centre[1], site.centre[2]))?;
        s.set_item("half_extent", site.half_extent)?;
        s.set_item("gap_px", site.gap_px)?;
        match &site.outcome {
            FillOutcome::Accepted(fill_in) => {
                s.set_item("outcome", "accepted")?;
                s.set_item("point", fill_in.point)?;
                s.set_item("views", fill_in.views)?;
                s.set_item("added_by_search", fill_in.added_by_search)?;
                s.set_item("included_share", fill_in.included_share)?;
                s.set_item("moved_half_extents", fill_in.moved_half_extents)?;
                let agreement = PyList::empty(py);
                for side in &fill_in.agreement {
                    match side {
                        Some(a) => {
                            let entry = PyDict::new(py);
                            entry.set_item("parallax_px", a.parallax_px)?;
                            entry.set_item("z", a.z)?;
                            entry.set_item("texels", a.texels)?;
                            agreement.append(entry)?;
                        }
                        None => agreement.append(py.None())?,
                    }
                }
                s.set_item("agreement", agreement)?;
                s.set_item("worst_abs_z", fill_in.worst_abs_z())?;
            }
            FillOutcome::Dropped(drop) => {
                s.set_item("outcome", drop.name())?;
                s.set_item("reason", drop.to_string())?;
            }
        }
        sites.append(s)?;
    }
    d.set_item("sites", sites)?;
    Ok(d)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fill_surface_gaps, m)?)?;
    Ok(())
}
