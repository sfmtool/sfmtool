// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour test of one reconstruction: the expected error, the bar on `q`
//! and the minimum region its views are judged against, and the test applied
//! to the views of one patch.
//!
//! [`ColourTest::read`] reads the three from a reconstruction: the noise
//! floors fitted to its own differences, and the bar and the minimum region
//! as quantiles over its near-identical view pairs. A calibration of the
//! colour model reads them and stores them in the model
//! ([`ColourTest::to_stored`]), and [`ColourTest::stored_in`] and
//! [`ColourTest::of_stored`] take them back from there. Clearing inconsistent
//! colour takes the stored test or reads them, and then judges every point
//! with them. The masked-plane normal takes them once for the reconstruction
//! it runs on (`EditedReconstruction::base_colour_test`) and applies them to
//! the views
//! of the surface it measures ([`ColourTest::flag_surface_views`]), where a
//! flagged texel clears the view's visibility bit
//! (`specs/core/bench/masked-plane-normal.md` § "Visibility bits").

use crate::camera::sampler::{RegionPool, SamplerChoice};
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::stored_bitmap::BitmapSurface;
use crate::progress::Progress;
use crate::progress_note;
use crate::reconstruction::colour_model::{
    ColourTestNullSource, PhotographColourRecord, StoredColourTest,
};
use crate::reconstruction::data::PatchSurfaceHeights;
use crate::reconstruction::SfmrReconstruction;

use super::direction_term::{DirectionReading, DirectionTermModel};
use super::rule::{self, all_null_views, bars, flag_views, pair_null_views, NullView};
use super::statistic::{
    fit_noise_floors, fit_rows, ErrorModel, FitRows, RecordVariance, View,
    FALLBACK_NOISE_FLOOR_LEVELS, MAX_FIT_ROWS,
};
use super::tile_gain::{read_gains, TileGains};
use super::{
    read_view, record_variances, stored_patches, stored_resolution, stored_test_options,
    ClearInconsistentColourError, ClearInconsistentColourOptions, Context, NullSource, ViewRead,
    MAX_GAIN_VIEWS, MAX_NULL_VIEWS,
};

/// What the views of one reconstruction are judged against by colour: the
/// expected error of a view's difference from its consensus, the bar on `q`
/// and the minimum region, with each calibrated image's colour record.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColourTest {
    /// The expected error: the fitted noise floors and the calibration's
    /// held-out leftover.
    pub(super) model: ErrorModel,
    /// What the points' view-direction terms are fitted with; `None` where
    /// the test compares every view with no term.
    pub(super) direction_term: Option<DirectionTermModel>,
    /// The bar on `q`. Infinite where no null view could be read, so that
    /// nothing is flagged.
    pub(super) bar: f32,
    /// The fewest texels a flagged region holds.
    pub(super) min_region: usize,
    /// What the bar and the minimum region were read from.
    pub(super) null: NullSource,
    /// The near-identical pairs the reconstruction's judged views form.
    pub(super) null_pair_count: usize,
    /// The null views the bars were read from.
    pub(super) null_view_count: usize,
    /// Whether the noise floors were fitted to the reconstruction's own
    /// differences.
    pub(super) noise_floors_fitted: bool,
    /// Texels a side of the tiles the test was read on.
    resolution: usize,
    /// The sampler the views are rendered with.
    sampler: SamplerChoice,
    /// Per image, its colour record where it is calibrated and had a view
    /// when the test was read.
    pub(super) records: Vec<Option<PhotographColourRecord>>,
    /// Per image, the squared standard errors of its record.
    pub(super) record_variances: Vec<RecordVariance>,
}

/// What [`ColourTest::flag_surface_views`] finds of one judged view.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SurfaceFlags {
    /// Per texel, row-major: whether the test flags it.
    pub(crate) flag: Vec<bool>,
    /// Per texel: whether the view was compared there: it reads the texel
    /// and another judged view gives it a consensus.
    pub(crate) compared: Vec<bool>,
}

/// One view of a measured surface for [`ColourTest::flag_surface_views`].
#[derive(Clone)]
pub(crate) struct SurfaceView<'a> {
    /// The view's image, its index in the reconstruction the test was read
    /// from.
    pub(crate) image: u32,
    /// The image's camera, pose and photograph.
    pub(crate) view: ProjectedImage<'a>,
    /// Where the photograph shows the patch centre, source-image px.
    pub(crate) keypoint: Option<[f64; 2]>,
    /// Per texel, row-major: whether the surface's geometry lets the camera
    /// see it (it projects inside the photograph and the surface does not
    /// hide it).
    pub(crate) seen: Vec<bool>,
}

impl ColourTest {
    /// Read the test from the reconstruction of `context`: the noise floors
    /// in a phase `read noise floors`, then the null views, the bar and the
    /// minimum region in a phase `read null views`, each counting points.
    pub(super) fn read(
        context: &Context<'_>,
        options: &ClearInconsistentColourOptions,
        progress: &Progress<'_>,
    ) -> Result<Self, ClearInconsistentColourError> {
        let r = context.resolution;
        let leftover = context.recon.colour_model().calibration();
        let mut model = ErrorModel {
            floors: [[0.0; 2]; 3],
            common_stops: leftover.map_or(0.0, |c| c.held_out_leftover_common_stops),
            chromatic_stops: leftover.map_or(0.0, |c| c.held_out_leftover_chromatic_stops),
        };
        let [p_floors, p_null] = progress.split([0.5, 0.5]);

        // The views the test can judge, counted without rendering, to set
        // the shares the fit and the null are thinned to.
        let candidate_views = (0..context.cloud.patches.len())
            .map(|i| context.candidate_rows(i).len())
            .sum::<usize>();

        // ---- The noise floors ----
        let (rows, direction_term) = {
            let mut phase = p_floors.phase("read noise floors");
            let [p_gains, p_rows] = phase.split([0.5, 0.5]);
            let image = |view: &View| context.recon.point_set.tracks[view.row].image_index;
            // The images' trends and spreads of the tile gains, from an
            // evenly thinned share of the points where there are many.
            let stride = candidate_views.div_ceil(MAX_GAIN_VIEWS).max(1);
            let per_point = context.over_thinned_points(stride, &p_gains, |point| {
                let views = point.view_refs();
                let readings = read_gains(&views, r);
                let gains = (views.iter().zip(&readings))
                    .filter_map(|(view, reading)| Some((image(view), (*reading)?)))
                    .collect::<Vec<_>>();
                // The noise of a gain is known once every gain is read.
                let directions = if options.view_direction_term {
                    (views.iter().zip(&readings))
                        .filter_map(|(view, reading)| {
                            let reading = reading.as_ref()?;
                            Some(DirectionReading::of(view, reading, 1.0))
                        })
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                (gains, directions)
            })?;
            let (readings, mut directions): (Vec<_>, Vec<_>) = per_point.into_iter().unzip();
            let readings: Vec<_> = readings.into_iter().flatten().collect();
            let gains = TileGains::fit(&readings, context.recon.image_count());
            drop(readings);
            for reading in directions.iter_mut().flatten() {
                reading.noise2 *= f64::from(gains.noise_factor);
            }
            let direction_term = DirectionTermModel::fit(&directions, gains.noise_factor, &p_rows)?;
            drop(directions);
            let share = (MAX_FIT_ROWS as f64 / (candidate_views.max(1) * r * r) as f64).min(1.0);
            let per_point = context.over_points(&p_rows, |point| {
                let views = point.view_refs();
                let shrunk: Vec<f32> = (views.iter().zip(read_gains(&views, r)))
                    .map(|(view, reading)| gains.shrunk(image(view), reading.as_ref()))
                    .collect();
                fit_rows(point.point, &views, &shrunk, r, &model, share)
            })?;
            let mut rows = FitRows::default();
            for point in per_point {
                rows.append(point);
            }
            progress_note!(phase, "{} texel rows", rows.len());
            (rows, direction_term)
        };
        let fitted = fit_noise_floors(&rows);
        model.floors = fitted.unwrap_or(
            [[
                FALLBACK_NOISE_FLOOR_LEVELS * FALLBACK_NOISE_FLOOR_LEVELS,
                0.0,
            ]; 3],
        );
        drop(rows);
        progress.check_cancel()?;

        // ---- The null, and the bars ----
        let stride = candidate_views.div_ceil(MAX_NULL_VIEWS).max(1);
        let (null, null_pair_count, source) = {
            let mut phase = p_null.phase("read null views");
            let [p_pairs, p_all] = phase.split([0.5, 0.5]);
            let per_point = context.over_points(&p_pairs, |point| {
                let sampled = (point.point as usize).is_multiple_of(stride);
                if let (Some(terms), true) = (&direction_term, sampled) {
                    terms.take_terms(&mut point.views, r);
                }
                let views = point.view_refs();
                let pairs = rule::near_identical_pairs(&views, options).len();
                let null = if sampled {
                    pair_null_views(&views, r, &model, options)
                } else {
                    Vec::new()
                };
                (pairs, null)
            })?;
            let pairs: usize = per_point.iter().map(|(pairs, _)| pairs).sum();
            let from_pairs: Vec<NullView> =
                per_point.into_iter().flat_map(|(_, null)| null).collect();
            let (null, source): (Vec<NullView>, NullSource) =
                if from_pairs.len() >= options.min_null_pairs {
                    (from_pairs, NullSource::NearIdenticalPairs)
                } else {
                    drop(from_pairs);
                    let per_point = context.over_points(&p_all, |point| {
                        if (point.point as usize).is_multiple_of(stride) {
                            if let Some(terms) = &direction_term {
                                terms.take_terms(&mut point.views, r);
                            }
                            all_null_views(&point.view_refs(), r, &model)
                        } else {
                            Vec::new()
                        }
                    })?;
                    (
                        per_point.into_iter().flatten().collect(),
                        NullSource::AllViews,
                    )
                };
            progress_note!(
                phase,
                "{pairs} near-identical pairs, bars from {}",
                source.name()
            );
            (null, pairs, source)
        };
        let (bar, min_region) = bars(&null, r, options);
        Ok(Self {
            model,
            direction_term,
            bar,
            min_region,
            null: source,
            null_pair_count,
            null_view_count: null.len(),
            noise_floors_fitted: fitted.is_some(),
            resolution: r,
            sampler: options.sampler,
            records: context.records.clone(),
            record_variances: context.record_variances.clone(),
        })
    }

    /// The test of `recon`, given each image's view (`None` for an image
    /// whose photograph is not to hand), as clearing inconsistent colour
    /// reads it at `options` before it judges a view. `progress` receives
    /// the phases `read noise floors` and `read null views`.
    ///
    /// # Errors
    ///
    /// The errors
    /// [`clear_inconsistent_colour_at_views`](super::clear_inconsistent_colour_at_views)
    /// returns before it judges a view.
    pub(crate) fn of_reconstruction(
        recon: &SfmrReconstruction,
        views: &[Option<ProjectedImage<'_>>],
        pool: &RegionPool,
        options: &ClearInconsistentColourOptions,
        progress: &Progress<'_>,
    ) -> Result<Self, ClearInconsistentColourError> {
        options.validate()?;
        progress.check_cancel()?;
        let cloud = stored_patches(recon, views)?;
        let context = Context::new(recon, &cloud, views, pool, options.sampler)?;
        Self::read(&context, options, progress)
    }

    /// The test as a colour model stores it, with `options`, the settings it
    /// was read at ([`Self::read`]), which compare the views with no
    /// view-direction term: a stored test has no place for one.
    pub(crate) fn to_stored(&self, options: &ClearInconsistentColourOptions) -> StoredColourTest {
        StoredColourTest {
            resolution: u32::try_from(self.resolution).unwrap_or(u32::MAX),
            noise_floor_variances_levels2: self.model.floors,
            noise_floors_fitted: self.noise_floors_fitted,
            bar: self.bar.is_finite().then_some(self.bar),
            min_region_texels: u32::try_from(self.min_region).unwrap_or(u32::MAX),
            null_source: match self.null {
                NullSource::NearIdenticalPairs => ColourTestNullSource::NearIdenticalPairs,
                NullSource::AllViews => ColourTestNullSource::AllViews,
            },
            null_pair_count: self.null_pair_count as u64,
            null_view_count: self.null_view_count as u64,
            options: stored_test_options(options),
        }
    }

    /// The test `recon`'s colour model stores, as read at `options`, taking
    /// each image's record from `records` and `record_variances`, one per
    /// image. `None` where the model stores no test, or stores one read at
    /// other settings than `options`' or at another resolution than
    /// `resolution`, the patch resolution the views would be read at, and
    /// where `options` compare the views through a view-direction term, which
    /// a stored test was read without.
    fn from_stored(
        recon: &SfmrReconstruction,
        options: &ClearInconsistentColourOptions,
        resolution: usize,
        records: Vec<Option<PhotographColourRecord>>,
        record_variances: Vec<RecordVariance>,
    ) -> Option<Self> {
        let stored = recon.colour_model().colour_test()?;
        if options.view_direction_term
            || stored.resolution as usize != resolution
            || stored.options != stored_test_options(options)
        {
            return None;
        }
        let leftover = recon.colour_model().calibration();
        Some(Self {
            model: ErrorModel {
                floors: stored.noise_floor_variances_levels2,
                common_stops: leftover.map_or(0.0, |c| c.held_out_leftover_common_stops),
                chromatic_stops: leftover.map_or(0.0, |c| c.held_out_leftover_chromatic_stops),
            },
            direction_term: None,
            bar: stored.bar.unwrap_or(f32::INFINITY),
            min_region: stored.min_region_texels as usize,
            null: match stored.null_source {
                ColourTestNullSource::NearIdenticalPairs => NullSource::NearIdenticalPairs,
                ColourTestNullSource::AllViews => NullSource::AllViews,
            },
            null_pair_count: usize::try_from(stored.null_pair_count).unwrap_or(usize::MAX),
            null_view_count: usize::try_from(stored.null_view_count).unwrap_or(usize::MAX),
            noise_floors_fitted: stored.noise_floors_fitted,
            resolution,
            sampler: options.sampler,
            records,
            record_variances,
        })
    }

    /// The test `context`'s reconstruction stores, where it was read at
    /// `options` and at the context's resolution, with the context's records:
    /// what clearing inconsistent colour judges by in place of reading the
    /// test again ([`Self::read`]).
    pub(super) fn stored_in(
        context: &Context<'_>,
        options: &ClearInconsistentColourOptions,
    ) -> Option<Self> {
        Self::from_stored(
            context.recon,
            options,
            context.resolution,
            context.records.clone(),
            context.record_variances.clone(),
        )
    }

    /// The test `recon`'s colour model stores, as read at `options`, judging
    /// a view of every calibrated image: each image's record is taken at its
    /// camera's size, with no photograph read. `None` where the model stores
    /// no test, one read at other settings or at another patch resolution
    /// than `recon`'s, or where an image's colour record cannot be taken.
    ///
    /// Where the test was stored by the calibration of `recon`'s model and
    /// every calibrated image's photograph is to hand, it equals the test
    /// [`Self::of_reconstruction`] reads.
    pub(crate) fn of_stored(
        recon: &SfmrReconstruction,
        options: &ClearInconsistentColourOptions,
    ) -> Option<Self> {
        let stored = recon.colour_model();
        stored.colour_test()?;
        let model = stored.model();
        let intrinsics = recon.image_set.all_image_intrinsics();
        let mut records = Vec::with_capacity(recon.image_count());
        for (i, image) in recon.image_set.images.iter().enumerate() {
            let record = if model.images()[i].calibrated {
                let camera = intrinsics.get(i)?;
                Some(
                    model
                        .photograph_record(
                            i,
                            image.camera_index as usize,
                            camera.width,
                            camera.height,
                        )
                        .ok()?,
                )
            } else {
                None
            };
            records.push(record);
        }
        Self::from_stored(
            recon,
            options,
            stored_resolution(recon),
            records,
            record_variances(recon),
        )
    }

    /// Texels a side of the tiles the test reads.
    pub(crate) fn resolution(&self) -> usize {
        self.resolution
    }

    /// The fewest texels a flagged region holds.
    #[cfg(test)]
    pub(crate) fn min_region_texels(&self) -> usize {
        self.min_region
    }

    /// Per plane, the two noise floors of the expected error in stored
    /// levels.
    pub(super) fn noise_floors_levels(&self) -> [[f32; 2]; 3] {
        self.model.floors.map(|f| f.map(f32::sqrt))
    }

    /// Whether the test judges a view of image `image`: the image was
    /// calibrated, with a photograph, when the test was read.
    pub(crate) fn judges_image(&self, image: u32) -> bool {
        self.records
            .get(image as usize)
            .is_some_and(Option::is_some)
    }

    /// The texels the test flags in each of `views`, the views of one finite
    /// patch `patch` with the measured surface `heights`: per view, its flags
    /// and where it was compared, or `None` for a view the test does not
    /// judge.
    ///
    /// A view is judged where the test judges its image
    /// ([`Self::judges_image`]), at least two of `views` are of such images,
    /// and it reads a texel another of them reads. Each judged view is
    /// rendered at its keypoint through `heights`, read at the texels it
    /// sees, and taken into the common colour space, as clearing
    /// inconsistent colour reads a view of a measured point; the views are
    /// then flagged by that step's rule, against the leave-one-out consensus
    /// of the others, the bar and the minimum region of this test.
    /// `reference` is the index in `views` of the patch's reference view:
    /// with exactly two judged views, every flag of either goes to the one
    /// that is not the reference.
    ///
    /// No view is judged where `heights` is not at the resolution the test
    /// was read at.
    ///
    /// # Errors
    ///
    /// [`ClearInconsistentColourError::Cancelled`] and
    /// [`ClearInconsistentColourError::Photograph`] for a cancelled call and
    /// a photograph read that failed.
    pub(crate) fn flag_surface_views(
        &self,
        patch: &OrientedPatch,
        heights: &PatchSurfaceHeights,
        views: &[SurfaceView<'_>],
        reference: Option<usize>,
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Vec<Option<SurfaceFlags>>, ClearInconsistentColourError> {
        let r = self.resolution;
        let mut flags: Vec<Option<SurfaceFlags>> = vec![None; views.len()];
        let judged: Vec<usize> = (0..views.len())
            .filter(|&k| self.judges_image(views[k].image))
            .collect();
        if judged.len() < 2 || heights.resolution() != r {
            return Ok(flags);
        }
        let how = ViewRead {
            resolution: r,
            sampler: self.sampler,
            pool,
        };
        let mut read: Vec<View> = Vec::with_capacity(judged.len());
        for &k in &judged {
            let view = &views[k];
            let (Some(record), Some(&variance)) = (
                self.records[view.image as usize].as_ref(),
                self.record_variances.get(view.image as usize),
            ) else {
                return Ok(flags);
            };
            let surface = BitmapSurface {
                heights: heights.clone(),
                visible: view.seen.clone(),
            };
            read.push(read_view(
                patch,
                Some(&surface),
                k,
                &view.view,
                view.keypoint,
                record,
                variance,
                &how,
                progress,
            )?);
        }
        if let Some(terms) = &self.direction_term {
            terms.take_terms(&mut read, r);
        }
        let refs: Vec<&View> = read.iter().collect();
        let reference = reference.and_then(|k| judged.iter().position(|&j| j == k));
        let flagged = flag_views(&refs, reference, r, &self.model, self.bar, self.min_region);
        for (j, &k) in judged.iter().enumerate() {
            if flagged.compared[j].ok.iter().any(|&ok| ok) {
                flags[k] = Some(SurfaceFlags {
                    flag: flagged.flag[j].clone(),
                    compared: flagged.compared[j].ok.clone(),
                });
            }
        }
        Ok(flags)
    }
}
