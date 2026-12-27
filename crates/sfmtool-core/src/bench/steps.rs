// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The steps that put an item on the bench and change one: each a pure function
//! from a value plus inputs to a new value and a report.
//!
//! `specs/core/bench/editable-track.md` is the design. Nothing here reads a
//! photograph or runs a kernel: these are the steps that are decided by what
//! the reconstruction and the person already say. The steps that register
//! pixels are the evaluation and the stage change, and they are separate --
//! with one seam: a split of a track-stage track puts the half it takes off
//! down to the cluster stage, which is the stage step's own work over the
//! cameras and reads no photograph either.

use std::sync::Arc;

use nalgebra::{Point3, Vector3};

use crate::camera::sampler::RegionPool;
use crate::patch::cloud::OrientedPatch;
use crate::patch::observation_reading::stored_ellipse;
use crate::patch::self_similarity::SelfSimilarityEllipseUnits;
use crate::progress::Progress;
use crate::readable::Readable;
use crate::reconstruction::edited::EditedReconstruction;
use crate::reconstruction::ObservationReading;

use super::evaluate::{bitmap_target, clear_row_scores, restate_reference_view};
use super::fit::FitOptions;
use super::normal::MaskedPlaneCellPositions;
use super::stage::{set_stage, StageError};
use super::track::{
    ClusterMeasurement, ClusterPayload, EditableTrack, Observation, Origin, PatchFileRows,
    Provenance, RepaintMark, Stage, StageKind, Thresholds, TrackMeasurement, TrackPayload,
    TrackSource, Unmeasured, Verdict,
};
use super::{check_label, Bench, BenchError, BenchItem, ItemKind};

/// How many hex digits of a content hash a point id names it by, which is what
/// a label minted from a point row reads as.
const HASH_PREFIX_LEN: usize = 8;

/// A determinant this small makes an affine seed shape unusable: its columns
/// span no area, so there is no patch frame to warp a template through.
const MIN_ABS_DET: f64 = 1e-9;

/// Below this fraction of the value it is measured against -- the patch's own
/// half-length for a centre that moved, the half-length itself for a resize --
/// a change is no change.
///
/// **The comparison cannot be exact.** A pixel named under a pointer or on the
/// wire is turned into a ray, met with the patch's plane, and projected back,
/// and that round trip returns the place it started from to within the
/// arithmetic's last bits rather than bit for bit. An exact `!=` therefore reads
/// every re-statement of where the patch already is as a move, and the history
/// fills with versions that say "by 0.000 units". A tolerance in the units of
/// the value is what makes "the patch already sits there" a statement about the
/// patch instead of about the floating-point path the pixel took.
const NO_EFFECT_FRACTION: f64 = 1e-6;

/// Below this many source-image px, a sighting named at a pixel is named at the
/// pixel it already sits on. In the dragged pixel's own units, for the same
/// reason `NO_EFFECT_FRACTION` is in the patch's.
const NO_EFFECT_PX: f64 = 1e-3;

/// Below this many radians, a turn is no turn. A hundredth of a microdegree,
/// which no gesture and no caller means.
const NO_EFFECT_RAD: f64 = 1e-9;

/// A direction this short names no direction, and a rotation between two of
/// them has no axis.
const MIN_DIRECTION: f64 = 1e-12;

/// How far from an observation's line of sight the patch's outward normal may
/// be turned, in degrees: the bar [`tilt_patch`] stops at and the number its
/// report names. `specs/core/bench/editable-track.md` § "Placing, sizing and
/// turning by hand" says why.
pub const MAX_TILT_DEG: f64 = 80.0;

/// What putting an item on the bench did.
///
/// The label is the whole of it: an item is named by its label everywhere, and
/// a caller that wants the value reads it back off the returned bench.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateReport {
    /// The label the new item took, after any collision suffix.
    pub label: String,
    /// Which kind of item it is.
    pub kind: ItemKind,
    /// How many observations it started with.
    pub observation_count: usize,
}

impl std::fmt::Display for CreateReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "put {} on the bench: {} {} observations",
            self.label, self.kind, self.observation_count
        )
    }
}

// ---- Putting a committed point on the bench -------------------------------

/// What a track put on the bench from a point is labelled and dated by.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CreateTrackOptions {
    /// The version serial the origin records, as the caller numbers versions.
    /// Core neither mints nor interprets it.
    pub version: u64,
    /// The label to put the track on the bench under, before the collision
    /// suffix. The viewer passes the point's portable id, so the item is named
    /// by the point it came from.
    ///
    /// `None` mints one from what core can see: `pt3d_<hash>_<index>` over the
    /// first eight hex digits of the base's content hash for a point that is a
    /// row of that base, and `point_<index>` for a point the overlay added,
    /// which is a row of no content and which only the caller's own version
    /// graph can name.
    pub label: Option<String>,
}

/// Why a point could not be put on the bench.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreateTrackError {
    /// The edited index names no live point: past the end, or deleted.
    NoSuchPoint(u32),
    /// [`CreateTrackOptions::label`] is not one [`check_label`] accepts.
    Label(BenchError),
}

impl std::fmt::Display for CreateTrackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CreateTrackError::NoSuchPoint(i) => write!(f, "no live point at index {i}"),
            CreateTrackError::Label(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for CreateTrackError {}

/// Put the point at `point` on the bench as a track-stage editable track.
///
/// The track arrives with the point's own patch frame, bitmap and keypoints, its
/// origin set to that point, and every observation `in` and **pinned**: the
/// point's observations are the ones a reconstruction already decided on, so
/// they stand until a person hands them to the bars ([`unpin_verdicts`]), and
/// the evaluations that read the track leave them where they are. The
/// measurements are carried from what the record stores and nothing is
/// recomputed ([`stored_measurement`]): the stored readings of each
/// observation's render, where the reconstruction carries them, with its
/// `float32` scores against the bitmap, or else the blur-matched score
/// (`blur_matched_zncc`) read back out of `observation_confidence`'s byte
/// scale, and everything else an evaluation would compute is left
/// unmeasured. The bars judge a row by the readings it carries, so a row with a
/// stored score is judged before the first evaluation, its pin keeping its
/// verdict. The point's stored reference
/// observation comes on as the track's reference, and with every row pinned it is held until a
/// person unpins its row. So putting a track on the bench and doing nothing shows the numbers the
/// reconstruction already holds, plus the verdict column, with one exception: a point stored at
/// `-1` whose bitmap names no row (a fused mean an older file stores, or a bitmap stored before the reference was
/// recorded) has its bitmap rendered from the reference-view rule's pick at the first evaluation
/// that renders the bitmap ([`evaluate_rendering_bitmap`](super::evaluate::evaluate_rendering_bitmap))
/// where the rule picks a row, and its rows are then
/// scored against that render, as every writer renders a point at `-1` ([`bitmap_target`]). A
/// plain [`evaluate`](super::evaluate::evaluate) never moves it.
///
/// A `sift_files` reconstruction is put on the bench like any other: inspecting
/// a track is allowed everywhere, and it is [`commit`](super::commit::commit)
/// that refuses to write one back.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{create_track, Bench, CreateTrackOptions};
/// # use sfmtool_core::EditedReconstruction;
/// # fn run(edited: &EditedReconstruction) -> Result<(), Box<dyn std::error::Error>> {
/// let bench = Bench::new();
/// let (bench, report) = create_track(&bench, edited, 1207, &CreateTrackOptions::default())?;
/// let track = bench.track(&report.label).expect("just put on");
/// assert_eq!(track.verdict_counts().0, track.observations.len());
/// # Ok(())
/// # }
/// ```
pub fn create_track(
    bench: &Bench,
    edited: &EditedReconstruction,
    point: u32,
    options: &CreateTrackOptions,
) -> Result<(Bench, CreateReport), CreateTrackError> {
    if let Some(label) = &options.label {
        check_label(label).map_err(CreateTrackError::Label)?;
    }
    let track = track_of_point(
        edited,
        point,
        Some(Origin {
            version: options.version,
            point,
        }),
    )?;

    let base = match &options.label {
        Some(id) => id.clone(),
        None => default_point_label(edited, point),
    };
    let count = track.observations.len();
    let (bench, label) = bench.put(&base, BenchItem::Track(Arc::new(track)));
    Ok((
        bench,
        CreateReport {
            label,
            kind: ItemKind::Track,
            observation_count: count,
        },
    ))
}

/// The point at `point` as a track-stage editable track, built as
/// [`create_track`] builds the one it puts on the bench, with no bench and no
/// label: its own patch frame, bitmap, colour, keypoints and stored readings, its
/// stored reference observation as the track's reference (a pick only the
/// display render made included), and every observation `in` and **pinned**.
/// Nothing is recomputed.
///
/// `origin` is what the track records as the point it came from.
/// [`create_track`] passes the point at the caller's version, so that a commit
/// replaces that point. A caller that builds the track's record itself, as
/// [`refit_points`](super::refit_points::refit_points) does, passes `None`,
/// since nothing it calls reads the origin. The track's `source` is separate:
/// it records the point's index, the base's content hash for a live base row
/// and the world-space unit, whether or not an origin was given, so a save of
/// the track names where it came from.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{track_of_point, Origin};
/// # use sfmtool_core::EditedReconstruction;
/// # fn run(edited: &EditedReconstruction) -> Result<(), Box<dyn std::error::Error>> {
/// let track = track_of_point(edited, 1207, Some(Origin { version: 3, point: 1207 }))?;
/// assert_eq!(track.verdict_counts().0, track.observations.len());
/// # Ok(())
/// # }
/// ```
pub fn track_of_point(
    edited: &EditedReconstruction,
    point: u32,
    origin: Option<Origin>,
) -> Result<EditableTrack, CreateTrackError> {
    let view = edited
        .point(point)
        .ok_or(CreateTrackError::NoSuchPoint(point))?;
    let stored = view.point().clone();

    let observations = view
        .observations()
        .iter()
        .enumerate()
        .map(|(k, obs)| Observation {
            image: obs.image_index,
            provenance: Provenance::Origin,
            verdict: Verdict::In,
            pinned: true,
            cluster: None,
            track: Some(stored_measurement(
                view.keypoint_xy(k),
                view.observation_readings()
                    .zip(view.observation_reading_options())
                    .map(|(r, o)| (r[k], o)),
                view.observation_confidence().map(|c| c[k]),
            )),
        })
        .collect::<Vec<_>>();

    let reference = view
        .reference_observation()
        .and_then(|r| usize::try_from(r).ok());
    let observation_rows: Vec<Option<Vec<u8>>> = (0..view.observations().len())
        .map(|k| view.patch_visibility_y_x_bits(k).map(|bits| bits.to_vec()))
        .collect();
    let mut payload = TrackPayload {
        position: Some(stored.position),
        // The **point's** own `w`, read off the row rather than off the patch frame: a
        // node with no patch frames has no patch frame to read one from, and its
        // bearings are still bearings.
        at_infinity: stored.is_at_infinity(),
        patch_frame: view.patch_frame(),
        bitmap: view.patch_bitmap().map(|b| b.to_owned()),
        // The bench's rows are the stored track's observations in order, so
        // the stored index names the row. Read with or without a bitmap: the
        // column names the observation the bitmap is, or is to be, rendered
        // from -- for a column rendered for display, the observation that
        // render rendered it from.
        bitmap_for_judging: false,
        bitmap_pending: false,
        reference,
        display_only_reference: view.display_only_reference().then_some(reference).flatten(),
        color: stored.color,
        color_is_explicit: false,
        normal_confidence: view.normal_confidence(),
        has_view_direction_term: view.view_direction_term().is_some(),
        condition_number: None,
        // The point's patch surface, in a value that holds patch surfaces,
        // stated against its stored frame.
        patch_surface: crate::bench::patch_surface::TrackPatchSurface::of_point(&view)
            .map(Box::new),
        patch_file_rows: None,
    };
    // A patch file stores visibility per observation, while the bench's
    // surface stores it per image. Keep the point's rows for a save, but not
    // for a commit: the bench's ordinary per-image commit is unchanged.
    if observation_rows.iter().any(Option::is_some) {
        if let Some(frame) = crate::bench::patch_surface::stored_frame(&payload) {
            payload.patch_file_rows = Some(Box::new(PatchFileRows {
                frame,
                rows: observation_rows,
                apply_on_commit: false,
            }));
        }
    }

    let base_count = edited.base_point_count();
    let source = Some(TrackSource {
        // An overlay point is a row of no file: only a live base row names
        // the base's content.
        content_xxh128: ((point as usize) < base_count)
            .then(|| edited.base.content_hash.content_xxh128.clone())
            .filter(|hash| !hash.is_empty()),
        point_index: Some(u64::from(point)),
        world_space_unit: edited.base.metadata.world_space_unit.clone(),
    });
    Ok(EditableTrack {
        observations,
        stage: Stage::Track(payload),
        origin,
        source,
        thresholds: Thresholds::default(),
        repaint: RepaintMark::default(),
    })
}

/// A committed observation's row as [`create_track`] puts it on the bench:
/// its keypoint, and the readings the reconstruction stores for it, carried
/// rather than made.
///
/// Where the point stores the observation's readings
/// ([`PointSet::observation_readings`](crate::PointSet::observation_readings))
/// and the row was measured, its self-similarity radius and ellipse (in grid
/// px), viewing angle, tilt direction and zoom are those of the render it
/// records, and its plain and blur-matched scores against the stored bitmap
/// are the `float32` scores. Where it stores no score, the blur-matched score is
/// `observation_confidence` read back out of its byte scale, which is what a
/// commit writes there, a `0` byte being no measurement. Everything else an
/// evaluation computes is left unmeasured, and a commit of the untouched row
/// writes the same row again ([`measurement_reading`](super::commit::measurement_reading)).
pub fn stored_measurement(
    keypoint: Option<[f32; 2]>,
    reading: Option<(
        ObservationReading,
        crate::reconstruction::ObservationReadingOptions,
    )>,
    confidence: Option<u8>,
) -> TrackMeasurement {
    let reading = reading.filter(|(r, _)| r.is_measured());
    let finite = |v: f32| (!v.is_nan()).then_some(f64::from(v));
    let byte_score = confidence
        .filter(|&byte| byte != 0)
        .map(|byte| f64::from(byte) / f64::from(u8::MAX));
    let Some((row, options)) = reading else {
        return TrackMeasurement {
            keypoint,
            blur_matched_zncc: byte_score,
            ..TrackMeasurement::default()
        };
    };
    let ellipse = stored_ellipse(&row);
    let blur_matched = finite(row.blur_matched_bitmap_zncc);
    TrackMeasurement {
        keypoint,
        zncc_self_similarity_radius: ellipse.map(|e| e.axes[0]),
        zncc_self_similarity_ellipse: ellipse.map(|grid_px| SelfSimilarityEllipseUnits {
            grid_px,
            image_px: None,
            patch: None,
        }),
        viewing_angle_deg: finite(row.cos_view_angle)
            .map(|c| c.clamp(-1.0, 1.0).acos().to_degrees()),
        tilt_direction_deg: finite(row.tilt_angle).map(f64::to_degrees),
        zoom: (!row.zoom.iter().any(|z| z.is_nan())).then(|| row.zoom.map(f64::from)),
        plain_zncc: finite(row.plain_bitmap_zncc),
        blur_matched_zncc: blur_matched.or(byte_score),
        reading_options: Some(options),
        ..TrackMeasurement::default()
    }
}

/// The label core mints for a point when the caller names no point id.
///
/// A row of the base is named the way a portable point id names it, by the
/// content it is a row of; a point the overlay added is a row of no content at
/// all, and only the caller's version graph can say what created it, so it is
/// named by its index alone.
fn default_point_label(edited: &EditedReconstruction, point: u32) -> String {
    if (point as usize) < edited.base_point_count() {
        if let Ok(hash) = edited.base_content_hash() {
            let prefix = &hash.content_xxh128;
            if prefix.len() >= HASH_PREFIX_LEN {
                return format!("pt3d_{}_{point}", &prefix[..HASH_PREFIX_LEN]);
            }
        }
    }
    format!("point_{point}")
}

// ---- Starting a cluster from one image ------------------------------------

/// The one observation a cluster-stage track starts with.
///
/// The affine shape is the seed's own frame: the map from the detector's
/// canonical **keypoint frame** onto this image's pixels, the same `S` the
/// `.matches` cluster-patches section stores. A pixel someone pointed at has no
/// detector behind it, so [`Self::from_pixel`] makes one from a radius in
/// pixels; a `.sift` feature carries its own.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterSeed {
    /// The image, as an index into the node's image set.
    pub image: u32,
    /// The image's stem, which the label is minted from.
    pub image_stem: String,
    /// Where in it, in source-image px.
    pub pixel: [f64; 2],
    /// The affine shape at that pixel: keypoint-frame units to this image's
    /// pixels, read over the square `[-r, r]^2` where `r` is the
    /// [`ClusterPayload::radius`] the cluster takes. So the seed's pixel
    /// half-width along a column is `r * ||column||`, and a shape without that
    /// radius says nothing about how large the patch is.
    pub shape: [[f64; 2]; 2],
    /// The `.sift` feature this seed is, when it is one.
    pub feature: Option<u32>,
    /// The label to put the cluster on the bench under, before the collision
    /// suffix. `None` mints one from the image stem and the pixel or feature
    /// ([`Self::label`]).
    pub label: Option<String>,
}

impl ClusterSeed {
    /// The isotropic keypoint-frame shape whose patch is `radius_px` pixels
    /// across its half-width, for the cluster a [`create_cluster`] makes.
    ///
    /// The template spans `[-r, r]^2` keypoint-frame units at
    /// `ClusterPayload::default().radius`, so one keypoint-frame unit has to be
    /// `radius_px / r` pixels for the patch to be the size that was asked for.
    /// The division is here, and the multiplication is in the kernel and in
    /// everything that draws, so a person naming a radius in pixels and a
    /// kernel reading a shape never mean two different squares.
    pub fn shape_from_radius_px(radius_px: f64) -> [[f64; 2]; 2] {
        let unit = radius_px / ClusterPayload::default().radius;
        [[unit, 0.0], [0.0, unit]]
    }

    /// A seed at a pixel someone pointed at, whose patch is `radius_px` pixels
    /// from the pixel to the edge.
    ///
    /// Nothing in a pixel says how large the patch around it is, so the caller
    /// names it, exactly as creating a point from a pixel does, and in the same
    /// units: source-image pixels. The shape it becomes is
    /// [`Self::shape_from_radius_px`].
    pub fn from_pixel(
        image: u32,
        image_stem: impl Into<String>,
        pixel: [f64; 2],
        radius_px: f64,
    ) -> Self {
        Self {
            image,
            image_stem: image_stem.into(),
            pixel,
            shape: Self::shape_from_radius_px(radius_px),
            feature: None,
            label: None,
        }
    }

    /// A seed at a `.sift` feature, which carries its own position and shape.
    pub fn from_feature(
        image: u32,
        image_stem: impl Into<String>,
        feature: u32,
        pixel: [f64; 2],
        shape: [[f64; 2]; 2],
    ) -> Self {
        Self {
            image,
            image_stem: image_stem.into(),
            pixel,
            shape,
            feature: Some(feature),
            label: None,
        }
    }

    /// The label this seed puts its cluster on the bench under, before the
    /// collision suffix: the caller's own when it named one, otherwise the image
    /// stem and the pixel for a hand-placed seed, and the image stem and the
    /// feature index for a detected one.
    pub fn label(&self) -> String {
        if let Some(label) = &self.label {
            return label.clone();
        }
        match self.feature {
            Some(feature) => format!("{}#{feature}", self.image_stem),
            None => format!(
                "{}@{},{}",
                self.image_stem,
                self.pixel[0].round() as i64,
                self.pixel[1].round() as i64
            ),
        }
    }
}

/// Why a cluster could not be started.
#[derive(Debug, Clone, PartialEq)]
pub enum CreateClusterError {
    /// The pixel is not a finite pair of coordinates.
    BadPixel([f64; 2]),
    /// The seed's affine shape spans no area, so nothing can be warped through
    /// it.
    DegenerateShape([[f64; 2]; 2]),
    /// The label the seed carries from its caller, its `label` field, is not
    /// one [`check_label`] accepts.
    Label(BenchError),
}

impl std::fmt::Display for CreateClusterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CreateClusterError::BadPixel(p) => {
                write!(f, "({}, {}) is not a pixel", Readable(p[0]), Readable(p[1]))
            }
            CreateClusterError::DegenerateShape(_) => write!(
                f,
                "the seed's affine shape spans no area, so it places no patch"
            ),
            CreateClusterError::Label(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for CreateClusterError {}

/// Put a new cluster-stage track on the bench with `seed` as its one
/// observation and its reference.
///
/// The observation is `in` and pinned: it is the thing the person pointed at,
/// and the cluster is the set of images that register onto it, so an
/// evaluation's repaint does not turn it out however it reads. The template is left
/// uncut, because cutting it reads the reference's pixels and this step reads
/// no photograph.
///
/// The cluster takes the default [`ClusterPayload::radius`], which is the
/// radius [`ClusterSeed::from_pixel`] sized its shape against, so a seed named
/// in pixels arrives on the bench at the size it was named.
///
/// The seed is not clamped to the photograph here, for the reason
/// [`add_observation`]'s is not: this step takes a seed rather than a gesture,
/// and the caller that knows its pixel came from a pointer or a wire call is the
/// one that brings it inside ([`clamp_to_photograph`]).
pub fn create_cluster(
    bench: &Bench,
    seed: &ClusterSeed,
) -> Result<(Bench, CreateReport), CreateClusterError> {
    if !seed.pixel.iter().all(|c| c.is_finite()) {
        return Err(CreateClusterError::BadPixel(seed.pixel));
    }
    let det = seed.shape[0][0] * seed.shape[1][1] - seed.shape[0][1] * seed.shape[1][0];
    if !det.is_finite() || det.abs() < MIN_ABS_DET {
        return Err(CreateClusterError::DegenerateShape(seed.shape));
    }
    if let Some(label) = &seed.label {
        check_label(label).map_err(CreateClusterError::Label)?;
    }

    let provenance = match seed.feature {
        Some(feature) => Provenance::Descriptor { feature },
        None => Provenance::Pixel,
    };
    let mut observation = Observation::seeded(seed.image, provenance, seed.pixel, seed.shape);
    observation.verdict = Verdict::In;
    observation.pinned = true;

    let track = EditableTrack {
        observations: vec![observation],
        stage: Stage::Cluster(ClusterPayload::default()),
        origin: None,
        source: None,
        thresholds: Thresholds::default(),
        repaint: RepaintMark::default(),
    };

    let (bench, label) = bench.put(&seed.label(), BenchItem::Track(Arc::new(track)));
    Ok((
        bench,
        CreateReport {
            label,
            kind: ItemKind::Track,
            observation_count: 1,
        },
    ))
}

// ---- Steps on one track ----------------------------------------------------

/// Why a step on one track was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum TrackEditError {
    /// The observation index is past the end of the track.
    NoSuchObservation {
        /// The index named.
        observation: usize,
        /// How many observations the track holds.
        observation_count: usize,
    },
    /// An observation was to be turned `in` in an image another `in`
    /// observation already holds. A track cannot observe an image twice.
    ImageAlreadyIn {
        /// The image.
        image: u32,
        /// The observation that already holds it.
        observation: usize,
    },
    /// The seed is not a finite pair of coordinates.
    BadPixel([f64; 2]),
    /// The moved centre is not a finite point of the world, or is one a
    /// direction patch's bearing cannot be renormalized from.
    BadPlace([f64; 3]),
    /// The step belongs to the other stage: the patch's own size and turn are
    /// the track stage's, and one sighting's affine shape is the cluster
    /// stage's.
    WrongStage {
        /// The stage the step acts at.
        wanted: StageKind,
        /// The stage the track is in.
        is: StageKind,
    },
    /// The track is at the track stage and carries no patch to resize or turn.
    NoPatchFrame,
    /// The half-length asked for is not a positive finite length.
    BadSize(f64),
    /// The turn asked for is not a finite angle.
    BadAngle(f64),
    /// The displacement asked for is not a finite one, on the patch's own axes
    /// `[u, v, n]`.
    BadDisplacement([f64; 3]),
    /// The outward normal asked for is not a finite direction, or is too short
    /// to name one.
    BadNormal([f64; 3]),
    /// The track is at infinity, and a direction patch's normal is its own
    /// bearing: there is no normal standing off the patch frame to move along or to
    /// turn.
    AtInfinity,
    /// The affine shape has no area, so there is no patch frame to warp a template
    /// through.
    BadShape([[f64; 2]; 2]),
    /// Nothing says where the observation sits, so there is no place to re-seat
    /// it at.
    NoPlace {
        /// The observation named.
        observation: usize,
    },
    /// The observation is in an image the reconstruction does not have, or one
    /// whose camera it does not have.
    NoSuchImage {
        /// The image named.
        image: u32,
    },
    /// The patch and the pixel do not meet in that view: the centre falls
    /// outside the lens model's domain, or the pointer's ray runs parallel to
    /// the patch's plane.
    NoProjection {
        /// The view the pixel was named in.
        viewpoint: Viewpoint,
    },
    /// The observation is `out`, and only an `in` observation can be the
    /// track's reference.
    NotIn {
        /// The observation named.
        observation: usize,
    },
}

/// Which photograph a pixel of a gesture is in, and so which square the pointer
/// is read against.
///
/// A pixel is a ray, and a ray names a place only against a square. The two
/// variants are the two squares a photograph shows: an observation's image
/// shows the patch **slid across its line of sight until its centre sits on
/// that sighting's keypoint's ray** (`OrientedPatch::anchored_at_keypoint`), the
/// keypoint being where the photograph sees the patch's centre, while an image
/// with no sighting of the track shows the patch **as it stands**, there being
/// no keypoint to slide it onto. The slid patch is the square the view's tile is
/// cut through and the outline the viewer draws there.
/// [`translate_patch_to_pixel`] and [`resize_patch_to_pixel`] take one of
/// these, so a drag of either outline is the same step read against the square
/// that outline is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Viewpoint {
    /// The image this observation is in, the patch slid onto its keypoint's
    /// ray. The observation is named by its position in the track's list.
    Observation(usize),
    /// This image, by its index in the reconstruction's image set, with the
    /// patch read as it stands. Any image with a camera will do, one the track
    /// observes included; what the variant says is that no keypoint anchors the
    /// square.
    Image(u32),
}

impl Viewpoint {
    /// The observation this names, for the variant that names one.
    pub fn observation(self) -> Option<usize> {
        match self {
            Viewpoint::Observation(observation) => Some(observation),
            Viewpoint::Image(_) => None,
        }
    }
}

impl std::fmt::Display for Viewpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Viewpoint::Observation(observation) => write!(f, "observation {observation}'s view"),
            Viewpoint::Image(image) => write!(f, "image {image}"),
        }
    }
}

impl std::fmt::Display for TrackEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrackEditError::NoSuchObservation {
                observation,
                observation_count,
            } => write!(
                f,
                "observation {observation} is past the {observation_count} \
                 observations of this track"
            ),
            TrackEditError::ImageAlreadyIn { image, observation } => write!(
                f,
                "image {image} already has observation {observation} in; turn it out first"
            ),
            TrackEditError::BadPixel(p) => {
                write!(f, "({}, {}) is not a pixel", Readable(p[0]), Readable(p[1]))
            }
            TrackEditError::BadPlace(p) => write!(f, "{} is not a place", triple(p)),
            TrackEditError::WrongStage { wanted, is } => {
                write!(f, "that is a {wanted}-stage step and this track is a {is}")
            }
            TrackEditError::NoPatchFrame => {
                write!(f, "this track has no patch yet; fit it first")
            }
            TrackEditError::BadSize(size) => write!(f, "{} is not a size", Readable(*size)),
            TrackEditError::BadAngle(angle) => write!(f, "{} is not an angle", Readable(*angle)),
            TrackEditError::BadDisplacement(by) => {
                write!(f, "{} is not a displacement", triple(by))
            }
            TrackEditError::BadNormal(n) => write!(f, "{} is not a direction", triple(n)),
            TrackEditError::AtInfinity => write!(
                f,
                "this track is at infinity and its normal is fixed by its bearing"
            ),
            TrackEditError::BadShape(shape) => write!(
                f,
                "the shape [[{}, {}], [{}, {}]] spans no area",
                Readable(shape[0][0]),
                Readable(shape[0][1]),
                Readable(shape[1][0]),
                Readable(shape[1][1])
            ),
            TrackEditError::NoPlace { observation } => {
                write!(f, "nothing says where observation {observation} sits")
            }
            TrackEditError::NoSuchImage { image } => {
                write!(f, "image {image} is not in this reconstruction")
            }
            TrackEditError::NoProjection { viewpoint } => {
                write!(f, "the patch and that pixel do not meet in {viewpoint}")
            }
            TrackEditError::NotIn { observation } => write!(
                f,
                "observation {observation} is out, and only an in observation can be the reference"
            ),
        }
    }
}

impl std::error::Error for TrackEditError {}

/// Three numbers a caller handed in, as a refusal echoes them: `(x, y, z)`,
/// each through [`Readable`] so an extreme one stays a few characters wide.
fn triple(v: &[f64; 3]) -> String {
    format!(
        "({}, {}, {})",
        Readable(v[0]),
        Readable(v[1]),
        Readable(v[2])
    )
}

/// Where a new observation goes, and what put it there.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationSeed {
    /// The image, as an index into the node's image set.
    pub image: u32,
    /// Where in it, in source-image px.
    pub pixel: [f64; 2],
    /// The affine shape at that pixel, when the caller has one, in the cluster
    /// stage's own convention: keypoint-frame units to that image's pixels,
    /// read over `[-r, r]^2` at the track's [`ClusterPayload::radius`].
    ///
    /// A pixel gesture on a track that already has a reference has none:
    /// [`add_observation`] takes the reference's own shape, which is the scale
    /// the track already works at.
    pub shape: Option<[[f64; 2]; 2]>,
    /// What put it there.
    pub provenance: Provenance,
}

impl ObservationSeed {
    /// A seed at a pixel the person pointed at.
    pub fn at_pixel(image: u32, pixel: [f64; 2]) -> Self {
        Self {
            image,
            pixel,
            shape: None,
            provenance: Provenance::Pixel,
        }
    }
}

/// What one added observation did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddObservationReport {
    /// The index the new observation took, which is the end of the list and is
    /// stable across every step on the track.
    pub observation: usize,
    /// The image it is in.
    pub image: u32,
}

/// Add an observation to `track`.
///
/// It joins `out` and unpinned: nothing has measured it, so the track does not
/// use it yet, and nobody has ruled on it. The first evaluation that measures
/// it takes it in when it clears the thresholds, by the repaint every
/// evaluation makes ([`evaluate`](super::evaluate::evaluate)). A second observation in an image
/// the track already holds is allowed and is scored like any other; what it
/// cannot do is be turned `in` while the other is ([`set_verdict`] refuses
/// that).
///
/// The seed lands in the cluster slot, which is where a seed means something:
/// a position and a shape in one image's pixels, with no geometry behind them.
/// The shape defaults to the reference observation's own when the track has a
/// reference with a seed, so a pixel gesture on a track that already has a
/// scale needs no radius prompt and lands at that track's size.
///
/// **At the track stage the pixel is also the observation's keypoint.** The
/// track slot is written with a keypoint at the named pixel and nothing
/// measured, which is what [`sight_observation`] writes for a sighting placed by
/// hand. The pixel the person or the search named is then where the sighting
/// is: an evaluation reads the observation there, and a commit can write it
/// without a fit first. The cluster seed is written as well, at the same pixel
/// and with the same shape, because the track stage keeps no shape of its own
/// per observation and a later step reads this one: a descriptor search from
/// the row warps it ([`search_descriptors`](super::search::search_descriptors)).
///
/// With no reference to copy the shape is the identity, which is one pixel to
/// the keypoint-frame unit: a patch of `[-r, r]` **pixels** at the track's
/// [`ClusterPayload::radius`]. That is the cluster stage's convention like any
/// other shape, and it is what a track with nothing to say about its own scale
/// is worth.
///
/// **The seed is not clamped to the photograph here**, unlike the steps a hand
/// gesture goes through ([`clamp_to_photograph`]). A descriptor search places its
/// observations by the warp it found, and a warp can put the patch off the edge of
/// an image that only half holds it; bringing that seed inside would report a
/// sighting where the search never said there was one, rather than leaving the
/// reading to refuse it as
/// [`Unmeasured::OffSensor`]. The clamp for
/// a pixel a person or a caller named belongs to the caller that knows it is one,
/// which for the viewer is `AppState::add_bench_observation`.
pub fn add_observation(
    track: &EditableTrack,
    seed: &ObservationSeed,
) -> Result<(EditableTrack, AddObservationReport), TrackEditError> {
    if !seed.pixel.iter().all(|c| c.is_finite()) {
        return Err(TrackEditError::BadPixel(seed.pixel));
    }
    let shape = seed
        .shape
        .or_else(|| reference_shape(track))
        .unwrap_or([[1.0, 0.0], [0.0, 1.0]]);

    let mut observation = Observation::seeded(seed.image, seed.provenance, seed.pixel, shape);
    if let Stage::Track(_) = track.stage {
        observation.track = Some(TrackMeasurement {
            keypoint: Some([seed.pixel[0] as f32, seed.pixel[1] as f32]),
            ..TrackMeasurement::default()
        });
    }
    let mut next = track.clone();
    next.observations.push(observation);
    Ok((
        next,
        AddObservationReport {
            observation: track.observations.len(),
            image: seed.image,
        },
    ))
}

/// The reference observation's own seed shape, when the track is a cluster with
/// a reference that has one.
pub(super) fn reference_shape(track: &EditableTrack) -> Option<[[f64; 2]; 2]> {
    let reference = track.cluster()?.reference;
    let cluster = track.observations.get(reference)?.cluster.as_ref()?;
    Some(cluster.shape.unwrap_or(cluster.seed_shape))
}

/// What one verdict did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerdictReport {
    /// The observation the verdict was set on.
    pub observation: usize,
    /// What it was.
    pub was: Verdict,
    /// What it is now.
    pub is: Verdict,
    /// Whether anything changed: the verdict, or the pin. A verdict an
    /// observation already has, set again by hand, pins it, which is a change
    /// when it was not pinned and none when it was.
    pub changed: bool,
}

/// Set the verdict of one observation, by hand.
///
/// The verdict is pinned by this: it is the person's, and neither
/// [`apply_thresholds`] nor an evaluation's repaint moves a pinned verdict.
///
/// Turning an observation `in` is refused when another `in` observation already
/// holds its image, because a track observes an image once.
///
/// A verdict that moves brings the reference-view standings into line with
/// the new `in` set, as [`apply_thresholds`] does: a row turned `out` loses
/// its pair readings and its standing, and the rule picks again among the rows
/// it last read that are still `in`.
pub fn set_verdict(
    track: &EditableTrack,
    observation: usize,
    verdict: Verdict,
) -> Result<(EditableTrack, VerdictReport), TrackEditError> {
    let current = track
        .observations
        .get(observation)
        .ok_or(TrackEditError::NoSuchObservation {
            observation,
            observation_count: track.observations.len(),
        })?;
    let was = current.verdict;
    let was_pinned = current.pinned;
    if verdict == Verdict::In {
        if let Some(held) = track.in_observation_of_image(current.image) {
            if held != observation {
                return Err(TrackEditError::ImageAlreadyIn {
                    image: current.image,
                    observation: held,
                });
            }
        }
    }
    let mut next = track.clone();
    let target = &mut next.observations[observation];
    target.verdict = verdict;
    target.pinned = true;
    if was != verdict {
        restate_reference_view(&mut next);
    }
    next.end_pending_if_held();
    Ok((
        next,
        VerdictReport {
            observation,
            was,
            is: verdict,
            changed: was != verdict || !was_pinned,
        },
    ))
}

/// What one unpin did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnpinReport {
    /// How many of the named observations were pinned, and are not now.
    pub unpinned: usize,
    /// How many observations the bars then turned `in`.
    pub turned_in: usize,
    /// How many they turned `out`.
    pub turned_out: usize,
    /// Whether the bitmap is to be rendered again, from the reference-view
    /// rule's pick, before the bars can judge the rows: the unpin handed the
    /// reference to a pick on another row, or its repaint turned the reference
    /// row `out` and the bitmap went with it. Where the unpin handed the
    /// reference on, every row's score against the bitmap was cleared, so the
    /// bars judged nothing here; the bitmap itself stays until the render
    /// replaces it. The evaluation that follows
    /// ([`evaluate_rendering_bitmap`](super::evaluate::evaluate_rendering_bitmap))
    /// renders it, scores the rows and judges them, and its report says what
    /// the bars moved. False while a pinned row still holds the reference,
    /// whichever row was unpinned.
    pub bitmap_pending: bool,
    /// Whether anything changed. False exactly when none of the named
    /// observations was pinned, and then the track comes back as it was.
    pub changed: bool,
}

/// Hand the verdicts of `observations` back to the thresholds, in one step.
///
/// The pins [`set_verdict`] set are cleared, and then the bars decide the rows
/// together, exactly as [`apply_thresholds`] does: best score first, one `in`
/// per image, each row that clears every bar taking its image when no pinned
/// `in` row holds it. Together, in one step and one version, because
/// unpinning rows one at a time decides each while the others are still
/// pinned: of two rows of one image, the first unpinned would take the image
/// from the other still pinned `out`, whichever scores better, and only the
/// second unpin would give it to the better one. A row nothing at this stage
/// has measured keeps its verdict until an evaluation measures it.
///
/// The painting covers every unpinned row, not only the named ones, because an
/// unpinned row is one the bars decide. A row can differ from what the bars
/// propose only when the evaluation that last read it followed a repaint
/// ([`RepaintMark`]), and this brings it back in step.
///
/// Unpinning the row that holds the track's reference observation
/// ([`TrackPayload::reference`]) hands the reference to the reference-view
/// rule: the next render
/// ([`evaluate_rendering_bitmap`](super::evaluate::evaluate_rendering_bitmap))
/// renders the bitmap from the rule's pick, and from then on the reference
/// follows the pick at every render until a row holding it is pinned again or
/// [`set_reference`] names one. Where the pick is another row, every score was
/// read against the bitmap that render replaces, so the scores are cleared
/// here and the bitmap kept until the render replaces it, marked
/// [`TrackPayload::bitmap_pending`]: the bars judge none of the rows, each
/// row's reason says [`Unmeasured::BitmapPending`], no evaluation scores a row
/// against that bitmap, and the report says [`UnpinReport::bitmap_pending`]. A commit
/// before that render writes the old bitmap with the reference it is the
/// render of. The evaluation that follows renders the new bitmap, scores the
/// rows against it and judges them.
///
/// When none of `observations` is pinned nothing changes: the report says
/// `changed: false` and a caller pushes no version for it. An index past the
/// end is refused, and a repeated index counts once.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{unpin_verdicts, EditableTrack};
/// # fn run(track: &EditableTrack) -> Result<(), Box<dyn std::error::Error>> {
/// let every: Vec<usize> = (0..track.observations.len()).collect();
/// let (next, report) = unpin_verdicts(track, &every)?;
/// println!("unpinned {}: {} in, {} out", report.unpinned, report.turned_in, report.turned_out);
/// # let _ = next;
/// # Ok(())
/// # }
/// ```
pub fn unpin_verdicts(
    track: &EditableTrack,
    observations: &[usize],
) -> Result<(EditableTrack, UnpinReport), TrackEditError> {
    let observation_count = track.observations.len();
    if let Some(&observation) = observations.iter().find(|&&i| i >= observation_count) {
        return Err(TrackEditError::NoSuchObservation {
            observation,
            observation_count,
        });
    }
    let mut next = track.clone();
    // A mark left from before the reference was held again says nothing now:
    // decide from the pins as they stand.
    next.end_pending_if_held();
    let mut unpinned = 0;
    for &i in observations {
        if next.observations[i].pinned {
            next.observations[i].pinned = false;
            unpinned += 1;
        }
    }
    if unpinned == 0 {
        return Ok((
            next,
            UnpinReport {
                unpinned: 0,
                turned_in: 0,
                turned_out: 0,
                bitmap_pending: false,
                changed: false,
            },
        ));
    }
    // An unpinned reference row hands the reference to the rule: where the
    // rule picks another row, the scores were read against a bitmap that is
    // about to be replaced, so the bars wait for the new one. The bitmap
    // itself stays, the render of an `in` row, until that render replaces it.
    let released = track.held_reference().is_some() && next.held_reference().is_none();
    let moving = released && bitmap_target(&next).is_some();
    if moving {
        clear_row_scores(&mut next, Unmeasured::BitmapPending);
    }
    if released {
        if let Stage::Track(payload) = &mut next.stage {
            payload.bitmap_pending = moving;
        }
    }
    let (painted, report) = apply_thresholds(&next);
    // Judged after the repaint, which can turn the reference row `out` and
    // drop the bitmap with it.
    let committable =
        |t: &EditableTrack| t.track().is_some_and(|p| p.committable_bitmap().is_some());
    let dropped = committable(track) && !committable(&painted);
    let bitmap_pending = (moving || dropped)
        && painted.held_reference().is_none()
        && bitmap_target(&painted).is_some();
    Ok((
        painted,
        UnpinReport {
            unpinned,
            turned_in: report.turned_in,
            turned_out: report.turned_out,
            bitmap_pending,
            changed: true,
        },
    ))
}

/// What one pin did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinReport {
    /// How many of the named observations were not pinned, and are now.
    pub pinned: usize,
    /// Whether anything changed. False exactly when every named observation
    /// was pinned already, and then the track comes back as it was.
    pub changed: bool,
}

/// Pin the verdicts of `observations` as they stand, in one step.
///
/// Each named row that is not pinned becomes pinned and keeps its verdict
/// exactly as it is: nothing is painted, so an `in` row stays `in` and an `out`
/// row stays `out` whatever the bars say about it. From then on neither
/// [`apply_thresholds`] nor an evaluation's repaint moves them, as for a
/// verdict set by hand with [`set_verdict`]. This is the inverse of
/// [`unpin_verdicts`]: it fixes the verdicts the bars have given, where the
/// unpin hands them back.
///
/// Pinning changes no verdict, so the track keeps the one `in` per image it
/// had.
///
/// When every one of `observations` is pinned already nothing changes: the
/// report says `changed: false` and a caller pushes no version for it. An
/// index past the end is refused, and a repeated index counts once.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{pin_verdicts, EditableTrack};
/// # fn run(track: &EditableTrack) -> Result<(), Box<dyn std::error::Error>> {
/// let every: Vec<usize> = (0..track.observations.len()).collect();
/// let (next, report) = pin_verdicts(track, &every)?;
/// assert!(next.observations.iter().all(|o| o.pinned));
/// println!("pinned {} verdicts as they stood", report.pinned);
/// # Ok(())
/// # }
/// ```
pub fn pin_verdicts(
    track: &EditableTrack,
    observations: &[usize],
) -> Result<(EditableTrack, PinReport), TrackEditError> {
    let observation_count = track.observations.len();
    if let Some(&observation) = observations.iter().find(|&&i| i >= observation_count) {
        return Err(TrackEditError::NoSuchObservation {
            observation,
            observation_count,
        });
    }
    let mut next = track.clone();
    let mut pinned = 0;
    for &i in observations {
        if !next.observations[i].pinned {
            next.observations[i].pinned = true;
            pinned += 1;
        }
    }
    // Pinning the reference's row holds the reference again: the bitmap is
    // that row's render, so no render is pending.
    next.end_pending_if_held();
    Ok((
        next,
        PinReport {
            pinned,
            changed: pinned > 0,
        },
    ))
}

/// What one [`set_reference`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceReport {
    /// The observation that is now the track's reference.
    pub observation: usize,
    /// The reference the track held before, if any.
    pub was: Option<usize>,
    /// Whether anything changed: the reference, or the pin of its row. Setting
    /// the reference the track already holds on a pinned row changes nothing.
    pub changed: bool,
}

/// Make `observation` the track's reference observation, the row its patch
/// bitmap is rendered from, and pin it: *Set as reference* on a row of Track
/// View.
///
/// The row's pin then holds the reference: every render renders the bitmap
/// from it, whichever row the reference-view rule would pick, until the row is
/// unpinned ([`unpin_verdicts`]), deleted, split off or turned `out`. The
/// bitmap the track carries is no longer that row's render unless the row was
/// the reference already, so it is dropped and the reference kept
/// ([`TrackPayload::drop_stale_bitmap`]), with every row's score against it, so
/// the bars judge nothing until the next render
/// ([`evaluate_rendering_bitmap`](super::evaluate::evaluate_rendering_bitmap),
/// which SfM Explorer's live evaluation runs after every step, or a fit)
/// renders the bitmap from the row and scores every row against it. Pinning a
/// row by itself ([`pin_verdicts`]) does not make it the reference.
///
/// Refused at the cluster stage, for an index past the end, for an `out` row
/// ([`TrackEditError::NotIn`]) and for a row with no keypoint
/// ([`TrackEditError::NoPlace`]).
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{set_reference, EditableTrack};
/// # fn run(track: &EditableTrack) -> Result<(), Box<dyn std::error::Error>> {
/// let (next, report) = set_reference(track, 3)?;
/// assert_eq!(next.held_reference(), Some(3));
/// println!("reference {:?} -> {}", report.was, report.observation);
/// # Ok(())
/// # }
/// ```
pub fn set_reference(
    track: &EditableTrack,
    observation: usize,
) -> Result<(EditableTrack, ReferenceReport), TrackEditError> {
    let row = track
        .observations
        .get(observation)
        .ok_or(TrackEditError::NoSuchObservation {
            observation,
            observation_count: track.observations.len(),
        })?;
    let Stage::Track(payload) = &track.stage else {
        return Err(TrackEditError::WrongStage {
            wanted: StageKind::Track,
            is: track.stage_kind(),
        });
    };
    if row.verdict != Verdict::In {
        return Err(TrackEditError::NotIn { observation });
    }
    if row.track.as_ref().and_then(|m| m.keypoint).is_none() {
        return Err(TrackEditError::NoPlace { observation });
    }
    let was = payload.reference;
    let changed = was != Some(observation) || !row.pinned;
    let mut next = track.clone();
    next.observations[observation].pinned = true;
    if was != Some(observation) {
        if let Stage::Track(payload) = &mut next.stage {
            payload.drop_stale_bitmap();
            payload.reference = Some(observation);
        }
        clear_row_scores(&mut next, Unmeasured::NoBitmap);
    }
    next.end_pending_if_held();
    Ok((
        next,
        ReferenceReport {
            observation,
            was,
            changed,
        },
    ))
}

// ---- Placing a sighting, and sizing and turning the patch ------------------

/// One of a patch's two in-plane axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// The `u` axis, which the patch's first half-vector lies along.
    U,
    /// The `v` axis.
    V,
}

/// One of the four edges of a patch's square, named by the axis it lies across
/// and the side it is on.
///
/// What a person grabs when they resize a patch by its outline, and what the
/// wire's resize tool names as `"+u"`, `"-u"`, `"+v"` or `"-v"`. The edge
/// matters and not just the axis, because a resize holds the **opposite** edge
/// still: which of the two moves is the whole of the difference between the
/// patch growing up and growing down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    /// The edge at `s = +1`.
    PlusU,
    /// The edge at `s = -1`.
    MinusU,
    /// The edge at `t = +1`.
    PlusV,
    /// The edge at `t = -1`.
    MinusV,
}

impl Edge {
    /// Which axis the edge is read on.
    pub fn axis(self) -> Axis {
        match self {
            Edge::PlusU | Edge::MinusU => Axis::U,
            Edge::PlusV | Edge::MinusV => Axis::V,
        }
    }

    /// Which side of the centre it sits on, as `-1.0` or `+1.0`.
    pub fn sign(self) -> f64 {
        match self {
            Edge::PlusU | Edge::PlusV => 1.0,
            Edge::MinusU | Edge::MinusV => -1.0,
        }
    }

    /// The four edges, in the order `"+u"`, `"-u"`, `"+v"`, `"-v"`.
    pub const ALL: [Edge; 4] = [Edge::PlusU, Edge::MinusU, Edge::PlusV, Edge::MinusV];

    /// The edge's name on the wire and in a report.
    pub fn name(self) -> &'static str {
        match self {
            Edge::PlusU => "+u",
            Edge::MinusU => "-u",
            Edge::PlusV => "+v",
            Edge::MinusV => "-v",
        }
    }
}

impl std::fmt::Display for Edge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for Edge {
    type Err = String;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Edge::ALL
            .into_iter()
            .find(|edge| edge.name() == word)
            .ok_or_else(|| format!("{word:?} is not an edge; use +u, -u, +v or -v"))
    }
}

/// What one hand-placed sighting did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SightReport {
    /// The observation that was moved.
    pub observation: usize,
    /// The image it is in.
    pub image: u32,
    /// Where it sat, or `None` for an observation nothing said the place of.
    pub was: Option<[f64; 2]>,
    /// Where it sits now.
    pub pixel: [f64; 2],
    /// How far it moved, in that image's px, or `None` when it came from
    /// nowhere.
    pub moved_px: Option<f64>,
    /// Whether anything changed. A sighting put back where it already sits --
    /// within `NO_EFFECT_PX` of it -- pins it and changes nothing else.
    pub changed: bool,
    /// The pixel that was asked for, when it sat off the photograph and was
    /// brought inside it. `None` for a pixel that named a place on the picture.
    pub clamped_from: Option<[f64; 2]>,
}

/// Put one observation's sighting at `pixel`, by hand.
///
/// What a person dragging the observation's mark in the Image Detail panel
/// means, and the one step behind it at either stage:
///
/// - At the **track stage** it writes the observation's keypoint, which is the
///   pixel a commit writes and the place every reading is anchored at, and
///   drops the rest of that measurement. Everything else in a
///   [`TrackMeasurement`] -- the scores against the bitmap, both distances, the
///   reprojection residual, the self-similarity radii, the reason -- was computed
///   *for the old keypoint* and says nothing about the new one, and an
///   evaluation recomputes all of it from the track as it stands, so clearing
///   is both honest and cheap to undo.
/// - At the **cluster stage** it re-seeds the observation at `pixel` with the
///   shape it is being read at, and drops the refinement. The shape is kept
///   because a person moving a mark is saying where the patch is and not how
///   large it is; what the refinement found around the old pixel is not an
///   answer about the new one.
///
/// Nothing else on the track moves: the patch keeps its place, its size and
/// its turn, and every other sighting keeps its own. When the observation is
/// the track's reference observation, the bitmap was rendered at its old
/// keypoint, so it is dropped and the reference kept; the next evaluation
/// renders another from the same reference at its new keypoint
/// ([`TrackPayload::reference`]).
///
/// **The observation is pinned either way**, at both stages: a sighting a
/// person placed is a sighting they have ruled on, and
/// [`apply_thresholds`] leaves a pinned observation's verdict where it is
/// rather than painting over a placement by hand.
pub fn sight_observation(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    observation: usize,
    pixel: [f64; 2],
) -> Result<(EditableTrack, SightReport), TrackEditError> {
    if !pixel.iter().all(|c| c.is_finite()) {
        return Err(TrackEditError::BadPixel(pixel));
    }
    let current = observation_at(track, observation)?;
    let was = current.site();
    let image = current.image;
    let shape = current.shape();
    let (clamped_from, pixel) = clamped_to_view(edited, image, pixel);

    let mut next = track.clone();
    // The bitmap of a track whose reference observation is sighted elsewhere
    // is that observation's render at its old keypoint, so it goes; the
    // observation stays on the track, and so does the reference. Every score
    // read against that bitmap goes with it. A bitmap for judging names no
    // row and can be this observation's tile, so it goes as well.
    let mut stale = false;
    if let Stage::Track(payload) = &mut next.stage {
        let named = payload.reference == Some(observation) || payload.bitmap_for_judging;
        if named && payload.bitmap.is_some() {
            payload.drop_stale_bitmap();
            stale = true;
        }
    }
    if stale {
        clear_row_scores(&mut next, Unmeasured::NoBitmap);
    }
    let target = &mut next.observations[observation];
    match track.stage {
        Stage::Track(_) => {
            target.track = Some(TrackMeasurement {
                keypoint: Some([pixel[0] as f32, pixel[1] as f32]),
                ..TrackMeasurement::default()
            });
        }
        Stage::Cluster(_) => {
            let shape = shape
                .or_else(|| reference_shape(track))
                .unwrap_or([[1.0, 0.0], [0.0, 1.0]]);
            target.cluster = Some(ClusterMeasurement::from_seed(pixel, shape));
        }
    }
    target.pinned = true;
    let moved_px = was.map(|was| {
        let [du, dv] = match view_of(edited, image) {
            Ok((camera, _)) => camera.pixel_offset(was, pixel),
            Err(_) => [pixel[0] - was[0], pixel[1] - was[1]],
        };
        du.hypot(dv)
    });
    Ok((
        next,
        SightReport {
            observation,
            image,
            was,
            pixel,
            moved_px,
            changed: moved_px.is_none_or(|px| px > NO_EFFECT_PX),
            clamped_from,
        },
    ))
}

/// What one resize did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResizeReport {
    /// The observation whose outline was dragged, for
    /// [`resize_patch_to_pixel`] read through [`Viewpoint::Observation`]; the
    /// resize is of the one patch either way, and this says which sighting's
    /// view of it the size was named in. `None` for [`resize_patch`] and for a
    /// pixel named through [`Viewpoint::Image`].
    pub observation: Option<usize>,
    /// The image the pixel was in, for [`resize_patch_to_pixel`].
    pub image: Option<u32>,
    /// The patch's new half-length: scene units at the track stage, and the
    /// half-width along `u` in that image's own pixels at the cluster stage.
    pub half: f64,
    /// What it was, in the same unit.
    pub was: f64,
    /// Whether anything changed: a half-length within `NO_EFFECT_FRACTION` of
    /// the one the patch already had is the size it already had.
    pub changed: bool,
    /// The pixel the dragged edge's midpoint was put under, after the clamp.
    /// `None` for [`resize_patch`], which names a size and no pixel.
    pub pixel: Option<[f64; 2]>,
    /// The pixel that was asked for, when it sat off the photograph and was
    /// brought inside it. Always `None` for [`resize_patch`], which names a size
    /// and no pixel.
    pub clamped_from: Option<[f64; 2]>,
}

/// Whether two lengths in the same unit are the same length, to the tolerance a
/// no-effect step is judged by.
///
/// The tolerance is a fraction of the length itself, so it says the same thing
/// about a patch a millimetre across and one a kilometre across. A zero or
/// non-finite `was` leaves the comparison exact, there being no scale to take a
/// fraction of.
fn same_length(value: f64, was: f64) -> bool {
    let scale = was.abs();
    if scale == 0.0 || !scale.is_finite() {
        return value == was;
    }
    (value - was).abs() <= NO_EFFECT_FRACTION * scale
}

/// Resize the track's patch to `half_length` along **both** of its axes,
/// holding the centre when `moved_edge` is `None` and the far edge when it
/// names one.
///
/// One scalar rather than two, because a patch is square: the half-vector pair
/// a `.sfmr` stores and every kernel that renders a tile reads has
/// `|u| == |v|`, and the grid the tile is sampled on is square with it
/// (`specs/core/patch/patch-cloud.md`). A resize that moved one axis alone
/// would make the patch a rectangle sampled as a square, which is a stretched
/// template rather than a larger one.
///
/// **`moved_edge` says what becomes of the sightings**, which is why it is a
/// parameter of the step rather than a convenience left to the caller:
///
/// - `None` moves **both** edges about a held centre. The centre does not
///   move, so no keypoint does, and only a sighting never localized is placed,
///   at the centre's projection, as under every patch step: this is the form a
///   caller that knows the size it wants asks for.
/// - `Some(edge)` moves that edge and holds the **opposite** one, which is the
///   gesture -- a person pulling an edge expects the other three where the
///   geometry puts them, not the far edge running away. The centre therefore
///   moves by `half_length - was` along that edge's own direction, and every
///   keypoint is carried by that displacement in 3D, exactly as a
///   translation's are ([`translate_patch`]). Nothing is pinned. A
///   **bearing** (`w == 0`) is handled by renormalizing the moved centre and
///   dividing the half-length by the same factor, which leaves every corner the
///   same direction and so holds the far edge there too.
///
/// **What the resize invalidates is cleared.** The patch bitmap is a tile
/// rendered over the old square, so a patch of another size no longer
/// has a picture; and every track measurement but its keypoint was read over
/// that square, so what is kept is where each sighting sits and what is dropped
/// is every number about it. An [`evaluate`](super::evaluate::evaluate)
/// restores them, and the next [`fit`](super::fit::fit) renders a new bitmap at
/// the size the patch now has.
///
/// A cluster is refused: there is no world geometry to give a world half-length
/// to. [`resize_patch_to_pixel`] is the form that spans both stages.
pub fn resize_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    half_length: f64,
    moved_edge: Option<Edge>,
) -> Result<(EditableTrack, ResizeReport), TrackEditError> {
    if !half_length.is_finite() || half_length <= 0.0 {
        return Err(TrackEditError::BadSize(half_length));
    }
    let patch = patch_frame_of(track)?;
    let was = patch.half_extent[0];
    let unchanged = ResizeReport {
        observation: None,
        image: None,
        half: was,
        was,
        changed: false,
        pixel: None,
        clamped_from: None,
    };
    if same_length(half_length, patch.half_extent[0])
        && same_length(half_length, patch.half_extent[1])
    {
        return Ok((track.clone(), unchanged));
    }

    let Some(edge) = moved_edge else {
        // Both edges move about a held centre, so no keypoint moves: only a
        // sighting never localized is placed, at the centre's projection.
        let mut next = track.clone();
        {
            let (_, patch) = track_payload_mut(&mut next);
            patch.half_extent = [half_length, half_length];
        }
        follow_centre(
            &mut next,
            edited,
            patch,
            Vector3::zeros(),
            patch.center,
            &[],
        );
        return Ok((
            next,
            ResizeReport {
                half: half_length,
                changed: true,
                ..unchanged
            },
        ));
    };

    let direction = match edge.axis() {
        Axis::U => patch.u_axis,
        Axis::V => patch.v_axis,
    } * edge.sign();
    let displacement = direction * (half_length - was);
    let mut center = patch.center + displacement;
    // A direction patch's centre is a unit bearing and its half-extents are
    // stated against one, so the moved centre is renormalized and the
    // half-length divided by the same factor. Scaling a bearing and its tangent
    // patch frame together leaves every corner the same direction, which is what keeps
    // the far edge exactly where it was.
    let scale = if patch.w == 0.0 {
        let norm = center.coords.norm();
        if norm <= 1e-12 {
            return Err(TrackEditError::BadSize(half_length));
        }
        center = Point3::from(center.coords / norm);
        norm
    } else {
        1.0
    };
    let half = half_length / scale;

    let mut next = track.clone();
    {
        let (position, patch) = track_payload_mut(&mut next);
        patch.center = center;
        patch.half_extent = [half, half];
        // The track's coordinate is the patch's centre in both representations:
        // a world point at `w = 1`, and the unit bearing itself at `w = 0`.
        // Letting the two drift apart would commit a direction the outline has
        // already left.
        *position = Some(center);
    }
    follow_centre(&mut next, edited, patch, displacement, center, &[]);
    Ok((
        next,
        ResizeReport {
            half,
            changed: true,
            ..unchanged
        },
    ))
}

/// Resize the patch by putting one edge of the outline drawn from `viewpoint`
/// under `pixel`, with the **opposite edge left where it is**.
///
/// This is the gesture: a person grabs an edge of the square they can see and
/// pulls it, and what they expect is the edge under the pointer and the other
/// three where the geometry puts them, not the patch breathing about its
/// centre with the far edge running away. So the arithmetic is the one that
/// holds the far edge still. With the dragged edge at `+h` from the centre and
/// the far one at `-h`, and the pointer naming the offset `p` along the dragged
/// direction, the new half-length is `(p + h) / 2` and the centre moves by
/// `h' - h` along that direction: the far edge stays at `-h` and the dragged
/// one lands on `p`.
///
/// **The one step that spans both stages**, because a pixel is meaningful at
/// either where a world half-length is not: a cluster has no geometry to state
/// a world size against, and an edge under a pointer is a size all the same.
///
/// **The square the pointer is read against is the patch as that photograph
/// sees it.** At the track stage, from a [`Viewpoint::Observation`] that is the
/// patch slid onto the sighting's keypoint's ray
/// (`OrientedPatch::anchored_at_keypoint`), and from a [`Viewpoint::Image`] it
/// is the patch as it stands. The pointer's ray meets that square's plane, which
/// is parallel to the patch's own, and the offset of the meeting along the
/// dragged edge's axis, read from that square's centre, is what gives the
/// half-length [`resize_patch`] is then handed with this edge as its
/// `moved_edge`, so the patch's centre moves by the edge's shift and the track's
/// position follows it. Every keypoint is carried with the patch in 3D
/// (`OrientedPatch::carried_slide_center`), and the half-length is solved so
/// that the dragged edge of the sighting's carried slid square lands under the
/// pointer along the dragged direction; across it, the change of the line of
/// sight leaves a part of a pixel at most. Nothing is pinned.
///
/// At the **cluster stage** there is no geometry, so the same arithmetic runs
/// in that image's pixels: the sighting's affine shape is scaled by one scalar,
/// which preserves whatever anisotropy the detector read at the keypoint, and
/// the sighting moves by half the change along the dragged edge's own
/// direction, which is what holds the far edge of the parallelogram still. Only
/// that observation is touched, so the cluster stage takes a
/// [`Viewpoint::Observation`] and refuses a [`Viewpoint::Image`] as the wrong
/// stage: an image with no sighting there has no parallelogram to drag.
pub fn resize_patch_to_pixel(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    viewpoint: Viewpoint,
    edge: Edge,
    pixel: [f64; 2],
) -> Result<(EditableTrack, ResizeReport), TrackEditError> {
    if !pixel.iter().all(|c| c.is_finite()) {
        return Err(TrackEditError::BadPixel(pixel));
    }
    match (&track.stage, viewpoint) {
        (Stage::Track(_), _) => {
            let pointed = pointed_at(track, edited, viewpoint, pixel)?;
            let patch = patch_frame_of(track)?;
            let direction = match edge.axis() {
                Axis::U => patch.u_axis,
                Axis::V => patch.v_axis,
            } * edge.sign();
            // With the dragged edge at `+h` from the centre and the far one at
            // `-h`, a pointer naming the offset `p` along the dragged direction
            // puts the far edge back at `-h` and the dragged one on `p` exactly
            // when the new half-length is `(p + h) / 2`.
            let was = patch.half_extent[0];
            let mut half_length = (pointed.offset.dot(&direction) + was) / 2.0;
            // Through a sighting, the dragged edge of that sighting's carried
            // slid square (`OrientedPatch::carried_slide_center`) is put on the
            // pointer: the centre moves by `h' − h` along the dragged
            // direction, which changes the line of sight a little, so the
            // half-length is corrected by Newton steps on how far, along the
            // dragged direction, the pointer meets the carried square's plane
            // beyond its edge, the derivative read by a difference. One length
            // sets the edge along the dragged direction only; across it the
            // change of the line of sight leaves a part of a pixel at most.
            if let Some(site) = pointed.site {
                let (camera, cam_from_world) = view_of(edited, pointed.image)?;
                let beyond = |half: f64| {
                    let carried = patch.carried_slide_center(
                        &camera,
                        &cam_from_world,
                        site,
                        direction * (half - was),
                    )?;
                    let mut square = patch.clone();
                    square.center = carried;
                    let at =
                        square.keypoint_plane_offset(&camera, &cam_from_world, pointed.pixel)?;
                    Some(at.dot(&direction) - half)
                };
                let step = CARRY_STEP * was.abs();
                for _ in 0..CARRY_ITERATIONS {
                    let (Some(left), Some(ahead)) =
                        (beyond(half_length), beyond(half_length + step))
                    else {
                        break;
                    };
                    let slope = (ahead - left) / step;
                    if !(slope.is_finite() && slope.abs() > 1e-12) {
                        break;
                    }
                    let change = -left / slope;
                    half_length += change;
                    if change.abs() <= CARRY_TOLERANCE * was.abs() {
                        break;
                    }
                }
            }
            let (next, mut report) = resize_patch(track, edited, half_length, Some(edge))?;
            // The step itself knows nothing of photographs; what the gesture
            // adds is which view it was named in and where in it.
            report.observation = viewpoint.observation();
            report.image = Some(pointed.image);
            report.pixel = Some(pointed.pixel);
            report.clamped_from = pointed.clamped_from;
            Ok((next, report))
        }
        (Stage::Cluster(_), Viewpoint::Image(_)) => Err(TrackEditError::WrongStage {
            wanted: StageKind::Track,
            is: StageKind::Cluster,
        }),
        (Stage::Cluster(payload), Viewpoint::Observation(observation)) => {
            let current = observation_at(track, observation)?;
            let image = current.image;
            let site = current
                .site()
                .ok_or(TrackEditError::NoPlace { observation })?;
            let (clamped_from, pixel) = clamped_to_view(edited, image, pixel);
            let radius = payload.radius;
            let shape = current
                .shape()
                .ok_or(TrackEditError::NoPlace { observation })?;
            let det = shape[0][0] * shape[1][1] - shape[0][1] * shape[1][0];
            if det.abs() < MIN_ABS_DET {
                return Err(TrackEditError::BadShape(shape));
            }
            // The pointer's offset from the sighting, written in the shape's own
            // two columns: one coefficient per axis, in keypoint-frame units.
            let camera = view_of(edited, image).ok().map(|(camera, _)| camera);
            let [dx, dy] = match &camera {
                Some(camera) => camera.pixel_offset(site, pixel),
                None => [pixel[0] - site[0], pixel[1] - site[1]],
            };
            let along = match edge.axis() {
                Axis::U => (shape[1][1] * dx - shape[0][1] * dy) / det,
                Axis::V => (-shape[1][0] * dx + shape[0][0] * dy) / det,
            } / (radius * edge.sign());
            let scale = (along + 1.0) / 2.0;
            if !scale.is_finite() || scale <= 0.0 {
                return Err(TrackEditError::BadSize(scale));
            }
            if same_length(scale, 1.0) {
                let was = half_width_px(shape, radius);
                return Ok((
                    track.clone(),
                    ResizeReport {
                        observation: Some(observation),
                        image: Some(image),
                        half: was,
                        was,
                        changed: false,
                        pixel: Some(pixel),
                        clamped_from,
                    },
                ));
            }
            // From the centre to the dragged edge's midpoint, in pixels.
            let column = match edge.axis() {
                Axis::U => [shape[0][0], shape[1][0]],
                Axis::V => [shape[0][1], shape[1][1]],
            };
            let reach = [
                column[0] * radius * edge.sign(),
                column[1] * radius * edge.sign(),
            ];
            let position = [
                site[0] + reach[0] * (scale - 1.0),
                site[1] + reach[1] * (scale - 1.0),
            ];
            // Back into a panorama's image where the move crossed its seam.
            let position = match &camera {
                Some(camera) => camera.pixel_beside([0.5 * f64::from(camera.width), 0.0], position),
                None => position,
            };
            let scaled = [
                [shape[0][0] * scale, shape[0][1] * scale],
                [shape[1][0] * scale, shape[1][1] * scale],
            ];
            let was = half_width_px(shape, radius);
            let mut next = track.clone();
            next.observations[observation].cluster =
                Some(ClusterMeasurement::from_seed(position, scaled));
            Ok((
                next,
                ResizeReport {
                    observation: Some(observation),
                    image: Some(image),
                    half: half_width_px(scaled, radius),
                    was,
                    changed: true,
                    pixel: Some(pixel),
                    clamped_from,
                },
            ))
        }
    }
}

/// What one translation of the patch did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranslateToPixelReport {
    /// The observation whose image the pointer named, or `None` for a pixel
    /// named through [`Viewpoint::Image`].
    pub observation: Option<usize>,
    /// The image the pixel was in.
    pub image: u32,
    /// Where the pointer's square now sits in it: the dragged sighting for an
    /// observation, the centre's projection for an image.
    pub pixel: [f64; 2],
    /// Where the centre now stands. A unit bearing for a direction patch.
    pub center: Point3<f64>,
    /// How far it moved, in scene units.
    pub moved: f64,
    /// How many sightings the moved centre projects into, and so how many
    /// keypoints were written.
    pub placed: usize,
    /// Whether anything changed: a centre that moved by less than
    /// `NO_EFFECT_FRACTION` of the patch's own half-length is a centre that
    /// stayed where it was.
    pub changed: bool,
    /// The pixel that was asked for, when it sat off the photograph and was
    /// brought inside it. `None` for a pixel that named a place on the picture.
    pub clamped_from: Option<[f64; 2]>,
    /// How many of the keypoints written were placed from the cell positions
    /// given, and not carried ([`TranslateReport::from_cells`]).
    pub from_cells: usize,
    /// What became of the cell positions given
    /// ([`TranslateReport::cell_positions`]).
    pub cell_positions: CellPositionsUse,
    /// The observation that named the place the cell positions were read at
    /// ([`TranslateReport::naming`]).
    pub naming: Option<NamingObservation>,
}

/// What became of the masked-plane fit's cell positions a translation was
/// given to place keypoints from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellPositionsUse {
    /// None were given: every keypoint was carried.
    NotGiven,
    /// They were read for the track, and each observation in an image of
    /// the fit with an answer at the place the patch moved to has that
    /// answer as its keypoint. That can be no observation: a place outside
    /// the read square has no answer, and a move too small to change the
    /// track writes no keypoint.
    Used,
    /// They could not be read for the track, or no observation of the track
    /// can name the place, for the reason given, and every keypoint was
    /// carried.
    Ignored(&'static str),
}

/// The observation whose carried keypoint named the place a translation read
/// its cell positions at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NamingObservation {
    /// The observation, by its position in the track's list.
    pub observation: usize,
    /// The image it is in, whose row of the positions the place was found
    /// through.
    pub image: u32,
    /// Whether that image is the one of the fit's reference, the first row
    /// of the positions. `false` for another view of the fit: the one a
    /// drag was through, or the one chosen where the reference's
    /// observation cannot name the place.
    pub reference: bool,
}

/// Why a translation ignores its cell positions where no row of them is of
/// an `in` observation of the track: none is in the image of the fit's
/// reference, and none in the image of another view of the fit.
const NO_IN_OBSERVATION: &str =
    "no `in` observation of this track is in the image of the fit's reference";

/// Why a translation ignores its cell positions where rows of them are of
/// `in` observations of the track and none of those can name the place:
/// none has a keypoint, or the move leaves it with none.
const NO_NAMING_KEYPOINT: &str =
    "no `in` observation of this track in an image of the fit has a keypoint that names the place";

/// Move the patch across its own plane until the square drawn from
/// `viewpoint` has its centre under `pixel`.
///
/// **This moves the patch, not one sighting.** A track-stage track has one
/// patch and every observation is a view of it, so dragging the mark in one
/// photograph is a statement about where that patch is: the centre moves, the
/// half-vectors and the normal are kept, and **every** observation's slid
/// point moves with the patch, so the outline moves in every image at once. That is what makes the gesture worth having: a patch
/// can be slid, turned and sized until it covers the piece of surface a person
/// means, and each photograph shows where it lands.
///
/// The pointer is read against the square drawn in the photograph it was named
/// in. From a [`Viewpoint::Observation`] that is the patch slid onto the
/// sighting's keypoint's ray, and the offset is from the slid centre to where
/// the pointer's ray meets the slid square's plane, so that sighting's keypoint
/// becomes the pixel and its slid square is centred under the pointer. From a
/// [`Viewpoint::Image`] it is read against the patch as it stands, so the
/// patch's own centre lands under the pointer: the gesture of an image the
/// track has no sighting in, where a view from another side can make the
/// patch's place plain. The move is in-plane by construction (a ray-plane
/// meeting minus a point on a plane parallel to the patch's), so the normal and
/// the plane are untouched. **Every** observation's keypoint is carried by the move in 3D, as
/// [`translate_patch`] says.
///
/// **Nothing is pinned.** A translation says where the patch is and not whether
/// any sighting belongs to it, which is what a pin protects from the threshold
/// painting. The measurements go, as they do for a resize: every number beside
/// a keypoint was read at a place the patch has left. The bitmap goes with
/// them.
///
/// A sighting the moved centre no longer projects into is left with no keypoint
/// and [`Unmeasured::NoProjection`] as
/// its reason, which is the truth about it: the patch is no longer in that
/// photograph.
///
/// `cells` are [`translate_patch`]'s. Through a [`Viewpoint::Observation`]
/// that is `in`, in an image of the fit and has a keypoint, the place the
/// cell positions are read at is the pixel in that observation's
/// photograph, so that sighting still lands under the pointer and the fit's
/// other views are placed from it; through any other viewpoint, an `out`
/// observation, one in no image of the fit and one with no keypoint among
/// them, the place is named as [`translate_patch`] names it, by the fit's
/// reference or else by the view that step chooses, and the observation the
/// drag is through is carried onto the pixel. Where no observation can name
/// the place, the positions are ignored as [`translate_patch`] ignores them.
pub fn translate_patch_to_pixel(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    viewpoint: Viewpoint,
    pixel: [f64; 2],
    cells: Option<&MaskedPlaneCellPositions<'_>>,
) -> Result<(EditableTrack, TranslateToPixelReport), TrackEditError> {
    if !pixel.iter().all(|c| c.is_finite()) {
        return Err(TrackEditError::BadPixel(pixel));
    }
    let pointed = pointed_at(track, edited, viewpoint, pixel)?;
    let patch = patch_frame_of(track)?;
    // The offset lies in the plane by construction, so reading it on the two
    // in-plane axes is the whole of it and the normal part is zero outright.
    let mut offset = pointed.offset;
    // Through a sighting, the move is the one that carries that sighting's
    // slid square (`OrientedPatch::carried_slide_center`) onto the pointer's
    // ray. Moving by the offset carries the slid centre to the pointer to
    // within the change of the line of sight, so the offset is corrected by
    // Newton steps on where the carried centre projects, its derivative along
    // `u` and `v` read by a difference, until it lands on the pixel.
    if let Some(site) = pointed.site {
        let (camera, cam_from_world) = view_of(edited, pointed.image)?;
        let land = |by: Vector3<f64>| {
            patch
                .carried_slide_center(&camera, &cam_from_world, site, by)
                .and_then(|c| camera.project_homogeneous(&cam_from_world, c.coords, patch.w))
        };
        let step = CARRY_STEP * patch.half_extent[0].abs();
        for _ in 0..CARRY_ITERATIONS {
            let (Some(at), Some(at_u), Some(at_v)) = (
                land(offset),
                land(offset + patch.u_axis * step),
                land(offset + patch.v_axis * step),
            ) else {
                break;
            };
            let miss = camera.pixel_offset(pointed.pixel, at);
            if miss[0].hypot(miss[1]) <= CARRY_TOLERANCE_PX {
                break;
            }
            let ju = camera.pixel_offset(at, at_u).map(|d| d / step);
            let jv = camera.pixel_offset(at, at_v).map(|d| d / step);
            let det = ju[0] * jv[1] - jv[0] * ju[1];
            if !det.is_finite() || det.abs() < 1e-300 {
                break;
            }
            let a = -(jv[1] * miss[0] - jv[0] * miss[1]) / det;
            let b = -(-ju[1] * miss[0] + ju[0] * miss[1]) / det;
            offset += patch.u_axis * a + patch.v_axis * b;
        }
    }
    let by = Vector3::new(offset.dot(&patch.u_axis), offset.dot(&patch.v_axis), 0.0);
    let (next, slid) = translate(track, edited, by, cells, viewpoint.observation())?;
    // Where the pointer's square now sits. For a sighting that is its new
    // keypoint, which the move put on the pixel: its slid point was carried by
    // the offset onto the pointer's ray. For the patch as it stands it is the
    // centre, which the move put on the pixel itself.
    let landed = match (viewpoint, pointed.site) {
        (Viewpoint::Observation(observation), Some(_)) if slid.changed => next.observations
            [observation]
            .site()
            .unwrap_or(pointed.pixel),
        (Viewpoint::Observation(_), Some(site)) => site,
        _ => pointed.pixel,
    };
    Ok((
        next,
        TranslateToPixelReport {
            observation: viewpoint.observation(),
            image: pointed.image,
            pixel: landed,
            center: slid.center,
            moved: slid.moved,
            placed: slid.placed,
            changed: slid.changed,
            clamped_from: pointed.clamped_from,
            from_cells: slid.from_cells,
            cell_positions: slid.cell_positions,
            naming: slid.naming,
        },
    ))
}

/// What one translation of the patch did.
///
/// [`TranslateToPixelReport`] without the photograph: a caller that names a
/// displacement names no image and no pixel, so there is nothing to say about
/// either and nothing to have been brought inside a picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranslateReport {
    /// The displacement asked for, on the patch's own axes `[u, v, n]`, in
    /// scene units.
    ///
    /// Reported as it was asked rather than as the unsigned length [`Self::moved`]
    /// is, because the **sign** of the normal part carries meaning: a patch
    /// pushed away from the cameras and one pulled toward them are opposite
    /// answers about how far off it is, and a sentence about the step has to be
    /// able to tell them apart.
    pub by: Vector3<f64>,
    /// Where the centre now stands. A unit bearing for a direction patch.
    pub center: Point3<f64>,
    /// How far it moved, in scene units.
    pub moved: f64,
    /// How many sightings the moved centre projects into, and so how many
    /// keypoints were written.
    pub placed: usize,
    /// Whether anything changed: a centre that moved by less than
    /// `NO_EFFECT_FRACTION` of the patch's own half-length is a centre that
    /// stayed where it was.
    pub changed: bool,
    /// How many of the keypoints written were placed from the cell positions
    /// given, and not carried: the observations in images of the fit with
    /// an answer at the place the patch moved to, less the one whose carried
    /// keypoint names that place. `0` unless [`Self::cell_positions`] is
    /// [`CellPositionsUse::Used`].
    pub from_cells: usize,
    /// What became of the cell positions given.
    pub cell_positions: CellPositionsUse,
    /// The observation whose carried keypoint named the place the cell
    /// positions were read at: the one in the image of the fit's reference,
    /// the one a drag was through, or the view chosen where neither can
    /// name it. `None` unless [`Self::cell_positions`] is
    /// [`CellPositionsUse::Used`]. It is given for a place with no answer
    /// too, and for a move too small to change the track, where it is the
    /// observation whose keypoint would name the place.
    pub naming: Option<NamingObservation>,
}

/// Move the patch by `by`, read on its **own orthonormal axes** `[u, v, n]` in
/// scene units.
///
/// The edit itself, and one step for the two directions a patch can be moved in.
/// [`translate_patch_to_pixel`] reaches it by turning its pixel into an in-plane
/// offset first; the 3D viewer's centre-dot drag names a tangential `by` and its
/// normal-segment drag a normal one. The two were the same five lines with a
/// different displacement -- one taking the tangential part of a vector and the
/// other the normal part -- so they are one step, and a **mixed** `by` is
/// allowed rather than refused: the carry below already takes an arbitrary
/// displacement, so the general translation costs no code where refusing it
/// would cost a variant, a guard and a test.
///
/// `u` and `v` are unit vectors and `half_extent` is stated separately, so `by`
/// is in the world's own units and not in half-lengths: it is the unit every
/// other length in this module is already in.
///
/// **Every sighting's slid point is carried in 3D.** A keypoint marks where its
/// photograph sees the patch's centre, so a gap between the keypoint and the
/// centre's projection means that photograph sees the patch slid across its
/// line of sight until its centre sits on the keypoint's ray, at `q_i`, the
/// point that ray meets the plane through the centre facing that camera
/// (`OrientedPatch::anchored_at_keypoint`). With the displacement
/// `d = by.x u + by.y v + by.z n`, each keypoint becomes `P_i(q_i')`, `P_i`
/// being that image's projection and `q_i'` the slid centre carried with the
/// patch: the slide's move `o_i = q_i − c` kept, less its part along the new
/// line of sight `v_i'` to the moved centre, `q_i' = c + d + o_i − v_i'·(o_i·v_i')`
/// (`OrientedPatch::carried_slide_center`). That point is in the plane facing
/// the camera through the moved centre, so the moved patch slid onto the new
/// keypoint is the carried square exactly. Along the plane the photographs see
/// nearly the same displacement; along the normal they see *different* ones,
/// and that spread is the parallax the old depth was wrong by. A sighting never
/// localized takes `P_i(c')`. A keypoint whose ray the slide refuses (one at or
/// past a right angle to the line of sight) has no `q_i` to carry, and neither
/// does one the carried
/// point no longer projects from; each is left with no keypoint and
/// [`Unmeasured::NoProjection`], which is the truth about it.
///
/// The axes, the normal and the size are untouched. The bitmap and the
/// measurements go, as they do for a resize, and **nothing is pinned**: where the
/// patch is says nothing about whether a sighting belongs to it.
///
/// Two refusals, each attached to the part of `by` that earns it. A **bearing**
/// (`w == 0`) has its moved centre renormalized, which leaves every corner the
/// direction it was, so a tangential `by` is carried like any other; a `by` with
/// a **normal** part is refused as [`TrackEditError::AtInfinity`], a direction
/// patch's normal being its own bearing, so there is no line standing off it to
/// move along. A `by` that is not finite, or whose length is not, is refused as
/// [`TrackEditError::BadDisplacement`], the way a pixel that is not one is
/// refused as [`TrackEditError::BadPixel`]; a moved centre whose squared
/// distance from the origin is not finite is refused as
/// [`TrackEditError::BadPlace`].
///
/// **With `cells`, an observation in an image of the fit is placed where its
/// photograph shows the place the patch moved to.** `cells` are the cell
/// positions of a masked-plane fit of this patch or of one beside it
/// ([`MaskedPlaneFit::cell_positions_view`](super::MaskedPlaneFit::cell_positions_view)):
/// where each view's photograph shows each cell of a square three patch
/// widths across, measured in the photographs. Carrying is right where the
/// surface is the patch's plane and the poses are right; the positions hold
/// where the surface leaves the plane and where a pose is wrong. A row of
/// the positions is matched to the observation in its image, so the
/// observations may have been reordered, removed or added since the fit.
/// The place is named by the `in` observation in the image of the fit's
/// reference: the pixel its keypoint is carried to. Where that observation
/// cannot name it (the track has none there, it is `out`, it has no
/// keypoint, or the move leaves it with none), another view of the fit
/// does, chosen as the fit chooses its reference: of the `in` observations
/// in images of the fit that have a keypoint the move carries to a pixel,
/// the one whose direction from the patch's centre, as the track is given,
/// to its camera is nearest the mean of theirs, ties to the earlier
/// observation. [`TranslateReport::naming`] says which observation named
/// the place. The placed keypoints
/// are only as right as that carried keypoint, since each is where its
/// photograph shows the place that one names. Each other observation
/// in an image of the fit with an answer there
/// ([`MaskedPlaneCellPositions::at_pixel`]) takes it as its keypoint, with
/// the off-photograph rule a carried keypoint has; the naming observation,
/// every observation in no image of the fit and every one with no answer
/// are carried as with no `cells`. The centre, the frame, the verdicts' rule
/// and the measurements are what they are with none.
/// [`TranslateReport::from_cells`] counts the keypoints so placed. Positions
/// that cannot be read for `track` (`MaskedPlaneCellPositions::of_track`
/// says which) place nothing: every keypoint is carried and
/// [`TranslateReport::cell_positions`] is [`CellPositionsUse::Ignored`] with
/// the reason, as the masked-plane normal ignores a per-cell state that does
/// not fit. Only an `in` observation's keypoint names the place, so the
/// positions are ignored in the same way, with a reason of their own, where
/// no row is of an `in` observation, and where none of the `in`
/// observations that rows are of has a keypoint that names it: it was never
/// localized, or the move leaves it with none
/// ([`Unmeasured::NoProjection`]). The projection of the moved centre, which
/// the move gives a sighting never localized, is a pixel from that
/// observation's pose and not from its photograph, and the positions are for
/// where a pose is wrong. With `None` every keypoint is carried.
pub fn translate_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    by: Vector3<f64>,
    cells: Option<&MaskedPlaneCellPositions<'_>>,
) -> Result<(EditableTrack, TranslateReport), TrackEditError> {
    translate(track, edited, by, cells, None)
}

/// [`translate_patch`], with the observation a drag is through, `anchor`:
/// its carried keypoint names the place `cells` are read at where it can
/// ([`naming_of`]), and it is never placed from `cells`.
fn translate(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    by: Vector3<f64>,
    cells: Option<&MaskedPlaneCellPositions<'_>>,
    anchor: Option<usize>,
) -> Result<(EditableTrack, TranslateReport), TrackEditError> {
    let named = [by.x, by.y, by.z];
    if !named.iter().all(|c| c.is_finite()) {
        return Err(TrackEditError::BadDisplacement(named));
    }
    let patch = patch_frame_of(track)?;
    if patch.w == 0.0 && by.z != 0.0 {
        return Err(TrackEditError::AtInfinity);
    }
    let was = patch.center;
    // The whole patch moves by this, which is what makes the gesture a
    // translation: the centre is carried and so is every sighting, rather than
    // the patch being re-seated onto one observation.
    let displacement = patch.u_axis * by.x + patch.v_axis * by.y + patch.normal() * by.z;
    // A drag released where it started, or a call naming no motion at all, is a
    // statement of where the patch is and not a move of it. Judged against the
    // patch's own half-length, because that is the unit the displacement is in;
    // the axes being orthonormal, `by`'s own length is the displacement's.
    let asked = by.norm();
    // Finite components can still make a length that is not: (1e300, 0, 0)
    // squares past f64. A move that long carries the patch out of every
    // distance the bench measures, so it is refused as not a displacement.
    if !asked.is_finite() {
        return Err(TrackEditError::BadDisplacement(named));
    }
    // The observation each row of the positions is of, where they can be
    // read for this track.
    let rows = cells.map(|cells| cells.of_track(track));
    // What becomes of the positions, and the observation that names the
    // place, under a move of the patch to a centre or under none.
    let naming_under = |moved: Option<(Vector3<f64>, Point3<f64>)>| match &rows {
        None => (CellPositionsUse::NotGiven, None),
        Some(Err(why)) => (CellPositionsUse::Ignored(why), None),
        Some(Ok(rows)) => match naming_of(track, edited, patch, rows, anchor, moved) {
            Ok(naming) => (CellPositionsUse::Used, Some(naming)),
            Err(why) => (CellPositionsUse::Ignored(why), None),
        },
    };
    let reported = |naming: Option<Naming>| {
        naming.map(|naming| NamingObservation {
            observation: naming.observation,
            image: track.observations[naming.observation].image,
            reference: naming.row == 0,
        })
    };
    if asked == 0.0 || asked <= NO_EFFECT_FRACTION * patch.half_extent[0].abs() {
        let (cell_positions, naming) = naming_under(None);
        let unchanged = TranslateReport {
            by,
            center: was,
            moved: 0.0,
            placed: 0,
            changed: false,
            from_cells: 0,
            cell_positions,
            naming: reported(naming),
        };
        return Ok((track.clone(), unchanged));
    }
    let mut center = was + displacement;
    if !center.coords.norm_squared().is_finite() {
        return Err(TrackEditError::BadPlace([center.x, center.y, center.z]));
    }
    // A direction patch's centre is a unit bearing, which is what rendering and
    // the half-extents are stated against; the corner directions are unchanged
    // by the renormalization, so the patch keeps its size.
    if patch.w == 0.0 {
        let norm = center.coords.norm();
        if norm <= 1e-12 {
            return Err(TrackEditError::BadPlace([center.x, center.y, center.z]));
        }
        center = Point3::from(center.coords / norm);
    }

    let mut next = track.clone();
    {
        let (position, moved) = track_payload_mut(&mut next);
        moved.center = center;
        // The coordinate is the centre in both representations: a world point at
        // `w = 1`, the unit bearing at `w = 0`.
        *position = Some(center);
    }
    let (cell_positions, naming) = naming_under(Some((displacement, center)));
    let from_cells = match (cells, &rows, naming) {
        (Some(cells), Some(Ok(rows)), Some(naming)) => {
            keypoints_from_cells(track, cells, rows, naming, anchor)
        }
        _ => Vec::new(),
    };
    let (placed, from_cells) =
        follow_centre(&mut next, edited, patch, displacement, center, &from_cells);
    Ok((
        next,
        TranslateReport {
            by,
            center,
            moved: (center - was).norm(),
            placed,
            changed: true,
            from_cells,
            cell_positions,
            naming: reported(naming),
        },
    ))
}

/// The keypoint each observation of `track` takes from `cells` at the place
/// `naming` names: `None` for an observation that is carried. `rows` is the
/// observation each row of `cells` is of
/// (`MaskedPlaneCellPositions::of_track`).
///
/// The place is the pixel the naming observation's keypoint is carried to,
/// in that observation's photograph ([`naming_of`]). The naming observation
/// is carried, so it keeps
/// the pixel that names the place, `anchor` is carried, so the sighting a
/// drag is through stays under the pointer, and every other observation a
/// row is of takes that row's answer there. No
/// answer at all where the naming observation's row has no place for the
/// pixel ([`MaskedPlaneCellPositions::at_pixel`]): every keypoint is then
/// carried, and no other row is tried for the place.
fn keypoints_from_cells(
    track: &EditableTrack,
    cells: &MaskedPlaneCellPositions<'_>,
    rows: &[Option<usize>],
    naming: Naming,
    anchor: Option<usize>,
) -> Vec<Option<[f64; 2]>> {
    let mut from_cells = vec![None; track.observations.len()];
    let answers = (naming.pixel).and_then(|pixel| cells.at_pixel(naming.row, pixel));
    for (row, answer) in answers.into_iter().flatten().enumerate() {
        let slot = (rows.get(row).copied().flatten())
            .filter(|&observation| row != naming.row && Some(observation) != anchor)
            .and_then(|observation| from_cells.get_mut(observation));
        if let Some(slot) = slot {
            *slot = answer;
        }
    }
    from_cells
}

/// The observation that names the place a translation reads its cell
/// positions at.
#[derive(Debug, Clone, Copy)]
struct Naming {
    /// The row of the positions that is of it.
    row: usize,
    /// The observation, by its position in the track's list.
    observation: usize,
    /// The pixel its keypoint is carried to, which names the place; `None`
    /// under no move, which reads no place.
    pixel: Option<[f64; 2]>,
}

/// The observation of `track` whose carried keypoint names the place a
/// translation reads its cell positions at, under a move of the patch `was`
/// by a displacement to a centre (`moved`, in that order) or under none; or
/// why none can. `rows` is the observation each row of the positions is of
/// (`MaskedPlaneCellPositions::of_track`).
///
/// **Which observations can name the place.** One a row is of, that is
/// `in`, and has a keypoint the move carries to a pixel. An `out`
/// observation names no place: the track does not take its keypoint for a
/// sighting of the patch. Only a keypoint names it: never the projection of
/// the moved centre that carrying gives a sighting never localized, which is
/// a pixel from that observation's pose and not from its photograph. A
/// keypoint the move does not carry to a pixel (the slide refuses its ray,
/// its carried point does not project, or the reconstruction cannot name its
/// image) is one the move leaves the observation without. Under no move, a
/// keypoint is enough.
///
/// **Which of them does.** `anchor`, the observation a drag is through,
/// where it can, so that the sighting under the pointer names the place.
/// Else the observation of the first row, the fit's reference. Else the one
/// the masked fit's rule for its reference picks among the rest
/// (`reference_among`): each one's unit direction from the patch's centre,
/// as the track is given, to its camera's centre is taken, and the one
/// nearest the mean of those directions is chosen, the patch's normal
/// standing in for a mean that cancels, ties to the earlier observation of
/// the track. As in the fit, a view with no such direction (its camera is at
/// the centre, or the reconstruction cannot name its image) is not chosen.
/// From a patch at infinity every camera lies along the same direction, the
/// reverse of its bearing, so the earliest such observation is chosen.
fn naming_of(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    was: &OrientedPatch,
    rows: &[Option<usize>],
    anchor: Option<usize>,
    moved: Option<(Vector3<f64>, Point3<f64>)>,
) -> Result<Naming, &'static str> {
    // The `in` observation a row is of.
    let held = |row: usize| {
        let observation = rows.get(row).copied().flatten()?;
        let of = track.observations.get(observation)?;
        (of.verdict == Verdict::In).then_some((observation, of))
    };
    let can_name = |row: usize| {
        let (observation, of) = held(row)?;
        let keypoint = Some(of.track.as_ref()?.keypoint?);
        let pixel = match moved {
            Some((displacement, centre)) => {
                let (camera, pose) = view_of(edited, of.image).ok()?;
                Some(carried_keypoint(
                    &camera,
                    &pose,
                    was,
                    keypoint,
                    displacement,
                    centre,
                )?)
            }
            None => None,
        };
        Some(Naming {
            row,
            observation,
            pixel,
        })
    };
    let dragged = anchor
        .and_then(|anchor| rows.iter().position(|&of| of == Some(anchor)))
        .and_then(can_name);
    if let Some(naming) = dragged.or_else(|| can_name(0)) {
        return Ok(naming);
    }
    // The other views that can name it, in the track's order, which is the
    // order the fit reads its views in and breaks ties by.
    let mut others: Vec<Naming> = (1..rows.len()).filter_map(can_name).collect();
    others.sort_by_key(|naming| naming.observation);
    let direction = |naming: &Naming| {
        let image = track.observations.get(naming.observation)?.image;
        let (_, pose) = view_of(edited, image).ok()?;
        if was.w == 0.0 {
            // A unit bearing: every camera is the other way along it.
            Some(-was.center.coords)
        } else {
            super::normal::view_direction(was.center, &pose)
        }
    };
    let directions: Vec<Option<Vector3<f64>>> = others.iter().map(direction).collect();
    match super::normal::reference_among(&directions, was.normal()) {
        Some(chosen) => Ok(others[chosen]),
        None if (0..rows.len()).any(|row| held(row).is_some()) => Err(NO_NAMING_KEYPOINT),
        None => Err(NO_IN_OBSERVATION),
    }
}

/// Where a step that moves the patch `was` by `displacement` to `centre`
/// carries one sighting's `keypoint` in its photograph: the slid point
/// carried with the patch, or the projection of `centre` for a sighting
/// never localized. `None` where the keypoint's ray gives no slid point and
/// where the carried point does not project.
fn carried_keypoint(
    camera: &crate::camera::CameraIntrinsics,
    cam_from_world: &crate::geometry::RigidTransform,
    was: &OrientedPatch,
    keypoint: Option<[f32; 2]>,
    displacement: Vector3<f64>,
    centre: Point3<f64>,
) -> Option<[f64; 2]> {
    let project = |at: Point3<f64>| camera.project_homogeneous(cam_from_world, at.coords, was.w);
    match keypoint {
        // The slid point, carried with the patch.
        Some(keypoint) => {
            let at = [f64::from(keypoint[0]), f64::from(keypoint[1])];
            was.carried_slide_center(camera, cam_from_world, at, displacement)
                .and_then(project)
        }
        // Never localized, so there is no slid point.
        None => project(centre),
    }
}

/// Where a pixel named from one [`Viewpoint`] meets the square drawn there.
struct Pointed {
    /// The image the pixel is in.
    image: u32,
    /// The sighting the square is anchored on, for a [`Viewpoint::Observation`].
    site: Option<[f64; 2]>,
    /// The pixel read, after the clamp to the photograph.
    pixel: [f64; 2],
    /// The pixel asked for, when the clamp moved it.
    clamped_from: Option<[f64; 2]>,
    /// The in-plane offset from the drawn square's centre of where the pointer
    /// meets the plane, read as described at [`pointed_at`].
    offset: Vector3<f64>,
}

/// The in-plane offset a pointer named, from the centre of the square drawn in
/// its photograph.
///
/// The one reduction of a pixel gesture to the step behind it, which both
/// [`translate_patch_to_pixel`] and [`resize_patch_to_pixel`] make. Through an
/// observation the square is the patch slid onto the sighting's keypoint's ray
/// (`OrientedPatch::anchored_at_keypoint`), the square the view's tile is cut
/// through and the viewer draws; in an image named as such it is the patch as
/// it stands. The pointer's ray meets the square's plane, which is parallel to
/// the patch's own, and the meeting less the square's centre is the offset. Both steps want exactly that out of it: a slide moves
/// the centre by the offset, which carries the sighting's slid point onto the
/// pointer's ray, and a resize reads the offset along the dragged edge's axis.
/// A keypoint whose ray the slide refuses names no square to read against, and
/// neither does a pointer whose ray cannot meet the square's plane in front of
/// the camera; both are refused as [`TrackEditError::NoProjection`].
fn pointed_at(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    viewpoint: Viewpoint,
    pixel: [f64; 2],
) -> Result<Pointed, TrackEditError> {
    let (image, site) = match viewpoint {
        Viewpoint::Observation(observation) => {
            let current = observation_at(track, observation)?;
            let site = current
                .site()
                .ok_or(TrackEditError::NoPlace { observation })?;
            (current.image, Some(site))
        }
        Viewpoint::Image(image) => (image, None),
    };
    let patch = patch_frame_of(track)?;
    let (camera, cam_from_world) = view_of(edited, image)?;
    let (clamped_from, pixel) = clamp_to_photograph(&camera, pixel);
    let refused = || TrackEditError::NoProjection { viewpoint };
    // The square drawn in this photograph: the patch slid onto the sighting's
    // keypoint's ray for an observation, and the patch as it stands for an
    // image named as such.
    let slid;
    let square = match site {
        Some(site) => {
            slid = patch
                .anchored_at_keypoint(&camera, &cam_from_world, site)
                .ok_or_else(refused)?;
            &slid
        }
        None => patch,
    };
    let offset = square
        .keypoint_plane_offset(&camera, &cam_from_world, pixel)
        .ok_or_else(refused)?;
    Ok(Pointed {
        image,
        site,
        pixel,
        clamped_from,
        offset,
    })
}

/// The observation a tilt stopped [`MAX_TILT_DEG`] short of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub struct TiltStop {
    /// The observation, by its position in the track's list.
    pub observation: usize,
    /// The image it is in, which is what a sentence about the stop names.
    pub image: u32,
}

/// What one tilt of the patch did.
///
/// [`TranslateReport`]'s companion for the other gesture no photograph can
/// name. What was asked for and what happened are separate fields here, because
/// the two part company whenever an observation's own view of the patch cuts
/// the turn short, and a caller has to be able to say so.
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Values)]
pub struct TiltReport {
    /// How far the patch turned, in degrees, and never negative: a rotation's
    /// angle is read about its own axis, and the axis is chosen by the turn.
    pub degrees: f64,
    /// The outward normal the caller asked for, as a unit vector. Reported
    /// whether or not it was reached, so a stopped tilt can name what it was
    /// aimed at and a no-effect sentence what was meant.
    #[value(with = crate::bench::value_forms::vector3)]
    pub asked: Vector3<f64>,
    /// The outward normal the patch now shows.
    #[value(with = crate::bench::value_forms::vector3)]
    pub normal: Vector3<f64>,
    /// The observation whose [`MAX_TILT_DEG`] cap stopped the turn short, or
    /// `None` for a turn that reached `asked`.
    ///
    /// One `Option` over the pair rather than two beside each other: "it was
    /// stopped" and "by this observation" are the same fact, and nothing should
    /// be able to carry one without the other.
    pub stopped: Option<TiltStop>,
    /// How many sightings the turned patch projects into, and so how many
    /// keypoints were written. Zero for a step that changed nothing.
    pub placed: usize,
    /// Whether anything changed: a turn under `NO_EFFECT_RAD` is no turn, the
    /// same bar in the same unit [`spin_patch`] holds a spin to.
    pub changed: bool,
}

/// Turn the patch about its centre, by the least rotation, toward the outward
/// normal `normal`, stopping [`MAX_TILT_DEG`] from any observation's camera.
///
/// The second edit no photograph can name, and the 3D viewer's arrowhead drag:
/// a sighting says which ray the patch lies along and nothing about which way
/// the surface under it faces, so the patch's orientation is settled out in the
/// world where the patch frame can be seen against the geometry around it.
///
/// **The rotation is the least one** taking the normal the patch shows to
/// `normal`, the rotation about `n_old x n_new`, and the report states the
/// angle of the arc walked rather than the rotation's own reading of itself.
/// `u` and `v` are both carried
/// by it, so a tilt adds no spin about the normal: spin is
/// [`spin_patch`]'s. Where the two normals are collinear there is no such
/// rotation to speak of -- at zero none is needed, and at a half turn every
/// rotation about an axis in the patch frame's plane is equally least -- and the
/// patch frame's own `u` is taken as the direction the arc leaves in, which holds `v`
/// and reverses `u` and `n`.
///
/// **The centre and the half-lengths do not move, and so no keypoint does.** A
/// keypoint marks where its photograph sees the patch's centre, and the turn
/// leaves the centre where it was, so each photograph still sees it at the same
/// pixel: it sees the turned patch slid onto the same ray. A sighting never
/// localized takes the centre's projection, as under every patch step.
///
/// **The turn stops [`MAX_TILT_DEG`] from any observation.** With `e_i` the
/// unit vector from the centre to observation `i`'s camera centre, a normal is
/// allowed when the angle between it and `e_i` is at most that, for every
/// observation, whatever its verdict. The step walks the great arc from the
/// current normal toward `normal` and stops at the last allowed normal on it,
/// so a caller held against the limit traces the edge of what the existing
/// sightings can see. An observation **already** past the cap before the turn
/// constrains nothing, since otherwise a track that starts outside the region
/// could not be turned back into it.
///
/// The bitmap and the measurements go, as they do for a resize, and nothing is
/// pinned: which way the patch faces says nothing about whether a sighting
/// belongs to it.
///
/// A **track at infinity** is refused as [`TrackEditError::AtInfinity`], a
/// direction patch's normal being its own bearing; a `normal` that is not a
/// finite direction is refused as [`TrackEditError::BadNormal`].
pub fn tilt_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    normal: Vector3<f64>,
) -> Result<(EditableTrack, TiltReport), TrackEditError> {
    let TiltArc {
        asked,
        patch_frame,
        was,
        perp,
        phi,
        stopped,
    } = tilt_arc(track, edited, normal)?;

    let unchanged = TiltReport {
        degrees: phi.to_degrees(),
        asked,
        normal: was,
        stopped,
        placed: 0,
        changed: false,
    };
    if phi <= NO_EFFECT_RAD {
        return Ok((track.clone(), unchanged));
    }

    // The least rotation, which is what this step means by a tilt: `phi` about
    // the arc's own axis `was x perp`, a unit vector since `perp` is a unit
    // vector perpendicular to `was`. It is built from the arc rather than
    // from the two normals, as `nalgebra`'s `rotation_between` builds it,
    // because that reads its angle as `acos` of their dot, which for a turn
    // of a few nanoradians rounds to `1.0` (no turn) or a bit over it (`NaN`
    // axes). At the half turn the axis is the arc's too, `perp` being the
    // patch frame's own `u` there.
    let rotation =
        nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(was.cross(&perp)), phi);

    let u = rotation * patch_frame.u_axis;
    let v = rotation * patch_frame.v_axis;
    let mut next = track.clone();
    {
        let (_, turned) = track_payload_mut(&mut next);
        turned.u_axis = u;
        turned.v_axis = v;
    }
    // The centre does not move, so no keypoint does: only a sighting never
    // localized is placed, at the centre's projection.
    let (placed, _) = follow_centre(
        &mut next,
        edited,
        patch_frame,
        Vector3::zeros(),
        patch_frame.center,
        &[],
    );
    Ok((
        next,
        TiltReport {
            normal: u.cross(&v).normalize(),
            placed,
            changed: true,
            ..unchanged
        },
    ))
}

/// How far [`tilt_patch`] would turn `track` toward `normal`, in degrees: the
/// [`TiltReport::degrees`] it would give, with no track built. For a step
/// that judges the turn before it decides whether to make it. Refuses what
/// [`tilt_patch`] refuses.
pub(crate) fn tilt_degrees(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    normal: Vector3<f64>,
) -> Result<f64, TrackEditError> {
    Ok(tilt_arc(track, edited, normal)?.phi.to_degrees())
}

/// The arc a tilt walks: the unit normal asked for, the patch frame and the normal
/// it shows before the turn, the unit in-plane direction the arc leaves that
/// normal in, and how far along it the turn goes, with the observation that
/// stopped it.
struct TiltArc<'t> {
    asked: Vector3<f64>,
    patch_frame: &'t OrientedPatch,
    was: Vector3<f64>,
    perp: Vector3<f64>,
    phi: f64,
    stopped: Option<TiltStop>,
}

/// [`tilt_patch`]'s arc toward `normal`, refusing a `normal` that is not a
/// finite direction and a track at infinity.
fn tilt_arc<'t>(
    track: &'t EditableTrack,
    edited: &EditedReconstruction,
    normal: Vector3<f64>,
) -> Result<TiltArc<'t>, TrackEditError> {
    let named = [normal.x, normal.y, normal.z];
    let length = normal.norm();
    if !named.iter().all(|c| c.is_finite()) || length < MIN_DIRECTION {
        return Err(TrackEditError::BadNormal(named));
    }
    let asked = normal / length;
    let patch_frame = patch_frame_of(track)?;
    if patch_frame.w == 0.0 {
        return Err(TrackEditError::AtInfinity);
    }
    let was = patch_frame.normal();

    // The great arc from the normal the patch shows to the one asked for: its
    // whole length `theta`, and the unit in-plane direction `perp` it leaves
    // `was` in, so the normal part way along it is
    // `was cos(phi) + perp sin(phi)`.
    let along = was.dot(&asked).clamp(-1.0, 1.0);
    let across = asked - was * along;
    // `atan2` of the sine against the cosine rather than `acos` of the cosine
    // alone. Near zero and near the half turn an `acos` loses the angle
    // wholesale -- a turn of a nanoradian leaves the cosine `1.0` to the last
    // bit, and the error in a cosine that *is* resolved lands on the answer
    // divided by its sine -- and the bar a turn of nothing is judged by is a
    // nanoradian. The two-argument form is conditioned the same at every angle.
    let theta = across.norm().atan2(along);
    let perp = if across.norm() > MIN_DIRECTION {
        across.normalize()
    } else {
        // Collinear: at zero the arc has no length and this is never read, and
        // at a half turn no direction is more nearly the least than another.
        patch_frame.u_axis
    };
    let (phi, stopped) = tilt_stop(track, edited, patch_frame.center, was, perp, theta);
    Ok(TiltArc {
        asked,
        patch_frame,
        was,
        perp,
        phi,
        stopped,
    })
}

/// How far along the arc the tilt may go, and the observation that stopped it.
///
/// `theta` is the arc's whole length and `perp` the unit direction it leaves
/// `was` in, so the answer is an angle in `[0, theta]`. Along the arc, one
/// observation's cosine against its own line of sight `e` is
/// `f(phi) = a cos(phi) + b sin(phi)` with `a = was . e` and `b = perp . e`,
/// which is `r cos(phi - psi)` for `r = hypot(a, b)` and `psi = atan2(b, a)`.
/// An observation that constrains at all starts at or above the bar, so
/// `r >= a >= cos(MAX_TILT_DEG) > 0` and `|psi| <= acos(bar / r)`: the curve
/// rises to its peak at `psi` and falls through the bar once, at
/// `psi + acos(bar / r)`, which is the first crossing and so the stop.
fn tilt_stop(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    center: Point3<f64>,
    was: Vector3<f64>,
    perp: Vector3<f64>,
    theta: f64,
) -> (f64, Option<TiltStop>) {
    let bar = MAX_TILT_DEG.to_radians().cos();
    let mut reach = theta;
    let mut stopped = None;
    for (observation, sighting) in track.observations.iter().enumerate() {
        // An observation in an image the reconstruction does not have says
        // nothing about which way the patch may face, as it takes no keypoint.
        let Ok((_, cam_from_world)) = view_of(edited, sighting.image) else {
            continue;
        };
        let to_eye = cam_from_world.inverse_translation_origin() - center;
        let distance = to_eye.norm();
        if !distance.is_finite() || distance < MIN_DIRECTION {
            continue;
        }
        let eye = to_eye / distance;
        let a = was.dot(&eye);
        // Already outside this observation's cap, so it constrains nothing:
        // otherwise a track that starts outside the region could never be
        // turned back into it.
        if a < bar {
            continue;
        }
        let b = perp.dot(&eye);
        let crossing = b.atan2(a) + (bar / a.hypot(b)).clamp(-1.0, 1.0).acos();
        if crossing < reach {
            reach = crossing.max(0.0);
            stopped = Some(TiltStop {
                observation,
                image: sighting.image,
            });
        }
    }
    (reach, stopped)
}

/// What one turn of the patch did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinReport {
    /// How far it turned, in degrees, positive about the outward normal.
    pub degrees: f64,
    /// Whether anything changed: a turn under `NO_EFFECT_RAD` is no turn.
    pub changed: bool,
}

/// Turn the track's patch by `angle_rad` about its own outward normal.
///
/// The axes are rotated as a pair, by a rotation whose axis **is** the patch frame's
/// normal, so both keep their lengths, the patch frame keeps its handedness and the
/// patch keeps the plane and the face it had: what changes is which way up the
/// square sits on that plane, which is what a person turning the outline in the
/// Image Detail panel is saying.
///
/// The centre is untouched, so a turn moves no keypoint: a corner drag spins
/// the square in place while every keypoint stays where it is. A sighting never
/// localized takes the centre's projection, as under every patch step, which is
/// why the step reads the cameras. The stored bitmap and the track
/// measurements are dropped for the reason a resize drops them -- both were
/// read over the square as it stood, and the square has turned under them.
pub fn spin_patch(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    angle_rad: f64,
) -> Result<(EditableTrack, SpinReport), TrackEditError> {
    if !angle_rad.is_finite() {
        return Err(TrackEditError::BadAngle(angle_rad));
    }
    let patch = patch_frame_of(track)?;
    let mut next = track.clone();
    let changed = angle_rad.abs() > NO_EFFECT_RAD;
    if changed {
        {
            let (_, patch_frame) = track_payload_mut(&mut next);
            let axis = nalgebra::Unit::new_normalize(patch_frame.normal());
            let rotation = nalgebra::Rotation3::from_axis_angle(&axis, angle_rad);
            patch_frame.u_axis = rotation * patch_frame.u_axis;
            patch_frame.v_axis = rotation * patch_frame.v_axis;
        }
        // The centre does not move, so no keypoint does: only a sighting never
        // localized is placed, at the centre's projection.
        follow_centre(
            &mut next,
            edited,
            patch,
            Vector3::zeros(),
            patch.center,
            &[],
        );
    }
    Ok((
        next,
        SpinReport {
            degrees: angle_rad.to_degrees(),
            changed,
        },
    ))
}

/// What one hand-set affine shape did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeReport {
    /// The observation whose shape was set.
    pub observation: usize,
    /// The image it is in.
    pub image: u32,
    /// The shape it now carries.
    pub shape: [[f64; 2]; 2],
    /// The patch's half-width along its `u` axis in that image's own pixels at
    /// the cluster's radius, which is `radius * ||column 0||`: the size a
    /// person reads off the outline.
    pub half_px: f64,
    /// What that half-width was.
    pub was_half_px: f64,
    /// Whether anything changed: a shape whose every coefficient is within
    /// `NO_EFFECT_FRACTION` of the one the sighting already carries is the
    /// shape it already carries.
    pub changed: bool,
}

/// Whether two affine shapes are the same shape, to the tolerance a no-effect
/// step is judged by: every coefficient within `NO_EFFECT_FRACTION` of its
/// counterpart, read against the shape's own largest coefficient so the
/// tolerance is in the shape's units.
fn same_shape(shape: [[f64; 2]; 2], was: [[f64; 2]; 2]) -> bool {
    let scale = was
        .iter()
        .flatten()
        .fold(0.0f64, |most, c| most.max(c.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return shape == was;
    }
    shape
        .iter()
        .flatten()
        .zip(was.iter().flatten())
        .all(|(a, b)| (a - b).abs() <= NO_EFFECT_FRACTION * scale)
}

/// Give one cluster-stage observation the affine shape `shape`, by hand.
///
/// The shape is the cluster stage's own convention -- the detector's canonical
/// keypoint frame mapped onto this image's pixels, read over the square
/// `[-r, r]^2` at the cluster's [`ClusterPayload::radius`]. What sets one by
/// hand is a corner drag, which turns the parallelogram about the sighting;
/// the edge drag, which scales it and moves it, is [`resize_patch_to_pixel`],
/// because holding the far edge still is arithmetic the caller should not have
/// to repeat.
///
/// The observation is re-seeded at the place it is already drawn and its
/// refinement is dropped: the ZNCC, the drift and the status were the
/// refinement's answer about the shape it was run at, and this is another
/// shape. The verdict is **not** pinned: a size or a turn is not a ruling on
/// whether the sighting belongs, which is what a pin protects from the
/// painting.
pub fn shape_observation(
    track: &EditableTrack,
    observation: usize,
    shape: [[f64; 2]; 2],
) -> Result<(EditableTrack, ShapeReport), TrackEditError> {
    let det = shape[0][0] * shape[1][1] - shape[0][1] * shape[1][0];
    if !shape.iter().flatten().all(|c| c.is_finite()) || det.abs() < MIN_ABS_DET {
        return Err(TrackEditError::BadShape(shape));
    }
    let radius = match &track.stage {
        Stage::Cluster(payload) => payload.radius,
        Stage::Track(_) => {
            return Err(TrackEditError::WrongStage {
                wanted: StageKind::Cluster,
                is: StageKind::Track,
            })
        }
    };
    let current = observation_at(track, observation)?;
    let image = current.image;
    let was = current.shape();
    let position = current
        .site()
        .ok_or(TrackEditError::NoPlace { observation })?;

    let changed = !was.is_some_and(|was| same_shape(shape, was));
    let mut next = track.clone();
    if changed {
        next.observations[observation].cluster =
            Some(ClusterMeasurement::from_seed(position, shape));
    }
    Ok((
        next,
        ShapeReport {
            observation,
            image,
            shape,
            half_px: half_width_px(shape, radius),
            was_half_px: was.map_or(0.0, |was| half_width_px(was, radius)),
            changed,
        },
    ))
}

/// The patch's half-width along its `u` axis, in the image's own pixels: the
/// first column of `shape` is one keypoint-frame unit in pixels and the patch
/// is `radius` of them.
pub fn half_width_px(shape: [[f64; 2]; 2], radius: f64) -> f64 {
    radius * shape[0][0].hypot(shape[1][0])
}

/// The most corrections a pixel gesture makes so that the sighting it was
/// named through lands under the pointer (see [`translate_patch_to_pixel`]).
/// Each leaves a part of the order of the last squared, so a few reach the
/// arithmetic's last bits.
const CARRY_ITERATIONS: usize = 6;

/// A correction this small, as a fraction of the patch's half-length, ends the
/// iterations of a pixel gesture.
const CARRY_TOLERANCE: f64 = 1e-12;

/// A miss this small, in image px, ends a translation's Newton steps.
const CARRY_TOLERANCE_PX: f64 = 1e-9;

/// The step, as a fraction of the patch's half-length, over which a pixel
/// gesture's Newton steps read their derivative by a difference.
const CARRY_STEP: f64 = 1e-6;

/// How far inside the photograph's edge [`clamp_to_photograph`] puts a pixel it
/// brings in, in px: a millionth of a pixel, far under any reading's precision.
pub const CLAMP_INSET_PX: f64 = 1e-6;

/// One pixel brought inside the photograph it names, with the pixel that was
/// asked for when it had to be brought in.
///
/// A pointer can be dragged past the edge of the picture and a wire call can
/// carry any two finite numbers, and neither is a statement about a place on the
/// photograph: `(-500, -500)` of a 480 px frame names no column and no row, and
/// a patch slid until its centre meets that pixel's ray is flung across the
/// reconstruction. So the target is taken to the nearest pixel of
/// `[0, width) x [0, height)` -- the sensor's own half-open extent, the range
/// [`Unmeasured::OffSensor`] is written
/// against -- and the step reports that it did, so the sentence a person reads
/// says where the patch went and why it is not where they pointed.
///
/// The far end is the largest double **under** the extent rather than the extent
/// itself, because a pixel at the width names a column the sensor does not have.
/// A pixel brought in is put [`CLAMP_INSET_PX`] inside the edge it crossed: the
/// step carries it through the patch and back (a ray, a slide onto it, a
/// projection), which returns it a rounding error to either side, and a pixel
/// on the edge would then land off the photograph as often as on it.
///
/// A panorama goes all the way round, so nothing is past its left or right
/// edge: a pixel there is the one a whole width back, and is not a clamp.
pub fn clamp_to_photograph(
    camera: &crate::camera::CameraIntrinsics,
    pixel: [f64; 2],
) -> (Option<[f64; 2]>, [f64; 2]) {
    let inside = |value: f64, extent: u32| {
        let far = f64::from(extent).next_down().max(0.0);
        if value < 0.0 {
            CLAMP_INSET_PX.min(far)
        } else if value > far {
            (far - CLAMP_INSET_PX).max(0.0)
        } else {
            value
        }
    };
    let named = match camera.x_period() {
        Some(period) if !(0.0..period).contains(&pixel[0]) => {
            [pixel[0].rem_euclid(period), pixel[1]]
        }
        _ => pixel,
    };
    let landed = [
        inside(named[0], camera.width),
        inside(named[1], camera.height),
    ];
    ((landed != named).then_some(pixel), landed)
}

/// [`clamp_to_photograph`] against the camera of the image `observation` is in, and a
/// pass-through for an image the reconstruction no longer has: a missing view is
/// the business of the refusal the step makes next, not of the clamp.
fn clamped_to_view(
    edited: &EditedReconstruction,
    image: u32,
    pixel: [f64; 2],
) -> (Option<[f64; 2]>, [f64; 2]) {
    match view_of(edited, image) {
        Ok((camera, _)) => clamp_to_photograph(&camera, pixel),
        Err(_) => (None, pixel),
    }
}

/// The observation at `observation`, or the refusal a step owes an index past
/// the end of the list.
fn observation_at(
    track: &EditableTrack,
    observation: usize,
) -> Result<&Observation, TrackEditError> {
    track
        .observations
        .get(observation)
        .ok_or(TrackEditError::NoSuchObservation {
            observation,
            observation_count: track.observations.len(),
        })
}

/// The track-stage patch, or the refusal a track-stage step owes a cluster or
/// a track nothing has triangulated.
fn patch_frame_of(track: &EditableTrack) -> Result<&OrientedPatch, TrackEditError> {
    match &track.stage {
        Stage::Track(payload) => payload
            .patch_frame
            .as_ref()
            .ok_or(TrackEditError::NoPatchFrame),
        Stage::Cluster(_) => Err(TrackEditError::WrongStage {
            wanted: StageKind::Track,
            is: StageKind::Cluster,
        }),
    }
}

/// The position and the patch of a track whose payload has already been read
/// as a track stage carrying a patch, for a step that moves the patch.
///
/// The bitmap is dropped here and the reference observation kept: every
/// caller moves the patch, and a bitmap rendered through the old patch frame no
/// longer shows the new one.
fn track_payload_mut(
    track: &mut EditableTrack,
) -> (&mut Option<nalgebra::Point3<f64>>, &mut OrientedPatch) {
    let Stage::Track(payload) = &mut track.stage else {
        unreachable!("the stage was read as a track stage before the clone");
    };
    payload.drop_stale_bitmap();
    let TrackPayload {
        position,
        patch_frame,
        ..
    } = payload;
    (
        position,
        patch_frame
            .as_mut()
            .expect("the patch was read before the clone"),
    )
}

/// Carry every sighting with the patch, and drop every measurement read before
/// the patch moved.
///
/// The rule every step that moves or turns the patch shares. A keypoint marks
/// where its photograph sees the patch's **centre**, so a gap between a keypoint
/// and the centre's projection means that photograph sees the patch slid across
/// its line of sight until its centre sits on the keypoint's ray, at `q_i`, the
/// point that ray meets the plane through the centre facing that camera
/// (`OrientedPatch::anchored_at_keypoint`, read on the patch as it stood,
/// `was`). The slid patch moves with the patch: with `displacement` the
/// centre's move `d`, the keypoint becomes `P_i(q_i')`, `P_i` being that
/// image's projection and `q_i' = c + d + o_i − v_i'·(o_i·v_i')`, `o_i = q_i − c`
/// and `v_i'` the unit direction from the camera to the moved centre
/// (`OrientedPatch::carried_slide_center`). A step that does not move the centre, a
/// tilt, a spin or a resize about the centre, passes a zero `displacement` and
/// moves no keypoint at all, since `q_i` is worked out from the keypoint each
/// time and the keypoint's ray stays where it was. `q_i'` lies in the plane
/// facing the camera through the moved centre, so the moved patch slid onto
/// the new keypoint is centred there exactly: the carried square and the one
/// drawn after the step are one square.
///
/// A sighting that has never been localized has no slid point and takes the
/// projection of `centre`, the only place the patch says it could be. (A
/// **bearing**'s moved centre is renormalized by its step, which is the same
/// direction and so the same pixel; its carried point is `q_i + d`, a
/// direction too.) A
/// keypoint whose ray the slide refuses has no `q_i` to carry, and is left with no keypoint and the reason that says so
/// when the step moves the centre, as is one whose carried point no longer
/// projects; under a still centre it keeps its keypoint.
///
/// **A sighting the step moves off its photograph, or to no pixel at all, is
/// turned `out` and unpinned.** A keypoint is kept, so the row still says where
/// the patch went, but a pixel outside `[0, width) x [0, height)` is no place
/// on the photograph and cannot be committed; a pin, even an `in` one a person
/// set, was a ruling on a place the sighting has left. The step moves a
/// sighting when it changes, drops or first gives its keypoint, or when the
/// centre moves under one never localized. **A sighting the step does not move
/// keeps its verdict and its pin**, whether or not its keypoint is on the
/// photograph: a keypoint under a still centre is kept without reading its
/// image at all, so not even an image the reconstruction cannot name changes
/// that row. A row turned `out` here takes the reference-view restatement a
/// painting gives one.
///
/// **A sighting with an entry in `from_cells` takes that pixel in place of
/// its carried one.** `from_cells` holds, by observation, the keypoints a
/// translation places from a masked-plane fit's cell positions
/// (`keypoints_from_cells`); it is empty for every other step, and an
/// observation past its end has none. Such a sighting is judged against its
/// photograph as a carried one is.
///
/// Returns how many keypoints were written, which is how many photographs still
/// hold the patch, and how many of them came from `from_cells`.
fn follow_centre(
    track: &mut EditableTrack,
    edited: &EditedReconstruction,
    was: &OrientedPatch,
    displacement: Vector3<f64>,
    centre: Point3<f64>,
    from_cells: &[Option<[f64; 2]>],
) -> (usize, usize) {
    let still = displacement == Vector3::zeros();
    let mut placed = 0;
    let mut placed_from_cells = 0;
    let mut turned_out = false;
    for (index, observation) in track.observations.iter_mut().enumerate() {
        let keypoint = observation.track.as_ref().and_then(|m| m.keypoint);
        // The pixel the step leaves this sighting at, and whether that pixel
        // is on the photograph. `None` for the second means the photograph
        // was not read, which only a keypoint the step does not move skips.
        let (landed, on) = match keypoint {
            // The centre has not moved, so neither has the slid point the
            // keypoint's ray meets. Nothing about this sighting is read, so
            // even an image the reconstruction cannot name keeps its keypoint.
            Some(keypoint) if still => {
                (Some([f64::from(keypoint[0]), f64::from(keypoint[1])]), None)
            }
            _ => match view_of(edited, observation.image) {
                Ok((camera, cam_from_world)) => {
                    let pixel = match from_cells.get(index).copied().flatten() {
                        // Where the photograph shows the place the patch
                        // moved to.
                        Some(pixel) => {
                            placed_from_cells += 1;
                            Some(pixel)
                        }
                        None => carried_keypoint(
                            &camera,
                            &cam_from_world,
                            was,
                            keypoint,
                            displacement,
                            centre,
                        ),
                    };
                    (
                        pixel,
                        Some(pixel.is_some_and(|p| on_photograph(&camera, p))),
                    )
                }
                Err(_) => (None, Some(false)),
            },
        };
        // The off-photograph rule judges only a sighting the step moved: one
        // whose keypoint changed, was lost or was first given, or one never
        // localized whose centre moved. A row the step leaves where it was
        // keeps its verdict and its pin, on the photograph or not.
        let moved = match (keypoint, landed) {
            (Some(k), Some(p)) => k != [p[0] as f32, p[1] as f32],
            (None, None) => !still,
            _ => true,
        };
        if moved && on == Some(false) {
            observation.pinned = false;
            if observation.verdict == Verdict::In {
                observation.verdict = Verdict::Out;
                turned_out = true;
            }
        }
        observation.track = Some(match landed {
            Some(pixel) => {
                placed += 1;
                TrackMeasurement {
                    keypoint: Some([pixel[0] as f32, pixel[1] as f32]),
                    ..TrackMeasurement::default()
                }
            }
            None => TrackMeasurement {
                reason: Some(super::track::Unmeasured::NoProjection),
                ..TrackMeasurement::default()
            },
        });
    }
    if turned_out {
        restate_reference_view(track);
    }
    (placed, placed_from_cells)
}

/// Whether `pixel` lies on the photograph: inside `[0, width) x [0, height)`,
/// the sensor's half-open extent that [`Unmeasured::OffSensor`] is written
/// against and that a `.sfmr` file holds every keypoint to.
fn on_photograph(camera: &crate::camera::CameraIntrinsics, pixel: [f64; 2]) -> bool {
    pixel[0] >= 0.0
        && pixel[1] >= 0.0
        && pixel[0] < f64::from(camera.width)
        && pixel[1] < f64::from(camera.height)
}

/// The intrinsics and the pose of one image of the reconstruction.
fn view_of(
    edited: &EditedReconstruction,
    image: u32,
) -> Result<
    (
        crate::camera::CameraIntrinsics,
        crate::geometry::RigidTransform,
    ),
    TrackEditError,
> {
    let image_set = &edited.base.image_set;
    let row = image_set
        .images
        .get(image as usize)
        .ok_or(TrackEditError::NoSuchImage { image })?;
    image_set
        .cameras
        .get(row.camera_index as usize)
        .ok_or(TrackEditError::NoSuchImage { image })?;
    // The image's intrinsics: its camera's with its adjustment applied.
    let camera = image_set.image_intrinsics(image as usize).into_owned();
    let q = row.quaternion_wxyz.quaternion();
    let pose = crate::geometry::RigidTransform::from_wxyz_translation(
        [q.w, q.i, q.j, q.k],
        [
            row.translation_xyz.x,
            row.translation_xyz.y,
            row.translation_xyz.z,
        ],
    );
    Ok((camera, pose))
}

/// What one painting did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThresholdReport {
    /// How many observations the painting turned `in`.
    pub turned_in: usize,
    /// How many it turned `out`.
    pub turned_out: usize,
    /// How many it left alone because their verdict was pinned.
    pub pinned: usize,
    /// How many it left alone because nothing at this stage has measured them.
    pub unmeasured: usize,
    /// Whether any verdict moved. A painting that proposes exactly the verdicts
    /// the track already carries has no effect, and a caller pushes no version
    /// for it.
    pub changed: bool,
}

/// Paint the proposed verdicts from the stored measurements onto the
/// unpinned observations.
///
/// The thresholds propose and the person decides, so this is the step that
/// turns a proposal into verdicts, and it turns only the ones nobody has ruled
/// on by hand. An observation nothing has measured at the track's current stage
/// is left where it is: there is no proposal to apply.
///
/// One `in` per image survives the painting. Where several unpinned
/// observations of one image would pass, the one with the best score takes the
/// `in` and the rest are turned `out`, so the painting can never produce a track
/// that observes an image twice.
///
/// A painting that moves a verdict also brings the reference-view standings
/// into line with the new `in` set: a row turned `out` loses its pair ZNCC,
/// pair ZNCC grid, cell deficit and standing, and the reference-view rule runs
/// again over the rows it last read that are still `in`, from the readings
/// they carry. A row turned `in` has no standing until an evaluation reads it.
/// This is what keeps an evaluation's repaint from leaving an `out` row named
/// as the reference view.
///
/// **A row the reading found off its photograph is unpinned first**, and the
/// painting then turns it `out` (`proposed_verdict`): its keypoint names no
/// place on the photograph, so a commit could not write it, and a pin was a
/// ruling on a place the sighting no longer holds. A row whose ray grazes the
/// patch plane ([`Unmeasured::Grazing`]) is proposed `out` too, but keeps its
/// pin: its keypoint still names a place on the photograph that a commit can
/// write, so the pin still rules on the sighting the person judged.
pub fn apply_thresholds(track: &EditableTrack) -> (EditableTrack, ThresholdReport) {
    let mut report = ThresholdReport {
        turned_in: 0,
        turned_out: 0,
        pinned: 0,
        unmeasured: 0,
        changed: false,
    };
    let stage = track.stage_kind();
    let mut lifted = false;
    let mut unpinned = track.clone();
    for observation in &mut unpinned.observations {
        if observation.pinned && found_off_photograph(observation, stage) {
            observation.pinned = false;
            lifted = true;
        }
    }
    let track = &unpinned;
    let mut next = track.clone();
    for (i, painted) in paint(track, &[]).into_iter().enumerate() {
        let observation = &track.observations[i];
        let Some(verdict) = painted else {
            if observation.pinned {
                report.pinned += 1;
            } else {
                report.unmeasured += 1;
            }
            continue;
        };
        if observation.verdict != verdict {
            match verdict {
                Verdict::In => report.turned_in += 1,
                Verdict::Out => report.turned_out += 1,
            }
        }
        next.observations[i].verdict = verdict;
    }
    let moved = report.turned_in + report.turned_out > 0;
    report.changed = moved || lifted;
    if moved {
        restate_reference_view(&mut next);
    }
    (next, report)
}

/// Whether the track stage's reading found `observation` off its photograph
/// ([`Unmeasured::OffSensor`]).
fn found_off_photograph(observation: &Observation, stage: StageKind) -> bool {
    stage == StageKind::Track
        && observation.track.as_ref().and_then(|m| m.reason) == Some(Unmeasured::OffSensor)
}

/// Whether the track stage's reading found `observation`'s ray grazing the
/// patch plane ([`Unmeasured::Grazing`]).
fn found_grazing(observation: &Observation, stage: StageKind) -> bool {
    stage == StageKind::Track
        && matches!(
            observation.track.as_ref().and_then(|m| m.reason),
            Some(Unmeasured::Grazing { .. })
        )
}

/// The verdict each observation of `track` would take were its own verdict
/// unpinned, or `None` for one nothing at the track's stage has measured.
///
/// For an unpinned observation this is the verdict [`apply_thresholds`] gives
/// it. For a pinned one it is the verdict [`unpin_verdicts`] of that row alone
/// would give it: its bars judged as any other row's are,
/// with the pins of the other observations still standing, so it takes its
/// image's `in` only when no pinned `in` observation of that image holds it
/// and no unpinned observation of that image that the painting takes scores
/// better. It is what the thresholds say about each row whatever the person
/// decided, which is what a viewer shows beside a verdict set by hand to say
/// whether the hand agrees with the bars.
///
/// The pinned row that holds the reference scores `1` against its own render,
/// which says nothing about it. Where unpinning it would move the bitmap to
/// the reference-view rule's pick on another row ([`unpin_verdicts`] reports
/// that as [`UnpinReport::bitmap_pending`]), its entry is `None`: the bars
/// can judge it only against the bitmap that unpin leads to.
pub fn verdicts_if_unpinned(track: &EditableTrack) -> Vec<Option<Verdict>> {
    let painted = paint(track, &[]);
    (0..track.observations.len())
        .map(|i| {
            if track.observations[i].pinned {
                if track.held_reference() == Some(i) && reference_would_move(track, i) {
                    return None;
                }
                paint(track, &[i])[i]
            } else {
                painted[i]
            }
        })
        .collect()
}

/// Whether unpinning row `i` of `track` would move its bitmap: the row holds
/// the reference, and the reference-view rule picks another row.
fn reference_would_move(track: &EditableTrack, i: usize) -> bool {
    let mut unpinned = track.clone();
    unpinned.end_pending_if_held();
    unpinned.observations[i].pinned = false;
    bitmap_target(&unpinned).is_some()
}

/// The verdicts the painting gives, one per observation: `None` for an
/// observation it leaves alone, because its verdict is pinned or nothing at the
/// track's stage has measured it. `unpinned` names pinned observations to
/// judge as though they were not.
///
/// One `in` per image: the images a pinned `in` observation holds are taken
/// first, and the observations the painting may move are judged best score
/// first, so the one that takes an image's one `in` is the one that registered
/// best rather than the one that was added first.
fn paint(track: &EditableTrack, unpinned: &[usize]) -> Vec<Option<Verdict>> {
    let stage = track.stage_kind();
    let movable = |i: usize| !track.observations[i].pinned || unpinned.contains(&i);
    // The images an `in` observation this painting cannot move already holds.
    let mut held: Vec<u32> = (0..track.observations.len())
        .filter(|&i| !movable(i) && track.observations[i].verdict == Verdict::In)
        .map(|i| track.observations[i].image)
        .collect();
    let mut order: Vec<usize> = (0..track.observations.len()).collect();
    order.sort_by(|&a, &b| {
        score(&track.observations[b], stage).total_cmp(&score(&track.observations[a], stage))
    });
    let mut painted = vec![None; track.observations.len()];
    for i in order {
        if !movable(i) {
            continue;
        }
        let observation = &track.observations[i];
        let Some(proposed) = proposed_verdict(observation, stage, &track.thresholds) else {
            continue;
        };
        // An image already spoken for takes no second `in`: the observation is
        // not taken, and the person turns the other one out first.
        painted[i] = Some(
            if proposed == Verdict::In && !held.contains(&observation.image) {
                held.push(observation.image);
                Verdict::In
            } else {
                Verdict::Out
            },
        );
    }
    painted
}

/// The ZNCC the painting ranks an observation by at `stage`, or negative
/// infinity when there is none, so an unmeasured observation sorts last.
fn score(observation: &Observation, stage: StageKind) -> f64 {
    let zncc = match stage {
        StageKind::Cluster => observation.cluster.as_ref().and_then(|m| m.zncc),
        StageKind::Track => observation.track.as_ref().and_then(|m| m.blur_matched_zncc),
    };
    zncc.unwrap_or(f64::NEG_INFINITY)
}

/// What one bar says about one reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarCheck {
    /// The reading clears the bar.
    Pass,
    /// The reading does not clear the bar. A `NaN` reading is one no round
    /// ever produced, and fails every bar it is judged by.
    Fail,
    /// The bar did not judge the reading: the bar is off, or there is no
    /// reading for it to judge. A reading nobody judged clears its bar.
    NotJudged,
}

impl BarCheck {
    /// Judge `reading` by `clears`: a missing reading is not judged and a
    /// `NaN` one fails.
    fn of(reading: Option<f64>, clears: impl Fn(f64) -> bool) -> Self {
        match reading {
            None => BarCheck::NotJudged,
            Some(v) if !v.is_nan() && clears(v) => BarCheck::Pass,
            Some(_) => BarCheck::Fail,
        }
    }
}

/// What each of the five bars of [`Thresholds`] says about one observation,
/// from [`bar_checks`]. Each field is named after the bar that judged it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarChecks {
    /// The whole-patch ZNCC against [`Thresholds::min_zncc`]. Never
    /// [`BarCheck::NotJudged`]: a row without that reading is one nothing has
    /// measured, which has no checks at all.
    pub min_zncc: BarCheck,
    /// The middle ZNCC against [`Thresholds::min_zncc_middle`], not judged
    /// when the bar is off at `0`.
    pub min_zncc_middle: BarCheck,
    /// The observation's own shift against [`Thresholds::max_shift_px`], not
    /// judged at the track stage on a row the keypoint localizer could not
    /// read, which has no shift.
    pub max_shift_px: BarCheck,
    /// The whole tile's ZNCC self-similarity radius against
    /// [`Thresholds::max_zncc_self_similarity_radius`].
    pub max_zncc_self_similarity_radius: BarCheck,
    /// The reprojection error against [`Thresholds::max_projection_error_px`],
    /// not judged at the cluster stage or when the bar is off at `0`.
    pub max_projection_error_px: BarCheck,
}

impl BarChecks {
    /// Every check, in the order the fields are declared.
    fn all(&self) -> [BarCheck; 5] {
        [
            self.min_zncc,
            self.min_zncc_middle,
            self.max_shift_px,
            self.max_zncc_self_similarity_radius,
            self.max_projection_error_px,
        ]
    }

    /// Whether the observation clears every bar: no bar failed it. The
    /// thresholds propose `in` exactly when this holds and the observation's
    /// image is free.
    pub fn clears_every_bar(&self) -> bool {
        self.failed() == 0
    }

    /// How many bars failed the observation.
    pub fn failed(&self) -> usize {
        self.all()
            .iter()
            .filter(|&&check| check == BarCheck::Fail)
            .count()
    }
}

/// What each bar of `thresholds` says about `observation` at `stage`, or
/// `None` when nothing at that stage has measured it, which is when it carries
/// no whole-patch ZNCC: at the track stage, no blur-matched score against the
/// bitmap. A track-stage row the keypoint localizer could not read (no
/// [`seed_shift_px`](super::track::TrackMeasurement::seed_shift_px)) but that
/// has a score is judged by the bars that have readings, and the shift bar,
/// with nothing to read, does not judge it.
///
/// This is the whole of what the thresholds judge a row by, so the verdict
/// they propose and anything that shows a reading as passing or failing its
/// bar come from one computation. The middle bar is off at `0`, and a bar has
/// nothing to judge on a row without its reading, which clears it. The
/// projection bar is off at `0` too. A `NaN`
/// reading fails rather than reading as unmeasured: an observation that was
/// measured and failed is a refusal the person should see.
///
/// The distance the `max_shift_px` bar is judged on is the observation's **own**
/// evidence at either stage -- the drift from its seed at the cluster stage, and
/// [`TrackMeasurement::seed_shift_px`](super::track::TrackMeasurement::seed_shift_px),
/// how far the correlation peak sits from where the sighting is, at the track
/// stage. The distance to the point's projection is the other track-stage
/// distance, and [`Thresholds::max_projection_error_px`] judges it: the
/// reprojection error where the track is triangulated, and
/// [`projection_offset_px`](super::track::TrackMeasurement::projection_offset_px)
/// before it is.
pub fn bar_checks(
    observation: &Observation,
    stage: StageKind,
    thresholds: &Thresholds,
) -> Option<BarChecks> {
    let (zncc, middle, shift, radius, projection) = match stage {
        StageKind::Cluster => {
            let m = observation.cluster.as_ref()?;
            (
                m.zncc?,
                m.zncc_middle,
                m.shift_px,
                m.zncc_self_similarity_radius,
                None,
            )
        }
        StageKind::Track => {
            let m = observation.track.as_ref()?;
            (
                m.blur_matched_zncc?,
                m.blur_matched_zncc_middle,
                m.seed_shift_px,
                m.zncc_self_similarity_radius,
                m.reprojection_error.or(m.projection_offset_px),
            )
        }
    };
    let (min_zncc, min_middle) = thresholds.zncc_bars(stage);
    Some(BarChecks {
        min_zncc: BarCheck::of(Some(zncc), |z| z >= min_zncc),
        min_zncc_middle: if min_middle <= 0.0 {
            BarCheck::NotJudged
        } else {
            BarCheck::of(middle, |z| z >= min_middle)
        },
        max_shift_px: BarCheck::of(shift, |s| s <= thresholds.max_shift_px),
        max_zncc_self_similarity_radius: BarCheck::of(radius, |r| {
            r <= thresholds.max_zncc_self_similarity_radius
        }),
        max_projection_error_px: if thresholds.max_projection_error_px <= 0.0 {
            BarCheck::NotJudged
        } else {
            BarCheck::of(projection, |e| e <= thresholds.max_projection_error_px)
        },
    })
}

/// What the bars propose for one observation at `stage`, before the one `in`
/// per image is settled: `in` when no bar of [`bar_checks`] fails it, and
/// `None` when nothing at that stage has measured it. An observation the track
/// stage's evaluation found off its photograph ([`Unmeasured::OffSensor`]) is
/// `out` whatever its readings: it names no place on the photograph to keep.
/// So is one whose ray grazes the patch plane ([`Unmeasured::Grazing`]): its
/// view cannot read the patch.
fn proposed_verdict(
    observation: &Observation,
    stage: StageKind,
    thresholds: &Thresholds,
) -> Option<Verdict> {
    if found_off_photograph(observation, stage) || found_grazing(observation, stage) {
        return Some(Verdict::Out);
    }
    bar_checks(observation, stage, thresholds).map(|checks| {
        if checks.clears_every_bar() {
            Verdict::In
        } else {
            Verdict::Out
        }
    })
}

// ---- Splitting one track into two ------------------------------------------

/// Why a duplicate was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DuplicateError {
    /// Nothing on the bench carries that label.
    NoSuchTrack(String),
}

impl std::fmt::Display for DuplicateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DuplicateError::NoSuchTrack(label) => {
                write!(f, "nothing on the bench is called `{label}`")
            }
        }
    }
}

impl std::error::Error for DuplicateError {}

/// What one duplicate did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateReport {
    /// The label the copy took.
    pub label: String,
    /// The label it was copied from.
    pub from: String,
    /// How many observations it carries, which is the original's count.
    pub observation_count: usize,
}

/// Put a copy of the track called `label` on the bench beside it.
///
/// **What a second patch over the same ground is started from.** A patch that
/// has been slid, turned and sized until it covers one piece of surface is most
/// of the work of covering the piece next to it, so the copy carries everything
/// that describes the geometry and the judgements made about it: the stage and
/// all of its data (the patch, the patch bitmap, the cluster's template and
/// radius), every observation with its keypoint, its seed, its shape, its
/// verdict and its pin, and the thresholds. The measurements come too -- they
/// were read against this geometry and still describe it, and the moment the
/// copy is moved the steps that move it drop the ones that no longer hold.
///
/// **The copy has no origin.** An origin is what makes a commit *replace* a
/// point, and a copy is a new patch over new ground: it has to create one, or
/// the second commit would delete what the first wrote. That is the one field
/// the copy does not carry, and it is the whole of the difference between the
/// two items.
///
/// The label is minted from `<label> copy` through the bench's own collision
/// rule ([`Bench::mint_label`]), so a second duplicate of the same track is
/// `<label> copy (2)`. The report carries the label the copy took, so a caller
/// can go on to work on the copy, which is usually what it is made for.
pub fn duplicate(bench: &Bench, label: &str) -> Result<(Bench, DuplicateReport), DuplicateError> {
    let track = bench
        .track(label)
        .ok_or_else(|| DuplicateError::NoSuchTrack(label.to_string()))?;
    let mut copy = (**track).clone();
    copy.origin = None;
    let observation_count = copy.observations.len();
    let (bench, new_label) = bench.put(&format!("{label} copy"), BenchItem::Track(Arc::new(copy)));
    Ok((
        bench,
        DuplicateReport {
            label: new_label,
            from: label.to_string(),
            observation_count,
        },
    ))
}

/// Why a split was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitError {
    /// Nothing on the bench carries the label the split named.
    NoSuchTrack(String),
    /// No observation was named. A split of nothing is not a split.
    NoObservations,
    /// Every observation was named. A split that leaves nothing behind is a
    /// rename, and the person has one of those.
    EveryObservation(usize),
    /// An observation index is past the end of the track.
    NoSuchObservation {
        /// The index named.
        observation: usize,
        /// How many observations the track holds.
        observation_count: usize,
    },
    /// The split-off half is a cluster, and putting the track-stage half down
    /// to that stage was refused.
    Downgrade(StageError),
}

impl std::fmt::Display for SplitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SplitError::NoSuchTrack(label) => {
                write!(f, "no track on the bench is called `{label}`")
            }
            SplitError::NoObservations => {
                write!(f, "splitting off no observations would make an empty track")
            }
            SplitError::EveryObservation(n) => write!(
                f,
                "splitting off all {n} observations would leave an empty track"
            ),
            SplitError::NoSuchObservation {
                observation,
                observation_count,
            } => write!(
                f,
                "observation {observation} is past the {observation_count} \
                 observations of this track"
            ),
            SplitError::Downgrade(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SplitError {}

/// What one split did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitReport {
    /// The label the second track took.
    pub label: String,
    /// How many observations moved to it.
    pub moved: usize,
    /// How many stayed on the first.
    pub kept: usize,
}

/// Split the observations at `observations` off the track called `label` into a
/// second track beside it on the bench.
///
/// The observations are named explicitly rather than read off the verdicts,
/// because `out` says an observation does not belong *here*: an observation the
/// localizer refused and one that belongs to the track next door are both
/// `out`, and a verdict cannot say which of them the new track should take. The
/// moved observations keep their verdicts, their provenance and both stages'
/// measurements; the new track has no origin, so a commit of it creates a point
/// while a commit of the first still replaces the one it came from.
///
/// **The second track is a cluster.** A split is the step for a track that is
/// two surfaces, and the half being taken off is a set of sightings that agree
/// with each other and not with a 3D hypothesis fitted to both; carrying that
/// hypothesis onto it would state as fact the thing the split is questioning.
/// So a track-stage half is put down to the cluster stage through the same
/// downgrade the stage step runs ([`set_stage`](super::stage::set_stage())),
/// which needs the reconstruction for the cameras it projects the patch frame
/// through, and a half whose patch frame projects nowhere is refused there rather
/// than half-moved. The first track keeps its stage, its origin and everything
/// it was.
///
/// A cluster whose reference moved out takes the first observation it has left
/// as its reference, and the new track takes the one the downgrade picks -- the
/// observation the patch is largest in, whatever its verdict -- or its own
/// first when it was already a cluster; the template is dropped on both,
/// because a template is a cut around a particular reference. A first track
/// at the track stage keeps its patch bitmap while the observation it is the
/// render of stays with it, and drops the bitmap with that reference when it
/// moved out ([`TrackPayload::reference`]).
///
/// **A half whose every row is `out` still splits.** The rows the thresholds
/// rejected are exactly the ones a person cuts off to look at on their own, so
/// the downgrade's reference falls back past the verdicts to the whole seeded
/// set; what it cannot do without is a seed, and a half carrying none is
/// refused.
pub fn split(
    bench: &Bench,
    edited: &EditedReconstruction,
    label: &str,
    observations: &[usize],
) -> Result<(Bench, SplitReport), SplitError> {
    let track = bench
        .track(label)
        .ok_or_else(|| SplitError::NoSuchTrack(label.to_string()))?;
    let count = track.observations.len();
    let mut taken: Vec<usize> = observations.to_vec();
    taken.sort_unstable();
    taken.dedup();
    if taken.is_empty() {
        return Err(SplitError::NoObservations);
    }
    if let Some(&past) = taken.iter().find(|&&i| i >= count) {
        return Err(SplitError::NoSuchObservation {
            observation: past,
            observation_count: count,
        });
    }
    if taken.len() == count {
        return Err(SplitError::EveryObservation(count));
    }

    let mut moved = Vec::with_capacity(taken.len());
    let mut moved_indices = Vec::with_capacity(taken.len());
    let mut kept = Vec::with_capacity(count - taken.len());
    let mut kept_indices = Vec::with_capacity(count - taken.len());
    for (i, observation) in track.observations.iter().enumerate() {
        if taken.binary_search(&i).is_ok() {
            moved.push(observation.clone());
            moved_indices.push(i);
        } else {
            kept.push(observation.clone());
            kept_indices.push(i);
        }
    }

    let mut first = (**track).clone();
    first.observations = kept;
    // The bitmap stays with the first track, and the row it is the tile of
    // moves up past the rows taken from before it. A bitmap whose row was
    // taken is the tile of a sighting the first track no longer has, so it
    // goes with its reference, and with every score read against it. A
    // bitmap for judging names no row and can be a taken row's tile, so it
    // goes as well.
    let mut dropped = false;
    if let Stage::Track(payload) = &mut first.stage {
        if let Some(rows) = &payload.patch_file_rows {
            payload.patch_file_rows = Some(Box::new(rows.select(&kept_indices)));
        }
        if payload.bitmap_for_judging {
            payload.drop_bitmap();
            dropped = true;
        }
        if let Some(r) = payload.reference {
            if taken.binary_search(&r).is_ok() {
                payload.drop_bitmap();
                dropped = true;
            } else {
                payload.reference = Some(r - taken.partition_point(|&t| t < r));
            }
        }
    }
    if dropped {
        clear_row_scores(&mut first, Unmeasured::NoBitmap);
    }
    reseat_reference(&mut first);
    let mut second = (**track).clone();
    second.observations = moved;
    if let Stage::Track(payload) = &mut second.stage {
        if let Some(rows) = &payload.patch_file_rows {
            payload.patch_file_rows = Some(Box::new(rows.select(&moved_indices)));
        }
    }
    second.origin = None;
    reseat_reference(&mut second);
    if second.stage_kind() == StageKind::Track {
        // A move to the cluster stage reads no photograph, so it is given
        // none and an empty pool.
        let (down, _) = set_stage(
            &second,
            edited,
            &[],
            &RegionPool::with_capacity(0),
            StageKind::Cluster,
            &FitOptions::default(),
            &Progress::none(),
        )
        .map_err(SplitError::Downgrade)?;
        second = down;
    }

    let report_moved = second.observations.len();
    let report_kept = first.observations.len();
    let bench = bench
        .replace(label, BenchItem::Track(Arc::new(first)))
        .expect("the label was just read off this bench");
    let (bench, new_label) = bench.put(
        &format!("{label}-split"),
        BenchItem::Track(Arc::new(second)),
    );
    Ok((
        bench,
        SplitReport {
            label: new_label,
            moved: report_moved,
            kept: report_kept,
        },
    ))
}

/// Point a cluster's reference at an observation it still has, and drop the
/// template, whose cut was around whatever the reference used to be.
fn reseat_reference(track: &mut EditableTrack) {
    if let Stage::Cluster(payload) = &mut track.stage {
        payload.template = None;
        if payload.reference >= track.observations.len() {
            payload.reference = 0;
        }
    }
}
