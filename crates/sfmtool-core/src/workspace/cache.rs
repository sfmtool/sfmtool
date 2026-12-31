// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The workspace cache: what has been loaded from one workspace's files, for
//! the code that reads them through a reconstruction. It holds photographs,
//! through the [`PhotographCache`] it is made with, and answers a set of a
//! reconstruction's images as the views the patch kernels take. It holds open
//! SIFT indexes too, and answers the one of a reconstruction's images, building
//! it where it is missing; and it does the same with the cluster patches of those
//! images. A cache can also be made of photographs that the
//! caller holds in memory; it reads no photograph file and builds nothing.
//!
//! `specs/core/workspace/workspace-cache.md` describes it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::bench::{BuildClusterPatchesError, BuildSiftIndexError};
use crate::camera::image::{Gamma, ImageU8};
use crate::camera::{
    CameraIntrinsics, GetError, GetManyTally, PhotographCache, PhotographCacheOptions,
    PhotographCacheStats, TiledPhotograph,
};
use crate::features::kdforest::KdfOpenOptions;
use crate::features::sift::BuildSiftFilesError;
use crate::geometry::RigidTransform;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::{Cancelled, Progress};
use crate::workspace::{WorkspaceConfigError, UNDISTORT_TOOL};
use crate::SfmrReconstruction;

mod cluster_patches;
mod sift_index;

use cluster_patches::ClusterPatchesFiles;
pub use cluster_patches::{
    ClusterPatchesLook, BUILD_CLUSTER_PATCHES_PHASE, FIND_CLUSTER_PATCHES_PHASE,
};
use sift_index::{extracted_by_command, SiftIndexes};
pub use sift_index::{
    OpenSiftIndex, SiftIndexError, SiftIndexLook, BUILD_SIFT_FEATURES_PHASE,
    BUILD_SIFT_INDEX_PHASE, FIND_SIFT_INDEX_PHASE,
};

/// What SfM Explorer calls the edit that has a reconstruction record the
/// `sfmtool` feature tool, as its menu shows it and as
/// [`WorkspaceCacheError::FeaturesOfAnotherTool`] names it.
pub const SWITCH_SIFT_EXTRACTION: &str = "Switch SIFT Extraction to sfmtool";

/// How a [`WorkspaceCache`] opens and builds what is not a photograph.
#[derive(Clone, Debug)]
pub struct WorkspaceCacheOptions {
    /// How an index file is opened, its block cache's bytes included.
    pub sift_index: KdfOpenOptions,
    /// How many open SIFT indexes, each with its keypoints, the cache keeps, the
    /// least recently asked for dropped first. One that somebody else holds stays
    /// open and is not opened again.
    pub open_sift_indexes: usize,
    /// How many cluster-patches files the cache keeps in memory once they are
    /// read, the least recently asked for dropped first. One takes about 45
    /// bytes for each member of a cluster.
    pub loaded_cluster_patches: usize,
    /// Whether a request builds the `.sift` files, the index and the cluster
    /// patches it finds missing. `false` writes none of them, and the request
    /// answers why there is no index or are no cluster patches. It says nothing of
    /// mipmaps, which the photograph cache makes.
    pub build_missing: bool,
}

impl Default for WorkspaceCacheOptions {
    /// Two open indexes, opened with [`KdfOpenOptions::default`] but for one
    /// archive reader for each thread of the rayon pool, since the operations
    /// search an index from all of them; one loaded cluster-patches file; and
    /// missing files built.
    fn default() -> Self {
        Self {
            sift_index: KdfOpenOptions {
                archive_readers: rayon::current_num_threads()
                    .min(KdfOpenOptions::MAX_ARCHIVE_READERS),
                ..KdfOpenOptions::default()
            },
            open_sift_indexes: 2,
            loaded_cluster_patches: 1,
            build_missing: true,
        }
    }
}

/// What has been loaded from one workspace's files, shared by everything that
/// reads them. Every method takes `&self`, and a clone is another handle on
/// the same cache.
///
/// ```no_run
/// use std::sync::Arc;
///
/// use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheOptions};
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
/// let photographs = Arc::new(PhotographCache::new(PhotographCacheOptions::default()));
/// let options = WorkspaceCacheOptions::default();
/// let cache = WorkspaceCache::new(&recon.workspace_dir, photographs, options);
/// let read = cache.read_views(&recon, &[0, 1], &Progress::none())?;
/// let views = read.views(); // one per image of `recon`, for a kernel
/// match cache.sift_index(&recon, &Progress::none())? {
///     Ok(index) => println!("{} descriptors", index.source().forest.len()),
///     Err(absent) => println!("no index: {absent:?}"),
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct WorkspaceCache {
    shared: Arc<Shared>,
}

#[derive(Debug)]
struct Shared {
    workspace_dir: PathBuf,
    photographs: Arc<PhotographCache>,
    /// The photographs of [`WorkspaceCache::with_photographs`], one per image of
    /// the reconstructions it serves, read in place of the files.
    supplied: Option<Supplied>,
    options: WorkspaceCacheOptions,
    sift_indexes: SiftIndexes,
    cluster_patches: ClusterPatchesFiles,
}

struct Supplied(Vec<Arc<TiledPhotograph>>);

/// The count, since a photograph has no `Debug`.
impl std::fmt::Debug for Supplied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Supplied({} photographs)", self.0.len())
    }
}

/// What [`WorkspaceCache::stats`] reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceCacheStats {
    /// The photograph cache's, which count every workspace that shares it.
    pub photographs: PhotographCacheStats,
    /// How many SIFT indexes the cache keeps open.
    pub open_sift_indexes: usize,
    /// How many cluster-patches files the cache keeps in memory.
    pub loaded_cluster_patches: usize,
}

/// Why a [`WorkspaceCache`] has no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspaceCacheError {
    /// The photograph of this image cannot be read.
    Photograph {
        /// The image's name.
        image: String,
        /// Why, naming the file. Never [`GetError::Cancelled`].
        error: GetError,
    },
    /// The photograph is not the size its camera says, so a kernel would
    /// sample it at the wrong pixels.
    PhotographSize {
        /// The image's index in the reconstruction.
        index: usize,
        /// The image's name.
        image: String,
        /// The photograph's width and height.
        photograph: (u32, u32),
        /// The camera's width and height.
        camera: (u32, u32),
    },
    /// An image index is past the reconstruction's images.
    NoSuchImage {
        /// The index asked for.
        index: usize,
        /// How many images the reconstruction has.
        image_count: usize,
    },
    /// An image of the reconstruction cannot be read through its camera
    /// ([`ImageSet::check_image_intrinsics`](crate::reconstruction::ImageSet::check_image_intrinsics)
    /// says why), so it has no view.
    Cameras(String),
    /// The reconstruction belongs to another workspace.
    OtherWorkspace {
        /// The reconstruction's workspace directory.
        reconstruction: PathBuf,
        /// The cache's.
        cache: PathBuf,
    },
    /// A `.sift` file or an index is there and cannot be read.
    SiftIndex(SiftIndexError),
    /// The request needs features, no image has a `.sift` file, and the
    /// reconstruction records another feature tool than `sfmtool`, whose features
    /// are not extracted here.
    FeaturesOfAnotherTool {
        /// The feature tool the reconstruction records.
        tool: String,
        /// Whether its observations are feature indexes into that tool's files, so
        /// that no other tool's features can take their place.
        observations_index_them: bool,
    },
    /// The features of a photograph cannot be extracted.
    SiftFiles(BuildSiftFilesError),
    /// The SIFT index cannot be built.
    BuildSiftIndex(BuildSiftIndexError),
    /// The workspace's `mipmap_options`, which the key of the cluster patches
    /// holds, cannot be read.
    MipmapOptions(WorkspaceConfigError),
    /// A cluster-patches file is there and cannot be read.
    ClusterPatches {
        /// The file.
        path: PathBuf,
        /// The reader's message, which names the file.
        problem: String,
    },
    /// The cluster patches cannot be built.
    BuildClusterPatches(BuildClusterPatchesError),
    /// The cache was made with [`WorkspaceCache::with_photographs`], and the
    /// reconstruction has another count of images, so which photograph is of
    /// which image is not known.
    SuppliedPhotographs {
        /// How many photographs the cache was given.
        photographs: usize,
        /// How many images the reconstruction has.
        images: usize,
    },
    /// The caller's `Progress` was cancelled.
    Cancelled,
}

impl std::fmt::Display for WorkspaceCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Photograph { image, error } => {
                write!(f, "the photograph of {image} cannot be read: {error}")
            }
            Self::PhotographSize {
                index,
                image,
                photograph: (w, h),
                camera: (cw, ch),
            } => write!(
                f,
                "image {index} ({image}) is {w}x{h} but its camera is {cw}x{ch}"
            ),
            Self::NoSuchImage { index, image_count } => write!(
                f,
                "image {index} is past the reconstruction's {image_count} images"
            ),
            Self::Cameras(why) => write!(f, "{why}"),
            Self::OtherWorkspace {
                reconstruction,
                cache,
            } => write!(
                f,
                "the reconstruction's workspace is {:?} and the cache is of {:?}",
                reconstruction.display().to_string(),
                cache.display().to_string()
            ),
            Self::SiftIndex(error) => write!(f, "{error}"),
            Self::FeaturesOfAnotherTool {
                tool,
                observations_index_them,
            } => {
                write!(
                    f,
                    "no image has a .sift file of the feature tool '{tool}', which the \
                     reconstruction records, and only sfmtool's features are extracted here"
                )?;
                let remake = if extracted_by_command(tool) {
                    Some(
                        "Extract them with that tool, as `sfm sift --extract` does in a \
                         workspace that names it",
                    )
                } else if tool.eq_ignore_ascii_case(UNDISTORT_TOOL) {
                    Some("Run `sfm undistort` again to write them")
                } else {
                    None
                };
                // The switch is refused where the observations index the files.
                match (remake, observations_index_them) {
                    (Some(remake), false) => write!(
                        f,
                        ". {remake}, or use {SWITCH_SIFT_EXTRACTION} in SfM Explorer"
                    ),
                    (Some(remake), true) => write!(f, ". {remake}"),
                    (None, false) => write!(f, ". Use {SWITCH_SIFT_EXTRACTION} in SfM Explorer"),
                    (None, true) => Ok(()),
                }
            }
            Self::SiftFiles(error) => write!(f, "{error}"),
            Self::BuildSiftIndex(error) => write!(f, "{error}"),
            Self::MipmapOptions(error) => write!(f, "{error}"),
            Self::ClusterPatches { problem, .. } => write!(f, "{problem}"),
            Self::BuildClusterPatches(error) => write!(f, "{error}"),
            Self::SuppliedPhotographs {
                photographs,
                images,
            } => write!(
                f,
                "the cache was given {photographs} photographs, one per image, and the \
                 reconstruction has {images} images"
            ),
            Self::Cancelled => write!(f, "{Cancelled}"),
        }
    }
}

impl std::error::Error for WorkspaceCacheError {}

impl From<Cancelled> for WorkspaceCacheError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl WorkspaceCache {
    /// A cache for the workspace at `workspace_dir`, reading its photographs
    /// through `photographs`, which several workspaces can share. Reads
    /// nothing.
    pub fn new(
        workspace_dir: &Path,
        photographs: Arc<PhotographCache>,
        options: WorkspaceCacheOptions,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                workspace_dir: workspace_dir.to_path_buf(),
                photographs,
                supplied: None,
                options,
                sift_indexes: SiftIndexes::default(),
                cluster_patches: ClusterPatchesFiles::default(),
            }),
        }
    }

    /// A cache for the workspace at `workspace_dir` that answers with
    /// `photographs`, one per image of the reconstruction in its order, in place
    /// of the files, for a caller that holds them decoded. It reads no
    /// photograph file, and a file need not exist.
    ///
    /// Each request compares the photographs with the reconstruction it is for:
    /// one with another count of images is refused with
    /// [`WorkspaceCacheError::SuppliedPhotographs`], since no photograph can be
    /// matched to an image then, and one that is not its camera's size is
    /// treated as one read from a file is.
    ///
    /// The cache writes no file: [`WorkspaceCacheOptions::build_missing`] is off.
    /// [`Self::sift_index`] and [`Self::cluster_patches`] still find a
    /// file that the workspace has. [`Self::photographs`] is a
    /// photograph cache of its own, which holds none of `photographs`.
    pub fn with_photographs(workspace_dir: &Path, photographs: Vec<TiledPhotograph>) -> Self {
        let none = PhotographCache::new(PhotographCacheOptions {
            budget_bytes: 0,
            ..PhotographCacheOptions::default()
        });
        Self {
            shared: Arc::new(Shared {
                workspace_dir: workspace_dir.to_path_buf(),
                photographs: Arc::new(none),
                supplied: Some(Supplied(photographs.into_iter().map(Arc::new).collect())),
                options: WorkspaceCacheOptions {
                    build_missing: false,
                    ..WorkspaceCacheOptions::default()
                },
                sift_indexes: SiftIndexes::default(),
                cluster_patches: ClusterPatchesFiles::default(),
            }),
        }
    }

    /// The workspace directory, as [`Self::new`] was given it.
    pub fn workspace_dir(&self) -> &Path {
        &self.shared.workspace_dir
    }

    /// Whether this cache is of the workspace at `workspace_dir`, however either
    /// spells it, and so serves the reconstructions that have that directory.
    pub fn is_of(&self, workspace_dir: &Path) -> bool {
        same_directory(workspace_dir, &self.shared.workspace_dir)
    }

    /// The photograph cache, for code that reads photographs or tiles by path.
    pub fn photographs(&self) -> &Arc<PhotographCache> {
        &self.shared.photographs
    }

    /// The views of `recon` for a kernel, with the photographs of `images`
    /// read, each `recon`'s workspace directory joined with the image's name.
    /// Every other image has a one-pixel placeholder, which no kernel may
    /// sample. `images` can be in any order and hold an image twice.
    ///
    /// The files are looked for first, as [`Self::check_photographs`] does, so
    /// a missing one fails the call before anything is decoded. The misses
    /// are then decoded in parallel ([`PhotographCache::get_many`], which
    /// counts `images` through `progress` and polls it for cancellation), so
    /// this is not for a call from inside a parallel loop. It opens no phase:
    /// the caller names one and writes its note from [`ReadViews::tally`].
    ///
    /// # Errors
    ///
    /// The first image, by index, whose photograph cannot be read, and
    /// otherwise the first whose photograph is not its camera's size.
    /// Another workspace's reconstruction, an image index it does not have,
    /// supplied photographs that are not one per image and a camera that cannot
    /// be used are refused before a file is looked for.
    pub fn read_views(
        &self,
        recon: &SfmrReconstruction,
        images: &[usize],
        progress: &Progress<'_>,
    ) -> Result<ReadViews, WorkspaceCacheError> {
        let images = self.images_of(recon, images)?;
        check_cameras(recon)?;
        self.look_for(recon, &images, &progress.silenced())?;
        let paths = photograph_paths(recon, &images);
        let (found, tally) = match self.supplied(&images, progress)? {
            Some(found) => found,
            None => get_many(&self.shared.photographs, &paths, progress)?,
        };
        let mut photographs = Vec::with_capacity(images.len());
        for ((&image, path), found) in images.iter().zip(&paths).zip(found) {
            photographs.push(match found {
                Some(photograph) => photograph,
                // `get` answers why from the failure the cache remembered.
                None => (self.shared.photographs.get(path, progress))
                    .map_err(|error| photograph_error(recon, image, error))?,
            });
        }
        let mut read = ReadViews::of(recon, tally);
        for (image, photograph) in images.into_iter().zip(photographs) {
            let (size, camera) = (photograph.layout().level_size(0), read.camera_size(image));
            if size != camera {
                return Err(WorkspaceCacheError::PhotographSize {
                    index: image,
                    image: recon.image_set.images[image].name.clone(),
                    photograph: size,
                    camera,
                });
            }
            read.photographs[image] = Some(photograph);
        }
        Ok(read)
    }

    /// [`Self::read_views`] for a caller that can do without some of its
    /// photographs: an image whose photograph cannot be read, or is not its
    /// camera's size, is left out as an image not asked for is, and has no
    /// view in [`ReadViews::available_views`].
    ///
    /// # Errors
    ///
    /// Every [`WorkspaceCacheError`] but the two about a photograph.
    pub fn read_available_views(
        &self,
        recon: &SfmrReconstruction,
        images: &[usize],
        progress: &Progress<'_>,
    ) -> Result<ReadViews, WorkspaceCacheError> {
        let images = self.images_of(recon, images)?;
        check_cameras(recon)?;
        if let Some((found, tally)) = self.supplied(&images, progress)? {
            return Ok(leaving_out_wrong_sizes(recon, &images, found, tally));
        }
        let photographs = &self.shared.photographs;
        Ok(read_available(recon, photographs, &images, progress)?)
    }

    /// Whether the photographs of `images` can be expected to be read: each
    /// file is there, and none is remembered as unreadable. Decodes nothing,
    /// at the cost of one stat per image
    /// ([`PhotographCache::check_file`]). Counts `images` through `progress`
    /// and polls it for cancellation before each.
    ///
    /// `Ok` is no promise: a file that is there and does not decode is found
    /// only by a read, and so is a photograph that is not its camera's size.
    ///
    /// # Errors
    ///
    /// [`WorkspaceCacheError::Photograph`] for the first image, by index,
    /// that fails, or [`WorkspaceCacheError::NoSuchImage`],
    /// [`WorkspaceCacheError::OtherWorkspace`],
    /// [`WorkspaceCacheError::SuppliedPhotographs`] or
    /// [`WorkspaceCacheError::Cancelled`].
    pub fn check_photographs(
        &self,
        recon: &SfmrReconstruction,
        images: &[usize],
        progress: &Progress<'_>,
    ) -> Result<(), WorkspaceCacheError> {
        let images = self.images_of(recon, images)?;
        self.look_for(recon, &images, progress)
    }

    /// What the cache holds and has done.
    pub fn stats(&self) -> WorkspaceCacheStats {
        WorkspaceCacheStats {
            photographs: self.shared.photographs.stats(),
            open_sift_indexes: self.shared.sift_indexes.open_count(),
            loaded_cluster_patches: self.shared.cluster_patches.loaded_count(),
        }
    }

    fn check_workspace(&self, recon: &SfmrReconstruction) -> Result<(), WorkspaceCacheError> {
        if self.is_of(&recon.workspace_dir) {
            return Ok(());
        }
        Err(WorkspaceCacheError::OtherWorkspace {
            reconstruction: recon.workspace_dir.clone(),
            cache: self.shared.workspace_dir.clone(),
        })
    }

    /// `images` ascending, each once, when `recon` is of this workspace, has
    /// them all, and has a photograph for each where they were supplied.
    fn images_of(
        &self,
        recon: &SfmrReconstruction,
        images: &[usize],
    ) -> Result<Vec<usize>, WorkspaceCacheError> {
        self.check_workspace(recon)?;
        let mut images = images.to_vec();
        images.sort_unstable();
        images.dedup();
        let image_count = recon.image_set.images.len();
        if let Some(Supplied(supplied)) = &self.shared.supplied {
            if supplied.len() != image_count {
                return Err(WorkspaceCacheError::SuppliedPhotographs {
                    photographs: supplied.len(),
                    images: image_count,
                });
            }
        }
        match images.iter().find(|&&image| image >= image_count) {
            Some(&index) => Err(WorkspaceCacheError::NoSuchImage { index, image_count }),
            None => Ok(images),
        }
    }

    /// The supplied photographs of images [`Self::images_of`] answered, as
    /// [`get_many`] answers those of files, or `None` for a cache of files.
    fn supplied(
        &self,
        images: &[usize],
        progress: &Progress<'_>,
    ) -> Result<Option<Found>, Cancelled> {
        let Some(Supplied(supplied)) = &self.shared.supplied else {
            return Ok(None);
        };
        progress.check_cancel()?;
        let found = (images.iter())
            .map(|&image| Some(Arc::clone(&supplied[image])))
            .collect();
        let tally = GetManyTally {
            reused: images.len(),
            ..GetManyTally::default()
        };
        let count = images.len() as u64;
        progress.count(count, Some(count), "images");
        Ok(Some((found, tally)))
    }

    /// [`Self::check_photographs`] of images [`Self::images_of`] answered.
    fn look_for(
        &self,
        recon: &SfmrReconstruction,
        images: &[usize],
        progress: &Progress<'_>,
    ) -> Result<(), WorkspaceCacheError> {
        for (k, (&image, path)) in (images.iter())
            .zip(photograph_paths(recon, images))
            .enumerate()
        {
            progress.check_cancel()?;
            if self.shared.supplied.is_none() {
                (self.shared.photographs.check_file(&path))
                    .map_err(|error| photograph_error(recon, image, error))?;
            }
            progress.count(k as u64 + 1, Some(images.len() as u64), "images");
        }
        Ok(())
    }
}

/// The cameras, poses and photographs of a reconstruction's images, which the
/// views the patch kernels take borrow. Holds no borrow of the reconstruction
/// or the cache, so it can cross to another thread and outlive both.
#[derive(Clone)]
pub struct ReadViews {
    /// Per image, its camera with its intrinsic adjustment applied.
    cameras: Vec<CameraIntrinsics>,
    /// Per image, its `cam_from_world` pose.
    poses: Vec<RigidTransform>,
    /// Per image, its photograph, `None` for an image not asked for or left
    /// out.
    photographs: Vec<Option<Arc<TiledPhotograph>>>,
    /// What [`Self::views`] gives an image with no photograph.
    placeholder: TiledPhotograph,
    tally: GetManyTally,
    wrong_size: usize,
}

impl ReadViews {
    /// The views of `recon`'s images with no photograph yet.
    fn of(recon: &SfmrReconstruction, tally: GetManyTally) -> Self {
        let images = &recon.image_set.images;
        let cameras = (recon.image_set.all_image_intrinsics().into_iter())
            .map(|camera| camera.into_owned())
            .collect();
        let poses = (images.iter())
            .map(|image| {
                let (q, t) = (image.quaternion_wxyz, image.translation_xyz);
                RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
            })
            .collect();
        let one_pixel = ImageU8::new(1, 1, 3, vec![0; 3])
            .expect("the data holds one byte per channel of every pixel");
        Self {
            cameras,
            poses,
            photographs: vec![None; images.len()],
            placeholder: TiledPhotograph::from_image(one_pixel, Gamma::SRGB),
            tally,
            wrong_size: 0,
        }
    }

    fn camera_size(&self, image: usize) -> (u32, u32) {
        let camera = &self.cameras[image];
        (camera.width, camera.height)
    }

    /// One view per image of the reconstruction, in order. An image with no
    /// photograph, because it was not asked for or was left out, has a
    /// one-pixel placeholder, which every such image shares.
    pub fn views(&self) -> Vec<ProjectedImage<'_>> {
        (0..self.cameras.len())
            .map(|image| self.view(image).unwrap_or(self.placeholder_view(image)))
            .collect()
    }

    /// One entry per image of the reconstruction, in order: its view, or
    /// `None` for an image with no photograph.
    pub fn available_views(&self) -> Vec<Option<ProjectedImage<'_>>> {
        (0..self.cameras.len())
            .map(|image| self.view(image))
            .collect()
    }

    /// One entry per image of the reconstruction, in order: its photograph,
    /// or `None` for an image with none.
    pub fn photographs(&self) -> &[Option<Arc<TiledPhotograph>>] {
        &self.photographs
    }

    /// How the photographs were found, for the note of the caller's phase. One
    /// that was read and is not its camera's size counts as read here.
    pub fn tally(&self) -> &GetManyTally {
        &self.tally
    }

    /// How many images [`WorkspaceCache::read_available_views`] left out
    /// because their photograph is not their camera's size.
    pub fn wrong_size_count(&self) -> usize {
        self.wrong_size
    }

    fn view(&self, image: usize) -> Option<ProjectedImage<'_>> {
        let source = self.photographs[image].as_deref()?;
        Some(ProjectedImage {
            source,
            ..self.placeholder_view(image)
        })
    }

    fn placeholder_view(&self, image: usize) -> ProjectedImage<'_> {
        ProjectedImage {
            camera: &self.cameras[image],
            cam_from_world: &self.poses[image],
            source: &self.placeholder,
        }
    }
}

/// [`WorkspaceCache::read_available_views`] for the functions of this crate
/// that take a [`PhotographCache`]: the photographs of `images`, each an index
/// into `recon`'s images, read from `recon`'s own workspace, so there is no
/// other workspace to refuse. An image whose photograph cannot be read or is
/// not its camera's size is left out.
pub(crate) fn read_available(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    images: &[usize],
    progress: &Progress<'_>,
) -> Result<ReadViews, Cancelled> {
    let paths = photograph_paths(recon, images);
    let (found, tally) = get_many(photographs, &paths, progress)?;
    Ok(leaving_out_wrong_sizes(recon, images, found, tally))
}

/// The views of `recon` with `found`, the photograph of each of `images`,
/// without those that are not their camera's size.
fn leaving_out_wrong_sizes(
    recon: &SfmrReconstruction,
    images: &[usize],
    found: Vec<Option<Arc<TiledPhotograph>>>,
    tally: GetManyTally,
) -> ReadViews {
    let mut read = ReadViews::of(recon, tally);
    for (&image, photograph) in images.iter().zip(found) {
        let Some(photograph) = photograph else {
            continue;
        };
        if photograph.layout().level_size(0) == read.camera_size(image) {
            read.photographs[image] = Some(photograph);
        } else {
            read.wrong_size += 1;
        }
    }
    read
}

/// The file of each of `images`: `recon`'s workspace directory joined with the
/// image's name, which is also the photograph cache's key.
fn photograph_paths(recon: &SfmrReconstruction, images: &[usize]) -> Vec<PathBuf> {
    (images.iter())
        .map(|&image| {
            recon
                .workspace_dir
                .join(&recon.image_set.images[image].name)
        })
        .collect()
}

/// The photograph of each image asked for, `None` for one that cannot be read,
/// and how they were found.
type Found = (Vec<Option<Arc<TiledPhotograph>>>, GetManyTally);

fn get_many(
    photographs: &PhotographCache,
    paths: &[PathBuf],
    progress: &Progress<'_>,
) -> Result<Found, Cancelled> {
    let paths: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    photographs.get_many(&paths, progress)
}

fn check_cameras(recon: &SfmrReconstruction) -> Result<(), WorkspaceCacheError> {
    (recon.image_set.check_image_intrinsics()).map_err(WorkspaceCacheError::Cameras)
}

fn photograph_error(
    recon: &SfmrReconstruction,
    image: usize,
    error: GetError,
) -> WorkspaceCacheError {
    match error {
        GetError::Cancelled => WorkspaceCacheError::Cancelled,
        error => WorkspaceCacheError::Photograph {
            image: recon.image_set.images[image].name.clone(),
            error,
        },
    }
}

/// Whether `a` and `b` name one directory: equal as written, which needs no
/// look at the disk, or canonically where both exist.
fn same_directory(a: &Path, b: &Path) -> bool {
    a == b
        || matches!(
            (std::fs::canonicalize(a), std::fs::canonicalize(b)),
            (Ok(a), Ok(b)) if a == b
        )
}

#[cfg(test)]
mod tests;
