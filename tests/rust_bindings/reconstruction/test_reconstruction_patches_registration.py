# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Registration coverage for `_sfmtool.reconstruction` and `_sfmtool.patches`,
plus the deliberate root-level surface left after the submodule migration."""

import importlib
from types import ModuleType

import sfmtool
import sfmtool._sfmtool as _sfmtool
import sfmtool._sfmtool.geometry as geometry
import sfmtool._sfmtool.patches as patches
import sfmtool._sfmtool.reconstruction as reconstruction

_RECONSTRUCTION_CLASSES = ("SfmrReconstruction", "RangeExpr", "DemoScene")
_RECONSTRUCTION_FUNCTIONS = (
    "triangulate_points",
    "select_point_subset_of_tracks",
    "focal_is_releasable",
    "distortion_is_releasable",
)
_PATCHES_CLASSES = (
    "OrientedPatch",
    "BitmapSurface",
    "PatchCloud",
    "CameraViews",
    "ImagePyramidSet",
    "RansacPhotometricOutput",
)
_PATCHES_FUNCTIONS = (
    "refine_photometric_ransac",
    "render_consensus_atlas",
    "spawn_candidate_tracks",
)


def test_reconstruction_bindings_registered():
    """Every expected class is present on `_sfmtool.reconstruction`."""
    missing = [n for n in _RECONSTRUCTION_CLASSES if not hasattr(reconstruction, n)]
    assert not missing, f"missing reconstruction bindings: {missing}"
    for name in _RECONSTRUCTION_CLASSES:
        assert isinstance(getattr(reconstruction, name), type), f"{name} is not a class"
    missing = [n for n in _RECONSTRUCTION_FUNCTIONS if not hasattr(reconstruction, n)]
    assert not missing, f"missing reconstruction functions: {missing}"
    for name in _RECONSTRUCTION_FUNCTIONS:
        assert callable(getattr(reconstruction, name)), f"{name} is not callable"


def test_bundle_adjust_release_checks_are_not_on_the_camera():
    """Whether bundle adjustment can release a camera's focal or distortion is
    asked of `reconstruction`, not of `CameraIntrinsics`."""
    for name in ("focal_is_releasable", "distortion_is_releasable"):
        assert not hasattr(geometry.CameraIntrinsics, name), name


def test_image_adjustment_methods_are_on_the_reconstruction():
    """Dropping per-image parameters and listing the ones a camera varies are
    methods of `SfmrReconstruction`, not functions of the submodule."""
    for name in ("drop_image_adjustments", "varied_image_adjustments"):
        assert callable(getattr(reconstruction.SfmrReconstruction, name, None)), name
        assert not hasattr(reconstruction, name), name


def test_image_table_edits_are_on_the_reconstruction():
    """Adding images and sorting them by name are methods of
    `SfmrReconstruction`, not functions of the submodule."""
    for name in ("add_images", "sort_images_by_name"):
        assert callable(getattr(reconstruction.SfmrReconstruction, name, None)), name
        assert not hasattr(reconstruction, name), name


def test_measurement_endpoint_methods_are_on_the_reconstruction():
    """Resolving measurement endpoints and edge vertices, and the scale the resolved distance
    measurements give, are methods of `SfmrReconstruction`, not functions of
    the submodule."""
    for name in (
        "resolve_measurement_endpoint",
        "resolve_distance_measurements",
        "resolve_edge_vertex",
        "resolve_edge_annotations",
        "measurement_endpoint_views",
        "distance_measurement_scale",
    ):
        assert callable(getattr(reconstruction.SfmrReconstruction, name, None)), name
        assert not hasattr(reconstruction, name), name


def test_point_subset_methods_are_on_the_reconstruction():
    """Selecting a point subset and building the value its masks describe are
    methods of `SfmrReconstruction`, not functions of the submodule."""
    for name in ("select_point_subset", "filter_observations_by_mask"):
        assert callable(getattr(reconstruction.SfmrReconstruction, name, None)), name
        assert not hasattr(reconstruction, name), name


def test_patches_bindings_registered():
    """Every expected class and function is present on `_sfmtool.patches`."""
    missing = [n for n in _PATCHES_CLASSES if not hasattr(patches, n)]
    assert not missing, f"missing patches bindings: {missing}"
    for name in _PATCHES_CLASSES:
        assert isinstance(getattr(patches, name), type), f"{name} is not a class"
    missing = [n for n in _PATCHES_FUNCTIONS if not hasattr(patches, n)]
    assert not missing, f"missing patches functions: {missing}"
    for name in _PATCHES_FUNCTIONS:
        assert callable(getattr(patches, name)), f"{name} is not callable"


def test_submodule_public_names():
    """Both submodules report public `__name__`s so binding objects'
    `__module__` reads the public location."""
    assert reconstruction.__name__ == "sfmtool.reconstruction"
    for name in _RECONSTRUCTION_CLASSES:
        assert getattr(reconstruction, name).__module__ == "sfmtool.reconstruction"
    assert patches.__name__ == "sfmtool.patches"
    for name in _PATCHES_CLASSES:
        assert getattr(patches, name).__module__ == "sfmtool.patches"


def test_root_surface_is_deliberate_and_minimal():
    """The `_sfmtool` root registers only its deliberate root-level names:
    `build_profile` and `THUMBNAIL_SIZE`, which the package
    root re-exports, and `run_explorer`, the viewer entry point that `sfm
    explorer` calls, and `_build_git_describe` and `_machine_facts`, which
    `sfm version` reads, none of which the package root re-exports. Every
    other binding is registered on a submodule, and the package root does not
    re-export it flat."""
    assert callable(_sfmtool.build_profile)
    assert isinstance(_sfmtool.THUMBNAIL_SIZE, int)
    assert callable(_sfmtool.run_explorer)
    assert not hasattr(sfmtool, "run_explorer")
    assert callable(_sfmtool._build_git_describe)
    assert not hasattr(sfmtool, "_build_git_describe")
    assert not hasattr(sfmtool, "build_git_describe")
    assert callable(_sfmtool._machine_facts)
    assert not hasattr(sfmtool, "_machine_facts")
    assert not hasattr(sfmtool, "machine_facts")
    for name in ("build_profile", "THUMBNAIL_SIZE"):
        assert getattr(sfmtool, name) is getattr(_sfmtool, name), name
    for stale in (
        "SfmrReconstruction",
        "RangeExpr",
        "PatchCloud",
        "OrientedPatch",
        "ImagePyramidSet",
        "CameraViews",
        "RansacPhotometricOutput",
        "refine_photometric_ransac",
        "render_consensus_atlas",
        "image_dimensions",
        "DemoScene",
    ):
        assert not hasattr(_sfmtool, stale), f"{stale} still registered flat"
        assert not hasattr(sfmtool, stale), f"sfmtool.{stale} still re-exported flat"


_SUBMODULES = (
    "analysis",
    "bench",
    "explorer",
    "fileio",
    "flow",
    "geometry",
    "matching",
    "ops",
    "patches",
    "photographs",
    "progress",
    "reconstruction",
    "sift",
    "spatial",
    "spherical",
    "workspace",
)


def test_each_submodule_has_a_public_module_with_the_same_names():
    """Each `_sfmtool` submodule has a public module `sfmtool.<name>` that
    exports exactly the submodule's `__all__`, as the same objects."""
    registered = {
        name
        for name in vars(_sfmtool)
        if isinstance(getattr(_sfmtool, name), ModuleType)
    }
    assert registered == set(_SUBMODULES)
    for name in _SUBMODULES:
        extension = getattr(_sfmtool, name)
        public = importlib.import_module(f"sfmtool.{name}")
        assert list(public.__all__) == list(extension.__all__), name
        for binding in extension.__all__:
            assert getattr(public, binding) is getattr(extension, binding), (
                name,
                binding,
            )
