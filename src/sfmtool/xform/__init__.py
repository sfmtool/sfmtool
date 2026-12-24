# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Transformation pipeline for SfM reconstructions."""

from .._sfmtool.reconstruction import SfmrReconstruction
from ._align_to import AlignToTransform
from ._align_to_input import AlignToInputTransform
from ._apply import apply_transforms
from ._bundle_adjust import BundleAdjustTransform
from ._colour_model import CalibrateColourModelTransform, DropColourModelTransform
from ._drop_image_adjustments import DropImageAdjustmentsTransform
from ._filter_by_image_range import (
    ExcludeGlobFilter,
    ExcludeRangeFilter,
    IncludeGlobFilter,
    IncludeRangeFilter,
)
from ._filter_by_patch_size import FilterByPatchSizeTransform
from ._filter_by_reprojection_error import FilterByReprojectionErrorTransform
from ._filter_by_zncc_self_similarity_radius import (
    FilterByZnccSelfSimilarityRadiusTransform,
)
from ._inconsistent_colour import ClearInconsistentColourTransform
from ._heavy_columns import (
    AddPatchBitmapsTransform,
    AddThumbnailsTransform,
    DropPatchBitmapsTransform,
    DropThumbnailsTransform,
    MinimalTransform,
)
from ._find_points_at_infinity import (
    ClassifyPointsAtInfinityTransform,
    FindPointsAtInfinityTransform,
)
from ._expand_track_views import ExpandTrackViewsTransform
from ._fill_surface_gaps import FillSurfaceGapsTransform
from ._interface import Transform
from ._localize_keypoints import LocalizeKeypointsTransform
from ._patch_surfaces import DropPatchSurfacesTransform, ToPatchSurfacesTransform
from ._point_filters import (
    RemoveIsolatedPointsFilter,
    RemoveLargeFeaturesFilter,
    RemoveNarrowTracksFilter,
    RemoveShortTracksFilter,
)
from ._prune_covered_observations import PruneCoveredObservationsTransform
from ._refine_keypoints import RefineKeypointsTransform
from ._refine_normals import RefineNormalsTransform
from ._rotate import RotateTransform
from ._scale import ScaleTransform
from ._scale_to_median_measurement import ScaleToMedianMeasurementTransform
from ._select_by_distribution import SelectByDistributionFilter
from ._select_points import SelectPointsFilter
from ._similarity import SimilarityTransform
from ._switch_camera_model import SwitchCameraModelTransform
from ._to_embedded_patches import ToEmbeddedPatchesTransform
from ._translate import TranslateTransform

__all__ = [
    "SfmrReconstruction",
    "Transform",
    "RotateTransform",
    "TranslateTransform",
    "ScaleTransform",
    "ScaleToMedianMeasurementTransform",
    "RemoveShortTracksFilter",
    "RemoveNarrowTracksFilter",
    "RemoveIsolatedPointsFilter",
    "RemoveLargeFeaturesFilter",
    "FilterByReprojectionErrorTransform",
    "FilterByZnccSelfSimilarityRadiusTransform",
    "FilterByPatchSizeTransform",
    "FindPointsAtInfinityTransform",
    "ClassifyPointsAtInfinityTransform",
    "IncludeRangeFilter",
    "ExcludeRangeFilter",
    "IncludeGlobFilter",
    "ExcludeGlobFilter",
    "SelectByDistributionFilter",
    "SelectPointsFilter",
    "PruneCoveredObservationsTransform",
    "ExpandTrackViewsTransform",
    "FillSurfaceGapsTransform",
    "BundleAdjustTransform",
    "DropImageAdjustmentsTransform",
    "LocalizeKeypointsTransform",
    "RefineKeypointsTransform",
    "RefineNormalsTransform",
    "AlignToTransform",
    "AlignToInputTransform",
    "SimilarityTransform",
    "SwitchCameraModelTransform",
    "ToEmbeddedPatchesTransform",
    "ToPatchSurfacesTransform",
    "DropPatchSurfacesTransform",
    "CalibrateColourModelTransform",
    "DropColourModelTransform",
    "ClearInconsistentColourTransform",
    "DropThumbnailsTransform",
    "DropPatchBitmapsTransform",
    "AddThumbnailsTransform",
    "AddPatchBitmapsTransform",
    "MinimalTransform",
    "apply_transforms",
]
