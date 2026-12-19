# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Order-preserving argument parsing for the ``sfm xform`` pipeline.

``xform`` is an ordered pipeline of repeatable, interleaved heterogeneous
options (``--rotate … --scale … --rotate …``). Click's ``kwargs`` collapses
each option into a per-option tuple that loses the cross-option ordering the
pipeline depends on, so the command walks its own argument list by hand here to
build the ordered list of transforms. The Click ``@option`` decorators on the
command itself still provide ``--help``, completion, and unknown-option
rejection; this module is the complementary ordered parser.

The two readings must agree. The walk follows Click's token rules (``--opt
value`` and ``--opt=value`` for a value option, the next token as a required
value even when it begins with ``-``, ``--`` ending the options), refuses any
option it does not know, and ``check_against_click`` compares what it read with
what Click collected, so an option Click accepted is never dropped silently.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import click
import numpy as np

from .._sfmtool.bench import REFINE_NORMALS_METHODS
from .._sfmtool.reconstruction import RangeExpr
from ._colour_model import CALIBRATE_COLOUR_MODEL_IMAGES
from . import (
    AddPatchBitmapsTransform,
    AddThumbnailsTransform,
    AlignToInputTransform,
    AlignToTransform,
    BundleAdjustTransform,
    CalibrateColourModelTransform,
    ClassifyPointsAtInfinityTransform,
    ClearInconsistentColourTransform,
    DropColourModelTransform,
    DropImageAdjustmentsTransform,
    DropPatchBitmapsTransform,
    DropPatchSurfacesTransform,
    DropThumbnailsTransform,
    ExcludeGlobFilter,
    ExcludeRangeFilter,
    FillSurfaceGapsTransform,
    FilterByPatchSizeTransform,
    FilterByReprojectionErrorTransform,
    FilterByZnccSelfSimilarityRadiusTransform,
    FindPointsAtInfinityTransform,
    IncludeGlobFilter,
    IncludeRangeFilter,
    LocalizeKeypointsTransform,
    MinimalTransform,
    PruneCoveredObservationsTransform,
    RefineKeypointsTransform,
    RefineNormalsTransform,
    RemoveIsolatedPointsFilter,
    RemoveLargeFeaturesFilter,
    RemoveNarrowTracksFilter,
    RemoveShortTracksFilter,
    RotateTransform,
    ScaleToMedianMeasurementTransform,
    ScaleTransform,
    SelectByDistributionFilter,
    SelectPointsFilter,
    SwitchCameraModelTransform,
    ToEmbeddedPatchesTransform,
    ToPatchSurfacesTransform,
    TranslateTransform,
)


def parse_angle(angle_str: str) -> float:
    """Parse angle string with unit suffix.

    Args:
        angle_str: Angle string like "90deg" or "1.57rad"

    Returns:
        Angle in radians
    """
    match = re.match(r"^([+-]?[\d.]+)(deg|degrees|rad|radians)$", angle_str.strip())
    if not match:
        raise ValueError(
            f"Invalid angle format: '{angle_str}'. Expected format: <number><unit> "
            f"where unit is 'deg', 'degrees', 'rad', or 'radians'"
        )

    value_str, unit = match.groups()
    value = float(value_str)

    if unit in ("deg", "degrees"):
        return np.radians(value)
    elif unit in ("rad", "radians"):
        return value
    else:
        raise ValueError(f"Unrecognized angle unit: {unit}")


def _parse_bool(value: str) -> bool:
    """Parse a ``key=value`` boolean flag (``true``/``false``/``1``/``0``/…)."""
    v = value.strip().lower()
    if v in ("true", "1", "yes", "on"):
        return True
    if v in ("false", "0", "no", "off"):
        return False
    raise ValueError(value)


def _parse_camera_list(value: str) -> list[int]:
    """Parse ``0+1+3`` into camera indexes."""
    return [int(v) for v in value.split("+") if v.strip()]


# What a value of each parser's own is, for the usage error on one that does
# not parse; a built-in caster is named by its type (``int``, ``float``).
_VALUE_NAMES: dict[Callable[[str], object], str] = {
    _parse_bool: "boolean (on, off, true, false, yes, no, 1 or 0)",
    _parse_camera_list: "camera list (camera indexes joined by '+')",
}


def _parse_kv_params(
    param: str, option_name: str, keys: dict[str, Callable[[str], object]]
) -> dict:
    """Parse one optional comma-separated ``key=value`` option's overrides."""
    kwargs: dict = {}
    for token in param.split(","):
        token = token.strip()
        if not token:
            # Tolerate empty segments, including a bare option or trailing comma.
            continue
        if "=" not in token:
            raise click.UsageError(
                f"Invalid {option_name} token '{token}': expected key=value"
            )
        key, value = token.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise click.UsageError(f"Invalid {option_name} token '{token}': empty key")
        if key not in keys:
            raise click.UsageError(
                f"Unknown {option_name} key '{key}' "
                f"(expected one of: {', '.join(sorted(keys))})"
            )
        if key in kwargs:
            raise click.UsageError(f"Duplicate {option_name} key '{key}'")
        caster = keys[key]
        if caster is str:
            kwargs[key] = value
        else:
            try:
                kwargs[key] = caster(value)
            except ValueError:
                raise click.UsageError(
                    f"Invalid value for {option_name} key '{key}': "
                    f"'{value}' is not a valid "
                    f"{_VALUE_NAMES.get(caster, caster.__name__)}"
                )
    return kwargs


def _take_arg(args: list[str], i: int, option: str) -> tuple[str, int]:
    """Return a required value and its index, preserving the missing-value error."""
    if i + 1 >= len(args):
        raise click.UsageError(f"{option} requires an argument")
    i += 1
    return args[i], i


# The --refine-normals keys: the binding's ``method``, and the masked-plane
# normal's ``colour_reading``.
_REFINE_NORMALS_KEYS: dict[str, Callable[[str], object]] = {
    "method": str,
    "colour_reading": _parse_bool,
}


def parse_refine_normals_params(param: str) -> RefineNormalsTransform:
    """Parse a ``--refine-normals`` value: empty, ``method=NAME`` and
    ``colour_reading=on|off``.

    An empty value turns each patch to its masked-plane normal;
    ``method=grown_plane`` turns it to its grown-plane normal instead, and
    ``method=pairwise_flow`` to its pairwise-flow normal.
    ``colour_reading=on`` has the masked-plane normal read a point by colour
    where the colour test judges its views; the other steps do not take it.
    The steps take no other settings here, and the photometric search's keys
    are gone. Blank comma segments are tolerated, as the ``key=value``
    options tolerate them; any other key, a malformed token, a method that is
    not one of ``REFINE_NORMALS_METHODS`` and ``colour_reading`` with another
    method raise ``click.UsageError``.
    """
    option = "--refine-normals"
    other = [
        token.strip()
        for token in param.split(",")
        if token.strip() and token.partition("=")[0].strip() not in _REFINE_NORMALS_KEYS
    ]
    if other:
        raise click.UsageError(
            f"{option} takes only the keys method and colour_reading, and was "
            f"given '{','.join(other)}'. It turns each patch to its "
            "masked-plane normal, or with method=grown_plane to its "
            "grown-plane normal or with method=pairwise_flow to its "
            "pairwise-flow normal, which take no other settings here; the keys "
            "of the photometric search it ran before were removed. A turned "
            "point's bitmap is rendered again where the reconstruction stores "
            "bitmaps, and --add-patch-bitmaps adds them."
        )
    kwargs = _parse_kv_params(param, option, _REFINE_NORMALS_KEYS)
    method = kwargs.get("method", "masked_plane")
    if "colour_reading" in kwargs and method != "masked_plane":
        raise click.UsageError(
            f"{option} colour_reading is a setting of the masked-plane normal, "
            f"and method is {method}"
        )
    try:
        return RefineNormalsTransform(**kwargs)
    except ValueError:
        raise click.UsageError(
            f"Invalid value for {option} key 'method': '{kwargs['method']}' "
            f"is not {', '.join(REFINE_NORMALS_METHODS[:-1])} "
            f"or {REFINE_NORMALS_METHODS[-1]}"
        )


# Each --refine-keypoints key maps to a caster for its value; the
# RefineKeypointsTransform constructor owns range/enum validation. Keys mirror
# the PatchCloud.refine_keypoints binding parameters. (Frame-sizing knobs live on
# `--to-embedded-patches`, the step that builds the patch frame; refine-keypoints
# reuses the stored frame and the stored per-observation seeds.)
_REFINE_KEYPOINTS_KEYS: dict[str, Callable[[str], object]] = {
    "bitmaps": _parse_bool,
    "resolution": int,
    "window": str,
    "window_sigma": float,
    "sampler": str,
    "max_gn_steps": int,
    "convergence_px": float,
    "max_offset_px": float,
}


def parse_refine_keypoints_params(param: str) -> RefineKeypointsTransform:
    """Parse a ``--refine-keypoints`` comma-separated ``key=value`` string.

    An empty string runs the binding defaults. Unknown keys, malformed tokens
    (no ``=`` or an empty key), and unparseable values raise
    ``click.UsageError``; range/enum validation is the transform constructor's
    job (its ``ValueError`` is re-raised as ``UsageError`` by the caller).
    """
    return RefineKeypointsTransform(
        **_parse_kv_params(param, "--refine-keypoints", _REFINE_KEYPOINTS_KEYS)
    )


# The two --add-patch-bitmaps keys. The other sub-pixel parameters tune a solve
# this step does not run, so they are not offered.
_ADD_PATCH_BITMAPS_KEYS: dict[str, Callable[[str], object]] = {
    "resolution": int,
    "sampler": str,
}


def parse_add_patch_bitmaps_params(param: str) -> AddPatchBitmapsTransform:
    """Parse an ``--add-patch-bitmaps`` comma-separated ``key=value`` string.

    An empty string renders at the defaults. Unknown keys, malformed tokens and
    unparseable values raise ``click.UsageError``; range and enum validation is
    the transform constructor's.
    """
    return AddPatchBitmapsTransform(
        **_parse_kv_params(param, "--add-patch-bitmaps", _ADD_PATCH_BITMAPS_KEYS)
    )


# The one --minimal key. ``wspath`` is the command-line spelling of the stated
# workspace path; Rust, Python and the wire all call it ``workspace_path``, and
# the CLI abbreviates it because it sits inside a comma-separated value.
_MINIMAL_KEYS: dict[str, Callable[[str], object]] = {
    "wspath": str,
}


def parse_minimal_params(param: str) -> MinimalTransform:
    """Parse a ``--minimal`` comma-separated ``key=value`` string.

    An empty string leaves the save measuring the workspace path, as every other
    save does. Unknown keys, malformed tokens and empty keys raise
    ``click.UsageError``.
    """
    kwargs = _parse_kv_params(param, "--minimal", _MINIMAL_KEYS)
    return MinimalTransform(workspace_path=kwargs.get("wspath"))


# Each --localize-keypoints key maps to a caster for its value; the
# LocalizeKeypointsTransform constructor owns range/enum validation. Keys mirror
# the PatchCloud.localize_keypoints binding parameters, plus the compaction cull
# `min_views`. (There is no `bitmaps` key: the localizer renders none, and the
# structural rebuild drops any stored ones as stale — run `--refine-keypoints`
# afterward to regenerate them, since that op renders bitmaps by default.)
_LOCALIZE_KEYPOINTS_KEYS: dict[str, Callable[[str], object]] = {
    "min_views": int,
    "search": float,
    "max_shift_px": float,
    "min_relative_zncc": float,
    "min_absolute_zncc": float,
    "max_member_zncc_self_similarity_radius": float,
    "min_grazing_cos": float,
    "resolution": int,
    "window": str,
    "window_sigma": float,
    "sampler": str,
    "search_strategy": str,
}


def parse_localize_keypoints_params(param: str) -> LocalizeKeypointsTransform:
    """Parse a ``--localize-keypoints`` comma-separated ``key=value`` string.

    An empty string runs the binding defaults (plus ``min_views=2``). Unknown
    keys, malformed tokens (no ``=`` or an empty key), and unparseable values
    raise ``click.UsageError``; range/enum validation is the transform
    constructor's job (its ``ValueError`` is re-raised as ``UsageError`` by the
    caller).
    """
    return LocalizeKeypointsTransform(
        **_parse_kv_params(param, "--localize-keypoints", _LOCALIZE_KEYPOINTS_KEYS)
    )


# Each --bundle-adjust key maps to a caster; the transform and the adjustment
# own the range checks. `principal_point` and the four per-image keys are the
# `CameraRelease` field names, and `scanlines` abbreviates the binding's
# `rolling_shutter_scanlines`, as `wspath` abbreviates `workspace_path` inside
# a comma-separated value.
_BUNDLE_ADJUST_KEYS: dict[str, Callable[[str], object]] = {
    "cameras": _parse_camera_list,
    "cross": _parse_bool,
    "principal_point": _parse_bool,
    "image_focal": _parse_bool,
    "image_principal_point": _parse_bool,
    "image_radial_bspline": _parse_bool,
    "image_rolling_shutter": _parse_bool,
    "scanlines": str,
    "trend": _parse_bool,
}


def parse_bundle_adjust_params(param: str) -> BundleAdjustTransform:
    """Parse a ``--bundle-adjust`` comma-separated ``key=value`` string.

    An empty string is the bare option. ``cameras=0+1`` releases the lens of
    those cameras only and holds the rest. ``cross=off`` keeps every point in
    the representation it has rather than letting the storage decision move it
    between a position and a direction. ``principal_point=on`` releases the
    shared principal point of each released camera. ``image_focal=on``,
    ``image_principal_point=on``, ``image_radial_bspline=on`` and
    ``image_rolling_shutter=on`` release that field of each image on the
    released cameras, and ``scanlines=rows``, ``columns`` or ``unknown`` (any
    case) chooses the scanlines the rolling-shutter rates are solved on.
    ``trend=off`` turns off the trend regularization of a released spline,
    which is on by default.
    """
    kwargs = _parse_kv_params(param, "--bundle-adjust", _BUNDLE_ADJUST_KEYS)
    scanlines = kwargs.get("scanlines")
    if scanlines is not None:
        scanlines = scanlines.upper()
        if scanlines not in ("ROWS", "COLUMNS", "UNKNOWN"):
            raise click.UsageError(
                "Invalid value for --bundle-adjust key 'scanlines': "
                f"'{kwargs['scanlines']}' is not rows, columns or unknown"
            )
    return BundleAdjustTransform(
        release_principal_point=kwargs.get("principal_point", False),
        cameras=kwargs.get("cameras"),
        cross=kwargs.get("cross", True),
        image_focal=kwargs.get("image_focal", False),
        image_principal_point=kwargs.get("image_principal_point", False),
        image_radial_bspline=kwargs.get("image_radial_bspline", False),
        image_rolling_shutter=kwargs.get("image_rolling_shutter", False),
        scanlines=scanlines,
        trend=kwargs.get("trend", True),
    )


def _parse_parameter_list(value: str) -> list[str]:
    """Parse ``principal_point+focal`` into per-image parameter names."""
    return [v.strip() for v in value.split("+") if v.strip()]


_VALUE_NAMES[_parse_parameter_list] = "parameter list (names joined by '+')"

# The --drop-image-adjustments keys: the cameras, as --camera-model takes them,
# and the parameters, by the names a camera's `per_image_adjustments` lists.
_DROP_IMAGE_ADJUSTMENTS_KEYS: dict[str, Callable[[str], object]] = {
    "parameters": _parse_parameter_list,
    "cameras": _parse_camera_list,
}


def parse_drop_image_adjustments_params(param: str) -> DropImageAdjustmentsTransform:
    """Parse ``parameters=principal_point+focal[,cameras=0+1]``.

    ``parameters=`` is required. Unknown keys, malformed tokens, a missing
    ``parameters=`` and a name that is not a per-image parameter raise
    ``click.UsageError``.
    """
    option = "--drop-image-adjustments"
    kwargs = _parse_kv_params(param, option, _DROP_IMAGE_ADJUSTMENTS_KEYS)
    if "parameters" not in kwargs:
        raise click.UsageError(
            f"{option} needs parameters=, the per-image parameters to drop "
            "joined by '+' (focal, principal_point, radial_bspline, "
            "rolling_shutter)"
        )
    try:
        return DropImageAdjustmentsTransform(
            kwargs["parameters"], cameras=kwargs.get("cameras")
        )
    except ValueError as e:
        raise click.UsageError(f"Invalid {option} parameter '{param}': {e}")


# Each --to-embedded-patches key maps to a caster; the transform constructor owns
# range/enum validation. Keys mirror the ToEmbeddedPatchesTransform parameters.
_TO_EMBEDDED_PATCHES_KEYS: dict[str, Callable[[str], object]] = {
    "normal": str,
    "k_neighbors": int,
    "extent": str,
    "extent_value": float,
    "feature_reduce": str,
    "pixel_reduce": str,
}


def parse_to_embedded_patches_params(param: str) -> ToEmbeddedPatchesTransform:
    """Parse a ``--to-embedded-patches`` comma-separated ``key=value`` string.

    An empty string runs the defaults. Unknown keys, malformed tokens, and
    unparseable values raise ``click.UsageError``; range/enum validation is the
    transform constructor's job.
    """
    return ToEmbeddedPatchesTransform(
        **_parse_kv_params(param, "--to-embedded-patches", _TO_EMBEDDED_PATCHES_KEYS)
    )


def auto_output_path(input_path: Path, suffix: str = "transformed") -> Path:
    """Generate an output path of the form {stem}-{suffix}[-N].sfmr next to the input.

    Picks ``{stem}-{suffix}.sfmr`` if available, otherwise the smallest counter
    starting at 2: ``{stem}-{suffix}-2.sfmr``, ``-3.sfmr``, ... ``suffix`` defaults
    to ``transformed`` (``sfm xform``); ``sfm embed-patches`` passes ``embedded``.
    """
    base = input_path.with_name(f"{input_path.stem}-{suffix}.sfmr")
    if not base.exists():
        return base
    counter = 2
    while True:
        candidate = input_path.with_name(f"{input_path.stem}-{suffix}-{counter}.sfmr")
        if not candidate.exists():
            return candidate
        counter += 1


_CAMERA_MODEL_KEYS: dict[str, Callable[[str], object]] = {
    "coeffs": int,
    "fit_to": float,
    "spline_domain": float,
    "cameras": _parse_camera_list,
}


def parse_camera_model_params(param: str) -> SwitchCameraModelTransform:
    """Parse ``MODEL[,coeffs=N,fit_to=DEG,spline_domain=DEG,cameras=0+1]``."""
    camera_model, _, rest = param.partition(",")
    if not camera_model.strip():
        raise click.UsageError("--camera-model needs a model name first")
    kwargs = _parse_kv_params(rest, "--camera-model", _CAMERA_MODEL_KEYS)
    try:
        return SwitchCameraModelTransform(
            camera_model,
            coeff_count=kwargs.get("coeffs"),
            theta_fit_deg=kwargs.get("fit_to"),
            spline_domain_deg=kwargs.get("spline_domain"),
            cameras=kwargs.get("cameras"),
        )
    except ValueError as e:
        raise click.UsageError(f"Invalid --camera-model parameter '{param}': {e}")


def _parse_scalar(
    param: str,
    option: str,
    caster: Callable,
    constructor: Callable,
    *,
    catch_constructor: bool = False,
):
    """Parse a single required value, retaining the option's diagnostic."""
    try:
        value = caster(param)
    except ValueError as e:
        raise click.UsageError(f"Invalid {option} parameter '{param}': {e}")
    if catch_constructor:
        try:
            return constructor(value)
        except ValueError as e:
            raise click.UsageError(f"Invalid {option} parameter '{param}': {e}")
    return constructor(value)


def _parse_optional(param: str, option: str, parser: Callable):
    try:
        return parser(param)
    except ValueError as e:
        raise click.UsageError(f"Invalid {option} parameter: {e}")


def _parse_rotate(param: str, _max_features: int | None):
    parts = param.split(",")
    if len(parts) != 4:
        raise click.UsageError(
            f"--rotate expects 4 comma-separated values (axisX,axisY,axisZ,angle), got: {param}"
        )
    try:
        axis_x = float(parts[0])
        axis_y = float(parts[1])
        axis_z = float(parts[2])
        angle_rad = parse_angle(parts[3])
    except ValueError as e:
        raise click.UsageError(f"Invalid --rotate parameter '{param}': {e}")
    return RotateTransform(np.array([axis_x, axis_y, axis_z]), angle_rad)


def _parse_translate(param: str, _max_features: int | None):
    parts = param.split(",")
    if len(parts) != 3:
        raise click.UsageError(
            f"--translate expects 3 comma-separated values (X,Y,Z), got: {param}"
        )
    try:
        x, y, z = (float(part) for part in parts)
    except ValueError as e:
        raise click.UsageError(f"Invalid --translate parameter '{param}': {e}")
    return TranslateTransform(np.array([x, y, z]))


def _parse_remove_isolated(param: str, _max_features: int | None):
    parts = param.split(",")
    if len(parts) != 2:
        raise click.UsageError(
            f"--remove-isolated expects 2 comma-separated values (factor,value_spec), got: {param}"
        )
    try:
        factor = float(parts[0])
    except ValueError as e:
        raise click.UsageError(f"Invalid factor in --remove-isolated '{param}': {e}")
    return RemoveIsolatedPointsFilter(factor, parts[1])


def _parse_include_by_distribution(param: str, _max_features: int | None):
    parts = param.split(",")
    try:
        count = int(parts[0])
    except ValueError as e:
        raise click.UsageError(
            f"Invalid --include-by-distribution parameter '{param}': {e}"
        )
    if count < 2:
        raise click.UsageError(
            f"--include-by-distribution COUNT must be >= 2, got {count}"
        )
    verbose = False
    for modifier in parts[1:]:
        if modifier.strip() == "verbose":
            verbose = True
        else:
            raise click.UsageError(
                f"Unknown --include-by-distribution modifier '{modifier}' "
                "(expected 'verbose')"
            )
    return SelectByDistributionFilter(count, verbose=verbose)


# The --select-points keys after COUNT, each with its caster.
_SELECT_POINTS_KEYS: dict[str, Callable[[str], object]] = {
    "per_image": int,
    "min_per_image": int,
    "order": str,
    "seed": int,
}

# The orders --select-points offers: the binding's "rank" needs a number per
# point, which a command line has no way to give.
_SELECT_POINTS_ORDERS = ("random", "spread")


def _parse_select_points(param: str, _max_features: int | None):
    """Parse ``COUNT[,per_image=N][,min_per_image=M][,order=O][,seed=S]``."""
    count_text, _, rest = param.partition(",")
    try:
        count = int(count_text)
    except ValueError:
        raise click.UsageError(
            f"Invalid --select-points parameter '{param}': COUNT "
            f"'{count_text.strip()}' is not an integer"
        )
    kwargs = _parse_kv_params(rest, "--select-points", _SELECT_POINTS_KEYS)
    # The binding takes unsigned counts, so a negative one would fail only
    # once the reconstruction is loaded; say so here, naming the value.
    for name, value, least in (
        ("COUNT", count, 1),
        ("per_image", kwargs.get("per_image"), 1),
        ("min_per_image", kwargs.get("min_per_image"), 0),
        ("seed", kwargs.get("seed"), 0),
    ):
        if value is not None and value < least:
            raise click.UsageError(
                f"--select-points {name} must be >= {least}, got {value}"
            )
    order = kwargs.get("order", "random")
    if order not in _SELECT_POINTS_ORDERS:
        raise click.UsageError(
            f"Invalid value for --select-points key 'order': '{order}' is not "
            "random or spread"
        )
    return SelectPointsFilter(count, **kwargs)


# The --prune-covered-observations keys, each with its caster; they are the
# keyword arguments of EditedReconstruction.prune_covered_observations, which
# owns the defaults and refuses a value outside its range.
_PRUNE_COVERED_KEYS: dict[str, Callable[[str], object]] = {
    "footprint_fraction": float,
    "ratio": float,
    "min_fine_radius_px": float,
    "min_observations": int,
}


def parse_prune_covered_params(param: str) -> PruneCoveredObservationsTransform:
    """Parse a ``--prune-covered-observations`` ``key=value`` string.

    An empty string takes the binding's defaults. A negative
    ``min_observations``, which the binding's unsigned count could not take,
    is a usage error here, naming the value; a minimum of 0 reaches the
    operation, which refuses it.
    """
    kwargs = _parse_kv_params(
        param, "--prune-covered-observations", _PRUNE_COVERED_KEYS
    )
    least = kwargs.get("min_observations")
    if least is not None and least < 0:
        raise click.UsageError(
            f"--prune-covered-observations min_observations must not be negative, got {least}"
        )
    return PruneCoveredObservationsTransform(**kwargs)


# The --fill-surface-gaps keys, each with its caster. All but ``report`` are
# keyword arguments of sfmtool.bench.fill_surface_gaps, which owns the
# defaults and refuses a value outside its range; ``report`` is the path the
# step writes the run's report to.
_FILL_SURFACE_GAPS_KEYS: dict[str, Callable[[str], object]] = {
    "keypoint_sigma_px": float,
    "noise_bar_sigmas": float,
    "max_size_ratio": float,
    "min_separation": float,
    "max_separation": float,
    "min_shared_share": float,
    "max_slope_difference": float,
    "min_views": int,
    "min_included_share": float,
    "settled_half_extents": float,
    "max_fits": int,
    "colour_reading": _parse_bool,
    "report": str,
}


def parse_fill_surface_gaps_params(param: str) -> FillSurfaceGapsTransform:
    """Parse a ``--fill-surface-gaps`` ``key=value`` string.

    An empty string takes the binding's defaults and writes no report. A
    negative ``min_views`` or ``max_fits``, which the binding's unsigned
    counts could not take, and a ``report`` with no path are usage errors
    here; any other value reaches the operation, which refuses one outside
    its range.
    """
    option = "--fill-surface-gaps"
    kwargs = _parse_kv_params(param, option, _FILL_SURFACE_GAPS_KEYS)
    for name in ("min_views", "max_fits"):
        count = kwargs.get(name)
        if count is not None and count < 0:
            raise click.UsageError(f"{option} {name} must not be negative, got {count}")
    if kwargs.get("report") == "":
        raise click.UsageError(f"{option} report needs a path, as in report=PATH")
    return FillSurfaceGapsTransform(**kwargs)


# The one --calibrate-colour-model key: which images the calibration fits.
_CALIBRATE_COLOUR_MODEL_KEYS: dict[str, Callable[[str], object]] = {
    "images": str,
}


def parse_calibrate_colour_model_params(param: str) -> CalibrateColourModelTransform:
    """Parse a ``--calibrate-colour-model`` value: empty, or ``images=WHICH``.

    An empty value and ``images=all`` calibrate jointly, every image and every
    camera's vignetting together; ``images=uncalibrated`` calibrates only the
    images the colour model holds as not calibrated. Any other key, a
    malformed token and another ``images`` value raise ``click.UsageError``.
    """
    option = "--calibrate-colour-model"
    kwargs = _parse_kv_params(param, option, _CALIBRATE_COLOUR_MODEL_KEYS)
    images = kwargs.get("images", "all")
    if images not in CALIBRATE_COLOUR_MODEL_IMAGES:
        raise click.UsageError(
            f"Invalid value for {option} key 'images': '{images}' is not "
            f"{' or '.join(CALIBRATE_COLOUR_MODEL_IMAGES)}"
        )
    return CalibrateColourModelTransform(images=images)


# The --clear-inconsistent-colour keys, each with its caster; they are the
# keyword arguments of SfmrReconstruction.clear_inconsistent_colour, which
# owns the defaults and refuses a value outside its range.
_CLEAR_INCONSISTENT_COLOUR_KEYS: dict[str, Callable[[str], object]] = {
    "texel_quantile": float,
    "view_quantile": float,
    "max_flagged_share_surface": float,
    "max_flagged_share_flat": float,
    "min_null_pairs": int,
    "pair_max_angle_deg": float,
    "pair_max_scale_ratio": float,
    "sampler": str,
}


def parse_clear_inconsistent_colour_params(
    param: str,
) -> ClearInconsistentColourTransform:
    """Parse a ``--clear-inconsistent-colour`` ``key=value`` string.

    An empty string takes the binding's defaults. A negative
    ``min_null_pairs``, which the binding's unsigned count could not take, is
    a usage error here, naming the value; any other value reaches the step,
    which refuses one outside its range.
    """
    option = "--clear-inconsistent-colour"
    kwargs = _parse_kv_params(param, option, _CLEAR_INCONSISTENT_COLOUR_KEYS)
    pairs = kwargs.get("min_null_pairs")
    if pairs is not None and pairs < 0:
        raise click.UsageError(
            f"{option} min_null_pairs must not be negative, got {pairs}"
        )
    return ClearInconsistentColourTransform(**kwargs)


def _parse_find_points_at_infinity(param: str, max_features: int | None):
    """Parse ``eps_deg[,desc_thresh[,min_views[,sigma_px]]]``.

    A negative ``min_views``, which the binding's unsigned count could not
    take, is a usage error here; any other value reaches the operation, which
    refuses one outside its range.
    """
    parts = param.split(",")
    if not 1 <= len(parts) <= 4:
        raise click.UsageError(
            "--find-points-at-infinity expects "
            "eps_deg[,desc_thresh[,min_views[,sigma_px]]], "
            f"got: {param}"
        )
    try:
        eps_deg = float(parts[0])
        desc_thresh = float(parts[1]) if len(parts) > 1 else 200.0
        min_views = int(parts[2]) if len(parts) > 2 else 2
        sigma_px = float(parts[3]) if len(parts) > 3 else None
    except ValueError as e:
        raise click.UsageError(
            f"Invalid --find-points-at-infinity parameter '{param}': {e}"
        )
    if min_views < 0:
        raise click.UsageError(
            f"--find-points-at-infinity min_views must not be negative, got {min_views}"
        )
    try:
        return FindPointsAtInfinityTransform(
            eps_deg,
            desc_thresh,
            min_views,
            max_features=max_features,
            sigma_px=sigma_px,
        )
    except ValueError as e:
        raise click.UsageError(
            f"Invalid --find-points-at-infinity parameter '{param}': {e}"
        )


def _parse_classify_points_at_infinity(param: str, _max_features: int | None):
    """An optional ``sigma_px`` override; bare means the measured noise."""
    if not param.strip():
        return ClassifyPointsAtInfinityTransform()
    return _parse_scalar(
        param,
        "--classify-points-at-infinity",
        float,
        ClassifyPointsAtInfinityTransform,
        catch_constructor=True,
    )


# The rule says whether a value is absent ("none"), required ("required": joined
# with "=" or the next token, whatever it starts with), or optional ("optional":
# joined with "=" or the next token when that token is not an option).
# Builders keep each option's validation and error text near its registration.
_TRANSFORM_OPTIONS: dict[str, tuple[str, Callable[[str, int | None], object]]] = {
    "--rotate": ("required", _parse_rotate),
    "--translate": ("required", _parse_translate),
    "--scale": (
        "required",
        lambda p, _: _parse_scalar(p, "--scale", float, ScaleTransform),
    ),
    "--scale-to-median-measurement": (
        "required",
        lambda p, _: _parse_scalar(
            p,
            "--scale-to-median-measurement",
            str,
            ScaleToMedianMeasurementTransform,
            catch_constructor=True,
        ),
    ),
    "--remove-short-tracks": (
        "required",
        lambda p, _: _parse_scalar(
            p, "--remove-short-tracks", int, RemoveShortTracksFilter
        ),
    ),
    "--bundle-adjust": (
        "optional",
        lambda p, _: _parse_optional(p, "--bundle-adjust", parse_bundle_adjust_params),
    ),
    "--drop-thumbnails": ("none", lambda _p, _: DropThumbnailsTransform()),
    "--drop-patch-bitmaps": ("none", lambda _p, _: DropPatchBitmapsTransform()),
    "--add-thumbnails": ("none", lambda _p, _: AddThumbnailsTransform()),
    "--minimal": (
        "optional",
        lambda p, _: _parse_optional(p, "--minimal", parse_minimal_params),
    ),
    "--add-patch-bitmaps": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--add-patch-bitmaps", parse_add_patch_bitmaps_params
        ),
    ),
    "--refine-normals": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--refine-normals", parse_refine_normals_params
        ),
    ),
    "--refine-keypoints": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--refine-keypoints", parse_refine_keypoints_params
        ),
    ),
    "--localize-keypoints": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--localize-keypoints", parse_localize_keypoints_params
        ),
    ),
    "--to-embedded-patches": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--to-embedded-patches", parse_to_embedded_patches_params
        ),
    ),
    "--to-patch-surfaces": ("none", lambda _p, _: ToPatchSurfacesTransform()),
    "--drop-patch-surfaces": ("none", lambda _p, _: DropPatchSurfacesTransform()),
    "--calibrate-colour-model": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--calibrate-colour-model", parse_calibrate_colour_model_params
        ),
    ),
    "--drop-colour-model": ("none", lambda _p, _: DropColourModelTransform()),
    "--clear-inconsistent-colour": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--clear-inconsistent-colour", parse_clear_inconsistent_colour_params
        ),
    ),
    "--remove-narrow-tracks": (
        "required",
        lambda p, _: _parse_scalar(
            p, "--remove-narrow-tracks", parse_angle, RemoveNarrowTracksFilter
        ),
    ),
    "--remove-isolated": ("required", _parse_remove_isolated),
    "--align-to": ("required", lambda p, _: AlignToTransform(Path(p))),
    "--align-to-input": ("none", lambda _p, _: AlignToInputTransform()),
    "--remove-large-features": (
        "required",
        lambda p, _: _parse_scalar(
            p, "--remove-large-features", float, RemoveLargeFeaturesFilter
        ),
    ),
    "--filter-by-reprojection-error": (
        "required",
        lambda p, _: _parse_scalar(
            p,
            "--filter-by-reprojection-error",
            float,
            FilterByReprojectionErrorTransform,
        ),
    ),
    "--filter-by-zncc-self-similarity-radius": (
        "required",
        lambda p, _: _parse_scalar(
            p,
            "--filter-by-zncc-self-similarity-radius",
            float,
            FilterByZnccSelfSimilarityRadiusTransform,
            catch_constructor=True,
        ),
    ),
    "--filter-by-patch-size": (
        "required",
        lambda p, _: _parse_scalar(
            p,
            "--filter-by-patch-size",
            float,
            FilterByPatchSizeTransform,
            catch_constructor=True,
        ),
    ),
    "--include-range": (
        "required",
        lambda p, _: _parse_scalar(p, "--include-range", RangeExpr, IncludeRangeFilter),
    ),
    "--exclude-range": (
        "required",
        lambda p, _: _parse_scalar(p, "--exclude-range", RangeExpr, ExcludeRangeFilter),
    ),
    "--include-glob": ("required", lambda p, _: IncludeGlobFilter(p)),
    "--exclude-glob": ("required", lambda p, _: ExcludeGlobFilter(p)),
    "--include-by-distribution": ("required", _parse_include_by_distribution),
    "--select-points": ("required", _parse_select_points),
    "--prune-covered-observations": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--prune-covered-observations", parse_prune_covered_params
        ),
    ),
    "--fill-surface-gaps": (
        "optional",
        lambda p, _: _parse_optional(
            p, "--fill-surface-gaps", parse_fill_surface_gaps_params
        ),
    ),
    "--camera-model": ("required", lambda p, _: parse_camera_model_params(p)),
    "--drop-image-adjustments": (
        "required",
        lambda p, _: parse_drop_image_adjustments_params(p),
    ),
    "--find-points-at-infinity": ("required", _parse_find_points_at_infinity),
    "--classify-points-at-infinity": ("optional", _parse_classify_points_at_infinity),
}


# Options of the command that are not ordered transforms, with their value rule.
# Click supplies their values through ``kwargs``; the walk only steps over them.
# ``--help``/``-h`` are eager and end the command before the walk runs, but are
# listed so the table covers every option the command declares.
_GLOBAL_OPTIONS: dict[str, str] = {
    "--max-features": "required",
    "--help": "none",
    "-h": "none",
}

# The key under which ``OrderedArgsCommand`` keeps the command's argument list.
_ARGS_META_KEY = "sfmtool.xform.args"


class OrderedArgsCommand(click.Command):
    """A Click command that keeps its own argument list for the ordered walk.

    Reading the list Click was handed, rather than ``sys.argv``, means the walk
    sees exactly the tokens Click parsed, wherever the positional arguments sit
    among the options and however the command was invoked.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        ctx.meta[_ARGS_META_KEY] = list(args)
        return super().parse_args(ctx, args)


def command_args(ctx: click.Context) -> list[str]:
    """Return the argument list an ``OrderedArgsCommand`` was handed."""
    return ctx.meta[_ARGS_META_KEY]


@dataclass
class ParsedXformArgs:
    """The result of one ordered walk over the ``xform`` arguments."""

    transforms: list = field(default_factory=list)
    # Tokens that are neither an option nor an option's value, in order.
    positionals: list[str] = field(default_factory=list)
    # Each transform option's raw values in command-line order ("" for an
    # optional-value option given bare, and for a value-free option).
    values: dict[str, list[str]] = field(default_factory=dict)


def _is_option_token(token: str) -> bool:
    """Whether Click reads ``token`` as an option rather than as a value."""
    return token.startswith("-") and len(token) > 1


def parse_xform_args(
    args: list[str], max_features: int | None = None
) -> ParsedXformArgs:
    """Walk the ``xform`` argument list, building the transforms in order.

    A required value is written ``--opt value`` or ``--opt=value``; the
    separated form takes the next token whatever it starts with, so
    ``--translate -1,2,3`` reads as Click reads it. An optional value is joined,
    or is the next token when that token is not an option. A value-free option
    given ``=value``, and any option this command does not declare, raise
    ``click.UsageError``. After ``--`` every token is positional.

    ``max_features`` is a global value option (not an ordered transform); it is
    obtained from the Click ``kwargs`` and shared by every
    ``--find-points-at-infinity`` operation in the chain.
    """
    parsed = ParsedXformArgs()
    options_ended = False
    i = 0
    while i < len(args):
        arg = args[i]
        if not options_ended and arg == "--":
            options_ended = True
            i += 1
            continue
        if options_ended or not _is_option_token(arg):
            parsed.positionals.append(arg)
            i += 1
            continue

        option, separator, joined_value = arg.partition("=")
        spec = _TRANSFORM_OPTIONS.get(option)
        if spec is not None:
            value_rule, build = spec
        elif option in _GLOBAL_OPTIONS:
            value_rule, build = _GLOBAL_OPTIONS[option], None
        else:
            raise click.UsageError(f"No such option: {option}")

        if value_rule == "none":
            if separator:
                raise click.UsageError(f"{option} does not take a value")
            param = ""
        elif separator:
            param = joined_value
        elif value_rule == "required":
            param, i = _take_arg(args, i, option)
        elif i + 1 < len(args) and not _is_option_token(args[i + 1]):
            i += 1
            param = args[i]
        else:
            param = ""

        if build is not None:
            parsed.values.setdefault(option, []).append(param)
            parsed.transforms.append(build(param, max_features))
        i += 1

    _mark_minimal_restores(parsed.transforms)
    return parsed


def parse_transform_args(args: list[str], max_features: int | None = None) -> list:
    """Parse a list of transform options into the ordered transforms.

    The list holds options only; a positional token raises ``click.UsageError``
    rather than being skipped.
    """
    parsed = parse_xform_args(args, max_features=max_features)
    if parsed.positionals:
        raise click.UsageError(f"Unexpected argument: {parsed.positionals[0]}")
    return parsed.transforms


def check_against_click(
    parsed: ParsedXformArgs, kwargs: dict, paths: list[str | None]
) -> None:
    """Raise ``click.UsageError`` where the ordered walk and Click disagree.

    ``kwargs`` is the command's Click keyword arguments and ``paths`` its
    positional arguments as Click bound them (``None`` for an omitted one).
    Each transform option's values must match Click's tuple one for one, and
    the positional tokens must be the paths, so every option Click accepted is
    in the ordered chain.
    """
    given_paths = [p for p in paths if p is not None]
    if parsed.positionals != given_paths:
        raise click.UsageError(
            f"The ordered option reading found the arguments {parsed.positionals}, "
            f"but the command received {given_paths}"
        )
    for option, (value_rule, _build) in _TRANSFORM_OPTIONS.items():
        read = parsed.values.get(option, [])
        expected = [True] * len(read) if value_rule == "none" else read
        received = list(kwargs.get(option[2:].replace("-", "_"), ()))
        if received != expected:
            raise click.UsageError(
                f"The ordered option reading found {option} values {read}, "
                f"but the command received {received}"
            )


def _mark_minimal_restores(transforms: list) -> None:
    """Flag each ``--add-*`` step that follows a ``--minimal``."""
    # An --add-* step after --minimal restores part of what the shorthand
    # dropped; it says so when it runs, so the combination reads as intended.
    seen_minimal = False
    for transform in transforms:
        if isinstance(transform, MinimalTransform):
            seen_minimal = True
        elif seen_minimal and isinstance(
            transform, (AddThumbnailsTransform, AddPatchBitmapsTransform)
        ):
            transform.restores_minimal = True
