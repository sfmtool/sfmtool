# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Transform reconstruction command."""

import click

from .._cli_utils import timed_command
from .._sfmtool.ops import op_help, sift_index_path
from ._sfmr_path import check_sfmr_path
from ..xform import apply_transforms
from ..xform._arg_parser import (
    OrderedArgsCommand,
    auto_output_path,
    check_against_click,
    command_args,
    parse_xform_args,
)


def _print_op_help(ctx: click.Context, param: click.Parameter, op: str | None) -> None:
    """Print what the op ``op`` does and its settings, and exit."""
    if op is None or ctx.resilient_parsing:
        return
    try:
        text = op_help(op)
    except ValueError as e:
        raise click.UsageError(f"Invalid value for --op-help: {e}")
    click.echo(text, nl=False)
    ctx.exit()


@click.command("xform", cls=OrderedArgsCommand)
@timed_command
@click.help_option("--help", "-h")
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path(), required=False)
@click.option(
    "--rotate",
    multiple=True,
    help="Rotate around axis: axisX,axisY,axisZ,angle (e.g., '0,1,0,90deg')",
)
@click.option(
    "--translate",
    multiple=True,
    help="Translate by vector: X,Y,Z (e.g., '3,5,-2')",
)
@click.option(
    "--scale",
    multiple=True,
    help="Scale by factor: S (e.g., '2.0')",
)
@click.option(
    "--scale-to-median-measurement",
    multiple=True,
    metavar="UNIT",
    help=(
        "Scale to a physical unit (mm, cm, m, in or ft) by the median of the "
        "factors the stored distance measurements give, and declare that unit "
        "as the world-space unit. Prints each measurement's factor, the ones "
        "left out and why, and the spread (e.g. 'mm')."
    ),
)
@click.option(
    "--remove-short-tracks",
    multiple=True,
    help="Remove points with track length <= size (e.g., '2')",
)
@click.option(
    "--bundle-adjust",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Apply bundle adjustment to refine camera poses and 3D points. A "
        "reconstruction with a SFMTOOL_FISHEYE or SFMTOOL_PINHOLE camera is "
        "adjusted by sfmtool with the focal and the lens distortion released, "
        "and each point stored as a position or a direction by its rays at the "
        "end; 'cameras=0+1' releases only those cameras' lenses, and "
        "'cross=off' keeps every point in the representation it has (e.g. "
        "'--bundle-adjust cameras=0,cross=off'). 'principal_point=on' releases "
        "each released camera's principal point too. 'image_focal=on', "
        "'image_principal_point=on', 'image_radial_bspline=on' and "
        "'image_rolling_shutter=on' release that field of each image, by "
        "sfmtool's adjustment, and 'scanlines=rows|columns|unknown' chooses the "
        "scanlines the rolling-shutter rates are solved on. A released spline's "
        "weakly supported coefficients are placed on a global trend; "
        "'trend=off' turns that off."
    ),
)
@click.option(
    "--refine-normals",
    is_flag=False,
    flag_value="",
    multiple=True,
    metavar="[OP][,KEY=VALUE]...",
    help=(
        "Turn each finite point's patch to the normal that OP finds, "
        "masked_plane_normal where none is named. KEY=VALUE sets a setting of "
        # The quoted text fits the help's column, so that it is printed whole
        # and can be copied.
        "OP, as in 'grown_plane_normal,resolution=32'; "
        "--op-help OP lists them. What each OP is good for:\n\n"
        + op_help("refine_all_normals", "normal")
        + "\n\nIn a reconstruction that holds patch surfaces, each point "
        "masked_plane_normal turns gets the patch surface it measures, and a "
        "point that already holds one skips the grown-plane normal and "
        "continues from its own frame. Its 'colour_reading=on' "
        "reads a point by colour, through the colour model, where every "
        "view is of a calibrated image, leaving out of its fit a view whose "
        "colour is inconsistent over too much of the surface; off by default, "
        "since it measured fewer surfaces and took 1.8 to 3 times as long. A "
        "turned point's bitmap is rendered again where the reconstruction "
        "stores bitmaps (--add-patch-bitmaps adds them), and its observations "
        "are read again. Moves no point and no keypoint. Requires an "
        "embedded_patches reconstruction (convert first with "
        "--to-embedded-patches); reads the workspace source images, which must "
        "still be present where it was created."
    ),
)
@click.option(
    "--op-help",
    metavar="OP",
    expose_value=False,
    is_eager=True,
    callback=_print_op_help,
    help=(
        "Print what an op, such as grown_plane_normal, does, and its "
        "settings with their defaults, units and ranges, and exit. OP is an "
        "op of --refine-normals, expand_all_track_views, the op of "
        "--expand-track-views, or prune_covered_observations, the op of "
        "--prune-covered-observations."
    ),
)
@click.option(
    "--expand-track-views",
    is_flag=False,
    flag_value="",
    multiple=True,
    metavar="[KEY=VALUE][,KEY=VALUE]...",
    help=(
        "Add to each point's track an observation in every image that sees "
        "the point's patch and that the track's thresholds take in: the "
        "reconstruction's geometry says which images see the patch from its "
        "front and show what the track's own views show, the SIFT index "
        "file beside the input, <stem>-sift-index.kdf, where there is a "
        "current one, says in which images the keypoints around the "
        "track's reference observation are found again, and each image is "
        "scored against the point's stored bitmap. KEY=VALUE sets a setting "
        "of the op expand_all_track_views, as in "
        "'geometry.min_relative_zncc=0.5', the fraction of a track's own "
        "self-agreement an image has to reach to be a candidate, 0.7 by "
        "default, or 'sift_index.enabled=off', which leaves the index file "
        "unread; --op-help expand_all_track_views lists them. An added "
        "observation's keypoint is the patch centre's projection, or the "
        "pixel the index's match gives. Removes "
        "and moves no observation, and moves no point. Requires an "
        "embedded_patches reconstruction (convert first with "
        "--to-embedded-patches); reads the workspace source images, which "
        "must still be present where it was created."
    ),
)
@click.option(
    "--fill-surface-gaps",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Add a patch between each pair of neighbouring measured patches that "
        "look like one surface and overlap little or not at all, measured "
        "from the photographs as a point made by hand is, up to a second or so "
        "of one thread per patch. One pass: repeat the option to fill the "
        "gaps a pass leaves beside its own patches. Optional comma-separated "
        "key=value params: keypoint_sigma_px=0.1, noise_bar_sigmas=3, "
        "max_size_ratio=1.5, min_separation=1.5, max_separation=3, "
        "min_shared_share=0.5, max_slope_difference=0.39, min_views=3, "
        "min_included_share=0.5, settled_half_extents=0.05 and max_fits=8 by "
        "default; colour_reading=off by default, the masked-plane normal's "
        "setting as --refine-normals takes it; and report=PATH, which writes "
        "the run's report as JSON. "
        "Moves and removes nothing. Requires a reconstruction that holds "
        "measured patch surfaces (--to-patch-surfaces, then --refine-normals); "
        "reads the workspace source images, which must still be present where "
        "it was created."
    ),
)
@click.option(
    "--refine-keypoints",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Refine per-observation 2D keypoints to sub-pixel by photometric "
        "alignment of every view to the point's reference render (never worse "
        "than the seed; the reference observation's keypoint and the track "
        "structure are unchanged). Optional comma-separated key=value params "
        "(e.g. 'max_gn_steps=20,sampler=anisotropic'). Renders and persists the "
        "per-point RGBA patch textures at the refined keypoints by default so "
        "the output is self-contained; pass 'bitmaps=false' to skip the render "
        "(e.g. on an intermediate stage). A point that stores a reference "
        "observation keeps it and is rendered from it, unless it does not render "
        "at its keypoint; then nothing is aligned to it, and with bitmaps the "
        "point records none (with 'bitmaps=false' every point keeps the "
        "reference it stores). Requires an embedded_patches "
        "reconstruction (convert first with --to-embedded-patches); reads the "
        "workspace source images, which must still be present where it was "
        "created."
    ),
)
@click.option(
    "--localize-keypoints",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Localize per-observation 2D keypoints by a discrete search that aligns "
        "every view to the point's reference render, from the stored keypoints; "
        "the reference observation is the one the point stores, or the "
        "reference-view rule's pick where it stores none or the stored one "
        "grazes the patch plane (it is then dropped with the other grazing "
        "views), and its keypoint is not moved; where the stored one does not "
        "render at its keypoint, nothing is aligned to it. Structural, not "
        "in-place: views that don't co-register are dropped, points falling "
        "below min_views are culled, and the track structure is rebuilt from "
        "the survivors; stored patch bitmaps are dropped (re-run "
        "--refine-keypoints to regenerate them, since it renders bitmaps by "
        "default). Each point keeps its stored reference observation where its "
        "image is still in the track, and otherwise records the one its views "
        "were aligned to, or none. "
        "Optional comma-separated key=value params (e.g. "
        "'search=8,min_views=3'). Requires an embedded_patches reconstruction "
        "(convert first with --to-embedded-patches); reads the workspace "
        "source images, which must still be present where it was created."
    ),
)
@click.option(
    "--to-embedded-patches",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Convert sift_files → embedded_patches without photometric adaptation: "
        "mean-view uv frames, keypoints + image hashes copied from the .sift files. "
        "Optional comma-separated key=value params (e.g. "
        "'normal=mean_viewing,extent=feature_size,extent_value=15'). Reads the "
        ".sift files, which must still be present where the reconstruction was "
        "created. After this op the reconstruction is embedded_patches."
    ),
)
@click.option(
    "--to-patch-surfaces",
    is_flag=True,
    multiple=True,
    help=(
        "Give every point an unmeasured patch surface, at the stored bitmaps' "
        "resolution or 24 without them, so a later --refine-normals, whose "
        "default masked-plane normal measures them, stores each surface it "
        "measures. Requires patch "
        "frames (convert first with --to-embedded-patches); refused on a "
        "reconstruction that already holds patch surfaces. Reads no files."
    ),
)
@click.option(
    "--drop-patch-surfaces",
    is_flag=True,
    multiple=True,
    help=(
        "Discard the patch surfaces, measured surfaces included, so each patch "
        "is its flat square again, and render and read each measured point's "
        "bitmap and readings again on its flat square. Reads the workspace "
        "source images where some point was measured and the reconstruction "
        "stores bitmaps or readings. A no-op when there are none."
    ),
)
@click.option(
    "--calibrate-colour-model",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Calibrate the colour model from the reconstruction's own tracks: per "
        "image an exposure offset and three channel offsets, per camera a "
        "vignetting curve, fitted to the brightness of each point's views "
        "against one another. With no value, or 'images=all', a joint "
        "calibration fits every image and camera together and replaces the "
        "model. 'images=uncalibrated' fits only the images the model holds as "
        "not calibrated, such as images added since, against the records of "
        "the last joint calibration, which stay as they are. Runs at the "
        "calibration's default settings. Changes no reading: every score and "
        "mask is computed as before. Requires an embedded_patches "
        "reconstruction (convert first with --to-embedded-patches); reads the "
        "workspace source images, which must still be present where it was "
        "created."
    ),
)
@click.option(
    "--drop-colour-model",
    is_flag=True,
    multiple=True,
    help=(
        "Reset the colour model to the identity model: every image not "
        "calibrated, no camera with a vignetting curve and no calibration "
        "record. Reads no files. A no-op when there is none."
    ),
)
@click.option(
    "--clear-inconsistent-colour",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Find, through the colour model, the texels where one view of a point "
        "differs in colour from what the point's other views agree on, by more "
        "than two nearly identical views of the reconstruction differ: an "
        "occluder, a highlight or sheen, or a shadow that moved. A view "
        "flagged over 0.33 of its texels (0.5 on a flat patch) has its "
        "observation retired, and a point left with fewer than two "
        "observations is dropped; no visibility bit is written. Optional "
        "comma-separated key=value params, the binding's settings (e.g. "
        "'max_flagged_share_surface=0.5,min_null_pairs=50'). "
        "Requires an embedded_patches reconstruction whose colour model "
        "calibrates an image (run --calibrate-colour-model first); reads the "
        "workspace source images, which must still be present where it was "
        "created."
    ),
)
@click.option(
    "--drop-thumbnails",
    is_flag=True,
    multiple=True,
    help=(
        "Discard the per-image thumbnail column, keeping every row. Reads no "
        "files. --add-thumbnails builds it back from the .sift files or the "
        "photographs."
    ),
)
@click.option(
    "--drop-patch-bitmaps",
    is_flag=True,
    multiple=True,
    help=(
        "Discard the per-point patch bitmap column, keeping the patch frames, "
        "normals and reference observations, so a later step can render the "
        "same bitmaps onto them."
    ),
)
@click.option(
    "--add-thumbnails",
    is_flag=True,
    multiple=True,
    help=(
        "Build the thumbnail column from each image's verified .sift copy, which "
        "is already reduced, and otherwise from its source photograph, decoded and "
        "resized as the SIFT extractors do. An embedded_patches file checks each "
        "photograph it reads against its recorded image hash; an image neither "
        "source can supply fails the step. A no-op when thumbnails are present."
    ),
)
@click.option(
    "--add-patch-bitmaps",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Render the patch bitmap column at the stored frames and keypoints, "
        "moving nothing: each point from its stored reference observation, and "
        "a point with none from the observation the reference-view rule picks, "
        "which is recorded; where the rule finds no eligible view, the point "
        "gets a zero row and records -1. Optional 'resolution=<R>,sampler=<S>' (defaults 24 and "
        "per_view). Requires an embedded_patches reconstruction; reads the "
        "workspace source images. A no-op when bitmaps are present."
    ),
)
@click.option(
    "--minimal",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Write the smallest file that still holds the whole reconstruction: "
        "--drop-patch-bitmaps --drop-thumbnails at this position, and a save "
        "with an empty absolute workspace path and tool_options "
        "holding only this invocation's transforms. Optional "
        "'wspath=<path>' records that as the relative workspace path instead of "
        "measuring one, e.g. wspath=. for an output written inside its workspace."
    ),
)
@click.option(
    "--remove-narrow-tracks",
    multiple=True,
    help="Remove points with viewing angle < threshold (e.g., '5deg')",
)
@click.option(
    "--remove-large-features",
    multiple=True,
    help="Remove points where max SIFT feature size > threshold in pixels (e.g., '50')",
)
@click.option(
    "--remove-isolated",
    multiple=True,
    help="Remove isolated points (factor,value_spec) (e.g., '3.0,median')",
)
@click.option(
    "--align-to",
    multiple=True,
    help="Align to another reconstruction (path to .sfmr file)",
)
@click.option(
    "--align-to-input",
    is_flag=True,
    multiple=True,
    help="Align back to original input reconstruction",
)
@click.option(
    "--filter-by-reprojection-error",
    multiple=True,
    help="Remove points with reprojection error > threshold (e.g., '2.0')",
)
@click.option(
    "--filter-by-zncc-self-similarity-radius",
    multiple=True,
    help=(
        "Remove points whose stored patch bitmap can slide over itself further "
        "than this and still match itself, in patch-grid px from 0 to 3 (e.g., "
        "'2.5'): the ZNCC self-similarity radius, which reads under 1 for a "
        "corner or texture and 3 for an edge or a flat patch. 0 turns it off. "
        "Needs a reconstruction with patch bitmaps."
    ),
)
@click.option(
    "--filter-by-patch-size",
    multiple=True,
    help=(
        "Remove points whose world-space patch size exceeds a multiple of the "
        "median (e.g. '3.0'). Size is the geometric mean of a patch's two world "
        "half-extents; the threshold is data-derived per reconstruction. Needs "
        "an embedded_patches reconstruction."
    ),
)
@click.option(
    "--include-range",
    multiple=True,
    help="Keep only images with file numbers in range (e.g., '1-10', '1,3,5-7')",
)
@click.option(
    "--exclude-range",
    multiple=True,
    help="Exclude images with file numbers in range (e.g., '1-10', '1,3,5-7')",
)
@click.option(
    "--include-glob",
    multiple=True,
    help="Keep only images whose name matches a glob pattern (e.g., '*fisheye_left*')",
)
@click.option(
    "--exclude-glob",
    multiple=True,
    help="Exclude images whose name matches a glob pattern (e.g., '*fisheye_right*')",
)
@click.option(
    "--include-by-distribution",
    multiple=True,
    help="Keep COUNT strategically distributed cameras/rig frames; append ',verbose' for a per-step trace (e.g., '16' or '16,verbose')",
)
@click.option(
    "--select-points",
    multiple=True,
    help=(
        "Keep at most COUNT points and their observations, taken in a seeded "
        "random or spread order: COUNT[,per_image=N,min_per_image=M,"
        "order=random|spread,seed=S] (e.g., '5000' or "
        "'5000,per_image=300,order=spread'). The per-image top-up (default "
        "20, or per_image where that is lower) favours long tracks; min_per_image=0 keeps the whole's "
        "distribution"
    ),
)
@click.option(
    "--prune-covered-observations",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Retire every observation that a finer observation of another point "
        "covers in the same image, and drop the points left with too few "
        "observations. Optional comma-separated KEY=VALUE settings of the op "
        "prune_covered_observations, as in 'footprint_fraction=0.333,ratio=3'; "
        "--op-help prune_covered_observations lists them. Requires patch frames "
        "(convert first with --to-embedded-patches). Moves no point and reads no "
        "files."
    ),
)
@click.option(
    "--camera-model",
    multiple=True,
    help=(
        "Fit a camera of another model to each camera over the angles where it "
        "is trusted: MODEL[,coeffs=N,fit_to=DEG,spline_domain=DEG,cameras=0+1] "
        "(e.g., 'SFMTOOL_FISHEYE,coeffs=8' or 'RADIAL'). Prints a per-camera report."
    ),
)
@click.option(
    "--drop-image-adjustments",
    multiple=True,
    help=(
        "Stop cameras varying per-image parameters, folding the images' mean "
        "into each camera: parameters=NAME+NAME[,cameras=0+1], the names among "
        "focal, principal_point, radial_bspline and rolling_shutter (e.g., "
        "'parameters=principal_point'). Poses and points are not moved."
    ),
)
@click.option(
    "--find-points-at-infinity",
    multiple=True,
    help=(
        "Discover points at infinity: eps_deg[,desc_thresh[,min_views[,sigma_px]]] "
        "(e.g. '0.1,200,2'). Each candidate track is decided with the "
        "point-or-bearing test; the optional sigma_px is the per-axis pixel "
        "noise to weight the rays by, measured from the reconstruction by default."
    ),
)
@click.option(
    "--classify-points-at-infinity",
    is_flag=False,
    flag_value="",
    multiple=True,
    help=(
        "Decide every point with the point-or-bearing test: demote a finite "
        "point whose rays ask for no depth to a point at infinity, and promote "
        "a point at infinity whose rays ask for one to the fitted point. The "
        "optional value is the per-axis pixel noise to weight the rays by "
        "(e.g. '0.5'); by default it is measured from the reconstruction."
    ),
)
@click.option(
    "--max-features",
    type=click.IntRange(min=1),
    default=None,
    help="Cap features per image for --find-points-at-infinity (largest first)",
)
@click.pass_context
def xform(ctx, input_path, output_path, **kwargs):
    """Apply transformations to a .sfmr file.

    This command applies a sequence of transformations and filters to a
    reconstruction in a single pass. Transformations are applied in the
    order they appear on the command line.

    INPUT_PATH must be a .sfmr file.
    OUTPUT_PATH is the path for the output .sfmr file. If omitted, the
    output is written next to the input as ``{stem}-transformed.sfmr``,
    falling back to ``{stem}-transformed-2.sfmr`` (then ``-3``, ...) when
    that name is taken.

    Available transformations:

    \b
    Geometric Transformations:
      --rotate axisX,axisY,axisZ,angle    Rotate around axis
      --translate X,Y,Z                   Translate by vector
      --scale S                           Scale by factor
      --scale-to-median-measurement UNIT  Scale to UNIT by the median stored distance measurement

    \b
    Filters:
      --include-range RANGE               Keep only images with file numbers in range
      --exclude-range RANGE               Exclude images with file numbers in range
      --include-glob PATTERN              Keep only images matching glob pattern
      --exclude-glob PATTERN              Exclude images matching glob pattern
      --remove-short-tracks size          Remove points with track length <= size
      --remove-narrow-tracks angle        Remove points with viewing angle < threshold
      --remove-large-features size        Remove points with max feature size > threshold
      --remove-isolated factor,spec       Remove isolated points (NN distance filter)
      --filter-by-reprojection-error val  Remove points with reprojection error > threshold
      --filter-by-zncc-self-similarity-radius val  Remove points whose patch bitmap slides over itself > val (patch-grid px)
      --filter-by-patch-size MULT         Remove points with world-space patch size > MULT x median
      --include-by-distribution COUNT[,verbose]  Keep COUNT well-distributed cameras/rig frames
      --select-points COUNT[,KEY=VAL...]  Keep COUNT points and their observations (per_image=, min_per_image=, order=, seed=)
      --prune-covered-observations [PARAMS]  Retire observations a finer one covers ([KEY=VAL...], see --op-help)

    \b
    Points at infinity:
      --find-points-at-infinity SPEC      Discover points at infinity: eps_deg[,desc_thresh[,min_views[,sigma_px]]]
      --classify-points-at-infinity [SIGMA_PX]  Store each point as the point-or-bearing test decides
      --max-features N                    Cap features per image for --find-points-at-infinity (largest first)

    \b
    Camera model:
      --camera-model MODEL[,KEY=VAL...]   Fit another model to each camera (e.g. SFMTOOL_FISHEYE,coeffs=8)
      --drop-image-adjustments PARAMS     Stop cameras varying per-image parameters (parameters=, cameras=)

    \b
    Optimization:
      --bundle-adjust [PARAMS]            Apply bundle adjustment (cameras=, cross=, principal_point=, image_*=, scanlines=, trend=)
      --refine-normals [OP][,KEY=VAL...]  Turn each patch to the normal OP finds (reads source images); OP is masked_plane_normal (the default), grown_plane_normal or pairwise_flow_normal
      --op-help OP                        Say what OP does, list its KEY=VAL settings, and exit
      --refine-keypoints [PARAMS]         Refine per-observation keypoints to sub-pixel (reads source images)
      --localize-keypoints [PARAMS]       Cross-view keypoint search; drops non-registering views (reads source images)
      --fill-surface-gaps [PARAMS]        Add a measured patch between neighbouring patch surfaces (reads source images)
      --expand-track-views [KEY=VAL...]   Add to each track the images that see its point's patch (reads source images)

    \b
    Representation:
      --to-embedded-patches [PARAMS]      Convert sift_files → embedded_patches (no photometric adaptation; reads .sift)
      --to-patch-surfaces                 Give every point an unmeasured patch surface (needs patch frames)
      --drop-patch-surfaces               Discard the patch surfaces, measured ones included (reads source images)

    \b
    Colour model:
      --calibrate-colour-model [images=WHICH]  Calibrate the colour model, jointly or images=uncalibrated only (reads source images)
      --drop-colour-model                 Reset the colour model to the identity model
      --clear-inconsistent-colour [PARAMS]  Retire views whose colour differs from the point's other views over too much of their patch (reads source images)

    \b
    Heavy columns:
      --drop-thumbnails                   Discard the per-image thumbnails
      --drop-patch-bitmaps                Discard the per-point patch bitmaps (frames kept)
      --add-thumbnails                    Build thumbnails from the .sift files, else the photographs
      --add-patch-bitmaps [PARAMS]        Render patch bitmaps at the stored frames (reads source images)
      --minimal [PARAMS]                  Drop both, and save minimal metadata (for a file that travels); wspath=<path> states the recorded workspace path

    \b
    Alignment:
      --align-to path.sfmr                Align to another reconstruction
      --align-to-input                    Align back to original input

    Examples:

    \b
        # Rotate 90 degrees around Y axis
        sfm xform in.sfmr out.sfmr --rotate 0,1,0,90deg

    \b
        # Translate then rotate (order matters!)
        sfm xform in.sfmr out.sfmr --translate 3,5,-2 --rotate 0,1,0,90deg

    \b
        # Filter short tracks, then scale
        sfm xform in.sfmr out.sfmr --remove-short-tracks 2 --scale 0.5

    \b
        # Give the reconstruction millimetres from its stored distance measurements
        sfm xform in.sfmr out.sfmr --scale-to-median-measurement mm

    \b
        # Multiple operations in sequence
        sfm xform in.sfmr out.sfmr \\
            --remove-short-tracks 2 \\
            --rotate 1,0,0,90deg \\
            --translate 0,0,-5 \\
            --scale 0.01

    \b
        # Filter and optimize with bundle adjustment
        sfm xform in.sfmr out.sfmr --remove-short-tracks 2 --bundle-adjust

    \b
        # Upgrade SIMPLE_RADIAL → RADIAL to refine k2 during bundle adjustment
        sfm xform in.sfmr out.sfmr --camera-model RADIAL --bundle-adjust

    \b
        # Move a fisheye to the spline model, then refine its focal and spline
        sfm xform in.sfmr out.sfmr --camera-model SFMTOOL_FISHEYE,coeffs=8 --bundle-adjust

    \b
        # Release each image's radial correction and rolling shutter, racing
        # rows against columns where the scanlines are not known
        sfm xform in.sfmr out.sfmr --bundle-adjust image_radial_bspline=on,image_rolling_shutter=on

    \b
        # Drop each image's principal-point offset, then solve one principal
        # point per camera
        sfm xform in.sfmr out.sfmr --drop-image-adjustments parameters=principal_point --bundle-adjust principal_point=on

    \b
        # Discover points at infinity, capping features per image
        sfm xform in.sfmr out.sfmr --find-points-at-infinity 0.1,200,2 --max-features 2000

    \b
        # Bundle-adjust, then refine surface normals against the final geometry
        sfm xform in.sfmr out.sfmr --bundle-adjust --refine-normals

    \b
        # Refine keypoints to sub-pixel and refine normals in one pass
        sfm xform in.sfmr out.sfmr --refine-keypoints --refine-normals

    \b
        # Refine normals with the pairwise-flow normal (seconds of one thread per point)
        sfm xform in.sfmr out.sfmr --refine-normals pairwise_flow_normal

    \b
        # Refine normals with the grown-plane normal alone (tens of milliseconds
        # per point), with a patch of 32 texels a side, the setting --op-help lists
        sfm xform --op-help grown_plane_normal
        sfm xform in.sfmr out.sfmr --refine-normals grown_plane_normal,resolution=32

    \b
        # Add to each track the images that see its point's patch, at a lower
        # bar than the default, then refine the keypoints to sub-pixel
        sfm xform in.sfmr out.sfmr --expand-track-views geometry.min_relative_zncc=0.5 \\
            --refine-keypoints

    \b
        # Measure every patch's surface, then fill the gaps between them in
        # two passes, writing the second pass's report for review
        sfm xform in.sfmr out.sfmr --to-patch-surfaces --refine-normals \\
            --fill-surface-gaps --fill-surface-gaps report=fill-ins.json

    \b
        # Search keypoints into the photometric basin (drops non-registering
        # views), then sharpen the survivors to sub-pixel
        sfm xform in.sfmr out.sfmr --localize-keypoints --refine-keypoints

    \b
        # The smallest file for a repository, and the same with thumbnails kept
        sfm xform in.sfmr out.sfmr --minimal
        sfm xform in.sfmr out.sfmr --minimal --add-thumbnails

    \b
        # A ground truth checked in inside its own workspace, so the file records
        # the workspace it sits in rather than the path it was written from
        sfm xform in.sfmr ws/ground_truth.sfmr --minimal wspath=.

    \b
        # Calibrate the colour model, then calibrate the images added since
        # against it, leaving every other record as it is
        sfm xform in.sfmr out.sfmr --calibrate-colour-model
        sfm xform added.sfmr out.sfmr --calibrate-colour-model images=uncalibrated

    \b
        # Calibrate the colour model, then clear the views whose colour
        # differs from their points' other views
        sfm xform in.sfmr out.sfmr --calibrate-colour-model --clear-inconsistent-colour

    \b
        # Re-render the patch bitmaps at a different resolution
        sfm xform in.sfmr out.sfmr --drop-patch-bitmaps --add-patch-bitmaps resolution=32
    """
    from .._sfmtool.reconstruction import SfmrReconstruction
    from .._workspace import require_version_2_workspace

    raw_input_path, raw_output_path = input_path, output_path
    input_path = check_sfmr_path(input_path, "Input path")
    output_path_provided = output_path is not None

    if output_path_provided:
        output_path = check_sfmr_path(output_path, "Output path")
    else:
        output_path = auto_output_path(input_path)

    # Walk the command's own arguments again to keep the transforms in order,
    # then check that walk against what Click collected.
    try:
        parsed = parse_xform_args(
            command_args(ctx), max_features=kwargs.get("max_features")
        )
    except ValueError as e:
        raise click.UsageError(str(e))
    check_against_click(parsed, kwargs, [raw_input_path, raw_output_path])
    transforms = parsed.transforms

    # --max-features only feeds --find-points-at-infinity; reject it when that
    # operation isn't in the chain so it isn't silently ignored.
    from ..xform import FindPointsAtInfinityTransform

    if ctx.get_parameter_source(
        "max_features"
    ) == click.ParameterSource.COMMANDLINE and not any(
        isinstance(t, FindPointsAtInfinityTransform) for t in transforms
    ):
        raise click.UsageError(
            "--max-features only applies to --find-points-at-infinity, "
            "which was not requested."
        )

    if not transforms:
        raise click.UsageError(
            "At least one transformation must be specified. "
            "Options: --rotate, --translate, --scale, --scale-to-median-measurement, "
            "--include-range, --exclude-range, "
            "--include-glob, --exclude-glob, --remove-short-tracks, --remove-narrow-tracks, "
            "--remove-large-features, --remove-isolated, --filter-by-reprojection-error, "
            "--filter-by-zncc-self-similarity-radius, --filter-by-patch-size, "
            "--include-by-distribution, --select-points, --prune-covered-observations, "
            "--find-points-at-infinity, --classify-points-at-infinity, "
            "--camera-model, --drop-image-adjustments, --bundle-adjust, --refine-normals, --refine-keypoints, "
            "--localize-keypoints, --fill-surface-gaps, --expand-track-views, "
            "--to-embedded-patches, --to-patch-surfaces, "
            "--drop-patch-surfaces, --calibrate-colour-model, --drop-colour-model, "
            "--clear-inconsistent-colour, "
            "--drop-thumbnails, --drop-patch-bitmaps, --add-thumbnails, "
            "--add-patch-bitmaps, --minimal, "
            "--align-to, --align-to-input"
        )

    try:
        click.echo(f"Loading reconstruction from: {input_path}")
        recon = SfmrReconstruction.load(input_path)
        click.echo(f"  Images: {recon.image_count}")
        click.echo(f"  Points: {recon.point_count}")
        click.echo(f"  Cameras: {recon.camera_count}")
        # A sift_files reconstruction's steps and its save read the .sift files
        # of its workspace, which must be version 2; checked before any step.
        if recon.feature_source == "sift_files":
            require_version_2_workspace(recon.workspace_dir)

        recon = apply_transforms(
            recon=recon,
            transforms=transforms,
            # Beside the input, where SfM Explorer's Build Index Files
            # writes it; a step that reads the index is given the path.
            sift_index_file=sift_index_path(input_path),
        )

        transform_descriptions = [t.description() for t in transforms]
        # --minimal anywhere in the chain marks the save: the save rewrites the
        # metadata after every step has run, so clearing it at the step's own
        # position would be undone.
        from ..xform import MinimalTransform

        minimal_steps = [t for t in transforms if isinstance(t, MinimalTransform)]
        minimal = bool(minimal_steps)
        # A stated workspace path belongs to the save too, so the last --minimal
        # that names one is the one the output records.
        workspace_path = next(
            (
                t.workspace_path
                for t in reversed(minimal_steps)
                if t.workspace_path is not None
            ),
            None,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        click.echo(f"\nWriting transformed reconstruction to: {output_path}")
        recon.save(
            str(output_path),
            operation="xform",
            tool_options={"transforms": transform_descriptions},
            minimal=minimal,
            workspace_path=workspace_path,
        )

        click.echo("\nTransformed reconstruction saved to:")
        click.echo(f"  {output_path}")

    except click.UsageError:
        # A step that finds the chain misapplied to this reconstruction (e.g.
        # ``--bundle-adjust coeffs=`` with no spline camera) says so as a usage
        # error rather than as a failure of the step.
        raise
    except Exception as e:
        raise click.ClickException(str(e))
