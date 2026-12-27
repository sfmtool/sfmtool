# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Incremental Structure from Motion using COLMAP."""

import itertools
import os
from pathlib import Path

import pycolmap

from ._solve_setup import prepare_solve_inputs
from .camera.cameras import pycolmap_camera_to_intrinsics
from .colmap.db_setup import MatchesImageFilter
from .colmap.io import (
    build_metadata,
    colmap_binary_to_rust_sfmr,
    pycolmap_to_rust_sfmr,
)
from ._sfmr_naming import get_next_sfm_filename as _get_next_sfm_filename


def run_incremental_sfm(
    image_paths: list[str | Path],
    workspace_dir: str | Path,
    colmap_dir: str | Path,
    max_feature_count: int | None = None,
    sfmr_dir: str | Path | None = None,
    random_seed: int | None = None,
    output_sfm_file: str | None = None,
    refine_rig: bool = True,
    camera_model: str | None = None,
    matching_mode: str = "exhaustive",
    flow_preset: str = "default",
    flow_wide_baseline_skip: int = 5,
    matches_file: str | Path | None = None,
    image_filter: MatchesImageFilter | None = None,
    detect_infinity: bool = True,
) -> Path:
    """Run incremental Structure from Motion on a list of images."""
    print("Running incremental SfM with COLMAP...")
    if random_seed is not None:
        print(f"Random seed: {random_seed}")
        pycolmap.set_random_seed(random_seed)

    db_path, image_dir, image_paths, has_rig, workspace_dir, features = (
        prepare_solve_inputs(
            image_paths,
            workspace_dir,
            colmap_dir,
            max_feature_count=max_feature_count,
            camera_model=camera_model,
            matching_mode=matching_mode,
            flow_preset=flow_preset,
            flow_wide_baseline_skip=flow_wide_baseline_skip,
            matches_file=matches_file,
            image_filter=image_filter,
        )
    )

    reconstruction_path = Path(colmap_dir) / "reconstruction"
    reconstruction_path.mkdir(exist_ok=True)

    mapper_options = pycolmap.IncrementalPipelineOptions()
    if random_seed is not None:
        mapper_options.random_seed = random_seed
    if has_rig:
        mapper_options.ba_refine_sensor_from_rig = refine_rig

    reconstructions = pycolmap.incremental_mapping(
        db_path, image_dir, reconstruction_path, mapper_options
    )

    if not reconstructions:
        raise RuntimeError("Incremental mapping failed.")

    tool_options: dict = {}
    if max_feature_count is not None:
        tool_options["max_features"] = max_feature_count
    if random_seed is not None:
        tool_options["random_seed"] = random_seed
    if has_rig:
        tool_options["rig_aware"] = True
        tool_options["refine_rig"] = refine_rig

    explicit_output = Path(output_sfm_file).absolute() if output_sfm_file else None

    return _save_reconstructions(
        reconstructions,
        has_rig=has_rig,
        reconstruction_path=reconstruction_path,
        image_dir=image_dir,
        workspace_dir=workspace_dir,
        features=features,
        tool_name="colmap",
        tool_options=tool_options,
        input_image_count=len(image_paths),
        explicit_output=explicit_output,
        sfmr_dir=sfmr_dir,
        detect_infinity=detect_infinity,
    )


def _refused_camera(reconstruction) -> str | None:
    """Why no `.sfmr` file can hold a camera of the mapper's `reconstruction`,
    naming the first such camera by its COLMAP ID, or `None` when each can be
    held.

    COLMAP's bundle adjustment does not keep a focal length positive, so a
    model can end with one that is not.
    """
    for camera_id in sorted(reconstruction.cameras):
        try:
            pycolmap_camera_to_intrinsics(reconstruction.cameras[camera_id])
        except ValueError as e:
            return f"camera {camera_id}: {e}"
    return None


def _save_reconstructions(
    reconstructions,
    *,
    has_rig: bool,
    reconstruction_path: Path,
    image_dir: str | Path,
    workspace_dir: Path,
    features: dict,
    tool_name: str,
    tool_options: dict,
    input_image_count: int,
    explicit_output: Path | None,
    sfmr_dir: str | Path | None,
    detect_infinity: bool,
) -> Path:
    """Convert and save the mapper's reconstructions, returning the primary one.

    Models with no 3D points, and models with a camera no `.sfmr` file can
    hold, are skipped with a warning, and a `RuntimeError` saying why is raised
    when none is left. The rest are saved largest first (by
    registered image count, then observation count); the first saved takes
    `explicit_output` and is returned. See
    specs/cli/reconstruction/solve-command.md § "Outputs and Multiple Models".

    `features` is the feature definition the solve's `.sift` files come from
    (`SolveInputs.features`); each reconstruction records it and reads its
    keypoints, hashes and thumbnails from its folder.
    """
    image_dir_rel = str(Path(image_dir).relative_to(workspace_dir))

    # Gather per-model stats first, dropping the models that cannot be saved:
    # those with a refused camera and degenerate (0-point) fragments.
    models: list[dict] = []
    empty_count = 0
    refused: list[str] = []
    for idx in sorted(reconstructions):
        # Checked on the mapper's own model, before `read_colmap_binary` reads
        # the copy on disk, because that raises one exception type for a refused
        # camera and for a file it cannot read, and the second must stop the
        # command.
        refusal = _refused_camera(reconstructions[idx])
        if refusal is not None:
            print(
                f"Warning: skipping model {idx} "
                f"({len(reconstructions[idx].images)} image(s)), which has a "
                f"camera that cannot be saved: {refusal}"
            )
            refused.append(f"model {idx}, {refusal}")
            continue

        if has_rig:
            pycolmap_recon = reconstructions[idx]
            recon_image_paths = [
                Path(image_dir) / img.name for img in pycolmap_recon.images.values()
            ]
            image_count = len(pycolmap_recon.images)
            points3d_count = len(pycolmap_recon.points3D)
            obs_count = sum(
                len(pycolmap_recon.points3D[pid].track.elements)
                for pid in pycolmap_recon.points3D
            )
            camera_count = len(pycolmap_recon.cameras)
        else:
            from ._sfmtool.fileio import read_colmap_binary

            recon_dir = reconstruction_path / str(idx)
            colmap_data = read_colmap_binary(recon_dir)
            recon_image_paths = [
                Path(image_dir) / name for name in colmap_data["image_names"]
            ]
            image_count = len(colmap_data["image_names"])
            points3d_count = len(colmap_data["positions_xyz"])
            obs_count = len(colmap_data["track_image_indexes"])
            camera_count = len(colmap_data["cameras"])

        if points3d_count == 0:
            print(
                f"Warning: skipping degenerate model {idx} "
                f"({image_count} image(s), 0 points) — the mapper split off a "
                "junk fragment. A split can mean the run is worth re-seeding."
            )
            empty_count += 1
            continue

        models.append(
            {
                "idx": idx,
                "recon_image_paths": recon_image_paths,
                "image_count": image_count,
                "points3d_count": points3d_count,
                "obs_count": obs_count,
                "camera_count": camera_count,
            }
        )

    if not models:
        if not refused:
            raise RuntimeError("No 3D points found in reconstruction.")
        message = (
            "No model can be saved. Models with a camera that cannot be saved: "
            f"{len(refused)} ({'; '.join(refused)})."
        )
        if empty_count:
            message += f" Models with no 3D points: {empty_count}."
        raise RuntimeError(message)

    # Largest model first, so it claims the primary / --output slot.
    models.sort(key=lambda m: (m["image_count"], m["obs_count"]), reverse=True)

    saved_paths: list[Path] = []
    for model in models:
        idx = model["idx"]
        output_path = _resolve_output_path(
            saved_paths=saved_paths,
            explicit_output=explicit_output,
            recon_image_paths=model["recon_image_paths"],
            sfmr_dir=sfmr_dir,
            workspace_dir=workspace_dir,
        )

        metadata = build_metadata(
            workspace_dir=workspace_dir,
            output_path=output_path,
            workspace_config=features,
            operation="sfm_solve",
            tool_name=tool_name,
            tool_options=tool_options,
            inputs={
                "images": {
                    "image_dir": image_dir_rel,
                    "image_count": input_image_count,
                }
            },
            image_count=model["image_count"],
            point_count=model["points3d_count"],
            observation_count=model["obs_count"],
            camera_count=model["camera_count"],
        )

        if has_rig:
            recon = pycolmap_to_rust_sfmr(
                reconstructions[idx],
                image_dir,
                metadata,
                classify_infinity=detect_infinity,
            )
        else:
            recon_dir = reconstruction_path / str(idx)
            recon = colmap_binary_to_rust_sfmr(
                recon_dir, image_dir, metadata, classify_infinity=detect_infinity
            )

        print(f"Found reconstruction {idx}:")
        print(
            f"  Cameras: {recon.camera_count}"
            f", Images: {recon.image_count}"
            f", Points: {recon.point_count}"
        )

        recon.save(output_path)
        print(f"Saved reconstruction to: {output_path}")
        saved_paths.append(output_path)

    return saved_paths[0]


def _resolve_output_path(
    saved_paths: list[Path],
    explicit_output: Path | None,
    recon_image_paths: list[Path],
    sfmr_dir: str | Path | None,
    workspace_dir: Path,
) -> Path:
    """Pick the `.sfmr` output path for a solve's next reconstruction, after those
    at `saved_paths`.

    With an explicit `--output`: the first reconstruction gets that exact
    path, replacing a file there; each of the rest gets the first
    `{stem}-{N}{suffix}` in the same directory, for `N` from 1, that does not
    exist, and the existing names passed over are printed. The number of
    models is known only when the solve has ended, so refusing those names
    would lose its result.

    Without: each reconstruction gets a fresh auto-generated name whose
    descriptor reflects the images actually in *that* reconstruction.
    """
    if explicit_output is not None:
        if not saved_paths:
            return explicit_output
        suffix = explicit_output.suffix or ".sfmr"
        kept = []
        for number in itertools.count(1):
            path = explicit_output.with_name(f"{explicit_output.stem}-{number}{suffix}")
            if path in saved_paths:
                kept.clear()
            # `lexists`, so that a link whose target is missing counts too.
            elif os.path.lexists(path):
                kept.append(path.name)
            else:
                break
        if kept:
            print(f"Passing over names that already exist: {', '.join(kept)}")
        return path
    results_base = Path(sfmr_dir).absolute() if sfmr_dir else workspace_dir / "sfmr"
    return _get_next_sfm_filename(results_base, recon_image_paths, operation="solve")
