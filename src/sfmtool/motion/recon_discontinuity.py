# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Pose discontinuity analysis for SfM reconstructions."""

import click
import numpy as np

from .constants import (
    BREAK_ROTATION_FACTOR,
    BREAK_SHARED_FRACTION,
    BREAK_WINDOW,
    OBS_WINDOW,
    OBS_Z_THRESHOLD,
    OVERLAP_BASELINE_WINDOW,
    OVERLAP_DROP_THRESHOLD,
    OVERLAP_WINDOW,
    POSE_ROT_DEG,
    POSE_TRANS_FACTOR,
    STEP_RATIO_THRESHOLD,
    STEP_RATIO_WINDOW,
)
from .._path_summary import PathFormat, summarize_paths_by_sequence
from .._pose_math import rotation_angle_deg
from .._sfmtool.geometry import RotQuaternion


def _extrapolate_pose(
    centers: list[np.ndarray],
    quats: list[RotQuaternion],
    ts: list[float],
    t_target: float,
    degree: int,
) -> tuple[np.ndarray, RotQuaternion]:
    """Extrapolate a camera pose using polynomial fit on centers and quaternions.

    Both translation and rotation use polynomial fitting.  For the quaternion,
    each (w, x, y, z) component is fit independently and the result is
    re-normalized to unit length.

    Args:
        centers: Camera center positions (at least degree+1).
        quats: Quaternion orientations (same length as centers).
        ts: Parameter values (e.g. frame indices) for the known poses.
        t_target: Parameter value to extrapolate to.
        degree: Polynomial degree (1 for linear, 2 for quadratic).

    Returns:
        (predicted_center, predicted_quaternion)
    """
    ts_arr = np.array(ts, dtype=np.float64)

    # Polynomial fit for translation
    centers_arr = np.array([c for c in centers], dtype=np.float64)
    predicted_center = np.zeros(3)
    for axis in range(3):
        coeffs = np.polyfit(ts_arr, centers_arr[:, axis], degree)
        predicted_center[axis] = np.polyval(coeffs, t_target)

    # Polynomial fit for rotation: fit each quaternion component, normalize.
    # Flip signs to ensure all quaternions are in the same hemisphere as the
    # first, so the polynomial doesn't interpolate through the wrong side.
    q_arr = np.array([q.to_wxyz_array() for q in quats], dtype=np.float64)
    for j in range(1, len(quats)):
        if np.dot(q_arr[0], q_arr[j]) < 0:
            q_arr[j] = -q_arr[j]

    predicted_wxyz = np.zeros(4)
    for comp in range(4):
        coeffs = np.polyfit(ts_arr, q_arr[:, comp], degree)
        predicted_wxyz[comp] = np.polyval(coeffs, t_target)

    # RotQuaternion constructor normalizes to unit length
    predicted_quat = RotQuaternion(*predicted_wxyz)

    return predicted_center, predicted_quat


def _extrapolation_error(
    centers: list[np.ndarray],
    quats: list[RotQuaternion],
    ts: list[float],
    t_target: float,
    actual_center: np.ndarray,
    actual_quat: RotQuaternion,
    degree: int,
) -> tuple[float, float]:
    """Compute translation and rotation extrapolation errors for one prediction."""
    pred_center, pred_quat = _extrapolate_pose(centers, quats, ts, t_target, degree)
    trans_err = float(np.linalg.norm(pred_center - actual_center))
    rot_err = rotation_angle_deg(pred_quat, actual_quat)
    return trans_err, rot_err


def _compute_extrapolation_errors(
    seq_centers: list[np.ndarray],
    seq_quats: list[RotQuaternion],
    seq_frame_numbers: list[int],
) -> list[dict]:
    """Compute left and right extrapolation errors for each frame in a sequence.

    For each frame i, extrapolate from the left (i-2, i-1 linear and
    i-3, i-2, i-1 quadratic) and from the right (i+1, i+2 linear and
    i+1, i+2, i+3 quadratic).  Reports the minimum of the two fits for
    each direction, so a discontinuity at the far end of the 3-point
    window doesn't inflate the error for the near side.

    Returns a list of per-frame dicts with extrapolation errors.
    """
    n = len(seq_centers)
    results = []

    for i in range(n):
        entry = {
            "seq_idx": i,
            "frame_number": seq_frame_numbers[i],
        }
        t_target = float(seq_frame_numbers[i])

        # Left extrapolation
        if i >= 2:
            # Linear from nearest 2: i-2, i-1
            lin_centers = [seq_centers[i - 2], seq_centers[i - 1]]
            lin_quats = [seq_quats[i - 2], seq_quats[i - 1]]
            lin_ts = [
                float(seq_frame_numbers[i - 2]),
                float(seq_frame_numbers[i - 1]),
            ]
            lin_t, lin_r = _extrapolation_error(
                lin_centers,
                lin_quats,
                lin_ts,
                t_target,
                seq_centers[i],
                seq_quats[i],
                degree=1,
            )

            if i >= 3:
                # Quadratic from nearest 3: i-3, i-2, i-1
                quad_centers = [
                    seq_centers[i - 3],
                    seq_centers[i - 2],
                    seq_centers[i - 1],
                ]
                quad_quats = [
                    seq_quats[i - 3],
                    seq_quats[i - 2],
                    seq_quats[i - 1],
                ]
                quad_ts = [
                    float(seq_frame_numbers[i - 3]),
                    float(seq_frame_numbers[i - 2]),
                    float(seq_frame_numbers[i - 1]),
                ]
                quad_t, quad_r = _extrapolation_error(
                    quad_centers,
                    quad_quats,
                    quad_ts,
                    t_target,
                    seq_centers[i],
                    seq_quats[i],
                    degree=2,
                )
                entry["left_trans_err"] = min(lin_t, quad_t)
                entry["left_rot_err"] = min(lin_r, quad_r)
            else:
                entry["left_trans_err"] = lin_t
                entry["left_rot_err"] = lin_r
        else:
            entry["left_trans_err"] = None
            entry["left_rot_err"] = None

        # Right extrapolation
        if i + 2 < n:
            # Linear from nearest 2: i+1, i+2
            lin_centers = [seq_centers[i + 2], seq_centers[i + 1]]
            lin_quats = [seq_quats[i + 2], seq_quats[i + 1]]
            lin_ts = [
                float(seq_frame_numbers[i + 2]),
                float(seq_frame_numbers[i + 1]),
            ]
            lin_t, lin_r = _extrapolation_error(
                lin_centers,
                lin_quats,
                lin_ts,
                t_target,
                seq_centers[i],
                seq_quats[i],
                degree=1,
            )

            if i + 3 < n:
                # Quadratic from nearest 3: i+1, i+2, i+3
                quad_centers = [
                    seq_centers[i + 3],
                    seq_centers[i + 2],
                    seq_centers[i + 1],
                ]
                quad_quats = [
                    seq_quats[i + 3],
                    seq_quats[i + 2],
                    seq_quats[i + 1],
                ]
                quad_ts = [
                    float(seq_frame_numbers[i + 3]),
                    float(seq_frame_numbers[i + 2]),
                    float(seq_frame_numbers[i + 1]),
                ]
                quad_t, quad_r = _extrapolation_error(
                    quad_centers,
                    quad_quats,
                    quad_ts,
                    t_target,
                    seq_centers[i],
                    seq_quats[i],
                    degree=2,
                )
                entry["right_trans_err"] = min(lin_t, quad_t)
                entry["right_rot_err"] = min(lin_r, quad_r)
            else:
                entry["right_trans_err"] = lin_t
                entry["right_rot_err"] = lin_r
        else:
            entry["right_trans_err"] = None
            entry["right_rot_err"] = None

        results.append(entry)

    return results


def _covisibility_lookup(recon) -> dict[tuple[int, int], int]:
    """Shared 3D point count of every covisible image pair, keyed both ways.

    The counts come from `build_covisibility_pairs`, which counts every track
    the two images both observe, points at infinity included, and leaves out
    pairs whose viewing directions differ by more than 90°.
    """
    from .._sfmtool.analysis import build_covisibility_pairs

    lookup: dict[tuple[int, int], int] = {}
    for i, j, count in build_covisibility_pairs(recon):
        lookup[(i, j)] = count
        lookup[(j, i)] = count
    return lookup


def _consecutive_shared_point_counts(
    covisibility: dict[tuple[int, int], int],
    seq_image_indexes: list[int],
) -> tuple[list[int], dict[tuple[int, int], int]]:
    """Shared 3D point counts of a sequence's consecutive image pairs.

    Returns ``(per_edge, pair_counts)``: ``per_edge[k]`` is the count for the
    sequence's edge ``(k, k+1)``, and ``pair_counts`` maps each consecutive
    ``(img_a, img_b)`` pair of reconstruction image indexes, in both orders, to
    its count.  A pair `build_covisibility_pairs` left out counts 0.
    """
    per_edge: list[int] = []
    pair_counts: dict[tuple[int, int], int] = {}
    for img_a, img_b in zip(seq_image_indexes, seq_image_indexes[1:]):
        count = covisibility.get((img_a, img_b), 0)
        per_edge.append(count)
        pair_counts[(img_a, img_b)] = count
        pair_counts[(img_b, img_a)] = count
    return per_edge, pair_counts


def _compute_per_image_mean_errors(
    recon,
    image_indexes: list[int],
) -> dict[int, float]:
    """Compute mean reprojection error per image for a set of image indices."""
    errors = {}
    for img_idx in image_indexes:
        obs_data = recon.compute_observation_reprojection_errors(img_idx)
        obs_errors = obs_data[:, 1]
        valid = obs_errors[~np.isnan(obs_errors)]
        errors[img_idx] = float(np.mean(valid)) if len(valid) > 0 else float("nan")
    return errors


# ---------------------------------------------------------------------------
# Secondary discontinuity signals (complement pose extrapolation).
# See `constants.py` for the rationale behind each signal and
# its threshold/window constants.
# ---------------------------------------------------------------------------


def _build_per_image_point_sets(recon) -> list[set[int]]:
    """Return per-image sets of 3D point ids observed in that image."""
    obs_counts = np.asarray(recon.observation_counts, dtype=np.int64)
    tii = np.asarray(recon.track_image_indexes, dtype=np.int64)
    offsets = np.concatenate([[np.int64(0)], np.cumsum(obs_counts)])
    n_images = recon.image_count
    per_image: list[set[int]] = [set() for _ in range(n_images)]
    for p in range(len(obs_counts)):
        for img_idx in tii[offsets[p] : offsets[p + 1]]:
            per_image[int(img_idx)].add(p)
    return per_image


def _compute_step_ratios(
    seq_centers: list[np.ndarray],
    window: int = STEP_RATIO_WINDOW,
) -> list[float | None]:
    """Per-edge ratio of local median step size before vs. after.

    For each edge i→(i+1), compute the ratio max(m_pre/m_post, m_post/m_pre)
    where m_pre is the median step length in the `window-1` edges immediately
    before i and m_post is the median in the `window-1` edges after.  The
    edge itself is excluded — we are testing whether the surrounding motion
    magnitude changes across it, not whether this one step is an outlier.

    Returns None for edges without at least 2 edges of context on each side.
    """
    n = len(seq_centers)
    if n < 2:
        return []
    step_sizes = [
        float(np.linalg.norm(seq_centers[i + 1] - seq_centers[i])) for i in range(n - 1)
    ]
    n_edges = len(step_sizes)
    ratios: list[float | None] = [None] * n_edges
    for i in range(n_edges):
        pre = step_sizes[max(0, i - window + 1) : i]
        post = step_sizes[i + 1 : min(n_edges, i + window)]
        if len(pre) < 2 or len(post) < 2:
            continue
        m_pre = float(np.median(pre))
        m_post = float(np.median(post))
        if m_pre <= 0 or m_post <= 0:
            continue
        ratios[i] = max(m_pre / m_post, m_post / m_pre)
    return ratios


def _compute_overlap_drops(
    per_image_points: list[set[int]],
    seq_image_indexes: list[int],
    window: int = OVERLAP_WINDOW,
    baseline_window: int = OVERLAP_BASELINE_WINDOW,
) -> list[float | None]:
    """Per-edge covisibility drop relative to a local baseline of edges.

    For each edge i→(i+1):
      cross = |P_pre ∩ P_post| / min(|P_pre|, |P_post|)
        where P_pre  = union of tracks observed in images [i-w+1 .. i]
              P_post = union of tracks observed in images [i+1 .. i+w]
      baseline = median of the surrounding edges' `cross` values
      drop = baseline / cross      (larger = stronger break)

    Returns all None when the sequence has fewer than 3*window frames — on
    short sequences typical track lifetimes exceed the window and the test
    cannot distinguish a real break from natural track aging.  Returns +inf
    for a per-edge cross of 0 (no tracks survive the edge).
    """
    n = len(seq_image_indexes)
    n_edges = max(0, n - 1)
    if n < 3 * window:
        return [None] * n_edges
    overlaps: list[float | None] = [None] * n_edges

    for i in range(n_edges):
        lo_l = max(0, i - window + 1)
        hi_l = i + 1
        lo_r = i + 1
        hi_r = min(n, i + 1 + window)
        pre: set[int] = set()
        for k in range(lo_l, hi_l):
            pre |= per_image_points[seq_image_indexes[k]]
        post: set[int] = set()
        for k in range(lo_r, hi_r):
            post |= per_image_points[seq_image_indexes[k]]
        if not pre or not post:
            continue
        denom = min(len(pre), len(post))
        overlaps[i] = len(pre & post) / denom if denom > 0 else None

    drops: list[float | None] = [None] * n_edges
    for i in range(n_edges):
        own = overlaps[i]
        if own is None:
            continue
        lo = max(0, i - baseline_window)
        hi = min(n_edges, i + baseline_window + 1)
        nearby = [
            overlaps[j] for j in range(lo, hi) if j != i and overlaps[j] is not None
        ]
        if len(nearby) < 3:
            continue
        baseline = float(np.median(nearby))
        if own == 0:
            drops[i] = float("inf")
        elif baseline <= 0:
            continue
        else:
            drops[i] = baseline / own
    return drops


def _compute_obs_z_scores(
    per_image_points: list[set[int]],
    seq_image_indexes: list[int],
    window: int = OBS_WINDOW,
) -> list[float | None]:
    """Per-frame robust z-score of observation count.

    Uses a symmetric rolling window of `window` frames centered on i
    (excluding i itself) and MAD-based scale (σ ≈ 1.4826·MAD).  Returns
    None for frames without enough neighbors or with zero MAD.
    """
    n = len(seq_image_indexes)
    if n < 5:
        return [None] * n
    nobs = np.array(
        [len(per_image_points[seq_image_indexes[i]]) for i in range(n)],
        dtype=np.float64,
    )
    half = window // 2
    z_scores: list[float | None] = [None] * n
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        window_vals = np.concatenate([nobs[lo:i], nobs[i + 1 : hi]])
        if len(window_vals) < 5:
            continue
        med = float(np.median(window_vals))
        mad = float(np.median(np.abs(window_vals - med)))
        if mad <= 0:
            continue
        z_scores[i] = (nobs[i] - med) / (1.4826 * mad)
    return z_scores


def _flag_frame(
    *,
    left_trans_err: float | None,
    left_rot_err: float | None,
    right_trans_err: float | None,
    right_rot_err: float | None,
    step_ratio: float | None,
    overlap_drop: float | None,
    obs_z: float | None,
    trans_threshold: float,
    rot_threshold: float,
) -> list[str]:
    """Determine discontinuity flags for a single frame.

    The single source of truth for per-frame thresholding, shared by the
    console table in `analyze_reconstruction` and the JSON serializer in
    `report.py` so the two cannot silently diverge.

    `step_ratio` and `overlap_drop` are the values of the *landing* edge
    `(i-1, i)`; both callers pass `None` for the first frame (no landing
    edge), so the "Step"/"Cov" flags never fire on frame 0.
    """
    flags: list[str] = []
    if left_trans_err is not None and left_trans_err > trans_threshold:
        flags.append("L.t")
    if left_rot_err is not None and left_rot_err > rot_threshold:
        flags.append("L.r")
    if right_trans_err is not None and right_trans_err > trans_threshold:
        flags.append("R.t")
    if right_rot_err is not None and right_rot_err > rot_threshold:
        flags.append("R.r")
    if step_ratio is not None and step_ratio > STEP_RATIO_THRESHOLD:
        flags.append("Step")
    if overlap_drop is not None and overlap_drop > OVERLAP_DROP_THRESHOLD:
        flags.append("Cov")
    if obs_z is not None and obs_z < -OBS_Z_THRESHOLD:
        flags.append("Obs")
    return flags


def _aggregate_flagged_edges(
    flagged_frames: list[dict], n: int
) -> dict[tuple[int, int], list[str]]:
    """Aggregate per-frame flags into per-edge discontinuity evidence.

    - L flags on frame i implicate edge (i-1, i).
    - R flags on frame i implicate edge (i, i+1).
    - Step and Cov flags are edge-level — they sit on the landing frame i and
      implicate edge (i-1, i).
    - Obs flags are per-frame context only: attached to any adjacent edge that
      is already flagged by another signal, but they never flag an edge alone
      (a single dim frame is not a discontinuity).

    Returns a dict mapping edge `(a, b)` → list of evidence strings.
    """
    flagged_edges: dict[tuple[int, int], list[str]] = {}
    for f in flagged_frames:
        idx = f["seq_idx"]
        for flag in f["flags"]:
            if flag == "Obs":
                continue  # attached below as endpoint context
            if flag.startswith("L") and idx > 0:
                edge = (idx - 1, idx)
            elif flag.startswith("R") and idx < n - 1:
                edge = (idx, idx + 1)
            elif flag in ("Step", "Cov") and idx > 0:
                edge = (idx - 1, idx)  # landing edge
            else:
                continue
            flagged_edges.setdefault(edge, []).append(
                f"frame {f['frame_number']} {flag}"
            )

    # Attach Obs context to adjacent edges that are already flagged.
    for f in flagged_frames:
        if "Obs" not in f["flags"]:
            continue
        idx = f["seq_idx"]
        for edge in ((idx - 1, idx), (idx, idx + 1)):
            if edge in flagged_edges:
                flagged_edges[edge].append(f"frame {f['frame_number']} Obs")

    return flagged_edges


def _select_core_edges(
    flagged_edges: dict[tuple[int, int], list[str]],
    seq_image_indexes: list[int],
    pair_counts: dict[tuple[int, int], int],
) -> dict[tuple[int, int], list[str]]:
    """Cluster adjacent flagged edges and keep only the core edge per cluster.

    A single discontinuity at edge (A, A+1) causes the neighboring edges to
    also get flagged because even the nearest 2 extrapolation points straddle
    the break.  Consecutive flagged edges are clustered and the one with the
    most evidence (flag count) is kept, breaking ties by lowest shared 3D
    point count, read from `pair_counts` (``(img_a, img_b)`` → count).

    Returns `core_edges`, mapping the kept edge → its evidence.
    """
    core_edges: dict[tuple[int, int], list[str]] = {}
    if not flagged_edges:
        return core_edges

    # Build clusters of adjacent edges.
    sorted_edges = sorted(flagged_edges.keys())
    clusters: list[list[tuple[int, int]]] = []
    current_cluster: list[tuple[int, int]] = [sorted_edges[0]]
    for edge in sorted_edges[1:]:
        prev = current_cluster[-1]
        if edge[0] <= prev[1]:  # adjacent or overlapping
            current_cluster.append(edge)
        else:
            clusters.append(current_cluster)
            current_cluster = [edge]
    clusters.append(current_cluster)

    # Pick the core edge per cluster: most evidence, then fewest shared points.
    for cluster in clusters:
        best_edge = max(
            cluster,
            key=lambda e: (
                len(flagged_edges[e]),
                -pair_counts.get(
                    (seq_image_indexes[e[0]], seq_image_indexes[e[1]]),
                    0,
                ),
            ),
        )
        core_edges[best_edge] = flagged_edges[best_edge]

    return core_edges


# ---------------------------------------------------------------------------
# Break verdict: which listed discontinuities are breaks in the solve.
# See `constants.py` for the rule and the evidence behind its constants.
# ---------------------------------------------------------------------------


def _image_rig_frames(recon) -> np.ndarray | None:
    """Each image's rig frame index from ``recon.rig_frame_data``, or None.

    None when the reconstruction stores no rig frames, so the break verdict
    then counts no image outside a sequence's own.
    """
    rig = recon.rig_frame_data
    if rig is None or rig.get("image_frame_indexes") is None:
        return None
    return np.asarray(rig["image_frame_indexes"], dtype=np.int64)


def _nearby_shared_point_counts(
    recon,
    seq_image_indexes: list[int],
    image_rig_frames: np.ndarray | None,
    window: int = BREAK_WINDOW,
) -> list[int]:
    """Per edge, the 3D points seen on both sides of it near it.

    For the sequence's edge ``(k, k+1)``, counts the tracks observed both in an
    image before the edge and in an image after it, near it: on the before side
    the sequence's images ``k - window + 1 .. k``, on the after side its images
    ``k + 1 .. k + window``.  When ``image_rig_frames`` gives each
    reconstruction image's rig frame (from `_image_rig_frames`), every image in
    the same rig frame as one of those sequence images counts with it: the
    other sensors of a rig tie a sensor's path together across a frame where
    that sensor alone sees nothing in common.  Without rig frames only the
    sequence's own images count, so another sequence that merely shares the
    numbering adds nothing.  Only track membership is read, so a point at
    infinity counts like any other.

    Each counted image takes the position of its sequence image.  A track then
    counts for edge ``k`` exactly when two of its observations that are
    consecutive in position, at positions ``p < q``, satisfy ``p <= k < q``,
    ``p > k - window`` and ``q <= k + window``.  For each such pair that is the
    run of edges ``max(p, q - window) .. min(q - 1, p + window - 1)``, and the
    runs of one track's pairs do not overlap, so adding them up counts each
    track once per edge.
    """
    n = len(seq_image_indexes)
    if n < 2:
        return []
    seq = np.asarray(seq_image_indexes, dtype=np.int64)
    position = np.full(recon.image_count, -1, dtype=np.int64)
    if image_rig_frames is not None:
        rig_frames = np.asarray(image_rig_frames, dtype=np.int64)
        seq_frames = rig_frames[seq]
        framed = seq_frames >= 0
        frame_position = np.full(int(rig_frames.max(initial=-1)) + 1, -1, np.int64)
        frame_position[seq_frames[framed]] = np.arange(n)[framed]
        in_frame = rig_frames >= 0
        position[in_frame] = frame_position[rig_frames[in_frame]]
    position[seq] = np.arange(n)
    counts = np.asarray(recon.observation_counts, dtype=np.int64)
    images = np.asarray(recon.track_image_indexes, dtype=np.int64)
    points = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    pos = position[images]
    counted = pos >= 0
    points, pos = points[counted], pos[counted]
    order = np.lexsort((pos, points))
    points, pos = points[order], pos[order]
    pair = (points[1:] == points[:-1]) & (pos[1:] > pos[:-1])
    p, q = pos[:-1][pair], pos[1:][pair]
    start = np.maximum(p, q - window)
    end = np.minimum(q - 1, p + window - 1)
    valid = start <= end
    diff = np.zeros(n, dtype=np.int64)
    np.add.at(diff, start[valid], 1)
    np.add.at(diff, end[valid] + 1, -1)
    return [int(c) for c in np.cumsum(diff)[: n - 1]]


def _break_reference(
    successive_rots: list[float],
    frame_gaps: list[int],
    successive_shared: list[int],
    nearby_shared: list[int],
) -> dict:
    """Sequence-wide references the break verdict compares each edge against.

    All four are medians over the consecutive pairs of registered images, so
    the few breaks they are used to find do not raise them:

    - ``rotation_per_frame_deg``: median of ``rotation / frame-number gap``.
      Dividing by the gap before taking the median keeps the rate right when
      the frame list has dropped or swapped frames, so the gaps vary.
    - ``median_frame_gap``: median frame-number gap.
    - ``median_shared_points``: median shared 3D point count of the pair.
    - ``median_nearby_shared_points``: median count from
      `_nearby_shared_point_counts`.
    """
    if not successive_rots:
        return {
            "rotation_per_frame_deg": 0.0,
            "median_frame_gap": 1.0,
            "median_shared_points": 0.0,
            "median_nearby_shared_points": 0.0,
        }
    rates = [r / g for r, g in zip(successive_rots, frame_gaps)]
    return {
        "rotation_per_frame_deg": float(np.median(rates)),
        "median_frame_gap": float(np.median(frame_gaps)),
        "median_shared_points": float(np.median(successive_shared)),
        "median_nearby_shared_points": float(np.median(nearby_shared)),
    }


def _classify_break(
    *,
    rotation_deg: float,
    frame_gap: int,
    shared_points: int,
    nearby_shared_points: int,
    reference: dict,
) -> dict:
    """Decide whether one edge is a break, and return the quantities it used.

    The expected rotation is the sequence's rotation per unit of frame number
    times ``max(frame_gap, median_frame_gap)``: an edge across dropped frames is
    allowed the rotation of the frames it skips, and an edge closer in frame
    number than the typical pair is still allowed a typical pair's rotation.
    The edge is a break when its rotation exceeds `BREAK_ROTATION_FACTOR` times
    that, its two images share fewer than `BREAK_SHARED_FRACTION` times the
    sequence's median shared points, and the images near it on either side
    share fewer than `BREAK_SHARED_FRACTION` times the median of that count.
    When the expected rotation is 0 (a sequence whose cameras do not turn), any
    rotation counts as exceeding it.
    """
    expected = reference["rotation_per_frame_deg"] * max(
        float(frame_gap), reference["median_frame_gap"]
    )
    if expected > 0:
        ratio = rotation_deg / expected
    else:
        ratio = float("inf") if rotation_deg > 0 else 0.0
    shared_threshold = BREAK_SHARED_FRACTION * reference["median_shared_points"]
    nearby_threshold = BREAK_SHARED_FRACTION * reference["median_nearby_shared_points"]
    return {
        "frame_gap": int(frame_gap),
        "expected_rotation_deg": expected,
        "rotation_ratio": ratio,
        "shared_points": int(shared_points),
        "shared_points_threshold": shared_threshold,
        "nearby_shared_points": int(nearby_shared_points),
        "nearby_shared_points_threshold": nearby_threshold,
        "is_break": bool(
            ratio > BREAK_ROTATION_FACTOR
            and shared_points < shared_threshold
            and nearby_shared_points < nearby_threshold
        ),
    }


def _break_edges(all_sequence_results: list[dict]) -> list[tuple[str, int, int]]:
    """Every listed discontinuity the break verdict calls a break.

    Returns ``(sequence_name, frame_a, frame_b)`` per break, in sequence order
    and then frame order.
    """
    found = []
    for s in all_sequence_results:
        frames = s["seq_frame_numbers"]
        for (a, b), verdict in sorted(s["breaks"].items()):
            if verdict["is_break"]:
                found.append((s["sequence_name"], frames[a], frames[b]))
    return found


def analyze_reconstruction(
    recon,
    *,
    range_numbers: set[int] | None = None,
) -> list[dict]:
    """Analyze a reconstruction for pose discontinuities in sequential data.

    Detects numbered sequences among the reconstruction's image names, then
    for each sequence computes extrapolation errors to find pose discontinuities.
    Reports covisibility and reprojection error context for flagged frames.

    Args:
        recon: A loaded SfmrReconstruction.
        range_numbers: If provided, only include images whose file number
            is in this set.

    Returns:
        List of per-sequence result dicts.
    """
    from ..workspace import number_from_filename

    # Imported lazily to avoid a module-level import cycle: _recon_console
    # imports the pure helper `_flag_frame` from here.
    from ._recon_console import (
        _count,
        print_frame_table,
        print_sequence_discontinuities,
        print_summary,
    )

    image_names = recon.image_names
    num_images = recon.image_count
    quaternions_wxyz = recon.quaternions_wxyz
    translations = recon.translations

    # An image is posed when its rotation and translation are all finite, the
    # rule `SfmrImage::is_posed` states for every reader of a stored pose. The
    # analysis fits poses, so an unposed image takes no part in it.
    posed = np.isfinite(quaternions_wxyz).all(axis=1) & np.isfinite(translations).all(
        axis=1
    )

    # Build name → image index mapping
    name_to_idx = {}
    unposed_count = 0
    for i in range(num_images):
        name = image_names[i]
        if range_numbers is not None:
            file_number = number_from_filename(name)
            if file_number is None or file_number not in range_numbers:
                continue
        if not posed[i]:
            unposed_count += 1
            continue
        name_to_idx[name] = i

    if unposed_count:
        click.echo(
            f"Skipping {_count(unposed_count, 'unposed image', 'unposed images')}, "
            "since the analysis reads camera poses."
        )

    # Detect sequences
    # Image names use "/" on every platform, so the patterns do too.
    summaries = summarize_paths_by_sequence(
        list(name_to_idx.keys()), path_format=PathFormat.POSIX
    )
    numbered_sequences = [s for s in summaries if s.index_set]

    if not numbered_sequences:
        click.echo("No numbered sequences detected among the reconstruction's images.")
        return []

    click.echo(
        f"Reconstruction: {num_images} images, {recon.point_count:,} points, "
        f"{recon.observation_count:,} observations"
    )
    click.echo(f"Found {_count(len(numbered_sequences), 'sequence', 'sequences')}")

    # Per-image point sets drive the overlap-drop and obs-outlier signals.
    # Built once up front; reused across sequences.
    per_image_points = _build_per_image_point_sets(recon)
    covisibility = _covisibility_lookup(recon)

    # Rig frame of every image, so the break verdict can count the other
    # sensors of a rig at the same frames; None without rig data.
    image_rig_frames = _image_rig_frames(recon)

    all_sequence_results = []

    for seq in numbered_sequences:
        sorted_indexes = sorted(seq.index_set)
        seq_path = seq.path

        # Build ordered lists of poses for this sequence
        seq_image_names = []
        seq_image_indexes = []  # index into the reconstruction
        seq_frame_numbers = []
        seq_centers = []
        seq_quats = []

        for idx in sorted_indexes:
            fname = seq_path % idx
            if fname not in name_to_idx:
                continue
            img_idx = name_to_idx[fname]
            quat = RotQuaternion.from_wxyz_array(quaternions_wxyz[img_idx])
            center = quat.camera_center(translations[img_idx])

            seq_image_names.append(fname)
            seq_image_indexes.append(img_idx)
            seq_frame_numbers.append(idx)
            seq_centers.append(center)
            seq_quats.append(quat)

        if len(seq_image_names) < 4:
            click.echo(
                f"\nSkipping sequence {seq_path}: "
                f"only {_count(len(seq_image_names), 'image', 'images')} (need at least 4)"
            )
            continue

        seq_base = seq_path.rsplit(".", 1)[0].split("%")[0].rstrip("_")
        click.echo(f"\nAnalyzing sequence: {seq_path} ({len(seq_image_names)} frames)")

        # Step 1: Pose extrapolation errors
        extrap_results = _compute_extrapolation_errors(
            seq_centers, seq_quats, seq_frame_numbers
        )

        # Compute successive distances and rotations for context
        n = len(seq_centers)
        successive_trans = np.array(
            [np.linalg.norm(seq_centers[i + 1] - seq_centers[i]) for i in range(n - 1)]
        )
        successive_rots = np.array(
            [rotation_angle_deg(seq_quats[i], seq_quats[i + 1]) for i in range(n - 1)]
        )

        # Compute median successive motion as scale reference
        median_trans = float(np.median(successive_trans))
        median_rot = float(np.median(successive_rots))

        # References for the break verdict, from every consecutive pair.
        frame_gaps = [
            seq_frame_numbers[i + 1] - seq_frame_numbers[i] for i in range(n - 1)
        ]
        successive_shared, pair_counts = _consecutive_shared_point_counts(
            covisibility, seq_image_indexes
        )
        nearby_shared = _nearby_shared_point_counts(
            recon, seq_image_indexes, image_rig_frames
        )
        break_reference = _break_reference(
            [float(r) for r in successive_rots],
            frame_gaps,
            successive_shared,
            nearby_shared,
        )

        # Step 2: Secondary signals.  These are complementary to pose
        # extrapolation — polynomial fits can absorb smooth scale/slope
        # changes that these three catch directly.
        step_ratios = _compute_step_ratios(seq_centers)  # per-edge, len n-1
        overlap_drops = _compute_overlap_drops(
            per_image_points, seq_image_indexes
        )  # per-edge, len n-1
        obs_z_scores = _compute_obs_z_scores(
            per_image_points, seq_image_indexes
        )  # per-frame, len n

        # Thresholds for this sequence (consumed by both the console table and
        # the JSON report).  constants.py says why translation scales with the
        # median step and rotation is fixed.
        trans_threshold = POSE_TRANS_FACTOR * median_trans
        rot_threshold = POSE_ROT_DEG

        # Per-frame flags.  StepR/CovR come from the landing edge (i-1, i), so
        # they annotate the frame the edge lands on; both are None when
        # landing_edge < 0 and thus never fire those flags on frame 0.
        flagged_frames = []
        for er in extrap_results:
            i = er["seq_idx"]
            landing_edge = i - 1  # edge index for edge (i-1, i)
            step_r = step_ratios[landing_edge] if landing_edge >= 0 else None
            cov_r = overlap_drops[landing_edge] if landing_edge >= 0 else None
            obs_z = obs_z_scores[i] if i < len(obs_z_scores) else None

            flags = _flag_frame(
                left_trans_err=er["left_trans_err"],
                left_rot_err=er["left_rot_err"],
                right_trans_err=er["right_trans_err"],
                right_rot_err=er["right_rot_err"],
                step_ratio=step_r,
                overlap_drop=cov_r,
                obs_z=obs_z,
                trans_threshold=trans_threshold,
                rot_threshold=rot_threshold,
            )

            if flags:
                flagged_frames.append(
                    {
                        "seq_idx": i,
                        "frame_number": er["frame_number"],
                        "image_name": seq_image_names[i],
                        "image_index": seq_image_indexes[i],
                        "left_trans_err": er["left_trans_err"],
                        "left_rot_err": er["left_rot_err"],
                        "right_trans_err": er["right_trans_err"],
                        "right_rot_err": er["right_rot_err"],
                        "step_ratio": step_r,
                        "overlap_drop": cov_r,
                        "obs_z": obs_z,
                        "flags": flags,
                    }
                )

        # Aggregate per-frame flags into per-edge discontinuities, then
        # cluster adjacent edges down to one core edge per break.
        flagged_edges = _aggregate_flagged_edges(flagged_frames, n)
        core_edges = _select_core_edges(flagged_edges, seq_image_indexes, pair_counts)

        # Break verdict for each listed discontinuity.  Core edges join
        # consecutive images, so edge (a, b) is the sequence's edge index a.
        breaks = {
            (a, b): _classify_break(
                rotation_deg=float(successive_rots[a]),
                frame_gap=frame_gaps[a],
                shared_points=successive_shared[a],
                nearby_shared_points=nearby_shared[a],
                reference=break_reference,
            )
            for a, b in core_edges
        }

        # Mean reprojection error per endpoint of each core edge (context for
        # the summary report).
        core_img_indexes: set[int] = set()
        for a, b in core_edges:
            core_img_indexes.add(seq_image_indexes[a])
            core_img_indexes.add(seq_image_indexes[b])
        reproj_errors = (
            _compute_per_image_mean_errors(recon, list(core_img_indexes))
            if core_edges
            else {}
        )

        seq_result = {
            "sequence": seq_path,
            "sequence_name": seq_base,
            "frame_count": len(seq_image_names),
            "extrap_results": extrap_results,
            "flagged_frames": flagged_frames,
            "flagged_edges": flagged_edges,
            "core_edges": core_edges,
            "pair_counts": pair_counts,
            "seq_image_names": seq_image_names,
            "seq_image_indexes": seq_image_indexes,
            "seq_frame_numbers": seq_frame_numbers,
            "seq_centers": seq_centers,
            "seq_quats": seq_quats,
            "median_trans": median_trans,
            "median_rot": median_rot,
            "step_ratios": step_ratios,
            "overlap_drops": overlap_drops,
            "obs_z_scores": obs_z_scores,
            "trans_threshold": trans_threshold,
            "rot_threshold": rot_threshold,
            "core_edge_reproj_errors": reproj_errors,
            "break_reference": break_reference,
            "breaks": breaks,
        }
        all_sequence_results.append(seq_result)

        # Render this sequence's section, its per-frame table and then its
        # break rule and discontinuities, before the next sequence's header.
        print_frame_table(seq_result)
        print_sequence_discontinuities(seq_result)

    if not all_sequence_results:
        # Every sequence was skipped: nothing was analyzed, so there are no
        # totals and no verdict.
        click.echo("\nNo sequence has the 4 images the analysis needs.")
        return []

    # The totals over every sequence, then the verdict.
    print_summary(all_sequence_results)

    return all_sequence_results
