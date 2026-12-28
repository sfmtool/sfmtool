# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the render-patches command and patch renderer.

Most run on the demo scene (the ``demo_workspace_once`` fixture), an
``embedded_patches`` reconstruction whose patch frames lie exactly in the
surfaces its photographs show and whose bitmaps were rendered from those
photographs, so a render can be checked against the photograph it is drawn on.
"""

import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.patches import PatchCloud
from sfmtool.cli import main
from sfmtool.fileio import read_image_rgb
from sfmtool.geometry import CameraIntrinsics
from sfmtool.progress import Event, Progress
from sfmtool.visualization import _patch_renderer
from sfmtool.visualization._patch_renderer import (
    MODES,
    PatchRenderError,
    _render_image,
    collect_patches,
    render_patches,
)

from ..conftest import ignores_letter_case, picture_bytes

# The demo image the single-image tests draw on: the middle camera, which
# sees the ground, the faces -a and -b, and the top almost edge-on.
_IMAGE = "demo_2"

# The outward normals of the demo cube's faces -a and -b.
_FACE_MINUS_A = (-0.8, -0.6, 0.0)
_FACE_MINUS_B = (0.6, -0.8, 0.0)


def _with_point_at_infinity(sfmr_path):
    """Turn the most observed point of the reconstruction at ``sfmr_path``
    into a point at infinity, build a fixed-extent patch cloud from the
    geometry, so the saved cloud carries a ``w == 0`` tangent-sphere patch
    alongside the finite ones, and save it beside the original. Returns
    ``(path, infinity_point_id)``."""
    recon = SfmrReconstruction.load(str(sfmr_path))
    pos = np.asarray(recon.positions_xyzw, dtype=np.float64).copy()
    counts = np.bincount(
        np.asarray(recon.track_point_indexes), minlength=recon.point_count
    )
    pi = int(np.argmax(counts))
    xyz = pos[pi, :3]
    pos[pi] = np.append(xyz / np.linalg.norm(xyz), 0.0)
    recon = recon.clone_with_changes(positions=pos)
    cloud = PatchCloud.from_reconstruction(
        recon, normal="mean_viewing", extent="fixed", extent_value=0.05
    )
    recon = recon.clone_with_changes(patches=cloud)
    out = sfmr_path.parent / "patched_inf.sfmr"
    recon.save(str(out), operation="test")
    return out, pi


@pytest.fixture
def demo(demo_workspace_once):
    """The demo scene's reconstruction, loaded from its session workspace."""
    return SfmrReconstruction.load(str(demo_workspace_once))


@pytest.fixture
def painted(demo, monkeypatch):
    """The demo scene with its five images renamed. A render of one is a small
    picture painted with the image's index, in place of a drawing."""

    def rename(*names: str):
        def paint(_camera, _rotation, _translation, path, *_args, **_kwargs):
            index = names.index(path.relative_to(demo.workspace_dir).as_posix())
            return np.full((2, 2, 3), index, dtype=np.uint8), 1

        monkeypatch.setattr(_patch_renderer, "_render_image", paint)
        return demo.clone_with_changes(image_names=list(names))

    return rename


def _painted_files(out: Path) -> dict[str, int]:
    """The files below ``out``, each with the image index it is painted with."""
    names = picture_bytes(out)
    return {name: int(read_image_rgb(out / name)[0, 0, 0]) for name in names}


def _painted_difference(source: np.ndarray, rendered: np.ndarray) -> np.ndarray:
    """The absolute per-channel differences of the pixels a render changed."""
    painted = np.any(rendered != source, axis=2)
    assert painted.mean() > 0.2  # the patches cover a fifth of the image
    return np.abs(rendered.astype(np.int16) - source.astype(np.int16))[painted]


# =============================================================================
# Renderer unit behaviour
# =============================================================================


class TestCollectPatches:
    def test_no_patches_raises(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(str(seoul_bull_sfmr_only))
        with pytest.raises(PatchRenderError, match="no patch cloud"):
            collect_patches(recon)

    def test_returns_parallel_arrays(self, demo):
        """One row per point, in point order: the point's position, its
        stored normal and its patch's half-extent vectors, 0.09 m long."""
        centers, u_vec, v_vec, normals, point_ids, w = collect_patches(demo)
        n = len(centers)
        assert n == demo.point_count
        for arr in (u_vec, v_vec, normals):
            assert arr.shape == (n, 3)
        assert point_ids.shape == (n,)
        assert w.shape == (n,)
        np.testing.assert_array_equal(point_ids, np.arange(n))
        np.testing.assert_array_equal(centers, demo.positions)
        np.testing.assert_allclose(normals, demo.normals, atol=1e-6)
        for vec in (u_vec, v_vec):
            np.testing.assert_allclose(np.linalg.norm(vec, axis=1), 0.09, atol=1e-7)
        np.testing.assert_allclose(np.cross(u_vec, v_vec) / 0.09**2, normals, atol=1e-6)
        assert np.all(w == 1.0)

    def test_reports_w_for_points_at_infinity(self, demo_workspace):
        patched, pi = _with_point_at_infinity(demo_workspace)
        recon = SfmrReconstruction.load(str(patched))
        _, _, _, _, point_ids, w = collect_patches(recon)
        # Exactly the injected infinity point's patch is flagged w == 0; the rest
        # stay finite (w == 1).
        inf_rows = w == 0.0
        assert inf_rows.sum() == 1
        assert int(point_ids[inf_rows][0]) == pi
        assert np.all(w[~inf_rows] == 1.0)

    def test_renders_points_at_infinity(self, demo_workspace, tmp_path):
        """The renderer composites a w == 0 patch (direction corners projected as
        rays, no translation) without crashing or culling it as behind-camera."""
        patched, _ = _with_point_at_infinity(demo_workspace)
        recon = SfmrReconstruction.load(str(patched))
        results = render_patches(
            recon, tmp_path / "inf", mode="flat", backface_cull=True
        )
        assert results, "no images rendered"
        assert sum(n for _, n, _ in results) > 0, "no patches drawn"


class TestRenderPatches:
    @pytest.mark.parametrize("mode", ["normal", "flat", "wire"])
    def test_modes_write_images(self, demo, tmp_path, mode):
        out = tmp_path / mode
        results = render_patches(demo, out, mode=mode, image_filter=[_IMAGE])
        assert len(results) == 1
        name, n_drawn, path = results[0]
        assert n_drawn > 0
        img = cv2.imread(str(path))
        assert img is not None and img.size > 0

    def test_progress_reports_each_image_as_a_phase(self, demo, tmp_path):
        """Each image rendered is a phase named by the image, noting how many
        patches it drew and its file once written, followed by a count of the
        images rendered of those the filter matched; the surface render's
        events are nested under the image's phase."""
        events = []
        progress = Progress(on_event=events.append)
        results = render_patches(
            _surfaced(
                demo, measured=range(demo.point_count), height=lambda s, t: 0.2 * s
            ),
            tmp_path / "flat",
            mode="flat",
            image_filter=["demo_1", "demo_3"],
            progress=progress,
        )
        assert [name for name, _, _ in results] == [
            "images/demo_1.jpg",
            "images/demo_3.jpg",
        ]
        top = [
            (type(e).__name__, getattr(e, "phase", None))
            for e in events
            if isinstance(e, (Event.Enter, Event.Leave)) and e.depth == 0
        ]
        assert top == [
            ("Enter", "images/demo_1.jpg"),
            ("Leave", "images/demo_1.jpg"),
            ("Enter", "images/demo_3.jpg"),
            ("Leave", "images/demo_3.jpg"),
        ]
        notes = [e.note for e in events if isinstance(e, Event.Leave) and e.depth == 0]
        assert notes == [f"{n} patches -> {path.name}" for _, n, path in results]
        images = [
            (e.done, e.total)
            for e in events
            if isinstance(e, Event.Count) and e.unit == "images"
        ]
        assert images == [(1, 2), (2, 2)]
        # The flat mode renders the measured, curved patch surfaces, whose
        # count of patches arrives inside each image's phase.
        open_image, counted = None, set()
        for e in events:
            if isinstance(e, Event.Enter) and e.depth == 0:
                open_image = e.phase
            elif isinstance(e, Event.Leave) and e.depth == 0:
                open_image = None
            elif isinstance(e, Event.Count) and e.unit == "patches":
                counted.add(open_image)
        assert counted == {"images/demo_1.jpg", "images/demo_3.jpg"}

    def test_a_cancelled_progress_renders_nothing(self, demo, tmp_path):
        progress = Progress()
        progress.cancel()
        with pytest.raises(InterruptedError):
            render_patches(demo, tmp_path / "none", mode="wire", progress=progress)
        assert not list((tmp_path / "none").glob("*.png"))

    def test_texture_requires_bitmaps(self, demo, tmp_path):
        recon = demo.clone_with_changes(patch_bitmaps=None)
        with pytest.raises(PatchRenderError, match="bitmaps"):
            render_patches(recon, tmp_path / "tex", mode="texture")

    def test_texture_opaque_threshold(self, demo, tmp_path):
        """Each bitmap is a render of its patch from a photograph, and each
        patch frame lies in the surface, so the texture drawn on a photograph
        is that photograph: the median painted channel is within 8 levels of
        the source (4 or 5 in each image), where a bitmap flipped about either
        axis puts it 11 or 12 off, and one of another point 20."""
        results = render_patches(
            demo,
            tmp_path / "tex",
            mode="texture",
            opaque_threshold=0.0,
            image_filter=[_IMAGE],
        )
        assert results and results[0][1] > 0
        name, _, out_path = results[0]
        source = read_image_rgb(Path(demo.workspace_dir) / name)
        difference = _painted_difference(source, read_image_rgb(out_path))
        assert np.median(difference) <= 8

    def test_texture_non_opaque(self, demo, tmp_path):
        # Exercises the confidence-alpha (warped_a / 255) compositing branch.
        results = render_patches(
            demo, tmp_path / "tex", mode="texture", image_filter=[_IMAGE]
        )
        assert results and results[0][1] > 0

    def test_texture_ignores_colour_bytes_at_alpha_0(self, demo, tmp_path):
        """A texel whose alpha is 0 carries no colour: with a block of such
        texels in every bitmap, the texture render is the same whether their
        colour bytes are 0 or not, and differs from the render with the
        block's alpha left as it was."""
        bitmaps = np.asarray(demo.patch_bitmaps).copy()
        r = bitmaps.shape[1]
        block = (slice(None), slice(r // 4, r // 2), slice(r // 4, r // 2))
        zeroed = bitmaps.copy()
        zeroed[block] = 0
        painted = zeroed.copy()
        painted[block + (slice(0, 3),)] = 255

        def render(bmp, name):
            recon = demo.clone_with_changes(patch_bitmaps=bmp)
            out = render_patches(
                recon, tmp_path / name, mode="texture", image_filter=[_IMAGE]
            )
            return read_image_rgb(out[0][2])

        with_zeros = render(zeroed, "zeroed")
        assert np.array_equal(with_zeros, render(painted, "painted"))
        assert not np.array_equal(with_zeros, render(bitmaps, "whole"))

    def test_opaque_threshold_drops_low_confidence(self, demo, tmp_path):
        # Bitmaps with alpha=20 (~0.078). A threshold above that paints nothing;
        # a threshold below it paints. (n_drawn counts patches, not texels, so
        # compare the rendered pixels against the untouched source.)
        bitmaps = np.asarray(demo.patch_bitmaps).copy()
        bitmaps[..., 3] = 20
        recon = demo.clone_with_changes(patch_bitmaps=bitmaps)
        below = render_patches(
            recon,
            tmp_path / "lo",
            mode="texture",
            opaque_threshold=0.0,
            image_filter=[_IMAGE],
        )
        above = render_patches(
            recon,
            tmp_path / "hi",
            mode="texture",
            opaque_threshold=0.1,
            image_filter=[_IMAGE],
        )
        name = below[0][0]
        # The renderer decodes the source with `read_image_rgb`, so the
        # untouched source is read the same way.
        source = read_image_rgb(Path(recon.workspace_dir) / name)
        painted = read_image_rgb(below[0][2])
        dropped = read_image_rgb(above[0][2])
        assert np.any(painted != source)  # below-threshold confidence is drawn
        assert np.array_equal(dropped, source)  # above-threshold drops everything

    def test_flat_actually_composites(self, demo, tmp_path):
        # The rendered frame must differ from the untouched source image,
        # locking in that patches are drawn (and the corner/channel handling).
        results = render_patches(
            demo, tmp_path / "f", mode="flat", image_filter=[_IMAGE]
        )
        name, _, out_path = results[0]
        rendered = cv2.imread(str(out_path))
        source = cv2.imread(str(Path(demo.workspace_dir) / name))
        assert rendered.shape == source.shape
        assert np.any(rendered != source)

    @pytest.mark.parametrize(
        ("image", "face_turned_away"),
        [("demo_0", _FACE_MINUS_B), ("demo_4", _FACE_MINUS_A)],
    )
    def test_backface_cull_reduces_count(self, demo, tmp_path, image, face_turned_away):
        """The outer cameras see one side face of the cube from behind: the
        cull takes off as many patches as that face holds, 64, and keeps the
        top's, which those cameras see at about 87 degrees."""
        culled = render_patches(
            demo, tmp_path / "c", mode="wire", backface_cull=True, image_filter=[image]
        )
        uncull = render_patches(
            demo,
            tmp_path / "u",
            mode="wire",
            backface_cull=False,
            image_filter=[image],
        )
        normals = np.asarray(demo.normals, dtype=np.float64)
        on_face = int((np.abs(normals - face_turned_away).max(axis=1) < 1e-5).sum())
        assert on_face == 64
        assert uncull[0][1] - culled[0][1] == on_face

    def test_upscale_enlarges_output(self, demo, tmp_path):
        r1 = render_patches(demo, tmp_path / "a", mode="wire", image_filter=[_IMAGE])
        r3 = render_patches(
            demo, tmp_path / "b", mode="wire", upscale=3.0, image_filter=[_IMAGE]
        )
        small = cv2.imread(str(r1[0][2]))
        big = cv2.imread(str(r3[0][2]))
        assert big.shape[0] == small.shape[0] * 3
        assert big.shape[1] == small.shape[1] * 3

    def test_image_filter_no_match(self, demo, tmp_path):
        results = render_patches(
            demo, tmp_path / "z", mode="wire", image_filter=["nope"]
        )
        assert results == []

    def test_border_color_is_rgb(self, demo, tmp_path):
        # --border-color is R,G,B: a red (255,0,0) request must paint red
        # borders, not blue (which is what BGR-ordering would produce).
        results = render_patches(
            demo,
            tmp_path / "b",
            mode="wire",
            border_color=(255, 0, 0),
            border_thickness=2,
            image_filter=[_IMAGE],
        )
        img = cv2.imread(str(results[0][2]))  # cv2 reads as BGR
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        red = (r > 200) & (b < 60) & (g < 60)
        blue = (b > 200) & (r < 60) & (g < 60)
        assert red.any()
        assert not blue.any()

    def test_images_whose_flat_names_meet_are_all_written(self, painted, tmp_path):
        """And an image has the same file when only some are rendered."""
        recon = painted("p/a.jpg", "p/a.png", "p__a.jpg", "q/b.jpg", "q/c.jpg")
        events = []
        out = tmp_path / "all"
        render_patches(
            recon, out, mode="wire", progress=Progress(on_event=events.append)
        )
        files = {
            "p/a.jpg_wire.png": 0,
            "p/a.png_wire.png": 1,
            "p__a_wire.png": 2,
            "q/b_wire.png": 3,
            "q/c_wire.png": 4,
        }
        assert _painted_files(out) == files
        notes = [e.note for e in events if isinstance(e, Event.Leave)]
        assert notes == [f"1 patches -> {file}" for file in files]

        # A second run into the marked directory.
        render_patches(recon, out, mode="wire")
        assert _painted_files(out) == files

        some = tmp_path / "some"
        render_patches(recon, some, mode="wire", image_filter=["a.png", "b.jpg"])
        assert _painted_files(some) == {"p/a.png_wire.png": 1, "q/b_wire.png": 3}

    def test_names_that_differ_in_letter_case_do_not_share_a_file(
        self, painted, tmp_path
    ):
        recon = painted("a.jpg", "A.jpg", "b.jpg", "c.jpg", "d.jpg")
        out = tmp_path / "out"
        if ignores_letter_case(tmp_path):
            with pytest.raises(ValueError, match="The render of A.jpg would replace"):
                render_patches(recon, out, mode="wire")
            assert _painted_files(out) == {"a.jpg_wire.png": 0}
        else:
            render_patches(recon, out, mode="wire")
            files = [f"{name}.jpg_wire.png" for name in "aAbcd"]
            assert _painted_files(out) == dict(zip(files, range(5)))

    def test_unknown_mode_raises(self, demo, tmp_path):
        with pytest.raises(PatchRenderError, match="unknown mode"):
            render_patches(demo, tmp_path / "z", mode="bogus")


def _surfaced(recon, measured=(), height=lambda s, t: 0.0, holes=()):
    """``recon`` with a patch surface at its bitmaps' resolution: the points
    in ``measured`` measured with the field ``height(s, t)`` at each texel
    centre, the texels in ``holes`` excluded, and every other point
    unmeasured at height 0, every included texel seen."""
    n = recon.point_count
    r = np.asarray(recon.patch_bitmaps).shape[1]
    centre = (2 * np.arange(r) + 1) / r - 1.0
    s, t = np.meshgrid(centre, -centre)
    field = np.array(
        [
            [encode_patch_height(height(a, b)) for a, b in zip(sr, tr)]
            for sr, tr in zip(s, t)
        ],
        dtype=np.int8,
    )
    for y, x in holes:
        field[y, x] = -128
    heights = np.zeros((n, r, r), np.int8)
    status = np.zeros(n, np.uint8)
    for p in measured:
        heights[p] = field
        status[p] = 1
    included = (heights != -128).reshape(n, -1)
    rows = np.packbits(included, axis=1, bitorder="little")
    bits = rows[np.asarray(recon.track_point_indexes)]
    return recon.clone_with_changes(
        patch_height_codes_y_x=heights,
        patch_visibility_y_x_bits=bits,
        patch_surface_status=status,
    )


def encode_patch_height(h):
    """The height code nearest ``h`` half-extents: ``h(c) = c (32 + |c|) / 20193``."""
    codes = np.arange(-127, 128)
    return int(codes[np.argmin(np.abs(codes * (32 + np.abs(codes)) / 20193 - h))])


def _nearest_point(recon, name):
    """The point observed in image ``name`` nearest its camera, of those
    whose projection is at least 40 pixels inside the frame."""
    image = _image_index(recon, name)
    observed = np.unique(
        np.asarray(recon.track_point_indexes)[
            np.asarray(recon.track_image_indexes) == image
        ]
    )
    cam = recon.image_intrinsics(image)
    best, best_d = None, np.inf
    for p in observed:
        xyz = np.asarray(recon.positions_xyzw[p][:3], dtype=np.float64)
        px, camera = _project(recon, image, xyz)
        inside = 40 <= px[0] <= cam.width - 40 and 40 <= px[1] <= cam.height - 40
        d = np.linalg.norm(xyz - camera)
        if inside and d < best_d:
            best, best_d = int(p), d
    return best


def _image_index(recon, name):
    return [i for i, n in enumerate(recon.image_names) if name in n][0]


def _project(recon, image, xyz):
    """``xyz``'s pixel in image ``image``, and the camera centre."""
    from sfmtool.geometry import RotQuaternion

    rot = np.asarray(
        RotQuaternion.from_wxyz_array(
            recon.quaternions_wxyz[image]
        ).to_rotation_matrix()
    )
    t = np.asarray(recon.translations[image])
    cam = rot @ xyz + t
    px = np.asarray(recon.image_intrinsics(image).ray_to_pixel_batch(cam[None]))[0]
    return px, -rot.T @ t


class TestMeasuredSurfaces:
    """A measured patch surface drawn through ``render_patch_surfaces``."""

    @pytest.mark.parametrize("mode", ["texture", "normal", "flat"])
    def test_flat_and_unmeasured_patches_render_as_before(self, demo, tmp_path, mode):
        """A patch surface whose patches are unmeasured, or measured with a
        flat field, renders byte for byte as the reconstruction with none."""
        nearest = _nearest_point(demo, _IMAGE)
        renders = []
        for name, recon in [
            ("none", demo),
            ("unmeasured", _surfaced(demo)),
            ("flat", _surfaced(demo, measured=[nearest])),
        ]:
            out = render_patches(
                recon, tmp_path / name, mode=mode, image_filter=[_IMAGE], border=True
            )
            renders.append((out[0][1], read_image_rgb(out[0][2])))
        for count, image in renders[1:]:
            assert count == renders[0][0]
            assert np.array_equal(image, renders[0][1])

    def test_a_measured_surface_draws_where_the_binding_hits(self, demo, tmp_path):
        """A measured point with a curved field is drawn from the binding's
        hits: its pixels change, the rest of the image does not, and in
        normal mode each hit shows the surface's own normal, ``(n + 1) / 2``."""
        point = _nearest_point(demo, _IMAGE)
        recon = _surfaced(demo, measured=[point], height=lambda s, t: 0.5 * s * s)
        image = _image_index(recon, _IMAGE)
        flat = render_patches(
            demo, tmp_path / "flat", mode="normal", image_filter=[_IMAGE]
        )
        curved = render_patches(
            recon, tmp_path / "curved", mode="normal", image_filter=[_IMAGE]
        )
        before, after = read_image_rgb(flat[0][2]), read_image_rgb(curved[0][2])
        h, w = after.shape[:2]
        hits = recon.render_patch_surfaces(image, width=w, height=h)
        assert list(hits["surface_points"]) == [point]
        assert len(hits["pixels"]) > 100
        changed = np.flatnonzero(np.any(before != after, axis=2))
        # The point's flat square is gone and its surface drawn: every pixel
        # that changed is within the square's or the surface's reach.
        assert len(changed) > 0
        ys, xs = np.divmod(hits["pixels"], w)
        cy, cx = np.divmod(changed, w)
        pad = 0.5 * max(np.ptp(xs), np.ptp(ys))
        assert cx.min() >= xs.min() - pad and cx.max() <= xs.max() + pad
        assert cy.min() >= ys.min() - pad and cy.max() <= ys.max() + pad
        # A curved surface shades across itself.
        rgb = after.reshape(-1, 3)[hits["pixels"]]
        want = (np.clip((hits["normals"] + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(
            np.uint8
        )
        assert np.array_equal(rgb, want)
        assert len(np.unique(want, axis=0)) > 10

    @pytest.mark.parametrize("in_front", [True, False])
    def test_a_flat_square_and_a_surface_are_ordered_by_distance(
        self, demo, tmp_path, in_front
    ):
        """A flat square moved halfway to the camera, in front of a measured
        surface, hides it at the surface's centre; moved behind it, the
        surface hides the square, whichever the painter's order draws
        first. Flat mode, with the two points coloured red and blue."""
        image = _image_index(demo, _IMAGE)
        measured = _nearest_point(demo, _IMAGE)
        positions = np.asarray(demo.positions_xyzw, dtype=np.float64).copy()
        centre = positions[measured, :3]
        px, camera = _project(demo, image, centre)
        other = (measured + 1) % demo.point_count
        factor = 0.5 if in_front else 1.5
        positions[other, :3] = camera + factor * (centre - camera)
        colors = np.asarray(demo.colors).copy()
        colors[measured] = (255, 0, 0)
        colors[other] = (0, 0, 255)
        recon = _surfaced(
            demo.clone_with_changes(positions=positions, colors=colors),
            measured=[measured],
            height=lambda s, t: 0.2 * s * t,
        )
        out = render_patches(
            recon,
            tmp_path / "o",
            mode="flat",
            image_filter=[_IMAGE],
            backface_cull=False,
        )
        rendered = read_image_rgb(out[0][2])
        h, w = rendered.shape[:2]
        hits = recon.render_patch_surfaces(image, width=w, height=h, both_sides=True)
        k = int(np.floor(px[1])) * w + int(np.floor(px[0]))
        assert k in hits["pixels"], "the surface covers its centre's pixel"
        got = tuple(rendered.reshape(-1, 3)[k])
        assert got == ((0, 0, 255) if in_front else (255, 0, 0))

    def test_the_binding_refuses_bad_input(self, demo):
        recon = _surfaced(demo, measured=[0], height=lambda s, t: 0.3 * s)
        hits = recon.render_patch_surfaces(0, width=64, height=48, color=True)
        assert set(hits) == {
            "surface_points",
            "pixels",
            "distances",
            "points",
            "normals",
            "colors",
            "alphas",
        }
        assert hits["pixels"].dtype == np.int64 and hits["normals"].dtype == np.float32
        assert not hits["pixels"].flags.writeable
        plain = recon.render_patch_surfaces(0, width=64, height=48)
        assert plain["colors"] is None and plain["alphas"] is None
        with pytest.raises(IndexError):
            recon.render_patch_surfaces(recon.image_count, width=64, height=48)
        with pytest.raises(ValueError, match="at least 1 x 1"):
            recon.render_patch_surfaces(0, width=0, height=48)
        with pytest.raises(ValueError, match="pixel_scale"):
            recon.render_patch_surfaces(0, width=64, height=48, pixel_scale=-1.0)
        no_bitmaps = recon.clone_with_changes(patch_bitmaps=None)
        with pytest.raises(ValueError, match="bitmaps"):
            no_bitmaps.render_patch_surfaces(0, width=64, height=48, color=True)


class TestSquaresAgainstASurfaceHit:
    """``_render_image``'s ordering of flat squares against a measured
    surface's hits, on a 64 x 64 pinhole camera at the origin looking down
    ``-z``, with one hit given in place of ``render_patch_surfaces``.

    Square B is tilted, from 2 m away on the right to 10 m on the left, so the
    painter's order, by mean depth, paints it before square C, flat at 4 m,
    though at the right of the canvas B is the nearer of the two."""

    _BG, _B, _C, _HIT = (100, 100, 100), (0, 0, 200), (0, 200, 0), (200, 0, 0)

    def _render(self, tmp_path, pixel, distance, alpha):
        from sfmtool.fileio import write_image_rgb
        from sfmtool.geometry import CameraIntrinsics
        from sfmtool.visualization._patch_renderer import (
            _normal_to_rgb,
            _quad_corners,
            _render_image,
        )

        image = tmp_path / "bg.png"
        write_image_rgb(image, np.full((64, 64, 3), self._BG, np.uint8))
        cam = CameraIntrinsics(
            "PINHOLE",
            64,
            64,
            {
                "focal_length_x": 100.0,
                "focal_length_y": 100.0,
                "principal_point_x": 32.0,
                "principal_point_y": 32.0,
            },
        )
        centers = np.array([[0.0, 0.0, -6.0], [1.0, -0.5, -4.0]])
        u_vec = np.array([[0.6, 0.0, 4.0], [0.6, 0.0, 0.0]])
        v_vec = np.array([[0.0, 0.5, 0.0], [0.0, 0.6, 0.0]])
        normals = np.cross(u_vec, v_vec)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        x, y = pixel
        hit = {
            "surface_points": np.array([2]),
            "pixels": np.array([y * 64 + x]),
            "distances": np.array([distance], np.float32),
            "points": np.array([2]),
            "normals": np.array([[0.0, 0.0, 1.0]], np.float32),
            "colors": None,
            "alphas": None,
        }
        canvas, _ = _render_image(
            cam,
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            image,
            _quad_corners(centers, u_vec, v_vec),
            centers,
            normals,
            _normal_to_rgb(normals),
            np.array([0, 1]),
            np.array([self._B, self._C], np.uint8),
            None,
            np.ones(2),
            mode="flat",
            border=False,
            border_color=(0, 255, 0),
            border_thickness=1,
            alpha=alpha,
            opaque_threshold=None,
            upscale=1.0,
            backface_cull=False,
            surfaces=lambda w, h: hit,
            point_colors=np.array([self._B, self._C, self._HIT], np.uint8),
            u_vec=u_vec,
            v_vec=v_vec,
        )
        return canvas[y, x]

    @staticmethod
    def _distance(pixel, center, u, v):
        """The distance from the camera to the plane of a square along the
        ray of ``pixel``, whose centre is at integer coordinates."""
        d = np.array([(pixel[0] - 32) / 100, -(pixel[1] - 32) / 100, -1.0])
        n = np.cross(u, v)
        return float(n @ np.asarray(center) / (n @ d) * np.linalg.norm(d))

    def test_a_square_behind_a_hit_a_nearer_square_brought_forward_stays_hidden(
        self, tmp_path
    ):
        """At a pixel where B is nearer than the hit and C farther, B brings
        the hit forward before C is painted; C must then stay hidden, so B
        shows."""
        pixel = (55, 32)
        near = self._distance(pixel, [0, 0, -6], [0.6, 0, 4], [0, 0.5, 0])
        far = self._distance(pixel, [1, -0.5, -4], [0.6, 0, 0], [0, 0.6, 0])
        assert near < 3.0 < far
        assert tuple(self._render(tmp_path, pixel, 3.0, 1.0)) == self._B

    def test_a_square_brings_a_hit_forward_only_where_it_paints(self, tmp_path):
        """At a pixel inside B's bounding box but off B, where B's plane is
        nearer than a half-transparent hit and C farther, the hit is not
        brought forward: C is painted and the hit over it, so C shows
        through the hit."""
        pixel = (58, 56)
        near = self._distance(pixel, [0, 0, -6], [0.6, 0, 4], [0, 0.5, 0])
        far = self._distance(pixel, [1, -0.5, -4], [0.6, 0, 0], [0, 0.6, 0])
        assert near < 3.0 < far
        got = self._render(tmp_path, pixel, 3.0, 0.5).astype(int)
        # C at half over the grey, then the hit at half over that.
        want = np.array([125, 75, 25])
        assert np.abs(got - want).max() <= 1, got


# =============================================================================
# CLI
# =============================================================================


class TestRenderPatchesCLI:
    def test_help(self):
        result = CliRunner().invoke(main, ["render-patches", "--help"])
        assert result.exit_code == 0
        assert "oriented patches" in result.output
        assert all(mode in result.output for mode in MODES)

    def test_non_sfmr_rejected(self, tmp_path):
        recon = tmp_path / "recon.txt"
        recon.write_bytes(b"fake")
        result = CliRunner().invoke(
            main, ["render-patches", str(recon), "-o", str(tmp_path / "out")]
        )
        assert result.exit_code != 0
        assert ".sfmr" in result.output

    def test_missing_reconstruction_errors(self, tmp_path):
        result = CliRunner().invoke(
            main,
            [
                "render-patches",
                str(tmp_path / "nope.sfmr"),
                "-o",
                str(tmp_path / "out"),
            ],
        )
        assert result.exit_code != 0

    def test_output_required(self):
        result = CliRunner().invoke(main, ["render-patches", "dummy.sfmr"])
        assert result.exit_code != 0

    def test_rejects_sift_files(self, seoul_bull_sfmr_only, tmp_path):
        """A sift_files recon is rejected up front (the surfel precondition),
        with a pointer to the conversion bridge."""
        result = CliRunner().invoke(
            main,
            [
                "render-patches",
                str(seoul_bull_sfmr_only),
                "-o",
                str(tmp_path / "out"),
                "--mode",
                "wire",
            ],
        )
        assert result.exit_code != 0
        assert "embedded_patches" in result.output

    def test_bad_border_color(self, demo_workspace_once, tmp_path):
        result = CliRunner().invoke(
            main,
            [
                "render-patches",
                str(demo_workspace_once),
                "-o",
                str(tmp_path / "out"),
                "--mode",
                "wire",
                "--border-color",
                "300,0",
            ],
        )
        assert result.exit_code != 0

    def test_opaque_out_of_range_rejected(self, demo_workspace_once, tmp_path):
        result = CliRunner().invoke(
            main,
            [
                "render-patches",
                str(demo_workspace_once),
                "-o",
                str(tmp_path / "out"),
                "--opaque",
                "2.0",
                "--images",
                _IMAGE,
            ],
        )
        assert result.exit_code != 0
        assert "between 0 and 1" in result.output

    def test_bare_opaque_defaults(self, demo_workspace_once, tmp_path):
        out = tmp_path / "out"
        result = CliRunner().invoke(
            main,
            [
                "render-patches",
                str(demo_workspace_once),
                "-o",
                str(out),
                "--opaque",
                "--images",
                _IMAGE,
            ],
        )
        assert result.exit_code == 0, result.output
        assert list(out.glob("*_texture.png"))

    def test_e2e_wire(self, demo_workspace_once, tmp_path):
        out = tmp_path / "out"
        result = CliRunner().invoke(
            main,
            [
                "render-patches",
                str(demo_workspace_once),
                "-o",
                str(out),
                "--mode",
                "wire",
                "--images",
                _IMAGE,
            ],
        )
        assert result.exit_code == 0, result.output
        pngs = list(out.glob("*_wire.png"))
        assert len(pngs) == 1
        # The image's line, as each image's file is written, before the summary.
        lines = result.output.splitlines()
        (line,) = [line for line in lines if " patches -> " in line]
        assert re.fullmatch(
            r"  images/demo_2\.jpg: \d+ patches -> images__demo_2_wire\.png", line
        ), line
        assert lines.index(line) < lines.index(f"Rendered 1 image(s) to: {out}")


def _panorama_overlay(tmp_path, turn_wxyz, *, center=(0.02, 0.1, -2.0)):
    """One square of half-width 0.4 at ``center``, drawn flat with a border on a
    blank panorama whose camera is turned by ``turn_wxyz``: the canvas and the
    number of squares drawn."""
    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), np.full((200, 400, 3), 40, np.uint8))
    center = np.asarray(center, dtype=np.float64)
    facing = -center / np.linalg.norm(center)
    u = np.cross([0.0, 1.0, 0.0], facing)
    u = 0.4 * (u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.eye(3)[0])
    v = np.cross(facing, u)
    quad = np.stack([center - u - v, center + u - v, center + u + v, center - u + v])
    return _render_image(
        CameraIntrinsics("EQUIRECTANGULAR", 400, 200, {}),
        np.array(turn_wxyz),
        np.zeros(3),
        path,
        quad[None],
        center[None],
        facing[None],
        np.array([[200, 100, 50]]),
        np.array([0]),
        np.array([[200, 100, 50]], dtype=np.uint8),
        None,
        np.ones(1),
        mode="flat",
        border=True,
        border_color=(0, 255, 0),
        border_thickness=1,
        alpha=1.0,
        opaque_threshold=None,
        upscale=1.0,
        backface_cull=True,
    )


def test_a_square_across_a_panorama_s_seam_is_drawn_at_both_edges(tmp_path):
    """A square straight behind a panorama is the one drawn ahead, half a width
    along and in two pieces, and is counted once."""
    ahead, n_ahead = _panorama_overlay(tmp_path, [1.0, 0.0, 0.0, 0.0])
    behind, n_behind = _panorama_overlay(tmp_path, [0.0, 0.0, 1.0, 0.0])
    assert n_ahead == n_behind == 1
    painted = (ahead != 40).any(axis=2)
    assert painted[:, 180:220].any() and not painted[:, [0, -1]].any()
    moved = np.roll(ahead, 200, axis=1)
    edges = (behind != 40).any(axis=2)
    assert edges[:, 0].any() and edges[:, -1].any()
    # The same pixels, but for the rounding of the border's corners.
    np.testing.assert_array_equal(
        cv2.dilate(edges.astype(np.uint8), np.ones((3, 3)))
        >= np.roll(painted, 200, axis=1),
        True,
    )
    assert np.any(moved != behind, axis=2).mean() < 0.002


def test_a_square_over_a_panorama_s_pole_is_left_out(tmp_path):
    """A square round the zenith covers every longitude, which no four-sided
    region of the image is, so it is not drawn rather than drawn wrongly."""
    canvas, n = _panorama_overlay(
        tmp_path, [1.0, 0.0, 0.0, 0.0], center=(0.01, 2.0, -0.01)
    )
    assert n == 0
    assert (canvas == 40).all()
