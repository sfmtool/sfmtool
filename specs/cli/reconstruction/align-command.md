# `sfm align` Command

## Overview

Aligns multiple `.sfmr` reconstructions into a common coordinate frame defined by a reference
reconstruction. Two alignment methods are available: point-based (points) and pose-based
(cameras).

## Command Syntax

```bash
sfm align <REFERENCE.sfmr> <ALIGN1.sfmr> [ALIGN2.sfmr ...] --output-dir <DIR> [OPTIONS...]
```

The reference reconstruction defines the target coordinate frame. All other reconstructions
are transformed to align with it.

## Alignment Methods

| Method | Description |
|--------|-------------|
| `points` (default) | Aligns via 3D points: each reconstruction's tracks triangulated again through the other's cameras, fitted by a robust, uncertainty-weighted similarity |
| `cameras` | Aligns via the camera poses of the paired images |

Both methods start by pairing the images of each two reconstructions by the
hash of the image file first, and then by name: an `embedded_patches`
reconstruction stores each image's hash, and a `sift_files` one's are read from
its `.sift` files' metadata. Images renamed or moved to another folder still
pair, and images of the same name pair whether or not their files are the same,
so the same photographs at another resolution pair too. The rule, including a
file held by several images, is in
[reconstruction-alignment.md](../../core/analysis/reconstruction-alignment.md#pairing-the-images-image_pairingrs).

`points` matches no keypoints. Each track of one reconstruction seen in two or more shared
images has its keypoints read as pixels of the other's paired images and is triangulated
through the other's cameras, with each image's own intrinsics; the track's point and that
triangulation are one correspondence. Both reconstructions' tracks are carried this way, so
the answer is the same whichever is aligned to which: aligning B to A gives the inverse of
aligning A to B. A track seen in only one shared image is placed on the other
reconstruction's patch squares there, as a measurement endpoint is resolved, so two
reconstructions that share a single image still align when the other has patch frames (an
`embedded_patches` reconstruction has them; a `sift_files` one usually does not, and the
output says such tracks were not placed). Each correspondence is weighted by how precisely its
two places are triangulated, so a loosely triangulated far background does not set the scale
against a tightly triangulated near object, and a robust fit rejects wrong correspondences
without a threshold to choose. See
[reconstruction-alignment.md](../../core/analysis/reconstruction-alignment.md#correspondences-by-points-cross_triangulationrs).

The two methods answer different questions when the inputs are not similar to each other, as
an uncorrected solve and a ground truth often are not: `cameras` fits the camera centres, and
`points` fits the well-triangulated structure. On such a pair the cameras land farther from
the reference's under `points` than under `cameras`, and the near structure closer.

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--output-dir / -o` | path | required | Output directory for aligned reconstructions |
| `--method` | `cameras` \| `points` | `points` | Alignment method |
| `--confidence` | float (0–1) | 0.7 | Confidence threshold for image matches. Used only by `--method cameras`; accepted but ignored for `--method points` (not rejected). |

`--method points` takes no option: its weights and its robust fit choose no threshold a person
could tune. `--method cameras` refuses an input whose camera poses fit a scale that is zero or
negative, which happens when part of a reconstruction is placed wrongly: under the averaged
camera rotation its cameras run against the reference's, and no similarity maps one set onto
the other.

## Multi-Reconstruction Alignment

When aligning more than one reconstruction, the command builds a connectivity graph of shared
images to determine alignment order. Alignment expands greedily from the reference: each pass
aligns every not-yet-aligned reconstruction that shares images with one already aligned, and
passes repeat until no reconstruction can be added. A reconstruction that connects to the
reference only through others is aligned through whichever aligned neighbours it has at that
moment, not through a shortest path.

A reconstruction is aligned to all of its aligned neighbours at once. Every aligned neighbour
is already in the reference frame, so correspondences with any of them relate the
reconstruction to that frame. Each neighbour's image pairs index that neighbour's own images, so the
correspondences are found with each neighbour separately: with `--method points`, the tracks of
the reconstruction and of that neighbour cross-triangulated through the images they share; with
`--method cameras`, the camera poses of those images against that neighbour's poses. The
correspondences from all the neighbours are then fitted together in one estimate (for points,
one robust weighted fit over the union). A neighbour that yields no point correspondence adds
none, and the alignment fails when all the neighbours together yield too few. The output lists
each neighbour's count of point correspondences, with the reason beside a count of zero, and
what each side's tracks gave.

## Output

With `--method points`, each alignment prints, per aligned neighbour, its correspondence count
and, for each side, how many of its tracks seen in two or more shared images were kept and how
many seen in one shared image were placed; then the total, the inliers with their share, and
two residuals over the inliers: the **weighted RMS**, in the reference's units, with each
residual counted as much as the fit counts it, so that a loosely triangulated far background
does not dominate it, and the **normalised RMS**, each residual in units of the spread one
pixel of noise per ray gives it, about 1 or less for two reconstructions that agree up to a
similarity ([reconstruction-alignment.md](../../core/analysis/reconstruction-alignment.md#aligning-two-reconstructions-reconstructionsrs)).
A point fit can succeed with **warnings**, each printed in yellow as a
`WARNING:` line: the tracks triangulated through the other reconstruction's cameras miss their
rays by more than 5 times what each reconstruction's own tracks do; fewer than 90 % of the
tracks triangulated in front of the other's cameras; or fewer than 85 % of the correspondences
fit the transform. Each says the two reconstructions may differ by more than a similarity,
as a solve with a wrongly placed part does, or one whose poses have not converged, so the
transform may describe only part of the input. A warning does not stop the alignment
([reconstruction-alignment.md](../../core/analysis/reconstruction-alignment.md#warnings-on-a-point-fit)).

Under "Analyzing connectivity", after each input's line of neighbours and the
number of images it shares with each, one line per two inputs that pair an
image says how their images were paired, for example `reference.sfmr and
part_a.sfmr: images paired: 15 by file hash, 2 by name, 2 of them different
files`. When some images paired by name are known to be different files, a
second line lists the first three of their names and how many more there are
(`Paired by name, different files: frame_000001.jpg, frame_000002.jpg,
frame_000003.jpg and 14 more`). This is information only: those images are
paired.

The reference and every aligned reconstruction are written into `--output-dir` under their
**input basename** (the reference is copied verbatim; each aligned result is saved alongside it).
The command replaces no file. Before it reads an input, it stops with an error and writes
nothing when:

- **Two inputs have one name.** Same-named files from different directories, the same file passed
  twice, or names that differ only in letter case, which are one file on Windows and usually on
  macOS. The error names both inputs; give them distinct file names.
- **An output exists.** The output directory holds an entry of one of the names to be written: the
  output of an earlier run, one that ended with [failed alignments](#failed-alignments-and-the-exit-code)
  included, an unrelated file, or an input that is itself in the output directory. The error lists
  every such name and marks the inputs. Give another directory, or delete an earlier output that
  is no longer needed. Other files in the output directory do not matter and are kept.

The check is `require_files_absent` in
[`_output_directory.py`](../../../src/sfmtool/_output_directory.py).

## Failed Alignments and the Exit Code

An input can fail to align because the alignment refuses its data (no point correspondence,
correspondences on one line, no camera match above `--confidence`, camera poses that fit a
scale that is not positive), because a
file the alignment reads cannot be read (a missing or damaged `.sift` file), because it shares
no images with the reference or any other input, or because it shares images only with inputs
that could not be aligned. After the summary, the command prints one line per such input to
standard error, naming it and the reason:

```
Could not align part_b.sfmr: it shares no images with the reference or another input
```

The reference and every input that was aligned are still written to `--output-dir`; an input
that failed has no file there. The command then exits with status 1 and the error
`N of M reconstructions could not be aligned.` ("reconstruction" when M is 1), so a script
that runs `sfm align` sees that the output directory does not hold every input it asked for.
It exits with status 0 only when every input was aligned.

Only those failures, which come from the inputs, are reported this way. Any other exception
raised during an alignment is a fault in the code: it is not caught, and the command stops with
its traceback. Memory running out (`MemoryError`), in an alignment or in a read or save of a
file, is neither: the command stops with the error's message and status 1.

## Usage Examples

```bash
# Align two reconstructions to a reference using point correspondences
sfm align reference.sfmr part_a.sfmr part_b.sfmr -o aligned/

# Camera-based alignment
sfm align reference.sfmr other.sfmr -o aligned/ --method cameras --confidence 0.8
```
