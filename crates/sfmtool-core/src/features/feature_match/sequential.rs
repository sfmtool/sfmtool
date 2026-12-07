// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The image pairs sequential matching matches: each frame of a sequence with
//! the frames a few places after it.
//!
//! `sfm match --sequential` builds its pair list here, over the frames in the
//! image name order, rather than call COLMAP's sequential matcher, which
//! orders images by plain name order and so pairs `frame_10000.jpg` beside
//! `frame_1018.jpg`. The pairs are the ones COLMAP's sequential pairing
//! (`SequentialPairingOptions` with rig images expanded) makes from the same
//! frame order. `specs/cli/image-feature/match-command.md` § "Sequential
//! Matching" states the rule.

/// The settings of [`sequential_image_pairs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequentialPairsOptions {
    /// How many later frames each frame is paired with.
    pub overlap: usize,
    /// Pair each frame with the frames `1, 2, 4, …, 2^(overlap-1)` places
    /// after it instead of the `overlap` frames right after it.
    pub quadratic_overlap: bool,
}

/// The image pairs sequential matching matches, over `frames` in sequence
/// order, each frame the indexes of its images (one image for a frame of no
/// rig, one per sensor for a rig frame).
///
/// Every two images of one frame are a pair, and every image of frame `i`
/// pairs with every image of frame `i + k`, for `k` in `1..=overlap`, or in
/// `1, 2, 4, …, 2^(overlap-1)` with `quadratic_overlap`, while `i + k` is a
/// frame. Each pair is `(a, b)` with `a` from the earlier frame, or the
/// earlier image of one frame, in the order frames, then offsets, then images
/// are visited; an image index in two frames, or twice in one, gives the
/// pairs it gives, so the caller keeps frames disjoint.
///
/// # Example
///
/// ```
/// use sfmtool_core::features::feature_match::{sequential_image_pairs, SequentialPairsOptions};
/// let frames = [vec![0], vec![1], vec![2]];
/// let options = SequentialPairsOptions { overlap: 1, quadratic_overlap: false };
/// assert_eq!(sequential_image_pairs(&frames, &options), vec![(0, 1), (1, 2)]);
/// ```
pub fn sequential_image_pairs(
    frames: &[Vec<usize>],
    options: &SequentialPairsOptions,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        for (k, &a) in frame.iter().enumerate() {
            pairs.extend(frame[k + 1..].iter().map(|&b| (a, b)));
        }
        for step in 0..options.overlap {
            let offset = if options.quadratic_overlap {
                match u32::try_from(step).ok().and_then(|s| 1usize.checked_shl(s)) {
                    Some(offset) => offset,
                    None => break,
                }
            } else {
                step + 1
            };
            let Some(later) = i.checked_add(offset).and_then(|j| frames.get(j)) else {
                break;
            };
            for &a in frame {
                pairs.extend(later.iter().map(|&b| (a, b)));
            }
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn singles(n: usize) -> Vec<Vec<usize>> {
        (0..n).map(|i| vec![i]).collect()
    }

    #[test]
    fn linear_overlap_pairs_each_frame_with_the_next_ones() {
        let options = SequentialPairsOptions {
            overlap: 2,
            quadratic_overlap: false,
        };
        assert_eq!(
            sequential_image_pairs(&singles(4), &options),
            vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
        );
    }

    #[test]
    fn quadratic_overlap_pairs_each_frame_with_powers_of_two_ahead() {
        let options = SequentialPairsOptions {
            overlap: 3,
            quadratic_overlap: true,
        };
        assert_eq!(
            sequential_image_pairs(&singles(6), &options),
            vec![
                (0, 1),
                (0, 2),
                (0, 4),
                (1, 2),
                (1, 3),
                (1, 5),
                (2, 3),
                (2, 4),
                (3, 4),
                (3, 5),
                (4, 5),
            ]
        );
        // An overlap past the width of `usize` stops at the last frame
        // rather than overflowing the shift.
        let huge = SequentialPairsOptions {
            overlap: 200,
            quadratic_overlap: true,
        };
        assert_eq!(sequential_image_pairs(&singles(3), &huge).len(), 3);
    }

    #[test]
    fn rig_frames_pair_within_and_across() {
        let frames = [vec![0, 10], vec![1, 11]];
        let options = SequentialPairsOptions {
            overlap: 1,
            quadratic_overlap: false,
        };
        assert_eq!(
            sequential_image_pairs(&frames, &options),
            vec![(0, 10), (0, 1), (0, 11), (10, 1), (10, 11), (1, 11)]
        );
    }

    #[test]
    fn no_frames_or_no_overlap_gives_only_same_frame_pairs() {
        let options = SequentialPairsOptions {
            overlap: 0,
            quadratic_overlap: false,
        };
        assert!(sequential_image_pairs(&[], &options).is_empty());
        assert!(sequential_image_pairs(&singles(3), &options).is_empty());
    }
}
