// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the version check at each edge of the versions a reader reads.

use super::*;

/// Every version on either side of each edge, with a dropped version, an
/// accepted range and versions beyond `u32`.
#[test]
fn each_edge_of_the_versions_read_is_accepted_or_refused_for_its_reason() {
    let no_longer_read = |version| Err(VersionRefusal::NoLongerRead { version });
    let unsupported = Err(VersionRefusal::Unsupported);
    for (version, expected) in [
        (0, unsupported),
        (1, no_longer_read(1)),
        (15, no_longer_read(15)),
        (16, Ok(())),
        (18, Ok(())),
        (21, Ok(())),
        (22, unsupported),
        (u64::from(u32::MAX), unsupported),
        // Each of these is a refused or an accepted version in its low 32 bits.
        (1 << 32, unsupported),
        ((1 << 32) + 15, unsupported),
        ((1 << 32) + 18, unsupported),
        (u64::MAX, unsupported),
    ] {
        assert_eq!(
            check_read_version::<16, 21>(version),
            expected,
            "version {version}"
        );
    }
}

/// A format that has dropped no version has none it no longer reads, and one
/// whose oldest version read is the current one reads that version alone.
#[test]
fn a_format_that_reads_one_version_or_has_dropped_none_is_checked_alike() {
    let unsupported = Err(VersionRefusal::Unsupported);
    assert_eq!(check_read_version::<1, 1>(0), unsupported);
    assert_eq!(check_read_version::<1, 1>(1), Ok(()));
    assert_eq!(check_read_version::<1, 1>(2), unsupported);

    let dropped = Err(VersionRefusal::NoLongerRead { version: 9 });
    assert_eq!(check_read_version::<10, 10>(9), dropped);
    assert_eq!(check_read_version::<10, 10>(10), Ok(()));
    assert_eq!(check_read_version::<10, 10>(11), unsupported);
}
