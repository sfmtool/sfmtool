// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Helpers for tests that check the JPEG files [`ImageU8::encode`] writes.
//!
//! [`ImageU8::encode`]: super::ImageU8::encode

/// The horizontal and vertical sampling factors of each component in the
/// first baseline frame header (SOF0) of the JPEG `bytes`, in frame order:
/// `[(1, 1); 3]` for 4:4:4 and `[(2, 2), (1, 1), (1, 1)]` for 4:2:0.
///
/// Panics when the bytes hold no SOF0 segment before the first scan.
pub(crate) fn jpeg_component_sampling(bytes: &[u8]) -> Vec<(u8, u8)> {
    assert_eq!(bytes[..2], [0xFF, 0xD8], "not a JPEG");
    let mut at = 2;
    loop {
        assert_eq!(bytes[at], 0xFF, "no marker at byte {at}");
        let marker = bytes[at + 1];
        let length = u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]) as usize;
        let body = &bytes[at + 4..at + 2 + length];
        match marker {
            0xC0 => {
                // Precision, height (2), width (2), components, then 3 bytes
                // a component: id, sampling (h << 4 | v), table.
                let components = body[5] as usize;
                return (0..components)
                    .map(|c| {
                        let sampling = body[6 + 3 * c + 1];
                        (sampling >> 4, sampling & 0x0F)
                    })
                    .collect();
            }
            0xDA => panic!("a scan before any SOF0 frame header"),
            _ => at += 2 + length,
        }
    }
}
