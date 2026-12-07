// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Scene Graph panel's `Align to ▸ <node>` action: what the viewer adds on
//! top of the shared fit.
//!
//! The fit itself — correspondence gathering, the trimmed least-squares
//! estimate over camera centres, the robust weighted fit over cross-triangulated
//! points, and the counts, RMS and warnings that describe the outcome — lives in
//! [`sfmtool_core::analysis::alignment::reconstructions`], so the GUI and any
//! other caller align two reconstructions exactly the same way. See
//! `specs/gui/scene-graph.md`, "Node Transforms and Alignment", for the
//! behaviour this drives.
//!
//! What stays here is the viewer's own share: the popup's options (re-exported
//! from core, since they *are* the fit's options) and the status-line text the
//! outcome is reported in. Composing the fitted transform into the target's
//! displayed frame is the caller's job (see [`crate::state::AppState::align_node`]).

pub(crate) use sfmtool_core::analysis::alignment::{
    align_reconstructions, AlignFit, AlignOptions, AlignSource,
};

/// `Aligned run_b → run_a: 214/243 cameras, RMS 0.031; images paired: 243 by
/// file hash, 0 by name`. A point fit gives its RMS weighted by precision and
/// its normalised RMS instead: `494/494 points, weighted RMS 0.014,
/// normalised RMS 0.42`. The text after the first semicolon is the pairing's
/// own summary ([`sfmtool_core::analysis::alignment::ImagePairing::summary`]),
/// the same text `sfm align` prints. Each warning of a point fit follows as
/// `; warning: <sentence>`.
pub(crate) fn success_message(source_label: &str, target_label: &str, fit: &AlignFit) -> String {
    let residual = match &fit.points {
        Some(points) => format!(
            "weighted RMS {:.3}, normalised RMS {:.2}",
            fit.rms, points.normalised_rms
        ),
        None => format!("RMS {:.3}", fit.rms),
    };
    let mut message = format!(
        "Aligned {source_label} → {target_label}: {}/{} {}, {residual}; {}",
        fit.inliers,
        fit.correspondences,
        fit.source.noun(),
        fit.images.summary(),
    );
    for warning in fit.points.iter().flat_map(|p| &p.warnings) {
        message.push_str(&format!("; warning: {warning}"));
    }
    message
}

/// `Align run_b → run_a failed: <reason>`. The node's transform is left exactly
/// as it was.
pub(crate) fn failure_message(source_label: &str, target_label: &str, reason: &str) -> String {
    format!("Align {source_label} → {target_label} failed: {reason}")
}

#[cfg(test)]
mod tests;
