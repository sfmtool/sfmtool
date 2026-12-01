// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::{adapter_options, backend_preference, first_that_opens, wanted_features};

const VULKAN: wgpu::Backends = wgpu::Backends::VULKAN;
const DX12: wgpu::Backends = wgpu::Backends::DX12;

/// Windows tries Vulkan before DirectX 12, and every other platform has the
/// one backend it compiles in.
#[test]
fn each_platform_tries_its_backends_in_order() {
    let expected: &[wgpu::Backends] = if cfg!(target_os = "windows") {
        &[VULKAN, DX12]
    } else if cfg!(target_os = "macos") {
        &[wgpu::Backends::METAL]
    } else {
        &[VULKAN]
    };
    assert_eq!(backend_preference(), expected);
}

/// A backend that refuses hands over to the next: with no Vulkan device the
/// window opens on DirectX 12, which is told no backend remains after it.
#[test]
fn a_refused_backend_falls_back_to_the_next() {
    let mut asked = Vec::new();
    let opened = first_that_opens(&[VULKAN, DX12], |backend, more| {
        asked.push((backend, more));
        if backend == VULKAN {
            Err("no Vulkan driver".to_owned())
        } else {
            Ok("device")
        }
    });
    assert_eq!(opened, Ok((DX12, "device")));
    assert_eq!(asked, [(VULKAN, true), (DX12, false)]);
}

/// The first backend that opens is used, and no later one is tried.
#[test]
fn the_first_backend_that_opens_is_used() {
    let mut asked = Vec::new();
    let opened = first_that_opens(&[VULKAN, DX12], |backend, _| {
        asked.push(backend);
        Ok::<_, String>(backend)
    });
    assert_eq!(opened, Ok((VULKAN, VULKAN)));
    assert_eq!(asked, [VULKAN]);
}

/// When every backend refuses, the message names each one and why.
#[test]
fn every_refusal_is_reported_when_none_opens() {
    let opened = first_that_opens(&[VULKAN, DX12], |backend, _| {
        Err::<(), _>(format!("refused {backend:?}"))
    });
    let message = opened.expect_err("nothing opened");
    assert!(message.starts_with("Vulkan: refused"), "{message}");
    assert!(message.contains("; DirectX 12: refused"), "{message}");
}

/// The early depth test is asked for exactly where the adapter has it, and
/// nothing else rides along.
#[test]
fn the_early_depth_test_is_asked_for_where_the_adapter_has_it() {
    let early = wgpu::Features::SHADER_EARLY_DEPTH_TEST;
    let other = wgpu::Features::TIMESTAMP_QUERY;
    assert_eq!(wanted_features(early | other), early);
    assert_eq!(wanted_features(other), wgpu::Features::empty());
}

/// The window asks for the high-performance adapter, so wgpu ranks a discrete
/// GPU ahead of an integrated one, and never forces the software adapter.
#[test]
fn the_window_asks_for_the_high_performance_adapter() {
    let options = adapter_options(None);
    assert_eq!(
        options.power_preference,
        wgpu::PowerPreference::HighPerformance
    );
    assert!(!options.force_fallback_adapter);
}
