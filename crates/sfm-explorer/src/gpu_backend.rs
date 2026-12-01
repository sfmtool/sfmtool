// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which graphics backend the viewer draws its window through, and the GPU
//! device it opens on it.
//!
//! On Windows the viewer tries Vulkan first and falls back to DirectX 12.
//! The measured patch surfaces are ray-marched in a fragment stage that writes
//! the depth of its hit, and a stage that writes depth loses early depth
//! rejection unless it declares which way it moves the depth
//! (`@early_depth_test`), which wgpu offers only on Vulkan and GLES
//! (`wgpu::Features::SHADER_EARLY_DEPTH_TEST`). A Windows machine without a
//! Vulkan driver, or whose only Vulkan device is a software one, still opens
//! the window through DirectX 12, and the march's shader is then built without
//! the declaration. macOS has Metal alone, and Linux Vulkan alone. On each
//! backend the viewer asks for the high-performance adapter, so a laptop with
//! both an integrated and a discrete GPU draws on the discrete one. See
//! `specs/gui/architecture.md` § "Platform-Specific Details".

/// The backends to try for the window, in order: the first that gives a
/// surface, a hardware adapter for it and a device is the one used.
pub(crate) fn backend_preference() -> &'static [wgpu::Backends] {
    if cfg!(target_os = "windows") {
        &[wgpu::Backends::VULKAN, wgpu::Backends::DX12]
    } else if cfg!(target_os = "macos") {
        &[wgpu::Backends::METAL]
    } else {
        &[wgpu::Backends::VULKAN]
    }
}

/// The first of `backends` that `open` succeeds on, with the backend it was,
/// or every refusal joined into one message.
///
/// `open` is told whether a later backend remains, so it can refuse a
/// software adapter while a hardware one may still come from the next
/// backend, and take it when nothing else is left.
pub(crate) fn first_that_opens<T>(
    backends: &[wgpu::Backends],
    mut open: impl FnMut(wgpu::Backends, bool) -> Result<T, String>,
) -> Result<(wgpu::Backends, T), String> {
    let mut refusals = Vec::new();
    for (i, &backend) in backends.iter().enumerate() {
        let more = i + 1 < backends.len();
        match open(backend, more) {
            Ok(value) => return Ok((backend, value)),
            Err(why) => {
                if more {
                    log::warn!("{}: {why}; trying the next backend", backend_name(backend));
                }
                refusals.push(format!("{}: {why}", backend_name(backend)));
            }
        }
    }
    Err(refusals.join("; "))
}

/// A backend's name for a message.
fn backend_name(backend: wgpu::Backends) -> &'static str {
    if backend == wgpu::Backends::VULKAN {
        "Vulkan"
    } else if backend == wgpu::Backends::DX12 {
        "DirectX 12"
    } else if backend == wgpu::Backends::METAL {
        "Metal"
    } else {
        "the graphics backend"
    }
}

/// The optional device features the viewer asks for where the adapter has
/// them: the early depth test the patch surface march declares where it can.
pub(crate) fn wanted_features(adapter_features: wgpu::Features) -> wgpu::Features {
    adapter_features & wgpu::Features::SHADER_EARLY_DEPTH_TEST
}

/// The adapter request for a window's surface: the high-performance adapter
/// among those that can present to `compatible_surface`.
///
/// On a laptop with both an integrated and a discrete GPU, Vulkan and
/// DirectX 12 both list the integrated GPU first, and a request with no power
/// preference takes the first adapter listed. `HighPerformance` has wgpu
/// order the adapters compatible with the surface as discrete GPU, integrated
/// GPU, other, virtual GPU, then software, and take the first; the integrated
/// GPU is still used where it is the only hardware adapter.
fn adapter_options<'a, 'w>(
    compatible_surface: Option<&'a wgpu::Surface<'w>>,
) -> wgpu::RequestAdapterOptions<'a, 'w> {
    wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface,
        ..Default::default()
    }
}

/// What the window draws through: its surface, the adapter and device behind
/// it, and the queue.
pub(crate) struct WindowGpu {
    pub(crate) surface: wgpu::Surface<'static>,
    pub(crate) adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
}

/// Open `window`'s surface and a device for it on the first backend of
/// [`backend_preference`] that has one. The error names why each backend
/// refused: no surface, no adapter for it (often a missing driver), a
/// software adapter while another backend remained, or no device.
pub(crate) fn open_window_gpu(
    window: std::sync::Arc<winit::window::Window>,
) -> Result<WindowGpu, String> {
    let (backend, gpu) = first_that_opens(backend_preference(), |backends, more| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("could not create the window's GPU surface: {e}"))?;
        let adapter =
            pollster::block_on(instance.request_adapter(&adapter_options(Some(&surface))))
                .map_err(|e| format!("could not find a GPU adapter for the window: {e}"))?;
        let info = adapter.get_info();
        if more && info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!(
                "its only adapter, {}, is a software one",
                info.name
            ));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wanted_features(adapter.features()),
            ..Default::default()
        }))
        .map_err(|e| format!("could not create the GPU device: {e}"))?;
        Ok(WindowGpu {
            surface,
            adapter,
            device,
            queue,
        })
    })
    .map_err(|why| format!("Could not open the window on a GPU: {why}"))?;
    let info = gpu.adapter.get_info();
    log::info!(
        "Drawing through {} on {} ({:?}); early depth test for the patch surfaces: {}",
        backend_name(backend),
        info.name,
        info.device_type,
        gpu.device
            .features()
            .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST),
    );
    Ok(gpu)
}

#[cfg(test)]
mod tests;
