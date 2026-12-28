// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::super::gpu_types::*;
use wgpu::util::DeviceExt;

const SHADER: &str = concat!(
    include_str!("../../shaders/common.wgsl"),
    include_str!("../../shaders/patch.wgsl")
);

/// The declaration of `fs_surface`, the march's fragment stage, in
/// `patch.wgsl`, which [`surface_shader_source`] gives its early depth test.
/// It holds no line break, so it matches whether the file was checked out
/// with LF or CRLF line endings, and WGSL takes a function's attributes in any
/// order, so the declaration may go after `@fragment`, just before `fn`.
const SURFACE_FRAGMENT_ENTRY: &str = "fn fs_surface(";

/// `@early_depth_test(less_equal)`: the march writes the depth of its hit,
/// which is never nearer than the box face the fragment was rasterized on, so
/// under the reversed-Z `Greater` test a fragment whose face already fails
/// fails at its hit too, and the test may run before the shader.
const EARLY_DEPTH_TEST: &str = "@early_depth_test(less_equal)";

/// The patch shader's source with the march's fragment stage declaring
/// [`EARLY_DEPTH_TEST`] when the device can take it
/// (`wgpu::Features::SHADER_EARLY_DEPTH_TEST`, which wgpu offers on Vulkan
/// and GLES alone), and as written otherwise. Without the declaration a
/// fragment stage that writes depth runs for every fragment that reaches it;
/// the picture is the same either way.
pub(in crate::scene_renderer) fn surface_shader_source(early_depth_test: bool) -> String {
    if early_depth_test {
        declare_early_depth_test(SHADER)
    } else {
        SHADER.to_owned()
    }
}

/// `source` with [`EARLY_DEPTH_TEST`] added to the attributes of its one
/// `fs_surface`.
fn declare_early_depth_test(source: &str) -> String {
    debug_assert_eq!(source.matches(SURFACE_FRAGMENT_ENTRY).count(), 1);
    source.replace(
        SURFACE_FRAGMENT_ENTRY,
        &format!("{EARLY_DEPTH_TEST} {SURFACE_FRAGMENT_ENTRY}"),
    )
}

/// Resources created by the patch surfel pipeline.
///
/// No uniform buffer: `PatchUniforms` carries the atlas grid, which is
/// per-recon, so each bundle allocates its own alongside its atlas.
pub(in crate::scene_renderer) struct PatchPipelineResources {
    pub(crate) pipeline: wgpu::RenderPipeline,
    /// The same surfels, moved toward the camera model proposal's targets.
    pub(crate) preview_pipeline: wgpu::RenderPipeline,
    /// The measured patch surfaces of a node in the Patches style: a box per
    /// patch, inside which the fragment stage marches the view ray through the
    /// height atlas.
    pub(crate) surface_pipeline: wgpu::RenderPipeline,
    /// The same, for the node a camera model proposal's preview is on.
    pub(crate) surface_preview_pipeline: wgpu::RenderPipeline,
    /// The patch surface pipelines' slot 0: [`BOX_CORNERS`].
    pub(crate) box_corner_buffer: wgpu::Buffer,
    /// The hidden part of each highlighted surfel's outline, drawn after the
    /// EDL pass onto its output: the surfels of `pipeline`, outlined ones
    /// alone, tested against the scene's depth and writing none.
    pub(crate) hidden_outline_pipeline: wgpu::RenderPipeline,
    /// The same, for the node a camera model proposal's preview is on.
    pub(crate) hidden_outline_preview_pipeline: wgpu::RenderPipeline,
    pub(crate) bind_group_layout: wgpu::BindGroupLayout,
}

pub(in crate::scene_renderer) fn create(device: &wgpu::Device) -> PatchPipelineResources {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("patch shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    // A module of its own for the march, which differs from `shader` only in
    // the early depth test its fragment stage may declare.
    let early_depth_test = device
        .features()
        .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
    let surface_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("patch surface shader"),
        source: wgpu::ShaderSource::Wgsl(surface_shader_source(early_depth_test).into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("patch bind group layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // 2: the height atlas, on the colour atlas's grid, which the
            // march reads with `textureLoad` as the colour is read.
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Sint,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // No sampler: `patch_texel` in patch.wgsl loads the four texels
            // of a bilinear blend itself, to leave out those that carry no
            // colour and to keep to the tile's own cell.
            // 3: this reconstruction's ReconUniforms
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("patch pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        ..Default::default()
    });

    let instance_layouts = [
        // Slot 0: the splat corners (per-vertex), the point pipeline's buffer
        Some(SPLAT_CORNER_LAYOUT),
        // Slot 1: patch instances (per-instance)
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PatchInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 1, // center
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 12,
                    shader_location: 2, // w
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 16,
                    shader_location: 3, // u_halfvec
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 32,
                    shader_location: 4, // v_halfvec
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 44,
                    shader_location: 5, // atlas_layer
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 48,
                    shader_location: 6, // point_index
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 28,
                    shader_location: 10, // height_min
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 52,
                    shader_location: 11, // height_max
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 56,
                    shader_location: 12, // measured
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 64,
                    shader_location: 13, // view_direction_term
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 80,
                    shader_location: 14, // view_direction_bounds
                },
            ],
        }),
        // Slot 2: per-patch liveness (per-instance), the deleted mask's
        // patch half. See `upload::overlay`.
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<u32>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 0,
                shader_location: 7,
            }],
        }),
        // Slot 3, read by the preview variant alone: the camera model
        // proposal's target centre and flag, and the size factor, per slot.
        // See `upload::preview`.
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SurfelPreview>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 8,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 16,
                    shader_location: 9,
                },
            ],
        }),
    ];

    // Each pipeline names its module and topology: the surfels are a triangle
    // strip of the splat corner buffer's quad, the march's boxes a triangle
    // list built from the vertex index.
    let make = |module: &wgpu::ShaderModule,
                topology: wgpu::PrimitiveTopology,
                label: &str,
                entry_point: &str,
                buffers: &[Option<wgpu::VertexBufferLayout>],
                fragment_entry_point: &str,
                targets: &[Option<wgpu::ColorTargetState>],
                depth_stencil: wgpu::DepthStencilState| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(entry_point),
                buffers,
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // double-sided: stored normals can be unreliable
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fragment_entry_point),
                targets,
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    // Patches write their negated view-space depth to @location(1): a
    // textured surface should not take EDL edge-darkening, which shades only
    // depth > 0, and the depth readback reads the magnitude.
    let gbuffer = gbuffer_targets(Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING));
    let pipeline = make(
        &shader,
        wgpu::PrimitiveTopology::TriangleStrip,
        "patch pipeline",
        "vs_main",
        &instance_layouts[..3],
        "fs_main",
        &gbuffer,
        GBUFFER_DEPTH_STATE,
    );
    // The node a camera model proposal's preview is on draws its surfels with
    // this variant, which reads the surfel preview buffer in slot 3.
    let preview_pipeline = make(
        &shader,
        wgpu::PrimitiveTopology::TriangleStrip,
        "patch preview pipeline",
        "vs_preview",
        &instance_layouts,
        "fs_main",
        &gbuffer,
        GBUFFER_DEPTH_STATE,
    );

    // The measured patch surfaces: the box corner buffer in slot 0, and the
    // instance, liveness and (for the preview variant) preview buffers in the
    // slots the surfels use, so one set of buffers serves both.
    let surface_layouts = [
        Some(BOX_CORNER_LAYOUT),
        instance_layouts[1].clone(),
        instance_layouts[2].clone(),
        instance_layouts[3].clone(),
    ];
    let surface_pipeline = make(
        &surface_shader,
        wgpu::PrimitiveTopology::TriangleList,
        "patch surface pipeline",
        "vs_surface",
        &surface_layouts[..3],
        "fs_surface",
        &gbuffer,
        GBUFFER_DEPTH_STATE,
    );
    let surface_preview_pipeline = make(
        &surface_shader,
        wgpu::PrimitiveTopology::TriangleList,
        "patch surface preview pipeline",
        "vs_surface_preview",
        &surface_layouts,
        "fs_surface",
        &gbuffer,
        GBUFFER_DEPTH_STATE,
    );

    // The hidden part of a highlighted surfel's outline, after the EDL pass:
    // the EDL output alone as its target, in straight alpha, which composites
    // as the bench figure's premultiplied pieces do; it writes no linear
    // depth and no pick id; and the scene's depth read-only, tested `Less`,
    // which under reversed-Z passes only where something nearer than the
    // outline was drawn.
    let edl_output = [Some(wgpu::ColorTargetState {
        format: EDL_OUTPUT_FORMAT,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let hidden_outline_pipeline = make(
        &shader,
        wgpu::PrimitiveTopology::TriangleStrip,
        "patch hidden outline pipeline",
        "vs_hidden_outline",
        &instance_layouts[..3],
        "fs_hidden_outline",
        &edl_output,
        HIDDEN_OUTLINE_DEPTH_STATE,
    );
    let hidden_outline_preview_pipeline = make(
        &shader,
        wgpu::PrimitiveTopology::TriangleStrip,
        "patch hidden outline preview pipeline",
        "vs_hidden_outline_preview",
        &instance_layouts,
        "fs_hidden_outline",
        &edl_output,
        HIDDEN_OUTLINE_DEPTH_STATE,
    );

    // The boxes' vertices, twice over: the first draw takes the first box and
    // the Track Table filter's dimmed draw the second.
    let box_corner_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("patch surface box corners"),
        contents: bytemuck::cast_slice(&BOX_CORNERS),
        usage: wgpu::BufferUsages::VERTEX,
    });

    PatchPipelineResources {
        pipeline,
        box_corner_buffer,
        preview_pipeline,
        surface_pipeline,
        surface_preview_pipeline,
        hidden_outline_pipeline,
        hidden_outline_preview_pipeline,
        bind_group_layout,
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod march_tests;

#[cfg(test)]
mod view_direction_tests;
