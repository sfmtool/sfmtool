// Declarations shared by the scene shaders.
//
// The pipelines that use these prepend this file to their own shader source
// (`concat!(include_str!("common.wgsl"), include_str!("<shader>.wgsl"))`), so
// each value is written once. Each shader still declares its own
// `var<uniform> recon: ReconUniforms` binding, because the binding index
// differs between pipelines. A test in `scene_renderer/pipelines/tests.rs`
// checks the `PICK_TAG_*` values here against `scene_renderer/picking.rs`, and
// the `MASK_*` values against `scene_renderer/upload/overlay.rs`.

// Per-reconstruction block: which node this draw belongs to. Mirrors
// `ReconUniforms` in `scene_renderer/gpu_types.rs`; every scene shader reads
// the same per-recon buffer through it.
struct ReconUniforms {
    model: mat4x4<f32>,
    point_size: f32,
    point_pick_base: u32,
    image_pick_base: u32,
    pickable: u32,
    // Node tint: rgb is the palette color, a its strength. a == 0 = original.
    tint_color: vec4<f32>,
    // Effective "points at infinity" visibility for this node: the global HUD
    // toggle AND the node's own ∞ mini-toggle. points.wgsl reads it for the
    // splats and patch.wgsl for the surfels of points at infinity.
    show_infinity: f32,
    // The camera model proposal's preview blend on this node: 0 draws the
    // stored positions, 1 the targets. Read only by the `vs_preview` entry
    // points of points.wgsl and patch.wgsl.
    preview_s: f32,
    // How a point whose mask word carries MASK_REJECTED is drawn: FILTER_DIM
    // or FILTER_HIDE. Read only where a word carries the bit.
    filter_mode: u32,
    // 1 when the patch pass draws this node's surfels (its point style is
    // Squares or Patches and the patch opacity is above 0): points.wgsl then leaves out
    // the splat of each point whose mask word carries MASK_HAS_SURFEL.
    points_as_patches: u32,
    // 1 when this node's style is Patches: patch.wgsl draws its measured
    // patch surfaces by the march (fs_surface) and leaves them out of the flat
    // squares. 0 under Squares, which draws every patch as its square.
    patch_surfaces: u32,
}

// Pick ID tags (bits 31..30), matching `PICK_TAG_*` in
// `scene_renderer/picking.rs`.
// Pick ID for "nothing" — what a non-pickable node emits.
const PICK_TAG_NONE: u32 = 0x00000000u;
// Tag for frustum and camera image entities.
const PICK_TAG_FRUSTUM: u32 = 0x40000000u;
// Tag for 3D point entities. A patch and its point are the same entity, so
// patches use this tag too.
const PICK_TAG_POINT: u32 = 0x80000000u;

// Tiny positive NDC depth so geometry at infinity sits just in front of the
// reversed-Z far plane (cleared to 0.0, compared with Greater): it passes the
// depth test against the cleared background but loses to all finite geometry.
const INF_DEPTH: f32 = 1e-6;

// Per-point mask words, matching `MASK_*` in `scene_renderer/upload/overlay.rs`:
// the second instance buffer the point and patch pipelines step with their
// instances carries one per point.
const MASK_DELETED: u32 = 0x00000000u;
const MASK_ALIVE: u32 = 0x00000001u;
const MASK_HIGHLIGHTED: u32 = 0x00000002u;
const MASK_PAINTED: u32 = 0x00000003u;
const MASK_UNDER_BRUSH: u32 = 0x00000004u;

// The bit a live point's mask word carries, over its word, when the Track
// Table's *Filter the 3D view* rejects the point (`MASK_REJECTED` in
// `scene_renderer/upload/overlay.rs`), and the mask that leaves the word
// itself.
const MASK_REJECTED: u32 = 0x00000100u;
const MASK_WORD: u32 = 0x000000FFu;

// The bit a live point's word carries in the *point* buffer when the point has
// a surfel in the node's patch atlas (`MASK_HAS_SURFEL` in
// `scene_renderer/upload/overlay.rs`). The point shader reads it with
// `ReconUniforms::points_as_patches` to leave out the splat the surfel
// replaces.
const MASK_HAS_SURFEL: u32 = 0x00000200u;

// `ReconUniforms::filter_mode`, matching `FILTER_*` in
// `scene_renderer/gpu_types.rs`: a rejected point is dimmed (drawn at
// DIM_ALPHA by the second draw, after the kept points) or hidden (a clipped
// vertex, which draws nothing and answers no pick).
const FILTER_DIM: u32 = 0x00000000u;
const FILTER_HIDE: u32 = 0x00000001u;
// The alpha a dimmed point is drawn at, `DIM_ALPHA` in `filter_3d.rs`.
const DIM_ALPHA: f32 = 0.25;

// Whether a point is drawn by this draw, given its mask word, whether this is
// the dimmed draw and whether the point is the selected or hovered one, which
// the filter never dims or hides. The point and patch passes draw the unit
// quad's corners twice, from the splat corner buffer (`SPLAT_CORNERS` in
// `scene_renderer/gpu_types.rs`), whose corners carry which draw they are of
// at `@location(15)`: the first draw, of every point the filter keeps, and the
// dimmed draw after it, of the dimmed points alone, so a dimmed point is drawn
// over the kept ones and never hides one behind it.
fn in_this_draw(word: u32, dimmed_draw: bool, highlighted: bool, filter_mode: u32) -> bool {
    let rejected = (word & MASK_REJECTED) != 0u && !highlighted;
    if !rejected {
        return !dimmed_draw;
    }
    return dimmed_draw && filter_mode == FILTER_DIM;
}

// Colours. A colour held as u8 is sRGB-encoded; a colour a scene shader
// computes with is linear light, because the scene's colour targets are
// `Rgba8UnormSrgb` and encode what the shader writes. So a packed u8 colour is
// decoded where it is unpacked, in f32 (srgb_to_linear), and a colour constant
// below that names an sRGB colour is written as that colour's linear value.
// See specs/gui/architecture.md § "Colour spaces".

// The linear-light value of sRGB-encoded channels in [0, 1]: the exact
// piecewise sRGB transfer function of IEC 61966-2-1, not a power-law
// approximation, so a decoded byte is encoded back by the target to the same
// byte.
fn srgb_to_linear(encoded: vec3<f32>) -> vec3<f32> {
    let low = encoded / 12.92;
    let high = pow((encoded + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, encoded <= vec3<f32>(0.04045));
}

// A colour packed as four u8, R in the low byte and A in the high one, with
// sRGB-encoded channels and straight alpha: its rgb in linear light, and its
// alpha, which no transfer function applies to.
fn unpack_srgb_rgba(packed: u32) -> vec4<f32> {
    let encoded = unpack4x8unorm(packed);
    return vec4<f32>(srgb_to_linear(encoded.rgb), encoded.a);
}

// The selection's yellow and the hover's cyan, which a called-out point
// (MASK_HIGHLIGHTED) takes too. points.wgsl draws a highlighted splat in one,
// and patch.wgsl a highlighted surfel's outline. Each channel is 0 or 1, the
// same in sRGB and in linear light, so the screen shows them as written.
const SELECTED_COLOR: vec3<f32> = vec3<f32>(1.0, 1.0, 0.0);
const HOVERED_COLOR: vec3<f32> = vec3<f32>(0.0, 1.0, 1.0);

// The opacity a mark is drawn at through the scene geometry that hides it, so
// the part of it behind the scene still shows where it is: the bench figure's
// the moment it passes behind (bench_track.wgsl, which then fades it with
// distance), a measurement's mark or line wherever it is hidden (the same
// shader, with no fade, into a layer egui composites), and a
// highlighted surfel's outline wherever it is hidden (fs_hidden_outline in
// patch.wgsl).
const BEHIND_OPACITY: f32 = 0.45;

// The eraser brush's colours, which replace a point's own outright as the
// selection's yellow and the hover's cyan do. A saturated red for a point the
// stroke being held has painted, and a pale red for one under the circle
// before a press: the same hue, so the preview reads as what a press would do,
// and lighter, so it reads as not done yet. Each is the linear value of the
// sRGB colour its comment names, so the screen shows that colour.
// sRGB (255, 89, 89)
const BRUSH_PAINTED_COLOR: vec3<f32> = vec3<f32>(1.000000, 0.099899, 0.099899);
// sRGB (255, 203, 203)
const BRUSH_UNDER_COLOR: vec3<f32> = vec3<f32>(1.000000, 0.597202, 0.597202);

// The camera model proposal's preview flags, matching `FLAG_*` in
// `camera_model_proposal/preview.rs`: the `w` of a preview buffer row. A row
// the preview does not move, one it moves to its target, and one that stays
// where it stands and takes the failure colour.
const PREVIEW_STILL: f32 = 0.0;
const PREVIEW_MOVES: f32 = 1.0;
const PREVIEW_LOSES: f32 = 2.0;

// The failure colour, `FAILURE_RGB` in `scene.rs` ([235, 30, 30]): a finite
// point the proposed camera's retriangulation turns into a direction is drawn
// in `mix(colour, FAILURE_COLOR, preview_s)`, over its tint. Written as the
// linear value of that sRGB colour, so the screen shows (235, 30, 30), the red
// the proposal banner draws its lines in.
// sRGB (235, 30, 30)
const FAILURE_COLOR: vec3<f32> = vec3<f32>(0.830770, 0.012983, 0.012983);
