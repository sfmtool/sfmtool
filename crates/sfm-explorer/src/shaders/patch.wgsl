// Patch (surfel) shader — textured, world-oriented quads for embedded patches.
//
// Renders each patch-bearing 3D point as a quad expanded in the vertex shader
// from the point position and the patch's u/v half-extent vectors. Bitmaps are
// packed into a 2D texture array atlas (grid of cells per layer), like the
// camera thumbnail atlas. Patches write real hardware depth (correct
// occlusion), the negated view-space depth to the linear depth target (any
// value <= 0 is passed through by the EDL pass, and the depth readback reads
// the magnitude, so Alt+click finds a surfel's depth), and PICK_TAG_POINT |
// point_index so clicking a patch selects its point. A
// selected, hovered or called-out point's surfel draws an outline along its
// quad's edge in the highlight colour, in place of the splat a dot would show,
// and from behind draws that outline alone.
//
// A second pair of entry points, vs_hidden_outline and fs_hidden_outline, draws
// the same outline again after the EDL pass, onto the EDL output, only where the
// scene hides it, at BEHIND_OPACITY: so a highlighted surfel behind other
// geometry still shows where it is. That pipeline tests against the scene's
// depth without writing it and writes no linear depth and no pick id.
//
// A node in the Patches style draws each measured patch surface through a
// third pair, vs_surface and fs_surface, below: a box around the patch, inside
// which the fragment stage marches the view ray through the patch's height
// field. The surfel of a measured patch is then drawn only for its outline.

struct Uniforms {
    view_proj: mat4x4<f32>,
    atlas_cols: u32,
    atlas_rows: u32,
    patches_per_page: u32,
    patch_scale: f32,      // user scale multiplier on the stored half-vecs
    patch_opacity: f32,    // global opacity multiplier
    alpha_cutoff: f32,     // edge cutoff on the alpha of texels that carry colour
    // Global pick indices of the selected and hovered points, 0xFFFFFFFF =
    // none: their surfels are outlined, never culled as back faces, and never
    // dimmed or hidden by the Track Table's filter.
    selected_point_index: u32,
    hovered_point_index: u32,
    camera_pos: vec3<f32>, // world-space camera position (front-face culling)
    pixels_per_point: f32, // physical pixels to a panel point
    // 1 while the HUD's View Direction box is ticked (view_direction_gain).
    view_direction: u32,
}

// The pipeline prepends common.wgsl, which declares ReconUniforms, the
// PICK_TAG_* pick ID tags and INF_DEPTH.

// Width in panel points of a highlighted surfel's outline, a band inside the
// quad's edge: the 2.5-point stroke the bench draws the patch being edited with
// (twice `BENCH_LINE_HALF_WIDTH` in `scene_renderer/gpu_types.rs`).
const OUTLINE_WIDTH_POINTS: f32 = 2.5;

// The outline's width in screen pixels, which `edge_distance_px` is measured
// in.
fn outline_width_px() -> f32 {
    return OUTLINE_WIDTH_POINTS * uniforms.pixels_per_point;
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var patch_texture: texture_2d_array<f32>;
@group(0) @binding(3) var<uniform> recon: ReconUniforms;

// The share of a fragment's bilinear weight that must fall on texels carrying
// colour for the fragment to be drawn. At one half, the edge of a hole in a
// bitmap is drawn along the boundary between its texels and their neighbours.
const PATCH_COVERAGE_TO_DRAW: f32 = 0.5;

// A patch bitmap read at one fragment.
struct PatchTexel {
    // The bilinear blend of the texels that carry colour, divided by
    // `coverage`, in linear light.
    rgb: vec3<f32>,
    // Their alpha, blended and divided the same way.
    alpha: f32,
    // The share of the bilinear weight on texels that carry colour, 0 to 1.
    coverage: f32,
}

// The bitmap in atlas cell `cell` of page `page` at `uv`, in [0, 1] across
// the cell: the bilinear blend of the four texels around `uv`, as a linear
// sampler blends them, but of only those that carry colour. A texel whose
// alpha is 0 carries none, whatever its colour bytes hold, so it adds nothing
// to the blend, and dividing by the weight of the texels that do keeps a hole
// from darkening the texels beside it. Each tap is clamped to the cell, so a
// neighbouring tile in the atlas never enters the blend.
fn patch_texel(page: u32, cell: vec2<u32>, uv: vec2<f32>) -> PatchTexel {
    let side = i32(textureDimensions(patch_texture).x / uniforms.atlas_cols);
    let p = uv * f32(side) - 0.5;
    let first = vec2<i32>(floor(p));
    let f = p - floor(p);
    let origin = vec2<i32>(cell) * side;
    var sum = vec4<f32>(0.0);
    var coverage = 0.0;
    for (var k = 0; k < 4; k++) {
        let tap = vec2<i32>(k & 1, k >> 1u);
        let at = clamp(first + tap, vec2<i32>(0), vec2<i32>(side - 1));
        let value = textureLoad(patch_texture, origin + at, page, 0);
        let wx = select(1.0 - f.x, f.x, tap.x == 1);
        let wy = select(1.0 - f.y, f.y, tap.y == 1);
        let weight = select(0.0, wx * wy, value.a > 0.0);
        sum += value * weight;
        coverage += weight;
    }
    if coverage <= 0.0 {
        return PatchTexel(vec3<f32>(0.0), 0.0, 0.0);
    }
    let mean = sum / coverage;
    return PatchTexel(mean.rgb, mean.a, coverage);
}

// The gain a patch's texels take from its point's view-direction term, for the
// direction from the patch centre to the 3D camera's eye: 2 to the term there,
// held within `bounds`, less the term at the reference observation's direction,
// which the bitmap already holds. `term` is the instance's coefficients along
// the unit u, the unit v and the outward normal, then the term at the reference;
// `centre`, `u` and `v` are the patch's frame in the world. 1 with the box
// clear, and where the bounds leave the term no room, as for the all-zero term
// of a patch that has none.
fn view_direction_gain(
    term: vec4<f32>,
    bounds: vec2<f32>,
    centre: vec3<f32>,
    u: vec3<f32>,
    v: vec3<f32>,
) -> f32 {
    if uniforms.view_direction == 0u || bounds.x >= bounds.y {
        return 1.0;
    }
    let u_axis = normalize(u);
    let v_axis = normalize(v);
    let normal = normalize(cross(u_axis, v_axis));
    let to_eye = uniforms.camera_pos - centre;
    let distance = length(to_eye);
    // An eye at the centre takes the normal as its direction.
    let d = select(normal, to_eye / distance, distance > 0.0);
    let stops = dot(term.xyz, vec3<f32>(dot(d, u_axis), dot(d, v_axis), dot(d, normal)));
    return exp2(clamp(stops, bounds.x, bounds.y) - term.w);
}

// A texel's light times its patch's view-direction gain. A channel the gain
// takes past white is white.
fn lit_texel(rgb: vec3<f32>, gain: f32) -> vec3<f32> {
    return min(rgb * gain, vec3<f32>(1.0));
}

struct VertexInput {
    @location(0) quad_pos: vec2<f32>,     // patch coordinate (s, t) in [-1, 1]
    @location(1) center: vec3<f32>,       // instance: world pos (unit dir when w == 0)
    @location(2) w: f32,                  // instance: 1.0 finite, 0.0 at infinity
    @location(3) u_halfvec: vec3<f32>,    // instance: u axis × half-extent
    @location(4) v_halfvec: vec3<f32>,    // instance: v axis × half-extent
    @location(5) atlas_layer: u32,        // instance: compacted atlas cell index
    @location(6) point_index: u32,        // instance: recon.points index (picking)
    @location(7) alive: u32,              // instance: the point's mask word (common.wgsl)
    // instance: 1 for a measured patch surface the height atlas holds, which
    // a node in the Patches style draws by the march (vs_surface).
    @location(12) measured: u32,
    // instance: the point's view-direction term (view_direction_gain).
    @location(13) view_direction_term: vec4<f32>,
    @location(14) view_direction_bounds: vec2<f32>,
    // 1 for a corner of the Track Table filter's dimmed draw, 0 for the first
    // draw's (common.wgsl).
    @location(15) dimmed_draw: u32,
}

struct VertexOutput {
    // Invariant, so the hidden-outline pipeline places a surfel's fragments at
    // exactly the depth the surfel pipeline wrote for them: its strict depth
    // test then fails wherever the outline is the nearest thing, and passes
    // only where something nearer hides it.
    @builtin(position) @invariant clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) atlas_layer: u32,
    @location(2) @interpolate(flat) point_index: u32,
    // The mask word: a point the eraser brush has painted, or one under its
    // circle, draws its surfel in the brush's red as its splat does; a
    // called-out one (MASK_HIGHLIGHTED) is outlined in the hover's cyan.
    @location(3) @interpolate(flat) mark: u32,
    // How far toward the failure colour the camera model proposal's preview
    // has taken this surfel: its blend `s` where its point loses its
    // position, 0 otherwise.
    @location(4) @interpolate(flat) failure: f32,
    // 1, or DIM_ALPHA for a surfel whose point the Track Table's filter dims.
    @location(5) @interpolate(flat) alpha: f32,
    // 1 for a surfel seen from behind, which only a highlighted one is drawn
    // as: it draws its outline and none of its texels.
    @location(6) @interpolate(flat) back_facing: u32,
    // The view-space depth of the fragment, positive in front of the camera:
    // the clip-space w of a finite surfel, 0 for one at infinity, which has no
    // finite depth.
    @location(7) view_depth: f32,
    // 1 for a surfel whose patch the march draws: only its outline is drawn
    // here, since the surface is drawn by fs_surface.
    @location(8) @interpolate(flat) marched: u32,
    // What the texels' light is multiplied by (view_direction_gain).
    @location(9) @interpolate(flat) gain: f32,
}

// Whether the instance's point is selected or hovered, which the Track Table's
// filter never dims or hides.
fn is_selected_or_hovered(in: VertexInput) -> bool {
    let global = recon.point_pick_base + in.point_index;
    return global == uniforms.selected_point_index || global == uniforms.hovered_point_index;
}

// Whether the instance's surfel is outlined: its point is selected, hovered or
// called out (MASK_HIGHLIGHTED).
fn is_outlined(in: VertexInput) -> bool {
    return is_selected_or_hovered(in) || (in.alive & MASK_WORD) == MASK_HIGHLIGHTED;
}

// A vertex outside the clip volume: all four corners of a quad placed here
// collapse to it, so the quad drops out.
fn clipped() -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    return out;
}

fn place(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let word = in.alive & MASK_WORD;
    out.mark = word;
    out.failure = 0.0;
    out.alpha = 1.0;
    out.back_facing = 0u;
    out.view_depth = 0.0;
    out.gain = 1.0;
    out.marched = select(0u, 1u, in.measured != 0u && recon.patch_surfaces != 0u);
    // A patch the march draws keeps its surfel only for its outline: the
    // surfel of any other point is not drawn here at all.
    if out.marched != 0u && !is_outlined(in) {
        out.clip_pos = vec4<f32>(0.0, 0.0, -1.0, 1.0);
        return out;
    }
    // A deleted point's surfel collapses to a clipped vertex, the same way a
    // back-facing one does below. So does one that is not this draw's, by the
    // splats' rule (points.wgsl): a surfel the Track Table's filter rejects is
    // drawn only by the dimmed draw, unless its point is selected or hovered.
    let highlighted = is_selected_or_hovered(in);
    if word == MASK_DELETED
        || !in_this_draw(in.alive, in.dimmed_draw != 0u, highlighted, recon.filter_mode) {
        out.clip_pos = vec4<f32>(0.0, 0.0, -1.0, 1.0);
        return out;
    }
    if in.dimmed_draw != 0u {
        out.alpha = DIM_ALPHA;
    }
    // Map patch coordinate to bitmap UV. Columns run with +u: s=-1 -> u=0.
    // Rows run *against* +v: the bitmap was baked with its top scanline toward
    // +v_axis (WarpMap::from_patch steps rows along −v), so t=+1 -> v=0 and
    // t=-1 -> v=1. Hence the y flip (1 - t)/2.
    out.uv = vec2<f32>((in.quad_pos.x + 1.0) * 0.5, (1.0 - in.quad_pos.y) * 0.5);
    out.atlas_layer = in.atlas_layer;
    // Global pick index: this node's base plus the instance's local point index.
    out.point_index = recon.point_pick_base + in.point_index;

    // Move the surfel into the shared world space. The centre transforms with
    // the instance's own w (a point at infinity is a direction, so translation
    // drops out); the half-vecs are directions and always take w = 0.
    let centre = (recon.model * vec4<f32>(in.center, in.w)).xyz;
    let u_halfvec = (recon.model * vec4<f32>(in.u_halfvec, 0.0)).xyz;
    let v_halfvec = (recon.model * vec4<f32>(in.v_halfvec, 0.0)).xyz;

    // Front-face only: cull a patch whose outward normal (u × v) points away
    // from the camera. cross(u_halfvec, v_halfvec) is a positive multiple of
    // the outward normal, so its sign is all we need — no normalize. (The frame
    // is right-handed: outward normal u × v; the raster reverses v, not the
    // normal — see OrientedPatch.) A point at infinity (w == 0) has a normal
    // that faces every observer, so it is never culled and never back-facing.
    // Collapse all 4 corners to a clipped vertex so the quad drops out, except
    // for the surfel of a selected, hovered or called-out point: that one is
    // marked back-facing instead, and the fragment stage draws its outline
    // alone, so the point still shows where it is from behind.
    if in.w != 0.0 {
        let outward = cross(u_halfvec, v_halfvec);
        if dot(outward, uniforms.camera_pos - centre) <= 0.0 {
            if !is_outlined(in) {
                out.clip_pos = vec4<f32>(0.0, 0.0, -1.0, 1.0);
                return out;
            }
            out.back_facing = 1u;
        }
    }

    // Corner in the patch plane: center ± u_halfvec ± v_halfvec (scaled).
    let corner = centre
        + uniforms.patch_scale * (in.quad_pos.x * u_halfvec + in.quad_pos.y * v_halfvec);

    if in.w == 0.0 {
        // Point at infinity: the corner is a direction. Transform with w = 0
        // so the camera translation drops out — no parallax — then pin depth
        // just in front of the far plane, exactly like infinity point splats.
        let clip_c = uniforms.view_proj * vec4<f32>(corner, 0.0);
        if recon.show_infinity == 0.0 || clip_c.w <= 0.0 {
            // Hidden by the "points at infinity" toggle, as the point's splat
            // is (points.wgsl), or pointing behind the camera: emit a clipped
            // vertex either way, so the surfel neither draws nor picks.
            out.clip_pos = vec4<f32>(0.0, 0.0, -1.0, 1.0);
            return out;
        }
        let ndc = clip_c.xyz / clip_c.w;
        out.clip_pos = vec4<f32>(ndc.xy * clip_c.w, INF_DEPTH * clip_c.w, clip_c.w);
        return out;
    }

    // Finite point: plain projective transform of the world-space corner. The
    // projection's w row is (0, 0, -1, 0), so clip w is the view-space depth.
    out.clip_pos = uniforms.view_proj * vec4<f32>(corner, 1.0);
    out.view_depth = out.clip_pos.w;
    out.gain = view_direction_gain(
        in.view_direction_term,
        in.view_direction_bounds,
        centre,
        u_halfvec,
        v_halfvec,
    );
    return out;
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    return place(in);
}

// A patch frame as the camera model proposal's preview places it.
struct PreviewFrame {
    center: vec3<f32>,
    u_halfvec: vec3<f32>,
    v_halfvec: vec3<f32>,
}

// Where the preview puts a frame: moved toward its target centre by the blend
// with its half-vectors scaled to match where its row moves, and left where it
// stands otherwise. Shared by the surfels and the patch surfaces.
fn preview_frame(
    center: vec3<f32>,
    w: f32,
    u_halfvec: vec3<f32>,
    v_halfvec: vec3<f32>,
    preview: vec4<f32>,
    size_factor: f32,
) -> PreviewFrame {
    var frame = PreviewFrame(center, u_halfvec, v_halfvec);
    if preview.w == PREVIEW_MOVES {
        // At s = 1 exactly the target, as in points.wgsl.
        let blended = select(
            mix(center, preview.xyz, recon.preview_s),
            preview.xyz,
            recon.preview_s >= 1.0,
        );
        if w == 0.0 {
            frame.center = select(
                preview.xyz,
                normalize(blended),
                length(blended) > 1e-6 && recon.preview_s < 1.0,
            );
        } else {
            frame.center = blended;
        }
        let scale = select(
            mix(1.0, size_factor, recon.preview_s),
            size_factor,
            recon.preview_s >= 1.0,
        );
        frame.u_halfvec = u_halfvec * scale;
        frame.v_halfvec = v_halfvec * scale;
    }
    return frame;
}

// The node a camera model proposal's preview is on: each surfel moves with its
// point, keeping its orientation, and its half-vectors are scaled by
// `mix(1, size_factor, s)`, so it keeps its angular size and ends at the size
// Apply writes. A surfel whose point loses its position stands where it is and
// takes the failure colour with it.
fn place_preview(in: VertexInput, preview: vec4<f32>, size_factor: f32) -> VertexOutput {
    var moved = in;
    let frame = preview_frame(in.center, in.w, in.u_halfvec, in.v_halfvec, preview, size_factor);
    moved.center = frame.center;
    moved.u_halfvec = frame.u_halfvec;
    moved.v_halfvec = frame.v_halfvec;
    var out = place(moved);
    if preview.w == PREVIEW_LOSES {
        out.failure = recon.preview_s;
    }
    return out;
}

@vertex
fn vs_preview(
    in: VertexInput,
    @location(8) preview: vec4<f32>,
    @location(9) size_factor: f32,
) -> VertexOutput {
    return place_preview(in, preview, size_factor);
}

// The hidden-outline pipeline's vertex stages: the surfel pipeline's own
// placement, for the outlined surfels alone, so each is drawn where and as
// the surfel pipeline drew it (moved by the preview, culled, filtered or
// deleted alike). Every other surfel collapses to a clipped vertex.
@vertex
fn vs_hidden_outline(in: VertexInput) -> VertexOutput {
    if !is_outlined(in) {
        return clipped();
    }
    return place(in);
}

@vertex
fn vs_hidden_outline_preview(
    in: VertexInput,
    @location(8) preview: vec4<f32>,
    @location(9) size_factor: f32,
) -> VertexOutput {
    if !is_outlined(in) {
        return clipped();
    }
    return place_preview(in, preview, size_factor);
}

struct FragOutput {
    @location(0) color: vec4<f32>,
    @location(1) linear_depth: f32,
    @location(2) pick_id: u32,
}

// How far a fragment is from the quad's nearest edge, in screen pixels: each
// patch coordinate over the length of its screen-space gradient, so the
// outline keeps its width in pixels at any distance and also where the quad is
// foreshortened. Derivatives are defined only in uniform control flow, so both
// fragment stages call this first, before any discard or branch.
fn edge_distance_px(uv: vec2<f32>) -> f32 {
    let du = length(vec2<f32>(dpdx(uv.x), dpdy(uv.x)));
    let dv = length(vec2<f32>(dpdx(uv.y), dpdy(uv.y)));
    return min(min(uv.x, 1.0 - uv.x) / du, min(uv.y, 1.0 - uv.y) / dv);
}

// The colour of a highlighted surfel's outline: the splat's precedence, the
// eraser brush's reds first, then the selection's yellow over the hover's cyan,
// which a call-out takes too.
fn outline_color(mark: u32, selected: bool) -> vec3<f32> {
    if mark == MASK_PAINTED {
        return BRUSH_PAINTED_COLOR;
    } else if mark == MASK_UNDER_BRUSH {
        return BRUSH_UNDER_COLOR;
    }
    return select(HOVERED_COLOR, SELECTED_COLOR, selected);
}

@fragment
fn fs_main(in: VertexOutput) -> FragOutput {
    let edge_px = edge_distance_px(in.uv);

    // The atlas page and cell from the instance's slot.
    let page = in.atlas_layer / uniforms.patches_per_page;
    let idx_in_page = in.atlas_layer % uniforms.patches_per_page;
    let col = idx_in_page % uniforms.atlas_cols;
    let row = idx_in_page / uniforms.atlas_cols;
    let texel = patch_texel(page, vec2<u32>(col, row), in.uv);

    // A selected, hovered or called-out surfel draws a band along its quad's
    // edge in the highlight colour.
    let selected = in.point_index == uniforms.selected_point_index;
    let hovered = in.point_index == uniforms.hovered_point_index || in.mark == MASK_HIGHLIGHTED;
    let outline = (selected || hovered) && edge_px < outline_width_px();

    // A fragment mostly over texels that carry no colour is not drawn, at any
    // edge cutoff, so what is behind a hole shows through it. The alpha of the
    // texels that do carry colour is per-pixel cross-view confidence, not
    // opacity; the edge cutoff treats it as coverage, so ragged edges and
    // unfilled corners drop out and the quad reads as a fitted surfel, not a
    // hard rectangle. The outline is exempt from both, so it traces the whole
    // square. A surfel seen from behind, which only a highlighted one is drawn
    // as, keeps its outline and none of its texels.
    // The surfel of a patch the march draws keeps its outline alone, as a
    // back-facing one does.
    let drawn = texel.coverage >= PATCH_COVERAGE_TO_DRAW && texel.alpha >= uniforms.alpha_cutoff;
    if !outline && (!drawn || in.back_facing != 0u || in.marched != 0u) {
        discard;
    }

    var out: FragOutput;
    // Tint the surfel's texel before the opacity multiply — the tint is a
    // color, `patch_opacity` a translucency, and mixing in the wrong order
    // would make a tinted patch's strength depend on how transparent it is.
    var rgb = mix(lit_texel(texel.rgb, in.gain), recon.tint_color.rgb, recon.tint_color.a);
    rgb = mix(rgb, FAILURE_COLOR, in.failure);
    // The eraser brush's reds replace the texel outright, as on a splat, and
    // come before the highlight there too, outline included.
    if outline {
        rgb = outline_color(in.mark, selected);
    } else if in.mark == MASK_PAINTED {
        rgb = BRUSH_PAINTED_COLOR;
    } else if in.mark == MASK_UNDER_BRUSH {
        rgb = BRUSH_UNDER_COLOR;
    }
    // Premultiplied alpha: hard coverage from the discard above; the global
    // patch_opacity uniform is the translucency source, and the filter's dim
    // alpha on top of it. The outline is drawn opaque, so it reads over any
    // patch opacity.
    let opacity = select(uniforms.patch_opacity * in.alpha, 1.0, outline);
    out.color = vec4<f32>(rgb * opacity, opacity);
    // Negated, so the EDL pass passes the textured surface through without edge
    // darkening (it shades only depth > 0), while the depth readback, which
    // reads the magnitude, still finds the surfel's depth for Alt+click.
    out.linear_depth = -in.view_depth;
    // A non-interactive node reads as background rather than passing the pick
    // through to whatever it occludes.
    out.pick_id = select(PICK_TAG_POINT | in.point_index, PICK_TAG_NONE, recon.pickable == 0u);
    return out;
}

// The hidden part of a highlighted surfel's outline, drawn after the EDL pass
// onto its output. The pipeline's depth test, `Less` against the scene's
// reversed-Z depth with no write, passes only where something nearer than the
// outline was drawn, so the part fs_main drew in full is not drawn again. The
// band is the one fs_main draws, in its colours, at BEHIND_OPACITY in place of
// opaque, in straight alpha, which composites as the bench figure's
// premultiplied pieces do through the scene. It
// writes the colour alone: no linear depth, which would change the EDL pass's
// shading, and no pick id, which would change what a click picks.
@fragment
fn fs_hidden_outline(in: VertexOutput) -> @location(0) vec4<f32> {
    if edge_distance_px(in.uv) >= outline_width_px() {
        discard;
    }
    let selected = in.point_index == uniforms.selected_point_index;
    return vec4<f32>(outline_color(in.mark, selected), BEHIND_OPACITY);
}

// ── Measured patch surfaces ─────────────────────────────────────────────────
//
// A node in the Patches style draws each measured patch surface as that
// surface. vs_surface rasterizes a box around the patch: its square, extruded
// along the normal over the heights the march can hit. fs_surface marches the
// view ray through the patch's height field inside it, in patch coordinates
// (s, t, h): s and t from -1 to 1 across the square, h in half-extents along
// the normal. A fragment whose ray misses is discarded; one that hits writes
// the hit's colour from the bitmap, its depth and its point's pick id. See
// specs/gui/patch-rendering.md § "Measured patch surfaces".
//
// The surface is the format's default reading of the field
// (specs/formats/sfmr-file-format.md § "Between texel centres"): bilinear in
// (s, t) between the texel centres, an excluded corner's weight dropped and the
// rest renormalised, clamped to the outermost centres over the half texel
// between them and the square's edge, and on the surface only where the texel
// nearest the point is included. The height atlas stores a texel whose bitmap
// colour has alpha 0 as excluded, so the ray passes through it as it passes
// through an excluded texel.

@group(0) @binding(2) var height_atlas: texture_2d_array<i32>;

// The code of an excluded texel.
const EXCLUDED_CODE: i32 = -128;

// The vertices of one box: six faces of two triangles (BOX_VERTICES in
// scene_renderer/gpu_types.rs).
const BOX_VERTICES: u32 = 36u;

// Half the thinnest box, in half-extents: a measured patch whose included
// texels all share one height is a plane, and its box is given this much on
// each side so the ray has a segment to find it in.
const BOX_PADDING: f32 = 1e-3;

// Within this many near distances of a patch's box the camera counts as inside
// it, and the box is replaced by a quad just past the near plane: a box face
// that close could cross the near plane and lose the fragments behind the cut.
const INSIDE_MARGIN_NEARS: f32 = 4.0;

// How far past the near plane that quad stands, as a multiple of the near
// distance, and its half-size in the same unit, enough to fill any view.
const INSIDE_QUAD_DEPTH: f32 = 1.001;
const INSIDE_QUAD_HALF_SIZE: f32 = 16.0;

// Bisection steps on a monotone stretch of the march's cubic: the root to
// 2^-20 of the stretch, a cell or less.
const ROOT_BISECTIONS: i32 = 20;

struct SurfaceInput {
    // The box corner buffer (BOX_CORNERS in scene_renderer/gpu_types.rs): the
    // vertex's index within its box, and whether it is of the Track Table
    // filter's dimmed draw. Vertex data rather than vertex_index, as for the
    // surfels (common.wgsl, in_this_draw).
    @location(0) box_vertex: u32,
    @location(15) dimmed_draw: u32,
    @location(1) center: vec3<f32>,
    @location(2) w: f32,
    @location(3) u_halfvec: vec3<f32>,
    @location(4) v_halfvec: vec3<f32>,
    @location(5) atlas_layer: u32,
    @location(6) point_index: u32,
    @location(7) alive: u32,
    @location(10) height_min: f32,
    @location(11) height_max: f32,
    @location(12) measured: u32,
    @location(13) view_direction_term: vec4<f32>,
    @location(14) view_direction_bounds: vec2<f32>,
}

struct SurfaceOutput {
    @builtin(position) clip_pos: vec4<f32>,
    // The rasterized point in patch coordinates and in clip space. Both are
    // affine in world position, so perspective-correct interpolation gives
    // each fragment its own exactly.
    @location(0) p_frag: vec3<f32>,
    @location(1) clip_frag: vec4<f32>,
    // The camera in patch coordinates and in clip space, the same at every
    // vertex of the box.
    @location(2) @interpolate(flat) p_cam: vec3<f32>,
    @location(3) @interpolate(flat) clip_cam: vec4<f32>,
    // The box's extent along the normal, padding included.
    @location(4) @interpolate(flat) h_range: vec2<f32>,
    @location(5) @interpolate(flat) atlas_layer: u32,
    @location(6) @interpolate(flat) point_index: u32,
    @location(7) @interpolate(flat) mark: u32,
    @location(8) @interpolate(flat) failure: f32,
    @location(9) @interpolate(flat) alpha: f32,
    @location(10) @interpolate(flat) gain: f32,
}

fn surface_clipped() -> SurfaceOutput {
    var out: SurfaceOutput;
    out.clip_pos = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    return out;
}

// One vertex of a patch's box, for the frame `center`, `u_halfvec`,
// `v_halfvec`. A face of the box is drawn when the camera is outside the box
// on its side, so the faces drawn cover the box's silhouette once and each of
// their fragments is where its ray enters the box. With the camera inside the
// box, or within INSIDE_MARGIN_NEARS near distances of it, face 0 is instead a
// quad just past the near plane facing the camera and the others are not
// drawn, so every ray from the camera is rasterized once there and starts its
// march at the quad.
fn place_surface(
    in: SurfaceInput,
    center: vec3<f32>,
    u_in: vec3<f32>,
    v_in: vec3<f32>,
) -> SurfaceOutput {
    let word = in.alive & MASK_WORD;
    let global = recon.point_pick_base + in.point_index;
    let highlighted = global == uniforms.selected_point_index
        || global == uniforms.hovered_point_index;
    let dimmed_draw = in.dimmed_draw != 0u;
    if in.measured == 0u || recon.patch_surfaces == 0u || in.w == 0.0
        || word == MASK_DELETED
        || !in_this_draw(in.alive, dimmed_draw, highlighted, recon.filter_mode) {
        return surface_clipped();
    }
    let centre = (recon.model * vec4<f32>(center, 1.0)).xyz;
    let u = uniforms.patch_scale * (recon.model * vec4<f32>(u_in, 0.0)).xyz;
    let v = uniforms.patch_scale * (recon.model * vec4<f32>(v_in, 0.0)).xyz;
    let uxv = cross(u, v);
    let area = length(uxv);
    if area <= 0.0 {
        return surface_clipped();
    }
    // One unit of h: the normal at the half-extent sqrt(|u x v|).
    let n = uxv / area * sqrt(area);
    // Patch coordinates of a world point: the rows of the inverse of [u v n].
    let inv_det = 1.0 / dot(u, cross(v, n));
    let row_s = cross(v, n) * inv_det;
    let row_t = cross(n, u) * inv_det;
    let row_h = uxv * inv_det;
    let q = uniforms.camera_pos - centre;
    let p_cam = vec3<f32>(dot(q, row_s), dot(q, row_t), dot(q, row_h));
    // A camera below the lowest height is not a reason to skip the box: a ray
    // from there can pass up through the underside, which the march does not
    // draw, and then meet a part that rises more steeply than the ray, from
    // above. That part faces the camera, so the box is drawn from every side.
    let lo = vec3<f32>(-1.0, -1.0, in.height_min - BOX_PADDING);
    let hi = vec3<f32>(1.0, 1.0, in.height_max + BOX_PADDING);

    let index = in.box_vertex % BOX_VERTICES;
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let k = corners[index % 6u];
    let face = index / 6u;
    let clip_cam = uniforms.view_proj * vec4<f32>(uniforms.camera_pos, 1.0);
    // The projection takes the camera to (0, 0, near, 0).
    let near = clip_cam.z;
    let margin = INSIDE_MARGIN_NEARS * near / vec3<f32>(length(u), length(v), length(n));
    let inside = all(p_cam >= lo - margin) && all(p_cam <= hi + margin);

    var world: vec3<f32>;
    if inside {
        if face != 0u {
            return surface_clipped();
        }
        // The view's axes, read off view_proj: its w row is the forward
        // depth, and its x and y rows run along the camera's right and up.
        let vp = uniforms.view_proj;
        let forward = normalize(vec3<f32>(vp[0][3], vp[1][3], vp[2][3]));
        let right = normalize(vec3<f32>(vp[0][0], vp[1][0], vp[2][0]));
        let up = normalize(vec3<f32>(vp[0][1], vp[1][1], vp[2][1]));
        let reach = INSIDE_QUAD_DEPTH * near;
        let spread = INSIDE_QUAD_HALF_SIZE * reach * (2.0 * k - 1.0);
        world = uniforms.camera_pos + forward * reach + right * spread.x + up * spread.y;
    } else {
        let a = face / 2u;
        let side = face % 2u;
        let beyond = select(p_cam[a] < lo[a], p_cam[a] > hi[a], side == 1u);
        if !beyond {
            return surface_clipped();
        }
        // The face's corner: on its own axis at the face, on the next two at
        // the corner's ends. Chosen component by component with select, since
        // HLSL's FXC cannot write a vector component at a dynamic index.
        let axes = vec3<u32>(0u, 1u, 2u);
        let on_face = select(lo, hi, vec3<bool>(side == 1u));
        let p = select(
            select(mix(lo, hi, vec3<f32>(k.y)), mix(lo, hi, vec3<f32>(k.x)), axes == vec3<u32>((a + 1u) % 3u)),
            on_face,
            axes == vec3<u32>(a),
        );
        world = centre + p.x * u + p.y * v + p.z * n;
    }
    let r = world - centre;

    var out: SurfaceOutput;
    out.clip_pos = uniforms.view_proj * vec4<f32>(world, 1.0);
    out.p_frag = vec3<f32>(dot(r, row_s), dot(r, row_t), dot(r, row_h));
    out.clip_frag = out.clip_pos;
    out.p_cam = p_cam;
    out.clip_cam = clip_cam;
    out.h_range = vec2<f32>(lo.z, hi.z);
    out.atlas_layer = in.atlas_layer;
    out.point_index = global;
    out.mark = word;
    out.failure = 0.0;
    out.alpha = select(1.0, DIM_ALPHA, dimmed_draw);
    out.gain = view_direction_gain(
        in.view_direction_term,
        in.view_direction_bounds,
        centre,
        u,
        v,
    );
    return out;
}

@vertex
fn vs_surface(in: SurfaceInput) -> SurfaceOutput {
    return place_surface(in, in.center, in.u_halfvec, in.v_halfvec);
}

// The node a camera model proposal's preview is on: each box moves with its
// point as its surfel does (preview_frame), and one whose point loses its
// position takes the failure colour.
@vertex
fn vs_surface_preview(
    in: SurfaceInput,
    @location(8) preview: vec4<f32>,
    @location(9) size_factor: f32,
) -> SurfaceOutput {
    let frame = preview_frame(in.center, in.w, in.u_halfvec, in.v_halfvec, preview, size_factor);
    var out = place_surface(in, frame.center, frame.u_halfvec, frame.v_halfvec);
    if preview.w == PREVIEW_LOSES {
        out.failure = recon.preview_s;
    }
    return out;
}

struct SurfaceFragOutput {
    @location(0) color: vec4<f32>,
    @location(1) linear_depth: f32,
    @location(2) pick_id: u32,
    @builtin(frag_depth) depth: f32,
}

// The height a code stands for, in half-extents
// (specs/formats/sfmr-file-format.md § "Codes").
fn height_of_code(code: i32) -> f32 {
    let c = f32(code);
    return c * (32.0 + abs(c)) / 20193.0;
}

// `x` moved off zero by the smallest amount that keeps a division by it
// finite, with its sign.
fn off_zero(x: f32) -> f32 {
    return select(x, select(-1e-30, 1e-30, x >= 0.0), abs(x) < 1e-30);
}

// The product of two linear polynomials a0 + a1 s and b0 + b1 s, as its three
// coefficients.
fn linear_product(a: vec2<f32>, b: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(a.x * b.x, a.x * b.y + a.y * b.x, a.y * b.y);
}

// The cubic c.x + c.y s + c.z s^2 + c.w s^3 at s.
fn cubic_at(c: vec4<f32>, s: f32) -> f32 {
    return c.x + s * (c.y + s * (c.z + s * c.w));
}

// The first s in [a, b] where the cubic `c` rises through zero, negative just
// before and zero or positive after, or -1 where it does not. The stretch is
// cut at the cubic's turning points, so each piece is monotone, and the first
// piece that starts below zero and ends at or above it holds the root, found
// by bisection.
fn first_rise(c: vec4<f32>, a: f32, b: f32) -> f32 {
    // Turning points: roots of 3 c.w s^2 + 2 c.z s + c.y.
    var cuts = vec2<f32>(b, b);
    let qa = 3.0 * c.w;
    let qb = 2.0 * c.z;
    let qc = c.y;
    if abs(qa) > 1e-20 {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc > 0.0 {
            let root = sqrt(disc);
            let qq = -0.5 * (qb + select(-root, root, qb >= 0.0));
            let r1 = qq / qa;
            let r2 = select(b, qc / qq, qq != 0.0);
            cuts = vec2<f32>(min(r1, r2), max(r1, r2));
        }
    } else if abs(qb) > 1e-20 {
        cuts = vec2<f32>(-qc / qb, b);
    }
    var lo = a;
    for (var piece = 0; piece < 3; piece++) {
        var hi = b;
        if piece < 2 {
            hi = clamp(cuts[piece], a, b);
        }
        if hi > lo {
            let g_lo = cubic_at(c, lo);
            let g_hi = cubic_at(c, hi);
            if g_lo < 0.0 && g_hi >= 0.0 {
                var x0 = lo;
                var x1 = hi;
                for (var i = 0; i < ROOT_BISECTIONS; i++) {
                    let mid = 0.5 * (x0 + x1);
                    if cubic_at(c, mid) < 0.0 {
                        x0 = mid;
                    } else {
                        x1 = mid;
                    }
                }
                return x1;
            }
            lo = hi;
        }
    }
    return -1.0;
}

// The first e in [0, b] where the quadratic c.x + c.y e + c.z e^2 rises
// through zero, or -1 where it does not: its roots in closed form (in the
// cancellation-free order), the first in the stretch at which it is rising.
fn first_rise_quadratic(c: vec3<f32>, b: f32) -> f32 {
    if abs(c.z) * b <= 1e-6 * (abs(c.y) + abs(c.x) / max(b, 1e-30)) {
        // Linear: one root, rising when the slope is positive.
        if c.y > 0.0 {
            let root = -c.x / c.y;
            if root >= 0.0 && root <= b {
                return root;
            }
        }
        return -1.0;
    }
    let disc = c.y * c.y - 4.0 * c.z * c.x;
    if disc < 0.0 {
        return -1.0;
    }
    let root = sqrt(disc);
    let qq = -0.5 * (c.y + select(-root, root, c.y >= 0.0));
    let r1 = qq / c.z;
    let r2 = select(-1.0, c.x / qq, qq != 0.0);
    let roots = vec2<f32>(min(r1, r2), max(r1, r2));
    for (var j = 0; j < 2; j++) {
        let e = roots[j];
        if e >= 0.0 && e <= b && 2.0 * c.z * e + c.y > 0.0 {
            return e;
        }
    }
    return -1.0;
}

@fragment
fn fs_surface(in: SurfaceOutput) -> SurfaceFragOutput {
    // The ray is o + sigma d: sigma = 0 at this fragment of the box (or of
    // the quad past the near plane) and -1 at the camera. The march starts at
    // sigma = 0, so a hit is never nearer than the fragment rasterized for it,
    // which is what the early depth test the stage may declare relies on.
    let o = in.p_frag;
    let d_raw = in.p_frag - in.p_cam;
    let d = vec3<f32>(off_zero(d_raw.x), off_zero(d_raw.y), off_zero(d_raw.z));
    let lo = vec3<f32>(-1.0, -1.0, in.h_range.x);
    let hi = vec3<f32>(1.0, 1.0, in.h_range.y);
    let t1 = (lo - o) / d;
    let t2 = (hi - o) / d;
    let t_near = min(t1, t2);
    let t_far = max(t1, t2);
    let s_in = max(max(max(t_near.x, t_near.y), t_near.z), 0.0);
    let s_out = min(min(t_far.x, t_far.y), t_far.z);
    if s_out <= s_in {
        discard;
    }

    let side = i32(textureDimensions(patch_texture).x / uniforms.atlas_cols);
    let r = f32(side);
    let page = in.atlas_layer / uniforms.patches_per_page;
    let idx_in_page = in.atlas_layer % uniforms.patches_per_page;
    let cell_atlas = vec2<u32>(
        idx_in_page % uniforms.atlas_cols,
        idx_in_page / uniforms.atlas_cols,
    );
    let origin = vec2<i32>(cell_atlas) * side;

    // Grid coordinates g: texel (y, x) has its centre at g = (x, y), so
    // gx = (s + 1) R / 2 - 1/2 and gy = (1 - t) R / 2 - 1/2. A cell is the
    // square between four texel centres, cells -1 and R - 1 the outer half
    // texels, where the clamped corners make the surface constant across.
    let g_o = vec2<f32>((o.x + 1.0) * 0.5 * r - 0.5, (1.0 - o.y) * 0.5 * r - 0.5);
    let dg = vec2<f32>(d.x * 0.5 * r, -d.y * 0.5 * r);
    let g_in = g_o + s_in * dg;
    var cell = vec2<i32>(clamp(floor(g_in), vec2<f32>(-1.0), vec2<f32>(r - 1.0)));
    let step = vec2<i32>(select(-1, 1, dg.x > 0.0), select(-1, 1, dg.y > 0.0));
    var s_cur = s_in;
    var s_hit = -1.0;
    // A ray crosses at most 2 (R + 1) cells.
    for (var i = 0; i < 2 * side + 4; i++) {
        // Where the ray leaves this cell: the nearer of its next column and
        // row boundaries, or the box.
        let sx = (f32(cell.x + select(0, 1, dg.x > 0.0)) - g_o.x) / dg.x;
        let sy = (f32(cell.y + select(0, 1, dg.y > 0.0)) - g_o.y) / dg.y;
        let s_exit = min(min(sx, sy), s_out);

        let x0 = clamp(cell.x, 0, side - 1);
        let x1 = clamp(cell.x + 1, 0, side - 1);
        let y0 = clamp(cell.y, 0, side - 1);
        let y1 = clamp(cell.y + 1, 0, side - 1);
        let codes = vec4<i32>(
            textureLoad(height_atlas, origin + vec2<i32>(x0, y0), page, 0).r,
            textureLoad(height_atlas, origin + vec2<i32>(x1, y0), page, 0).r,
            textureLoad(height_atlas, origin + vec2<i32>(x0, y1), page, 0).r,
            textureLoad(height_atlas, origin + vec2<i32>(x1, y1), page, 0).r,
        );
        let included = codes != vec4<i32>(EXCLUDED_CODE);
        if any(included) && s_exit > s_cur {
            let m = select(vec4<f32>(0.0), vec4<f32>(1.0), included);
            let h = m * vec4<f32>(
                height_of_code(codes.x),
                height_of_code(codes.y),
                height_of_code(codes.z),
                height_of_code(codes.w),
            );
            // Along the ray, sigma = s_cur + e for e in [0, span]: the cell's
            // fractions fx, fy and the ray's height are linear in e.
            let span = s_exit - s_cur;
            let f0 = g_o + s_cur * dg - vec2<f32>(cell);
            let z0 = o.z + s_cur * d.z;
            // The four bilinear weights, each quadratic in e: (1 - fx or fx)
            // times (1 - fy or fy).
            let x_lo = vec2<f32>(1.0 - f0.x, -dg.x);
            let x_hi = vec2<f32>(f0.x, dg.x);
            let y_lo = vec2<f32>(1.0 - f0.y, -dg.y);
            let y_hi = vec2<f32>(f0.y, dg.y);
            let w00 = linear_product(x_lo, y_lo);
            let w10 = linear_product(x_hi, y_lo);
            let w01 = linear_product(x_lo, y_hi);
            let w11 = linear_product(x_hi, y_hi);
            // The surface's height is N / W, the included corners' weighted
            // heights over their weights. The ray hits where N - z W = 0,
            // z = z0 + d.z e: a cubic, of the sign of (surface - ray) wherever
            // W > 0, so a rise through zero is the ray passing below the
            // surface, a hit from above.
            let big_n = h.x * w00 + h.y * w10 + h.z * w01 + h.w * w11;
            let big_w = m.x * w00 + m.y * w10 + m.z * w01 + m.w * w11;
            let g = vec4<f32>(
                big_n.x - z0 * big_w.x,
                big_n.y - z0 * big_w.y - d.z * big_w.x,
                big_n.z - z0 * big_w.z - d.z * big_w.y,
                -d.z * big_w.z,
            );
            if all(included) {
                // With all four corners included W = 1 across the cell, and
                // N - z is the quadratic of the plain bilinear surface less
                // the ray, solved in closed form: most cells take this path.
                let e = first_rise_quadratic(
                    vec3<f32>(big_n.x - z0, big_n.y - d.z, big_n.z),
                    span,
                );
                if e >= 0.0 {
                    s_hit = s_cur + e;
                    break;
                }
            } else {
                // Where a corner is excluded the cell splits at fx = 1/2 and
                // fy = 1/2 into the squares of its four texels, and a hit
                // counts only in an included texel's square, where W >= 1/4.
                let cx = clamp((0.5 - f0.x) / dg.x, 0.0, span);
                let cy = clamp((0.5 - f0.y) / dg.y, 0.0, span);
                let cuts = vec2<f32>(min(cx, cy), max(cx, cy));
                var a = 0.0;
                for (var piece = 0; piece < 3; piece++) {
                    var b = span;
                    if piece < 2 {
                        b = cuts[piece];
                    }
                    if b > a {
                        let mid = f0 + 0.5 * (a + b) * dg;
                        let east = mid.x >= 0.5;
                        let south = mid.y >= 0.5;
                        let own = select(
                            select(included.x, included.y, east),
                            select(included.z, included.w, east),
                            south,
                        );
                        if own {
                            let e = first_rise(g, a, b);
                            if e >= 0.0 {
                                s_hit = s_cur + e;
                                break;
                            }
                        }
                        a = b;
                    }
                }
                if s_hit >= 0.0 {
                    break;
                }
            }
        }
        if s_exit >= s_out {
            break;
        }
        if sx <= sy {
            cell.x += step.x;
        } else {
            cell.y += step.y;
        }
        if cell.x < -1 || cell.x > side - 1 || cell.y < -1 || cell.y > side - 1 {
            break;
        }
        s_cur = s_exit;
    }
    if s_hit < 0.0 {
        discard;
    }

    // The hit's colour: the bitmap read as the surfels read it, at the hit's
    // place in the square. The edge cutoff discards it as it discards a
    // surfel's fragment.
    let uv = clamp((g_o + s_hit * dg + 0.5) / r, vec2<f32>(0.0), vec2<f32>(1.0));
    let texel = patch_texel(page, cell_atlas, uv);
    if texel.coverage <= 0.0 || texel.alpha < uniforms.alpha_cutoff {
        discard;
    }
    var rgb = mix(lit_texel(texel.rgb, in.gain), recon.tint_color.rgb, recon.tint_color.a);
    rgb = mix(rgb, FAILURE_COLOR, in.failure);
    if in.mark == MASK_PAINTED {
        rgb = BRUSH_PAINTED_COLOR;
    } else if in.mark == MASK_UNDER_BRUSH {
        rgb = BRUSH_UNDER_COLOR;
    }
    // Clip space is affine in world position, and the camera sits at sigma =
    // -1, so the hit's clip position is the fragment's moved along the ray.
    let clip_hit = in.clip_frag + s_hit * (in.clip_frag - in.clip_cam);
    let opacity = uniforms.patch_opacity * in.alpha;
    var out: SurfaceFragOutput;
    out.color = vec4<f32>(rgb * opacity, opacity);
    // Negated, as a surfel's: no EDL shading, and the depth readback reads
    // the magnitude.
    out.linear_depth = -clip_hit.w;
    out.pick_id = select(PICK_TAG_POINT | in.point_index, PICK_TAG_NONE, recon.pickable == 0u);
    out.depth = clip_hit.z / clip_hit.w;
    return out;
}
