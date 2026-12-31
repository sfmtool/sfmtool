# The focused item in the 3D viewer

The SfM Explorer's **bench** is where a single 3D point is held and worked on by
hand before it is written into a reconstruction: its observations across the
photographs, and the oriented square of surface those observations are views of.
The 3D viewer draws the track focused on that bench where it stands in
the world, as scene geometry rather than as a symbol floating over the viewport.
What it draws is the square itself, the direction that square faces, and one
mark per photograph saying where that photograph sees the square's centre
against where the geometry puts it. Every one of those marks is also a
handle, so the figure a person is looking at is the figure they take hold of and
there is no second picture of the patch to keep in step with the first.

The Image Detail panel already draws the same track in each photograph that
observes it, with the same marks acting as handles
([`multi-panel-image-browser.md`](multi-panel-image-browser.md) § "The bench
layer"). What the world view is for is the two gestures no sighting can
express. A keypoint fixes the ray a piece of surface lies along; it is silent
about how far down that ray the surface is, and silent about which way the
surface faces. Those two are settled against a camera that sees that ray from
the side, on the normal's own segment and on the arrowhead at the end of it:
here that camera is the viewport's, and Image Detail draws the same two handles
through a photograph's own camera, where an oblique view shows the surface to
align against.

## The layer, and what it is handed

The figure's world geometry and its handles are
[viewer_3d/bench_track.rs](../../crates/sfm-explorer/src/viewer_3d/bench_track.rs);
the GPU pass that draws them is
[scene_renderer/bench_track.rs](../../crates/sfm-explorer/src/scene_renderer/bench_track.rs)
with
[shaders/bench_track.wgsl](../../crates/sfm-explorer/src/shaders/bench_track.wgsl),
drawing its segments out of the overlay ribbon store,
[scene_renderer/overlay_ribbons.rs](../../crates/sfm-explorer/src/scene_renderer/overlay_ribbons.rs)
(§ "The overlay ribbon store");
and what a pointer means against a patch is
[bench/geometry.rs](../../crates/sfm-explorer/src/bench/geometry.rs), which the
Image Detail handles and the wire's patch tools read a pixel through as well.
The edits themselves are the core steps in
[bench/steps.rs](../../crates/sfmtool-core/src/bench/steps.rs), described in
[`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "Placing,
sizing and turning by hand". Nothing in the geometry module holds a window or a
device, and the ray arithmetic carries no egui, so the figure can be asserted
without a device and a pointer reading without a window.

The viewer does not read the bench, for the reason the Image Detail panel does
not: the panel is handed `&mut` into the state further down the same call, so
what it needs is read out beside the selection and passed in. The dock hands the
viewport one value per frame, carrying the node whose bench it is, the focused
item, the node's edited reconstruction at its cursor (for the camera poses the
marks unproject their keypoints through), the node's similarity, the observation
row Track View has selected, and whether a background task holds the node. A
task holding the node does not stop the layer drawing, because what is being
worked on does not stop being worth seeing; it stops every handle taking a
press.

**The layer draws the focused item, and only when it is a track-stage track.** A
cluster-stage item has no shared geometry behind it and draws nothing, as does a
track nothing has given a patch. Items that are not focused draw nothing, which
is what Image Detail does too: the bench holds several and both panels show the
one being worked on. A focused measurement item is drawn by the measurements'
own marks and line, in the same violet, as pieces of this pass drawn before the
figure (§ "Depth against the scene"), and has no handle in this view
([`annotation-view.md`](annotation-view.md) § "Drawing measurements").

**While a handle is held, what is drawn is the preview.** The figure is rebuilt
from the track the release would push, through the same call the release goes
through, so there is one answer rather than a drawn guess beside a pushed
result. Nothing in the figure depends on the camera: the arrowhead's barbs are
squared to the eye by the shader (§ "The overlay ribbon store").

## What is drawn

Write `c` for the patch's centre, `u` and `v` for its unit axes, `h` for its
half-length and `n = u x v` for its outward normal. A patch is square, so one
half-length states the whole of its size.

- **The square** `c +/- h u +/- h v`, drawn as four edges walked in the order
  [`OrientedPatch::boundary`](../../crates/sfmtool-core/src/patch/cloud.rs)
  walks its corners. It is drawn in the `in` colour whatever any observation's
  verdict is: the square is the patch, not anybody's opinion of it. Each edge is
  clipped on its own against the near plane, so a square partly behind the
  viewer draws the edges that are in front of it.
- **The centre dot**, a filled disc lying *in the patch's plane*, of radius
  `h / 8`, built as a fan of 24 triangles about `c`. Being in the plane it
  foreshortens with the square and collapses to a line when the square is seen
  edge-on, which is what says it is part of the patch rather than a billboard
  like a 3D point splat.
- **The normal**, a segment from `c` out to the tip `a = c + 2h n`, one side
  length, ending in an arrowhead of two barbs. Each barb runs from `a` back to
  `a - 0.5h n +/- 0.2h b`, where `b` is the unit vector along `n x (eye - a)`:
  perpendicular to the normal and as square to the viewer as it can be, so the
  head never goes edge-on. The shader works `b` out each frame from the tip,
  the foot `a - 0.5h n` and the barbs' angle, so the figure holds nothing that
  depends on the eye. When the normal points straight at the eye that cross
  product vanishes, and the unit vector square to the normal and to the view's
  vertical stands in, so the head lies across the screen. Image Detail, which
  draws the same arrow through `bench::geometry::arrow` on the CPU, takes the
  patch's own `u` there instead.
- **One mark per observation**, all of them whatever their verdict, each in that
  observation's own verdict colour. An observation already judged *in* is
  exactly the one whose answer is worth having in view. The mark is the reverse
  of Image Detail's offset segment: there the patch's projection is the hollow
  circle and the keypoint the dot, here the patch's centre is the dot and the
  keypoint the circle. The observation's keypoint is a ray from its camera, and
  that ray names a place `q_i`, the centre of the patch slid onto it through
  `OrientedPatch::keypoint_slide_offset`, the same slide every other reading of
  a keypoint against a patch goes through: where the ray meets the plane through
  the centre facing that camera. The mark is the segment `c -> q_i` plus a
  hollow circle at `q_i`, of the same radius `h / 8` and the same 24 segments,
  drawn parallel to the patch. A track with sixteen observations shows sixteen
  segments and sixteen circles. An observation with no keypoint, or one whose
  ray the slide refuses, draws no mark at all and leaves a gap in the list
  rather than a mark that means nothing. A mark draws no square: `q_i` is the
  centre of the square that photograph sees, the patch slid until its centre
  sits there, which Image Detail draws and the tile is cut through.

When exactly one observation is selected ([bench.md](bench.md) § "The
selected observations"), its circle is drawn 1.6 times the others'. That is the one thing the figure says about the selection, and it is
the other half of the click that sets it: a row picked in the panel can be found
out in the world, and a mark picked in the world can be seen to be that row.

Because every mark lies in one plane with the square, the whole figure collapses
to a line from the side, with the normal standing out of it. That is correct,
and it is the view in which the normal's own handle is easiest to use.

**Everything drawn in the patch's plane is lifted `h / 1000` along the outward
normal.** The patch's own bitmap lies in that plane, and the pass reads
in-front-or-behind off the depth buffer, so geometry exactly coplanar with it
flickers between the two. Stating the lift as a fraction of `h` keeps it
independent of the scene's size. The arrow is not lifted, standing out of the
plane already, and a track at infinity is not lifted either.

**Sizes are world sizes.** The dot, the circles and the arrow all scale with the
patch, so the figure looks the same at every distance and is small on screen
when the patch is small. Handles are reached by zooming in, as they are in Image
Detail. The one measurement in panel points is the stroke: half-width 1.25
points, which is the 2.5-point stroke the Image Detail bench layer draws the
same track with, so the two read as one layer.

### A track at infinity

A patch with `w = 0` is a **direction patch**. Its centre is a unit bearing `d`,
its square is tangent to the unit sphere at `d`, and its corners
`d +/- h u +/- h v` are themselves directions with `h` a tangent length. It is
drawn the way the viewer draws any point at infinity
([`point-cloud-rendering.md`](point-cloud-rendering.md) § "Points at Infinity"):
every direction is projected **rotation-only**, the viewer's translation
dropping out with the `w`, so the figure has no parallax and holds its place on
the sky as the viewer moves. Every endpoint the layer emits carries its own `w`,
and that `w` is the projection the shader gives it.

The square, the centre dot and the marks are all built exactly as above with
directions in place of places, an observation's `q_i` being where its ray's
direction meets the tangent plane. A ray pointing away from the bearing names no
such place and draws no mark. **There is no normal**: a direction patch's normal
is its own bearing, fixed by it, so there is nothing to say and nothing to grab,
and neither the segment nor the arrowhead is drawn. A figure whose bearing is
behind the viewer is clipped away entirely.

## Depth against the scene

The figure is drawn **in the scene, by the GPU**, in a pass that runs after the
EDL resolve and after the target indicator, and draws the selected point's track
rays first and the figure over them, so the figure sits on top of everything
else the scene texture holds; only the measurements' layer is painted over it.
It is the thing being worked on. Like the target indicator it *samples* the
shared depth buffer rather than testing against it, which is what lets a
fragment behind the scene still be drawn, dimmed, instead of discarded
([`point-cloud-rendering.md`](point-cloud-rendering.md) § "Depth-Aware
Transparency"). The figure therefore shows how it meets the
geometry around it: where the square cuts through the point cloud or through a
rendered patch, the part in front reads at full strength and the part behind is
drawn through.

| Depth relationship | Drawn |
|---|---|
| In front of the scene, or nothing there | its colour, full opacity |
| Behind the scene | the same hue at `0.45 * exp(-behind / fog_distance)`, floored at `0.15` |

It is the **hardware** depth buffer and not the linear-depth attachment. A
patch, a frustum and an image quad all write zero to the linear attachment, and
a square sunk into the surface a rendered patch draws has to read as behind it.
Under the infinite reversed-Z projection `ndc_z = near / view_depth`, so
dividing the two stored depths back out recovers the gap between them in scene
units; that is what lets the falloff be expressed in the patch's own size:
`fog_distance` is `4h`, two side lengths, taken through the node's similarity
scale. A square sunk a fraction of its size into a surface reads as slightly
veiled, and one well behind it sits at the floor. The floor is what keeps every
handle findable, since a handle that cannot be seen cannot be grabbed.

A direction has no distance behind anything to fade over, so a `w = 0` figure is
drawn at the floor wherever the scene has depth at all and at full strength
against the empty background. Its fragments are pinned at a tiny positive NDC
depth, the same constant `points.wgsl` and `patch.wgsl` pin their own infinity
geometry at, which puts a direction just in front of the reversed-Z far plane
and behind every finite thing.

Two things differ from the target indicator this pass otherwise follows. The
blend is **alpha compositing rather than additive**, and there is no glow: the
three bench violets carry meaning, and additive light over a bright point cloud
washes them all toward white. And the hue does not shift when the figure is
occluded, for the same reason. A verdict's colour stays that verdict's colour,
and only the opacity says the figure is behind something.

The pass borrows the indicator's two pipelines. Every straight piece of the
figure (the square's edges, the normal and its barbs, each mark's segment, and
each chord of each hollow circle) is one **segment** instance of the overlay
ribbon store (§ "The overlay ribbon store"): a ribbon facing the eye, carrying
its two homogeneous endpoints, its own colour, the bench's width in points and
the `FADE` flag, its edges anti-aliased over about one panel point. The hollow
circles lie in the patch's plane and foreshorten with it, so they stay chords
rather than the store's rings, which face the eye. The filled centre disc is a
**triangle list** in that plane, for the same reason. A triangle cannot be
clipped a vertex at a time the way a segment can, so a disc vertex behind the
near plane drops its whole triangle; the disc is an eighth of a half-length
across, so its three corners agree in every view but a grazing one. The
arrowhead's two barbs are each one **barb** instance of the store, which the
shader turns to face the eye. The figure's segments and barbs are written into
the figure's region of the store, and its disc into a vertex buffer of its own:
a disc is three vertices per triangle rather than an instance, drawn by a
pipeline of its own. Both are written only when the figure changes (§ "The
overlay ribbon store").

**The same shader draws the 3D view's measurements**, in the same call
([`annotation-view.md`](annotation-view.md) § "Drawing measurements"). Their
lines are segments, and their marks' rings and dots the store's rings and
discs, built only when what they are drawn from changes
(`viewer_3d::measurements::instances`) and written into their own region of
the store. Each instance carries what differs from the figure's: **its shape
and width**, a measurement's stroke in points where the figure's segments are
`BENCH_LINE_HALF_WIDTH`; **whether its part behind the scene fades**, which the
figure's does, as the table above says, while a measurement's holds at
`BEHIND_OPACITY` however far behind it is, as a highlighted surfel's hidden
outline does ([`patch-rendering.md`](patch-rendering.md)), since a measurement
far behind the cloud has to stay findable and has no size of its own to fade
over; and **the pull toward the eye**, which only a measurement's pieces take.
And they are drawn **into a layer of their own**, with the
same shader and bind group: a `MEASUREMENT_TARGET_FORMAT` (`Rgba8Unorm`)
texture the panel's size, cleared to transparent every frame, which the 3D
view paints over the scene texture, the grid and the axes, where the egui
overlay they replaced was painted. Their pipeline is built on the shader's
`vs_measurement` entry, which draws each piece's colour as the bytes egui
holds it in, premultiplied and sRGB-encoded, with no decoding into linear
light (the exception [architecture.md](architecture.md) § "Colour spaces"
names); the premultiplied blend over a transparent layer leaves those bytes
in it, and egui composites the layer as it composited the overlay, so a translucent colour
(the dimmed others of *Show all measurements*, the halo) shows as egui painted
it, whatever the window surface's format. The layer is not a second view of
the scene texture: a pass through an `Rgba8Unorm` view of the
`Rgba8UnormSrgb` scene texture read the earlier passes' pixels back decoded
to linear light on a real GPU, and darkened every tile a ribbon touched. The
measurements are over the figure, as the overlay was. Each pass has one
colour target and no depth attachment, so it writes no pick ID
and no depth, and a click is decided by the measurements' and the handles'
own hit tests on the CPU and otherwise by the scene under
them.

**The edges the 3D view draws** ([`annotation-view.md`](annotation-view.md)
§ "Edges in the 3D view") are drawn into the same layer in the same way, before the
measurements, from a region of their own (`viewer_3d::edges::instances`): marks
and lines as a measurement's, each arrow a segment and two barbs, and each flagged
side's surface a parallelogram.

### The overlay ribbon store

The track rays, the figure's edges, the edges the 3D view draws and the
measurements' marks and lines are
held in one GPU buffer, the **overlay ribbon store**
([scene_renderer/overlay_ribbons.rs](../../crates/sfm-explorer/src/scene_renderer/overlay_ribbons.rs)),
which the scene renderer owns. Each overlay figure is written by one
**producer**, the code that builds its instances, and each producer has its own
region of the buffer:

```rust
pub(crate) enum ProducerId { TrackRays, BenchFigure, Edges, Measurements } // the region order
pub(crate) enum OverlayTarget { Scene, MeasurementLayer }

impl OverlayRibbons {
    pub(crate) fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue,
        producer: ProducerId, target: OverlayTarget, instances: &[OverlayInstance]);
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, target: OverlayTarget);
    // One region alone, for a pass that draws something else between regions.
    pub(crate) fn draw_producer(&self, pass: &mut wgpu::RenderPass<'_>, producer: ProducerId);
}
```

A region records its producer, the target it is drawn into, and its offset,
count and capacity in instances. An instance is one piece of an overlay figure,
built from nothing that depends on the camera
([scene_renderer/gpu_types.rs](../../crates/sfm-explorer/src/scene_renderer/gpu_types.rs)):

```rust
#[repr(C)]
pub(crate) struct OverlayInstance {
    pub(crate) a: [f32; 4],     // a segment's one end; a barb's tip; a ring's or a disc's centre;
                                // a parallelogram's corner
    pub(crate) b: [f32; 4],     // a segment's other end; a barb's foot; a parallelogram's next corner
    pub(crate) color: u32,      // four bytes, R first: sRGB with straight alpha on the
                                // scene, egui's premultiplied bytes in the measurements' layer
    pub(crate) half_width: f32, // half the stroke's width, in panel points
    pub(crate) radius: f32,     // a ring's or a disc's radius, in panel points; a barb's signed tan angle
    pub(crate) kind: u32,       // SEGMENT, RING, DISC, BARB or PARALLELOGRAM
    pub(crate) flags: u32,      // HOLD or FADE, and PULL_TOWARD_EYE
    pub(crate) inset: [f32; 2], // how far in from a and from b a segment is drawn, in panel points;
                                // for a barb, the shortest shaft on screen it is drawn on, and 0
    pub(crate) side: [f32; 3],  // from a to a parallelogram's corner on its other side
}

// A measurement's ring about its endpoint, which the pass turns to face the eye.
OverlayInstance::ring(centre, color, MARK_RADIUS, LINE_WIDTH / 2.0,
    OverlayInstance::HOLD | OverlayInstance::PULL_TOWARD_EYE)
// One barb of the bench figure's arrowhead, which the pass also turns to face it.
OverlayInstance::barb(tip, foot, BARB_TAN_ANGLE as f32, color,
    BENCH_LINE_HALF_WIDTH, OverlayInstance::FADE)
```

Places are homogeneous world points, `w = 1` for a place and `w = 0` for a
direction, which is drawn at infinity, rotation-only. Everything the camera
decides is the shader's, from the camera block it is handed each frame, so a
producer builds its instances once from what it draws and a camera move writes
nothing:

- **Colours as bytes.** A piece's colour is four bytes packed into one word,
  R in the low byte as a point's is (`pack_rgba8`). On the scene texture they
  are sRGB with straight alpha, which `vs_overlay` decodes into linear light
  and premultiplies; in the measurements' layer they are egui's premultiplied
  bytes, which `vs_measurement` draws as they are. Every entry hands the
  fragment shader a premultiplied colour, so the one premultiplied blend
  serves both targets ([architecture.md](architecture.md) § "Colour spaces").
- **Sizes in points.** Widths and radii are in panel points, turned into pixels
  by the block's `pixels_per_point`, so an instance stays the same across a
  change of the window's scale.
- **Segments** are ribbons facing the eye, clipped at the near plane in
  homogeneous view space before the perspective divide, so an end with `w = 0`
  stays a direction rather than being divided by zero. A segment whose two ends
  are both directions is dropped when either points behind the eye, as the
  figure of a track at infinity is, and only such a segment is drawn as at
  infinity behind the scene: a `FADE` one at the floor opacity rather than
  faded with distance, a `HOLD` one at `BEHIND_OPACITY` as any `HOLD` piece is;
  a segment with one finite end is drawn as a finite one. A direction is
  projected to its vanishing point and its depth pinned at `INF_DEPTH`, the
  depth points and patches at infinity are drawn at, so a segment from a place
  to a direction, a track ray to a point at infinity, runs from the place to
  where its point at infinity is drawn, behind every finite thing at that end.
  Its fragments are neither all finite nor all at infinity, so the track rays
  draw it `HOLD`, which holds every hidden fragment at `BEHIND_OPACITY`,
  rather than `FADE`, which would fade it to the floor toward its end at
  infinity. If its direction points behind the eye, the near-plane clip cuts it
  where it crosses the near plane, and it is drawn from the place to the
  screen's edge. The
  ribbon's width is measured across it in pixels, and the distance across it
  that the anti-aliasing reads is interpolated linearly on the screen rather
  than in perspective, so the middle of a ribbon whose ends lie at different
  depths stays on the line between them.
- **Insets.** A segment can be cut short on screen at either end by its
  `inset` there, in points (`OverlayInstance::inset`), which a measurement's
  line is so that it stops at the outer edge of each end's ring
  ([`annotation-view.md`](annotation-view.md) § "Drawing measurements"). The
  shader moves each cut end, after the near-plane clip and the projection, to
  the place on the segment that projects that many points along it, so the cut
  end keeps the segment's depth there. An end clipped at the near plane is not
  inset, since what it was inset from is behind the eye; a segment no longer on
  screen than its two insets together draws nothing. A cut end is
  anti-aliased over a point as the sides are, while an end that is not cut
  stays square where it is, which is how the figure's segments, never inset,
  meet at its corners.
- **Barbs** are segments whose far end the shader places. A barb's `a` is an
  arrowhead's tip and its `b` the foot, the point of the shaft its far end
  stands beside; its `radius` is the tangent of its angle to the shaft, signed
  by the side it stands on. In view space, where the eye is the origin, the
  shader stands the far end `|tip - foot| * radius` from the foot along the unit
  vector of `(tip - foot) x (eye - tip)`, square to the shaft and as square to
  the line of sight as it can be, and from there draws, clips and covers the
  barb as the segment from the tip to that end. Where that product is shorter
  than `1e-5` of the two lengths it is taken from, the shaft pointing at the
  eye, the side square to the shaft and to the view's vertical stands in (to
  its horizontal, for a shaft along the vertical). A barb with a direction for
  either end draws nothing. The side is the only thing about a barb that
  depends on the eye, so an arrowhead turned this way needs no camera in its
  instances. The kind keeps `radius`, which a segment does not use, rather than
  widening every instance by a field of its own. A barb can be hidden where its
  shaft, from foot to tip, is shorter on screen than a number of points
  (`OverlayInstance::hidden_under`), which an edge's arrowhead is so that it goes
  with its shaft when both are inside the mark's ring.
- **Parallelograms** are filled, and are the one kind with an area in the scene
  and no size in points. Each of the instance's four vertices is one corner,
  `a`, `b`, `a + side` and `b + side`. One with a corner behind the near plane
  draws nothing. Its edge is anti-aliased over a pixel inside it, from the
  derivatives of its own coordinates.
- **Rings and discs** are one instance each. The shader projects the centre and
  expands a square of `radius + half_width` points, plus the anti-aliasing's
  point, aligned to the screen around it; the fragment shader draws the annulus
  or the disc from each fragment's distance to the centre. A centre behind the
  near plane draws nothing.
- **Edges** are anti-aliased over about one panel point: a fragment's coverage
  falls from 1 to 0 over the point centred on the shape's edge (a segment's
  sides and its cut ends), and multiplies its alpha.
- **Behind the scene**, `FADE` fades with depth to the floor, as the figure
  does, and `HOLD` holds at `BEHIND_OPACITY`, as a measurement does
  (§ "Depth against the scene").
- **The pull toward the eye.** A piece flagged `PULL_TOWARD_EYE` is moved toward
  the eye in the vertex shader, along its own line of sight, by the block's
  `pull_fraction`, which the 3D view computes once a frame as the measurements'
  `toward_eye_fraction` ([`annotation-view.md`](annotation-view.md) §
  "Drawing measurements"). A piece moved along its line of sight projects where
  it did, so what the CPU hit test projects is where the piece is drawn.

- **Writing.** Instances that fit the region's capacity are one
  `queue.write_buffer` of that region and nothing else. More instances than
  that double the region's capacity until they fit, starting from 64, and the
  regions are laid out end to end again. Every region that moved is written
  again at its new place, from the copy of its last instances the store keeps
  for that purpose. When the regions no longer fit the buffer, the buffer is
  replaced by one doubled in size until they do, starting from 256 instances,
  and every region is written into it. The buffer and the regions never shrink
  within a session.
- **An empty write** sets the region's count to 0 and writes nothing. The region
  keeps its capacity for the next write.
- **Drawing.** Each target's pass sets its pipeline and the quad corners, binds
  the store's buffer once, and draws each of its regions as
  `draw(0..4, offset..offset + count)`, four corners of a strip per instance
  whatever its kind. The regions lie in the buffer, and are drawn, in a fixed
  order, `ProducerId`'s: the track rays and then the bench figure on the scene
  target, and the edges and then the measurements on the measurements' layer. The scene target's pass draws
  its regions one at a time (`draw_producer`), since the figure's centre disc,
  which is not in the store, is drawn between them: the rays, then the disc,
  then the figure's segments and barbs.
- **Order within a region.** A producer lays out its own instances with every
  parallelogram first, then every halo, then every stroke, then every dot, so
  one item's halo never crosses another's stroke and no parallelogram tints one.

**The producers.** Each producer writes its region when what it draws from
changes, which is what it keys its instances on:

| Producer | Target | Writes |
|---|---|---|
| Track rays | `Scene` | when its key changes: the selected point and the version that holds it (`app::selected_point_source`), whether that point is live and its node visible (`app::track_ray_source`), and the node's display transform |
| Bench figure | `Scene` | when the figure changes: the figure itself is the key (`viewer_3d::bench_track::Figure`), handed to the upload every frame and compared with the figure last written, its centre disc's buffer included |
| Measurements | `MeasurementLayer` | when the 3D view's layer is built again, which is when the layer's key changes: each drawn node's document serial, display transform and tint, the selected measurement and endpoint, the focused item (its node, label, `Arc` and whether its bench takes edits), *Show all measurements*, and the visible nodes (`measurement_marks::MeasurementLayerKey`, held with the layer in a `MeasurementLayerCache`) |
| Edges | `MeasurementLayer` | when the 3D view's edge layer is built again, on a key of the same nodes with the selected edge and vertex, the focused edge item, *Show all edges* and *Edge vertex annotations* (`viewer_3d::edges::EdgeLayerCache`) |

The measurements' key, the edges' and the track rays' cover everything their
instances are built from, so orbiting, zooming and resizing the panel build
nothing and write nothing for any of them ([`annotation-view.md`](annotation-view.md) § "Drawing
measurements"). The bench figure is built every frame, since the handles read
it ([`viewer_3d/mod.rs`](../../crates/sfm-explorer/src/viewer_3d/mod.rs)), from
the focused item, the preview a held handle draws, the node's edited
reconstruction, similarity and the selected observation row; and nothing in it
depends on the camera, the barbs turning in the shader. So it is its own key: a
key of what it is built from would have to name the track, the preview and the
version, where the figure, a few hundred points, says exactly what is drawn. A
camera move, a zoom or a resize leaves it equal, and the upload writes neither
its region nor its centre disc, which is not in the store (§ "Depth against the
scene"); the disc lies in the patch's plane and depends on the camera no more
than the segments do.

**The track rays** are one segment per observation of the selected point, from
the observing camera's centre to the nearest point on its observation ray to the
point, or, for a point at infinity, to the observation direction with `w = 0`
([`architecture.md`](architecture.md) § "Track Ray Visualization",
[upload/track_rays.rs](../../crates/sfm-explorer/src/scene_renderer/upload/track_rays.rs)).
Each is in the rays' orange at alpha 0.6, 0.75 points to either side, `HOLD`
and not pulled toward the eye, so a ray going into the scene is drawn at
`BEHIND_OPACITY` where the scene hides it and at full strength where it is in
front. The 1.5-point stroke, with the point of anti-aliasing, has about the
profile at 100% scale of the glow, 1.5 pixels to either side, that the rays
were drawn with before.
While the camera model proposal's preview moves the selected point, the scene
pass leaves the rays' region undrawn.

## The handles

Every rule the Image Detail handles follow holds here, and this section says
only what the world view adds or does differently. A handle owns its press, as
G7 of the interaction rules ([interaction-rules.md](interaction-rules.md))
says of every mark drawn over other content.

**The press decides which handle, not the drag.** A primary press in the
viewport is hit-tested against the figure as the last frame built it, which is
the figure on screen and so the one the person pressed on. If it lands on a
handle, the gesture is that handle's until the button comes up, and the orbit,
pan and zoom a drag would otherwise drive are suppressed from the press onward
rather than from the moment egui would call the motion a drag. An easing camera
transition is cancelled at the same moment, since the drag is a statement about
where the pointer is on the figure as it stands. A press that hits nothing
leaves navigation exactly as it was. Only an unmodified primary press is tested:
Alt, Ctrl, Cmd and Shift drags, and the middle and secondary buttons, are
navigation's and stay navigation's.

**One version per drag**, pushed through `AppState::edit_bench_patch`, which is
the call the wire's patch tools make ([`bench.md`](bench.md) § "The wire"), so a
drag out in the world and a tool call are the same version carrying the same
sentence, one Action Log row and one Undo. Nothing is pushed while the button is
down. **Escape abandons the drag**: the preview goes and nothing is pushed,
though the viewport still does not orbit until the button comes up, because what
the pointer means was decided where it went down. A drag that ends where it
started pushes nothing, the way a verdict an observation already holds does. A
press that never moves is a click, which on an observation's circle selects that
row in Track View and anywhere else on the figure does nothing; either way it
requests no point pick, so it cannot select a point under the handle and unfocus
the item ([`track-view.md`](track-view.md) § "The selection and the focused
item"). A Ctrl press is not taken, so a Ctrl drag zooms the view
as it does off the figure, but a Ctrl-click on a circle adds that row to the selection or
takes it out, as a Ctrl-click on the row does (G12), and requests no point pick
either. A gesture that
outlives the node it was editing, or that is caught by a background task, is
dropped.

With Track View's **Surface Tiling Mode** on, a released drag that changed the
patch is followed by Fit, Masked Plane Normal, Fit, Find matches by geometry,
Masked Plane Normal, Fit and Commit, each its own version, once per drag
rather than per frame; the dock applies the drag through
`AppState::edit_bench_patch_by_gesture`, the call Image Detail's handle drags
go through too, which starts
that sequence ([`track-view.md`](track-view.md) § "Surface Tiling Mode").

**Reach** is nine panel pixels for the dot, a corner, the arrowhead or a circle,
and eight from an edge of the square or from the normal's segment. Both are
generous against the marks they draw, because the two misses do not cost the
same: a handle missed by two pixels orbits the scene, which the person then has
to undo by eye, while one caught a little early is released without motion and
does nothing.

**The order the reaches are tried is arrowhead, corner, dot, circle, edge,
normal segment**, with the nearest taken among the corners, among the circles
and among the edges. The dot and the circles sit inside the square they mark and
a corner is where two edges meet, so one nearest-thing search over all of them
at once would make the smaller handles unreachable. The normal's segment is last
because it leaves the centre, where every other handle already is, and a person
reaching for it has the whole of its length to reach for. The arrowhead is first
for the other half of that reason: it is a point at the far end of that same
segment, so anything tested before it would take the presses meant for it. One
consequence is worth knowing. Seen exactly down the normal the whole arrow
collapses onto the centre, so the head covers the dot and takes its presses;
that view is the aim's own best one, and a few degrees of lean pulls the head
clear and gives the dot back.

**Cursors.** The dot takes `Move` on hover and `Grabbing` while it is held. A
circle selects rather than moves, so it takes `PointingHand`, as every other
selectable mark in the window does. An edge and a corner both take the resize
cursor their orientation on screen names, and the direction is the difference
between them: an edge is dragged **across** itself, so its cursor is the
perpendicular of the edge, while a corner travels **along** the arc it turns on,
so its cursor is the perpendicular of its own radius from the centre, which is
that arc's tangent. Running the pointer down an edge and onto the corner turns
the cursor by exactly the difference between the two gestures. There is no
rotation cursor to give a corner instead; egui's set is the CSS one, and neither
has ever had such a thing. The normal's segment is an edge's case turned around,
being dragged along itself rather than across, so it is handed its own
perpendicular and answers with the cursor lying on the line. The arrowhead takes
the cursor of the gesture it is about to make: `AllScroll` for an aim, which is
free in two directions at once, and for a swing the corner's own reading, the
resize cursor along the arc the head travels. Windows draws `AllScroll` and
`Move` with the same glyph, both landing on `IDC_SIZEALL`, which is expected
rather than a mistake; the distinction is for the code's own clarity and for the
platforms that render the two apart. Image Detail's outline reads its edges and
corners the same way, so a corner under the pointer asks for the same cursor in
either panel.

**The pointer is a ray of the viewport's camera**, where in Image Detail it is a
ray of a reconstruction camera. Everything else about reading it is the same
idea: the ray is met with the patch's own geometry, and the edit is stated in
the patch's own terms. The ray is taken back through the node's similarity
first, because the figure is drawn in the world while the core steps act in the
reconstruction's own coordinates. A similarity preserves angles, so the
degenerate-view tests below read the same on either side of it.

**Which geometry the ray is met with is the handle's**, decided at the press and
carried for the whole drag, so both ends of one gesture are read the same way.
Both ends are places on that geometry rather than pixels of the window, because
what the gesture means is a statement about the patch and should not depend on
where the figure happened to be drawn.

| Handle | The ray is met with | What it asks for |
|---|---|---|
| Centre dot | the patch's plane | a translation by the travel since the press, read on `u` and `v` |
| Edge | the patch's plane | a resize to `(p + h) / 2`, `p` being the place's offset along that edge's own axis, with the far edge held |
| Corner | the patch's plane | a spin by the angle swept about `n`, both places read about `c` |
| Normal segment | the line `c + t n`, at its nearest point to the ray | a translation along `n` by the difference between the two places |
| Arrowhead | a plane through `c`, square to `n` or to the swing axis | a tilt to the normal the gesture names |
| Observation circle | nothing | the row selected in Track View, on a click |

The dot's travel has its component along `n` **set to zero by the handle**, and
that is where the constraint belongs. The two places are meetings of a ray with
the patch's plane, so they lie in it only to their last bits, and the dot is the
handle that means "across the plane and nowhere else". Reading the travel on `u`
and `v` alone says so outright, rather than leaving the step to project a
displacement it was never told was meant to be tangential. Both the dot and the
normal's segment read a **difference** and not a place, which is what keeps the
press's own offset from the centre: a dot grabbed a little off centre does not
jump under the pointer, and a segment grabbed at its tip does not fling the
patch out to where the tip was.

**The degenerate views are refused at the press.** Three handles name a point of
the patch's plane, and a plane seen edge-on turns a pixel of pointer motion into
an unbounded distance along it. When the angle between the view ray through `c`
and the plane is under 5 degrees, the dot, the edges and the corners take no
press and show no cursor, which is a refusal the person can see, the figure
being a line. The normal's segment is the mirror case: when the angle between
`n` and the view ray is under 5 degrees the nearest-point solve is
ill-conditioned and the segment takes no press either. That line is undirected,
so the angle is read as a magnitude; a view straight up the normal is exactly as
bad as one straight down it. A drag whose handle becomes refused while the
button is down is dropped.

The two refusals are complementary rather than merely alike, and the reason is
that they are one number read at two bars. Both are decided by the magnitude of
the cosine between the normal and the view ray through the centre: one refuses
the view where that cosine goes to zero, the other where it goes to one. The
nearest-point solve divides by `1 - (d . n)^2`, the square of the sine that the
plane's own reading is multiplied by. So the view in which one set of handles
dies is the view in which the other is at its best, and between them some handle
is always live.

### The arrowhead's two gestures

The arrowhead needs no refusal of its own, because its two gestures are each
other's cure. The aim reads a plane that is square to the view exactly when the
normal points along it; the swing reads an axis that is well determined exactly
when it does not. Both planes run through `c`, so neither can fall behind an eye
that is looking at the figure at all, and the arrowhead therefore answers from
every view it is drawn in.

Which gesture a press makes is decided by where the normal points. With `e` the
unit vector from `c` to the eye, the arrowhead **aims** when `|n . e|` is above
`cos 45 degrees` and **swings** when it is below. The magnitude and not the
signed value, because a patch showing its back is as square to the view as one
showing its face. That is the same cosine the two refusals read, at a third bar.
The press decides it, as the press decides the handle, so a gesture does not
change character halfway through, and the axis a swing turns about travels with
the drag rather than being read again each frame off an eye that has since
moved.

**Aiming**, when the normal lies near the line of sight. The pointer's ray is
met with the plane through `c` square to `n`, and the answer is the old normal
on a lever of `4h`, displaced by however far the pointer has travelled across
that plane since the press, then normalized. The plane and the lever are the
ones fixed at the press, so the gesture is a single map from the window onto the
sphere of normals rather than a thing that moves as it is used. It is the
**travel** and not the meeting itself that is read, for the reason the dot's
press offset is kept: a press that took the arrowhead is not standing where `c`
projects, the head being drawn out along the normal, and reading the meeting
outright would turn the normal over before the pointer had moved at all, which a
drag that ends where it started is not allowed to do.

Two properties follow from the lever. `4h` of travel is 45 degrees of tilt while
the arrowhead is drawn `2h` out, and the travel is read on the very plane the
arrow stands out of, so `4h` is twice the arrow's own drawn length whatever the
zoom. The aim is half as sensitive as the figure looks, at every distance, and a
small correction is a small motion, which is what the handle is for: a normal is
read off a surface a few degrees at a time. And because the travel is square to
`n`, the answer keeps the whole `4h` along it; the sum of a fixed vector and one
square to it can never turn through a right angle, so one gesture turns the
normal by less than 90 degrees and cannot push it through the square at all.

**The `4h` is a lever and not a distance the plane stands at**, and that
distinction is the whole of why the plane runs through `c`. Standing the plane
`4h` out along `n` gives the same arithmetic wherever the eye is far off and
fails where it is not. The standoff would be measured *toward* an eye the aim
was chosen for, so an eye within `4h` of a patch facing it has the plane behind
it, the ray meets nothing, and the press falls through to the viewport's
navigation with the arrowhead's cursor still showing. Close in on a patch that
faces you is not a corner case; it is the view a person zooms to when they mean
to work on a normal. Reading `c`'s own plane also takes the eye's distance out
of the gesture entirely. What a pixel of pointer travel is worth on a plane
depends on how far off that plane is, so a plane at a fixed standoff would make
the handle's sensitivity a function of the zoom, while `c`'s own plane and the
patch project alike and the ratio between them is the same at every zoom.

**Swinging**, when the normal lies across the line of sight. The normal turns
about one axis, which lies **in the patch's own plane**: the unit vector there
nearest the eye, which is the part of `e` square to `n`, normalized. The normal
therefore stays in the one plane through it square to that axis and never rolls
toward or away from the viewer, which is the motion that is hardest to aim and
easiest to overshoot when the arrowhead is nearly side-on. The pointer's ray is
met with the plane through `c` square to the axis, which is the plane the
arrowhead travels in and, the axis pointing at the eye as nearly as the square
allows, the plane most nearly facing the window. The angle swept about `c` from
the press's meeting to the pointer's is the angle the normal turns by. That is
the corner's own reading with the swing axis in place of the normal, which is
why the two take the same cursor.

A single reading serves the corner and the swing, taking a centre, an axis and
two places, and dropping each place's component along the axis first so that a
meeting sitting a rounding off the plane names the direction directly under it.
The angle is taken straight from the pair as `atan2` of the cross product's
component along the axis over the dot product, which already answers in
`(-pi, pi]`, rather than as a difference of two `atan2`s that would then have to
be brought back into range.

Both gestures state their answer as a normal, so `tilt_patch` knows nothing
about which one named it. The step turns the patch by the **least rotation**
carrying the old normal onto the new one, so a tilt adds no spin about the
normal; spin is the corners' job. A swing already is that rotation, its axis
being square to both normals by construction. The step also stops the turn 80
degrees short of any observation's camera, so dragging the arrowhead against the
limit traces the edge of what the existing observations can see, and the
version's sentence says which observation stopped it. That rule, and what each
edit does to the sightings, are
[`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "Placing,
sizing and turning by hand"; the drag and the wire call reach it through the
same step, so they cannot stop in different places.

### The handles at infinity

For a direction patch the pointer is its ray's **direction** alone, met with the
tangent plane the way an observation's is: the viewer is in effect at the
sphere's centre, so the ray's origin drops out. The dot, the edges and the
corners work from that place exactly as they do on a finite patch, through the
same core steps, which already carry a `w = 0` patch: a translation moves the
bearing and renormalizes it, a resize changes the tangent half-length, and a
spin turns the square about the bearing. The normal's segment and the arrowhead
do not exist, and what they would ask for is refused in core's own sentence: a
translation with a component along the normal, and a tilt, each answer a `w = 0`
track with `TrackEditError::AtInfinity`, which the wire tools pass on.

The tangent plane is never edge-on, so the plane refusal cannot fire and the
normal's is always on. The one refusal a track at infinity has is a pointer more
than 85 degrees from the bearing, where the tangent point runs off to infinity.

## The patch menu

A right-click on the square (G3) opens a menu of four
entries that put the world's frame onto the patch, so a wall, a table or a
floor in the scene can be made the ground by eye. Each sets the node's **display transform**
([scene-graph.md](scene-graph.md) § "The transform") and nothing else: it pushes
one **reframe**, a version whose value half is untouched, labelled with the
sentence the Action Log records. The node does not go dirty, nothing is written,
and `Ctrl+Z` or `Reset Transform` steps back out of it; `Bake Transform` is what
keeps it ([edits/bake-transform.md](edits/bake-transform.md)).

The entries are
[`display_transform::PatchReframe`](../../crates/sfm-explorer/src/display_transform.rs),
applied by `AppState::reframe_on_patch`, which the wire's
`set_reconstruction_transform_from_patch` also calls. Their labels are
`pub const`s beside `EDIT_ON_BENCH_LABEL` in
[viewer_3d/mod.rs](../../crates/sfm-explorer/src/viewer_3d/mod.rs), so the menu
and the tests that aim at it cannot drift.

| Entry | What it does | Hover text |
|---|---|---|
| **Set to Origin** | The patch's coordinate system becomes the world's: `X` along `u`, `Y` along `v`, `Z` along the outward normal, and the centre at the origin. | "Draw the scene in this patch's coordinate system: its centre at the origin, its normal along +Z." |
| **Align Normal to Z** | Tips the scene about the patch's centre by the shortest rotation taking its normal to `+Z`. Position and heading are otherwise untouched. | "Tip the scene so this patch faces +Z, turning about the patch so it stays where it is." |
| **Translate to Origin** | Moves the scene so the patch's centre is at the origin. Orientation untouched. | "Move the scene so this patch's centre is at the origin." |
| **Translate to XY Plane** | Moves the scene along world `Z` alone, so the patch's centre lands at `z = 0`. | "Drop the scene along Z so this patch's centre sits on the ground plane." |

Once the normal is `+Z`, **Translate to XY Plane** puts the patch's plane exactly
on the `XY` plane, which makes **Align Normal to Z** followed by it the two-step
way to lay a surface on the ground without moving it sideways. The log reads
`Set run_b to patch tk104's coordinate system`, `Aligned run_b's patch tk104 normal to
+Z`, `Translated run_b's patch tk104 to the origin` and `Translated run_b's
patch tk104 to the XY plane`, each followed by its version transition; the
focused item's label names the patch because it is what the Bench group and Track
View show.

### Which patch, and which node

The square is the patch frame of the focused item on the bench of
`AppState::selected_recon`, at the track stage, and the viewport draws no other,
so the patch a menu opens on is singular and so is the node it acts on. A
cluster-stage item, a track with no patch and an empty bench draw no square and
offer no menu. A track at infinity draws its square, and the four entries are
drawn greyed on the hover text saying its patch is a bearing with no place:
"the patch centre becomes the origin" names nothing there. A busy node greys
all four on its own sentence, as every entry that makes a version is greyed.

### One menu, with the patch winning

The point menu and the patch menu hang off the one `egui::Response` the viewport
produces, and `context_menu::once_decided` takes the popup's identity from
that response, so they are **one menu with two sets of entries**, latched in
`Viewer3D::menu_target` (`MenuTarget::Patch` or `MenuTarget::Point`). The patch
is decided on the frame the click lands, from the click's place; a point waits
for the pick at the click's pixel, read back a frame or more later
([viewport-navigation.md](viewport-navigation.md) § "The point context
menu"). The latch is kept because the entries are laid out on frames after the
click, by which time the pointer has moved off whatever it named; every
secondary click clears it, so one that claims neither opens nothing.

**The patch wins.** On the frame of the click the figure's hit test runs first,
and when it claims the pointer the pick is not consulted: the square is drawn on
top of the cloud, and a right-click on it means the square, for the reason a
primary click one of its handles catches does not reach the points under it
(G7).

The reach is `Handles::covers` rather than `Handles::hit`. A handle's reach is a
few pixels, which suits a drag and not a menu, since a person right-clicking the
patch aims at the square and not at its furniture. `covers` is any handle plus
the quad the four projected corners bound, split into two triangles along one
diagonal; the corners are in `OrientedPatch::boundary` order, so nothing is
sorted. A square seen edge-on is a segment and covers nothing inside, and its
handles still answer.

### What each entry computes

Every entry reads the patch **in world coordinates**, after the transform the
node already carries. With that transform `T0 = (R0, t0, s0)` and the patch frame
in the node's own coordinates, `c = T0(c_own)`, `u = R0 u_own`,
`v = R0 v_own` and `n = u × v`. The scale is dropped from the axes: `Se3Transform`
carries a uniform scale, which stretches no direction relative to another, so
the three stay orthonormal and right-handed. `PatchCoordinateSystem::of` squares them up
besides, keeping `u` and rebuilding `v` from the normal, because a stored patch frame
is orthonormal only to the `f32` it was read from and a matrix that is not quite
a rotation makes a quaternion that is not quite unit.

With `M = [u v n]` as columns, `M⁻¹ = Mᵀ` and each entry is a map `A` acting in
world space with `scale = 1`:

| Entry | `rotation` | `translation` |
|---|---|---|
| Set to Origin | `Mᵀ` | `−Mᵀ c` |
| Align Normal to Z | `R_z` | `c − R_z c` |
| Translate to Origin | identity | `−c` |
| Translate to XY Plane | identity | `(0, 0, −c_z)` |

**Set to Origin is `Mᵀ` and not `M`.** A world point is
`p = c + M·(a, b, d)`, so its coordinates on the patch's axes are
`(a, b, d) = Mᵀ(p − c)`, which is `R = Mᵀ`, `t = −Mᵀc` in `Se3Transform`'s own
form. `M` is the plausible wrong answer: it is still a rotation, wrong by exactly
the transpose, and nothing downstream complains.

**Align Normal to Z turns about the patch's centre**, `p' = c + R_z(p − c)`, so
the surface the person asked to level stays under the cursor and everything else
tips around it; about the world origin it would swing along an arc of radius
`|c|`, usually out of view. `R_z` is `UnitQuaternion::rotation_between(n, +Z)`.
That declines only for a normal at exactly `−Z`, where the half turn's axis is
not determined, and the fallback is a half turn about the patch's own `u`, which
takes `n` to `+Z`, leaves `u` alone and sends `v` to `−v`, so the heading a
person sees in the square survives. A normal a fraction of a degree off `−Z` is
not a special case: the answer's axis swings, and the patch still ends up facing
`+Z`, which is what was asked.

**The map composes after the transform the node already carries**, since that
transform takes the node's coordinates into the world `A` acts on:
`next = T0.compose(A)`, the shape `Align to…` writes. Applied to the patch frame's
own centre it gives `Mᵀ(s0 R0 c_own + t0) − Mᵀc = 0`, and its rotation takes
`u_own` to `Mᵀu = e_x`. The node keeps the scale it had, which is what "reframe,
do not resize" means for a node that arrived under a similarity. A reversed
composition is silent on a node at the identity, which is why every test of the
four starts from one that is not.

The frame on which an entry is clicked still draws the old figure; the choice is
drained after the frame, and the next frame draws the figure from the new
transform, which is the cadence every menu-driven change in the viewport runs
on.

## Parameters

Every value here is a constant of the module named beside it, not a setting.

| Parameter | Value | Meaning |
|---|---|---|
| `CIRCLE_SEGMENTS` | `24` | segments in the centre disc and in each mark's circle (`viewer_3d/bench_track.rs`) |
| `CIRCLE_RADIUS` | `1/8` | the disc's and the circles' radius, in half-lengths |
| `PLANE_LIFT` | `1e-3` | how far in-plane geometry is lifted along the normal, in half-lengths |
| `FOG_DISTANCE` | `4.0` | how far behind the scene the figure fades to the floor, in half-lengths |
| `SELECTED_CIRCLE_SCALE` | `1.6` | how much larger the selected observation's circle is drawn |
| `HANDLE_HIT_RADIUS` | `9.0` | reach of the dot, a corner, the arrowhead and a circle, in panel px |
| `EDGE_HIT_WIDTH` | `8.0` | reach of an edge and of the normal's segment, in panel px |
| `BENCH_LINE_HALF_WIDTH` | `1.25` | half the stroke width, in panel points (`scene_renderer/gpu_types.rs`) |
| `BEHIND_OPACITY` | `0.45` | opacity the moment the figure passes behind the scene (`shaders/bench_track.wgsl`) |
| `FLOOR_OPACITY` | `0.15` | the opacity it fades to and never below |
| `INF_DEPTH` | `1e-6` | the NDC depth a direction's fragments are pinned at |
| `MIN_PLANE_ANGLE_DEG` | `5.0` | the edge-on and end-on refusals, in degrees (`bench/geometry.rs`) |
| `NORMAL_LENGTH` | `2.0` | how far the normal's segment stands off the square, in half-lengths |
| `BARB_BACK` | `0.25` | how far back along the normal the barbs reach, as a fraction of its length |
| `BARB_SIDE` | `0.1` | how far to either side they reach, in the same units |
| `BARB_TAN_ANGLE` | `BARB_SIDE / BARB_BACK` | the tangent of each barb's angle to the normal, which a barb instance carries |
| `MAX_BEARING_ANGLE_DEG` | `85.0` | how far from a bearing a pointer may point, in degrees |
| `AIM_ANGLE_DEG` | `45.0` | how near the line of sight the normal must lie for the arrowhead to aim |
| `AIM_LEVER` | `2 * NORMAL_LENGTH` | the aim's lever, in half-lengths, stated in terms of the arrow's own length |
| `MAX_TILT_DEG` | `80.0` | how far from any observation a tilt stops, in degrees (`sfmtool-core`) |

`AIM_LEVER` is written in terms of `NORMAL_LENGTH` rather than as a second
literal, because the arrow a person sees and the travel their pointer turns it
by are two facts about one handle and a second literal could drift from the
first silently. The arrow's three constants live with the geometry rather than
with this layer because Image Detail draws the same arrow, through
`bench::geometry::arrow`, which builds on `bench::geometry::arrow_shaft`, the
tip and foot the 3D viewport hands its shader.

## Testing

`viewer_3d/bench_track/tests.rs` asserts the figure without a window or a
device, against a demo reconstruction rewritten so that every keypoint is its
point's exact projection: the instance list holds the square, the disc, the
arrow and one mark per observation with a keypoint; each mark's `q_i` reprojects
onto the very keypoint it was unprojected from; a track at infinity holds its
square, disc and marks with `w = 0` endpoints and no normal; a cluster-stage
item and a track with no patch draw nothing; the marks carry their verdicts
while the square and the normal stay in the `in` colour; and the fog distance is
four half-lengths.

`scene_renderer/bench_track/tests.rs` runs the upload and the pipelines against
wgpu's `noop` backend, where wgpu-core still performs its full validation while
wgpu-hal stubs the driver: a vertex layout that disagrees with the instance
struct, or a uniform block whose Rust side has drifted from the WGSL, is a
validation error there rather than a blank pass on a real GPU. The same tests
check that the figure's pieces are segments and two barbs at the bench's width
in points with the `FADE` flag and no pull, that an upload of the figure last
written writes neither its region nor its disc while a changed figure is
written, that the measurements' upload and the edges' hold the instances
they are handed and empty their region for none, and that the camera block carries
the projection, the pixels per point and the pull fraction the frame handed it.
The pass contract runs the renderer's own pass over every producer's
region in one store, a segment, a ring and a disc among the measurements', a parallelogram among
the edges', at
an offset past the figure's, and a track ray to a place and one to a direction
drawn first on the scene target; with the rays shown and with them left out. What
the shader does with them, the depth-aware blend with and without the fade, the
clip at the near plane, the pull, the insets and the anti-aliased shapes, runs
on no `noop` device, so it is checked by eye, with MCP screenshots of the
viewport showing a square lying on a surface, one in front of it and one behind
it, rings and lines of measurements in front of and behind the scene, and a
line that stops at its rings and runs off the view where it is clipped
([`mcp-server.md`](mcp-server.md)). Where a barb's far end goes is checked by
a mirror of the shader's `barb_end` in Rust, whose lines and the barb branch of
`vs_overlay` are pinned in the shader's text, against `bench::geometry::arrow`
squared to the same eye from views off the normal and nearly down it, and
straight down it against the screen's horizontal. `viewer_3d/tests.rs` checks
that orbiting, zooming and looking down the normal leave the figure a frame
builds equal. `scene_renderer/pipelines/tests.rs` holds
the shader's insets to their rules in its source: an end clipped at the near
plane not inset, a segment shorter than its insets dropped, the cut ends placed
on the segment and anti-aliased.

`scene_renderer/overlay_ribbons/tests.rs` checks the store on the same `noop`
device. That device keeps no buffer contents, so the store records, in test
builds only, each write it issues as a byte range and the bytes those writes
leave in the buffer. A write within capacity is one write of its own region; a
region growing past its capacity moves the regions after it and writes them
again, the regions before it are not written, and past the buffer's size a
larger buffer holds every region's instances; an empty write issues nothing,
draws nothing and keeps the capacity; and the regions are drawn in the fixed
order whatever order they were written in, the track rays first, each target
drawing only its own.

`scene_renderer/upload/tests.rs` checks the track-ray producer: a finite
point's rays run from each camera's centre to the nearest point on its
observation ray, through the node's whole similarity; a point at infinity's
rays end at a unit direction with `w = 0`, turned by the node's rotation alone;
that direction projects, through the overlay shader's projection, where the
point shader draws the point's splat under the node's model matrix, and both
shaders pin it at `INF_DEPTH`; every ray is a `HOLD` segment in the rays' colour
and width with no pull; and the upload writes the rays into their region on the
scene target and the clear empties it, keeping its room. `app/tests.rs` checks
the key: a frame with an unchanged key writes nothing, a moved node writes
again, and a hidden node's rays are emptied and come back when it is shown.
Every ray of a point at infinity reaching its splat at the horizon, and a ray
dimmed where the scene hides it, are checked by eye on a real GPU.

`bench/geometry/tests.rs` covers the ray arithmetic on its own: a ray meets a
finite patch where its plane is and a bearing's tangent plane at its own
direction over the bearing; a plane seen edge-on is refused and a bearing's
never is; the normal is refused end-on exactly where the plane is at its best; a
ray names the point of the normal's line it comes nearest; a turn on the plane
is the angle swept about the centre; the arrowhead aims within 45 degrees of the
view and swings outside it; an aim turns 45 degrees in four half-lengths and
never reaches 90; an aim answers from an eye closer in than its own lever, where
a plane stood off by that lever would sit behind the camera; and a swing turns
about the axis of the patch's plane nearest the eye.

`viewer_3d/tests.rs` drives whole headless frames through the viewport, as the
Image Detail handles' tests drive real frames: a press on an edge resizes and
orbits nothing while the same motion off it orbits; a dragged edge lands under
the release point with the far edge held; a corner dragged onto its neighbour is
a quarter turn and one version; a dot drag is one version whose label names the
move; Escape leaves no edit and a drag that ends where it started pushes
nothing; an edge-on view takes no press and a busy node takes none either; a
click on an observation's circle selects its row; a click on the dot, a corner
or an edge requests no point pick while the same click off the figure does; the three plane handles of a
track at infinity move the bearing, the tangent size and the spin; a corner
turns the cursor along its arc where an edge lies across itself; a normal drag
moves the patch along its normal and orbits nothing; a view down the normal
refuses the segment where the plane handles are at their best; an arrowhead drag
tilts the patch and orbits nothing; an arrowhead close to the eye takes the
press rather than orbiting; and the arrowhead's gesture is chosen at the press
and does not change under it. The patch menu is driven the same way: a
secondary click inside the square opens the patch menu even with a point picked
under it, and the four entries are laid out, named exactly, with the pointer
already moved off the square, which is the latch holding; a secondary click on a
point away from the square opens the point menu; one on empty space opens
nothing; with no figure there is no square to click; choosing an entry reports
the node and the reframe; and a busy node greys the four rather than hiding
them. Those tests read the pick back after each frame at the pixel the
viewport asked for, as the app does, which is how they also show the point
menu waiting for the pick at the click's pixel: a right-click made in the same
frame as the move onto a point opens on that point and not on the one the
hover pick still names, and opens nothing before that read arrives; a read
that takes several frames is waited for; and a right-click on empty space
opens nothing though a point was hovered. In a real window, `ui_basic` leaves
the hover pick on one point, puts another under the pointer's place, and has
a right `click` there open the point menu on the second, select it and stand
where the click landed.

`display_transform/tests.rs` asserts what the four entries leave, on the
resulting frame rather than on the transform's components, from a node already
carrying a similarity with a scale of `2`: after Set to Origin the patch's world
centre is the origin and its world `u`, `v`, `n` are `e_x`, `e_y`, `e_z` to
`1e-12`; after Align Normal to Z its centre is where it was and its normal is
`+Z`, including for a patch hundreds of units from the origin; a normal at
exactly `−Z` (built directly, so `rotation_between` really declines) comes out at
`+Z` with `u` kept and `v` negated; Translate to XY Plane touches `z` alone and
leaves the rotation and the scale; Align Normal to Z then Translate to XY Plane
puts all four corners on `z = 0`; every entry keeps the node's scale; and a
bench with nothing focused is refused and pushes nothing.

## Non-goals

- **Drawing the tracks that are not focused.** The bench holds several items and
  this layer draws the one being worked on, as the Image Detail bench layer
  does. Clicking a track in the world to focus it is not something the
  layer offers; a track is focused by a double-click on its row in the Scene
  tree, which also moves the viewport onto the patch's centre
  ([`scene-graph.md`](scene-graph.md) § "Tree rows"), or by ticking *Edit* in
  Track View over a selected point
  ([`track-view.md`](track-view.md)). With nothing focused, which a bench holding
  items can be, the layer draws nothing.
- **Putting the viewport on the patch.** The patch menu moves the world onto the
  patch; the same geometry read the other way, which would move the viewport
  camera and leave the reconstruction's frame alone, belongs to the viewport's
  own vocabulary, and mixing the two in one menu would make its four entries
  harder to read.
- **A pick-buffer entry.** Hit-testing is on the CPU, against the figure the
  pass drew projected through the same camera, so occlusion does not enter into
  it: a handle drawn through the point cloud is grabbed like any other. The
  figure's depth-aware blend is about what is seen, and the hit test about where
  the pointer is.
- **A gesture of its own for the cluster stage.** A cluster-stage item has one
  affine shape per sighting and no shared geometry, so its gestures are each
  sighting's own and live in the photograph
  ([`multi-panel-image-browser.md`](multi-panel-image-browser.md) § "The bench
  layer").
- **Anything for camera view mode.** The 3D view is always an undistorted
  perspective projection, and it is the photograph behind it that is warped,
  onto a distorted grid mesh. The layer is scene geometry and lines up as the
  point cloud does.
