# The Colour Model in the 3D View

**Status:** Draft. The 3D view's *View Direction* box is built and described in
[gui/patch-rendering.md](../gui/patch-rendering.md#view-direction), and the rest
of what the viewer shows of a colour model in
[gui/colour-model-panel.md](../gui/colour-model-panel.md),
[gui/track-view.md](../gui/track-view.md#view-direction) and
[gui/track-table.md](../gui/track-table.md#the-colour-residual-column). What is
not built is what § "The 3D view" says.

Amends: [gui/patch-rendering.md](../gui/patch-rendering.md).

## Purpose

A reconstruction's colour model
([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md))
holds for a point a view-direction term: how the brightness of its patch changes
with the direction it is seen from. The *View Direction* box of the 3D view
brightens or darkens each patch by its term at the direction of the viewer's
eye. This draft says how that gain combines with another proposed change of the
patches' brightness, and what would make the gain exact for a camera whose curve
is not sRGB's. It also keeps the maintainer's decisions about how the viewer
shows a colour model, in § "Decisions".

## The 3D view

The HUD's *View Direction* box is built, and described in
[gui/patch-rendering.md § View Direction](../gui/patch-rendering.md#view-direction).
Two things about it are not.

**With the other proposal for these patches.**
[view-direction-term-stored.md § Part A](view-direction-term-stored.md#part-a-reading-the-stored-terms) proposes
that *Colour Correction* bring each patch to the mean direction of its views,
to make neighbouring patches match. That is a fixed direction and the box's is
the eye's. If that is built, a patch that *Colour Correction* has brought to `d̄`
takes `b · d̄` in place of `b · d_ref` in the box's gain, so that the term is
not counted twice.

### Linear light

The gain multiplies the sRGB-decoded texel, which differs from what the
patch's camera would have stored where that camera has a calibrated response
([patch-rendering.md § Linear light and stored levels](../gui/patch-rendering.md#linear-light-and-stored-levels)).

**Decided by the maintainer: this difference is accepted for now, and the
viewport moves to plain sRGB when the colour model has a solved transfer
function.** So the stored bitmap format does not change.

**Later, and not proposed here.** Today's model has no full
transfer function for a camera: it takes the sRGB curve as exact at and below
level 128, and above it has one coefficient on `q²`, held past the covered
level. When the model solves for a camera's transfer function, which is
separate work, the viewer can decode each patch through that function at
upload and write plain sRGB, and the shader's multiply is then exact. That
changes how highlights are drawn at a gain of 1 as well: with today's response
curves, every level from 207 up on `dino_dog_toy` and from 188 up on
`kerry_park`'s camera 0 would be drawn white.
[colour-model-response-term.md](colour-model-response-term.md#choices-that-can-still-be-overruled)
lists the other curve shapes considered, and
[its limits](colour-model-response-term.md#the-remaining-limits) say where the
present one does not fit. No spec or draft proposes the full function yet.

**Storing the patches in linear light is not proposed.** 8 bits are too few for
it: every sRGB level up to 6 would round to 0. So it needs 16 bits a channel,
which doubles the bitmap bytes before compression, and a format version change.
Light free of the camera's curve depends on the calibration, so a new
calibration would make the stored bitmaps out of date.
`plain_bitmap_zncc_deficit` and `blur_matched_bitmap_zncc_deficit` are scores
against the stored bitmap's levels and would have to be read again from the
photographs. The stored levels and the colour model's curve already give the
same light.

## Decisions

The maintainer has decided these.

1. **One panel with sections holds the images, the cameras and the points**,
   rather than a panel for each. The sections are read together, and the
   right-hand group has three tabs already.
2. **The residuals are computed on demand**, not by Calibrate Colour Model and
   stored. A stored value would be out of date after an edit of a keypoint, an
   observation or a normal, would change the file format, and would be one more
   thing for every edit to carry.
3. **The size of a term is the length of its coefficients**, which the
   histogram shows, with the range over the point's views beside it as a Track
   Table column. The length needs only stored values. This is to be revisited
   if most large terms turn out to lie along directions with no view: the range
   should then take the length's place.
4. **The file does not store why a camera's curve was not kept, or the curves'
   standard errors, for this panel.** The Action Log row of the calibration
   gives the reasons. If a person needs them on a file opened later, that is a
   change to the format, to be decided there.
5. **Large populations are binned by the existing bin rule over the 1st to 99th
   percentile, with counted end bins.** Over the full range, one far value puts
   nearly every point in one bin.
6. **The picture of the term is in Track View**, not in the Colour Model panel.
   It is about one point, its marks are that panel's rows, and hovering between
   the two is the use of it.
7. **The shade's zero is the mean over the views**, not the reference view. The
   mean exists for every point with views.
8. **A double-click on the Scene tree's row raises the panel**, with the new
   row in G2's table. Without it, only the Panels menu would raise the panel.
9. **The 3D view's *View Direction* box is off when the viewer starts.** With
   it on, the patches show a prediction in place of their stored colours.
10. **The 3D view holds the term within its range over the point's own views.**
    Without that, a patch goes on changing at directions no photograph shows,
    by several stops at the largest terms.
11. **The points drawn as dots do not take the term.** They would need a
    direction recorded with each point's colour, and a dot is small enough that
    its brightness is hard to follow.
