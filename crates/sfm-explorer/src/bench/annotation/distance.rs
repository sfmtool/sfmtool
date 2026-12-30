// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A distance on the bench: starting a new one from a pixel, the steps that
//! set its stated distance and an endpoint, and what the menus that set an
//! endpoint ask for. What a distance shares with an edge, such as its label
//! and its commit, is in [`super`].
//!
//! See `specs/gui/bench.md` and `specs/gui/annotation-view.md`. The pure steps
//! are core's (`sfmtool_core::bench::measurement`,
//! `specs/core/bench/editable-measurement.md`).

use std::sync::Arc;

use sfmtool_core::bench::{self, BenchItem, EditableMeasurement};
use sfmtool_core::LengthUnit;

use super::{AnnotationStepped, AutoCommit};
use crate::action_log::Kind;
use crate::annotations::distance::EndpointSide;
use crate::bench::{another_kind_of_item, ViewOnlyStep};
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

#[cfg(test)]
mod tests;

/// What setting a measurement item's stated distance left
/// ([`AppState::set_bench_stated_distance`]).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StatedDistanceSet {
    /// The distance and unit the item states afterwards.
    pub(crate) distance: (f64, LengthUnit),
    /// Whether a version was pushed.
    pub(crate) changed: bool,
    /// What became of the commit Auto-Commit makes with the step.
    pub(crate) commit: AutoCommit,
}

/// What starting a measurement left ([`AppState::start_measurement`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MeasurementStarted {
    /// The new item's label on the bench.
    pub(crate) label: String,
    /// What became of the commit Auto-Commit makes with the start.
    pub(crate) commit: AutoCommit,
}

/// How a step that moves an endpoint was asked for, which says how its
/// Edit History label reads ([`AppState::set_bench_distance_endpoint`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EndpointMove {
    /// A row of the *Switch image…* popup: to the same place on the surface
    /// in another photograph, named by the two images.
    Switch,
    /// An image and a pixel given outright, named by the pixel: the endpoint
    /// block's fields, *Set Endpoint A Here* and *Set Endpoint B Here* in
    /// Image Detail's menu and the 3D view's point menu, and the wire's
    /// `set_bench_distance_endpoint`.
    Set,
}

/// What a gesture that sets an endpoint outright asked for: endpoint `side`
/// of the item `item` on `node`'s bench, to `pixel` of `image`. The endpoint
/// block's fields, and the two menus' *Set Endpoint … Here*, all end in one
/// ([`AppState::set_endpoint`]).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EndpointSet {
    pub(crate) node: ReconId,
    pub(crate) item: String,
    pub(crate) side: EndpointSide,
    pub(crate) image: u32,
    pub(crate) pixel: [f64; 2],
}

/// The focused measurement item, as the menus that set one of its endpoints
/// see it ([`AppState::endpoint_target`]): where it is, and why a step on it
/// is refused, if it is.
///
/// Read once a frame by the dock, before a panel borrows the scene, and
/// handed to Image Detail and the 3D view, so the two menus offer and grey
/// their entries by one answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EndpointTarget {
    /// The item's node.
    pub(crate) node: ReconId,
    /// The item's label on that bench.
    pub(crate) item: String,
    /// The node's label, for the sentence naming it.
    node_label: String,
    /// Why a step on the item is refused (`AppState::bench_edit_refusal`: a
    /// task holding the node, or a view-only bench), or `None`.
    refusal: Option<String>,
}

impl EndpointTarget {
    /// Why *Set Endpoint … Here* on `node` cannot set an endpoint of the
    /// item, or `None` when it can: a node other than the item's, then the
    /// step's own refusal.
    pub(crate) fn refusal_on(&self, node: ReconId) -> Option<String> {
        if node != self.node {
            return Some(format!(
                "The measurement being edited, {}, is on {}, so its endpoints are set from \
                 that reconstruction's images and points.",
                self.item, self.node_label
            ));
        }
        self.refusal.clone()
    }

    /// Where *Set Endpoint … Here* on `spot` in the 3D view would set the
    /// endpoint to, the pixel that shows the spot
    /// ([`crate::annotations::distance::spot_pixel`]), or why it cannot: the refusals
    /// of [`Self::refusal_on`] for the point's node, then the point's own.
    pub(crate) fn at_point(
        &self,
        scene: &[SceneNode],
        spot: crate::annotations::distance::PointSpot,
    ) -> Result<crate::annotations::distance::ReferencePixel, String> {
        let point = spot.point;
        if let Some(why) = self.refusal_on(point.recon) {
            return Err(why);
        }
        let node = crate::scene::node_by_id(scene, point.recon)
            .ok_or_else(|| "That reconstruction is closed.".to_string())?;
        crate::annotations::distance::spot_pixel(node.edited(), point.point, spot.texel)
    }
}

/// The menu entry that starts a new measurement at the place the menu was
/// opened on, in Image Detail's menu and the 3D view's point menu.
pub(crate) const NEW_MEASUREMENT_HERE_LABEL: &str = "New Measurement from Here";

/// Why *New Measurement from Here* is refused on each node where it is, as
/// the 3D view's point menu sees it ([`AppState::measurement_start`]).
///
/// Read once a frame by the dock, before the viewport borrows the scene, so
/// the entry on a point of any node is greyed by the answer the step gives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MeasurementStart {
    /// Each node a step on whose bench is refused, with the sentence
    /// (`AppState::bench_edit_refusal`: a task holding the node, or a
    /// view-only bench).
    refusals: Vec<(ReconId, String)>,
}

impl MeasurementStart {
    /// Where *New Measurement from Here* on `spot` in the 3D view would start
    /// the measurement, the pixel that shows the spot
    /// ([`crate::annotations::distance::spot_pixel`]), or why it cannot: the node's
    /// refusal, then the point's own.
    pub(crate) fn at_point(
        &self,
        scene: &[SceneNode],
        spot: crate::annotations::distance::PointSpot,
    ) -> Result<crate::annotations::distance::ReferencePixel, String> {
        let point = spot.point;
        if let Some((_, why)) = self.refusals.iter().find(|(id, _)| *id == point.recon) {
            return Err(why.clone());
        }
        let node = crate::scene::node_by_id(scene, point.recon)
            .ok_or_else(|| "That reconstruction is closed.".to_string())?;
        crate::annotations::distance::spot_pixel(node.edited(), point.point, spot.texel)
    }
}

/// The menu entry that sets endpoint `side` of the focused measurement item at
/// the place the menu was opened on, in Image Detail's menu and the 3D view's
/// point menu.
pub(crate) fn set_endpoint_here_label(side: EndpointSide) -> &'static str {
    match side {
        EndpointSide::A => "Set Endpoint A Here",
        EndpointSide::B => "Set Endpoint B Here",
    }
}

/// The unit a bare number typed as a stated distance is in: the
/// reconstruction's `world_space_unit`, or metres where it names none.
pub(crate) fn bare_unit(world_space_unit: Option<&str>) -> LengthUnit {
    world_space_unit
        .and_then(LengthUnit::from_name)
        .unwrap_or(LengthUnit::Metre)
}

impl AppState {
    /// The label the focused item carries on `id`'s bench when it is a
    /// distance, or `None`.
    pub(crate) fn focused_distance_label(&self, id: ReconId) -> Option<&str> {
        let label = self.focused_item_label(id)?;
        self.bench(id)?.measurement(label).map(|_| label)
    }

    /// The distance called `label` on `id`'s bench, at that node's cursor.
    pub(crate) fn bench_distance(
        &self,
        id: ReconId,
        label: &str,
    ) -> Option<&Arc<EditableMeasurement>> {
        self.bench(id)?.measurement(label)
    }

    /// The image and pixel of endpoint `side` of the focused measurement item
    /// on `id`'s bench, or `None` where no measurement is focused there or
    /// that endpoint is not placed.
    pub(crate) fn focused_item_endpoint(
        &self,
        id: ReconId,
        side: crate::annotations::distance::EndpointSide,
    ) -> Option<(crate::scene::ImageRef, [f64; 2])> {
        let label = self.focused_distance_label(id)?;
        let item = self.bench_distance(id, label)?;
        let endpoint = item.as_distance()?.endpoints[side.index()]?;
        Some((
            crate::scene::ImageRef::new(id, endpoint.image as usize),
            endpoint.pixel,
        ))
    }

    /// Put a new distance measurement on `image`'s node's bench with endpoint
    /// A at `pixel` of that image and nothing else, and focus it: *New
    /// Measurement from Here* in Image Detail's menu and the 3D view's point
    /// menu, and the wire's `create_bench_distance`.
    ///
    /// One version (`Put distance from IMG_0042@142,198 on the bench`),
    /// through core's `start_measurement`, which mints the item's label from
    /// the image stem and the rounded pixel with the collision suffix where
    /// another item holds it. The item has no origin, so its commit appends a
    /// row, which with Auto-Commit ticked is made in the same version
    /// ([`Self::push_annotation_version`]); endpoint B, the stated distance
    /// and the label are steps of their own. Focusing it selects its node and
    /// its origin, the appended row, or with no row clears the selected
    /// measurement. Refused while a background task holds the node and on a
    /// view-only bench, where the item could take no step and never be
    /// committed, and for an image past the image set or a pixel outside its
    /// image, in the commit's sentence. The item's label, and what became of
    /// the commit, come back.
    pub(crate) fn start_measurement(
        &mut self,
        image: crate::scene::ImageRef,
        pixel: [f64; 2],
    ) -> Result<MeasurementStarted, String> {
        let id = image.recon;
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::NewMeasurement) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let node = &self.scene[index];
        let endpoint = bench::MeasurementEndpoint {
            image: image.index() as u32,
            pixel,
        };
        let (next, label) =
            bench::start_measurement(node.history.current_bench(), node.edited(), endpoint)
                .map_err(|e| format!("Cannot start a measurement there: {e}."))?;
        let commit =
            self.push_annotation_version(index, next, &label, format!("Put {label} on the bench"))?;
        self.focus_put_item(id, &label);
        Ok(MeasurementStarted { label, commit })
    }

    /// *New Measurement from Here* in Image Detail's menu, at `pixel` of
    /// `image`: [`Self::start_measurement`], then Annotation View raised
    /// beside `from`, the panel the gesture was made in (G9). A refusal is one
    /// failed `Bench` row, and nothing is raised.
    ///
    /// Applied by `app.rs` once the dock is back in the state, since the raise
    /// is a layout operation.
    pub(crate) fn start_measurement_here(
        &mut self,
        image: crate::scene::ImageRef,
        pixel: [f64; 2],
        from: crate::dock::Tab,
    ) {
        match self.start_measurement(image, pixel) {
            Ok(_) => self.show_panel_beside(crate::dock::Tab::AnnotationView, from),
            Err(why) => self.action_log.fail(Kind::Bench, why),
        }
    }

    /// *New Measurement from Here* in the 3D view's point menu: a measurement
    /// started at the pixel that shows `spot`
    /// ([`crate::annotations::distance::spot_pixel`]), as
    /// [`Self::start_measurement_here`] starts one. A point with no reference
    /// pixel is one failed `Bench` row, in the sentence the entry is greyed
    /// with.
    pub(crate) fn start_measurement_at_point(
        &mut self,
        spot: crate::annotations::distance::PointSpot,
        from: crate::dock::Tab,
    ) {
        match self.measurement_start().at_point(&self.scene, spot) {
            Ok(reference) => self.start_measurement_here(
                crate::scene::ImageRef::new(spot.point.recon, reference.image as usize),
                reference.pixel,
                from,
            ),
            Err(why) => self.action_log.fail(Kind::Bench, why),
        }
    }

    /// Why *New Measurement from Here* is refused on each node, as the 3D
    /// view's point menu greys it ([`MeasurementStart`]).
    pub(crate) fn measurement_start(&self) -> MeasurementStart {
        MeasurementStart {
            refusals: self
                .scene
                .iter()
                .filter_map(|node| {
                    Some((
                        node.id,
                        self.bench_edit_refusal(node.id, ViewOnlyStep::NewMeasurement)?,
                    ))
                })
                .collect(),
        }
    }

    /// The node, its bench and the measurement a step on one item acts on:
    /// refused while a background task holds the node and on a view-only
    /// bench ([`Self::bench_edit_refusal`]), then for a label that names no
    /// item or names a track.
    fn distance_step_target(
        &self,
        id: ReconId,
        label: &str,
    ) -> Result<(usize, Arc<bench::Bench>, Arc<EditableMeasurement>), String> {
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit) {
            return Err(why);
        }
        let index = self.node_index(id)?;
        let bench = Arc::clone(self.scene[index].history.current_bench());
        let item = match bench.get(label) {
            Some(BenchItem::Measurement(item)) => Arc::clone(item),
            Some(other) => return Err(another_kind_of_item(label, other, "a distance")),
            None => return Err(format!("Nothing on the bench is called {label}.")),
        };
        Ok((index, bench, item))
    }

    /// Set the stated distance of the item `label` on `id`'s bench to what
    /// `text` says: the stated distance field in Annotation View's edited
    /// mode, and the wire's `set_bench_stated_distance`.
    ///
    /// `text` is a number with an optional unit suffix, read by core's
    /// `parse_stated_distance`; a bare number is in the reconstruction's
    /// `world_space_unit`,
    /// or in metres where it has none. One bench step (`Set the stated
    /// distance of distance #2 to 4.2 cm`), committed with the item while
    /// Auto-Commit is ticked. A distance the item states
    /// already, as the file would store it, pushes no version and writes the
    /// no-effect row. Refused while a background task holds the node, on a
    /// view-only bench, and for text that does not read or a value that is not
    /// finite and positive, in core's sentence. What the item states
    /// afterwards, whether a version was pushed, and what became of the
    /// commit, come back.
    pub(crate) fn set_bench_stated_distance(
        &mut self,
        id: ReconId,
        label: &str,
        text: &str,
    ) -> Result<StatedDistanceSet, String> {
        let (index, bench, item) = self.distance_step_target(id, label)?;
        let bare = bare_unit(
            self.scene[index]
                .recon()
                .metadata
                .world_space_unit
                .as_deref(),
        );
        let refused = |e: bench::StatedDistanceRefusal| {
            format!("Cannot set the stated distance of {label}: {e}.")
        };
        let (distance, unit) = bench::parse_stated_distance(text, bare).map_err(refused)?;
        let stated = format!(
            "{} {}",
            crate::annotations::distance::length_number(distance),
            unit.name()
        );
        let held = item.as_distance().and_then(|d| Some((d.distance?, d.unit)));
        if held.is_some_and(|(d, u)| u == unit && d as f32 == distance as f32) {
            self.no_effect(format!(
                "Set the stated distance of {label} to {stated}: no effect, it states that already"
            ));
            return Ok(StatedDistanceSet {
                distance: held.expect("just compared"),
                changed: false,
                commit: AutoCommit::NotAsked,
            });
        }
        let next = bench::set_stated_distance(&item, distance, unit).map_err(refused)?;
        let text = format!("Set the stated distance of {label} to {stated}");
        let commit = self.push_annotation_step(
            index,
            &bench,
            label,
            BenchItem::Measurement(Arc::new(next)),
            text,
            None,
        )?;
        Ok(StatedDistanceSet {
            distance: (distance, unit),
            changed: true,
            commit,
        })
    }

    /// Move endpoint `side` of the item `label` on `id`'s bench to pixel
    /// `pixel` of image `image`: a row of Annotation View's *Switch image…*
    /// popup (`EndpointMove::Switch`), and the wire's
    /// `set_bench_distance_endpoint` (`EndpointMove::Set`).
    ///
    /// One bench step, made by core's `set_measurement_endpoint`, which leaves
    /// the reconstruction alone while Auto-Commit is clear and is committed
    /// with the item while it is ticked: `Moved endpoint A of distance #2 from
    /// IMG_0004.jpg to IMG_0011.jpg` for a switch, `Moved endpoint A of
    /// distance #2 to IMG_0004.jpg (412.3, 230.5)` for a set, and `Set
    /// endpoint B of distance #2 to IMG_0050.jpg (88.0, 301.5)` for a set of
    /// an endpoint not placed. An endpoint at that image and pixel already,
    /// as the file would store the pixel, pushes no version and writes the
    /// no-effect row. Refused while a background task holds the node, on a
    /// view-only bench, for a switch of an endpoint not placed, and for an
    /// image past the image set or a pixel outside its image, in core's
    /// sentence. Whether a version was pushed, and what became of the commit,
    /// come back.
    pub(crate) fn set_bench_distance_endpoint(
        &mut self,
        id: ReconId,
        label: &str,
        side: EndpointSide,
        image: u32,
        pixel: [f64; 2],
        how: EndpointMove,
    ) -> Result<AnnotationStepped, String> {
        let (index, bench, item) = self.distance_step_target(id, label)?;
        let letter = side.letter();
        let held = item.as_distance().and_then(|d| d.endpoints[side.index()]);
        let recon = self.scene[index].recon();
        let name = |image: u32| crate::annotations::distance::image_name(recon, image);
        let place = format!("{} ({:.1}, {:.1})", name(image), pixel[0], pixel[1]);
        let text = match (how, held) {
            (EndpointMove::Switch, None) => {
                return Err(format!(
                    "Cannot switch endpoint {letter} of {label}: it is not placed, so it has \
                     no image to switch from."
                ))
            }
            (EndpointMove::Switch, Some(from)) => format!(
                "Moved endpoint {letter} of {label} from {} to {}",
                name(from.image),
                name(image)
            ),
            (EndpointMove::Set, Some(_)) => {
                format!("Moved endpoint {letter} of {label} to {place}")
            }
            (EndpointMove::Set, None) => format!("Set endpoint {letter} of {label} to {place}"),
        };
        let as_stored = |p: [f64; 2]| [p[0] as f32, p[1] as f32];
        if held.is_some_and(|e| e.image == image && as_stored(e.pixel) == as_stored(pixel)) {
            self.no_effect(format!("{text}: no effect, the endpoint is there already"));
            return Ok(AnnotationStepped {
                changed: false,
                commit: AutoCommit::NotAsked,
            });
        }
        let endpoint = bench::MeasurementEndpoint { image, pixel };
        let next = bench::set_measurement_endpoint(
            self.scene[index].edited(),
            &item,
            side.index(),
            endpoint,
        )
        .map_err(|e| format!("Cannot move endpoint {letter} of {label}: {e}."))?;
        let commit = self.push_annotation_step(
            index,
            &bench,
            label,
            BenchItem::Measurement(Arc::new(next)),
            text,
            None,
        )?;
        Ok(AnnotationStepped {
            changed: true,
            commit,
        })
    }

    /// The focused measurement item as the menus that set its endpoints see
    /// it, or `None` when no measurement item is focused, which takes their
    /// entries away.
    pub(crate) fn endpoint_target(&self) -> Option<EndpointTarget> {
        let focused = *self.focused_item()?;
        let item = self.focused_distance_label(focused.node)?.to_string();
        Some(EndpointTarget {
            node: focused.node,
            node_label: self.node(focused.node)?.label.clone(),
            refusal: self.bench_edit_refusal(focused.node, ViewOnlyStep::AnnotationEdit),
            item,
        })
    }

    /// Set an endpoint outright, as a gesture asked: the endpoint block's
    /// fields and Image Detail's *Set Endpoint … Here*. One
    /// [`Self::set_bench_distance_endpoint`] with `EndpointMove::Set`; a
    /// refusal is one failed `Bench` row in the step's words.
    pub(crate) fn set_endpoint(&mut self, set: &EndpointSet) {
        if let Err(why) = self.set_bench_distance_endpoint(
            set.node,
            &set.item,
            set.side,
            set.image,
            set.pixel,
            EndpointMove::Set,
        ) {
            self.action_log.fail(Kind::Bench, why);
        }
    }

    /// *Set Endpoint A Here* or *Set Endpoint B Here* in the 3D view's point
    /// menu: endpoint `side` of the focused measurement item set to the pixel
    /// that shows `spot` ([`crate::annotations::distance::spot_pixel`]), as
    /// [`Self::set_endpoint`] sets it. A point with no reference pixel, no
    /// measurement item focused, or one on another node is one failed `Bench`
    /// row, in the sentence the entry is greyed with.
    pub(crate) fn set_endpoint_at_point(
        &mut self,
        spot: crate::annotations::distance::PointSpot,
        side: EndpointSide,
    ) {
        let asked = self
            .endpoint_target()
            .ok_or_else(|| "No measurement is being edited.".to_string())
            .and_then(|target| {
                let reference = target.at_point(&self.scene, spot)?;
                Ok(EndpointSet {
                    node: target.node,
                    item: target.item,
                    side,
                    image: reference.image,
                    pixel: reference.pixel,
                })
            });
        match asked {
            Ok(set) => self.set_endpoint(&set),
            Err(why) => self.action_log.fail(Kind::Bench, why),
        }
    }
}
