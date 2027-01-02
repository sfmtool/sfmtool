// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use ToolKind::Read;

pub(super) fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "get_scene",
            description: "The whole scene graph: every loaded reconstruction with its counts and \
                          display state, the current selection, which reconstruction is soloed, \
                          the 3D viewport camera, and the window title. Call this first — the \
                          labels it reports are the handles every other tool takes. Each \
                          reconstruction carries the world_space_unit its file declares, and \
                          the view carries the unit its positions and distances are in; either \
                          is null for scene units, a length of whatever size the solve gave it. \
                          Each also carries its colour_model: how many images are calibrated, \
                          how many cameras have a calibrated response, the last joint \
                          calibration's held-out leftover per channel, and how many points \
                          have a view-direction term. \
                          The view's unit is the selected reconstruction's, as its display \
                          transform draws it: null with no selection, for a selection that \
                          declares none, or for a display scale that lands between the units. \
                          The view's quaternion_wxyz is world-to-camera in the .sfmr \
                          convention get_camera_image uses (the camera looks down -Z with +X \
                          right and +Y up), so in camera view it is the image's own \
                          quaternion_wxyz wherever that reconstruction carries no display \
                          transform; derived.forward and derived.up are the camera's -Z and +Y \
                          axes in world coordinates. \
                          Counts only: \
                          no tool returns a whole column or a whole track table, and \
                          find_points returns at most a page of summary values, so read the \
                          .sfmr file itself (or `sfm inspect`) for data and ask the viewer for \
                          state.",
            kind: Read,
            category: ToolCategory::SceneAndSelection,
            schema: object(&[], &[]),
            examples: vec![
                example(
                    "Read the scene: each reconstruction's label, the selection and the view",
                    json!({}),
                ),
            ],
        },
        ToolSpec {
            name: "list_camera_images",
            description: "One reconstruction's camera images — index, name, the intrinsics record \
                          each was shot through, camera centre, and observation count — a page at \
                          a time.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    (
                        "offset",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description": "First image index to return. Defaults to 0.",
                        }),
                    ),
                    (
                        "limit",
                        json!({
                            "type": "integer",
                            "minimum": 1,
                            "maximum": crate::mcp::read::MAX_LIMIT,
                            "description":
                                "How many images to return. Defaults to 50, capped at 500.",
                        }),
                    ),
                ],
                &[],
            ),
            examples: vec![
                example(
                    "List the first 50 camera images",
                    json!({ "reconstruction_label": DINO }),
                ),
                example(
                    "List the next 50",
                    json!({ "reconstruction_label": DINO, "offset": 50, "limit": 50 }),
                ),
            ],
        },
        ToolSpec {
            name: "list_camera_image_candidates",
            description: "The photographs add_camera_images can add to one reconstruction, as \
                          its Add Images dialog lists them: each .png, .jpg, .jpeg, .tif, .tiff \
                          or .bmp file directly in a directory one of its camera images is in \
                          that it does not hold, in the image name order. Each row gives the image_name, the \
                          width and height from the file's header (no pixel is decoded), the \
                          camera_intrinsics_index the rule chooses and camera_choice, how: \
                          sequence (the camera of sequence_image, the image of its numbered \
                          sequence nearest it in number with a camera of its size), \
                          only_camera_of_size, ambiguous (no camera chosen; name one of \
                          cameras_of_size) or no_camera_of_size, in which case, as for a header \
                          that cannot be read, refusal says why it cannot be added. Refused for \
                          a reconstruction that cannot take images, in the words \
                          add_camera_images uses.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(&[("reconstruction_label", reconstruction_label_schema())], &[]),
            examples: vec![example(
                "List the photographs that could be added",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "get_camera_image",
            description: "One camera image: its pose in the reconstruction's own frame \
                          (quaternion_wxyz and translation_xyz, world-to-camera as the .sfmr \
                          stores them: p_cam = R·p_world + t, in a camera frame that looks down \
                          -Z with +X right and +Y up in the image, OpenGL style rather than \
                          COLMAP's +Z forward and +Y down, so forward is R^T·(0,0,-1) and up is \
                          R^T·(0,1,0); set_view and get_scene's view block use the same \
                          quaternion_wxyz convention), plus the camera centre -R^T·t as center, \
                          the intrinsics record it was shot \
                          through, its intrinsic_adjustment of that record (the focal scale as \
                          a fraction, the principal-point offset in fractions of the image's \
                          shorter side, the radial_bspline correction's two coefficients and \
                          the rolling_shutter rates in radians per short side of readout, all \
                          zero for an image read through the record as it is), its \
                          image_intrinsics (the focal lengths and principal point in pixels, \
                          every parameter by name, and the rolling shutter's scanlines and \
                          rates or null, with the adjustment applied), how many observations \
                          it carries, whether the colour model holds it as colour_calibrated, \
                          and a reprojection-error summary. The error summary is \
                          null when it cannot be computed — an embedded-patches \
                          reconstruction has no .sift file to read features from.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[("reconstruction_label", reconstruction_label_schema())],
                &[("camera_image", camera_image_schema())],
            ),
            examples: vec![
                example(
                    "Read the pose, lens and reprojection errors of `images/dino_dog_toy_03.jpg`",
                    json!({ "reconstruction_label": DINO, "camera_image": "images/dino_dog_toy_03.jpg" }),
                ),
            ],
        },
        ToolSpec {
            name: "get_camera_intrinsics",
            description: "One camera intrinsics record — the lens: camera_model, sensor size, every \
                          stored parameter by name, and the camera images that use it. The \
                          parameters are a name-to-value map in the model's own declaration \
                          order, which is the order `sfm inspect` prints. \
                          per_image_adjustments names which of focal, principal_point, \
                          radial_bspline and rolling_shutter each image adjusts, empty when \
                          none does, and rolling_shutter_scanlines is ROWS, COLUMNS or null, \
                          the setting the images' rates are read on. per_image_statistics \
                          (null when nothing varies) gives, per parameter varied (null \
                          otherwise), the mean, standard_deviation, min, max and \
                          beyond_two_standard_deviations of each \
                          component over the camera_image_indices it names (the posed images, \
                          or all where none is posed), in the stored unit, with the \
                          display_unit the Camera Intrinsics panel shows and the \
                          display_scale between them; the focal's mean is exp(mean ln(1 + s)) \
                          - 1 and its standard_deviation that of ln(1 + s). get_intrinsic_adjustments lists \
                          every image's values. outermost_keypoint \
                          is the keypoint of those images furthest from the principal point, \
                          as a radius in pixels and an incidence angle under this model: \
                          observed among the reconstruction's observations, and detected \
                          among every feature of the images' .sift files (null when none is \
                          readable). It is the angle to set switch_camera_model's \
                          spline_domain_deg from.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[("reconstruction_label", reconstruction_label_schema())],
                &[(
                    "camera_intrinsics_index",
                    json!({
                        "type": "integer",
                        "minimum": 0,
                        "description":
                            "Index of the intrinsics record. An intrinsics record has no name to \
                             address it by; get_camera_image reports the index each image uses.",
                    }),
                )],
            ),
            examples: vec![
                example(
                    "Read camera intrinsics record 0 and the camera images shot through it",
                    json!({ "reconstruction_label": DINO, "camera_intrinsics_index": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "get_intrinsic_adjustments",
            description: "Every camera image of one camera intrinsics record with its \
                          intrinsic_adjustment, as get_camera_image reports one (the focal \
                          scale as a fraction, the principal-point offset in fractions of the \
                          short side, the radial_bspline coefficients and the rolling_shutter \
                          rates in radians per short side of readout), in index order, each \
                          with in_statistics saying whether get_camera_intrinsics' \
                          per_image_statistics are taken over it; beside them the record's \
                          per_image_adjustments and rolling_shutter_scanlines.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[("reconstruction_label", reconstruction_label_schema())],
                &[(
                    "camera_intrinsics_index",
                    json!({
                        "type": "integer",
                        "minimum": 0,
                        "description":
                            "Index of the intrinsics record, as get_camera_intrinsics takes it.",
                    }),
                )],
            ),
            examples: vec![
                example(
                    "List each camera image of intrinsics record 0 with its intrinsic adjustment",
                    json!({ "reconstruction_label": DINO, "camera_intrinsics_index": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "get_colour_model",
            description: "One reconstruction's colour model, as the Colour Model panel shows it: \
                          how many of its camera_images are calibrated_images; calibration, the \
                          last joint calibration's figures (the points and observations it used, \
                          the held-out leftover per channel in stops and in stored 8-bit \
                          levels, and its common and chromatic parts and view spreads; null \
                          when no image is calibrated, and a figure an older file does not hold \
                          is null); view_direction_term, the figures the points' \
                          view-direction terms were fitted under (null when no point has one); \
                          per camera_intrinsics_index the vignetting (log2 v = a1 r^2 + a2 r^4 \
                          + a3 r^6 stops, coefficients_rgb a row per channel, r the distance \
                          from the image centre over the centre-to-corner distance, held level \
                          past covered_radius; kept is false for a curve that is zero) and the \
                          response (its coefficient in stops, covered_level the stored value it \
                          is held level past, calibrated); and connected_sets, largest first, \
                          the images whose exposures can be compared, each with the mean, edges \
                          and counts of the panel's histograms of its images' offsets in stops; \
                          and points, how many have a view-direction term and how many do not, \
                          how many of those have fewer than min_views views of calibrated \
                          images (null where min_views is not stated), and the histogram of the \
                          terms' sizes in stops (null when no point has one). \
                          Bin k runs from edges[k] to edges[k + 1]; over 400 values the first \
                          or last bin can be wider than the rest, holding every value past the \
                          1st or 99th percentile's bin. get_colour_records lists each image.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[("reconstruction_label", reconstruction_label_schema())],
                &[],
            ),
            examples: vec![example(
                "Read the colour model's leftover, camera curves, and offset and term histograms",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "get_colour_records",
            description: "Each camera image's colour record in one reconstruction's colour model, \
                          a page at a time, in index order: calibrated, \
                          exposure_offset_stops (how much brighter the photograph is than the \
                          common colour space) with its standard error, \
                          channel_offsets_stops_rgb (its colour balance, which sums to zero) \
                          with the one standard error that holds for each channel, and \
                          connected_set, the images whose exposures can be compared. Every \
                          figure of an image that is not calibrated is null, and so is a \
                          standard error that is not known.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    (
                        "offset",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description": "First image index to return. Defaults to 0.",
                        }),
                    ),
                    (
                        "limit",
                        json!({
                            "type": "integer",
                            "minimum": 1,
                            "maximum": crate::mcp::read::MAX_LIMIT,
                            "description":
                                "How many images to return. Defaults to 50, capped at 500.",
                        }),
                    ),
                ],
                &[],
            ),
            examples: vec![example(
                "List the first 50 camera images' exposure and channel offsets",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "get_colour_residuals",
            description: "The colour residual of every view of every point of one \
                          reconstruction, as the Colour Model panel's Residuals section shows \
                          them: what a photograph shows of the point's patch less what the \
                          colour model predicts for it from the point's views, in stops (a \
                          factor of two in light), positive where the photograph is brighter. \
                          histograms gives the mean, edges and counts of level_stops, the \
                          residual's mean over the three colour channels, and of chroma_stops, \
                          how far the channels depart from it, over every view with a residual \
                          (each null when no view has one). Bin k runs from edges[k] to \
                          edges[k + 1]; over 400 values the first or last bin can be wider than \
                          the rest, holding every value past the 1st or 99th percentile's bin. \
                          total counts the views, with_residual those that have one, and \
                          without_residual the others by reason. views is a page of them, in \
                          order of point_index and then of the point's track, each with its \
                          camera_image_index and camera_image_name, its colour_residual as \
                          get_bench_track gives it (level_stops, chroma_stops, the size \
                          expected of each in a view the model describes as \
                          level_uncertainty_stops and chroma_uncertainty_stops, and stops_rgb \
                          per channel), view_count, the views of the point it is compared with, \
                          itself among them, so that at few of them a residual is smaller than \
                          the same error gives at many, and read_texels, the patch texels \
                          compared. A view with no residual has null for these and \
                          says why in no_residual_reason: image_not_calibrated, no_photograph \
                          (none that can be read, or one of another size than its camera's), \
                          no_patch, too_few_calibrated_views (fewer than two) or no_texel_read. \
                          No bar judges a residual. They are computed for the version at the \
                          cursor and cached; a call that finds none cached starts Compute \
                          colour residuals, a background task that reads every calibrated \
                          photograph and edits nothing, or waits for the one already under way \
                          for that version, and answers when it lands, or with a handle when it \
                          outlives 200 ms: poll get_background_tasks until the task has \
                          finished, then call get_colour_residuals again, which is answered \
                          from the cache. Refused where no image is calibrated and where the \
                          reconstruction stores no keypoints. A refusal that says to call \
                          get_colour_residuals again means the version moved while the task \
                          ran.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    (
                        "offset",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description": "How many views to skip. Defaults to 0.",
                        }),
                    ),
                    (
                        "limit",
                        json!({
                            "type": "integer",
                            "minimum": 1,
                            "maximum": crate::mcp::read::MAX_LIMIT,
                            "description":
                                "How many views to return. Defaults to 50, capped at 500.",
                        }),
                    ),
                ],
                &[],
            ),
            examples: vec![example(
                "Read the histograms of the colour residuals and the first 50 views'",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "get_point",
            description: "One 3D point: position, colour, rms_error_px (the root mean square \
                          of its observations' reprojection errors, in pixels), whether it is \
                          a point at \
                          infinity, its patch frame (centre, unit u and v axes, outward \
                          normal and half_extent; null with no patch frame) with its \
                          normal_confidence, its view_direction_term (null for a point with \
                          none, else the coefficients_stops along the patch's u, v and \
                          normal, size_stops their length, and range_stops the largest less \
                          the smallest brightness they give its views of calibrated images, \
                          null with no such view), \
                          and its full track — every observing camera image \
                          with the pixel it was seen at (xy) and that observation's \
                          reprojection error (reproj_error). Where the pixel cannot be read, \
                          because the reconstruction holds no keypoints of its own and the \
                          image's .sift file is missing or is not the one it was built from, \
                          both are null and xy_unavailable_reason says why; reproj_error alone \
                          is null where the point does not project into the image's camera. \
                          When the point is the one Track View is showing with Edit \
                          clear (the viewed point), the reply adds an evaluation block: the \
                          point read as a bench track and evaluated live, off the bench, with \
                          its rows in get_bench_track's shape, its state (current, evaluating, \
                          refused, failed) and reason, the read-only bars Track View's \
                          threshold boxes hold, and each row's verdict_by_bars (in, out, or \
                          null where unmeasured, and for the pinned row holding the \
                          reference where unpinning it would render the bitmap again from \
                          another row, which the bars cannot judge until then), has_bitmap, \
                          whether the point has a stored bitmap its rows are scored against, \
                          bitmap_for_judging, whether that bitmap was rendered only for the \
                          bars because the in rows give no bitmap, \
                          reference_observation, \
                          the row that bitmap is rendered from (the reference in use), or null, \
                          and reference_view_observation, the row the reference-view rule \
                          picked, which can differ from it, or null. For a point stored at -1 \
                          with a bitmap that is the render of no row, the evaluation that \
                          renders the bitmap from the pick reports the two equal; where the \
                          rule picks no row, that bitmap stays and reference_observation is \
                          null. While evaluating, the \
                          measurements are the \
                          last ones landed. Any other point has no evaluation block.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(&[], &[("point", point_schema())]),
            examples: vec![
                example(
                    "Read the point at index 42 of the selected reconstruction, with its whole track",
                    json!({ "point": 42 }),
                ),
            ],
        },
        ToolSpec {
            name: "find_points",
            description: "The points of one reconstruction that pass a set of bounds on the \
                          track table's columns, optionally only those one camera image sees, \
                          sorted by a column, a page at a time, each with its point id, its \
                          index and the values asked for. The columns are track_length, \
                          repeat_observations, back_facing_observations, rms_error_px, \
                          max_error_px, x, y, z, centroid_distance, normal_confidence, \
                          min_zncc, min_blur_matched_bitmap_zncc, \
                          max_zncc_self_similarity_radius, \
                          reference_zncc_self_similarity_radius, \
                          reference_zncc_self_similarity_elongation, max_ray_angle_deg, \
                          max_viewing_angle_deg, condition_number, inverse_depth_z, \
                          view_direction_term_size_stops, view_direction_term_range_stops and \
                          max_colour_residual_level_stops. \
                          repeat_observations is the track's observations beyond one per \
                          image, and back_facing_observations the observations that see the \
                          point's patch at a viewing angle of 90 degrees or more; anything but \
                          0 in either is a defect. max_error_px is the worst observation's \
                          reprojection error, where rms_error_px is the track's RMS. \
                          min_blur_matched_bitmap_zncc is the lowest stored blur-matched \
                          score against the point's patch bitmap (Track View's ZNCC column), \
                          and min_zncc reads observation_confidence instead. A min_ or max_ \
                          column is the minimum or maximum over the track's observations, not \
                          a bench bar of the same name. The two \
                          reference_ columns are the self-similarity of the point's patch as \
                          its reference view sees it, in patch px and as the ellipse's long \
                          axis over its short one (large for an edge). Each of the three \
                          self-similarity columns returned comes with a companion boolean, \
                          its name followed by _is_at_least, true where the value is a lower \
                          bound and the true value may be larger (a radius at the cap of 3, \
                          which reads 3 or further, or one whose region ran off the square \
                          searched or met a gap); the elongation is null where its short axis \
                          may be longer than it reads, as a flat patch's is. Sorts and bounds \
                          compare the number whatever the flag says. \
                          The two view_direction_term_ columns are what get_point's \
                          view_direction_term gives as size_stops and range_stops, null for a \
                          point with no term. max_colour_residual_level_stops is the largest \
                          magnitude of level_stops among the colour residuals \
                          get_colour_residuals gives the point's views, null for a point none \
                          of whose views has one; a call that names it is refused until \
                          get_colour_residuals has computed them for the version at the \
                          cursor. A bound keeps the points whose \
                          value is at least min and at most max, both inclusive; a point with \
                          no value in a column fails any bound on it and sorts last whichever \
                          way the sort runs. A value is null where the point has none: x, y, z, \
                          condition_number and inverse_depth_z at infinity, for one, and the \
                          viewing-angle columns for a point with no patch frame. A point at \
                          infinity's centroid_distance is +infinity, sent as the string \"inf\": \
                          it sorts above every finite distance, a finite max drops it, and the \
                          bound {\"column\": \"centroid_distance\", \"min\": \"inf\"} keeps \
                          exactly the points at infinity. The values returned default \
                          to the bound and sorted columns followed by track_length and \
                          rms_error_px. The reply carries live_points, the number of live \
                          points, and matched, the number that passed. The columns are \
                          computed for the version at the cursor and cached; a call whose \
                          columns are not cached yet starts Find points, a background task, \
                          and answers when it lands, or with a handle when it outlives \
                          200 ms: poll get_background_tasks until the task has finished, \
                          then call find_points again, which is answered from the cache. A \
                          refusal names a column that does not exist or that the \
                          reconstruction cannot supply, with the ones it can; one that says \
                          to call find_points again means the version moved while the task \
                          ran.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    (
                        "bounds",
                        track_table_bounds_schema(
                            "Bounds every returned point passes, one per column.",
                        ),
                    ),
                    (
                        "seen_in_camera_image",
                        json!({
                            "description":
                                "Keep only the points this camera image observes: its index in \
                                 the reconstruction, or its name, the .sfmr relative path.",
                            "anyOf": [
                                { "type": "integer", "minimum": 0 },
                                { "type": "string" },
                            ],
                        }),
                    ),
                    ("order_by", track_table_order_by_schema()),
                    (
                        "columns",
                        json!({
                            "type": "array",
                            "items": track_table_column_schema(),
                            "description":
                                "The values to return for each point. Defaults to the bound and \
                                 sorted columns followed by track_length and rms_error_px.",
                        }),
                    ),
                    (
                        "offset",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description":
                                "The first matched point to return, counted in the sorted order. \
                                 Defaults to 0.",
                        }),
                    ),
                    (
                        "limit",
                        json!({
                            "type": "integer",
                            "minimum": 1,
                            "maximum": crate::mcp::read::MAX_LIMIT,
                            "description":
                                "How many points to return. Defaults to 50, capped at 500.",
                        }),
                    ),
                ],
                &[],
            ),
            examples: vec![
                example(
                    "List the 10 points with the largest RMS reprojection error",
                    json!({
                        "reconstruction_label": DINO,
                        "order_by": { "column": "rms_error_px", "descending": true },
                        "limit": 10,
                    }),
                ),
                example(
                    "List the points `images/dino_dog_toy_03.jpg` sees whose tracks are 5 observations or longer, the longest first",
                    json!({
                        "reconstruction_label": DINO,
                        "bounds": [{ "column": "track_length", "min": 5 }],
                        "seen_in_camera_image": "images/dino_dog_toy_03.jpg",
                        "order_by": { "column": "track_length", "descending": true },
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "get_measurement_scale",
            description: "The scale one reconstruction's stored distance measurements give it \
                          in a physical unit, as the Scale to Median Measurement dialog shows \
                          it: factor, the median of the per-measurement factors (stated \
                          distance in the unit over scene distance), which \
                          scale_reconstruction_to_median_measurement multiplies every \
                          coordinate by; scale_text (\"1 scene unit = 2.716 mm\"); where the \
                          file declares a world_space_unit, correction, the factor relative to \
                          it, and correction_text; statistics (count of total, median, mean, \
                          sample_std and sample_std_percent of the median, \
                          median_absolute_deviation, min, max, max_abs_deviation_percent, and \
                          disagrees, past disagreement_percent); factors, one per usable \
                          measurement with its stated distance in its own unit and in the unit, \
                          its scene_distance, factor, signed deviation_percent, \
                          past_border_patch_widths (how far endpoints A and B were extrapolated \
                          past their patches' borders or measured surfaces, as fractions of the \
                          patches' widths, 0 for one a patch holds) and extrapolated_from (for \
                          each, patch_plane or measured_surface, null for one a patch holds); and \
                          excluded, \
                          each measurement that gives no factor with its reason. Where the \
                          measurements give no scale the factor and statistics are null and \
                          refusal says why. apply_refusal is why the scale would be refused \
                          now, null when it would run. Readings are in the file's own \
                          coordinates: a display transform never scales them.",
            kind: Read,
            category: ToolCategory::Annotations,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    ("unit", scale_unit_schema()),
                ],
                &[],
            ),
            examples: vec![
                example(
                    "Read the scale the distance measurements give the reconstruction in centimetres",
                    json!({ "reconstruction_label": DINO, "unit": "cm" }),
                ),
            ],
        },
        ToolSpec {
            name: "list_annotations",
            description: "Every annotation one reconstruction stores, the distances first and then \
                          the edges, each kind in stored order, as its Scene tree row shows it. A \
                          distance is a measurement, a stated length between two endpoints; an edge \
                          is a polyline along an edge of the scene and states no quantity. Of either \
                          kind: annotation_kind and annotation_index (the handle get_annotation and \
                          select_annotation take), label, row_text (the row as drawn), vertex_count, \
                          camera_image_count, the number of different images its vertices are in, \
                          and vertices, each with vertex (its index), camera_image, \
                          camera_image_name, pixel, resolved, whether it has a 3D position, \
                          past_border_patch_widths, how far that was extrapolated past \
                          its patch's border or measured surface as a fraction of the patch's \
                          width (0 where the patch holds the pixel, null without a position), and \
                          extrapolated_from (patch_plane or measured_surface, null where it was \
                          not extrapolated). A distance's vertices are its two endpoints, \
                          0 and 1, each also with endpoint (a or b); one not placed is null, and \
                          vertex_count is 2 all the same. A \
                          distance also has stated_distance, its unit and result, whose state is \
                          with_unit (reconstructed_distance and error in the distance's own unit, \
                          error_percent, implied_scale = stated over reconstructed) where the file \
                          declares a world_space_unit, scene_units (scene_distance and \
                          unit_per_scene_unit, the length of one scene unit in the distance's unit) \
                          where it declares none, at_infinity, refused or not_placed (with the \
                          endpoint), or no_stated_distance (reconstructed_distance in the file's \
                          world_space_unit, named by unit, null for scene units) for a distance that \
                          states none, whose stated_distance is null. Readings are in the file's own \
                          coordinates: a display transform never scales them. annotation_counts \
                          gives the count of each kind. These are the reconstruction's stored \
                          annotations, not the annotations of a tool in tools/list.",
            kind: Read,
            category: ToolCategory::Annotations,
            schema: object(&[("reconstruction_label", reconstruction_label_schema())], &[]),
            examples: vec![
                example(
                    "List the distances and edges the reconstruction stores",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "get_annotation",
            description: "One annotation whole, as Annotation View shows it: list_annotations' \
                          fields, with more in each of its vertices. A distance's endpoint has, in \
                          place of the last three, resolution (chosen, an index into candidates; each \
                          candidate's point and point_id, observation, patch_coords (s, t), \
                          past_border_patch_widths and extrapolated_from, which say, where no \
                          patch holds the pixel, how far the nearest one is continued to it and \
                          whether from its patch_plane or its measured_surface, null where it \
                          holds it, extrapolated_from_texel (the surface's texel nearest the \
                          pixel in the photograph, row * R + column, at whose height the place \
                          is; past_border_patch_widths is measured from the one nearest the \
                          place on the patch), position or, at infinity, \
                          direction, depth, standing alone, ranked, nearest or excluded, exclusion, \
                          and a ranked candidate's cost factors) or refusal (the sentence naming the \
                          remedy, its short form, and nearest, the point, observation and \
                          past_border_patch_widths of the patch that ends nearest a pixel none \
                          reaches), the other null, and position_unit; and beside \
                          its vertices a distance has median, the header's line comparing its \
                          implied scale with the median of every distance that states a length and \
                          has a reading (null with fewer than two). An edge's vertex has tangent \
                          (tx, ty, the edge's unit direction at the vertex in that image's pixel \
                          axes, pointing the way the vertex index increases), and surface_left and \
                          surface_right, whether there is a surface to the left and to the right of \
                          the edge there, left and right being a driver's when driving along the \
                          tangent on the image; and position_unit with resolution or refusal, the \
                          other null, the position read from the patches of the flagged sides \
                          alone. Its resolution has left and right, each null where not flagged \
                          and otherwise that side's own resolution or refusal as an endpoint has \
                          them, chosen_side, the side whose chosen candidate is the vertex's \
                          position, and distance_between_sides, how far apart the two sides' \
                          positions are in scene units (null unless both have a finite one). Its \
                          refusal has sentence, short, each flagged side's own refusal, and \
                          unrestricted, the side and resolution that would answer without the \
                          flags (null where none would). Name a stored annotation \
                          with annotation_kind and annotation_index together, or with item an \
                          annotation item on the bench, read live as the item stands there: the same \
                          fields, with item, kind (annotation), focused and origin (the row its \
                          commit would replace, null where it would append one) in place of \
                          annotation_index and row_text. A distance item's median leaves out its \
                          origin. An edge item's vertex also carries offered_tangent, the tangent \
                          the viewer works out for it from its neighbours in its own image: tangent \
                          and from (next_vertex, previous_vertex or bisector) with reason null, or \
                          tangent and from null and reason the sentence that says why none is \
                          offered (no neighbour in its image at another pixel, or the edge doubles \
                          back there). It is an offer, not what the vertex holds; \
                          set_bench_edge_vertex_tangent takes it.",
            kind: Read,
            category: ToolCategory::Annotations,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    ("annotation_kind", annotation_kind_schema()),
                    ("annotation_index", annotation_index_schema()),
                    ("item", bench_item_schema()),
                ],
                &[],
            ),
            examples: vec![
                example(
                    "Read stored edge 0 with its vertices",
                    json!({ "reconstruction_label": DINO, "annotation_kind": "edge", "annotation_index": 0 }),
                ),
                example(
                    "Read the item `distance #0` on the bench, with its changes not yet committed",
                    json!({ "reconstruction_label": DINO, "item": "distance #0" }),
                ),
            ],
        },
        ToolSpec {
            name: "get_distance_endpoint_views",
            description: "The other images that show the place one endpoint of a distance \
                          item names, as Annotation View's Switch image… popup lists them: \
                          for each observation in the endpoint's image whose square holds its \
                          pixel, or reaches it extrapolated where none does (chosen or not), \
                          every other observation of that point, at the pixel where that \
                          observation's square holds the same texel. \
                          views lists each with point and point_id, observation, camera_image \
                          and camera_image_name, pixel, patch_coords (s, t), localization (the \
                          observation's stored self-similarity length on the patch, in scene \
                          units or degrees at infinity; null where it has no reading), \
                          viewing_angle_deg, resolves_to and resolves_to_point_id (the point \
                          the endpoint would resolve to at that pixel, null where it would \
                          have no position) and resolves_elsewhere (true where that is not \
                          the view's own point, because another square holds the pixel there or \
                          ends nearer it). \
                          The chosen point's views come first. A view is left out where its \
                          texel lands outside its image or its square faces away from its \
                          camera, and, on a measured surface, where the observation does not \
                          show the texel, or another part of the surface hides it. Refused, in the \
                          button's words, where the endpoint is not placed or has no position. \
                          Naming no item reads the focused one. \
                          Pass a view's camera_image and pixel to \
                          set_bench_distance_endpoint to make the switch.",
            kind: Read,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    ("endpoint", endpoint_schema()),
                ],
            ),
            examples: vec![
                example(
                    "List the other camera images that show endpoint B of the item `distance #0`",
                    json!({ "reconstruction_label": DINO, "item": "distance #0", "endpoint": "b" }),
                ),
            ],
        },
        ToolSpec {
            name: "get_edge_vertex_views",
            description: "The other images that show the place one vertex of an edge item is at \
                          on the surface, as Annotation View's Switch image… popup lists them: \
                          what get_distance_endpoint_views gives for an endpoint, read under the \
                          vertex's two side flags. views lists each with the fields that tool's \
                          views have, and tangent (the edge's direction in that image, a unit \
                          vector in its pixel axes), surface_left and surface_right (the vertex's \
                          flags, exchanged where that image shows the surface mirrored); those \
                          three are null where the edge has no direction there, and the vertex \
                          then cannot be moved to that view. resolves_to is the point the vertex \
                          would read there under its flags. \
                          The views of the point the vertex reads come first. Refused, in the \
                          button's words, where the vertex has no position. Naming no item reads \
                          the focused one. \
                          Pass a view's camera_image, pixel and tangent to \
                          set_bench_edge_vertex to make the switch, which keeps the vertex's \
                          flags; where the view's flags are the other way round, \
                          set_bench_edge_vertex_sides then sets them.",
            kind: Read,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    ("vertex", edge_vertex_schema()),
                ],
            ),
            examples: vec![
                example(
                    "List the other camera images that show vertex 3 of the item `edge #0`",
                    json!({ "reconstruction_label": DINO, "item": "edge #0", "vertex": 3 }),
                ),
            ],
        },
        ToolSpec {
            name: "get_point_reference_pixel",
            description: "A 3D point's reference pixel: the camera image and keypoint of its \
                          reference observation (tracks/reference_observations, the observation \
                          its patch bitmap is rendered from), which is what Set Endpoint A Here \
                          and Set Endpoint B Here in the 3D view's point menu set a measurement \
                          endpoint to, and New Measurement from Here starts one at, when the \
                          right-click that opened the menu was not on the point's drawn patch; \
                          on the patch they take the pixel of the same image that shows the spot \
                          clicked. The keypoint is the centre of that observation's square, \
                          so an endpoint there resolves to texel (0, 0) of the point's own patch \
                          wherever no other square holding the pixel wins. Replies with point \
                          and point_id, observation (the reference observation's index in the \
                          point's track), camera_image, camera_image_name and pixel. Refused, \
                          in the menu entries' words, for a point with no patch frame, with no \
                          reference observation, or at infinity. Pass camera_image and pixel to \
                          set_bench_distance_endpoint to place an endpoint there.",
            kind: Read,
            category: ToolCategory::CameraImagesIntrinsicsAndPoints,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    ("point", point_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Read the camera image and pixel of the reference observation of the point at index 42",
                    json!({ "reconstruction_label": DINO, "point": 42 }),
                ),
            ],
        },
        ToolSpec {
            name: "get_action_log",
            description: "What has happened in the viewer, oldest first — the human's selections \
                          and file loads, the agent's own calls, and every refusal, each with the \
                          revision it was written at. Pass the revision from a previous reply back \
                          as since_revision to read only what has happened since; the log's \
                          revision goes up on every entry and on every fold of a run of like \
                          entries into one, so a line that changed is reported again. \
                          oldest_revision says how far back the log still goes: a since_revision \
                          below it means entries were missed. actors filters by who did it, and \
                          actors: [\"user\"] is the read that answers \"what did the human do while \
                          I was working\". An entry carries took_ms once the viewer has drawn the \
                          frame that showed its result, and detail: true adds the stage-by-stage \
                          breakdown of where that time went.",
            kind: Read,
            category: ToolCategory::BackgroundTasksAndActionLog,
            schema: object(
                &[
                    (
                        "since_revision",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description":
                                "Return entries written or changed after this revision. Defaults \
                                 to 0, the start of the log.",
                        }),
                    ),
                    (
                        "limit",
                        json!({
                            "type": "integer",
                            "minimum": 1,
                            "maximum": crate::mcp::read::ACTION_LOG_MAX_LIMIT,
                            "description":
                                "How many entries to return. Defaults to 200, capped at 1000; \
                                 truncated in the reply says there are more, and the last entry's \
                                 revision is where to continue from.",
                        }),
                    ),
                    (
                        "actors",
                        json!({
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": crate::action_log::Actor::ALL.map(|a| a.wire_name()),
                            },
                            "minItems": 1,
                            "description":
                                "Which actors' entries to return. Omit for all of them; an empty \
                                 array is refused, since it can return nothing by construction.",
                        }),
                    ),
                    (
                        "detail",
                        flag(
                            "Carry each entry's breakdown: the stages it spent its time in and \
                             what it said, in the order the Action Log panel draws them, with \
                             elsewhere_ms beside took_ms for the time no stage claimed. Off by \
                             default, since a breakdown is several times the size of the row it \
                             hangs off. The read this is for: find a slow row, then ask again \
                             with detail set and since_revision just below that row's revision. \
                             It reports what was recorded, which is what set_timing_detail \
                             decided at the time.",
                        ),
                    ),
                ],
                &[],
            ),
            examples: vec![
                example("Read the Action Log from its start", json!({})),
                example(
                    "Read what the person at the window did after revision 120",
                    json!({ "since_revision": 120, "actors": ["user"] }),
                ),
            ],
        },
        ToolSpec {
            name: "get_timing_detail",
            description: "Whether the viewer is recording the finer stages inside each \
                          operation: the Action Log toolbar's Detailed timing checkbox, wherever \
                          it was last left. Off by default, and it lives only as long as the \
                          session.",
            kind: Read,
            category: ToolCategory::BackgroundTasksAndActionLog,
            schema: object(&[], &[]),
            examples: vec![
                example("Read whether detailed timing is being recorded", json!({})),
            ],
        },
        ToolSpec {
            name: "get_window_layout",
            description: "Where the window is and how its panels are arranged, as one document — \
                          the layout file the Panels menu saves and the viewer reads at startup, \
                          which set_window_layout takes back unchanged. Beside it: the live \
                          window block (state, focus, scale factor, current position and sizes in \
                          physical pixels, and every monitor, the current one first) and one \
                          entry per panel saying whether it is open and whether it is the front \
                          tab of its node. The document's window section is the *normal* \
                          rectangle — what the window restores to — so it and the live block \
                          differ for a maximized window, on purpose.",
            kind: Read,
            category: ToolCategory::WindowAndPanels,
            schema: object(&[], &[]),
            examples: vec![
                example("Read the window's placement and the panel arrangement", json!({})),
            ],
        },
        ToolSpec {
            name: "get_image_detail_display",
            description: "What the Image Detail panel draws over its photograph: the feature \
                          overlay mode, the three filters on the features, show_all_measurements \
                          (whether every measurement with an endpoint in the image is drawn, or \
                          only the selected one and the focused item), show_all_edges (the \
                          same for the stored edges with a vertex in the image), \
                          show_edge_vertex_annotations (whether a drawn edge has the arrow of \
                          its tangent and the ticks of its flagged sides at each vertex, as \
                          the focused edge item always has), and \
                          the intrinsics layer with its own sub-toggles, as one document. These are scene-level \
                          controls rather than properties of any image, so they decide what a \
                          screenshot of the image_detail panel shows whichever camera image is \
                          selected.",
            kind: Read,
            category: ToolCategory::DisplayAndView,
            schema: object(&[], &[]),
            examples: vec![
                example("Read the Image Detail panel's controls", json!({})),
            ],
        },
        ToolSpec {
            name: "get_image_detail_view",
            description: "Where the Image Detail panel is looking: the camera image on screen, \
                          the zoom (1.0 is the whole photograph fitted to the panel), the \
                          rectangle of the photograph the panel shows in its own pixels, the \
                          panel's size in points, the photograph's size in pixels, the pyramid \
                          level the photograph is drawn at (0 is full resolution) and \
                          tiles_pending, how many visible tiles of that level are not drawn \
                          yet, which show coarser pixels or none. This is what the last drawn \
                          frame settled on, so it is what a screenshot of the panel would show \
                          — a select_camera_image sent a moment ago is not in it until the next \
                          frame. Wait for tiles_pending to be 0 before a screenshot whose \
                          pixels you mean to judge. Every field is null before the panel has \
                          drawn a photograph at all.",
            kind: Read,
            category: ToolCategory::DisplayAndView,
            schema: object(&[], &[]),
            examples: vec![
                example("Read where the Image Detail panel is looking", json!({})),
            ],
        },
        ToolSpec {
            name: "get_viewer_3d_display",
            description: "The 3D viewport's display controls, the checkboxes and sliders of its \
                          Display HUD, as one flat document named by the fields they are stored \
                          in: the layer toggles (show_points, show_camera_images, show_grid, \
                          show_points_at_infinity, show_target_indicator, \
                          show_all_measurements, show_all_edges, \
                          show_edge_vertex_annotations), the \
                          sizes (point_size_log2, infinity_point_px, length_scale), the patch \
                          sliders, patch_colour_correction (patches drawn in the common colour \
                          space), patch_view_direction (patches drawn at the brightness their \
                          view-direction terms predict from the 3D camera), maintain_z_up, the Advanced sliders, the Debug overlays \
                          (show_controls_help, show_fps, show_mcp_status_line) and tool, the \
                          tool strip's choice of what an unmodified left drag does (navigate or \
                          eraser_brush). These decide what a \
                          screenshot of the viewer_3d panel shows. The field of view is in \
                          get_scene's view block instead.",
            kind: Read,
            category: ToolCategory::DisplayAndView,
            schema: object(&[], &[]),
            examples: vec![
                example("Read the 3D Viewer's display controls", json!({})),
            ],
        },
        ToolSpec {
            name: "get_track_table_query",
            description: "The Track Table panel's query, as one document: bounds (the panel's \
                          minimum and maximum boxes, as find_points takes them), order_by (the \
                          sorted column, or null for point order), columns (the columns the \
                          query shows, the picture columns crop and patch among them), \
                          seen_in_selected_camera_image (the Seen in selected image box) and \
                          filter_3d (off, dim or hide: the Filter the 3D view box and its \
                          choice). The query applies to the reconstruction the panel shows, the \
                          selected one, whose label the reply gives as reconstruction_label, \
                          and is kept when another reconstruction is selected. It decides what a \
                          screenshot of the track_table panel shows, and with filter_3d which \
                          points the viewer_3d panel dims or hides. find_points with the same \
                          bounds and order_by returns the panel's rows.",
            kind: Read,
            category: ToolCategory::DisplayAndView,
            schema: object(&[], &[]),
            examples: vec![
                example("Read the Track Table panel's query", json!({})),
            ],
        },
        ToolSpec {
            name: "get_reconstruction_history",
            description: "One reconstruction's versions, oldest first: every edit anyone has \
                          made to it this session, with the sentence the edit recorded as each \
                          version's label and the time it was made. cursor names the version the \
                          viewer is showing, disk_serial the one its file holds (null when it \
                          came from no file), and dirty says the two differ. A version whose \
                          value the history budget released is listed with held: false: what \
                          happened there is still known, but the cursor can no longer go to it, \
                          and neither can jump_to_version.",
            kind: Read,
            category: ToolCategory::FilesAndVersions,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "List the reconstruction's versions and which one is shown",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "get_op_values",
            description: "What the run of an operation that made one version of one \
                          reconstruction reported, with its record of each point, camera image \
                          and camera asked about: \
                          for a version made by refine_all_normals, expand_all_track_views, \
                          prune_covered_observations, resect_camera_image, \
                          convert_to_patch_surfaces, drop_patch_surfaces, \
                          drop_colour_model, fill_surface_gaps, build_patch_cover, \
                          calibrate_colour_model or calibrate_uncalibrated_images, or by the menu \
                          entry for one of them. serial is the version the run made, op the operation, label the \
                          version's label and cursor the version the viewer shows. values is \
                          what the run's own reply carried: the values of the whole run, with \
                          only the count of entries of each value that has one per point, per image \
                          or per camera, and of \
                          the sites of fill_surface_gaps, which get_fill_surface_gaps_report \
                          reads, and the starts of build_patch_cover. points \
                          has one entry per point asked about, in the order asked: point as it \
                          was given, index, the point's index in the run's version, and records, \
                          its record in each value per point, by the value's name, null where \
                          the run reported nothing for the point. A bare index is one of the \
                          version at the cursor and is followed from there to the run's version; \
                          a pt3d_<hash>_<index> id is found in the run's version. camera_images \
                          has the same per camera image asked about, whose records are in the \
                          values per image: a bare index is one of the version at the cursor, \
                          and the image is found in the run's version by its name. \
                          camera_intrinsics has the same per camera intrinsics record, by its \
                          index in the run's version. An element that \
                          is not in the run's version has index and records null, and refused \
                          says why. Refused where no operation that reports values made the \
                          version, and, with an element asked about, where the history has \
                          released the version to keep within its memory budget. The values are session state, not \
                          saved with the reconstruction.",
            kind: Read,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    (
                        "serial",
                        json!({
                            "type": "string",
                            "description":
                                "Which version, spelled as get_reconstruction_history spells \
                                 it: \"v12\". Defaults to the newest version that an operation \
                                 which reports values made.",
                        }),
                    ),
                    (
                        "points",
                        json!({
                            "type": "array",
                            "maxItems": crate::mcp::read::MAX_LIMIT,
                            "description":
                                "The 3D points whose records to give. With no point, \
                                 camera image or camera asked about, only the values of the \
                                 whole run.",
                            "items": {
                                "description":
                                    "A bare index in the version at the cursor of \
                                     reconstruction_label, or a full pt3d_<hash>_<index> id.",
                                "anyOf": [
                                    { "type": "integer", "minimum": 0 },
                                    { "type": "string" },
                                ],
                            },
                        }),
                    ),
                    (
                        "camera_images",
                        json!({
                            "type": "array",
                            "maxItems": crate::mcp::read::MAX_LIMIT,
                            "description": "The camera images whose records to give.",
                            "items": camera_image_schema(),
                        }),
                    ),
                    (
                        "camera_intrinsics_indexes",
                        json!({
                            "type": "array",
                            "maxItems": crate::mcp::read::MAX_LIMIT,
                            "description":
                                "The camera intrinsics records whose records of the run to \
                                 give, each by its index in the run's version.",
                            "items": { "type": "integer", "minimum": 0 },
                        }),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Read what the newest run reported for two points",
                    json!({ "reconstruction_label": DINO, "points": [12, 40] }),
                ),
                example(
                    "Read the values of the run that made version v3",
                    json!({ "reconstruction_label": DINO, "serial": "v3" }),
                ),
            ],
        },
        ToolSpec {
            name: "get_fill_surface_gaps_report",
            description: "The report of the latest fill_surface_gaps run (or Scene panel Fill \
                          Surface Gaps...) that made the version one reconstruction is at or a \
                          version it descends from: how to find the points the run added, \
                          which carry no mark in the reconstruction. version is the version \
                          the run made and cursor the one the viewer shows. The counts are \
                          the run's: points_at_infinity, unmeasured_points, candidate_pairs, \
                          refusals (the pairs that are no site, by the first test each \
                          failed), sites, accepted, dropped, drops (the sites whose fill-in \
                          was not written, by reason) and agreeing_with_both, the fill-ins \
                          within noise_bar_sigmas of both neighbours. fill_ins lists the \
                          fill-ins still in the version at the cursor, the one that agrees \
                          worst with a neighbour first: by worst_abs_z descending, then by \
                          point index, those with no agreement on either side last. Each has \
                          point and point_id as select_point takes them, its neighbours \
                          (null for one deleted since), the centre and half_extent its site \
                          placed it at, the gap_px between the neighbours' surfaces there, its \
                          views, added_by_search, included_share and moved_half_extents, and \
                          agreement, one entry per neighbour, null where they overlap too \
                          little, else parallax_px (its median distance from the neighbour's \
                          surface as pixels of parallax), z (that distance over its noise) \
                          and texels. Indexes are those of the version at the cursor, \
                          followed there from the run's version, so a fill-in deleted since \
                          is left out and fill_ins_at_cursor counts the ones that remain. \
                          Refused where no such run exists: none ran this session, the run \
                          was undone, or it wrote no fill-in. The reports are session state, \
                          not saved with the reconstruction.",
            kind: Read,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    (
                        "offset",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description":
                                "How many fill-ins, in worst-first order, to skip. Defaults to 0.",
                        }),
                    ),
                    (
                        "limit",
                        json!({
                            "type": "integer",
                            "minimum": 1,
                            "maximum": crate::mcp::read::MAX_LIMIT,
                            "description":
                                "How many fill-ins to return, and how many dropped sites with \
                                 include_dropped. Defaults to 50, capped at 500.",
                        }),
                    ),
                    (
                        "include_dropped",
                        json!({
                            "type": "boolean",
                            "description":
                                "Also list, as dropped_sites, the sites whose fill-in was not \
                                 written, in site order: neighbours, centre, half_extent, \
                                 gap_px, outcome (the drop's name) and reason (its sentence). \
                                 Defaults to false.",
                        }),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Read the last fill_surface_gaps run's counts and its 10 fill-ins that agree worst with a neighbour",
                    json!({ "reconstruction_label": DINO, "limit": 10 }),
                ),
            ],
        },
        ToolSpec {
            name: "get_bench",
            description: "The bench beside one reconstruction: every item on it by label, with its \
                          kind (track or annotation), for a track the stage it is at, the point it \
                          came from where it came from one and its observation and verdict counts, \
                          for an annotation its annotation_kind (distance or edge), origin (the \
                          stored row its commit would replace, or null), label and its counts of \
                          vertices and of the camera_images they are in, with placed_endpoints, how \
                          many of its two endpoints are placed, for a distance, and focused_item: \
                          the focused item's label when it is on this bench, else null. The bench is \
                          a place beside the reconstruction rather than part of it — nothing on it \
                          is saved, and a commit is how it reaches the file.",
            kind: Read,
            category: ToolCategory::Bench,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "List every item on the reconstruction's bench",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "get_bench_track",
            description: "One track on the bench, as its Track View table: the stage and its \
                          data (at the track stage, the patch frame in get_point's shape, \
                          whose normal is the one tilt_bench_patch takes, and \
                          stage_data.bitmap_pending, true while the bitmap waits to be \
                          rendered again after its reference row was unpinned, and \
                          stage_data.patch_surface, the patch surface a commit writes as \
                          {status, included_texels}, null where it writes none), \
                          masked_plane_cells, the cells of the track's last masked_plane_normal \
                          that Track View draws in its rows' Heights column, as \
                          {cells_per_side, height_scale, \
                          observations: [{observation, camera_image, matched_cells}]} with one \
                          entry per row that draws cells, null where it draws none, the point \
                          it came from, the thresholds, the observations selected in Track \
                          View (selected_observations, which select_bench_observations sets; \
                          empty on a track that is not focused), and every observation with what put it \
                          there, the verdict on it, where it sits and whatever each stage has \
                          measured about it. The measurements are kept evaluated: every change \
                          to the track, its max_shift_px bar among them since that is the radius \
                          each peak is looked for within, or to the reconstruction under it \
                          evaluates it again on a worker, with no call to ask for it. evaluation.state says which numbers these are: current \
                          when they are the evaluation of the track as it stands, evaluating \
                          when an evaluation of the current inputs is running or about to start \
                          (evaluation.running says which) and the numbers are the previous \
                          evaluation's, so read again until it says current; refused or failed \
                          with evaluation.reason when the \
                          track cannot be evaluated as it stands. An observation's pixel is where it sits whether or \
                          not anything has measured it: the track-stage keypoint, else the \
                          refined cluster position, else the seed it was proposed at. So a \
                          observation a search has just added says where it is without being \
                          evaluated first. An observation is addressed by its position in the \
                          list. Observations are appended and no bench step renumbers them, so \
                          an index read here still names the same observation after a verdict \
                          or a fit; delete_camera_image is the one call that renumbers them, \
                          since it renumbers the images they are in. A cluster-stage zncc is the \
                          member's ZNCC with the reference's template. A track-stage plain_zncc \
                          is the row's windowed ZNCC with the track's stored patch bitmap over \
                          the samples both have, 1 on the row the bitmap is rendered from, and \
                          null with a reason where the track has no bitmap yet or the pair could \
                          not be read; blur_matched_zncc is the same read blur-matched (below), \
                          and the min_zncc bars judge the blur-matched one. (The track block names no \
                          field a bare zncc: its readings against the bitmap are plain_zncc, \
                          plain_zncc_middle and plain_zncc_grid, and blur_matched_zncc, \
                          blur_matched_zncc_middle and blur_matched_zncc_grid; what is said \
                          below of the cluster block's zncc, zncc_middle and zncc_grid holds for \
                          the track block's plain and blur-matched ones.) Both blocks carry a middle reading beside \
                          the whole-patch one (zncc_middle at the cluster stage, \
                          plain_zncc_middle and blur_matched_zncc_middle at the track stage): \
                          the same samples correlated over only the \
                          middle square of the patch, half its width (rows and columns R/4 to \
                          R - R/4 of the patch grid, R being its size, given below). A high \
                          zncc with a low zncc_middle is an agreement \
                          carried by the parts of the patch away from the pixel, such as a \
                          background behind a small near object, the far side of a depth edge, \
                          or a texture that repeats along the epipolar line. zncc_middle is null \
                          where zncc is, where the middle is flat, and on a track read back \
                          from a committed point before it is evaluated. Both blocks also carry \
                          zncc_grid: the same samples correlated over each cell of a three by \
                          three split of the patch (cut at R/3 and R - R/3), every pixel \
                          weighted equally, as three rows of three from the top-left, in the \
                          layout the patch tile is drawn in. It says where in the patch an \
                          agreement or a disagreement is; a cell is null where the patch is flat \
                          over it, and the grid is null where zncc is. \
                          zncc_self_similarity_radius is how far, in grid px, \
                          the tile can slide over itself and still match itself as well \
                          as a true match between two views would: the semi-major axis of the \
                          ellipse with the same second moments per unit area about the true position \
                          as the shifts where its ZNCC against itself, interpolated bilinearly \
                          between whole-pixel shifts, is at or above that level; under 1 on a \
                          corner or busy texture, and 3 meaning 3 or more, on a straight edge \
                          or a flat patch. zncc_self_similarity_radius_middle and \
                          zncc_self_similarity_radius_grid read the middle square and each cell \
                          of the same split the same way. zncc_self_similarity_surface is the \
                          tile's ZNCC against itself at every shift of the 7 x 7 square, seven \
                          rows of seven from (dx, dy) = (-3, -3), 1 at the centre and null where \
                          the tile is flat, and zncc_self_similarity_tolerance the ZNCC deficit \
                          the tile was judged by, so the region is the surface at or above \
                          1 - tolerance. zncc_self_similarity_ellipse and \
                          zncc_self_similarity_ellipse_middle are that region's ellipse for the \
                          whole tile and its middle, as grid_px in patch-grid px (x right, y \
                          down): at the track stage the grid of the reconstruction's patch \
                          resolution R, which stage_data reports as patch_resolution, and at the \
                          cluster stage the refinement kernel's grid; image_px in the \
                          photograph's px (x right, y down; null where the tile's centre does \
                          not project); and patch, along the patch's u and v, as {kind, unit, \
                          ellipse} with kind length and unit the reconstruction's \
                          world_space_unit (null for scene units, where the file names none), \
                          or kind angle and unit deg for a patch at infinity; patch is null \
                          at the cluster stage. Each ellipse is {axes, axes_is_at_least, \
                          major_angle, matrix}: axes [semi-major, semi-minor], each capped at 3 \
                          in grid_px, which the other units map; axes_is_at_least true per axis where the true length may be \
                          larger, because the region runs off the square searched, a shift with \
                          no reading beside it could hide more of it, or the length reached the \
                          largest radius searched; major_angle the major axis's angle in \
                          radians in [0, pi) from the frame's first axis towards its second, \
                          null for a circle; and matrix the 2 x 2 matrix E, with d^T E^-1 d = 1 \
                          on the ellipse. zncc_self_similarity_ellipse_grid gives each cell's \
                          ellipse in grid px, three rows of three, null for a cell with no \
                          reading. The \
                          self-similarity fields are \
                          null where the tile could not be read. Each observation also carries \
                          patch_jacobian and patch_zoom, the geometry of the patch in its \
                          photograph, which needs no photograph and is reported whatever the \
                          evaluation says. patch_jacobian is [[dx/dcol, dx/drow], [dy/dcol, \
                          dy/drow]] at the patch's centre, in photograph px per patch-grid px \
                          at R, the grid the shift and the grid_px ellipses are in. patch_zoom \
                          is [least, most], patch-grid px per photograph px over the warp's \
                          two singular directions, the numbers the Zoom column prints; neither \
                          depends on the resolution Track View draws its tiles at. Both are \
                          read from the patch re-anchored where the observation sits, the \
                          patch frame the tile is rendered through. Both are null at the \
                          cluster stage, on a track with no patch yet, for an observation with \
                          nothing saying where it sits, and for a patch whose centre is behind \
                          the camera or outside the camera model's domain; a tile whose middle \
                          is off the photograph still has both. patch_zoom is null as well for \
                          a patch seen edge on, whose smaller singular value is at most 1e-9 of \
                          the larger. Each observation also carries sampler, the sampler its \
                          tile is rendered with by the evaluation, the stored bitmap and Track View: \
                          under the default sampler rule, anisotropic where the rule moves the \
                          view, because bilinear_mip would read its less compressed axis \
                          sampler_minor_axis_loss times too coarsely and that is at least the \
                          threshold 1.5 with the larger singular value at least sqrt 2, and \
                          bilinear_mip otherwise; both are read from patch_jacobian and are null \
                          where it is, and sampler_minor_axis_loss is null as well where it is \
                          not finite. Each observation also carries colour_residual, \
                          what its view shows of the patch less what the reconstruction's \
                          colour model predicts for it, in stops (a factor of two in light), \
                          positive where it is brighter: level_stops, the mean over the three \
                          colour channels; chroma_stops, how far the channels depart from it; \
                          level_uncertainty_stops and chroma_uncertainty_stops, the size \
                          expected of each in a view the model describes; and stops_rgb, the \
                          value per channel. It is taken against the in observations, so it is \
                          smaller at a track of few of them; no bar judges it. It is null for a \
                          view with none (its image is not calibrated, as get_colour_records \
                          says, fewer than two in observations are of calibrated images, or no \
                          texel of the patch could be compared), at the cluster stage, and \
                          until an evaluation has read it. A track-stage \
                          observation the last \
                          fit kept at its seed carries walked_px (how far the fit wanted to move \
                          it), walked_to (the pixel it would have reached), walked_blur_matched_zncc \
                          (the blur-matched ZNCC of the tile there with the stored bitmap, the \
                          score the bars judge, beside the row's own blur_matched_zncc read at \
                          the seed), walked_blur_matched_zncc_middle and \
                          walked_blur_matched_zncc_grid (the parts' readings there), and \
                          walked_plain_zncc, walked_plain_zncc_middle and \
                          walked_plain_zncc_grid, the same read plain; \
                          sight_bench_observation with walked_to as the pixel accepts the walk. \
                          A track-stage observation carries clamped_at_reach, true where the last \
                          fit took the keypoint the step through the track's measured surface \
                          held at its one grid px reach. \
                          A track-stage observation also carries the reference view's readings: \
                          viewing_angle_deg, the angle between the patch's normal and the \
                          direction to the camera at the keypoint (0 facing the patch, 90 edge \
                          on); tilt_direction_deg, the direction in the patch's plane, in \
                          degrees from u towards v, that the ray from the camera leans along \
                          and the view foreshortens the patch along (null within 0.1 degrees of \
                          facing); coverage, the share of the R x R tile's samples on the \
                          photograph; and clipped_share, the share of the photograph's pixels \
                          inside the tile's outline that are 255 in any colour channel. \
                          An in observation also carries pair_zncc, the median of its pairwise \
                          ZNCCs with the other in observations from member coherence's matrix; \
                          pair_zncc_grid, per ninth of the tile, the median over the others of \
                          the pair's ZNCC there; cell_deficit, the most its pair_zncc_grid falls \
                          below the track's typical agreement (the median over the in \
                          observations whose tile covers the ninth) in a ninth where that \
                          typical agreement is at least 0.5 and its own tile holds texture \
                          and lies wholly on the photograph; and reference_view, the \
                          reference-view \
                          rule's decision. The rule gives each row a cost in grid px, its \
                          self-similarity radius r, times 1.5 where r reads at the largest \
                          radius searched (3 grid px, a lower bound), times the angle factor \
                          1 + 0.25 tan(theta), theta its viewing angle, times four \
                          penalties that are 1 inside their band (agreement, for a pair ZNCC more than 0.15 below \
                          the best; cells, for a cell deficit over 0.3; coverage, under 0.99; \
                          clipped, over 0.05 plus the track's clipping allowance, \
                          clipped_allowance below), and \
                          picks the lowest cost. A row with no tile, \
                          under 0.9 coverage, or a viewing angle of 90 degrees or more (edge \
                          on or from behind) is never picked. The fields: \
                          is_reference; cost, in grid px; cost_ratio, its cost over the \
                          pick's; terms, {radius, radius_read (whether r is the row's own \
                          radius), capped_radius (1.5 where r reads at the cap, else 1), \
                          angle, agreement, cells, coverage, clipped, clipped_allowance (the \
                          share of every row's clipped share the clipping penalty does not \
                          charge: the excess of the median row's clipped share over 0.05, \
                          in full once that median reaches 0.15 and scaled down below it)}; \
                          costliest_term, the term that adds most to its cost over the pick's \
                          (sharpness, capped_radius, angle, agreement, cells, coverage or \
                          clipped; null for the pick and a row left out); excluded_by, why the rule left the row \
                          out (no_tile, coverage, back_facing) or null. These are null on an \
                          out observation, which the rule does not \
                          consider. stage_data.reference_observation is the index of the \
                          reference in use, the row the stored bitmap is rendered from, null \
                          for a track with no bitmap or a bitmap that is the render of no row \
                          (a mean of the views an older file stores, one stored before the \
                          reference was recorded, or the render of an observation since \
                          removed from the point); such a bitmap is rendered from the rule's \
                          pick, which becomes the reference, at the first evaluation that \
                          renders where the rule picks a row, whatever the pins, and stays \
                          where the rule picks none; \
                          has_bitmap says whether there is a bitmap, and bitmap_for_judging \
                          whether it was rendered only so the bars can score the rows of a \
                          track whose in rows give no bitmap (fewer than two carry a \
                          keypoint, or the rule finds none eligible): from the rule's pick \
                          among every row with a keypoint, naming no row, never committed, \
                          and replaced by the next evaluation once the in rows give one; \
                          where the rule finds no row eligible there is none. \
                          stage_data.reference_view_observation is the index of the row the \
                          rule picked from the current readings, or null. While the reference's \
                          row is pinned every render renders from it, whichever row the rule \
                          picks, so the two can differ; a track put on the bench from a point \
                          has every row pinned. Unpinning the reference's row hands the \
                          reference to the rule's pick at the next render, so the two also \
                          differ between that unpin and the render, while no row is scored \
                          against the bitmap kept until then (each row's reason says so), and \
                          where the pick alternated between rows within one evaluation. \
                          set_bench_track_reference makes a row the reference and pins it. \
                          Beside plain_zncc, every track-stage observation with a score carries \
                          blur_matched_zncc, the same after the bitmap alone is blurred \
                          by a round Gaussian until its self-similarity semi-major axis reaches \
                          the row's semi-minor axis (at most 2 grid px), where that semi-minor \
                          axis is at least a quarter longer than the bitmap's semi-major axis, \
                          and plain_zncc where it is not, with blur_matched_zncc_middle and \
                          blur_matched_zncc_grid read against the same blurred bitmap (the \
                          plain ones where it is not blurred); bitmap_blur_sigma, the width of that \
                          blur in grid px, 0 where the pair was read plain; and \
                          sharper_than_bitmap, true where the row's tile is sharper than the \
                          bitmap along every direction (read plain; a candidate to replace the \
                          reference). The bitmap's own row reads 1 and is not computed. The \
                          min_zncc and min_zncc_middle bars, the cells' colours and the \
                          painting judge the blur-matched readings; the plain ones are shown \
                          beside them. A commit writes blur_matched_zncc as the observation's \
                          confidence, and a track put on the bench from a point carries that \
                          confidence as its blur_matched_zncc, with no plain_zncc, until the \
                          first evaluation. The keypoint \
                          localizer aligns every observation to the render of the track's \
                          reference observation, and seed_shift_px is how far the peak of that \
                          alignment sits from the observation's keypoint, 0 on the reference's \
                          own row; an observation with no seed_shift_px is one the localizer \
                          could not read, and its reason says why.",
            kind: Read,
            category: ToolCategory::Bench,
            schema: object(
                &[("track", bench_track_schema())],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Read the bench track `nose`: its stage, thresholds and observations",
                    json!({ "reconstruction_label": DINO, "track": "nose" }),
                ),
            ],
        },
    ]
}
