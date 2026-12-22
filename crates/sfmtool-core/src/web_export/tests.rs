// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use nalgebra::Vector3;
use ndarray::{Array2, Array4};
use serde_json::Value;

use super::atlas::AtlasLayout;
use super::*;
use crate::camera::image::ImageU8;
use crate::camera::CameraModel;
use crate::CameraIntrinsics;

/// A tile whose texel `(x, y)` is `[k, x, y]`, so every texel says where it
/// came from.
fn labelled_tile(k: usize, size: usize) -> Vec<u8> {
    (0..size)
        .flat_map(|y| (0..size).flat_map(move |x| [k as u8, x as u8, y as u8]))
        .collect()
}

fn texel(page: &atlas::RgbPage, x: usize, y: usize) -> [u8; 3] {
    let i = (y * page.width + x) * 3;
    [page.pixels[i], page.pixels[i + 1], page.pixels[i + 2]]
}

#[test]
fn tiles_land_in_their_cells_ringed_by_a_copy_of_their_edge() {
    let size = 4;
    let layout = AtlasLayout::new(5, size, 4096).unwrap();
    // Five tiles fit one page: three columns, two rows.
    assert_eq!((layout.cols, layout.rows_per_page, layout.tile), (3, 2, 6));
    assert_eq!(layout.page_count(), 1);
    assert_eq!(layout.page_dims(0), (18, 12));
    let pages = layout.pack(|k| labelled_tile(k, size));
    let page = &pages[0];
    for k in 0..5 {
        let cell = layout.place(k);
        assert_eq!(cell.page, 0);
        let (x0, y0) = layout.origin(cell.cell);
        assert_eq!((x0, y0), ((k % 3) * 6, (k / 3) * 6));
        // The tile itself, one texel in.
        for y in 0..size {
            for x in 0..size {
                assert_eq!(
                    texel(page, x0 + 1 + x, y0 + 1 + y),
                    [k as u8, x as u8, y as u8]
                );
            }
        }
        // The border repeats the nearest edge texel, corners included.
        assert_eq!(texel(page, x0, y0), [k as u8, 0, 0]);
        assert_eq!(texel(page, x0 + 5, y0), [k as u8, 3, 0]);
        assert_eq!(texel(page, x0, y0 + 5), [k as u8, 0, 3]);
        assert_eq!(texel(page, x0 + 5, y0 + 5), [k as u8, 3, 3]);
        assert_eq!(texel(page, x0 + 2, y0), [k as u8, 1, 0]);
        assert_eq!(texel(page, x0, y0 + 3), [k as u8, 0, 2]);
    }
    // The cell no tile uses stays black.
    assert_eq!(texel(page, 13, 7), [0, 0, 0]);
}

#[test]
fn a_set_larger_than_a_page_overflows_onto_more_pages() {
    // A 32-texel page holds five 6-texel tiles a side, 25 a page.
    let layout = AtlasLayout::new(60, 4, 32).unwrap();
    assert_eq!((layout.cols, layout.rows_per_page), (5, 5));
    assert_eq!(layout.per_page(), 25);
    assert_eq!(layout.page_count(), 3);
    assert_eq!(layout.page_dims(0), (30, 30));
    assert_eq!(layout.page_dims(1), (30, 30));
    // The last page holds ten, two rows.
    assert_eq!(layout.page_dims(2), (30, 12));
    assert_eq!(layout.place(24), atlas::AtlasCell { page: 0, cell: 24 });
    assert_eq!(layout.place(25), atlas::AtlasCell { page: 1, cell: 0 });
    assert_eq!(layout.place(59), atlas::AtlasCell { page: 2, cell: 9 });
    let pages = layout.pack(|k| labelled_tile(k, 4));
    assert_eq!(pages.len(), 3);
    let (x0, y0) = layout.origin(9);
    assert_eq!(texel(&pages[2], x0 + 1, y0 + 1), [59, 0, 0]);
    // A tile larger than the page does not lay out.
    assert!(AtlasLayout::new(1, 40, 32).is_none());
    assert!(AtlasLayout::new(0, 4, 32).is_none());
}

#[test]
fn a_page_encodes_as_a_jpeg_of_its_size() {
    let layout = AtlasLayout::new(3, 8, 4096).unwrap();
    let pages = layout.pack(|k| labelled_tile(k, 8));
    let bytes = pages[0].to_jpeg(85).unwrap();
    let decoded = image::load_from_memory(&bytes).unwrap();
    assert_eq!(
        (decoded.width() as usize, decoded.height() as usize),
        layout.page_dims(0)
    );
    // Every texel keeps its own chroma.
    assert_eq!(
        crate::camera::image::test_support::jpeg_component_sampling(&bytes),
        [(1, 1); 3]
    );
    // A page whose pixels do not fit its size is refused, not a panic.
    for (dw, dh, extra) in [(0, 0, 1), (0, 0, -1), (1, 0, 0), (0, 1, 0)] {
        let mut page = pages[0].clone();
        page.width += dw;
        page.height += dh;
        if extra > 0 {
            page.pixels.push(0);
        } else if extra < 0 {
            page.pixels.pop();
        }
        assert!(
            matches!(page.to_jpeg(85), Err(image::ImageError::Parameter(_))),
            "{dw} {dh} {extra}"
        );
    }
    let empty = RgbPage {
        width: 0,
        height: 0,
        pixels: Vec::new(),
    };
    assert!(matches!(
        empty.to_jpeg(85),
        Err(image::ImageError::Parameter(_))
    ));
    // A quality outside 1 to 100 is refused, not clamped.
    for quality in [0, 101] {
        assert!(
            matches!(
                pages[0].to_jpeg(quality),
                Err(image::ImageError::Parameter(_))
            ),
            "quality {quality}"
        );
    }
}

fn image_looking_down_minus_z() -> crate::SfmrImage {
    // Identity pose: the camera sits at the origin looking down world -Z.
    crate::SfmrImage {
        name: "a.jpg".into(),
        camera_index: 0,
        quaternion_wxyz: nalgebra::UnitQuaternion::identity(),
        translation_xyz: Vector3::zeros(),
        intrinsic_adjustment: Default::default(),
        readings: None,
    }
}

fn grid_point(grid: &LensGrid, i: usize) -> Vector3<f64> {
    Vector3::new(
        grid.positions[i * 3],
        grid.positions[i * 3 + 1],
        grid.positions[i * 3 + 2],
    )
}

#[test]
fn a_pinhole_lens_grid_is_the_flat_far_plane() {
    let camera = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 100.0,
            focal_length_y: 100.0,
            principal_point_x: 50.0,
            principal_point_y: 40.0,
        },
        width: 100,
        height: 80,
        rolling_shutter: None,
    };
    let grid = lens_grid(
        &image_looking_down_minus_z(),
        &camera,
        &Point3::origin(),
        2.0,
    );
    assert_eq!(grid.size, 2);
    for i in 0..4 {
        // Every corner on the plane two units out.
        assert!((grid_point(&grid, i).z + 2.0).abs() < 1e-12);
    }
    // Top-left is up and to the left; x and y reach half the image over f.
    let top_left = grid_point(&grid, 0);
    assert!((top_left.x + 1.0).abs() < 1e-12 && (top_left.y - 0.8).abs() < 1e-12);
}

#[test]
fn a_fisheye_lens_grid_bends_onto_the_frustum_sphere() {
    let camera = CameraIntrinsics {
        model: CameraModel::EquidistantFisheye {
            focal_length: 30.0,
            principal_point_x: 50.0,
            principal_point_y: 50.0,
        },
        width: 100,
        height: 100,
        rolling_shutter: None,
    };
    let centre = Point3::new(1.0, 2.0, 3.0);
    let grid = lens_grid(&image_looking_down_minus_z(), &camera, &centre, 2.0);
    assert_eq!(grid.size, LENS_GRID_SIZE);
    let apex = Vector3::new(-1.0, -2.0, -3.0);
    let n = LENS_GRID_SIZE * LENS_GRID_SIZE;
    for i in 0..n {
        // Every vertex is one frustum length from the camera, relative to the
        // scene centre.
        assert!(((grid_point(&grid, i) - apex).norm() - 2.0).abs() < 1e-9);
    }
    // Not a plane: the middle of the grid is farther out along the axis than
    // a corner, which is off to the side.
    let depth = |i: usize| -(grid_point(&grid, i) - apex).z;
    assert!(depth(n / 2) > depth(0) + 0.5);
}

/// The demo reconstruction moved far from the origin, with patch frames and
/// bitmaps on every point but the last, and thumbnails.
fn far_demo(points: usize) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(points);
    let shift = Vector3::new(4.0e6, -3.0e6, 250.0);
    for point in &mut recon.point_set.points {
        point.position += shift;
    }
    for image in &mut recon.image_set.images {
        let centre = image.camera_center().coords + shift;
        image.translation_xyz = -(image.quaternion_wxyz * centre);
    }
    let mut u = Array2::<f32>::zeros((points, 3));
    let mut v = Array2::<f32>::zeros((points, 3));
    let mut bitmaps = Array4::<u8>::zeros((points, 8, 8, 4));
    for p in 0..points - 1 {
        u[[p, 0]] = 0.01;
        v[[p, 1]] = 0.01;
        bitmaps
            .index_axis_mut(ndarray::Axis(0), p)
            .fill(10 + (p % 200) as u8);
    }
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(bitmaps));
    let n = recon.image_set.images.len();
    recon.image_set.thumbnails_y_x_rgb = Some(Arc::new(Array4::from_elem(
        (n, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3),
        90,
    )));
    recon
}

/// `build_web_export` through a cache of its own that keeps nothing, the
/// least a caller can pass.
fn build_export(
    recon: &SfmrReconstruction,
    options: &WebExportOptions,
) -> Result<WebExport, WebExportError> {
    let photographs = PhotographCache::new(crate::camera::PhotographCacheOptions {
        budget_bytes: 0,
        ..Default::default()
    });
    build_web_export(recon, options, &photographs, &Progress::none())
}

fn scene_of(export: &WebExport) -> Value {
    assert_eq!(export.files[0].name, "scene.json");
    serde_json::from_slice(&export.files[0].bytes).unwrap()
}

/// The `name` array of a byte block, as f32 or u32 values.
fn array_bytes<'a>(scene: &Value, block: &'a [u8], arrays: &str, name: &str) -> (&'a [u8], usize) {
    let entry = &scene_path(scene, arrays)[name];
    let offset = entry["offset"].as_u64().unwrap() as usize;
    let count = entry["count"].as_u64().unwrap() as usize;
    let components = entry["components"].as_u64().unwrap() as usize;
    let width = match entry["type"].as_str().unwrap() {
        "f32" | "u32" => 4,
        "u16" => 2,
        _ => 1,
    };
    assert_eq!(offset % 4, 0, "{name} starts on a 4-byte boundary");
    (&block[offset..offset + count * components * width], count)
}

fn scene_path<'a>(scene: &'a Value, path: &str) -> &'a Value {
    path.split('.').fold(scene, |v, key| &v[key])
}

fn decode(scene: &Value, key: &str) -> Vec<u8> {
    base64::engine::general_purpose::STANDARD
        .decode(scene[key].as_str().unwrap())
        .unwrap()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
fn point_arrays_sit_at_their_offsets_and_positions_shift_back_to_the_file() {
    let recon = far_demo(50);
    let export = build_export(&recon, &WebExportOptions::default()).unwrap();
    let scene = scene_of(&export);
    let block = decode(&scene, "points_b64");
    let centre: Vec<f64> = scene["center"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(centre[0] > 3.0e6, "the centre carries the offset, in f64");

    let (bytes, count) = array_bytes(&scene, &block, "points.arrays", "position");
    assert_eq!(count, 50);
    let positions = f32s(bytes);
    for (p, point) in recon.point_set.points.iter().enumerate() {
        for axis in 0..3 {
            let back = positions[p * 3 + axis] as f64 + centre[axis];
            // Relative to the centre, a few units fit f32 to about 1e-6.
            assert!(
                (back - point.position[axis]).abs() < 1e-5,
                "point {p} axis {axis}"
            );
        }
    }

    // Every point but the last has a patch; the last reads "none".
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "patch_cell");
    let cells: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert_eq!(cells[0], 0);
    assert_eq!(cells[48], 48);
    assert_eq!(cells[49], u32::MAX);
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "color_w");
    assert!(
        bytes.as_chunks::<4>().0.iter().all(|c| c[3] == 1),
        "every point is finite"
    );
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "observations");
    let first = u16::from_le_bytes([bytes[0], bytes[1]]);
    assert_eq!(first as u32, recon.point_set.observation_counts[0]);
    assert_eq!(scene["points"]["with_patch"], 49);
    assert!(scene["points"]["arrays"].get("source_index").is_none());

    // One file per atlas page, named as scene.json names them.
    let names: Vec<&str> = export.files.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["scene.json", "patches-0.jpg", "thumbs-0.jpg"]);
    assert_eq!(
        scene["atlases"]["patches"]["pages"][0]["file"],
        "patches-0.jpg"
    );
    assert_eq!(scene["atlases"]["patches"]["size"], 8);
    assert_eq!(export.report.thumbnails.file, 8);
    assert_eq!(scene["cameras"][3]["thumb"], serde_json::json!([0, 3]));

    // The frustum grids decode to vertices around the camera centres.
    let grids = decode(&scene, "frustums_b64");
    let (bytes, count) = array_bytes(&scene, &grids, "frustum_arrays", "vertex");
    assert_eq!(count, 8 * 4, "eight pinhole cameras, four corners each");
    let vertices = f32s(bytes);
    let camera = &scene["cameras"][0];
    let apex: Vec<f64> = camera["center"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let first = camera["grid"][0].as_u64().unwrap() as usize;
    let d = (0..3)
        .map(|a| (vertices[first * 3 + a] as f64 - apex[a]).powi(2))
        .sum::<f64>()
        .sqrt();
    let length = scene["frustum_length"].as_f64().unwrap();
    assert!(
        d >= length * 0.999,
        "a corner is at least the frustum length out"
    );
}

#[test]
fn a_point_at_infinity_keeps_its_stored_patch_and_one_without_is_a_splat() {
    // Point 2 is a direction with a patch; point 9, the last, a direction
    // without one (far_demo gives the last point no frame or bitmap).
    let mut recon = far_demo(10);
    for p in [2, 9] {
        let point = &mut recon.point_set.points[p];
        point.position = nalgebra::Point3::new(0.6, 0.0, 0.8);
        point.w = 0.0;
    }
    let export = build_export(&recon, &WebExportOptions::default()).unwrap();
    let scene = scene_of(&export);
    let block = decode(&scene, "points_b64");
    assert_eq!(scene["points"]["at_infinity"], 2);
    assert_eq!(scene["points"]["with_patch"], 9);

    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "patch_cell");
    let cells: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert_eq!(cells[2], 2, "the direction's patch has its own cell");
    assert_eq!(cells[9], u32::MAX);
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "patch_u");
    let u = f32s(bytes);
    assert_eq!(u[2 * 3..3 * 3], [0.01, 0.0, 0.0], "its frame as stored");
    assert_eq!(u[9 * 3..10 * 3], [0.0; 3]);
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "position");
    assert_eq!(
        f32s(bytes)[2 * 3..3 * 3],
        [0.6, 0.0, 0.8],
        "a direction as it is"
    );
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "color_w");
    assert_eq!(bytes[2 * 4 + 3], 0, "marked as a direction");
}

/// Each object of `value` with its keys sorted, at every depth.
fn keys_sorted(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.keys().zip(map.keys().skip(1)).all(|(a, b)| a < b) && map.values().all(keys_sorted)
        }
        Value::Array(items) => items.iter().all(keys_sorted),
        _ => true,
    }
}

#[test]
fn scene_json_has_the_keys_of_every_object_sorted() {
    let recon = far_demo(12);
    let options = WebExportOptions {
        thumbnails: false,
        ..WebExportOptions::default()
    };
    let export = build_export(&recon, &options).unwrap();
    // Read back in the order the file holds the keys, which is the order the
    // writer wrote them in this build, where an object keeps its insertion
    // order; the scene is built with "format" first, which sorts after
    // "atlases" and "cameras".
    let scene = scene_of(&export);
    assert_eq!(scene.as_object().unwrap().keys().next().unwrap(), "atlases");
    assert!(keys_sorted(&scene));
}

#[test]
fn max_points_keeps_the_most_observed_and_records_where_they_came_from() {
    let mut recon = far_demo(40);
    let counts = &recon.point_set.observation_counts;
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_by_key(|&p| (std::cmp::Reverse(counts[p]), p));
    let mut expected: Vec<u32> = order[..10].iter().map(|&p| p as u32).collect();
    expected.sort_unstable();
    recon.point_set.patch_bitmaps_y_x_rgba = None;
    recon.point_set.patch_u_halfvec_xyz = None;
    recon.point_set.patch_v_halfvec_xyz = None;
    let options = WebExportOptions {
        max_points: Some(10),
        thumbnails: false,
        ..WebExportOptions::default()
    };
    let export = build_export(&recon, &options).unwrap();
    let scene = scene_of(&export);
    assert_eq!(scene["points"]["count"], 10);
    assert_eq!(scene["points"]["left_out"], 30);
    let block = decode(&scene, "points_b64");
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "source_index");
    let indexes: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert_eq!(indexes, expected);
    assert_eq!(
        export.files.len(),
        1,
        "no patches, no thumbnails: scene.json alone"
    );
    assert!(scene["atlases"]["patches"].is_null());
    assert!(scene["cameras"][0].get("thumb").is_none());
}

#[test]
fn patch_size_resamples_the_tiles() {
    let recon = far_demo(10);
    let options = WebExportOptions {
        patch_size: Some(4),
        ..WebExportOptions::default()
    };
    let export = build_export(&recon, &options).unwrap();
    let scene = scene_of(&export);
    assert_eq!(scene["atlases"]["patches"]["size"], 4);
    assert_eq!(scene["atlases"]["patches"]["tile"], 6);
    assert_eq!(export.report.patch_size, 4);
}

#[test]
fn start_image_opens_through_that_camera_and_an_unknown_one_is_refused() {
    let recon = far_demo(20);
    let options = WebExportOptions {
        start_image: Some("image_002.jpg".into()),
        ..WebExportOptions::default()
    };
    let scene = scene_of(&build_export(&recon, &options).unwrap());
    assert_eq!(scene["view"]["start_image"], "image_002.jpg");
    assert_eq!(scene["view"]["eye"], scene["cameras"][2]["center"]);

    let options = WebExportOptions {
        start_image: Some("nope.jpg".into()),
        ..WebExportOptions::default()
    };
    assert!(matches!(
        build_export(&recon, &options),
        Err(WebExportError::UnknownStartImage(_))
    ));
}

#[test]
fn many_patches_spill_onto_several_pages_and_the_report_counts_their_memory() {
    let recon = far_demo(120);
    let options = WebExportOptions {
        max_page_size: 50,
        thumbnails: false,
        ..WebExportOptions::default()
    };
    let export = build_export(&recon, &options).unwrap();
    let scene = scene_of(&export);
    // A 50-texel page holds five 10-texel tiles a side, 25 a page: 119 patches
    // take five pages.
    let pages = scene["atlases"]["patches"]["pages"].as_array().unwrap();
    assert_eq!(pages.len(), 5);
    let block = decode(&scene, "points_b64");
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "patch_cell");
    let cell = u32::from_le_bytes(bytes[30 * 4..31 * 4].try_into().unwrap());
    assert_eq!((cell >> 24, cell & 0x00ff_ffff), (1, 5));
    let decoded: u64 = pages
        .iter()
        .map(|p| p["width"].as_u64().unwrap() * p["height"].as_u64().unwrap() * 4)
        .sum();
    assert_eq!(export.report.decoded_atlas_bytes, decoded);
    assert!(export.report.warnings.is_empty());
}

/// The `patch_cell` array of an export, one entry per point written.
fn patch_cells(export: &WebExport) -> Vec<u32> {
    let scene = scene_of(export);
    let block = decode(&scene, "points_b64");
    let (bytes, _) = array_bytes(&scene, &block, "points.arrays", "patch_cell");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// A point has a patch frame when its `u` is nonzero, whatever its `v`, the
/// rule SfM Explorer's surfels follow ([`patch_frame_is_stored`]): a zero `u`
/// with a nonzero `v` is a splat, and a nonzero `u` with a zero `v` a patch.
#[test]
fn a_point_has_a_patch_frame_when_its_u_is_nonzero() {
    // far_demo gives the last point, 6, no frame or bitmap.
    let mut recon = far_demo(7);
    let u = recon.point_set.patch_u_halfvec_xyz.as_mut().unwrap();
    u.row_mut(1).fill(0.0);
    let v = recon.point_set.patch_v_halfvec_xyz.as_mut().unwrap();
    v.row_mut(4).fill(0.0);
    let u = recon.point_set.patch_u_halfvec_xyz.as_ref().unwrap();
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    let rule: Vec<bool> = (0..7)
        .map(|p| {
            patch_frame_is_stored([u[[p, 0]], u[[p, 1]], u[[p, 2]]])
                && patch_bitmap_is_stored(bitmaps.index_axis(ndarray::Axis(0), p))
        })
        .collect();
    let options = WebExportOptions {
        thumbnails: false,
        ..WebExportOptions::default()
    };
    let export = build_export(&recon, &options).unwrap();
    let drawn: Vec<bool> = patch_cells(&export)
        .iter()
        .map(|&c| c != u32::MAX)
        .collect();
    assert_eq!(drawn, [true, false, true, true, true, true, false]);
    assert_eq!(drawn, rule, "the export follows the shared rule");
    assert_eq!(export.report.patches, 5);
}

/// A per-point column that is not parallel to the points is refused with an
/// error naming it, rather than indexed past its end.
#[test]
fn a_column_not_parallel_to_the_points_is_refused_naming_it() {
    type Spoil = fn(&mut SfmrReconstruction);
    let cases: [(&str, Spoil, &str); 7] = [
        (
            "short u",
            |r| r.point_set.patch_u_halfvec_xyz = Some(Array2::zeros((3, 3))),
            "patch_u_halfvec_xyz has shape [3, 3], not [5, 3]",
        ),
        (
            "short v",
            |r| r.point_set.patch_v_halfvec_xyz = Some(Array2::zeros((4, 3))),
            "patch_v_halfvec_xyz has shape [4, 3], not [5, 3]",
        ),
        (
            "u without v",
            |r| r.point_set.patch_v_halfvec_xyz = None,
            "patch_u_halfvec_xyz and patch_v_halfvec_xyz must be present together",
        ),
        (
            "short bitmaps",
            |r| {
                r.point_set.patch_bitmaps_y_x_rgba =
                    Some(Arc::new(Array4::from_elem((2, 8, 8, 4), 9)))
            },
            "patch_bitmaps_y_x_rgba has shape [2, 8, 8, 4], not [5, R, R, 4]",
        ),
        (
            "three-channel bitmaps",
            |r| {
                r.point_set.patch_bitmaps_y_x_rgba =
                    Some(Arc::new(Array4::from_elem((5, 8, 8, 3), 9)))
            },
            "patch_bitmaps_y_x_rgba has shape [5, 8, 8, 3], not [5, R, R, 4]",
        ),
        (
            "short observation counts",
            |r| {
                r.point_set.observation_counts.pop();
            },
            "observation_counts length (4) must match point count (5)",
        ),
        (
            "long observation counts",
            |r| r.point_set.observation_counts.push(1),
            "observation_counts length (6) must match point count (5)",
        ),
    ];
    for (what, spoil, message) in cases {
        let mut recon = far_demo(5);
        spoil(&mut recon);
        match build_export(&recon, &WebExportOptions::default()) {
            Err(WebExportError::InvalidReconstruction(m)) => {
                assert!(m.starts_with(message), "{what}: {m}");
            }
            other => panic!("{what}: {:?}", other.map(|e| e.report)),
        }
    }
}

/// A per-image or per-camera column that does not fit the images and cameras
/// is refused with an error naming it, rather than read through: a camera
/// index past the cameras or an adjustment the camera cannot take would panic
/// in the camera's intrinsics, a thumbnail row of the wrong size would panic
/// in the atlas, a short thumbnail column would give cameras cells past the
/// atlas, and a track row past the images would panic in a bitmap render.
#[test]
fn an_image_column_that_does_not_fit_the_images_is_refused_naming_it() {
    type Spoil = fn(&mut SfmrReconstruction);
    let cases: [(&str, Spoil, &str); 6] = [
        (
            "camera index past the cameras",
            |r| r.image_set.images[3].camera_index = 1,
            "camera index 1 is past the 1 cameras",
        ),
        (
            "adjustment the camera cannot take",
            |r| r.image_set.images[2].intrinsic_adjustment.radial_bspline = [0.01, 0.0],
            "a radial correction applies only to an SFMTOOL_PINHOLE camera, not PINHOLE",
        ),
        (
            "short thumbnails",
            |r| {
                r.image_set.thumbnails_y_x_rgb = Some(Arc::new(Array4::from_elem(
                    (4, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3),
                    90,
                )))
            },
            "thumbnails_y_x_rgb has shape [4, 128, 128, 3], not [8, 128, 128, 3]",
        ),
        (
            "small thumbnails",
            |r| {
                r.image_set.thumbnails_y_x_rgb =
                    Some(Arc::new(Array4::from_elem((8, 64, 64, 3), 90)))
            },
            "thumbnails_y_x_rgb has shape [8, 64, 64, 3], not [8, 128, 128, 3]",
        ),
        (
            "track row past the images",
            |r| r.point_set.tracks[1].image_index = 8,
            "track row 1: image index 8 out of range for 8 images",
        ),
        (
            "short per-image hashes",
            |r| {
                if let crate::reconstruction::ObservationSource::SiftFiles {
                    sift_content_hashes,
                    ..
                } = &mut r.point_set.observations
                {
                    sift_content_hashes.pop();
                }
            },
            "sift_content_hashes length (7) must match image count (8)",
        ),
    ];
    for (what, spoil, message) in cases {
        let mut recon = far_demo(5);
        spoil(&mut recon);
        match build_export(&recon, &WebExportOptions::default()) {
            Err(WebExportError::InvalidReconstruction(m)) => {
                assert!(m.contains(message), "{what}: {m}");
            }
            other => panic!("{what}: {:?}", other.map(|e| e.report)),
        }
    }
}

/// Observation offsets that are not the prefix sum of the observation counts,
/// or counts that do not add up to the track rows, are refused with an error
/// naming the column, on a reconstruction whose patch bitmaps would be
/// rendered from its photographs: the render reads each point's track rows
/// and keypoints through the offsets, and would index past them. Keypoints
/// without two columns, whose second the render reads, are refused too.
#[test]
fn observation_offsets_that_do_not_fit_the_tracks_are_refused_naming_them() {
    // The Seoul bull ground truth: patch frames and inline keypoints, no
    // bitmap column, and its photographs beside it.
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr",
    );
    let base = SfmrReconstruction::load(&path, &Progress::none()).expect("the ground truth loads");
    let points = base.point_set.points.len();
    let rows = base.point_set.tracks.len();
    type Spoil = fn(&mut SfmrReconstruction);
    let cases: [(&str, Spoil, String); 5] = [
        (
            "last offset past the tracks",
            |r| *r.point_set.observation_offsets.last_mut().unwrap() += 5,
            format!(
                "observation_offsets entry {points} is {}, not {rows}",
                rows + 5
            ),
        ),
        (
            "an offset out of step",
            |r| r.point_set.observation_offsets[1] += 1,
            "observation_offsets entry 1 is ".to_string(),
        ),
        (
            "offsets one entry short",
            |r| {
                r.point_set.observation_offsets.pop();
            },
            format!(
                "observation_offsets length ({points}) must be one more than the \
                 observation_counts length ({points})"
            ),
        ),
        (
            "tracks and keypoints cut short",
            |r| {
                let set = &mut r.point_set;
                let keep = set.tracks.len() - 3;
                set.tracks.truncate(keep);
                if let Some(keypoints_xy) = set.keypoints_xy.as_mut() {
                    *keypoints_xy = keypoints_xy.slice(ndarray::s![..keep, ..]).to_owned();
                }
                if let Some(confidence) = &mut set.observation_confidence {
                    confidence.truncate(keep);
                }
                if let Some(readings) = &mut set.observation_readings {
                    readings.rows.truncate(keep);
                }
            },
            format!(
                "observation_counts add up to {rows}, not the {} track rows",
                rows - 3
            ),
        ),
        (
            "keypoints with one column",
            |r| {
                if let Some(keypoints_xy) = r.point_set.keypoints_xy.as_mut() {
                    *keypoints_xy = keypoints_xy.slice(ndarray::s![.., ..1]).to_owned();
                }
            },
            "keypoints_xy has 1 columns, not 2".to_string(),
        ),
    ];
    let options = WebExportOptions {
        thumbnails: false,
        ..WebExportOptions::default()
    };
    for (what, spoil, message) in cases {
        let mut recon = base.clone();
        spoil(&mut recon);
        match build_export(&recon, &options) {
            Err(WebExportError::InvalidReconstruction(m)) => {
                assert!(m.starts_with(&message), "{what}: {m}");
            }
            other => panic!("{what}: {:?}", other.map(|e| e.report)),
        }
    }
}

/// The RGB texels of the tile of the point whose `patch_cell` is `cell`,
/// without its border, read from the decoded pages of `patches`, the
/// `atlases.patches` entry of `scene.json`.
fn tile_rgb(patches: &Value, pages: &[ImageU8], cell: u32) -> Vec<u8> {
    let size = patches["size"].as_u64().unwrap() as usize;
    let tile = patches["tile"].as_u64().unwrap() as usize;
    let cols = patches["cols"].as_u64().unwrap() as usize;
    let page = &pages[(cell >> 24) as usize];
    let cell = (cell & 0x00ff_ffff) as usize;
    let (x0, y0) = ((cell % cols) * tile + 1, (cell / cols) * tile + 1);
    let width = page.width() as usize;
    (0..size)
        .flat_map(|y| {
            let start = ((y0 + y) * width + x0) * 3;
            page.data()[start..start + size * 3].to_vec()
        })
        .collect()
}

/// The mean absolute difference of two byte runs of one length.
fn mean_abs_difference(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
    sum as f64 / a.len() as f64
}

/// On the demo scene, whose bitmaps are textured and whose photographs are in
/// its workspace: each point's tile is its stored bitmap without the alpha
/// channel, or that bitmap resampled at a `patch_size`; and the same file
/// without its bitmap and thumbnail columns exports the same files, its
/// bitmaps rendered at the stored frames, keypoints and references and its
/// thumbnails read from the photographs. [`far_demo`]'s bitmaps are one grey
/// each, the same in every channel and texel, so they cannot show a channel,
/// a texel or a resample out of place.
#[test]
fn patch_tiles_are_the_stored_bitmaps_and_a_file_without_them_renders_the_same() {
    let tmp = tempfile::tempdir().unwrap();
    let path = crate::reconstruction::data::default_demo_scene()
        .write_workspace(&tmp.path().join("demo"), &Progress::none())
        .unwrap();
    let recon = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    let side = bitmaps.shape()[1];
    let stored_rgb = |p: usize| -> Vec<u8> {
        bitmaps
            .index_axis(ndarray::Axis(0), p)
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 4 != 3)
            .map(|(_, &b)| b)
            .collect()
    };
    let options = WebExportOptions {
        jpeg_quality: 100,
        ..WebExportOptions::default()
    };

    let stored = build_export(&recon, &options).unwrap();
    let half = Some(side / 2);
    let resampled = WebExportOptions {
        patch_size: half,
        ..options.clone()
    };
    let resampled = build_export(&recon, &resampled).unwrap();
    for (patch_size, export) in [(None, &stored), (half, &resampled)] {
        let scene = scene_of(export);
        let patches = &scene["atlases"]["patches"];
        let pages: Vec<ImageU8> = patches["pages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|page| {
                let name = page["file"].as_str().unwrap();
                let file = export.files.iter().find(|f| f.name == name).unwrap();
                ImageU8::decode_rgb(&file.bytes).unwrap()
            })
            .collect();
        let cells = patch_cells(export);
        assert_eq!(cells.len(), recon.point_count());
        for (p, &cell) in cells.iter().enumerate() {
            assert_ne!(cell, u32::MAX, "point {p} has a patch");
            let expected = match patch_size {
                None => stored_rgb(p),
                Some(size) => resize_area(&stored_rgb(p), side, side, 3, size, size),
            };
            // The page's JPEG at quality 100 moves a tile by under one level
            // on average (at most 0.64 measured at 24 texels, 0.75 at 12);
            // another point's bitmap is 6.7 or more away, and the 12-texel
            // tile taken as every other texel rather than the area mean 2.2.
            let difference = mean_abs_difference(&tile_rgb(patches, &pages, cell), &expected);
            assert!(
                difference < 1.25,
                "point {p} at {patch_size:?}: {difference}"
            );
        }
    }

    let mut bare = recon.clone();
    bare.point_set.patch_bitmaps_y_x_rgba = None;
    bare.image_set.thumbnails_y_x_rgb = None;
    let rendered = build_export(&bare, &options).unwrap();
    assert!(!stored.report.patch_bitmaps_rendered);
    assert!(rendered.report.patch_bitmaps_rendered);
    assert_eq!(stored.report.thumbnails.file, 5);
    assert_eq!(rendered.report.thumbnails.photographs, 5);
    assert_eq!(rendered.report.patches, recon.point_count());
    assert_eq!(stored.files.len(), rendered.files.len());
    for (a, b) in stored.files.iter().zip(&rendered.files) {
        assert_eq!(a.name, b.name);
        // Not `assert_eq!`, which would print every byte of a page.
        assert!(a.bytes == b.bytes, "{} differs", a.name);
    }
}

/// In a workspace whose 1600 x 200 photographs are out of core, over the 1536
/// px threshold, and that has no mipmap yet: the export makes each
/// photograph's mipmap through the cache it is given and reads its thumbnail
/// row from the coarsest mip level file, so a second export through the same
/// cache, which finds those files current, makes none and writes the same
/// files; and the rows are not the whole decodes' an export writes once the
/// workspace file is gone, which leaves the photographs in no workspace.
#[test]
fn an_export_makes_a_missing_mipmap_and_reads_the_thumbnail_from_it() {
    use crate::camera::mipmap::mipmap_location;
    use crate::camera::mipmap::test_support::{encode_png, synthetic_rgb};
    use crate::workspace::WORKSPACE_FILE_NAME;

    let tmp = tempfile::tempdir().unwrap();
    let marker = tmp.path().join(WORKSPACE_FILE_NAME);
    std::fs::write(
        &marker,
        r#"{"version": 2, "mipmap_options": {"jpeg_quality": 95,
        "full_resolution_jpeg_quality": 95}}"#,
    )
    .unwrap();
    let mut recon = SfmrReconstruction::demo(4);
    recon.workspace_dir = tmp.path().to_path_buf();
    let paths: Vec<_> = recon
        .image_set
        .images
        .iter_mut()
        .enumerate()
        .map(|(i, image)| {
            image.name = format!("{i}.png");
            let path = tmp.path().join(&image.name);
            std::fs::write(&path, encode_png(&synthetic_rgb(1600, 200 + i as u32))).unwrap();
            path
        })
        .collect();
    let options = WebExportOptions {
        patches: false,
        ..WebExportOptions::default()
    };
    let thumbs = |export: &WebExport| -> Vec<Vec<u8>> {
        export
            .files
            .iter()
            .filter(|f| f.name.starts_with("thumbs-"))
            .map(|f| f.bytes.clone())
            .collect()
    };

    let photographs = PhotographCache::new(crate::camera::PhotographCacheOptions::default());
    let made = build_web_export(&recon, &options, &photographs, &Progress::none()).unwrap();
    assert_eq!(made.report.thumbnails.photographs, paths.len());
    for path in &paths {
        let level_1 = mipmap_location(path)
            .unwrap()
            .level_path(1, &crate::workspace::NEW_WORKSPACE_MIPMAP_OPTIONS);
        assert!(level_1.is_file(), "{} has no mipmap", path.display());
    }
    assert_eq!(photographs.stats().mipmaps_made, paths.len() as u64);
    assert!(!thumbs(&made).is_empty());
    let read = build_web_export(&recon, &options, &photographs, &Progress::none()).unwrap();
    assert_eq!(photographs.stats().mipmaps_made, paths.len() as u64);
    assert!(thumbs(&read) == thumbs(&made));

    std::fs::remove_file(&marker).unwrap();
    let whole = build_export(&recon, &options).unwrap();
    assert_eq!(whole.report.thumbnails.photographs, paths.len());
    assert!(thumbs(&whole) != thumbs(&made));
}

/// A `side` x `side` bitmap row of one colour, alpha 200, with the texels in
/// rows and columns `hole` at alpha 0 and colour bytes `hole_bytes`.
fn bitmap_with_hole(
    side: usize,
    colour: [u8; 3],
    hole: std::ops::Range<usize>,
    hole_bytes: [u8; 3],
) -> ndarray::Array3<u8> {
    ndarray::Array3::from_shape_fn((side, side, 4), |(y, x, c)| {
        let in_hole = hole.contains(&x) && hole.contains(&y);
        match (in_hole, c) {
            (true, 3) => 0,
            (true, c) => hole_bytes[c],
            (false, 3) => 200,
            (false, c) => colour[c],
        }
    })
}

/// The RGB bytes of a bitmap row, its alpha left out.
fn without_alpha(bitmap: &ndarray::Array3<u8>) -> Vec<u8> {
    bitmap
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 4 != 3)
        .map(|(_, &b)| b)
        .collect()
}

/// A bitmap whose every texel carries colour gives its RGB texels, or
/// `resize_area` of them, and no coverage: its tile is what the atlas held
/// before coverage was written, whatever the alpha above 0.
#[test]
fn a_tile_with_no_hole_is_its_colour_and_has_no_coverage() {
    let bitmap = ndarray::Array3::from_shape_fn((6, 6, 4), |(y, x, c)| {
        if c == 3 {
            (1 + x * 40) as u8
        } else {
            (y * 30 + x * 7 + c) as u8
        }
    });
    let rgb = without_alpha(&bitmap);
    let same = atlas_patch_tile(bitmap.view(), 6);
    assert_eq!(same.rgb, rgb);
    assert_eq!(same.coverage, None);
    let smaller = atlas_patch_tile(bitmap.view(), 4);
    assert_eq!(smaller.rgb, resize_area(&rgb, 6, 6, 3, 4, 4));
    assert_eq!(smaller.coverage, None);
}

/// Resampled, a hole does not darken the texels around it: every output
/// texel is the bitmap's colour, a block of texels with no colour stays
/// without colour, and the coverage is the share of each output texel the
/// colour takes. The hole's colour bytes, black or a red another writer could
/// leave, never reach the tile.
#[test]
fn a_resampled_hole_does_not_darken_its_neighbours() {
    let grey = [100, 120, 140];
    for hole_bytes in [[0, 0, 0], [255, 0, 0]] {
        // 8 texels to 4: the hole, texels 2 and 3, is output texel 1 whole.
        let aligned = atlas_patch_tile(bitmap_with_hole(8, grey, 2..4, hole_bytes).view(), 4);
        let coverage = aligned.coverage.as_ref().expect("a tile with a hole");
        for y in 0..4 {
            for x in 0..4 {
                let k = y * 4 + x;
                let hole = x == 1 && y == 1;
                assert_eq!(coverage[k], if hole { 0 } else { 255 }, "({x}, {y})");
                // The hole is filled with its neighbours' colour.
                assert_eq!(aligned.rgb[k * 3..k * 3 + 3], grey, "({x}, {y})");
            }
        }
        // 8 texels to 4: the hole, texels 3 and 4, takes half of output
        // texels 1 and 2 on each axis, so a quarter of each of the four.
        let straddling = atlas_patch_tile(bitmap_with_hole(8, grey, 3..5, hole_bytes).view(), 4);
        let coverage = straddling.coverage.as_ref().expect("a tile with a hole");
        for y in 0..4 {
            for x in 0..4 {
                let k = y * 4 + x;
                let share = if (1..3).contains(&x) && (1..3).contains(&y) {
                    191
                } else {
                    255
                };
                assert_eq!(coverage[k], share, "({x}, {y})");
                assert_eq!(straddling.rgb[k * 3..k * 3 + 3], grey, "({x}, {y})");
            }
        }
    }
    // A plain area average beside the black hole is darker than the grey.
    let plain = without_alpha(&bitmap_with_hole(8, grey, 3..5, [0; 3]));
    let plain = resize_area(&plain, 8, 8, 3, 4, 4);
    assert!(plain[(4 + 1) * 3] < grey[0] - 20, "{}", plain[(4 + 1) * 3]);
}

/// At the bitmap's own size, the coverage marks the texels that carry
/// colour, and each texel without colour takes the colour of the nearest
/// ones that have it, ring by ring, whatever its colour bytes were.
#[test]
fn a_hole_at_full_size_is_filled_from_its_nearest_colour() {
    // Two greys side by side, left and right, and a hole across the middle
    // rows of the right half whose colour bytes are green.
    let side = 8;
    let mut bitmap = ndarray::Array3::from_shape_fn((side, side, 4), |(_, x, c)| match c {
        3 => 255,
        _ if x < 4 => 40,
        _ => 220,
    });
    for y in 2..6 {
        for x in 4..8 {
            for (c, b) in [9u8, 250, 9, 0].into_iter().enumerate() {
                bitmap[[y, x, c]] = b;
            }
        }
    }
    let tile = atlas_patch_tile(bitmap.view(), side);
    let coverage = tile.coverage.expect("a tile with a hole");
    for y in 0..side {
        for x in 0..side {
            let k = y * side + x;
            let hole = (2..6).contains(&y) && (4..8).contains(&x);
            assert_eq!(coverage[k], if hole { 0 } else { 255 }, "({x}, {y})");
            let level = tile.rgb[k * 3];
            assert_eq!(tile.rgb[k * 3 + 1], level, "a grey texel at ({x}, {y})");
            if hole {
                // Between the greys of the texels around it, never black and
                // never the bytes the hole held.
                assert!((40..=220).contains(&level), "({x}, {y}): {level}");
            } else {
                assert_eq!(level, if x < 4 { 40 } else { 220 }, "({x}, {y})");
            }
        }
    }
    // A hole texel under the right half's grey and away from the left half
    // takes that grey.
    let k = 2 * side + 6;
    assert_eq!(tile.rgb[k * 3], 220);
}

/// The coverage pages share the colour pages' grid: each tile's coverage at
/// its cell, ringed by a copy of its edge, and 0 where no tile is.
#[test]
fn coverage_pages_lay_the_tiles_out_as_the_colour_pages_do() {
    let layout = AtlasLayout::new(3, 2, 64).unwrap();
    let tiles: Vec<Vec<u8>> = (0..3).map(|k| vec![10 * k as u8 + 1, 0, 255, 7]).collect();
    let pages = layout.pack_coverage(|k| &tiles[k]);
    assert_eq!(pages.len(), 1);
    let page = &pages[0];
    assert_eq!((page.width, page.height), layout.page_dims(0));
    let at = |x: usize, y: usize| page.pixels[y * page.width + x];
    for (k, tile) in tiles.iter().enumerate() {
        let (x0, y0) = layout.origin(layout.place(k).cell);
        // The tile, and its border copied from the nearest edge texel.
        assert_eq!(at(x0 + 1, y0 + 1), tile[0]);
        assert_eq!(at(x0 + 2, y0 + 1), 0);
        assert_eq!(at(x0 + 1, y0 + 2), 255);
        assert_eq!(at(x0 + 2, y0 + 2), 7);
        assert_eq!(at(x0, y0), tile[0]);
        assert_eq!(at(x0 + 3, y0 + 3), 7);
    }
    // The fourth cell of the 2 x 2 grid holds no tile.
    let (x0, y0) = layout.origin(3);
    assert_eq!(at(x0 + 1, y0 + 1), 0);
    let png = page.to_png().unwrap();
    let decoded = image::load_from_memory(&png).unwrap();
    assert_eq!(decoded.color(), image::ColorType::L8);
    assert_eq!(decoded.as_bytes(), &page.pixels);
    // A page whose pixels do not fit its size is refused, not a panic.
    let mut short = page.clone();
    short.pixels.pop();
    let mut wide = page.clone();
    wide.width += 1;
    for page in [short, wide] {
        assert!(matches!(
            page.to_png(),
            Err(image::ImageError::Parameter(_))
        ));
    }
}

/// End to end: a point whose bitmap has a hole gets a coverage page beside
/// its colour page, named in the page's `scene.json` entry, with 0 over the
/// hole and 255 elsewhere, and its colour page holds the patch's grey there
/// rather than the hole's bytes; with `patch_size` the coverage is resampled
/// with the colour. An export of bitmaps without holes writes no coverage
/// page and names none.
#[test]
fn a_patch_with_a_hole_exports_a_coverage_page() {
    let mut recon = far_demo(6);
    let options = WebExportOptions {
        thumbnails: false,
        jpeg_quality: 100,
        ..WebExportOptions::default()
    };
    let clean = build_export(&recon, &options).unwrap();
    assert!(clean.files.iter().all(|f| !f.name.contains("coverage")));
    for page in scene_of(&clean)["atlases"]["patches"]["pages"]
        .as_array()
        .unwrap()
    {
        assert!(page.get("coverage").is_none(), "{page}");
    }

    // Point 2's 8 x 8 bitmap loses its texels in rows and columns 2 to 5,
    // their colour bytes left at a bright value.
    let mut bitmaps = (**recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap()).clone();
    let grey = bitmaps[[2, 0, 0, 0]];
    for y in 2..6 {
        for x in 2..6 {
            for (c, b) in [250u8, 250, 250, 0].into_iter().enumerate() {
                bitmaps[[2, y, x, c]] = b;
            }
        }
    }
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(bitmaps));
    for (patch_size, hole) in [(None, 2..6), (Some(4), 1..3)] {
        let options = WebExportOptions {
            patch_size,
            ..options.clone()
        };
        let export = build_export(&recon, &options).unwrap();
        let scene = scene_of(&export);
        let patches = &scene["atlases"]["patches"];
        let page = &patches["pages"][0];
        assert_eq!(page["coverage"], "patches-coverage-0.png");
        let file = |name: &str| {
            export
                .files
                .iter()
                .find(|f| f.name == name)
                .unwrap()
                .bytes
                .clone()
        };
        let coverage = image::load_from_memory(&file("patches-coverage-0.png"))
            .unwrap()
            .to_luma8();
        let (width, height) = (
            page["width"].as_u64().unwrap() as usize,
            page["height"].as_u64().unwrap() as usize,
        );
        assert_eq!(
            (coverage.width() as usize, coverage.height() as usize),
            (width, height)
        );
        let colour = ImageU8::decode_rgb(&file(page["file"].as_str().unwrap())).unwrap();
        let size = patches["size"].as_u64().unwrap() as usize;
        let tile = patches["tile"].as_u64().unwrap() as usize;
        let cols = patches["cols"].as_u64().unwrap() as usize;
        for (p, &cell) in patch_cells(&export).iter().enumerate().take(5) {
            let cell = (cell & 0x00ff_ffff) as usize;
            let (x0, y0) = ((cell % cols) * tile + 1, (cell / cols) * tile + 1);
            for y in 0..size {
                for x in 0..size {
                    let in_hole = p == 2 && hole.contains(&x) && hole.contains(&y);
                    let share = coverage.get_pixel((x0 + x) as u32, (y0 + y) as u32)[0];
                    assert_eq!(share, if in_hole { 0 } else { 255 }, "point {p} ({x}, {y})");
                    if p == 2 {
                        let level = colour.data()[((y0 + y) * width + x0 + x) * 3];
                        assert!(
                            level.abs_diff(grey) <= 2,
                            "point 2 ({x}, {y}) at {patch_size:?}: {level} for {grey}"
                        );
                    }
                }
            }
        }
        // The colour page decodes to four bytes a texel and the coverage
        // page to one.
        assert_eq!(
            export.report.decoded_atlas_bytes,
            (width * height * 5) as u64
        );
        assert!(export
            .report
            .files
            .iter()
            .any(|(name, _)| name == "patches-coverage-0.png"));
    }
}
