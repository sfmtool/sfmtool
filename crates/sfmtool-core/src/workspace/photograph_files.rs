// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which files are photographs, by their name: the one rule the commands and
//! the viewer choose image files by.
//!
//! [`PHOTOGRAPH_EXTENSIONS`] holds each extension with its leading `.`, in
//! lower case, and a file name is compared with them without regard to case,
//! so `DSC_0001.JPG` is a photograph. A drawing that `sfm sift --draw` writes
//! has one of them too, and [`is_sift_drawing_file_name`] tells it by the
//! `.sift` before it. A search of a directory takes the files
//! [`is_photograph_file_name`] accepts, which leaves the drawings out; a file
//! a person names directly needs only the extension,
//! [`has_photograph_extension`]. See `specs/workspace/workspace.md` § "Which
//! files are photographs".

/// The extensions of a photograph's file name: `.png`, `.jpg`, `.jpeg`,
/// `.tif`, `.tiff` and `.bmp`, the formats every image reader of the
/// pipeline decodes.
///
/// These are the files `sfm sift`, `sfm match`, `sfm solve`,
/// `sfm pick-images`, `sfm estimate-intrinsics`, `sfm ws mipmaps` and
/// `sfm camrig cp` take for images when they expand a directory or a named
/// image list, the image files `sfm inspect` summarizes, the files the
/// viewer's *Add Images...* dialog lists, the image sequence `sfm motion`
/// reads, the files a `.camrig` sensor's pattern may match in
/// `sfm camrig create` and in the `.camrig` `sfm estimate-intrinsics` writes,
/// the panoramas `sfm pano2rig` reads, and the files `sfm extract-frames` and
/// `sfm pick-images` refuse as a video because they are images. A search or a
/// pattern leaves out the ones [`is_sift_drawing_file_name`] holds for.
///
/// Each is held with its leading `.`, in lower case; a name is compared with
/// them without regard to case, as [`has_photograph_extension`] does.
pub const PHOTOGRAPH_EXTENSIONS: [&str; 6] = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"];

/// Whether a search of a directory takes the file named `file_name` for a
/// photograph: it ends in one of [`PHOTOGRAPH_EXTENSIONS`], compared without
/// regard to case, and is not a drawing ([`is_sift_drawing_file_name`]).
///
/// # Example
///
/// ```
/// use sfmtool_core::workspace::is_photograph_file_name;
/// assert!(is_photograph_file_name("DSC_0001.JPG"));
/// assert!(is_photograph_file_name("scan.tif"));
/// assert!(!is_photograph_file_name("DSC_0001.JPG.sift"));
/// assert!(!is_photograph_file_name("DSC_0001.sift.JPG"));
/// ```
pub fn is_photograph_file_name(file_name: &str) -> bool {
    has_photograph_extension(file_name) && !is_sift_drawing_file_name(file_name)
}

/// Whether `file_name` ends in one of [`PHOTOGRAPH_EXTENSIONS`], compared
/// without regard to case. This is the test of a file a person names directly,
/// which may be a photograph named like a drawing.
pub fn has_photograph_extension(file_name: &str) -> bool {
    ends_with_one_of(file_name, &PHOTOGRAPH_EXTENSIONS)
}

/// Whether `file_name` is one `sfm sift --draw` gives a drawing: `.sift`
/// before an extension, any extension, compared without regard to case. The
/// drawing of `frame_01.jpg` is `frame_01.sift.jpg`.
///
/// Such a file is a picture of features and not a photograph, whatever
/// directory it is in, so a search or a pattern does not find it by itself; a
/// command still uses one it was given by name. A `.sift` feature
/// file, `frame_01.jpg.sift`, is not one. `file_name` is a file's own name,
/// without its directory.
pub fn is_sift_drawing_file_name(file_name: &str) -> bool {
    file_name.rsplit_once('.').is_some_and(|(stem, extension)| {
        !extension.is_empty() && ends_with_one_of(stem, &[".sift"])
    })
}

/// Whether `name` ends in one of `extensions`, compared byte by byte without
/// regard to ASCII case. Bytes rather than characters, so a name whose last
/// few bytes do not start a character is compared without slicing it there.
fn ends_with_one_of(name: &str, extensions: &[&str]) -> bool {
    let name = name.as_bytes();
    extensions.iter().any(|extension| {
        let extension = extension.as_bytes();
        name.len() >= extension.len()
            && name[name.len() - extension.len()..].eq_ignore_ascii_case(extension)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_photograph_is_named_by_its_extension_in_any_case() {
        for name in [
            "a.png",
            "a.jpg",
            "a.jpeg",
            "a.tif",
            "a.tiff",
            "a.bmp",
            "DSC_0001.JPG",
            "frames/f.Jpeg",
            "scan.TIF",
            "x.tar.PNG",
        ] {
            assert!(is_photograph_file_name(name), "{name}");
            assert!(has_photograph_extension(name), "{name}");
        }
        for name in [
            "a.webp",
            "a.gif",
            "a.jpg.sift",
            "a.tif.txt",
            "notes.txt",
            "jpg",
            "",
            "aééé",
        ] {
            assert!(!is_photograph_file_name(name), "{name}");
            assert!(!has_photograph_extension(name), "{name}");
        }
    }

    /// A drawing has a photograph's extension, so a person can name it, and no
    /// search takes it.
    #[test]
    fn a_drawing_is_named_by_sift_before_its_extension() {
        for name in ["a.sift.jpg", "A.SIFT.jpg", "a.b.Sift.PNG", "é.sift.tif"] {
            assert!(is_sift_drawing_file_name(name), "{name}");
            assert!(has_photograph_extension(name), "{name}");
            assert!(!is_photograph_file_name(name), "{name}");
        }
        // `--draw` keeps the extension of an image named directly, whatever it is.
        assert!(is_sift_drawing_file_name("a.sift.webp"));
        for name in [
            "a.jpg",
            "sift.jpg",
            "a_sift.jpg",
            "a.sift_1.jpg",
            "a.jpg.sift",
            "a.sift",
            "a.sift.",
            "",
        ] {
            assert!(!is_sift_drawing_file_name(name), "{name}");
        }
    }

    #[test]
    fn the_extensions_are_the_six_lower_case_with_their_dot() {
        assert_eq!(
            PHOTOGRAPH_EXTENSIONS,
            [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]
        );
        for extension in PHOTOGRAPH_EXTENSIONS {
            assert!(extension.starts_with('.'), "{extension}");
            assert_eq!(extension, extension.to_ascii_lowercase());
        }
    }
}
