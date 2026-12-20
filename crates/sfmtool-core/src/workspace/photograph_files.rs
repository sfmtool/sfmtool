// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which files are photographs, by the extension of their name: the two
//! rules the commands and the viewer choose image files by.
//!
//! [`PHOTOGRAPH_EXTENSIONS`] is the rule for a workspace's photographs, the
//! files the pipeline from `sfm sift` to `sfm solve` takes from a directory,
//! and [`IMAGE_FILE_EXTENSIONS`] the wider rule of the commands that read
//! image files from outside that pipeline. Each extension is held with its
//! leading `.`, in lower case, and a file name is compared with them without
//! regard to case, so `DSC_0001.JPG` is a photograph. See
//! `specs/workspace/workspace.md` § "Which files are photographs".

/// The extensions of a workspace's photographs: the files `sfm sift`,
/// `sfm match`, `sfm solve`, `sfm pick-images`, `sfm estimate-intrinsics`,
/// `sfm ws mipmaps` and `sfm camrig cp` take for images when they expand a
/// directory or a named image list, the image files `sfm inspect` summarizes,
/// and the files the viewer's *Add Images...* dialog lists.
///
/// Each is held with its leading `.`, in lower case; a name is compared with
/// them without regard to case, as [`is_photograph_file_name`] does.
pub const PHOTOGRAPH_EXTENSIONS: [&str; 3] = [".png", ".jpg", ".jpeg"];

/// The extensions of the image files the commands that take images from
/// outside the pipeline of [`PHOTOGRAPH_EXTENSIONS`] accept: the image
/// sequence `sfm motion` reads, the files a `.camrig` sensor's pattern may
/// match in `sfm camrig create` and in the `.camrig` `sfm estimate-intrinsics`
/// writes, the panoramas `sfm pano2rig` reads, and the files
/// `sfm extract-frames` and `sfm pick-images` refuse as a video because
/// they are images.
///
/// It holds every extension of [`PHOTOGRAPH_EXTENSIONS`] and `.tif`, `.tiff`
/// and `.bmp`, which the image readers decode as well. Each is held with its
/// leading `.`, in lower case, and a name is compared with them without
/// regard to case.
pub const IMAGE_FILE_EXTENSIONS: [&str; 6] = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"];

/// Whether `file_name` ends in one of [`PHOTOGRAPH_EXTENSIONS`], compared
/// without regard to case.
///
/// # Example
///
/// ```
/// use sfmtool_core::workspace::is_photograph_file_name;
/// assert!(is_photograph_file_name("DSC_0001.JPG"));
/// assert!(!is_photograph_file_name("scan.tif"));
/// ```
pub fn is_photograph_file_name(file_name: &str) -> bool {
    ends_with_one_of(file_name, &PHOTOGRAPH_EXTENSIONS)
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
            "DSC_0001.JPG",
            "frames/f.Jpeg",
            "x.tar.PNG",
        ] {
            assert!(is_photograph_file_name(name), "{name}");
        }
        for name in [
            "a.tif",
            "a.tiff",
            "a.bmp",
            "a.jpg.sift",
            "notes.txt",
            "jpg",
            "",
            "aééé",
        ] {
            assert!(!is_photograph_file_name(name), "{name}");
        }
    }

    #[test]
    fn the_extensions_are_lower_case_with_their_dot() {
        for extension in IMAGE_FILE_EXTENSIONS {
            assert!(extension.starts_with('.'), "{extension}");
            assert_eq!(extension, extension.to_ascii_lowercase());
        }
    }

    #[test]
    fn every_photograph_extension_is_an_image_file_extension() {
        for extension in PHOTOGRAPH_EXTENSIONS {
            assert!(IMAGE_FILE_EXTENSIONS.contains(&extension), "{extension}");
        }
        assert_eq!(IMAGE_FILE_EXTENSIONS.len(), PHOTOGRAPH_EXTENSIONS.len() + 3);
    }
}
