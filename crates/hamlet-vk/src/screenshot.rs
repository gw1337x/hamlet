//! Opt-in frame capture: `HAMLET_SCREENSHOT=<path.bmp>` + `HAMLET_SCREENSHOT_FRAME=<N>[,<M>...]`.
//!
//! Off unless `HAMLET_SCREENSHOT` is set (the presenter then does no extra work per frame).
//! On the requested frame index (the frontend's `PresentX` count, default 600) the finished
//! swapchain image is copied to a host-visible buffer right before the `PRESENT_SRC_KHR`
//! transition, written as an uncompressed 24-bit `.bmp`, and summarised on stderr: pixel
//! count, pixels that are not pure black, pixels that differ from the most common colour,
//! distinct colours, and the min / max of each channel. With several frames the path gets a
//! `_f<N>` suffix before the extension.

use anyhow::{Context, Result, bail};
use ash::vk;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// Frame captured when `HAMLET_SCREENSHOT_FRAME` is not set.
pub const DEFAULT_SCREENSHOT_FRAME: u64 = 600;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenshotConfig {
    pub path: PathBuf,
    pub frames: Vec<u64>,
    /// `+N` entries (m6 p3g): `N` frames after the first frame with a mesh draw, like
    /// `HAMLET_DUMP_TARGETS_FRAME` (the first 3D frame's index differs from run to run).
    pub after_3d: Vec<u64>,
}

impl ScreenshotConfig {
    pub fn from_env() -> Option<Self> {
        let path = std::env::var_os("HAMLET_SCREENSHOT").filter(|p| !p.is_empty())?;
        let cfg = Self::parse(PathBuf::from(path), std::env::var("HAMLET_SCREENSHOT_FRAME").ok().as_deref());
        eprintln!("[hamlet-vk] screenshot on: frames {:?} +3D {:?} -> {}", cfg.frames, cfg.after_3d, cfg.path.display());
        Some(cfg)
    }

    /// `frames` is a comma-separated list of frame indices (`None` / empty = the default).
    pub fn parse(path: PathBuf, frames: Option<&str>) -> Self {
        let tokens = || frames.unwrap_or("").split(',').map(str::trim);
        let mut list: Vec<u64> = tokens().filter(|s| !s.starts_with('+')).filter_map(|s| s.parse::<u64>().ok()).collect();
        let after_3d: Vec<u64> = tokens().filter_map(|s| s.strip_prefix('+')).filter_map(|s| s.parse::<u64>().ok()).collect();
        if list.is_empty() && after_3d.is_empty() {
            list.push(DEFAULT_SCREENSHOT_FRAME);
        }
        list.sort_unstable();
        list.dedup();
        Self { path, frames: list, after_3d }
    }

    pub fn wants(&self, frame: u64) -> bool {
        self.frames.binary_search(&frame).is_ok()
    }

    /// [`Self::wants`] plus the `+N` entries, given the first 3D frame once it is known.
    pub fn wants_at(&self, frame: u64, first_3d: Option<u64>) -> bool {
        self.wants(frame) || first_3d.is_some_and(|f| self.after_3d.iter().any(|&n| f + n == frame))
    }

    /// Output path for `frame` (`<stem>_f<frame>.<ext>` when several frames are captured).
    pub fn path_for(&self, frame: u64) -> PathBuf {
        if self.frames.len() + self.after_3d.len() <= 1 {
            return self.path.clone();
        }
        let stem = self.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "frame".into());
        let ext = self.path.extension().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "bmp".into());
        self.path.with_file_name(format!("{stem}_f{frame}.{ext}"))
    }
}

/// A copy recorded into a frame's command buffer, waiting for that frame's fence.
pub struct PendingCapture {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub extent: (u32, u32),
    pub format: vk::Format,
    pub frame_index: u64,
}

/// Summary of one captured image (RGB only).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PixelStats {
    pub pixels: u64,
    /// Pixels with any channel above 0.
    pub non_black: u64,
    /// Pixels whose colour differs from the most common colour.
    pub non_background: u64,
    pub background: [u8; 3],
    /// Distinct colours (saturates at [`MAX_DISTINCT`]).
    pub distinct: u64,
    pub min: [u8; 3],
    pub max: [u8; 3],
}

pub const MAX_DISTINCT: usize = 1 << 20;

impl fmt::Display for PixelStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} px, non-black {}, non-background {} (background rgb{:?}), distinct colours {}, min rgb{:?}, max rgb{:?}",
            self.pixels, self.non_black, self.non_background, self.background, self.distinct, self.min, self.max
        )
    }
}

/// `(r, g, b)` of every pixel of tightly packed 4-byte texels in `format`.
pub fn to_rgb(format: vk::Format, texels: &[u8]) -> Result<Vec<[u8; 3]>> {
    let bgra = match format {
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => true,
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => false,
        f => bail!("screenshot of swapchain format {f:?} is not supported"),
    };
    Ok(texels
        .chunks_exact(4)
        .map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] })
        .collect())
}

pub fn pixel_stats(rgb: &[[u8; 3]]) -> PixelStats {
    let mut s = PixelStats { pixels: rgb.len() as u64, min: [255; 3], ..Default::default() };
    if rgb.is_empty() {
        s.min = [0; 3];
        return s;
    }
    let mut hist: HashMap<[u8; 3], u64> = HashMap::new();
    for p in rgb {
        if p.iter().any(|&c| c > 0) {
            s.non_black += 1;
        }
        for i in 0..3 {
            s.min[i] = s.min[i].min(p[i]);
            s.max[i] = s.max[i].max(p[i]);
        }
        if hist.len() < MAX_DISTINCT || hist.contains_key(p) {
            *hist.entry(*p).or_insert(0) += 1;
        }
    }
    let (bg, n) = hist.iter().max_by_key(|(c, n)| (**n, **c)).map(|(c, n)| (*c, *n)).unwrap_or(([0; 3], 0));
    s.background = bg;
    s.non_background = s.pixels - n;
    s.distinct = hist.len() as u64;
    s
}

/// Encode `rgb` (`width x height`, top row first) as a 24-bit bottom-up BMP.
pub fn encode_bmp(width: u32, height: u32, rgb: &[[u8; 3]]) -> Result<Vec<u8>> {
    if rgb.len() != width as usize * height as usize {
        bail!("{} pixels for a {width}x{height} image", rgb.len());
    }
    let row = (width as usize * 3).next_multiple_of(4);
    let data_len = row * height as usize;
    let file_len = 54 + data_len;
    let mut out = Vec::with_capacity(file_len);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_len as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..height as usize).rev() {
        let start = out.len();
        for p in &rgb[y * width as usize..(y + 1) * width as usize] {
            out.extend_from_slice(&[p[2], p[1], p[0]]);
        }
        out.resize(start + row, 0);
    }
    Ok(out)
}

/// Convert, summarise and write one capture; returns its statistics.
pub fn write_bmp(path: &Path, width: u32, height: u32, format: vk::Format, texels: &[u8]) -> Result<PixelStats> {
    let rgb = to_rgb(format, texels)?;
    let stats = pixel_stats(&rgb);
    let bmp = encode_bmp(width, height, &rgb)?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    std::fs::write(path, bmp).with_context(|| format!("write {}", path.display()))?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_parses_frames_and_suffixes_paths() {
        let c = ScreenshotConfig::parse(PathBuf::from("cap/out.bmp"), None);
        assert_eq!(c.frames, vec![DEFAULT_SCREENSHOT_FRAME]);
        assert_eq!(c.path_for(600), PathBuf::from("cap/out.bmp"));
        let c = ScreenshotConfig::parse(PathBuf::from("cap/out.bmp"), Some("1200, 600,x,600"));
        assert_eq!(c.frames, vec![600, 1200]);
        assert!(c.wants(600) && c.wants(1200) && !c.wants(601));
        assert_eq!(c.path_for(1200), PathBuf::from("cap/out_f1200.bmp"));
        // `+N` entries count from the first 3D frame and never fire before it is known.
        let r = ScreenshotConfig::parse(PathBuf::from("cap/out.bmp"), Some("700,+30,+90"));
        assert_eq!((r.frames.clone(), r.after_3d.clone()), (vec![700], vec![30, 90]));
        assert!(r.wants_at(700, None) && !r.wants_at(4530, None));
        assert!(r.wants_at(4530, Some(4500)) && r.wants_at(4590, Some(4500)) && !r.wants_at(4531, Some(4500)));
        assert_eq!(r.path_for(4530), PathBuf::from("cap/out_f4530.bmp"));
    }

    #[test]
    fn stats_and_bmp_layout() {
        // 3x2: background black, two coloured pixels.
        let bgra: Vec<u8> = [[0, 0, 0, 255], [0, 0, 255, 255], [0, 0, 0, 255], [0, 0, 0, 255], [10, 20, 30, 255], [0, 0, 0, 255]]
            .concat();
        let rgb = to_rgb(vk::Format::B8G8R8A8_UNORM, &bgra).unwrap();
        assert_eq!(rgb[1], [255, 0, 0]);
        assert_eq!(rgb[4], [30, 20, 10]);
        let s = pixel_stats(&rgb);
        assert_eq!((s.pixels, s.non_black, s.non_background, s.distinct), (6, 2, 2, 3));
        assert_eq!((s.background, s.min, s.max), ([0; 3], [0; 3], [255, 20, 10]));
        let bmp = encode_bmp(3, 2, &rgb).unwrap();
        // 54-byte header + 2 rows of 9 bytes padded to 12.
        assert_eq!(bmp.len(), 54 + 24);
        assert_eq!(&bmp[0..2], b"BM");
        // Bottom-up: the first stored row is the image's last row; BGR order.
        assert_eq!(&bmp[54 + 3..54 + 6], &[10, 20, 30]);
        assert_eq!(&bmp[54 + 12 + 3..54 + 12 + 6], &[0, 0, 255]);
        assert!(to_rgb(vk::Format::R16G16B16A16_SFLOAT, &bgra).is_err());
    }
}
