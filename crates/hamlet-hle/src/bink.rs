//! Clean-room `bink2scarlett.dll` video-player surface.
//!
//! What this is: a *timing-accurate null decoder*. A movie opened from memory is parsed for its
//! container header (frame count, size, frame rate), handed back to the title as a live player
//! object, and then advanced one frame at a time at the movie's real frame rate. The title's
//! frame-buffer planes are painted black once when they are registered; no video or audio is
//! decoded yet. That is enough for a title's boot flow to play its intro movies to completion
//! instead of treating the player as broken.
//!
//! What it is built from: the container header layout is the publicly documented one
//! (signature `KB2?`/`BIK?`, then little-endian `u32` fields: payload size, frame count,
//! largest frame, a repeat of the frame count, width, height, frame-rate numerator and
//! denominator, video flags, audio-track count). The player-object and frame-buffer field
//! offsets below are the ones the title was observed to read and write through its import
//! calls; nothing here derives from the vendor's SDK.

use crate::callstats::{event, event_limited};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

fn rva(addr: usize) -> String {
    crate::dynload::describe_guest_address(addr)
}

// ---------------------------------------------------------------------------------------------
// Layouts shared with the title
// ---------------------------------------------------------------------------------------------

/// Player object handed to the title. Only the listed fields are populated; the rest is zero.
mod player {
    pub const BYTES: usize = 0x400;
    pub const WIDTH: usize = 0x00;
    pub const HEIGHT: usize = 0x04;
    pub const FRAMES: usize = 0x08;
    /// 1-based number of the frame the next decode produces.
    pub const FRAME_NUM: usize = 0x0C;
    /// 1-based number of the frame decoded last; `u32::MAX` before the first decode.
    pub const LAST_FRAME_NUM: usize = 0x10;
    pub const FRAME_RATE: usize = 0x14;
    pub const FRAME_RATE_DIV: usize = 0x18;
    /// Audio-track count. Reported as 0 until audio is decoded, so the title neither waits on
    /// nor mixes a track that would never produce samples.
    pub const NUM_TRACKS: usize = 0x38;
    pub const PAUSED: usize = 0x11C;
}

/// Frame-buffer description exchanged through `BinkGetFrameBuffersInfo` /
/// `BinkRegisterFrameBuffers`: a 0x18-byte head, then two plane sets of five 16-byte planes
/// (luma, two chroma, alpha, HDR), each plane `{ buffer: *mut u8, allocate: i32, pitch: u32 }`.
mod fb {
    pub const BYTES: usize = HEAD + SETS * SET_BYTES;
    pub const HEAD: usize = 0x18;
    pub const SETS: usize = 2;
    pub const PLANES: usize = 5;
    pub const PLANE_BYTES: usize = 0x10;
    pub const SET_BYTES: usize = PLANES * PLANE_BYTES;
    pub const TOTAL_FRAMES: usize = 0x00;
    pub const YA_WIDTH: usize = 0x04;
    pub const YA_HEIGHT: usize = 0x08;
    pub const CRCB_WIDTH: usize = 0x0C;
    pub const CRCB_HEIGHT: usize = 0x10;
    pub const FRAME_NUM: usize = 0x14;
    pub const PLANE_BUFFER: usize = 0x00;
    pub const PLANE_ALLOCATE: usize = 0x08;
    pub const PLANE_PITCH: usize = 0x0C;
    pub const PLANE_LUMA: usize = 0;
    pub const PLANE_CR: usize = 1;
    pub const PLANE_CB: usize = 2;
    pub const PLANE_ALPHA: usize = 3;

    pub const fn plane(set: usize, plane: usize) -> usize {
        HEAD + set * SET_BYTES + plane * PLANE_BYTES
    }
}

/// Open flag: `name` is the address of the whole movie in memory, not something to open.
const OPEN_FROM_MEMORY: u32 = 0x0400_0000;
/// Container video flag: the movie carries an alpha plane.
const VIDEO_HAS_ALPHA: u32 = 0x0010_0000;

// ---------------------------------------------------------------------------------------------
// Container header
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovieHeader {
    /// `true` for the second-generation container (`KB2?`), `false` for the first (`BIK?`).
    pub generation_two: bool,
    pub revision: u8,
    pub frames: u32,
    pub width: u32,
    pub height: u32,
    pub frame_rate: u32,
    pub frame_rate_div: u32,
    pub video_flags: u32,
    pub audio_tracks: u32,
}

pub const HEADER_BYTES: usize = 44;

impl MovieHeader {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < HEADER_BYTES {
            return None;
        }
        let generation_two = match &bytes[0..3] {
            b"KB2" => true,
            b"BIK" => false,
            _ => return None,
        };
        let u32_at = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let header = Self {
            generation_two,
            revision: bytes[3],
            frames: u32_at(8),
            width: u32_at(20),
            height: u32_at(24),
            frame_rate: u32_at(28),
            frame_rate_div: u32_at(32),
            video_flags: u32_at(36),
            audio_tracks: u32_at(40),
        };
        let sane = header.frames >= 1
            && (1..=16384).contains(&header.width)
            && (1..=16384).contains(&header.height)
            && header.frame_rate >= 1
            && header.frame_rate_div >= 1;
        sane.then_some(header)
    }

    pub fn frame_duration(&self) -> Duration {
        Duration::from_secs_f64(f64::from(self.frame_rate_div) / f64::from(self.frame_rate))
    }

    /// Plane sizes: luma/alpha planes cover whole coding blocks (32 px for the second
    /// generation, 8 px for the first); chroma planes are half that in each direction.
    pub fn plane_sizes(&self) -> ((u32, u32), (u32, u32)) {
        let block = if self.generation_two { 32 } else { 8 };
        let round = |v: u32| v.div_ceil(block) * block;
        let (w, h) = (round(self.width), round(self.height));
        ((w, h), (w / 2, h / 2))
    }
}

// ---------------------------------------------------------------------------------------------
// Player state
// ---------------------------------------------------------------------------------------------

/// `true` when `HAMLET_BINK_FAST=1` is set (opt-in fast skip for stubbed null-decoded movies).
/// Default is `false` so playback remains timing-accurate at the movie's declared frame rate.
fn fast_mode() -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| std::env::var("HAMLET_BINK_FAST").is_ok_and(|v| v == "1"))
}

struct Movie {
    header: MovieHeader,
    /// The player object the title holds a pointer to.
    object: Box<[u8; player::BYTES]>,
    buffers: [u8; fb::BYTES],
    /// Wall-clock time at which frame `.1` was decoded; later frames are due relative to it.
    anchor: Option<(Instant, u32)>,
    paused: bool,
    will_loop: bool,
    fast: bool,
    decoded: u64,
}

// SAFETY: the plane pointers inside `buffers` are opaque title addresses, only written under the
// registry lock while the title's registration is current.
unsafe impl Send for Movie {}

impl Movie {
    fn new(header: MovieHeader) -> Self {
        Self::new_with_fast(header, fast_mode())
    }

    fn new_with_fast(header: MovieHeader, fast: bool) -> Self {
        let mut movie = Self {
            header,
            object: Box::new([0u8; player::BYTES]),
            buffers: [0u8; fb::BYTES],
            anchor: None,
            paused: false,
            will_loop: false,
            fast,
            decoded: 0,
        };
        movie.set(player::WIDTH, header.width);
        movie.set(player::HEIGHT, header.height);
        movie.set(player::FRAMES, header.frames);
        movie.set(player::FRAME_NUM, 1);
        movie.set(player::LAST_FRAME_NUM, u32::MAX);
        movie.set(player::FRAME_RATE, header.frame_rate);
        movie.set(player::FRAME_RATE_DIV, header.frame_rate_div);
        movie.set(player::NUM_TRACKS, 0);
        movie.set(player::PAUSED, 0);

        let ((ya_w, ya_h), (c_w, c_h)) = header.plane_sizes();
        movie.set_fb(fb::TOTAL_FRAMES, fb::SETS as u32);
        movie.set_fb(fb::YA_WIDTH, ya_w);
        movie.set_fb(fb::YA_HEIGHT, ya_h);
        movie.set_fb(fb::CRCB_WIDTH, c_w);
        movie.set_fb(fb::CRCB_HEIGHT, c_h);
        movie.set_fb(fb::FRAME_NUM, 0);
        let has_alpha = header.video_flags & VIDEO_HAS_ALPHA != 0;
        for set in 0..fb::SETS {
            for plane in 0..fb::PLANES {
                let wanted = plane <= fb::PLANE_CB || (plane == fb::PLANE_ALPHA && has_alpha);
                movie.set_fb(fb::plane(set, plane) + fb::PLANE_ALLOCATE, u32::from(wanted));
            }
        }
        movie
    }

    fn handle(&self) -> usize {
        self.object.as_ptr() as usize
    }

    fn get(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.object[offset..offset + 4].try_into().unwrap())
    }

    fn set(&mut self, offset: usize, value: u32) {
        self.object[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn get_fb(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.buffers[offset..offset + 4].try_into().unwrap())
    }

    fn set_fb(&mut self, offset: usize, value: u32) {
        self.buffers[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn plane_buffer(&self, set: usize, plane: usize) -> (usize, u32) {
        let base = fb::plane(set, plane);
        let ptr = usize::from_le_bytes(self.buffers[base..base + 8].try_into().unwrap());
        (ptr, self.get_fb(base + fb::PLANE_PITCH))
    }

    /// Paint every registered plane with video black (luma 0, chroma mid-point, alpha opaque),
    /// touching exactly the `width` bytes of each of the plane's rows that a decoder would.
    fn paint_registered_planes_black(&self) -> usize {
        let (ya_w, ya_h) = (self.get_fb(fb::YA_WIDTH) as usize, self.get_fb(fb::YA_HEIGHT) as usize);
        let (c_w, c_h) = (self.get_fb(fb::CRCB_WIDTH) as usize, self.get_fb(fb::CRCB_HEIGHT) as usize);
        let sets = (self.get_fb(fb::TOTAL_FRAMES) as usize).min(fb::SETS);
        let mut painted = 0;
        for set in 0..sets {
            for plane in 0..fb::PLANES {
                let (ptr, pitch) = self.plane_buffer(set, plane);
                let chroma = plane == fb::PLANE_CR || plane == fb::PLANE_CB;
                let (width, rows) = if chroma { (c_w, c_h) } else { (ya_w, ya_h) };
                if ptr == 0 || (pitch as usize) < width {
                    continue;
                }
                let value = match plane {
                    fb::PLANE_LUMA => 0x00,
                    fb::PLANE_ALPHA => 0xFF,
                    _ if chroma => 0x80,
                    _ => 0x00,
                };
                for row in 0..rows {
                    unsafe { std::ptr::write_bytes((ptr + row * pitch as usize) as *mut u8, value, width) };
                }
                painted += 1;
            }
        }
        painted
    }

    /// "Decode" the current frame: it becomes the last frame shown and the other plane set
    /// becomes current.
    fn decode_frame(&mut self) {
        let frame = self.get(player::FRAME_NUM);
        self.set(player::LAST_FRAME_NUM, frame);
        let sets = self.get_fb(fb::TOTAL_FRAMES).max(1);
        let current = self.get_fb(fb::FRAME_NUM);
        self.set_fb(fb::FRAME_NUM, (current + 1) % sets);
        if self.anchor.is_none() {
            self.anchor = Some((Instant::now(), frame));
        }
        self.decoded += 1;
    }

    fn next_frame(&mut self) {
        let frame = self.get(player::FRAME_NUM);
        if frame >= self.header.frames {
            // Past the end the player wraps; whether to stop there is the caller's decision.
            self.set(player::FRAME_NUM, 1);
            self.anchor = None;
        } else if self.fast {
            // Fast-skip mode (`HAMLET_BINK_FAST=1`): after decoding frame 1, advance directly to
            // the final frame so the title sees a clean 2-frame EOF without changing container
            // frame counts or frame-rate fields.
            self.set(player::FRAME_NUM, self.header.frames);
        } else {
            self.set(player::FRAME_NUM, frame + 1);
        }
    }

    fn goto(&mut self, frame: u32) {
        self.set(player::FRAME_NUM, frame.clamp(1, self.header.frames));
        self.anchor = None;
    }

    /// `true` while it is too early to show the frame after the last decoded one.
    fn must_wait(&self, now: Instant) -> bool {
        if self.paused {
            return true;
        }
        if self.fast {
            return false;
        }
        let Some((anchor_time, anchor_frame)) = self.anchor else {
            return false;
        };
        let last = self.get(player::LAST_FRAME_NUM);
        if last == u32::MAX || last < anchor_frame {
            return false;
        }
        let frames_ahead = last + 1 - anchor_frame;
        now < anchor_time + self.header.frame_duration() * frames_ahead
    }

    fn set_paused(&mut self, paused: bool) {
        if self.paused && !paused {
            // Resume: the next frame is due immediately and re-anchors the clock.
            self.anchor = None;
        }
        self.paused = paused;
        self.set(player::PAUSED, u32::from(paused));
    }
}

fn movies() -> MutexGuard<'static, HashMap<usize, Movie>> {
    static MOVIES: OnceLock<Mutex<HashMap<usize, Movie>>> = OnceLock::new();
    MOVIES.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner())
}

fn with_movie<R>(handle: usize, default: R, f: impl FnOnce(&mut Movie) -> R) -> R {
    match movies().get_mut(&handle) {
        Some(movie) => f(movie),
        None => default,
    }
}

/// Number of movies currently open (for the boot trace and tests).
pub fn open_movie_count() -> usize {
    movies().len()
}

// ---------------------------------------------------------------------------------------------
// Global setup entry points
// ---------------------------------------------------------------------------------------------

/// File callbacks the title installs with `BinkSetOSFileCallbacks` (open, read, seek, close).
pub static FILE_CALLBACKS: [AtomicUsize; 4] =
    [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];
/// Allocator pair installed with `BinkSetMemory` (alloc, free). Unused: Hamlet allocates its own.
pub static MEMORY_CALLBACKS: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub unsafe extern "system" fn bink_set_os_file_callbacks(open: usize, read: usize, seek: usize, close: usize) {
    for (slot, value) in FILE_CALLBACKS.iter().zip([open, read, seek, close]) {
        slot.store(value, Ordering::SeqCst);
    }
    event(format!(
        "Bink SetOSFileCallbacks(open={}, read={}, seek={}, close={})",
        rva(open),
        rva(read),
        rva(seek),
        rva(close)
    ));
}

pub unsafe extern "system" fn bink_set_memory(alloc: usize, free: usize) {
    MEMORY_CALLBACKS[0].store(alloc, Ordering::SeqCst);
    MEMORY_CALLBACKS[1].store(free, Ordering::SeqCst);
    event(format!("Bink SetMemory(alloc={}, free={})", rva(alloc), rva(free)));
}

/// Accepts the title's sound-output factory. It is never invoked while audio is not decoded.
pub unsafe extern "system" fn bink_set_sound_system(open: usize, param: usize) -> i32 {
    event(format!("Bink SetSoundSystem(open={}, param=0x{param:x}) -> 1", rva(open)));
    1
}

/// Background decode threads are not needed by the null decoder; report each as started so the
/// title keeps its normal threaded code path.
pub unsafe extern "system" fn bink_start_async_thread(index: i32, _param: *const c_void) -> i32 {
    event(format!("Bink StartAsyncThread(index={index}) -> 1"));
    1
}

pub unsafe extern "system" fn bink_request_stop_async_threads_multi(_threads: *const u32, _count: i32) {}

pub unsafe extern "system" fn bink_wait_stop_async_threads_multi(_threads: *const u32, _count: i32) {}

pub unsafe extern "system" fn bink_free_globals() {}

/// No platform objects (thread handles and the like) are exposed.
pub unsafe extern "system" fn bink_get_platform_info(_kind: i32, _out: *mut c_void) -> i32 {
    0
}

// ---------------------------------------------------------------------------------------------
// Per-movie entry points
// ---------------------------------------------------------------------------------------------

pub unsafe extern "system" fn bink_open_with_options(name: *const c_void, _options: *const c_void, flags: u32) -> *mut c_void {
    static SITE: AtomicUsize = AtomicUsize::new(0);
    let header = if name.is_null() {
        Err("null name")
    } else if flags & OPEN_FROM_MEMORY == 0 {
        // Opening through the title's file callbacks is not implemented yet.
        Err("not a from-memory open")
    } else {
        // SAFETY: with the from-memory flag the title guarantees `name` addresses the movie.
        let head = unsafe { std::slice::from_raw_parts(name as *const u8, HEADER_BYTES) };
        MovieHeader::parse(head).ok_or("unrecognised container header")
    };
    match header {
        Ok(header) => {
            let movie = Movie::new(header);
            let fast = movie.fast;
            let handle = movie.handle();
            movies().insert(handle, movie);
            event_limited(&SITE, 64, || {
                format!(
                    "Bink OpenWithOptions(flags=0x{flags:08x}) -> movie 0x{handle:x}: {}x{}, {} frames at {}/{} fps, \
                     video_flags=0x{:08x}, audio_tracks={} (null decoder: {}black frames, no audio)",
                    header.width,
                    header.height,
                    header.frames,
                    header.frame_rate,
                    header.frame_rate_div,
                    header.video_flags,
                    header.audio_tracks,
                    if fast { "fast-skip, " } else { "" }
                )
            });
            handle as *mut c_void
        }
        Err(why) => {
            event_limited(&SITE, 64, || format!("Bink OpenWithOptions(flags=0x{flags:08x}) -> NULL ({why})"));
            std::ptr::null_mut()
        }
    }
}

pub unsafe extern "system" fn bink_close(handle: usize) {
    static SITE: AtomicUsize = AtomicUsize::new(0);
    let closed = movies().remove(&handle);
    event_limited(&SITE, 64, || match &closed {
        Some(m) => format!(
            "Bink Close(0x{handle:x}) after {} decoded frames (last frame {} of {})",
            m.decoded,
            m.get(player::LAST_FRAME_NUM) as i32,
            m.header.frames
        ),
        None => format!("Bink Close(0x{handle:x}) unknown handle"),
    });
}

pub unsafe extern "system" fn bink_get_frame_buffers_info(handle: usize, out: *mut u8) {
    if out.is_null() {
        return;
    }
    with_movie(handle, (), |movie| unsafe {
        std::ptr::copy_nonoverlapping(movie.buffers.as_ptr(), out, fb::BYTES);
    });
}

pub unsafe extern "system" fn bink_register_frame_buffers(handle: usize, buffers: *const u8) {
    static SITE: AtomicUsize = AtomicUsize::new(0);
    if buffers.is_null() {
        return;
    }
    with_movie(handle, (), |movie| {
        // Keep the title's plane pointers and pitches; sizes and the current-set index stay ours.
        let mut incoming = [0u8; fb::BYTES];
        unsafe { std::ptr::copy_nonoverlapping(buffers, incoming.as_mut_ptr(), fb::BYTES) };
        for set in 0..fb::SETS {
            for plane in 0..fb::PLANES {
                let base = fb::plane(set, plane);
                movie.buffers[base + fb::PLANE_BUFFER..base + fb::PLANE_BUFFER + 8]
                    .copy_from_slice(&incoming[base + fb::PLANE_BUFFER..base + fb::PLANE_BUFFER + 8]);
                movie.buffers[base + fb::PLANE_PITCH..base + fb::PLANE_PITCH + 4]
                    .copy_from_slice(&incoming[base + fb::PLANE_PITCH..base + fb::PLANE_PITCH + 4]);
            }
        }
        let painted = movie.paint_registered_planes_black();
        event_limited(&SITE, 16, || {
            let (ptr, pitch) = movie.plane_buffer(0, fb::PLANE_LUMA);
            format!(
                "Bink RegisterFrameBuffers(0x{handle:x}): {painted} planes painted black (set 0 luma at 0x{ptr:x}, pitch {pitch})"
            )
        });
    });
}

pub unsafe extern "system" fn bink_do_frame(handle: usize) -> i32 {
    with_movie(handle, 0, |movie| {
        movie.decode_frame();
        0
    })
}

pub unsafe extern "system" fn bink_do_frame_async_multi(handle: usize, _threads: *const u32, _count: i32) -> i32 {
    with_movie(handle, 0, |movie| {
        movie.decode_frame();
        1
    })
}

/// The frame is always complete by the time the title waits for it.
pub unsafe extern "system" fn bink_do_frame_async_wait(_handle: usize, _microseconds: i32) -> i32 {
    1
}

pub unsafe extern "system" fn bink_next_frame(handle: usize) {
    with_movie(handle, (), Movie::next_frame);
}

/// Non-zero while it is too early for the next frame.
pub unsafe extern "system" fn bink_wait(handle: usize) -> i32 {
    with_movie(handle, 0, |movie| i32::from(movie.must_wait(Instant::now())))
}

/// The null decoder never falls behind, so no frame needs skipping.
pub unsafe extern "system" fn bink_should_skip(_handle: usize) -> i32 {
    0
}

pub unsafe extern "system" fn bink_pause(handle: usize, pause: i32) -> i32 {
    with_movie(handle, 0, |movie| {
        movie.set_paused(pause != 0);
        i32::from(movie.paused)
    })
}

pub unsafe extern "system" fn bink_goto(handle: usize, frame: u32, _flags: i32) {
    with_movie(handle, (), |movie| movie.goto(frame));
}

/// Every frame of a null-decoded movie can be shown on its own, so each is its own key frame.
pub unsafe extern "system" fn bink_get_key_frame(handle: usize, frame: u32, _flags: i32) -> u32 {
    with_movie(handle, frame, |movie| frame.clamp(1, movie.header.frames))
}

pub unsafe extern "system" fn bink_set_will_loop(handle: usize, will_loop: i32) {
    with_movie(handle, (), |movie| movie.will_loop = will_loop != 0);
}

pub unsafe extern "system" fn bink_set_volume(_handle: usize, _track: u32, _volume: i32) {}

/// `(symbol, entry point)` for every `bink2scarlett.dll` import Hamlet serves.
pub fn exports() -> Vec<(&'static str, usize)> {
    vec![
        ("BinkClose", bink_close as *const () as usize),
        ("BinkDoFrame", bink_do_frame as *const () as usize),
        ("BinkDoFrameAsyncMulti", bink_do_frame_async_multi as *const () as usize),
        ("BinkDoFrameAsyncWait", bink_do_frame_async_wait as *const () as usize),
        ("BinkFreeGlobals", bink_free_globals as *const () as usize),
        ("BinkGetFrameBuffersInfo", bink_get_frame_buffers_info as *const () as usize),
        ("BinkGetKeyFrame", bink_get_key_frame as *const () as usize),
        ("BinkGetPlatformInfo", bink_get_platform_info as *const () as usize),
        ("BinkGoto", bink_goto as *const () as usize),
        ("BinkNextFrame", bink_next_frame as *const () as usize),
        ("BinkOpenWithOptions", bink_open_with_options as *const () as usize),
        ("BinkPause", bink_pause as *const () as usize),
        ("BinkRegisterFrameBuffers", bink_register_frame_buffers as *const () as usize),
        ("BinkRequestStopAsyncThreadsMulti", bink_request_stop_async_threads_multi as *const () as usize),
        ("BinkSetMemory", bink_set_memory as *const () as usize),
        ("BinkSetOSFileCallbacks", bink_set_os_file_callbacks as *const () as usize),
        ("BinkSetSoundSystem", bink_set_sound_system as *const () as usize),
        ("BinkSetVolume", bink_set_volume as *const () as usize),
        ("BinkSetWillLoop", bink_set_will_loop as *const () as usize),
        ("BinkShouldSkip", bink_should_skip as *const () as usize),
        ("BinkStartAsyncThread", bink_start_async_thread as *const () as usize),
        ("BinkWait", bink_wait as *const () as usize),
        ("BinkWaitStopAsyncThreadsMulti", bink_wait_stop_async_threads_multi as *const () as usize),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container header for a `width`x`height` movie of `frames` frames at `fps` frames/s.
    fn header_bytes(signature: &[u8; 4], frames: u32, width: u32, height: u32, fps: u32, video_flags: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(signature);
        for value in [0x1000u32, frames, 0x800, frames, width, height, fps, 1, video_flags, 1] {
            b.extend_from_slice(&value.to_le_bytes());
        }
        b.resize(256, 0);
        b
    }

    fn field(handle: usize, offset: usize) -> u32 {
        unsafe { ((handle + offset) as *const u32).read_unaligned() }
    }

    #[test]
    fn parses_container_header_and_rejects_garbage() {
        let bytes = header_bytes(b"KB2n", 450, 3840, 2160, 30, 0x0004_0012);
        let h = MovieHeader::parse(&bytes).expect("valid header");
        assert!(h.generation_two);
        assert_eq!((h.revision, h.frames, h.width, h.height), (b'n', 450, 3840, 2160));
        assert_eq!((h.frame_rate, h.frame_rate_div, h.audio_tracks), (30, 1, 1));
        assert_eq!(h.plane_sizes(), ((3840, 2176), (1920, 1088)));
        assert!((h.frame_duration().as_secs_f64() - 1.0 / 30.0).abs() < 1e-9);

        assert!(MovieHeader::parse(&bytes[..HEADER_BYTES - 1]).is_none(), "truncated");
        assert!(MovieHeader::parse(&header_bytes(b"RIFF", 10, 64, 64, 30, 0)).is_none(), "wrong signature");
        assert!(MovieHeader::parse(&header_bytes(b"KB2n", 0, 64, 64, 30, 0)).is_none(), "no frames");
        assert!(MovieHeader::parse(&header_bytes(b"KB2n", 10, 64, 64, 0, 0)).is_none(), "zero frame rate");

        let first_generation = MovieHeader::parse(&header_bytes(b"BIKi", 10, 100, 50, 15, 0)).unwrap();
        assert_eq!(first_generation.plane_sizes(), ((104, 56), (52, 28)));
    }

    #[test]
    fn open_reports_movie_fields_and_close_releases() {
        let bytes = header_bytes(b"KB2n", 450, 3840, 2160, 30, 0);
        let handle = unsafe { bink_open_with_options(bytes.as_ptr() as *const c_void, std::ptr::null(), OPEN_FROM_MEMORY) } as usize;
        assert_ne!(handle, 0);
        assert_eq!(field(handle, player::WIDTH), 3840);
        assert_eq!(field(handle, player::HEIGHT), 2160);
        assert_eq!(field(handle, player::FRAMES), 450);
        assert_eq!(field(handle, player::FRAME_NUM), 1);
        assert_eq!(field(handle, player::LAST_FRAME_NUM), u32::MAX);
        assert_eq!((field(handle, player::FRAME_RATE), field(handle, player::FRAME_RATE_DIV)), (30, 1));
        assert_eq!(field(handle, player::NUM_TRACKS), 0, "no audio track is offered until audio decodes");

        let mut info = [0u8; fb::BYTES];
        unsafe { bink_get_frame_buffers_info(handle, info.as_mut_ptr()) };
        let u32_at = |o: usize| u32::from_le_bytes(info[o..o + 4].try_into().unwrap());
        assert_eq!(u32_at(fb::TOTAL_FRAMES), 2);
        assert_eq!((u32_at(fb::YA_WIDTH), u32_at(fb::YA_HEIGHT)), (3840, 2176));
        assert_eq!((u32_at(fb::CRCB_WIDTH), u32_at(fb::CRCB_HEIGHT)), (1920, 1088));
        for set in 0..fb::SETS {
            let wanted: Vec<u32> =
                (0..fb::PLANES).map(|p| u32_at(fb::plane(set, p) + fb::PLANE_ALLOCATE)).collect();
            assert_eq!(wanted, [1, 1, 1, 0, 0], "luma and chroma only without the alpha flag");
        }

        unsafe { bink_close(handle) };
        assert_eq!(unsafe { bink_wait(handle) }, 0, "closed handle is inert");
        assert_eq!(unsafe { bink_do_frame_async_multi(handle, std::ptr::null(), 0) }, 0);
    }

    #[test]
    fn alpha_flag_requests_an_alpha_plane() {
        let bytes = header_bytes(b"KB2n", 4, 64, 64, 30, VIDEO_HAS_ALPHA);
        let handle = unsafe { bink_open_with_options(bytes.as_ptr() as *const c_void, std::ptr::null(), OPEN_FROM_MEMORY) } as usize;
        let mut info = [0u8; fb::BYTES];
        unsafe { bink_get_frame_buffers_info(handle, info.as_mut_ptr()) };
        let base = fb::plane(0, fb::PLANE_ALPHA) + fb::PLANE_ALLOCATE;
        assert_eq!(u32::from_le_bytes(info[base..base + 4].try_into().unwrap()), 1);
        unsafe { bink_close(handle) };
    }

    #[test]
    fn open_refuses_what_it_cannot_play() {
        let good = header_bytes(b"KB2n", 4, 64, 64, 30, 0);
        let bad = header_bytes(b"XXXX", 4, 64, 64, 30, 0);
        unsafe {
            assert!(bink_open_with_options(std::ptr::null(), std::ptr::null(), OPEN_FROM_MEMORY).is_null());
            assert!(bink_open_with_options(bad.as_ptr() as *const c_void, std::ptr::null(), OPEN_FROM_MEMORY).is_null());
            assert!(bink_open_with_options(good.as_ptr() as *const c_void, std::ptr::null(), 0).is_null(), "file-callback opens");
        }
    }

    #[test]
    fn frames_advance_in_order_and_wrap() {
        let bytes = header_bytes(b"KB2n", 3, 64, 64, 1000, 0);
        let handle = unsafe { bink_open_with_options(bytes.as_ptr() as *const c_void, std::ptr::null(), OPEN_FROM_MEMORY) } as usize;
        let mut shown = Vec::new();
        let mut current_sets = Vec::new();
        for _ in 0..3 {
            assert_eq!(unsafe { bink_do_frame_async_multi(handle, std::ptr::null(), 0) }, 1);
            assert_eq!(unsafe { bink_do_frame_async_wait(handle, -1) }, 1);
            shown.push(field(handle, player::LAST_FRAME_NUM));
            let mut info = [0u8; fb::BYTES];
            unsafe { bink_get_frame_buffers_info(handle, info.as_mut_ptr()) };
            current_sets.push(u32::from_le_bytes(info[fb::FRAME_NUM..fb::FRAME_NUM + 4].try_into().unwrap()));
            unsafe { bink_next_frame(handle) };
        }
        assert_eq!(shown, [1, 2, 3]);
        assert_eq!(current_sets, [1, 0, 1], "plane sets alternate");
        assert_eq!(field(handle, player::FRAME_NUM), 1, "wraps after the last frame");

        unsafe { bink_goto(handle, 99, 0) };
        assert_eq!(field(handle, player::FRAME_NUM), 3, "goto clamps to the movie");
        assert_eq!(unsafe { bink_get_key_frame(handle, 0, 0) }, 1);
        unsafe { bink_close(handle) };
    }

    #[test]
    fn wait_paces_playback_at_the_movie_frame_rate() {
        // 20 frames/s: the frame after the first is due 50 ms after it was decoded.
        let bytes = header_bytes(b"KB2n", 100, 64, 64, 20, 0);
        let handle = unsafe { bink_open_with_options(bytes.as_ptr() as *const c_void, std::ptr::null(), OPEN_FROM_MEMORY) } as usize;
        assert_eq!(unsafe { bink_wait(handle) }, 0, "first frame is due at once");
        let started = Instant::now();
        unsafe { bink_do_frame(handle) };
        assert_eq!(unsafe { bink_wait(handle) }, 1, "too early for frame 2");
        while unsafe { bink_wait(handle) } != 0 {
            std::thread::sleep(Duration::from_millis(1));
            assert!(started.elapsed() < Duration::from_secs(5), "wait never released");
        }
        let waited = started.elapsed();
        assert!(waited >= Duration::from_millis(45), "released after {waited:?}");

        // Paused: always wait. Resumed: next frame is due immediately.
        assert_eq!(unsafe { bink_pause(handle, 1) }, 1);
        assert_eq!(field(handle, player::PAUSED), 1);
        assert_eq!(unsafe { bink_wait(handle) }, 1);
        assert_eq!(unsafe { bink_pause(handle, 0) }, 0);
        assert_eq!(field(handle, player::PAUSED), 0);
        assert_eq!(unsafe { bink_wait(handle) }, 0);
        unsafe { bink_close(handle) };
    }

    #[test]
    fn registered_planes_are_painted_black_within_their_rows() {
        let bytes = header_bytes(b"KB2n", 2, 64, 32, 30, 0);
        let handle = unsafe { bink_open_with_options(bytes.as_ptr() as *const c_void, std::ptr::null(), OPEN_FROM_MEMORY) } as usize;
        let mut info = [0u8; fb::BYTES];
        unsafe { bink_get_frame_buffers_info(handle, info.as_mut_ptr()) };

        // 64x32 luma with pitch 80, 32x16 chroma with pitch 40; 0xAA marks untouched bytes.
        let (luma_pitch, chroma_pitch) = (80usize, 40usize);
        let mut luma = vec![0xAAu8; luma_pitch * 32];
        let mut cr = vec![0xAAu8; chroma_pitch * 16];
        let mut cb = vec![0xAAu8; chroma_pitch * 16];
        let mut put = |plane: usize, ptr: *mut u8, pitch: usize| {
            let base = fb::plane(0, plane);
            info[base..base + 8].copy_from_slice(&(ptr as usize).to_le_bytes());
            info[base + fb::PLANE_PITCH..base + fb::PLANE_PITCH + 4].copy_from_slice(&(pitch as u32).to_le_bytes());
        };
        put(fb::PLANE_LUMA, luma.as_mut_ptr(), luma_pitch);
        put(fb::PLANE_CR, cr.as_mut_ptr(), chroma_pitch);
        put(fb::PLANE_CB, cb.as_mut_ptr(), chroma_pitch);
        unsafe { bink_register_frame_buffers(handle, info.as_ptr()) };

        for row in 0..32 {
            assert!(luma[row * luma_pitch..row * luma_pitch + 64].iter().all(|&b| b == 0x00));
            assert!(luma[row * luma_pitch + 64..(row + 1) * luma_pitch].iter().all(|&b| b == 0xAA), "row padding untouched");
        }
        for plane in [&cr, &cb] {
            for row in 0..16 {
                assert!(plane[row * chroma_pitch..row * chroma_pitch + 32].iter().all(|&b| b == 0x80));
                assert!(plane[row * chroma_pitch + 32..(row + 1) * chroma_pitch].iter().all(|&b| b == 0xAA));
            }
        }

        // The title's pointers come back from a later info query.
        let mut again = [0u8; fb::BYTES];
        unsafe { bink_get_frame_buffers_info(handle, again.as_mut_ptr()) };
        let base = fb::plane(0, fb::PLANE_LUMA);
        assert_eq!(usize::from_le_bytes(again[base..base + 8].try_into().unwrap()), luma.as_ptr() as usize);
        unsafe { bink_close(handle) };
    }

    #[test]
    fn fast_mode_completes_rapidly_without_pacing_or_underflow() {
        let header = MovieHeader::parse(&header_bytes(b"KB2n", 450, 3840, 2160, 30, 0)).unwrap();

        // Default mode paces at the container frame rate and advances one frame at a time.
        let mut normal = Movie::new_with_fast(header, false);
        let now = Instant::now();
        assert!(!normal.must_wait(now), "first frame due immediately in default mode");
        normal.decode_frame();
        assert_eq!(normal.get(player::LAST_FRAME_NUM), 1);
        assert!(normal.must_wait(Instant::now()), "default mode paces frame 2");
        normal.next_frame();
        assert_eq!(normal.get(player::FRAME_NUM), 2);
        assert_eq!(normal.get(player::FRAMES), 450);

        // Fast mode preserves container metadata, never waits (unless paused), and hits EOF in 2 frames.
        let mut fast = Movie::new_with_fast(header, true);
        assert_eq!(fast.get(player::FRAMES), 450);
        assert_eq!(fast.get(player::FRAME_RATE), 30);
        assert_eq!(fast.get(player::FRAME_RATE_DIV), 1);
        assert!(!fast.must_wait(Instant::now()));

        fast.decode_frame();
        assert_eq!(fast.get(player::LAST_FRAME_NUM), 1);
        assert!(!fast.must_wait(Instant::now()), "fast mode returns BinkWait=0 immediately");
        fast.next_frame();
        assert_eq!(fast.get(player::FRAME_NUM), 450, "fast mode jumps to final frame");

        fast.decode_frame();
        assert_eq!(fast.get(player::LAST_FRAME_NUM), 450, "reaches EOF on frame 2");
        assert_eq!(fast.decoded, 2);
        assert!(!fast.must_wait(Instant::now()));

        // Extra next_frame wraps cleanly to frame 1.
        fast.next_frame();
        assert_eq!(fast.get(player::FRAME_NUM), 1);

        // Pause still blocks BinkWait in fast mode and unpauses cleanly.
        fast.set_paused(true);
        assert!(fast.must_wait(Instant::now()));
        fast.set_paused(false);
        assert!(!fast.must_wait(Instant::now()));
    }

    #[test]
    fn fast_mode_handles_single_and_two_frame_movies() {
        for total in [1u32, 2u32] {
            let header = MovieHeader::parse(&header_bytes(b"KB2n", total, 64, 64, 30, 0)).unwrap();
            let mut m = Movie::new_with_fast(header, true);
            assert_eq!(m.get(player::FRAMES), total);
            assert_eq!(m.get(player::FRAME_NUM), 1);
            let mut seen = Vec::new();
            loop {
                assert!(!m.must_wait(Instant::now()));
                m.decode_frame();
                let last = m.get(player::LAST_FRAME_NUM);
                seen.push(last);
                if last >= m.get(player::FRAMES) {
                    break;
                }
                m.next_frame();
            }
            if total == 1 {
                assert_eq!(seen, [1]);
            } else {
                assert_eq!(seen, [1, 2]);
            }
            // Wrapping past EOF does not underflow or leave 0.
            m.next_frame();
            assert_eq!(m.get(player::FRAME_NUM), 1);
        }
    }
}
