//! Host input behind the GameInput gamepad Hamlet reports: an XInput controller
//! (`xinput1_4.dll`, loaded on first use), the keyboard while one of this process's windows
//! has the focus, and an opt-in scripted press for unattended checks.
//!
//! Keyboard map: Enter / Space = A, Escape / Backspace = B, arrows or W/A/S/D = D-pad,
//! Tab = Menu, Shift = View, Q / E = left / right shoulder, F = X, R = Y.
//!
//! `HAMLET_AUTO_PRESS_A_MS=<ms>[,<ms>...]` (off by default) holds A for
//! [`AUTO_PRESS_HOLD_MS`] at each listed time, measured from the first GameInput creation.
//! `HAMLET_AUTO_INPUT_SCRIPT` (wins over it) runs ordered steps with time, frame or relative
//! anchors and any buttons, e.g. `t8000:A, f1350:A, +3000:DOWN, +500:A@300`
//! ([`parse_input_script`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `GameInputGamepadButtons` bits (GameInput.h).
pub mod buttons {
    pub const MENU: u32 = 0x0001;
    pub const VIEW: u32 = 0x0002;
    pub const A: u32 = 0x0004;
    pub const B: u32 = 0x0008;
    pub const X: u32 = 0x0010;
    pub const Y: u32 = 0x0020;
    pub const DPAD_UP: u32 = 0x0040;
    pub const DPAD_DOWN: u32 = 0x0080;
    pub const DPAD_LEFT: u32 = 0x0100;
    pub const DPAD_RIGHT: u32 = 0x0200;
    pub const LEFT_SHOULDER: u32 = 0x0400;
    pub const RIGHT_SHOULDER: u32 = 0x0800;
    pub const LEFT_THUMB: u32 = 0x1000;
    pub const RIGHT_THUMB: u32 = 0x2000;
}

/// `GameInputUiNavigationButtons` bits (GameInput.h).
pub mod ui_nav {
    pub const MENU: u32 = 0x0001;
    pub const VIEW: u32 = 0x0002;
    pub const ACCEPT: u32 = 0x0004;
    pub const CANCEL: u32 = 0x0008;
    pub const UP: u32 = 0x0010;
    pub const DOWN: u32 = 0x0020;
    pub const LEFT: u32 = 0x0040;
    pub const RIGHT: u32 = 0x0080;
    pub const CONTEXT1: u32 = 0x0100;
    pub const CONTEXT2: u32 = 0x0200;
    pub const PAGE_LEFT: u32 = 0x4000;
    pub const PAGE_RIGHT: u32 = 0x8000;
}

/// `GameInputGamepadState` (GameInput.h): `buttons` then six floats, 28 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GamepadState {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_thumbstick_x: f32,
    pub left_thumbstick_y: f32,
    pub right_thumbstick_x: f32,
    pub right_thumbstick_y: f32,
}
const _: () = assert!(size_of::<GamepadState>() == 28);

impl GamepadState {
    /// The `GameInputUiNavigationButtons` a controller in this state reports.
    pub fn ui_navigation(&self) -> u32 {
        use buttons as g;
        let map = [
            (g::MENU, ui_nav::MENU),
            (g::VIEW, ui_nav::VIEW),
            (g::A, ui_nav::ACCEPT),
            (g::B, ui_nav::CANCEL),
            (g::X, ui_nav::CONTEXT1),
            (g::Y, ui_nav::CONTEXT2),
            (g::DPAD_UP, ui_nav::UP),
            (g::DPAD_DOWN, ui_nav::DOWN),
            (g::DPAD_LEFT, ui_nav::LEFT),
            (g::DPAD_RIGHT, ui_nav::RIGHT),
            (g::LEFT_SHOULDER, ui_nav::PAGE_LEFT),
            (g::RIGHT_SHOULDER, ui_nav::PAGE_RIGHT),
        ];
        let mut out = map.iter().filter(|(b, _)| self.buttons & b != 0).fold(0, |a, (_, u)| a | u);
        // The left stick navigates too.
        if self.left_thumbstick_y > 0.5 {
            out |= ui_nav::UP;
        }
        if self.left_thumbstick_y < -0.5 {
            out |= ui_nav::DOWN;
        }
        if self.left_thumbstick_x < -0.5 {
            out |= ui_nav::LEFT;
        }
        if self.left_thumbstick_x > 0.5 {
            out |= ui_nav::RIGHT;
        }
        out
    }
}

/// `XINPUT_GAMEPAD.wButtons` bits (public Win32 XInput API).
pub mod xinput {
    pub const DPAD_UP: u16 = 0x0001;
    pub const DPAD_DOWN: u16 = 0x0002;
    pub const DPAD_LEFT: u16 = 0x0004;
    pub const DPAD_RIGHT: u16 = 0x0008;
    pub const START: u16 = 0x0010;
    pub const BACK: u16 = 0x0020;
    pub const LEFT_THUMB: u16 = 0x0040;
    pub const RIGHT_THUMB: u16 = 0x0080;
    pub const LEFT_SHOULDER: u16 = 0x0100;
    pub const RIGHT_SHOULDER: u16 = 0x0200;
    pub const A: u16 = 0x1000;
    pub const B: u16 = 0x2000;
    pub const X: u16 = 0x4000;
    pub const Y: u16 = 0x8000;
    pub const LEFT_DEADZONE: i16 = 7849;
    pub const RIGHT_DEADZONE: i16 = 8689;
}

/// `XINPUT_STATE`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XInputState {
    pub packet: u32,
    pub buttons: u16,
    pub left_trigger: u8,
    pub right_trigger: u8,
    pub thumb_lx: i16,
    pub thumb_ly: i16,
    pub thumb_rx: i16,
    pub thumb_ry: i16,
}

/// Map one XInput controller state to GameInput's gamepad state.
pub fn from_xinput(x: &XInputState) -> GamepadState {
    use buttons as g;
    let map = [
        (xinput::DPAD_UP, g::DPAD_UP),
        (xinput::DPAD_DOWN, g::DPAD_DOWN),
        (xinput::DPAD_LEFT, g::DPAD_LEFT),
        (xinput::DPAD_RIGHT, g::DPAD_RIGHT),
        (xinput::START, g::MENU),
        (xinput::BACK, g::VIEW),
        (xinput::LEFT_THUMB, g::LEFT_THUMB),
        (xinput::RIGHT_THUMB, g::RIGHT_THUMB),
        (xinput::LEFT_SHOULDER, g::LEFT_SHOULDER),
        (xinput::RIGHT_SHOULDER, g::RIGHT_SHOULDER),
        (xinput::A, g::A),
        (xinput::B, g::B),
        (xinput::X, g::X),
        (xinput::Y, g::Y),
    ];
    let stick = |v: i16, dead: i16| {
        if v.unsigned_abs() <= dead as u16 { 0.0 } else { (v as f32 / 32767.0).clamp(-1.0, 1.0) }
    };
    GamepadState {
        buttons: map.iter().filter(|(x_bit, _)| x.buttons & x_bit != 0).fold(0, |a, (_, b)| a | b),
        left_trigger: x.left_trigger as f32 / 255.0,
        right_trigger: x.right_trigger as f32 / 255.0,
        left_thumbstick_x: stick(x.thumb_lx, xinput::LEFT_DEADZONE),
        left_thumbstick_y: stick(x.thumb_ly, xinput::LEFT_DEADZONE),
        right_thumbstick_x: stick(x.thumb_rx, xinput::RIGHT_DEADZONE),
        right_thumbstick_y: stick(x.thumb_ry, xinput::RIGHT_DEADZONE),
    }
}

/// Keyboard map: `(virtual key, gamepad button)`.
pub const KEY_MAP: &[(i32, u32)] = &[
    (0x0D, buttons::A),              // VK_RETURN
    (0x20, buttons::A),              // VK_SPACE
    (0x1B, buttons::B),              // VK_ESCAPE
    (0x08, buttons::B),              // VK_BACK
    (0x26, buttons::DPAD_UP),        // VK_UP
    (b'W' as i32, buttons::DPAD_UP),
    (0x28, buttons::DPAD_DOWN),      // VK_DOWN
    (b'S' as i32, buttons::DPAD_DOWN),
    (0x25, buttons::DPAD_LEFT),      // VK_LEFT
    (b'A' as i32, buttons::DPAD_LEFT),
    (0x27, buttons::DPAD_RIGHT),     // VK_RIGHT
    (b'D' as i32, buttons::DPAD_RIGHT),
    (0x09, buttons::MENU),           // VK_TAB
    (0x10, buttons::VIEW),           // VK_SHIFT
    (b'Q' as i32, buttons::LEFT_SHOULDER),
    (b'E' as i32, buttons::RIGHT_SHOULDER),
    (b'F' as i32, buttons::X),
    (b'R' as i32, buttons::Y),
];

/// How long each scripted press holds A.
pub const AUTO_PRESS_HOLD_MS: u64 = 200;

/// Parse `HAMLET_AUTO_PRESS_A_MS` (`"5000"` or `"5000,9000"`; anything else = off).
pub fn parse_auto_press(spec: &str) -> Vec<u64> {
    let mut v: Vec<u64> = spec.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    v.sort_unstable();
    v
}

/// `true` while a scripted press is held at `elapsed_ms`.
pub fn auto_press_active(times: &[u64], elapsed_ms: u64) -> bool {
    times.iter().any(|&t| elapsed_ms >= t && elapsed_ms < t + AUTO_PRESS_HOLD_MS)
}

/// Anchor of one scripted input step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// Milliseconds since the first GameInput creation.
    Time(u64),
    /// `PresentX` count reaches this frame.
    Frame(u64),
    /// Milliseconds after the previous step was first observed by a poll.
    After(u64),
}

/// One `HAMLET_AUTO_INPUT_SCRIPT` step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptStep {
    pub anchor: Anchor,
    pub buttons: u32,
    pub hold_ms: u64,
    pub text: String,
}

/// Script-only bits above the 16 GameInput buttons: full stick deflections while held.
pub mod stick_bits {
    pub const RS_UP: u32 = 1 << 16;
    pub const RS_DOWN: u32 = 1 << 17;
    pub const LS_UP: u32 = 1 << 18;
    pub const LS_DOWN: u32 = 1 << 19;
    pub const ALL: u32 = RS_UP | RS_DOWN | LS_UP | LS_DOWN;
}

/// Gamepad button by script name (`A B X Y UP DOWN LEFT RIGHT MENU VIEW LB RB LS RS`, and the
/// stick deflections `RSUP RSDOWN LSUP LSDOWN`).
pub fn button_by_name(n: &str) -> Option<u32> {
    use buttons::*;
    Some(match n.to_ascii_uppercase().as_str() {
        "RSUP" => stick_bits::RS_UP,
        "RSDOWN" => stick_bits::RS_DOWN,
        "LSUP" => stick_bits::LS_UP,
        "LSDOWN" => stick_bits::LS_DOWN,
        "A" => A,
        "B" => B,
        "X" => X,
        "Y" => Y,
        "UP" => DPAD_UP,
        "DOWN" => DPAD_DOWN,
        "LEFT" => DPAD_LEFT,
        "RIGHT" => DPAD_RIGHT,
        "MENU" | "START" => MENU,
        "VIEW" | "BACK" => VIEW,
        "LB" => LEFT_SHOULDER,
        "RB" => RIGHT_SHOULDER,
        "LS" => LEFT_THUMB,
        "RS" => RIGHT_THUMB,
        _ => return None,
    })
}

/// Parse `step ("," step)*`, `step = anchor ":" buttons ["@" hold_ms]`, `anchor = t<ms> |
/// <ms> | f<frame> | +<ms>`, `buttons = name ("+" name)*`. Bad steps are skipped.
pub fn parse_input_script(spec: &str) -> Vec<ScriptStep> {
    spec.split(',')
        .filter_map(|raw| {
            let s = raw.trim();
            let (anchor, rest) = s.split_once(':')?;
            let anchor = anchor.trim();
            let num = |t: &str| t.trim().parse::<u64>().ok();
            let anchor = if let Some(v) = anchor.strip_prefix('t') {
                Anchor::Time(num(v)?)
            } else if let Some(v) = anchor.strip_prefix('f') {
                Anchor::Frame(num(v)?)
            } else if let Some(v) = anchor.strip_prefix('+') {
                Anchor::After(num(v)?)
            } else {
                Anchor::Time(num(anchor)?)
            };
            let (names, hold) = match rest.split_once('@') {
                Some((n, h)) => (n, num(h)?),
                None => (rest, AUTO_PRESS_HOLD_MS),
            };
            let mut b = 0;
            for n in names.split('+') {
                b |= button_by_name(n.trim())?;
            }
            (b != 0 && hold > 0).then(|| ScriptStep { anchor, buttons: b, hold_ms: hold, text: s.to_string() })
        })
        .collect()
}

/// What one poll of the script did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScriptPoll {
    pub buttons: u32,
    /// `(step index, step text)` first observed held by this poll.
    pub started: Vec<(usize, String)>,
    /// Steps whose hold window ended without any poll seeing them. Since m6 p3g such a step is
    /// not dropped: its hold starts at this poll instead (it is also in `started`), so a press
    /// survives a frame longer than its hold (run `g1`: frames of 1.4 to 2.8 s under the
    /// validation layer lost 10 of 20 steps and the run never left the setup screens).
    pub missed: Vec<(usize, String)>,
}

/// Runs the steps in order: a step is armed once the previous one finished its hold.
#[derive(Debug, Clone, Default)]
pub struct ScriptRunner {
    pub steps: Vec<ScriptStep>,
    next: usize,
    /// Start of the current step's hold (ms), once known.
    start: Option<u64>,
    seen: bool,
    prev_seen_ms: Option<u64>,
    /// Start of the hold of a step delivered late (its own window passed unseen).
    late_from: Option<u64>,
}

impl ScriptRunner {
    pub fn new(steps: Vec<ScriptStep>) -> Self {
        Self { steps, ..Default::default() }
    }

    pub fn done(&self) -> bool {
        self.next >= self.steps.len()
    }

    /// Buttons held at `elapsed_ms` with `frame` presents so far.
    pub fn poll(&mut self, elapsed_ms: u64, frame: u64) -> ScriptPoll {
        let mut out = ScriptPoll::default();
        // A step never starts in the poll that ended the one before it: the title gets one
        // reading with the buttons up between two steps (two presses of the same button in
        // consecutive readings would be one press).
        let mut advanced = false;
        while let Some(step) = self.steps.get(self.next) {
            if self.start.is_none() {
                self.start = match step.anchor {
                    Anchor::Time(t) => Some(t),
                    Anchor::Frame(f) => (frame >= f).then_some(elapsed_ms),
                    Anchor::After(d) => Some(self.prev_seen_ms.unwrap_or(elapsed_ms) + d),
                };
            }
            let Some(start) = self.start else { break };
            if elapsed_ms < start || (advanced && !self.seen) {
                break;
            }
            if elapsed_ms < self.late_from.unwrap_or(start) + step.hold_ms {
                if !self.seen {
                    self.seen = true;
                    self.prev_seen_ms = Some(elapsed_ms);
                    out.started.push((self.next, step.text.clone()));
                }
                out.buttons |= step.buttons;
                break;
            }
            if !self.seen {
                // The window passed with no poll in it: hold it from now.
                out.missed.push((self.next, step.text.clone()));
                out.started.push((self.next, step.text.clone()));
                self.late_from = Some(elapsed_ms);
                self.seen = true;
                self.prev_seen_ms = Some(elapsed_ms);
                out.buttons |= step.buttons;
                break;
            }
            // Hold window over: next step.
            self.next += 1;
            self.start = None;
            self.seen = false;
            self.late_from = None;
            advanced = true;
        }
        out
    }
}

#[cfg(windows)]
mod host {
    use super::XInputState;
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn GetCurrentProcessId() -> u32;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetAsyncKeyState(vk: i32) -> i16;
        fn GetForegroundWindow() -> *mut c_void;
        fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
    }

    pub type XInputGetState = unsafe extern "system" fn(user: u32, state: *mut XInputState) -> u32;

    pub fn load_xinput() -> Option<XInputGetState> {
        for dll in [&b"xinput1_4.dll\0"[..], &b"xinput9_1_0.dll\0"[..]] {
            let m = unsafe { LoadLibraryA(dll.as_ptr()) };
            if m.is_null() {
                continue;
            }
            let f = unsafe { GetProcAddress(m, b"XInputGetState\0".as_ptr()) };
            if !f.is_null() {
                return Some(unsafe { std::mem::transmute::<*mut c_void, XInputGetState>(f) });
            }
        }
        None
    }

    pub fn foreground_is_ours() -> bool {
        unsafe {
            let w = GetForegroundWindow();
            if w.is_null() {
                return false;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(w, &mut pid);
            pid == GetCurrentProcessId()
        }
    }

    pub fn key_down(vk: i32) -> bool {
        unsafe { GetAsyncKeyState(vk) as u16 & 0x8000 != 0 }
    }
}

/// Minimum time between two host polls (callers in between get the cached state).
const POLL_INTERVAL: Duration = Duration::from_millis(2);
/// Re-probe interval of a controller slot that reported "not connected" (that query is slow).
const RECONNECT_PROBE: Duration = Duration::from_secs(1);

struct Poller {
    #[cfg(windows)]
    xinput: Option<host::XInputGetState>,
    /// Per XInput slot: next time a disconnected slot is probed again.
    next_probe: [Option<Instant>; 4],
    last_poll: Option<Instant>,
    state: GamepadState,
    script: ScriptRunner,
}

static POLLER: OnceLock<Mutex<Poller>> = OnceLock::new();
static EPOCH: OnceLock<Instant> = OnceLock::new();
/// Bumped whenever the reported state changes (`IGameInputReading::GetSequenceNumber`).
static SEQUENCE: AtomicU64 = AtomicU64::new(1);
static AUTO_PRESSES_SEEN: AtomicU64 = AtomicU64::new(0);
static AUTO_SCRIPT_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A `HAMLET_AUTO_INPUT_SCRIPT` is configured and has steps left (m6 p3g: work that slows the
/// frames the script is timed against is held back until it is through).
pub fn auto_script_pending() -> bool {
    static CONFIGURED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CONFIGURED.get_or_init(|| std::env::var("HAMLET_AUTO_INPUT_SCRIPT").is_ok_and(|v| !parse_input_script(&v).is_empty()))
        && !AUTO_SCRIPT_DONE.load(Ordering::Relaxed)
}
static AUTO_STEPS_MISSED: AtomicU64 = AtomicU64::new(0);

/// Scripted steps whose hold window passed without a poll seeing them.
pub fn auto_steps_missed() -> u64 {
    AUTO_STEPS_MISSED.load(Ordering::Relaxed)
}

/// Start the clock scripted presses are measured from (first GameInput creation).
pub fn init() {
    let _ = EPOCH.get_or_init(Instant::now);
    let _ = poller();
}

fn poller() -> &'static Mutex<Poller> {
    POLLER.get_or_init(|| {
        let steps = match std::env::var("HAMLET_AUTO_INPUT_SCRIPT") {
            Ok(s) if !s.trim().is_empty() => parse_input_script(&s),
            _ => {
                let times = std::env::var("HAMLET_AUTO_PRESS_A_MS").map(|s| parse_auto_press(&s)).unwrap_or_default();
                times
                    .into_iter()
                    .map(|t| ScriptStep { anchor: Anchor::Time(t), buttons: buttons::A, hold_ms: AUTO_PRESS_HOLD_MS, text: format!("t{t}:A") })
                    .collect()
            }
        };
        if !steps.is_empty() {
            let list: Vec<&str> = steps.iter().map(|s| s.text.as_str()).collect();
            eprintln!("[hamlet-d3d12x] GameInput: scripted input {list:?}");
        }
        Mutex::new(Poller {
            #[cfg(windows)]
            xinput: host::load_xinput(),
            next_probe: [None; 4],
            last_poll: None,
            state: GamepadState::default(),
            script: ScriptRunner::new(steps),
        })
    })
}

/// Scripted presses that were observed held by a poll so far (diagnostics).
pub fn auto_presses_seen() -> u64 {
    AUTO_PRESSES_SEEN.load(Ordering::Relaxed)
}

/// Current gamepad state and its sequence number.
pub fn current() -> (u64, GamepadState) {
    let mut p = poller().lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if p.last_poll.is_none_or(|t| now.duration_since(t) >= POLL_INTERVAL) {
        p.last_poll = Some(now);
        let s = p.poll(now);
        if s != p.state {
            p.state = s;
            SEQUENCE.fetch_add(1, Ordering::Relaxed);
        }
    }
    (SEQUENCE.load(Ordering::Relaxed), p.state)
}

impl Poller {
    fn poll(&mut self, now: Instant) -> GamepadState {
        let mut s = GamepadState::default();
        // Buttons of every connected controller; sticks and triggers of the first one.
        #[cfg(windows)]
        if let Some(get) = self.xinput {
            let mut have_analog = false;
            for user in 0..4u32 {
                if self.next_probe[user as usize].is_some_and(|t| now < t) {
                    continue;
                }
                let mut x = XInputState::default();
                if unsafe { get(user, &mut x) } == 0 {
                    self.next_probe[user as usize] = None;
                    let pad = from_xinput(&x);
                    let held = s.buttons | pad.buttons;
                    if !have_analog {
                        s = pad;
                        have_analog = true;
                    }
                    s.buttons = held;
                } else {
                    self.next_probe[user as usize] = Some(now + RECONNECT_PROBE);
                }
            }
        }
        #[cfg(windows)]
        if host::foreground_is_ours() {
            for &(vk, b) in KEY_MAP {
                if host::key_down(vk) {
                    s.buttons |= b;
                }
            }
        }
        if !self.script.done() {
            let elapsed = now.duration_since(*EPOCH.get_or_init(Instant::now)).as_millis() as u64;
            let frame = crate::vk_bridge::present_count();
            let r = self.script.poll(elapsed, frame);
            if self.script.done() {
                AUTO_SCRIPT_DONE.store(true, Ordering::Relaxed);
            }
            for (k, text) in &r.started {
                AUTO_PRESSES_SEEN.fetch_add(1, Ordering::Relaxed);
                eprintln!("[hamlet-d3d12x] GameInput: script step {k} ({text}) held at {elapsed} ms, frame {frame}");
            }
            for (k, text) in &r.missed {
                AUTO_STEPS_MISSED.fetch_add(1, Ordering::Relaxed);
                eprintln!("[hamlet-d3d12x] GameInput: script step {k} ({text}) MISSED (at {elapsed} ms, frame {frame})");
            }
            let sticks = r.buttons & stick_bits::ALL;
            s.buttons |= r.buttons & !stick_bits::ALL;
            if sticks & stick_bits::RS_UP != 0 {
                s.right_thumbstick_y = 1.0;
            }
            if sticks & stick_bits::RS_DOWN != 0 {
                s.right_thumbstick_y = -1.0;
            }
            if sticks & stick_bits::LS_UP != 0 {
                s.left_thumbstick_y = 1.0;
            }
            if sticks & stick_bits::LS_DOWN != 0 {
                s.left_thumbstick_y = -1.0;
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xinput_and_ui_navigation_mapping() {
        let x = XInputState {
            buttons: xinput::A | xinput::DPAD_DOWN | xinput::START | xinput::RIGHT_SHOULDER,
            left_trigger: 255,
            thumb_lx: 100, // inside the dead zone
            thumb_ly: 32767,
            ..Default::default()
        };
        let s = from_xinput(&x);
        assert_eq!(s.buttons, buttons::A | buttons::DPAD_DOWN | buttons::MENU | buttons::RIGHT_SHOULDER);
        assert_eq!((s.left_trigger, s.left_thumbstick_x, s.left_thumbstick_y), (1.0, 0.0, 1.0));
        let u = s.ui_navigation();
        assert_eq!(u, ui_nav::ACCEPT | ui_nav::DOWN | ui_nav::MENU | ui_nav::PAGE_RIGHT | ui_nav::UP);
    }

    #[test]
    fn auto_press_schedule() {
        let t = parse_auto_press(" 9000, 5000,x");
        assert_eq!(t, vec![5000, 9000]);
        assert!(!auto_press_active(&t, 4999));
        assert!(auto_press_active(&t, 5000));
        assert!(auto_press_active(&t, 5000 + AUTO_PRESS_HOLD_MS - 1));
        assert!(!auto_press_active(&t, 5000 + AUTO_PRESS_HOLD_MS));
        assert!(auto_press_active(&t, 9100));
        assert!(parse_auto_press("").is_empty());
    }

    #[test]
    fn input_script_parses_anchors_combos_and_holds() {
        let s = parse_input_script("t8000:A, f1350:A+DOWN, +3000:b@500, 9000:RIGHT, bad, f:A, t5:NOPE, +1:A@0");
        assert_eq!(s.len(), 4);
        assert_eq!((s[0].anchor, s[0].buttons, s[0].hold_ms), (Anchor::Time(8000), buttons::A, AUTO_PRESS_HOLD_MS));
        assert_eq!((s[1].anchor, s[1].buttons), (Anchor::Frame(1350), buttons::A | buttons::DPAD_DOWN));
        assert_eq!((s[2].anchor, s[2].buttons, s[2].hold_ms), (Anchor::After(3000), buttons::B, 500));
        assert_eq!(s[3].anchor, Anchor::Time(9000));
    }

    #[test]
    fn input_script_runs_in_order() {
        let mut r = ScriptRunner::new(parse_input_script("t100:A, f10:B@20, +50:X@20"));
        assert_eq!(r.poll(50, 0).buttons, 0);
        let p = r.poll(120, 0);
        assert_eq!((p.buttons, p.started.len()), (buttons::A, 1));
        assert_eq!(r.poll(150, 0).buttons, buttons::A);
        // A's hold ends; B waits for frame 10.
        assert_eq!(r.poll(400, 5).buttons, 0);
        let p = r.poll(500, 10);
        assert_eq!(p.buttons, buttons::B);
        // X is armed 50 ms after B was first seen (500 ms).
        assert_eq!(r.poll(540, 11).buttons, 0);
        assert_eq!(r.poll(551, 11).buttons, buttons::X);
        assert!(!r.done());
        assert_eq!(r.poll(600, 12).buttons, 0);
        assert!(r.done());
    }

    #[test]
    fn input_script_delivers_a_step_late_when_its_window_had_no_poll() {
        let mut r = ScriptRunner::new(parse_input_script("t100:A@10, +20:B"));
        // No poll between 100 and 110 (a long frame): A is reported and held from this poll.
        let p = r.poll(200, 0);
        assert_eq!((p.missed.len(), p.started.len()), (1, 1));
        assert_eq!(p.buttons, buttons::A);
        assert_eq!(r.poll(205, 0).buttons, buttons::A, "held for its 10 ms from the late start");
        // Released; B is armed 20 ms after A was seen (200 ms).
        let p = r.poll(212, 0);
        assert_eq!((p.buttons, p.missed.len()), (0, 0));
        assert_eq!(r.poll(221, 0).buttons, buttons::B);
        // Two long frames in a row: every step is still delivered once, in order.
        let mut r = ScriptRunner::new(parse_input_script("t100:A@10, +20:B@10, +20:X@10"));
        assert_eq!(r.poll(5000, 0).buttons, buttons::A);
        assert_eq!(r.poll(9000, 0).buttons, 0, "A released: one reading with the buttons up before B");
        assert_eq!(r.poll(9500, 0).buttons, buttons::B);
        assert_eq!(r.poll(9600, 0).buttons, 0);
        assert_eq!(r.poll(9700, 0).buttons, buttons::X);
    }
}
