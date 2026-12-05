//! Live on-screen performance telemetry HUD overlay (`HAMLET_HUD=1`, live toggle via **F3**).
//!
//! Renders a compact, semi-transparent top-left card directly onto the swapchain image via
//! Hamlet's built-in `hud_pipeline` (alpha-blended NDC quads, zero external dependencies,
//! ~0.03 ms GPU cost):
//! - Instantaneous & EMA **FPS** + **Frame time (ms)**
//! - Hardware-exact **GPU ms** (via a lightweight 2-timestamp `vk::QueryPool` per in-flight slot)
//!   + GPU busy % + **CPU ms**
//! - **VRAM** used / budget (`VK_EXT_memory_budget` `DEVICE_LOCAL` heaps) + usage bar
//! - **RAM** (process private + system physical used / total via Win32 `K32GetProcessMemoryInfo`
//!   and `GlobalMemoryStatusEx`) + process **CPU %**
//! - Active RT backend badge (**HW-RT** vs **SW-BVH**) + draw/dispatch/BLAS workload summary
//! - 60-frame **frame-time sparkline** graph with 16.7 ms (60 FPS) and 33.3 ms (30 FPS) guides

use std::collections::VecDeque;
use std::time::Instant;

use ash::vk;

use crate::VkContext;

const HISTORY_LEN: usize = 60;
const POLL_INTERVAL_SECS: f64 = 0.25;

/// Snapshot of per-frame counters passed into [`PerfHud::update_and_record`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PerfHudSample {
    pub frame_index: u64,
    pub cpu_ms: f32,
    pub draws: u32,
    pub dispatches: u32,
    pub hw_rt_active: bool,
    pub blas_count: usize,
    pub tlas_count: usize,
    pub extent: vk::Extent2D,
}

/// One push-constant NDC quad `{ x0, y0, x1, y1, r, g, b, a }` matching `spirv::hud_vertex_shader`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HudQuad {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl HudQuad {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

/// Cached system/memory metrics polled at 4 Hz to avoid per-frame syscall overhead.
#[derive(Debug, Clone, Copy, Default)]
struct PolledMetrics {
    vram_used_gib: f32,
    vram_budget_gib: f32,
    proc_ram_gib: f32,
    sys_ram_used_gib: f32,
    sys_ram_total_gib: f32,
    proc_cpu_pct: f32,
}

/// Stateful live performance HUD overlay + hardware GPU frame timestamp queries.
pub struct PerfHud {
    device: ash::Device,
    visible: bool,
    f3_was_down: bool,

    // Hardware frame GPU timer: 2 timestamps (start, end) per in-flight frame slot.
    query_pool: vk::QueryPool,
    timestamp_period_ns: f32,
    slot_written: Vec<bool>,
    slot_is_offscreen: Vec<bool>,
    offscreen_accum_ms: f32,
    last_gpu_ms: f32,
    ema_gpu_ms: f32,

    // Frame pacing & EMA smoothing.
    last_present: Option<Instant>,
    last_frame_ms: f32,
    ema_frame_ms: f32,
    ema_cpu_ms: f32,
    frame_history_ms: VecDeque<f32>,

    // Slow-polled VRAM / RAM / CPU%.
    last_poll: Option<Instant>,
    prev_proc_cpu_100ns: u64,
    prev_cpu_wall: Option<Instant>,
    polled: PolledMetrics,

    // Reusable quad staging buffer (avoids per-frame heap churn).
    quads: Vec<HudQuad>,
}

/// Whether the HUD starts visible (`HAMLET_HUD=1`). F3 can still toggle it live at any time.
pub fn hud_env_enabled() -> bool {
    std::env::var("HAMLET_HUD")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

impl PerfHud {
    pub fn new(vk: &VkContext, frames_in_flight: usize) -> Self {
        let query_count = (frames_in_flight * 2) as u32;
        let query_pool = if vk.caps.timestamp_period_ns > 0.0 && query_count > 0 {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(query_count);
            match unsafe { vk.device.create_query_pool(&info, None) } {
                Ok(qp) => qp,
                Err(e) => {
                    eprintln!("[hamlet-hud] timestamp query pool unavailable: {e}");
                    vk::QueryPool::null()
                }
            }
        } else {
            vk::QueryPool::null()
        };
        Self {
            device: vk.device.clone(),
            visible: hud_env_enabled(),
            f3_was_down: false,
            query_pool,
            timestamp_period_ns: vk.caps.timestamp_period_ns,
            slot_written: vec![false; frames_in_flight],
            slot_is_offscreen: vec![false; frames_in_flight],
            offscreen_accum_ms: 0.0,
            last_gpu_ms: 0.0,
            ema_gpu_ms: 0.0,
            last_present: None,
            last_frame_ms: 0.0,
            ema_frame_ms: 0.0,
            ema_cpu_ms: 0.0,
            frame_history_ms: VecDeque::with_capacity(HISTORY_LEN),
            last_poll: None,
            prev_proc_cpu_100ns: 0,
            prev_cpu_wall: None,
            polled: PolledMetrics::default(),
            quads: Vec::with_capacity(512),
        }
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    pub fn set_visible(&mut self, v: bool) {
        self.visible = v;
    }

    pub fn last_gpu_ms(&self) -> f32 {
        self.last_gpu_ms
    }

    /// Poll the F3 hotkey (rising-edge toggle) once per presented frame.
    pub fn poll_hotkey(&mut self) {
        let down = is_f3_pressed();
        if down && !self.f3_was_down {
            self.visible = !self.visible;
            eprintln!("[hamlet-hud] overlay {}", if self.visible { "ON (F3)" } else { "OFF (F3)" });
        }
        self.f3_was_down = down;
    }

    /// Read back the previous frame's hardware GPU timestamp delta for `slot` (call right after
    /// `slot`'s `in_flight` fence has signaled). Uses `WITH_AVAILABILITY` without `WAIT` so a
    /// skipped/OOM frame can never block.
    pub fn sample_gpu_timing(&mut self, slot: usize) {
        if self.query_pool == vk::QueryPool::null() || slot >= self.slot_written.len() {
            return;
        }
        if !self.slot_written[slot] {
            return;
        }
        self.slot_written[slot] = false;
        // 2 queries × [value, availability] = 2 elements of `[u64; 2]` (stride 16, count 2).
        let mut raw = [[0u64; 2]; 2];
        let res = unsafe {
            self.device.get_query_pool_results(
                self.query_pool,
                (slot * 2) as u32,
                &mut raw,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        if res.is_ok() && raw[0][1] != 0 && raw[1][1] != 0 && raw[1][0] >= raw[0][0] {
            let ns = (raw[1][0] - raw[0][0]) as f64 * self.timestamp_period_ns as f64;
            let ms = (ns * 1e-6) as f32;
            if ms.is_finite() && ms < 60_000.0 {
                if self.slot_is_offscreen[slot] {
                    self.offscreen_accum_ms += ms;
                } else {
                    let total_ms = ms + std::mem::take(&mut self.offscreen_accum_ms);
                    self.last_gpu_ms = total_ms;
                    self.ema_gpu_ms = if self.ema_gpu_ms == 0.0 {
                        total_ms
                    } else {
                        self.ema_gpu_ms * 0.85 + total_ms * 0.15
                    };
                }
            }
        }
    }

    /// Clear `slot_written[slot]` if a submitted command buffer was dropped on OOM.
    pub fn clear_slot_written(&mut self, slot: usize) {
        if slot < self.slot_written.len() {
            self.slot_written[slot] = false;
            self.slot_is_offscreen[slot] = false;
        }
    }

    /// Record frame-start hardware timestamp at the beginning of `cmd` for `slot`.
    pub fn begin_gpu_timing(&mut self, cmd: vk::CommandBuffer, slot: usize) {
        self.begin_gpu_timing_kind(cmd, slot, false);
    }

    /// Record start hardware timestamp for an offscreen flush-submit (`submit_offscreen`), so its
    /// GPU time is accumulated into the next presented frame's total GPU ms.
    pub fn begin_offscreen_gpu_timing(&mut self, cmd: vk::CommandBuffer, slot: usize) {
        self.begin_gpu_timing_kind(cmd, slot, true);
    }

    fn begin_gpu_timing_kind(&mut self, cmd: vk::CommandBuffer, slot: usize, offscreen: bool) {
        if self.query_pool == vk::QueryPool::null() || slot >= self.slot_written.len() {
            return;
        }
        self.slot_is_offscreen[slot] = offscreen;
        let base = (slot * 2) as u32;
        unsafe {
            self.device.cmd_reset_query_pool(cmd, self.query_pool, base, 2);
            self.device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                self.query_pool,
                base,
            );
        }
    }

    /// Record frame-end hardware timestamp right before `vkEndCommandBuffer` for `slot`.
    pub fn end_gpu_timing(&mut self, cmd: vk::CommandBuffer, slot: usize) {
        if self.query_pool == vk::QueryPool::null() || slot >= self.slot_written.len() {
            return;
        }
        let idx = (slot * 2 + 1) as u32;
        unsafe {
            self.device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                self.query_pool,
                idx,
            );
        }
        self.slot_written[slot] = true;
    }

    /// Advance per-frame pacing stats and refresh VRAM / RAM / CPU% at 4 Hz.
    pub fn update_metrics(&mut self, vk: &VkContext, sample: &PerfHudSample) {
        let now = Instant::now();
        if let Some(prev) = self.last_present {
            let dt_ms = (now.duration_since(prev).as_secs_f64() * 1000.0) as f32;
            let clamped = dt_ms.clamp(0.1, 5000.0);
            self.last_frame_ms = clamped;
            self.ema_frame_ms = if self.ema_frame_ms == 0.0 {
                clamped
            } else {
                self.ema_frame_ms * 0.85 + clamped * 0.15
            };
            if self.frame_history_ms.len() >= HISTORY_LEN {
                self.frame_history_ms.pop_front();
            }
            self.frame_history_ms.push_back(clamped);
        }
        self.last_present = Some(now);

        if sample.cpu_ms > 0.0 {
            self.ema_cpu_ms = if self.ema_cpu_ms == 0.0 {
                sample.cpu_ms
            } else {
                self.ema_cpu_ms * 0.85 + sample.cpu_ms * 0.15
            };
        }

        let should_poll = self
            .last_poll
            .is_none_or(|t| now.duration_since(t).as_secs_f64() >= POLL_INTERVAL_SECS);
        if should_poll {
            self.last_poll = Some(now);
            let mut vram_used = 0u64;
            let mut vram_budget = 0u64;
            for (used, budget, flags) in vk.query_memory_budget() {
                if flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    vram_used = vram_used.saturating_add(used);
                    vram_budget = vram_budget.saturating_add(budget);
                }
            }
            const GIB: f64 = (1u64 << 30) as f64;
            self.polled.vram_used_gib = (vram_used as f64 / GIB) as f32;
            self.polled.vram_budget_gib = (vram_budget as f64 / GIB) as f32;

            let (proc_ram, sys_used, sys_total) = query_ram_gib();
            self.polled.proc_ram_gib = proc_ram;
            self.polled.sys_ram_used_gib = sys_used;
            self.polled.sys_ram_total_gib = sys_total;

            let cpu_100ns = query_proc_cpu_100ns();
            if let Some(prev_t) = self.prev_cpu_wall {
                let wall_100ns = now.duration_since(prev_t).as_secs_f64() * 1e7;
                let cpus = std::thread::available_parallelism()
                    .map(|n| n.get() as f64)
                    .unwrap_or(1.0);
                if wall_100ns > 1.0 && cpu_100ns >= self.prev_proc_cpu_100ns {
                    let delta = (cpu_100ns - self.prev_proc_cpu_100ns) as f64;
                    self.polled.proc_cpu_pct = ((delta / (wall_100ns * cpus)) * 100.0).clamp(0.0, 100.0) as f32;
                }
            }
            self.prev_proc_cpu_100ns = cpu_100ns;
            self.prev_cpu_wall = Some(now);
        }
    }

    /// Build the NDC quad list for the current HUD state. Exposed for unit tests.
    pub fn build_quads(&mut self, sample: &PerfHudSample) -> &[HudQuad] {
        self.quads.clear();
        let w = sample.extent.width.max(1) as f32;
        let h = sample.extent.height.max(1) as f32;
        if w < 160.0 || h < 120.0 {
            return &self.quads;
        }

        // Crisp integer pixel scale: 2x at 1080p, 3x at 1440p, 4x at 4K.
        let s = ((sample.extent.height / 540).clamp(1, 4)) as f32;
        let pad = 8.0 * s;
        let glyph_w = 5.0 * s;
        let glyph_adv = 6.0 * s;
        let glyph_h = 7.0 * s;
        let line_h = 10.0 * s;

        let margin_x = 12.0 * s;
        let margin_y = 12.0 * s;
        let cols = 31.0; // characters wide
        let panel_w = pad * 2.0 + cols * glyph_adv;
        let graph_h = 34.0 * s;
        let rows = 6.0;
        let panel_h = pad * 2.0 + rows * line_h + 4.0 * s + graph_h + 4.0 * s;

        let push_px = |quads: &mut Vec<HudQuad>, px: f32, py: f32, pw: f32, ph: f32, rgba: [f32; 4]| {
            let x0 = (px / w) * 2.0 - 1.0;
            let x1 = ((px + pw) / w) * 2.0 - 1.0;
            let y0 = (py / h) * 2.0 - 1.0;
            let y1 = ((py + ph) / h) * 2.0 - 1.0;
            quads.push(HudQuad {
                x0,
                y0,
                x1,
                y1,
                r: rgba[0],
                g: rgba[1],
                b: rgba[2],
                a: rgba[3],
            });
        };

        // 1. Semi-transparent dark card + accent stripe + top hairline.
        let accent = if sample.hw_rt_active {
            [0.22, 0.74, 0.97, 0.95] // cyan for HW-RT
        } else {
            [0.96, 0.62, 0.04, 0.95] // amber for SW-BVH
        };
        push_px(&mut self.quads, margin_x, margin_y, panel_w, panel_h, [0.04, 0.05, 0.08, 0.80]);
        push_px(&mut self.quads, margin_x, margin_y, 2.5 * s, panel_h, accent);
        push_px(&mut self.quads, margin_x, margin_y, panel_w, 1.0 * s, [1.0, 1.0, 1.0, 0.10]);

        let text_x = margin_x + pad + 2.0 * s;
        let mut cur_y = margin_y + pad;

        // Derived display values.
        let frame_ms = self.ema_frame_ms.max(0.01);
        let fps = if self.ema_frame_ms > 0.0 { 1000.0 / frame_ms } else { 0.0 };
        let fps_col = if fps >= 30.0 {
            [0.29, 0.87, 0.50, 1.0] // green
        } else if fps >= 15.0 {
            [0.98, 0.80, 0.08, 1.0] // yellow
        } else {
            [0.97, 0.44, 0.44, 1.0] // red
        };
        let white = [0.93, 0.95, 0.98, 1.0];
        let muted = [0.58, 0.64, 0.72, 1.0];
        let cyan = [0.38, 0.82, 0.98, 1.0];
        let purple = [0.75, 0.58, 0.99, 1.0];

        // Row 1: HAMLET [HW-RT|SW-BVH] + FPS
        let mode_tag = if sample.hw_rt_active { "HW-RT" } else { "SW-BVH" };
        draw_text(&mut self.quads, w, h, text_x, cur_y, s, "HAMLET", white);
        draw_text(&mut self.quads, w, h, text_x + 7.0 * glyph_adv, cur_y, s, mode_tag, accent);
        let fps_str = format!("{fps:5.1} FPS");
        draw_text(&mut self.quads, w, h, text_x + 19.0 * glyph_adv, cur_y, s, &fps_str, fps_col);
        cur_y += line_h;

        // Row 2: FRAME ms (current + EMA)
        let f_str = format!("FRAME {:5.1} MS  (NOW {:5.1})", self.ema_frame_ms, self.last_frame_ms);
        draw_text(&mut self.quads, w, h, text_x, cur_y, s, &f_str, white);
        cur_y += line_h;

        // Row 3: GPU ms + GPU% + CPU ms
        let gpu_pct = if self.ema_frame_ms > 0.1 {
            ((self.ema_gpu_ms / self.ema_frame_ms) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let gpu_str = format!(
            "GPU {:5.1}MS {:3.0}%  CPU {:4.1}MS",
            self.ema_gpu_ms, gpu_pct, self.ema_cpu_ms
        );
        draw_text(&mut self.quads, w, h, text_x, cur_y, s, &gpu_str, cyan);
        cur_y += line_h;

        // Row 4: VRAM used / budget + inline usage bar
        let vram_str = format!(
            "VRAM {:4.1}/{:4.1}G",
            self.polled.vram_used_gib, self.polled.vram_budget_gib
        );
        draw_text(&mut self.quads, w, h, text_x, cur_y, s, &vram_str, purple);
        let bar_x = text_x + 16.5 * glyph_adv;
        let bar_w = 11.5 * glyph_adv;
        let bar_h = 5.0 * s;
        let bar_y = cur_y + 1.0 * s;
        let vram_frac = if self.polled.vram_budget_gib > 0.01 {
            (self.polled.vram_used_gib / self.polled.vram_budget_gib).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bar_col = if vram_frac > 0.90 {
            [0.97, 0.44, 0.44, 0.95]
        } else if vram_frac > 0.75 {
            [0.98, 0.80, 0.08, 0.95]
        } else {
            purple
        };
        push_px(&mut self.quads, bar_x, bar_y, bar_w, bar_h, [1.0, 1.0, 1.0, 0.14]);
        if vram_frac > 0.005 {
            push_px(&mut self.quads, bar_x, bar_y, bar_w * vram_frac, bar_h, bar_col);
        }
        cur_y += line_h;

        // Row 5: Process RAM + System RAM + CPU%
        let ram_str = format!(
            "RAM {:4.1}G SYS {:4.1}/{:2.0}G C{:2.0}%",
            self.polled.proc_ram_gib,
            self.polled.sys_ram_used_gib,
            self.polled.sys_ram_total_gib,
            self.polled.proc_cpu_pct
        );
        draw_text(&mut self.quads, w, h, text_x, cur_y, s, &ram_str, white);
        cur_y += line_h;

        // Row 6: Draws / Dispatches / RT AS counts + F3 hint
        let work_str = if sample.hw_rt_active {
            format!(
                "DRW {:4} DSP {:4} AS {:4}/{}",
                sample.draws.min(9999),
                sample.dispatches.min(9999),
                sample.blas_count.min(9999),
                sample.tlas_count.min(99)
            )
        } else {
            format!(
                "DRW {:4} DSP {:4}     F3:HUD",
                sample.draws.min(9999),
                sample.dispatches.min(9999)
            )
        };
        draw_text(&mut self.quads, w, h, text_x, cur_y, s, &work_str, muted);
        cur_y += line_h + 3.0 * s;

        // 2. 60-frame frame-time sparkline bar graph.
        let gx = text_x;
        let gy = cur_y;
        let gw = panel_w - pad * 2.0 - 2.0 * s;
        push_px(&mut self.quads, gx, gy, gw, graph_h, [0.02, 0.03, 0.05, 0.85]);

        let peak_ms = self
            .frame_history_ms
            .iter()
            .copied()
            .fold(50.0f32, f32::max);
        // Reference lines at 16.67 ms (60 FPS) and 33.33 ms (30 FPS).
        for &(ref_ms, ref_col) in &[
            (16.67f32, [0.29, 0.87, 0.50, 0.30]),
            (33.33f32, [0.98, 0.80, 0.08, 0.30]),
        ] {
            if ref_ms < peak_ms {
                let ry = gy + graph_h - (ref_ms / peak_ms) * graph_h;
                push_px(&mut self.quads, gx, ry, gw, 1.0 * s.min(2.0), ref_col);
            }
        }

        let bar_slot_w = gw / HISTORY_LEN as f32;
        let bar_draw_w = (bar_slot_w - 0.8).max(1.0);
        let start_slot = HISTORY_LEN.saturating_sub(self.frame_history_ms.len());
        for (i, &ms) in self.frame_history_ms.iter().enumerate() {
            let frac = (ms / peak_ms).clamp(0.03, 1.0);
            let bh = frac * (graph_h - 2.0 * s);
            let bx = gx + (start_slot + i) as f32 * bar_slot_w;
            let by = gy + graph_h - bh;
            let col = if ms <= 16.7 {
                [0.29, 0.87, 0.50, 0.90]
            } else if ms <= 33.4 {
                [0.22, 0.74, 0.97, 0.90]
            } else if ms <= 66.7 {
                [0.98, 0.80, 0.08, 0.90]
            } else {
                [0.97, 0.44, 0.44, 0.92]
            };
            push_px(&mut self.quads, bx, by, bar_draw_w, bh, col);
        }

        // Tiny peak scale label in top-right of graph box.
        let scale_lbl = format!("{peak_ms:.0}MS");
        let lbl_x = gx + gw - (scale_lbl.len() as f32 * glyph_adv) - 2.0 * s;
        let _ = (glyph_w, glyph_h);
        draw_text(&mut self.quads, w, h, lbl_x, gy + 2.0 * s, s * 0.75, &scale_lbl, muted);

        &self.quads
    }

    /// Record the HUD overlay into `cmd` inside a `LOAD_OP_LOAD` dynamic rendering pass on
    /// `(image, view)` using `hud_pipeline` and `hud_layout`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_overlay(
        &mut self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        view: vk::ImageView,
        sc_layout: &mut vk::ImageLayout,
        hud_pipeline: vk::Pipeline,
        hud_layout: vk::PipelineLayout,
        sample: &PerfHudSample,
    ) {
        if !self.visible || hud_pipeline == vk::Pipeline::null() || hud_layout == vk::PipelineLayout::null() {
            return;
        }
        self.build_quads(sample);
        if self.quads.is_empty() {
            return;
        }

        // Transition swapchain image to COLOR_ATTACHMENT_OPTIMAL (preserving blitted contents).
        if *sc_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
            let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let b = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(if *sc_layout == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags2::NONE
                } else {
                    rw
                })
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                )
                .old_layout(*sc_layout)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            unsafe {
                self.device
                    .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
            }
            *sc_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        }

        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: sample.extent };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: sample.extent.width as f32,
            height: sample.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let attach = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let ri = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attach);
        unsafe {
            self.device.cmd_begin_rendering(cmd, &ri);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, hud_pipeline);
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[area]);
            let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
            for q in &self.quads {
                self.device
                    .cmd_push_constants(cmd, hud_layout, stages, 0, q.as_bytes());
                self.device.cmd_draw(cmd, 6, 1, 0, 0);
            }
            self.device.cmd_end_rendering(cmd);
        }
    }
}

impl Drop for PerfHud {
    fn drop(&mut self) {
        if self.query_pool != vk::QueryPool::null() {
            unsafe { self.device.destroy_query_pool(self.query_pool, None) };
            self.query_pool = vk::QueryPool::null();
        }
    }
}

/// Emit run-length-merged horizontal quads for a crisp 5×7 uppercase/symbol ASCII string.
fn draw_text(
    quads: &mut Vec<HudQuad>,
    screen_w: f32,
    screen_h: f32,
    start_x: f32,
    start_y: f32,
    scale: f32,
    text: &str,
    rgba: [f32; 4],
) {
    let mut cx = start_x;
    for ch in text.bytes() {
        let rows = glyph_5x7(ch.to_ascii_uppercase());
        for (ry, &bits) in rows.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let mut col = 0u8;
            while col < 5 {
                if (bits & (1 << (4 - col))) != 0 {
                    let run_start = col;
                    while col < 5 && (bits & (1 << (4 - col))) != 0 {
                        col += 1;
                    }
                    let px = cx + run_start as f32 * scale;
                    let py = start_y + ry as f32 * scale;
                    let pw = (col - run_start) as f32 * scale;
                    let ph = scale;
                    quads.push(HudQuad {
                        x0: (px / screen_w) * 2.0 - 1.0,
                        y0: (py / screen_h) * 2.0 - 1.0,
                        x1: ((px + pw) / screen_w) * 2.0 - 1.0,
                        y1: ((py + ph) / screen_h) * 2.0 - 1.0,
                        r: rgba[0],
                        g: rgba[1],
                        b: rgba[2],
                        a: rgba[3],
                    });
                } else {
                    col += 1;
                }
            }
        }
        cx += 6.0 * scale;
    }
}

/// Minimal clean-room 5×7 bitmap font (5 LSBs per row, MSB = leftmost pixel).
const fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch {
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        b'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        b'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        b'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        b'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        b'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        b'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        b'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        b'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        b'/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        b':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        b'%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        b'-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        b'+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        b'(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        b')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        _ => [0; 7],
    }
}

#[cfg(windows)]
fn is_f3_pressed() -> bool {
    const VK_F3: i32 = 0x72;
    unsafe extern "system" {
        fn GetAsyncKeyState(vkey: i32) -> i16;
    }
    unsafe { (GetAsyncKeyState(VK_F3) as u16 & 0x8000) != 0 }
}

#[cfg(not(windows))]
fn is_f3_pressed() -> bool {
    false
}

/// Returns `(process_private_gib, sys_physical_used_gib, sys_physical_total_gib)`.
#[cfg(windows)]
fn query_ram_gib() -> (f32, f32, f32) {
    #[repr(C)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    const GIB: f64 = (1u64 << 30) as f64;
    let mut pmc: ProcessMemoryCountersEx = unsafe { std::mem::zeroed() };
    pmc.cb = size_of::<ProcessMemoryCountersEx>() as u32;
    let proc_gib = if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) } != 0 {
        (pmc.private_usage.max(pmc.working_set_size) as f64 / GIB) as f32
    } else {
        0.0
    };
    let mut ms: MemoryStatusEx = unsafe { std::mem::zeroed() };
    ms.dw_length = size_of::<MemoryStatusEx>() as u32;
    let (sys_used, sys_total) = if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 {
        let used = ms.ull_total_phys.saturating_sub(ms.ull_avail_phys);
        ((used as f64 / GIB) as f32, (ms.ull_total_phys as f64 / GIB) as f32)
    } else {
        (0.0, 0.0)
    };
    (proc_gib, sys_used, sys_total)
}

#[cfg(not(windows))]
fn query_ram_gib() -> (f32, f32, f32) {
    (0.0, 0.0, 0.0)
}

/// Process kernel + user CPU time in 100 ns ticks.
#[cfg(windows)]
fn query_proc_cpu_100ns() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        lo: u32,
        hi: u32,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            h_process: *mut std::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
    );
    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } != 0 {
        let ku = ((k.hi as u64) << 32) | k.lo as u64;
        let uu = ((u.hi as u64) << 32) | u.lo as u64;
        ku.saturating_add(uu)
    } else {
        0
    }
}

#[cfg(not(windows))]
fn query_proc_cpu_100ns() -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VkConfig, VkContext, pipeline, spirv};

    #[test]
    fn perf_hud_quads_and_gpu_render_vvl_syncval_clean() {
        let vk = VkContext::new(&VkConfig {
            enable_validation: true,
            enable_sync_validation: true,
            ..Default::default()
        })
        .expect("VkContext");
        let mut hud = PerfHud::new(&vk, 2);
        hud.set_visible(true);

        let sample = PerfHudSample {
            frame_index: 42,
            cpu_ms: 2.8,
            draws: 312,
            dispatches: 188,
            hw_rt_active: true,
            blas_count: 1420,
            tlas_count: 3,
            extent: vk::Extent2D { width: 1920, height: 1080 },
        };
        hud.update_metrics(&vk, &sample);
        hud.update_metrics(&vk, &sample);
        let qcount = hud.build_quads(&sample).len();
        assert!(qcount > 100 && qcount < 1500, "unexpected HUD quad count: {qcount}");

        // Render the overlay into an offscreen R8G8B8A8_UNORM image + verify GPU timestamps & 0 VVL/SyncVal.
        let pcr = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: spirv::HUD_PUSH_CONSTANT_BYTES,
        }];
        let layout = unsafe {
            vk.device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr), None)
        }
        .unwrap();
        let mut gs = pipeline::GraphicsState::default();
        gs.blend = pipeline::BlendState {
            enable: true,
            src: 5, // SRC_ALPHA
            dst: 6, // INV_SRC_ALPHA
            op: 1,  // ADD
            src_alpha: 2, // ONE
            dst_alpha: 6, // INV_SRC_ALPHA
            op_alpha: 1,
            write_mask: 0xF,
        };
        let pass = pipeline::PassFormats {
            colors: vec![vk::Format::B8G8R8A8_UNORM],
            depth: vk::Format::UNDEFINED,
        };
        let pipe = pipeline::build_pipeline(
            &vk.device,
            layout,
            &pass,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            &spirv::hud_vertex_shader(),
            &spirv::hud_fragment_shader(),
            None,
            &gs,
        )
        .unwrap();

        let img = unsafe {
            vk.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::B8G8R8A8_UNORM)
                    .extent(vk::Extent3D { width: 1920, height: 1080, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST),
                None,
            )
        }
        .unwrap();
        let reqs = unsafe { vk.device.get_image_memory_requirements(img) };
        let mt = vk
            .find_memory_type(
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            )
            .unwrap();
        let mem = unsafe {
            vk.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mt),
                None,
            )
        }
        .unwrap();
        unsafe { vk.device.bind_image_memory(img, mem, 0).unwrap() };
        let view = unsafe {
            vk.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::B8G8R8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .unwrap();

        let cp = unsafe {
            vk.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk.queue_families.graphics_compute)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            vk.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];

        unsafe {
            vk.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }
        hud.begin_gpu_timing(cmd, 0);
        // Simulate a blitted swapchain image sitting in TRANSFER_DST_OPTIMAL.
        let init_b = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(img)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        unsafe {
            vk.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&init_b));
            vk.device.cmd_clear_color_image(
                cmd,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [0.1, 0.2, 0.3, 1.0] },
                &[vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }],
            );
        }
        let mut sc_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        hud.record_overlay(cmd, img, view, &mut sc_layout, pipe, layout, &sample);
        assert_eq!(sc_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        hud.end_gpu_timing(cmd, 0);
        unsafe { vk.device.end_command_buffer(cmd).unwrap() };

        vk.submit_and_wait(&vk.graphics_queue, cmd).unwrap();
        hud.sample_gpu_timing(0);
        eprintln!(
            "[perf-hud-test] quads={qcount} gpu_ms={:.3} ram={:.2}G/{:.1}G vram={:.2}/{:.1}G",
            hud.last_gpu_ms(),
            hud.polled.proc_ram_gib,
            hud.polled.sys_ram_total_gib,
            hud.polled.vram_used_gib,
            hud.polled.vram_budget_gib
        );

        unsafe {
            vk.device.destroy_command_pool(cp, None);
            vk.device.destroy_image_view(view, None);
            vk.device.destroy_image(img, None);
            vk.device.free_memory(mem, None);
            vk.device.destroy_pipeline(pipe, None);
            vk.device.destroy_pipeline_layout(layout, None);
        }
        drop(hud);
        vk.validation.assert_clean().expect("VVL + SyncVal clean on PerfHud render");
    }
}
