//! `hamlet-cli llpc-bench <dir> [--top N] [--stage Compute|Geometry] [--max-words W] [--json <out>]`:
//! real driver pipeline-compile time of the heaviest corpus shaders (legacy SPIR-V at most `W`
//! words, so live-sized shaders can be picked instead of the offline giants), legacy lowering
//! (`HAMLET_LEGACY_CFG=1` + `HAMLET_LEGACY_BDA=1`) against the m6 p3e lowering (structured CFG +
//! one-lookup multi-dword loads, second lookup only when a load straddles a page).
//!
//! Picks the `N` shaders of the stage whose legacy SPIR-V is largest, then for each one and each
//! form creates a `VkShaderModule` and one pipeline with no `VkPipelineCache`, validation off,
//! and times `vkCreate*Pipelines` alone. Each module carries an `OpModuleProcessed` nonce so the
//! driver's own on-disk shader cache cannot answer from an earlier run. Compute uses the
//! runtime's compiled-pipeline layout (bindless sets 0/1 + the 112-byte ABI push constants) and
//! the census ABI (wave64); mesh (NGG) pipelines have no fragment shader.

use anyhow::{Context, Result, bail};
use hamlet_ir::ShaderStage;
use hamlet_spv::compile_rdna_to_spirv;
use hamlet_vk::ash::vk;
use hamlet_vk::{BindlessResources, VkConfig, VkContext};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct BenchRow {
    pub hash: String,
    pub stage: String,
    pub cfg_class: char,
    pub legacy_words: usize,
    pub new_words: usize,
    pub legacy_ms: Option<f64>,
    pub new_ms: Option<f64>,
    pub legacy_error: Option<String>,
    pub new_error: Option<String>,
}

fn words_of(path: &Path) -> Option<Vec<u32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 4 || bytes.len() % 4 != 0 || bytes.starts_with(b"DXBC") {
        return None;
    }
    Some(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Compile with the legacy switches set (`true`) or cleared (`false`).
fn spirv(words: &[u32], stage: ShaderStage, legacy: bool) -> Option<(Vec<u32>, char)> {
    hamlet_spv::set_legacy_override(Some(legacy), Some(legacy));
    let mut opts = crate::compile_census::opts_for_stage(stage);
    if stage == ShaderStage::Compute && std::env::var("HAMLET_LLPC_WAVE32").is_ok_and(|v| v == "1") {
        opts.local_size = [32, 1, 1];
        if let Some(ref mut abi) = opts.abi {
            abi.wave32 = true;
            abi.explicit_wave32 = Some(true);
        }
    }
    let r = compile_rdna_to_spirv(words, &opts);
    hamlet_spv::set_legacy_override(None, None);
    r.ok().map(|c| (c.spirv, c.cfg_class.letter()))
}

/// Insert `OpModuleProcessed "<nonce>"` before the first annotation.
fn with_nonce(spv: &[u32], nonce: &str) -> Vec<u32> {
    let mut s: Vec<u8> = nonce.as_bytes().to_vec();
    s.push(0);
    while s.len() % 4 != 0 {
        s.push(0);
    }
    let lit: Vec<u32> = s.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut i = 5;
    while i < spv.len() {
        let op = spv[i] & 0xFFFF;
        let len = (spv[i] >> 16) as usize;
        // OpDecorate, OpMemberDecorate, OpDecorationGroup, OpGroupDecorate, OpDecorateId,
        // or the first type (no annotations at all).
        if matches!(op, 71 | 72 | 73 | 74 | 332) || (19..=39).contains(&op) {
            break;
        }
        i += len.max(1);
    }
    let mut out = Vec::with_capacity(spv.len() + lit.len() + 1);
    out.extend_from_slice(&spv[..i]);
    out.push(((lit.len() as u32 + 1) << 16) | 330);
    out.extend_from_slice(&lit);
    out.extend_from_slice(&spv[i..]);
    out
}

/// Fields drop in declaration order: the bindless sets must go before the device.
struct Bench {
    _bindless: BindlessResources,
    layout: vk::PipelineLayout,
    vk: VkContext,
}

impl Bench {
    fn new() -> Result<Self> {
        let cfg = VkConfig {
            app_name: "hamlet-llpc-bench".into(),
            enable_validation: false,
            enable_sync_validation: false,
            ..Default::default()
        };
        let vk = VkContext::new(&cfg).context("Vulkan device")?;
        let bindless = BindlessResources::new(&vk).context("bindless sets")?;
        let sets = [bindless.set0_layout(), bindless.set1_layout()];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(hamlet_vk::swapchain::abi_push_stages())
            .size(hamlet_vk::frame::ABI_PUSH_CONSTANT_BYTES)];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges);
        let layout = unsafe { vk.device.create_pipeline_layout(&info, None) }?;
        Ok(Self { _bindless: bindless, layout, vk })
    }

    /// Milliseconds spent in `vkCreate*Pipelines` for one module.
    fn time(&self, spv: &[u32], stage: ShaderStage, label: &str) -> Result<f64> {
        let d = &self.vk.device;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv), None) }?;
        let entry = c"main";
        let cap_flags = if hamlet_vk::pipe_stats_active() {
            vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
        } else {
            vk::PipelineCreateFlags::empty()
        };
        let t0 = Instant::now();
        let res = match stage {
            ShaderStage::Compute => {
                let sg_size = if std::env::var("HAMLET_LLPC_WAVE32").is_ok_and(|v| v == "1") { 32 } else { 64 };
                let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sg_size);
                let st = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(entry)
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut sg);
                let info = [vk::ComputePipelineCreateInfo::default().flags(cap_flags).stage(st).layout(self.layout)];
                unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
            }
            ShaderStage::Mesh => {
                let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(64);
                let st = [vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::MESH_EXT)
                    .module(module)
                    .name(entry)
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut sg)];
                let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
                let rs = vk::PipelineRasterizationStateCreateInfo::default()
                    .polygon_mode(vk::PolygonMode::FILL)
                    .cull_mode(vk::CullModeFlags::NONE)
                    .line_width(1.0)
                    .rasterizer_discard_enable(true);
                let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
                let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
                let mut rendering = vk::PipelineRenderingCreateInfo::default();
                let info = [vk::GraphicsPipelineCreateInfo::default()
                    .flags(cap_flags)
                    .stages(&st)
                    .viewport_state(&vp)
                    .rasterization_state(&rs)
                    .multisample_state(&ms)
                    .dynamic_state(&dy)
                    .layout(self.layout)
                    .push_next(&mut rendering)];
                unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }
            }
            other => bail!("stage {other:?} not benchmarked"),
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        unsafe { d.destroy_shader_module(module, None) };
        match res {
            Ok(p) => {
                for x in p {
                    if let Some(ext) = &self.vk.khr_pipeline_executable_properties {
                        hamlet_vk::log_pipeline_executable_stats(ext, x, label);
                    }
                    unsafe { d.destroy_pipeline(x, None) };
                }
                Ok(ms)
            }
            Err((p, e)) => {
                for x in p.into_iter().filter(|x| *x != vk::Pipeline::null()) {
                    unsafe { d.destroy_pipeline(x, None) };
                }
                bail!("vkCreate*Pipelines: {e}")
            }
        }
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        unsafe { self.vk.device.destroy_pipeline_layout(self.layout, None) };
    }
}

pub fn run(dir: &Path, top: usize, stage_name: &str, max_words: usize, json: Option<PathBuf>) -> Result<()> {
    let stage = match stage_name {
        "Compute" => ShaderStage::Compute,
        "Geometry" => ShaderStage::Mesh,
        other => bail!("--stage {other}: only Compute or Geometry"),
    };
    let files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&format!("{stage_name}_"))))
        .collect();
    println!("[llpc-bench] {} {stage_name} shaders; sizing the legacy SPIR-V ...", files.len());
    let sizes: Mutex<Vec<(usize, PathBuf)>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(p) = files.get(i) else { break };
                    let Some(w) = words_of(p) else { continue };
                    if let Ok(Some((spv, _))) = std::panic::catch_unwind(|| spirv(&w, stage, true)) {
                        sizes.lock().unwrap().push((spv.len(), p.clone()));
                    }
                }
            });
        }
    });
    let mut sizes = sizes.into_inner().unwrap();
    sizes.retain(|(n, _)| *n <= max_words);
    sizes.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    sizes.truncate(top);

    let bench = Bench::new()?;
    println!("[llpc-bench] device {}; timing {} shaders (legacy, then new)", bench.vk.caps.device_name, sizes.len());
    let nonce = format!("hamlet-llpc-bench {}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos());
    let mut rows = Vec::new();
    let new_only = std::env::var("HAMLET_LLPC_NEW_ONLY").is_ok_and(|v| v == "1");
    for (_, path) in &sizes {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let hash = name.split('_').nth(1).unwrap_or("").to_string();
        let w = words_of(path).unwrap();
        let (old, class) = if new_only {
            (Vec::new(), '?')
        } else {
            spirv(&w, stage, true).unwrap()
        };
        let (new, new_class) = spirv(&w, stage, false).context("new lowering failed")?;
        let class = if new_only { new_class } else { class };
        let mut row = BenchRow {
            hash: hash.clone(),
            stage: stage_name.to_string(),
            cfg_class: class,
            legacy_words: old.len(),
            new_words: new.len(),
            legacy_ms: None,
            new_ms: None,
            legacy_error: None,
            new_error: None,
        };
        if !new_only {
            match bench.time(&with_nonce(&old, &format!("{nonce} old {hash}")), stage, &format!("old:{hash}")) {
                Ok(ms) => row.legacy_ms = Some(ms),
                Err(e) => row.legacy_error = Some(format!("{e:#}")),
            }
        }
        match bench.time(&with_nonce(&new, &format!("{nonce} new {hash}")), stage, &format!("new:{hash}")) {
            Ok(ms) => row.new_ms = Some(ms),
            Err(e) => row.new_error = Some(format!("{e:#}")),
        }
        println!(
            "[llpc-bench] {hash} class {class}: words {} -> {} | ms {} -> {}",
            row.legacy_words,
            row.new_words,
            row.legacy_ms.map_or("ERR".into(), |m| format!("{m:.1}")),
            row.new_ms.map_or("ERR".into(), |m| format!("{m:.1}")),
        );
        rows.push(row);
    }
    let both: Vec<&BenchRow> = rows.iter().filter(|r| r.legacy_ms.is_some() && r.new_ms.is_some()).collect();
    let tot_old: f64 = both.iter().map(|r| r.legacy_ms.unwrap()).sum();
    let tot_new: f64 = both.iter().map(|r| r.new_ms.unwrap()).sum();
    println!(
        "[llpc-bench] total over {} pairs: legacy {:.1} ms, new {:.1} ms ({:.1}x)",
        both.len(),
        tot_old,
        tot_new,
        if tot_new > 0.0 { tot_old / tot_new } else { 0.0 }
    );
    if let Some(out) = json {
        std::fs::write(&out, serde_json::to_vec_pretty(&rows)?)?;
        println!("[llpc-bench] wrote {}", out.display());
    }
    Ok(())
}
