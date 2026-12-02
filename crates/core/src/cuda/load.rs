//! Load GGUF weights onto GPU and compile NVRTC kernels.

use super::decode::DecodeBackend;
use super::device::init_device;
use super::model::CudaModel;
use super::types::{
    FullAttnWeights, GpuLayer, GpuMat, LayerAttn, LayerFfn, LinearAttnWeights, MoeFfnWeights,
    WType, MAX_BATCH,
};
use crate::config::LayerKind;
use crate::config::ModelConfig;
use crate::quant::{dequant_f32, f16_to_f32, f32_to_f16};
use anyhow::{anyhow, bail, Context, Result};
use taraference_gguf::{GgmlType, GgufFile};

fn wtype_of(t: GgmlType) -> Result<WType> {
    Ok(match t {
        GgmlType::Q4_K => WType::Q4K,
        GgmlType::Q4_0 => WType::Q4_0,
        GgmlType::Q5_K => WType::Q5K,
        GgmlType::Q5_0 => WType::Q5_0,
        GgmlType::Q6_K => WType::Q6K,
        GgmlType::Q8_0 => WType::Q8_0,
        other => bail!(
            "unsupported weight type {} (supported: Q4_0, Q4_K, Q5_K, Q5_0, Q6_K, Q8_0)",
            other.name()
        ),
    })
}

const Q5_K_BLOCK_BYTES: usize = 176;
const Q8_0_BLOCK_BYTES: usize = 34;
const Q4_K_BLOCK_BYTES: usize = 144;

/// How hybrid models treat Q5_K hot-path weights (attn_qkv / ssm_out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q5kDecodeMode {
    /// Keep native Q5_K (slow f32 GEMV — debug / quality check).
    Native,
    /// Default hybrid path: expand to Q8_0 for fast DP4A GEMV (more BW).
    ToQ8,
    /// Hybrid Qwen3.5 default: requantize Q5_K to Q4_K for less BW +
    /// existing Q4 DP4A kernels. Slight quality trade for ~15% less traffic.
    ToQ4,
}

fn q5k_decode_mode(is_hybrid: bool) -> Q5kDecodeMode {
    if std::env::var_os("TARAFER_Q5K_NATIVE").is_some() {
        return Q5kDecodeMode::Native;
    }
    // Explicit full force to Q8 even on non-hybrid.
    if std::env::var_os("TARAFER_Q5K_TRANSCODE").is_some() {
        return Q5kDecodeMode::ToQ8;
    }
    // Hybrid Qwen3.5 default: Q5_K -> Q4_K (less weight traffic, ~+12% decode on
    // 0.8B/RTX 3050 Ti). Slight quality trade; TARAFER_Q5K_TRANSCODE=1 keeps Q8_0.
    if is_hybrid {
        Q5kDecodeMode::ToQ4
    } else {
        Q5kDecodeMode::Native
    }
}

fn q5_k_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 0x3f, scales[j + 4] & 0x3f)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Pack eight 6-bit (scale, min) pairs into the 12-byte Q4_K scale field.
/// Matches `get_scale_min_k4` in `common.cu`.
fn pack_q4k_scales(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut scales = [0u8; 12];
    for j in 0..4 {
        scales[j] = sc[j] & 0x3f;
        scales[j + 4] = m[j] & 0x3f;
    }
    for j in 0..4 {
        let sc_hi = (sc[j + 4] >> 4) & 3;
        let m_hi = (m[j + 4] >> 4) & 3;
        scales[j] |= sc_hi << 6;
        scales[j + 4] |= m_hi << 6;
        scales[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
    }
    scales
}

fn dequant_q5_k_block(block: &[u8], out: &mut [f32; 256]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];
    let mut is = 0;
    let mut high_low = 1u8;
    let mut high_high = 2u8;
    for group in 0..4 {
        let (sc0, min0) = q5_k_scale_min(scales, is);
        let (sc1, min1) = q5_k_scale_min(scales, is + 1);
        let scale0 = d * sc0 as f32;
        let scale1 = d * sc1 as f32;
        let offset0 = dmin * min0 as f32;
        let offset1 = dmin * min1 as f32;
        let qbase = group * 32;
        let obase = group * 64;
        for l in 0..32 {
            let low = (qs[qbase + l] & 0x0f) + if qh[l] & high_low != 0 { 16 } else { 0 };
            let high = (qs[qbase + l] >> 4) + if qh[l] & high_high != 0 { 16 } else { 0 };
            out[obase + l] = scale0 * low as f32 - offset0;
            out[obase + 32 + l] = scale1 * high as f32 - offset1;
        }
        is += 2;
        high_low <<= 2;
        high_high <<= 2;
    }
}

/// Compatibility path for mixed GGUFs that store selected tensors as Q5_K.
/// CUDA uses the already complete Q8_0 GEMV/GEMM/embedding paths after this
/// one-time CPU conversion. Each Q5_K block (256 values) becomes 8 Q8_0 blocks.
fn transcode_q5_k_to_q8_0(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() % Q5_K_BLOCK_BYTES != 0 {
        bail!("invalid Q5_K tensor byte length {}", raw.len());
    }
    let mut out = Vec::with_capacity(raw.len() / Q5_K_BLOCK_BYTES * 8 * Q8_0_BLOCK_BYTES);
    let mut values = [0.0f32; 256];
    for block in raw.chunks_exact(Q5_K_BLOCK_BYTES) {
        dequant_q5_k_block(block, &mut values);
        for group in values.chunks_exact(32) {
            let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for &v in group {
                let q = if d == 0.0 {
                    0
                } else {
                    (v / d).round().clamp(-127.0, 127.0) as i8
                };
                out.push(q as u8);
            }
        }
    }
    Ok(out)
}

/// Requantize one dequantized 256-vector into a Q4_K block (144 B).
/// Layout matches `dequant_q4_k_block_smem` / `dot_q4_k_col_q8_range`.
fn quantize_q4_k_block(values: &[f32; 256], out: &mut [u8; Q4_K_BLOCK_BYTES]) {
    // 8 groups of 32: find per-group min and (max-min)/15 scale.
    let mut group_min = [0.0f32; 8];
    let mut group_scale = [0.0f32; 8];
    for g in 0..8 {
        let base = g * 32;
        let mut mn = values[base];
        let mut mx = values[base];
        for i in 1..32 {
            let v = values[base + i];
            mn = mn.min(v);
            mx = mx.max(v);
        }
        group_min[g] = mn;
        let span = mx - mn;
        group_scale[g] = if span > 0.0 { span / 15.0 } else { 0.0 };
    }

    let mut max_scale = 0.0f32;
    let mut max_min_abs = 0.0f32;
    for g in 0..8 {
        max_scale = max_scale.max(group_scale[g]);
        // dequant does: x = d*sc*q - dmin*m  → offset = dmin*m ≈ -min when min≤0,
        // or more generally m tracks |offset| with the sign absorbed into the math
        // (GGML stores mins as non-negative magnitudes of the subtracted term).
        max_min_abs = max_min_abs.max((-group_min[g]).max(0.0));
        // Also cover positive mins (rare): treat offset magnitude.
        max_min_abs = max_min_abs.max(group_min[g].abs());
    }

    let d = if max_scale > 0.0 {
        max_scale / 63.0
    } else {
        0.0
    };
    let dmin = if max_min_abs > 0.0 {
        max_min_abs / 63.0
    } else {
        0.0
    };

    let mut sc_q = [0u8; 8];
    let mut m_q = [0u8; 8];
    for g in 0..8 {
        sc_q[g] = if d > 0.0 {
            (group_scale[g] / d).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        // Offset magnitude for dequant subtraction. Prefer -min when min is negative
        // (common after centering); otherwise |min|.
        let offset_mag = if group_min[g] <= 0.0 {
            -group_min[g]
        } else {
            group_min[g]
        };
        m_q[g] = if dmin > 0.0 {
            (offset_mag / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }
    let scales = pack_q4k_scales(&sc_q, &m_q);

    out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    out[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
    out[4..16].copy_from_slice(&scales);

    // qs: 128 bytes, 4 groups of 32 bytes packing two 4-bit values (low/high nibble).
    for t in 0..4 {
        let g0 = t * 2;
        let g1 = t * 2 + 1;
        let scale0 = d * sc_q[g0] as f32;
        let scale1 = d * sc_q[g1] as f32;
        let offset0 = dmin * m_q[g0] as f32;
        let offset1 = dmin * m_q[g1] as f32;
        let base0 = g0 * 32;
        let base1 = g1 * 32;
        for l in 0..32 {
            let q0 = if scale0 > 0.0 {
                ((values[base0 + l] + offset0) / scale0)
                    .round()
                    .clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let q1 = if scale1 > 0.0 {
                ((values[base1 + l] + offset1) / scale1)
                    .round()
                    .clamp(0.0, 15.0) as u8
            } else {
                0
            };
            out[16 + t * 32 + l] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
        }
    }
}

/// Q35-fast path: each Q5_K block (176 B) → Q4_K block (144 B). ~18% less bytes
/// than native Q5 and ~47% less than the default Q5→Q8 expand, with DP4A GEMV.
fn transcode_q5_k_to_q4_k(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() % Q5_K_BLOCK_BYTES != 0 {
        bail!("invalid Q5_K tensor byte length {}", raw.len());
    }
    let n_blocks = raw.len() / Q5_K_BLOCK_BYTES;
    let mut out = vec![0u8; n_blocks * Q4_K_BLOCK_BYTES];
    let mut values = [0.0f32; 256];
    let mut block_out = [0u8; Q4_K_BLOCK_BYTES];
    for (i, block) in raw.chunks_exact(Q5_K_BLOCK_BYTES).enumerate() {
        dequant_q5_k_block(block, &mut values);
        quantize_q4_k_block(&values, &mut block_out);
        let dst = i * Q4_K_BLOCK_BYTES;
        out[dst..dst + Q4_K_BLOCK_BYTES].copy_from_slice(&block_out);
    }
    Ok(out)
}

fn transcode_q5_1_to_q8_0(raw: &[u8]) -> Result<Vec<u8>> {
    const Q5_1_BLOCK_BYTES: usize = 24;
    if raw.len() % Q5_1_BLOCK_BYTES != 0 {
        bail!("invalid Q5_1 tensor byte length {}", raw.len());
    }
    let mut out = Vec::with_capacity(raw.len() / Q5_1_BLOCK_BYTES * Q8_0_BLOCK_BYTES);
    let mut values = [0.0f32; 32];
    for block in raw.chunks_exact(Q5_1_BLOCK_BYTES) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let min = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        let qs = &block[8..24];
        for j in 0..16 {
            let high0 = (((qh >> j) << 4) & 0x10) as u8;
            let high1 = ((qh >> (j + 12)) & 0x10) as u8;
            values[j] = ((qs[j] & 0x0f) | high0) as f32 * d + min;
            values[j + 16] = ((qs[j] >> 4) | high1) as f32 * d + min;
        }
        let amax = values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let q8_d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        out.extend_from_slice(&f32_to_f16(q8_d).to_le_bytes());
        for &v in &values {
            let q = if q8_d == 0.0 {
                0
            } else {
                (v / q8_d).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    Ok(out)
}

fn f32_host(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = gguf.tensor(name).ok_or_else(|| anyhow!("missing {name}"))?;
    if t.ggml_type != GgmlType::F32 {
        bail!("{name} not F32");
    }
    let mut v = vec![0f32; t.n_elements() as usize];
    dequant_f32(gguf.tensor_data(t), &mut v);
    Ok(v)
}

const Q6_COMPACT_BLOCK_BYTES: usize = 212;

/// Tara 2.0 was trained with interleaved RoPE pairs (2i, 2i+1); our kernels rotate
/// NeoX halves (i, i + hd/2). Reorder each head's output features to
/// [even..., odd...]: q·k is unchanged and NeoX pair i == interleaved pair i.
fn interleaved_to_neox_index(c: usize, head_dim: usize) -> usize {
    let h = c / head_dim;
    let j = c % head_dim;
    let half = head_dim / 2;
    let old = if j < half { 2 * j } else { 2 * (j - half) + 1 };
    h * head_dim + old
}

fn permute_cols(raw: &[u8], col_bytes: usize, n_cols: usize, head_dim: usize) -> Vec<u8> {
    let mut out = vec![0u8; raw.len()];
    for c in 0..n_cols {
        let o = interleaved_to_neox_index(c, head_dim);
        out[c * col_bytes..(c + 1) * col_bytes]
            .copy_from_slice(&raw[o * col_bytes..(o + 1) * col_bytes]);
    }
    out
}

fn align_q6_decode(raw: &[u8], n_rows: usize, n_cols: usize, col_bytes: usize) -> Vec<u8> {
    let n_blocks = n_rows / 256;
    let compact_col_bytes = n_blocks * Q6_COMPACT_BLOCK_BYTES;
    let mut out = vec![0u8; n_cols * compact_col_bytes];
    for col in 0..n_cols {
        for bi in 0..n_blocks {
            let src = col * col_bytes + bi * 210;
            let dst = col * compact_col_bytes + bi * Q6_COMPACT_BLOCK_BYTES;
            out[dst..dst + 210].copy_from_slice(&raw[src..src + 210]);
        }
    }
    out
}

impl CudaModel {
    pub fn load(gguf: &GgufFile) -> Result<Self> {
        Self::load_with(gguf, DecodeBackend::default())
    }

    pub fn load_with(gguf: &GgufFile, decode: DecodeBackend) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(gguf)?;
        eprintln!(
            "GPU | {} L={} d={} heads={}/{} ff={} | {:.2} GiB Q-weights | decode={}",
            cfg.architecture,
            cfg.n_layer,
            cfg.n_embd,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.n_ff,
            gguf.total_tensor_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            decode.name()
        );

        let device = init_device()?;
        let ctx = device.ctx;
        let stream = device.stream;
        let module = device.module;
        let k = device.kernels;
        let gpu_name = device.gpu_name;
        let cc_major = device.compute_major;
        let cc_minor = device.compute_minor;
        let arch = device.nvrtc_arch;

        // Q5_K f32-dot GEMV is much slower than Q8/Q4 DP4A on sm_86 decode.
        // Hybrid Qwen3.5 puts Q5_K on the hot path (attn_qkv / ssm_out).
        //   default:          Q5_K → Q4_K  (speed, less BW)
        //   TARAFER_Q5K_TRANSCODE: Q5_K → Q8_0 (quality, more BW)
        //   TARAFER_Q5K_NATIVE: keep Q5_K
        let q5k_mode = q5k_decode_mode(cfg.is_hybrid());
        if matches!(q5k_mode, Q5kDecodeMode::ToQ4) && std::env::var_os("TARAFER_VERBOSE").is_some() {
            eprintln!(
                "variant | q35fast  Q5_K→Q4_K + DP4A prefill tiles={} (PLD opt-in: TARAFER_Q35_SPEC=1)",
                super::types::GEMM_DP4A_MAX_TOK
            );
        }
        let q5k_to_q8 = std::cell::Cell::new(0usize);
        let q5k_to_q4 = std::cell::Cell::new(0usize);
        let q5_1_transcoded = std::cell::Cell::new(0usize);
        let upload_mat = |name: &str| -> Result<GpuMat> {
            let t = gguf.tensor(name).ok_or_else(|| anyhow!("missing {name}"))?;
            let n_rows = t.dims[0] as usize;
            let n_cols = *t.dims.get(1).unwrap_or(&1) as usize;
            let source_raw = gguf.tensor_data(t);
            // (bytes, resulting WType)
            let converted: Option<(Vec<u8>, WType)> = match t.ggml_type {
                GgmlType::Q5_K => match q5k_mode {
                    Q5kDecodeMode::Native => None,
                    Q5kDecodeMode::ToQ8 => {
                        q5k_to_q8.set(q5k_to_q8.get() + 1);
                        Some((
                            transcode_q5_k_to_q8_0(source_raw)
                                .with_context(|| format!("transcode {name} Q5_K -> Q8_0"))?,
                            WType::Q8_0,
                        ))
                    }
                    Q5kDecodeMode::ToQ4 => {
                        q5k_to_q4.set(q5k_to_q4.get() + 1);
                        Some((
                            transcode_q5_k_to_q4_k(source_raw)
                                .with_context(|| format!("transcode {name} Q5_K -> Q4_K"))?,
                            WType::Q4K,
                        ))
                    }
                },
                GgmlType::Q5_1 => {
                    q5_1_transcoded.set(q5_1_transcoded.get() + 1);
                    Some((
                        transcode_q5_1_to_q8_0(source_raw)
                            .with_context(|| format!("transcode {name} Q5_1 -> Q8_0"))?,
                        WType::Q8_0,
                    ))
                }
                _ => None,
            };
            let (raw, wtype, col_bytes) = if let Some((ref data, wt)) = converted {
                let cb = match wt {
                    WType::Q4K => GgmlType::Q4_K.nbytes(n_rows as u64) as usize,
                    WType::Q8_0 => GgmlType::Q8_0.nbytes(n_rows as u64) as usize,
                    _ => unreachable!("q5 transcode only yields Q4K/Q8_0"),
                };
                (data.as_slice(), wt, cb)
            } else {
                (
                    source_raw,
                    wtype_of(t.ggml_type)?,
                    t.ggml_type.nbytes(n_rows as u64) as usize,
                )
            };
            let decode_data = None;
            let decode_col_bytes = col_bytes;
            let (compact_data, compact_col_bytes) = if wtype == WType::Q6K {
                let compact = align_q6_decode(raw, n_rows, n_cols, col_bytes);
                (
                    Some(stream.clone_htod(&compact)?),
                    (n_rows / 256) * Q6_COMPACT_BLOCK_BYTES,
                )
            } else {
                (None, 0)
            };
            Ok(GpuMat {
                data: stream.clone_htod(raw)?,
                decode_data,
                compact_data,
                n_rows,
                n_cols,
                col_bytes,
                decode_col_bytes,
                compact_col_bytes,
                wtype,
            })
        };
        // Default: plain RMS weights (GGUF stores usable scales for llama.cpp).
        // Set TARAFER_RMS_ONE_PLUS=1 to bake (1+w) if a convert left raw HF weights.
        let one_plus = cfg.is_hybrid() && std::env::var_os("TARAFER_RMS_ONE_PLUS").is_some();
        if one_plus {
            eprintln!("approx | RMSNorm bake (1+w) for qwen35");
        }
        let upload_vec = |name: &str| -> Result<_> {
            let mut v = f32_host(gguf, name)?;
            if one_plus {
                for x in &mut v {
                    *x += 1.0;
                }
            }
            Ok(stream.clone_htod(&v)?)
        };
        let upload_vec_plain =
            |name: &str| -> Result<_> { Ok(stream.clone_htod(&f32_host(gguf, name)?)?) };
        let is_tara2 = cfg.architecture == "tara2";
        let head_dim_cfg = cfg.head_dim();
        // Raw Q8_0 bytes → GpuMat (column-major, n_rows per column).
        let q8_mat = |raw: &[u8], n_rows: usize, n_cols: usize| -> Result<GpuMat> {
            let col_bytes = GgmlType::Q8_0.nbytes(n_rows as u64) as usize;
            if raw.len() != col_bytes * n_cols {
                bail!("q8 slab size {} != {}x{}", raw.len(), col_bytes, n_cols);
            }
            Ok(GpuMat {
                data: stream.clone_htod(raw)?,
                decode_data: None,
                compact_data: None,
                n_rows,
                n_cols,
                col_bytes,
                decode_col_bytes: col_bytes,
                compact_col_bytes: 0,
                wtype: WType::Q8_0,
            })
        };
        let q8_tensor = |name: &str| -> Result<(&[u8], usize, usize)> {
            let t = gguf.tensor(name).ok_or_else(|| anyhow!("missing {name}"))?;
            if t.ggml_type != GgmlType::Q8_0 {
                bail!("{name}: tara2 loader expects Q8_0, got {}", t.ggml_type.name());
            }
            let n_rows = t.dims[0] as usize;
            let n_cols: usize = t.dims[1..].iter().map(|&d| d as usize).product();
            Ok((gguf.tensor_data(t), n_rows, n_cols))
        };
        // q/k projection with RoPE pairing permuted to NeoX.
        let upload_qk = |name: &str| -> Result<GpuMat> {
            if !is_tara2 {
                return upload_mat(name);
            }
            let (raw, n_rows, n_cols) = q8_tensor(name)?;
            let cb = GgmlType::Q8_0.nbytes(n_rows as u64) as usize;
            q8_mat(&permute_cols(raw, cb, n_cols, head_dim_cfg), n_rows, n_cols)
        };
        let upload_qk_norm = |name: &str| -> Result<_> {
            let v = f32_host(gguf, name)?;
            let v = if is_tara2 {
                (0..v.len())
                    .map(|c| v[interleaved_to_neox_index(c, v.len())])
                    .collect()
            } else {
                v
            };
            Ok(stream.clone_htod(&v)?)
        };
        // Tara 2.0 MoE FFN: routed expert slabs + shared expert appended as id n_experts.
        let upload_tara2_moe = |p: &str| -> Result<LayerFfn> {
            let n_experts = cfg.n_experts;
            let pack = |kind: &str| -> Result<GpuMat> {
                let (raw, n_rows, n_cols) = q8_tensor(&format!("{p}.ffn_{kind}_exps.weight"))?;
                let mut bytes = raw.to_vec();
                let mut cols = n_cols;
                if cfg.n_shared_experts > 0 {
                    let (sraw, s_rows, s_cols) =
                        q8_tensor(&format!("{p}.ffn_{kind}_shexp.weight"))?;
                    if s_rows != n_rows || s_cols * n_experts != n_cols * cfg.n_shared_experts {
                        bail!("{p} shared expert {kind} shape mismatch");
                    }
                    bytes.extend_from_slice(sraw);
                    cols += s_cols;
                }
                q8_mat(&bytes, n_rows, cols)
            };
            let router = f32_host(gguf, &format!("{p}.ffn_gate_inp.weight"))?;
            if router.len() != n_experts * cfg.n_embd {
                bail!("{p} router has {} elems", router.len());
            }
            let bias = f32_host(gguf, &format!("{p}.exp_probs_b.bias"))
                .unwrap_or_else(|_| vec![0.0; n_experts]);
            Ok(LayerFfn::Moe(MoeFfnWeights {
                router: stream.clone_htod(&router)?,
                n_experts,
                top_k: cfg.router_top_k,
                expert_ff: cfg.expert_ff,
                gate_all: pack("gate")?,
                up_all: pack("up")?,
                down_all: pack("down")?,
                route_bias: Some(stream.clone_htod(&bias)?),
                n_shared: cfg.n_shared_experts,
            }))
        };

        let mut token_embd = upload_mat("token_embd.weight")?;
        let output_norm = upload_vec("output_norm.weight")?;
        let mut output = upload_mat("output.weight").ok();
        let mut output_special = None;
        let mut output_special_id = None;
        // Hybrid + huge vocab (Qwen3.5) pays a full-head GEMV every token. Default
        // a generous active shortlist for speed; full vocab with TARAFER_FULL_VOCAB=1.
        let vocab_limit = std::env::var("TARAFER_VOCAB_LIMIT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| {
                if cfg.is_hybrid()
                    && cfg.n_vocab > 100_000
                    && std::env::var_os("TARAFER_FULL_VOCAB").is_none()
                {
                    // Aggressive shortlist for single-stream decode speed on 4GB.
                    Some(49_152)
                } else {
                    None
                }
            });
        if let Some(limit) = vocab_limit.filter(|&n| n >= 1024 && n < cfg.n_vocab) {
            let eos = gguf.meta_u32("tokenizer.ggml.eos_token_id").or_else(|| {
                gguf.meta_u64("tokenizer.ggml.eos_token_id")
                    .map(|v| v as u32)
            });
            if let Some(eos) = eos.filter(|&id| id as usize >= limit && (id as usize) < cfg.n_vocab)
            {
                let name = if output.is_some() {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                let t = gguf.tensor(name).ok_or_else(|| anyhow!("missing {name}"))?;
                let n_rows = t.dims[0] as usize;
                let col_bytes = t.ggml_type.nbytes(n_rows as u64) as usize;
                let raw = gguf.tensor_data(t);
                let start = eos as usize * col_bytes;
                let one_col = &raw[start..start + col_bytes];
                let wtype = wtype_of(t.ggml_type)?;
                let (compact_data, compact_col_bytes) = if wtype == WType::Q6K {
                    let compact = align_q6_decode(one_col, n_rows, 1, col_bytes);
                    (
                        Some(stream.clone_htod(&compact)?),
                        (n_rows / 256) * Q6_COMPACT_BLOCK_BYTES,
                    )
                } else {
                    (None, 0)
                };
                output_special = Some(GpuMat {
                    data: stream.clone_htod(one_col)?,
                    decode_data: None,
                    compact_data,
                    n_rows,
                    n_cols: 1,
                    col_bytes,
                    decode_col_bytes: col_bytes,
                    compact_col_bytes,
                    wtype,
                });
                output_special_id = Some(eos);
            }
            if let Some(ref mut matrix) = output {
                matrix.n_cols = limit;
            } else {
                token_embd.n_cols = limit;
            }
            eprintln!(
                "approximation | active_vocab={limit}/{} (low-id shortlist + eos={:?})",
                cfg.n_vocab, output_special_id
            );
        }

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("blk.{i}");
            let ffn_norm = upload_vec(&format!("{p}.ffn_norm.weight"))
                .or_else(|_| upload_vec(&format!("{p}.post_attention_norm.weight")))?;
            let kind = cfg
                .layer_kinds
                .get(i)
                .copied()
                .unwrap_or(LayerKind::FullAttention);
            let attn = match kind {
                LayerKind::FullAttention => LayerAttn::Full(FullAttnWeights {
                    wq: upload_qk(&format!("{p}.attn_q.weight"))?,
                    bq: upload_vec(&format!("{p}.attn_q.bias")).ok(),
                    wk: upload_qk(&format!("{p}.attn_k.weight"))?,
                    bk: upload_vec(&format!("{p}.attn_k.bias")).ok(),
                    wv: upload_mat(&format!("{p}.attn_v.weight"))?,
                    bv: upload_vec(&format!("{p}.attn_v.bias")).ok(),
                    wo: upload_mat(&format!("{p}.attn_output.weight"))?,
                    attn_q_norm: upload_qk_norm(&format!("{p}.attn_q_norm.weight")).ok(),
                    attn_k_norm: upload_qk_norm(&format!("{p}.attn_k_norm.weight")).ok(),
                    fused_q_gate: cfg.fused_q_gate,
                }),
                LayerKind::LinearAttention => {
                    let conv_t = gguf
                        .tensor(&format!("{p}.ssm_conv1d.weight"))
                        .ok_or_else(|| anyhow!("missing {p}.ssm_conv1d.weight"))?;
                    // GGUF dims [kernel, channels] for f32.
                    let conv_kernel = conv_t.dims[0] as usize;
                    let conv_channels = conv_t.dims.get(1).copied().unwrap_or(0) as usize;
                    let conv_raw = gguf.tensor_data(conv_t);
                    let conv_f32: Vec<f32> = conv_raw
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    LayerAttn::Linear(LinearAttnWeights {
                        wqkv: upload_mat(&format!("{p}.attn_qkv.weight"))?,
                        w_gate: upload_mat(&format!("{p}.attn_gate.weight"))?,
                        conv1d: stream.clone_htod(&conv_f32)?,
                        conv_kernel,
                        conv_channels,
                        ssm_a: upload_vec_plain(&format!("{p}.ssm_a"))?,
                        ssm_dt: upload_vec_plain(&format!("{p}.ssm_dt.bias"))?,
                        ssm_alpha: upload_mat(&format!("{p}.ssm_alpha.weight"))?,
                        ssm_beta: upload_mat(&format!("{p}.ssm_beta.weight"))?,
                        // Gated RMSNorm uses plain weight (not 1+w).
                        ssm_norm: upload_vec_plain(&format!("{p}.ssm_norm.weight"))?,
                        ssm_out: upload_mat(&format!("{p}.ssm_out.weight"))?,
                        n_k_heads: cfg.ssm_n_k_heads,
                        n_v_heads: cfg.ssm_n_v_heads,
                        state_size: cfg.ssm_state_size,
                    })
                }
            };
            layers.push(GpuLayer {
                attn_norm: upload_vec(&format!("{p}.attn_norm.weight"))?,
                ffn_norm,
                attn,
                ffn: if is_tara2 && cfg.is_moe() && i >= cfg.num_dense_layers {
                    upload_tara2_moe(&p)?
                } else {
                    LayerFfn::Dense {
                        gate: upload_mat(&format!("{p}.ffn_gate.weight"))?,
                        up: upload_mat(&format!("{p}.ffn_up.weight"))?,
                        down: upload_mat(&format!("{p}.ffn_down.weight"))?,
                    }
                },
            });
        }
        if q5k_to_q8.get() != 0 || q5k_to_q4.get() != 0 || q5_1_transcoded.get() != 0 {
            eprintln!(
                "load fast-path | Q5_K->Q8_0={} Q5_K->Q4_K={} Q5_1->Q8_0={} (native: TARAFER_Q5K_NATIVE=1; Q8 quality: TARAFER_Q5K_TRANSCODE=1)",
                q5k_to_q8.get(),
                q5k_to_q4.get(),
                q5_1_transcoded.get()
            );
        }
        let mut type_counts = [0usize; 5];
        let mut type_bytes = [0usize; 5];
        let mut count_mat = |m: &GpuMat| {
            let idx = match m.wtype {
                WType::Q4K | WType::Q4_0 | WType::Q4_0_BM | WType::F16 => 0,
                WType::Q5K => 1,
                WType::Q5_0 => 2,
                WType::Q6K => 3,
                WType::Q8_0 => 4,
            };
            type_counts[idx] += 1;
            type_bytes[idx] += m.col_bytes * m.n_cols;
        };
        count_mat(&token_embd);
        if let Some(ref m) = output {
            count_mat(m);
        }
        for layer in &layers {
            match &layer.ffn {
                LayerFfn::Dense { gate, up, down } => {
                    count_mat(gate);
                    count_mat(up);
                    count_mat(down);
                }
                LayerFfn::Moe(m) => {
                    count_mat(&m.gate_all);
                    count_mat(&m.up_all);
                    count_mat(&m.down_all);
                }
            }
            match &layer.attn {
                LayerAttn::Full(a) => {
                    count_mat(&a.wq);
                    count_mat(&a.wk);
                    count_mat(&a.wv);
                    count_mat(&a.wo);
                }
                LayerAttn::Linear(a) => {
                    count_mat(&a.wqkv);
                    count_mat(&a.w_gate);
                    count_mat(&a.ssm_alpha);
                    count_mat(&a.ssm_beta);
                    count_mat(&a.ssm_out);
                }
            }
        }
        if cfg.is_hybrid() {
            let n_full = cfg
                .layer_kinds
                .iter()
                .filter(|k| matches!(k, LayerKind::FullAttention))
                .count();
            let n_lin = cfg.n_layer - n_full;
            eprintln!(
                "hybrid | qwen35  full_attn={n_full}  linear_gdn={n_lin}  rope_dim={}  ssm d_k={} heads_k/v={}/{}",
                cfg.rope_dim,
                cfg.ssm_state_size,
                cfg.ssm_n_k_heads,
                cfg.ssm_n_v_heads
            );
        }
        eprintln!(
            "weights | Q4_K={} ({:.2} GiB) Q5_K={} ({:.2} GiB) Q5_0={} ({:.2} GiB) Q6_K={} ({:.2} GiB) Q8_0={} ({:.2} GiB)",
            type_counts[0], type_bytes[0] as f64 / 1073741824.0,
            type_counts[1], type_bytes[1] as f64 / 1073741824.0,
            type_counts[2], type_bytes[2] as f64 / 1073741824.0,
            type_counts[3], type_bytes[3] as f64 / 1073741824.0,
            type_counts[4], type_bytes[4] as f64 / 1073741824.0,
        );
        // Ensure no pending default-stream work before inference/graphs.
        ctx.synchronize().context("ctx sync after load")?;
        eprintln!(
            "ready | decode={} | Q4_K×Q8 DP4A | fused projections | CUDA-graph ready",
            decode.name()
        );

        let n_embd = cfg.n_embd;
        let n_kv = cfg.n_head_kv * cfg.head_dim();
        let head_dim = cfg.head_dim();
        let n_q = cfg.n_head * head_dim;
        let n_q_proj = cfg.q_proj_dim();
        let ssm_qkv = if cfg.is_hybrid() {
            cfg.ssm_conv_channels().max(1)
        } else {
            1
        };
        let ssm_key = if cfg.is_hybrid() {
            cfg.ssm_key_dim().max(1)
        } else {
            1
        };
        let ssm_val = if cfg.is_hybrid() {
            cfg.ssm_value_dim().max(1)
        } else {
            1
        };
        let ssm_nv = cfg.ssm_n_v_heads.max(1);
        let b = MAX_BATCH;
        // Active vocab may be shortlisted (hybrid speed path).
        let active_vocab = output
            .as_ref()
            .map(|m| m.n_cols)
            .unwrap_or(token_embd.n_cols)
            + usize::from(output_special.is_some());
        // Split-K partials: enough for largest single-token GEMV (usually vocab).
        let gemv_partial_stride = active_vocab
            .max(cfg.n_ff)
            .max(n_embd)
            .max(n_kv)
            .max(n_q_proj)
            .max(ssm_qkv)
            .max(ssm_val);
        const GEMV_SPLIT_MAX: usize = 8;
        use super::decode::FLASH_MAX_SPLIT;
        let flash_partial_stride = 2 + head_dim;
        let flash_partial_n = cfg.n_head * FLASH_MAX_SPLIT as usize * flash_partial_stride;
        // Hybrid GDN updates fixed device buffers in-place — CUDA graphs work
        // when capture saves/restores recurrent state (see try_capture_decode_graph).
        if cfg.is_hybrid() {
            eprintln!(
                "CUDA graph | hybrid ok (GDN/conv state fixed pointers; capture saves/restores)"
            );
        }
        Ok(Self {
            x: stream.alloc_zeros(b * n_embd)?,
            // Qwen3 can have n_head*head_dim > n_embd; xb is reused for
            // normalized hidden state and the attention result.
            xb: stream.alloc_zeros(b * n_embd.max(n_q).max(ssm_val))?,
            xb2: stream.alloc_zeros(b * n_embd.max(ssm_val))?,
            q: stream.alloc_zeros(b * n_q_proj.max(ssm_qkv))?,
            k_buf: stream.alloc_zeros(b * n_kv.max(ssm_key))?,
            v_buf: stream.alloc_zeros(b * n_kv.max(ssm_val))?,
            hb: stream.alloc_zeros(b * cfg.n_ff)?,
            hb2: stream.alloc_zeros(b * cfg.n_ff)?,
            x1: stream.alloc_zeros(n_embd)?,
            xb1: stream.alloc_zeros(n_embd)?,
            logits: stream.alloc_zeros(active_vocab)?,
            special_logit: stream.alloc_zeros(1)?,
            logits_batch: stream.alloc_zeros(super::types::MAX_VERIFY_TOKENS * active_vocab)?,
            argmax_buf: stream.alloc_zeros(1)?,
            argmax_batch: stream.alloc_zeros(super::types::MAX_VERIFY_TOKENS)?,
            tok_buf: stream.alloc_zeros(MAX_BATCH)?,
            // Prefill DP4A tiles + speculative verify (up to GEMM_DP4A_MAX_TOK rows).
            q8_x: stream.alloc_zeros(
                super::types::GEMM_DP4A_MAX_TOK * cfg.n_ff.max(n_embd).max(ssm_qkv).max(ssm_val),
            )?,
            q8_d: stream.alloc_zeros(
                super::types::GEMM_DP4A_MAX_TOK
                    * ((cfg.n_ff.max(n_embd).max(ssm_qkv).max(ssm_val) + 31) / 32),
            )?,
            q8_ff: stream.alloc_zeros(cfg.n_ff.max(32))?,
            q8_ff_d: stream.alloc_zeros((cfg.n_ff.max(32) + 31) / 32)?,
            gemv_partial: stream.alloc_zeros(GEMV_SPLIT_MAX * gemv_partial_stride)?,
            gemv_partial_stride,
            d_pos0: stream.alloc_zeros(1)?,
            d_token: stream.alloc_zeros(1)?,
            flash_partial: stream.alloc_zeros(flash_partial_n)?,
            gate_buf: stream.alloc_zeros(b * n_q.max(ssm_val))?,
            gdn_q: stream.alloc_zeros(b * ssm_key)?,
            gdn_k: stream.alloc_zeros(b * ssm_key)?,
            gdn_v: stream.alloc_zeros(b * ssm_val)?,
            gdn_z: stream.alloc_zeros(b * ssm_val)?,
            gdn_alpha: stream.alloc_zeros(b * ssm_nv)?,
            gdn_beta: stream.alloc_zeros(b * ssm_nv)?,
            gdn_conv: stream.alloc_zeros(b * ssm_qkv)?,
            gdn_out: stream.alloc_zeros(b * ssm_val)?,
            decode_graph: None,
            graph_tried: false,
            cuda_graph: true,
            graph_active: false,
            moe_idx: stream.alloc_zeros(8)?,
            moe_w: stream.alloc_zeros(8)?,
            out_of_core: None,
            cfg,
            decode,
            gpu_name,
            compute_major: cc_major,
            compute_minor: cc_minor,
            nvrtc_arch: arch,
            stream,
            _ctx: ctx,
            _module: module,
            k,
            token_embd,
            output_norm,
            output,
            output_special,
            output_special_id,
            layers,
        })
    }
}
