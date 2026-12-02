//! High-level inference engine: load model once, run completions.

use crate::backend::BackendKind;
use crate::chat::{format_chatml_for_model, ChatMessage};
use crate::cuda::{CudaKv, CudaModel, DecodeBackend};
use crate::session::{Session, SessionOptions, TurnStats};
use crate::tokenizer::Tokenizer;
use crate::ModelConfig;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;
use taraference_gguf::GgufFile;

fn dir_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if let Ok(m) = e.metadata() {
                if m.is_file() {
                    total += m.len();
                }
            }
        }
    }
    total
}

/// Find the exact reusable token prefix while leaving the final prompt token
/// to be evaluated so fresh next-token logits are always produced.
fn reusable_prefix_len(previous: &[u32], current: &[u32]) -> usize {
    let shared = previous
        .iter()
        .zip(current)
        .take_while(|(left, right)| left == right)
        .count();
    shared.min(current.len().saturating_sub(1))
}

/// Relative tokenizer GGUF candidates searched after env + pack-local paths.
fn default_tokenizer_candidates() -> &'static [&'static str] {
    &[
        "models/tara-sprint-80m-Q8_0.gguf",
        "models/tara-sprint-50m-Q8_0.gguf",
        "models/tara-sprint-150m-Q8_0.gguf",
    ]
}

/// Tokenizer GGUF for MoE packs: `TARAFER_TOKENIZER_GGUF`, pack-local `tokenizer.gguf`,
/// or a Tara-Sprint GGUF under `models/`.
fn resolve_tokenizer_gguf(pack_dir: &Path) -> Result<PathBuf> {
    if let Ok(p) = std::env::var("TARAFER_TOKENIZER_GGUF") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
        bail!("TARAFER_TOKENIZER_GGUF not a file: {}", pb.display());
    }
    let local = pack_dir.join("tokenizer.gguf");
    if local.is_file() {
        return Ok(local);
    }
    for rel in default_tokenizer_candidates() {
        let c = PathBuf::from(rel);
        if c.is_file() {
            return Ok(c);
        }
    }
    bail!(
        "MoE pack needs a tokenizer GGUF. Set TARAFER_TOKENIZER_GGUF=path/to/tara-sprint-*.gguf \
         (same vocab as training) or place tokenizer.gguf next to meta.json"
    );
}

#[cfg(test)]
mod tokenizer_resolve_tests {
    use super::default_tokenizer_candidates;

    #[test]
    fn default_candidates_are_relative_only() {
        for c in default_tokenizer_candidates() {
            assert!(!c.contains(':'), "no machine-local absolute paths: {c}");
            assert!(
                c.starts_with("models/"),
                "expected models/ relative path, got {c}"
            );
        }
    }
}

const GENERIC_SYSTEM: &str = "You are a helpful assistant.";
const TARA2_SYSTEM: &str =
    "You are Tara, a warm, playful friend. Chat casually, keep it fun and natural, and help out when asked.";

/// Configuration for loading an engine.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub max_seq: usize,
    pub max_new: usize,
    pub decode: DecodeBackend,
    pub default_system: String,
    /// Attempt CUDA graph capture for single-token decode after warm-up.
    pub cuda_graph: bool,
    /// Enable unstable, explicitly opted-in storage/runtime experiments.
    pub experimental: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            max_seq: 5000,
            max_new: 512,
            decode: DecodeBackend::default(),
            default_system: "You are a helpful assistant.".into(),
            cuda_graph: true,
            experimental: false,
        }
    }
}

/// Owns GPU model + tokenizer + one KV arena. One engine per process (single CUDA stream).
pub struct InferenceEngine {
    model: CudaModel,
    tok: Tokenizer,
    /// Reused across requests (cleared per stateless completion).
    kv: CudaKv,
    /// Token IDs for the most recent stateless prompt whose KV entries remain
    /// at the start of `kv`. Used only on non-recurrent transformer models.
    prompt_cache_tokens: Vec<u32>,
    /// Tokens currently held in `kv` by `score` / `next_suggestions`, and the
    /// per-position NLL already computed for them (`sc_nll[i]` = NLL of token i).
    sc_toks: Vec<u32>,
    sc_nll: Vec<f32>,
    pub model_path: PathBuf,
    /// GGUF file stem — the only model this process serves (OpenAI `model` id).
    pub model_id: String,
    pub max_seq: usize,
    pub max_new: usize,
    pub default_system: String,
    pub weight_gib: f64,
    /// Architecture-specific accelerator selected for this model.
    pub backend_kind: BackendKind,
}

impl InferenceEngine {
    pub fn load(cfg: EngineConfig) -> Result<Self> {
        let path = cfg.model_path.clone();
        eprintln!("loading {} …", path.display());

        // Directory with meta.json → Tara MoE Q8 pack (sparse experts).
        if path.is_dir() {
            return Self::load_moe_pack(cfg, path);
        }

        if cfg.experimental {
            bail!(
                "--experimental currently supports Tara MoE pack directories only; {} is a GGUF file",
                path.display()
            );
        }

        let gguf = GgufFile::open(&path).with_context(|| format!("open {}", path.display()))?;
        let weight_gib = gguf.total_tensor_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let tok = Tokenizer::from_gguf(&gguf)?;
        let mut model = CudaModel::load_with(&gguf, cfg.decode)?;
        model.set_cuda_graph(cfg.cuda_graph);
        let model_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("taraference")
            .to_string();
        let backend_kind = BackendKind::from_config_and_model_id(&model.cfg, &model_id);
        let requested_max_seq = cfg.max_seq.min(model.cfg.n_ctx);
        let max_seq = backend_kind.max_seq(cfg.max_seq, model.cfg.n_ctx, weight_gib);
        if max_seq != requested_max_seq {
            eprintln!(
                "backend | {} max_seq {requested_max_seq} → {max_seq} (weights {weight_gib:.2} GiB; set TARAFER_LONG_CTX=1 to keep)",
                backend_kind.name()
            );
        }
        eprintln!("backend | {}", backend_kind.name());
        let kv = model.alloc_kv(max_seq)?;
        eprintln!(
            "flags | cuda_graph={} | decode={}",
            cfg.cuda_graph,
            cfg.decode.name()
        );

        Ok(Self {
            model,
            tok,
            kv,
            prompt_cache_tokens: Vec::new(),
            sc_toks: Vec::new(),
            sc_nll: Vec::new(),
            model_path: path,
            model_id,
            max_seq,
            max_new: cfg.max_new,
            default_system: cfg.default_system,
            weight_gib,
            backend_kind,
        })
    }

    /// Load Tara MoE Q8 pack directory + tokenizer from a sibling/env GGUF.
    fn load_moe_pack(cfg: EngineConfig, path: PathBuf) -> Result<Self> {
        let meta = path.join("meta.json");
        if !meta.is_file() {
            bail!(
                "directory {} is not a Tara MoE pack (missing meta.json)",
                path.display()
            );
        }
        if cfg.experimental {
            eprintln!("experimental | route-first selected-expert streaming enabled");
        }
        let mut model = CudaModel::load_tara_moe_pack(&path, cfg.decode, cfg.experimental)?;
        // Device top-k + packed experts → fixed launch graph (real routing, no FIXED cheat).
        model.set_cuda_graph(cfg.cuda_graph && !cfg.experimental);

        let tok_gguf = resolve_tokenizer_gguf(&path)?;
        eprintln!("tokenizer | {}", tok_gguf.display());
        let tok_file = GgufFile::open(&tok_gguf)
            .with_context(|| format!("open tokenizer {}", tok_gguf.display()))?;
        let tok = Tokenizer::from_gguf(&tok_file)?;
        if tok.tokens.len() != model.cfg.n_vocab {
            eprintln!(
                "warn | tokenizer vocab {} != model n_vocab {} (pack may still run if ids overlap)",
                tok.tokens.len(),
                model.cfg.n_vocab
            );
        }

        let weight_gib = dir_bytes(&path) as f64 / (1024.0 * 1024.0 * 1024.0);
        let backend_kind = BackendKind::from_config(&model.cfg);
        debug_assert!(matches!(
            backend_kind,
            BackendKind::TaraMoe | BackendKind::Tara141
        ));
        let max_seq = backend_kind.max_seq(cfg.max_seq, model.cfg.n_ctx, weight_gib);
        eprintln!("backend | {}", backend_kind.name());
        let kv = model.alloc_kv(max_seq)?;
        let model_id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tara-moe")
            .to_string();
        eprintln!(
            "flags | cuda_graph={} | moe_device_topk={} | decode={} | weight_gib={weight_gib:.3}",
            cfg.cuda_graph,
            model.cfg.router_top_k,
            cfg.decode.name()
        );

        Ok(Self {
            model,
            tok,
            kv,
            prompt_cache_tokens: Vec::new(),
            sc_toks: Vec::new(),
            sc_nll: Vec::new(),
            model_path: path,
            model_id,
            max_seq,
            max_new: cfg.max_new,
            default_system: cfg.default_system,
            weight_gib,
            backend_kind,
        })
    }

    pub fn load_path(
        model: impl AsRef<Path>,
        decode: DecodeBackend,
        max_seq: usize,
        max_new: usize,
    ) -> Result<Self> {
        Self::load(EngineConfig {
            model_path: model.as_ref().to_path_buf(),
            max_seq,
            max_new,
            decode,
            ..EngineConfig::default()
        })
    }

    pub fn load_with_flags(
        model: impl AsRef<Path>,
        decode: DecodeBackend,
        max_seq: usize,
        max_new: usize,
        cuda_graph: bool,
        experimental: bool,
    ) -> Result<Self> {
        Self::load(EngineConfig {
            model_path: model.as_ref().to_path_buf(),
            max_seq,
            max_new,
            decode,
            cuda_graph,
            experimental,
            ..EngineConfig::default()
        })
    }

    pub fn cfg(&self) -> &ModelConfig {
        &self.model.cfg
    }

    pub fn decode(&self) -> DecodeBackend {
        self.model.decode
    }

    /// GPU name from CUDA (for profile logs across multi-GPU setups).
    pub fn gpu_name(&self) -> &str {
        &self.model.gpu_name
    }

    /// Compute capability `(major, minor)` of the loaded device.
    pub fn compute_capability(&self) -> (i32, i32) {
        (self.model.compute_major, self.model.compute_minor)
    }

    /// NVRTC `--gpu-architecture` used when compiling kernels (e.g. `sm_75`).
    pub fn nvrtc_arch(&self) -> &str {
        &self.model.nvrtc_arch
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// Produce Qwen-style last-token text embeddings. Each input is independent,
    /// has `<|endoftext|>` appended, and is returned L2-normalized.
    pub fn embeddings(
        &mut self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if inputs.is_empty() {
            bail!("embedding input must not be empty");
        }
        let dimensions = dimensions.unwrap_or(self.model.cfg.n_embd);
        if dimensions < 32 || dimensions > self.model.cfg.n_embd {
            bail!(
                "dimensions must be between 32 and {} (got {dimensions})",
                self.model.cfg.n_embd
            );
        }

        self.prompt_cache_tokens.clear();
        self.sc_toks.clear();
        self.sc_nll.clear();
        let mut vectors = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0usize;
        for input in inputs {
            if input.is_empty() {
                bail!("embedding input strings must not be empty");
            }
            let mut tokens = self.tok.encode(input, false);
            tokens.push(self.tok.eos_id);
            if tokens.len() > self.max_seq {
                bail!(
                    "embedding input has {} tokens including end token; limit is {}",
                    tokens.len(),
                    self.max_seq
                );
            }
            self.kv.clear();
            self.model.zero_recurrent(&mut self.kv)?;
            vectors.push(
                self.model
                    .forward_embedding(&tokens, dimensions, &mut self.kv)?,
            );
            total_tokens += tokens.len();
        }
        Ok((vectors, total_tokens))
    }

    fn doc_start(&self) -> u32 {
        self.tok
            .tokens
            .iter()
            .position(|t| t == "<|endoftext|>")
            .map(|i| i as u32)
            .unwrap_or(self.tok.bos_id)
    }

    /// Put `toks` in the KV cache, reusing the longest prefix already there, and
    /// leave the logits for the token after `toks`.
    fn feed_reuse(&mut self, toks: &[u32]) -> Result<()> {
        let reuse = !self.model.cfg.is_hybrid();
        let lcp = if reuse {
            self.sc_toks.iter().zip(toks).take_while(|(a, b)| a == b).count()
        } else {
            0
        };
        let keep = lcp.min(toks.len() - 1).min(self.kv.len);
        self.prompt_cache_tokens.clear();
        if keep == 0 {
            self.kv.clear();
            self.model.zero_recurrent(&mut self.kv)?;
        } else {
            self.kv.len = keep;
        }
        self.model.forward_greedy(&toks[keep..], &mut self.kv)?;
        self.sc_nll.truncate(lcp);
        self.sc_toks = toks.to_vec();
        Ok(())
    }

    /// Score how natural a text is to the model: per-token negative log-likelihood
    /// (nats) of every token given the text before it. The text is preceded by
    /// `<|endoftext|>` (or BOS), like a fresh document. Work for a prefix shared
    /// with the previous call is reused. Returns
    /// (text pieces with their NLL, total NLL, UTF-8 byte length).
    pub fn score(&mut self, text: &str) -> Result<(Vec<(String, f32)>, f64, usize)> {
        if text.is_empty() {
            bail!("score input must not be empty");
        }
        let mut toks = vec![self.doc_start()];
        toks.extend(self.tok.encode(text, false));
        if toks.len() > self.max_seq {
            bail!("text has {} tokens; limit is {}", toks.len() - 1, self.max_seq - 1);
        }
        let reuse = !self.model.cfg.is_hybrid();
        let lcp = if reuse {
            self.sc_toks.iter().zip(&toks).take_while(|(a, b)| a == b).count()
        } else {
            0
        };
        let known = lcp.min(self.sc_nll.len()).min(self.kv.len + 1);
        let mut nll: Vec<f32> = self.sc_nll[..known].to_vec();
        if nll.is_empty() {
            nll.push(0.0);
        }
        let p = nll.len(); // next position to score; needs logits after toks[p-1]
        if p < toks.len() {
            self.prompt_cache_tokens.clear();
            if p == 1 {
                self.kv.clear();
                self.model.zero_recurrent(&mut self.kv)?;
            } else {
                self.kv.len = p - 1;
            }
            self.model.forward_greedy(&[toks[p - 1]], &mut self.kv)?;
            for i in p..toks.len() {
                nll.push(self.model.current_nll(toks[i])?);
                self.model.forward_greedy(&[toks[i]], &mut self.kv)?;
            }
        }
        self.sc_toks = toks.clone();
        self.sc_nll = nll.clone();

        // Byte-level BPE can split one character over several tokens: group tokens
        // until they decode to whole characters, and sum their NLL.
        let mut out = Vec::new();
        let mut total = 0f64;
        let mut pending: Vec<u32> = Vec::new();
        let mut pending_nll = 0f32;
        for i in 1..toks.len() {
            total += nll[i] as f64;
            pending.push(toks[i]);
            pending_nll += nll[i];
            let piece = self.tok.decode(&pending);
            if !piece.ends_with('\u{FFFD}') || pending.len() >= 4 {
                out.push((piece, pending_nll));
                pending.clear();
                pending_nll = 0.0;
            }
        }
        if !pending.is_empty() {
            out.push((self.tok.decode(&pending), pending_nll));
        }
        Ok((out, total, text.len()))
    }

    /// Keyboard-style suggestions for what comes after `text`.
    /// With `heal`, the last (possibly half-typed) token is taken back and the
    /// suggestions must start with it. Each suggestion is completed to whole
    /// characters (and trailing vowel signs). Returns (typed part being completed,
    /// [(completion to append, probability)]).
    pub fn next_suggestions(
        &mut self,
        text: &str,
        k: usize,
        heal: bool,
    ) -> Result<(String, Vec<(String, f32)>)> {
        let mut ids = self.tok.encode(text, false);
        let mut partial = String::new();
        if heal && !ids.is_empty() {
            let mut cut = ids.len() - 1;
            loop {
                let pre = self.tok.decode(&ids[..cut]);
                if !pre.ends_with('\u{FFFD}') && text.starts_with(&pre) {
                    partial = text[pre.len()..].to_string();
                    ids.truncate(cut);
                    break;
                }
                if cut == 0 {
                    break;
                }
                cut -= 1;
            }
        }
        let mut toks = vec![self.doc_start()];
        toks.extend(ids);
        if toks.len() + 8 > self.max_seq {
            bail!("text too long");
        }
        self.feed_reuse(&toks)?;
        let plen = toks.len();
        let logits = self.model.current_logits()?;
        let max = logits.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
        let z: f64 = logits.iter().map(|x| ((x.1 - max) as f64).exp()).sum();
        let mut order: Vec<(u32, f32)> = logits;
        order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cands = Vec::new();
        for &(id, logit) in order.iter().take(3000) {
            if id == self.tok.eos_id || id == toks[0] {
                continue;
            }
            let s = self.tok.decode(&[id]);
            let core = s.trim_end_matches('\u{FFFD}');
            if core.is_empty() && !partial.is_empty() {
                continue;
            }
            if core.starts_with(&partial)
                || (s.ends_with('\u{FFFD}') && !core.is_empty() && partial.starts_with(core))
            {
                cands.push((id, ((logit - max) as f64).exp() / z));
                if cands.len() >= k * 3 {
                    break;
                }
            }
        }
        // Probabilities relative to the suggestions that fit what was typed.
        let fit: f64 = cands.iter().map(|c| c.1).sum::<f64>().max(1e-30);
        let cands: Vec<(u32, f64)> = cands.into_iter().map(|(i, p)| (i, p / fit)).collect();
        let is_mark = |c: char| ('\u{102B}'..='\u{103E}').contains(&c);
        let mut out: Vec<(String, f32)> = Vec::new();
        for (id, prob) in cands {
            self.kv.len = plen;
            let mut seq = vec![id];
            let mut next = self.model.forward_greedy(&[id], &mut self.kv)?;
            for _ in 0..4 {
                let cur = self.tok.decode(&seq);
                let nxt = self.tok.decode(&[next]);
                let need = cur.ends_with('\u{FFFD}')
                    || !cur.starts_with(&partial)
                    || nxt.chars().next().map_or(false, is_mark);
                if !need || next == self.tok.eos_id {
                    break;
                }
                seq.push(next);
                next = self.model.forward_greedy(&[next], &mut self.kv)?;
            }
            let full = self.tok.decode(&seq);
            if full.contains('\u{FFFD}') || !full.starts_with(&partial) {
                continue;
            }
            let comp = full[partial.len()..].to_string();
            if comp.trim().is_empty() || out.iter().any(|(c, _)| *c == comp) {
                continue;
            }
            out.push((comp, prob as f32));
            if out.len() >= k {
                break;
            }
        }
        self.kv.len = plen;
        Ok((partial, out))
    }

    /// Tara 2.0 was fine-tuned with its own persona system prompt (see the
    /// tara2.0 repo, code/tara_api.py DEFAULT_SYSTEM). Replace only the generic
    /// default with it; a user-supplied system prompt is kept as is.
    fn model_system(&self, system: &str) -> String {
        if self.model.cfg.architecture == "tara2" && system == GENERIC_SYSTEM {
            TARA2_SYSTEM.to_string()
        } else {
            system.to_string()
        }
    }

    pub fn model_mut(&mut self) -> &mut CudaModel {
        &mut self.model
    }

    /// Interactive / multi-turn session (CLI REPL + profile).
    /// Uses the engine's shared KV (reset first for a clean chat).
    pub fn session(&mut self, opts: SessionOptions) -> Session<'_> {
        let mut opts = opts;
        opts.system = self.model_system(&opts.system);
        opts.uses_thinking_template = self.backend_kind.uses_thinking_template();
        self.prompt_cache_tokens.clear();
        self.sc_toks.clear();
        self.sc_nll.clear();
        self.kv.clear();
        Session::with_kv(&mut self.model, &self.tok, &mut self.kv, opts)
    }

    /// Stateless OpenAI-style completion: full message list → one assistant reply.
    /// Resets KV each call (client is source of truth for history).
    pub fn chat_completion(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
    ) -> Result<TurnStats> {
        self.chat_completion_stream(messages, max_tokens, |_| {})
    }

    /// Same as [`Self::chat_completion`], invoking `on_token` for each decoded piece (SSE).
    /// Greedy (temperature 0) unless the caller uses
    /// [`Self::chat_completion_stream_sampled`].
    pub fn chat_completion_stream<F>(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        on_token: F,
    ) -> Result<TurnStats>
    where
        F: FnMut(&str),
    {
        let defaults = SessionOptions::default();
        self.chat_completion_stream_with(
            messages,
            max_tokens,
            defaults.temperature,
            defaults.top_p,
            defaults.top_k,
            defaults.repetition_penalty,
            defaults.seed,
            on_token,
        )
    }

    /// Stateless sampled completion for CLI/server clients that request quality
    /// decoding instead of the greedy benchmark path.
    pub fn chat_completion_stream_sampled<F>(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        repetition_penalty: f32,
        seed: u64,
        on_token: F,
    ) -> Result<TurnStats>
    where
        F: FnMut(&str),
    {
        self.chat_completion_stream_with(
            messages,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            seed,
            on_token,
        )
    }

    fn chat_completion_stream_with<F>(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        repetition_penalty: f32,
        seed: u64,
        on_token: F,
    ) -> Result<TurnStats>
    where
        F: FnMut(&str),
    {
        self.sc_toks.clear();
        self.sc_nll.clear();
        if messages.is_empty() {
            anyhow::bail!("messages must not be empty");
        }
        let max_new = max_tokens.unwrap_or(self.max_new).max(1);
        // Server defaults to non-thinking (Qwen3.5 small default).
        let enable_thinking = false;
        let uses_thinking_template = self.backend_kind.uses_thinking_template();
        let system = self.model_system(&self.default_system);
        let prompt = format_chatml_for_model(
            messages,
            Some(&system),
            uses_thinking_template,
            enable_thinking,
        );
        let opts = SessionOptions {
            max_new,
            system,
            print_stream: false,
            print_stats: false,
            enable_thinking,
            uses_thinking_template,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            seed,
        };
        // Hybrid/linear-attention models carry recurrent SSM/conv state that
        // cannot be rewound by changing KV length alone. Preserve the original
        // full-reset behavior until prefix-state snapshots are supported.
        // The environment switch provides a correctness/performance A/B escape
        // hatch without changing the OpenAI request contract.
        let prefix_cache_enabled =
            std::env::var_os("TARAFER_PREFIX_CACHE_OFF").is_none();
        if self.model.cfg.is_hybrid() || !prefix_cache_enabled {
            self.prompt_cache_tokens.clear();
        self.sc_toks.clear();
        self.sc_nll.clear();
            self.kv.clear();
            let mut session = Session::with_kv(&mut self.model, &self.tok, &mut self.kv, opts);
            return session.complete_prompt_stream(&prompt, on_token);
        }

        let tokenize_started = Instant::now();
        let prompt_tokens = self.tok.encode(&prompt, false);
        let tokenize_ms = tokenize_started.elapsed().as_secs_f64() * 1000.0;
        if prompt_tokens.is_empty() {
            anyhow::bail!("tokenizer produced 0 tokens for prompt");
        }
        let cached_prompt_tokens =
            reusable_prefix_len(&self.prompt_cache_tokens, &prompt_tokens).min(self.kv.len);
        self.kv.len = cached_prompt_tokens;

        let result = {
            let mut session = Session::with_kv(&mut self.model, &self.tok, &mut self.kv, opts);
            session.complete_token_ids_stream_reusing(
                &prompt_tokens,
                cached_prompt_tokens,
                tokenize_ms,
                on_token,
            )
        };
        match result {
            Ok(stats) => {
                self.prompt_cache_tokens = prompt_tokens;
                Ok(stats)
            }
            Err(error) => {
                self.prompt_cache_tokens.clear();
        self.sc_toks.clear();
        self.sc_nll.clear();
                self.kv.clear();
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::reusable_prefix_len;

    #[test]
    fn exact_prompt_reuses_everything_except_final_token() {
        assert_eq!(reusable_prefix_len(&[1, 2, 3, 4], &[1, 2, 3, 4]), 3);
    }

    #[test]
    fn changed_prompt_reuses_only_exact_leading_tokens() {
        assert_eq!(
            reusable_prefix_len(&[10, 20, 30, 40], &[10, 20, 99, 40]),
            2
        );
    }

    #[test]
    fn unrelated_or_empty_prompts_do_not_reuse_state() {
        assert_eq!(reusable_prefix_len(&[1, 2], &[9, 2]), 0);
        assert_eq!(reusable_prefix_len(&[1, 2], &[]), 0);
    }
}
