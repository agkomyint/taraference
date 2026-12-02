//! Multi-turn chat session (GPU).

use crate::cuda::{CudaKv, CudaModel};
use crate::sampler::{sample_logits, SamplingOptions};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::io::{self, Write};
use std::time::Instant;

/// Why generation stopped this turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Eos,
    MaxNew,
    Empty,
}

/// Timing / token counts from one generation.
#[derive(Debug, Clone)]
pub struct TurnStats {
    pub reply: String,
    /// Full logical prompt size reported to API clients.
    pub prompt_tokens: usize,
    /// Prompt tokens whose KV state was reused from an earlier request.
    pub cached_prompt_tokens: usize,
    /// Prompt tokens actually evaluated by the model for this request.
    pub prefilled_prompt_tokens: usize,
    pub gen_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    /// Time from start until first assistant token is ready (tokenize + prefill).
    pub ttft_ms: f64,
    pub tokenize_ms: f64,
    pub ctx_before: usize,
    pub ctx_len: usize,
    pub max_seq: usize,
    pub max_new: usize,
    pub wall_ms: f64,
    pub stop: StopReason,
    pub hit_max_new: bool,
    pub first: bool,
}

/// Session behaviour (CLI streams tokens; server stays quiet).
#[derive(Debug, Clone)]
pub struct SessionOptions {
    pub max_new: usize,
    pub system: String,
    /// Print tokens to stdout as they are generated.
    pub print_stream: bool,
    /// Print the `[n tok | …]` line after a turn.
    pub print_stats: bool,
    /// Qwen3 / Qwen3.5 thinking mode. When true, the generation prompt opens
    /// an unclosed `<think>` block so the model writes chain-of-thought.
    /// When false (default, matches Qwen3.5-0.8B/2B/4B/9B), an empty
    /// `<think></think>` pair is prefilled so the model answers directly.
    pub enable_thinking: bool,
    /// Model-family capability set by [`InferenceEngine`](crate::InferenceEngine).
    pub uses_thinking_template: bool,
    /// Zero means greedy GPU argmax. Positive values enable host quality sampling.
    pub temperature: f32,
    /// Nucleus probability used when sampling.
    pub top_p: f32,
    /// Preselect this many highest-logit candidates before nucleus sampling.
    pub top_k: usize,
    /// Hugging Face-style penalty applied once to tokens already in the context.
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            max_new: 512,
            system: "You are a helpful assistant.".into(),
            print_stream: true,
            print_stats: true,
            enable_thinking: false,
            uses_thinking_template: false,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 256,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

impl SessionOptions {
    pub fn quiet(max_new: usize) -> Self {
        Self {
            max_new,
            print_stream: false,
            print_stats: false,
            ..Self::default()
        }
    }

    pub fn interactive(max_new: usize) -> Self {
        Self {
            max_new,
            print_stream: true,
            print_stats: true,
            ..Self::default()
        }
    }
}

/// Generation session over a borrowed model + KV.
pub struct Session<'a> {
    model: &'a mut CudaModel,
    tok: &'a Tokenizer,
    cache: &'a mut CudaKv,
    pub max_new: usize,
    system: String,
    print_stream: bool,
    print_stats: bool,
    enable_thinking: bool,
    uses_thinking_template: bool,
    sampling: SamplingOptions,
    rng_state: u64,
    primed: bool,
    /// Tokens whose KV entries are committed. Used as the draft source for
    /// prompt-lookup decoding; it never changes model acceptance semantics.
    history: Vec<u32>,
}

impl<'a> Session<'a> {
    /// Bind to an existing KV arena (engine owns allocation).
    pub fn with_kv(
        model: &'a mut CudaModel,
        tok: &'a Tokenizer,
        cache: &'a mut CudaKv,
        opts: SessionOptions,
    ) -> Self {
        let primed = cache.len > 0;
        Self {
            model,
            tok,
            cache,
            max_new: opts.max_new,
            system: opts.system,
            print_stream: opts.print_stream,
            print_stats: opts.print_stats,
            enable_thinking: opts.enable_thinking,
            uses_thinking_template: opts.uses_thinking_template,
            sampling: SamplingOptions {
                temperature: opts.temperature,
                top_p: opts.top_p,
                top_k: opts.top_k,
                repetition_penalty: opts.repetition_penalty,
            },
            rng_state: opts.seed.max(1),
            primed,
            history: Vec::new(),
        }
    }

    pub fn max_seq(&self) -> usize {
        self.cache.max_seq
    }

    pub fn ctx_len(&self) -> usize {
        self.cache.len
    }

    pub fn reset(&mut self) {
        self.cache.clear();
        self.history.clear();
        self.primed = false;
        // Hybrid (Qwen3.5) keeps GDN/conv state in the KV arena; wipe it too.
        let _ = self.model.zero_recurrent(self.cache);
    }

    /// Find a continuation that followed the longest recent token suffix at an
    /// earlier position. The model still verifies every proposed token.
    ///
    /// `min_ngram`: only accept matches of this suffix length or longer.
    /// High values (4–5) = rare but high accept rate (copy/repeat).
    /// Low values (2) = more attempts, often wrong on open chat.
    fn prompt_lookup_draft(&self, current: u32, limit: usize, min_ngram: usize) -> Vec<u32> {
        const MAX_NGRAM: usize = 8;
        const MAX_DRAFT: usize = 8;
        let min_ngram = min_ngram.max(2);
        if limit < 2 || self.history.len() < 4 {
            return Vec::new();
        }
        let mut context = Vec::with_capacity(self.history.len() + 1);
        context.extend_from_slice(&self.history);
        context.push(current);
        let n_lo = min_ngram;
        let n_hi = MAX_NGRAM.min(context.len());
        if n_lo > n_hi {
            return Vec::new();
        }
        for n in (n_lo..=n_hi).rev() {
            let suffix_start = context.len() - n;
            let suffix = &context[suffix_start..];
            if self.history.len() <= n {
                continue;
            }
            for pos in (0..=self.history.len() - n).rev() {
                if &self.history[pos..pos + n] != suffix || pos + n >= self.history.len() {
                    continue;
                }
                let end = (pos + n + MAX_DRAFT.min(limit)).min(self.history.len());
                let mut draft = Vec::new();
                for &id in &self.history[pos + n..end] {
                    let piece = self.tok.decode(&[id]);
                    if id == self.tok.eos_id || piece.starts_with("<|") {
                        break;
                    }
                    draft.push(id);
                }
                // Prefer at least 3 draft tokens when min_ngram is high (worth verify cost).
                let min_draft = if min_ngram >= 4 { 3 } else { 2 };
                if draft.len() >= min_draft {
                    return draft;
                }
            }
        }
        Vec::new()
    }

    /// 0 = off, 1 = aggressive PLD, 2 = smart PLD (strong ngrams only).
    /// Default off for everyday chat — PLD still hurts open generation even with
    /// min_ngram=4 (hybrid re-run on reject). Opt in via env.
    fn pld_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            if std::env::var_os("TARAFER_PLD_OFF").is_some() {
                return 0;
            }
            if std::env::var_os("TARAFER_PLD").is_some()
                || std::env::var_os("TARAFER_Q35_SPEC").is_some()
            {
                // TARAFER_PLD_SMART=1 → only strong matches (safer with hybrid).
                if std::env::var_os("TARAFER_PLD_SMART").is_some() {
                    return 2;
                }
                return 1; // aggressive
            }
            0
        })
    }

    fn pld_min_ngram() -> usize {
        match Self::pld_mode() {
            1 => 2,
            2 => 4,
            _ => 99,
        }
    }

    /// Streaming text for the reply so far, minus what was already emitted.
    /// Byte-level BPE (e.g. Tara 2.0 Burmese) splits one character across
    /// tokens; decoding token by token prints U+FFFD. Decode the whole reply and
    /// hold back a trailing incomplete character until the next token.
    /// At the end (`finish`) a still-incomplete tail (reply cut by max_new) is dropped.
    fn stream_delta(&self, reply_ids: &[u32], emitted: &mut usize, finish: bool) -> String {
        let full = self.tok.decode(reply_ids);
        let mut end = full.len();
        let max_held = if finish { usize::MAX } else { 3 };
        let mut held = 0;
        while held < max_held && full[..end].ends_with('\u{FFFD}') {
            end -= '\u{FFFD}'.len_utf8();
            held += 1;
        }
        if end <= *emitted || !full.is_char_boundary(*emitted) {
            return String::new();
        }
        let out = full[*emitted..end].to_string();
        *emitted = end;
        out
    }

    fn build_user_prompt(&self, user: &str, first: bool) -> String {
        if std::env::var_os("TARAFER_TARA141_SFT").is_some() {
            return format!(
                "<|system|>{}<|/system|>\n<|user|>{user}<|/user|>\n<|assistant|>",
                self.system
            );
        }
        let mut s = String::new();
        if first {
            s.push_str("<|im_start|>system\n");
            s.push_str(&self.system);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>user\n");
        s.push_str(user);
        s.push_str("<|im_end|>\n");
        if self.uses_thinking_template {
            s.push_str(crate::chat::assistant_generation_prompt(
                self.enable_thinking,
            ));
        } else {
            s.push_str(crate::chat::CHATML_ASSISTANT_PROMPT);
        }
        s
    }

    /// Incremental multi-turn user message (CLI chat).
    pub fn turn(&mut self, user: &str) -> Result<TurnStats> {
        // Tara 1.4.1 SFT is a one-shot Alpaca-style model, not ChatML multi-turn.
        if std::env::var_os("TARAFER_TARA141_SFT").is_some() {
            self.reset();
        }
        let first = !self.primed;
        let prompt = self.build_user_prompt(user, first);
        self.primed = true;
        self.generate_with(&prompt, first, |_| {})
    }

    /// One-shot: full ChatML (or other) prompt → assistant continuation.
    /// Clears the KV cache first (stateless request).
    pub fn complete_prompt(&mut self, prompt: &str) -> Result<TurnStats> {
        self.complete_prompt_stream(prompt, |_| {})
    }

    /// Like [`Self::complete_prompt`], calling `on_token` for each decoded piece.
    pub fn complete_prompt_stream<F>(&mut self, prompt: &str, on_token: F) -> Result<TurnStats>
    where
        F: FnMut(&str),
    {
        self.reset();
        self.primed = true;
        self.generate_with(prompt, true, on_token)
    }

    /// Stateless completion over an already-tokenized prompt while preserving
    /// an exact prefix already committed in the bound KV arena.
    pub(crate) fn complete_token_ids_stream_reusing<F>(
        &mut self,
        ids: &[u32],
        cached_prompt_tokens: usize,
        tokenize_ms: f64,
        on_token: F,
    ) -> Result<TurnStats>
    where
        F: FnMut(&str),
    {
        if ids.is_empty() {
            anyhow::bail!("tokenizer produced 0 tokens for prompt");
        }
        if cached_prompt_tokens >= ids.len() {
            anyhow::bail!("cached prefix must leave at least one prompt token to evaluate");
        }
        if self.cache.len != cached_prompt_tokens {
            anyhow::bail!(
                "KV prefix length {} does not match cached token count {cached_prompt_tokens}",
                self.cache.len
            );
        }
        self.primed = true;
        self.history.clear();
        self.generate_token_ids(
            ids,
            cached_prompt_tokens,
            tokenize_ms,
            true,
            on_token,
        )
    }

    fn generate_with<F>(&mut self, prompt: &str, first: bool, on_token: F) -> Result<TurnStats>
    where
        F: FnMut(&str),
    {
        let t_tok = Instant::now();
        let ids = self.tok.encode(prompt, false);
        let tokenize_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
        if ids.is_empty() {
            anyhow::bail!("tokenizer produced 0 tokens for prompt");
        }
        self.generate_token_ids(&ids, 0, tokenize_ms, first, on_token)
    }

    fn generate_token_ids<F>(
        &mut self,
        ids: &[u32],
        cached_prompt_tokens: usize,
        tokenize_ms: f64,
        first: bool,
        mut on_token: F,
    ) -> Result<TurnStats>
    where
        F: FnMut(&str),
    {
        let wall = Instant::now();
        let ctx_before = self.cache.len;
        let prompt_tokens = ids.len();
        let prefilled_prompt_tokens = prompt_tokens.saturating_sub(cached_prompt_tokens);
        if prefilled_prompt_tokens == 0 {
            anyhow::bail!("completion requires at least one uncached prompt token");
        }

        let t0 = Instant::now();
        let greedy = self
            .model
            .forward_greedy(&ids[cached_prompt_tokens..], self.cache)?;
        self.history.extend_from_slice(&ids);
        let mut next = self.choose_next(greedy)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = tokenize_ms + wall.elapsed().as_secs_f64() * 1000.0;

        let mut reply_ids = Vec::new();
        let mut reply = String::new();
        if self.print_stream {
            print!("assistant: ");
            let _ = io::stdout().flush();
        }

        let mut stop = StopReason::MaxNew;
        let mut emitted = 0usize;
        let t1 = Instant::now();
        let mut step = 0usize;
        let mut pld_proposed = 0usize;
        let mut pld_accepted = 0usize;
        let mut pld_passes = 0usize;
        while step < self.max_new {
            let piece = self.tok.decode(&[next]);
            // Speed benches for under-trained Sprint models: TARAFER_IGNORE_EOS=1
            // forces max_new generation (do not use for quality claims).
            let ignore_eos = std::env::var_os("TARAFER_IGNORE_EOS").is_some();
            if !ignore_eos
                && (next == self.tok.eos_id
                    || piece == "<|im_end|>"
                    || piece == "<|endoftext|>"
                    || piece == "<|/assistant|>"
                    || piece == "<|assistant|>"
                    || piece == "<|im_start|>")
            {
                stop = if step == 0 && reply_ids.is_empty() {
                    StopReason::Empty
                } else {
                    StopReason::Eos
                };
                break;
            }
            reply_ids.push(next);
            let out = self.stream_delta(&reply_ids, &mut emitted, false);
            reply.push_str(&out);
            if self.print_stream {
                print!("{out}");
                let _ = io::stdout().flush();
            }
            if !out.is_empty() {
                on_token(&out);
            }
            step += 1;
            if step >= self.max_new {
                stop = StopReason::MaxNew;
                break;
            }

            // Speculative decode (PLD):
            // - TARAFER_PLD / TARAFER_Q35_SPEC → aggressive (min ngram 2)
            // - TARAFER_Q35_FAST alone → smart (min ngram 4; skip if no strong match)
            // - TARAFER_PLD_OFF → force off even with q35fast
            let draft = if Self::pld_mode() != 0 {
                self.prompt_lookup_draft(next, self.max_new - step, Self::pld_min_ngram())
            } else {
                Vec::new()
            };
            if draft.is_empty() {
                let greedy = self.model.forward_greedy(&[next], self.cache)?;
                self.history.push(reply_ids[reply_ids.len() - 1]);
                next = self.choose_next(greedy)?;
                continue;
            }

            let old_len = self.cache.len;
            let hybrid = self.model.cfg.is_hybrid();
            // GDN is recurrent: multi-token verify advances past rejected drafts.
            // Snapshot so partial reject can restore + re-apply only the prefix.
            // Full accept keeps the multi-token DP4A path (real speedup when
            // drafts match — e.g. copy/repeat prompts ~70+ t/s on 4B).
            let recurrent_snap = if hybrid {
                Some(self.model.snapshot_recurrent(self.cache)?)
            } else {
                None
            };
            let current = next;
            let mut verify = Vec::with_capacity(draft.len() + 1);
            verify.push(current);
            verify.extend_from_slice(&draft);
            let predictions = self.model.forward_greedy_all(&verify, self.cache)?;
            pld_passes += 1;
            pld_proposed += draft.len();
            let mut accepted = 0usize;
            while accepted < draft.len() && predictions[accepted] == draft[accepted] {
                accepted += 1;
            }
            pld_accepted += accepted;

            if hybrid && accepted < draft.len() {
                if let Some((ref ssm, ref conv)) = recurrent_snap {
                    self.model.restore_recurrent(self.cache, ssm, conv)?;
                }
                self.cache.len = old_len;
                let mut committed = Vec::with_capacity(1 + accepted);
                committed.push(current);
                committed.extend_from_slice(&draft[..accepted]);
                let preds2 = self.model.forward_greedy_all(&committed, self.cache)?;
                next = preds2[accepted];
            } else {
                self.cache.len = old_len + 1 + accepted;
                next = predictions[accepted];
            }

            self.history.push(current);
            self.history.extend_from_slice(&draft[..accepted]);

            for &id in &draft[..accepted] {
                if step >= self.max_new {
                    break;
                }
                reply_ids.push(id);
                let out = self.stream_delta(&reply_ids, &mut emitted, false);
                reply.push_str(&out);
                if self.print_stream {
                    print!("{out}");
                    let _ = io::stdout().flush();
                }
                if !out.is_empty() {
                    on_token(&out);
                }
                step += 1;
            }
            if step >= self.max_new {
                stop = StopReason::MaxNew;
                break;
            }
        }

        // Flush any bytes held back by stream_delta (incomplete UTF-8 at the end).
        let out = self.stream_delta(&reply_ids, &mut emitted, true);
        if !out.is_empty() {
            reply.push_str(&out);
            if self.print_stream {
                print!("{out}");
                let _ = io::stdout().flush();
            }
            on_token(&out);
        }

        // Decode throughput covers accepted/generated tokens only. The ChatML
        // end marker below is a post-generation KV maintenance pass and must
        // not be charged to decode_ms when its tokens are not counted in `n`.
        let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // Keep multi-turn KV consistent with ChatML (append end marker).
        let end = self.tok.encode("<|im_end|>\n", false);
        if !end.is_empty() && self.cache.len + end.len() < self.cache.max_seq {
            let _ = self.model.forward_greedy(&end, self.cache);
            self.history.extend_from_slice(&end);
        }

        let n = reply_ids.len();
        let gen_s = decode_ms / 1000.0;
        let decode_tps = if n > 0 {
            n as f64 / gen_s.max(1e-6)
        } else {
            0.0
        };
        let prefill_tps = if prefilled_prompt_tokens > 0 {
            prefilled_prompt_tokens as f64 / (prefill_ms / 1000.0).max(1e-6)
        } else {
            0.0
        };
        let hit_max_new = stop == StopReason::MaxNew && n > 0;
        if n == 0 {
            stop = StopReason::Empty;
        }

        if self.print_stream {
            println!();
        }
        if self.print_stats {
            if pld_passes != 0 {
                eprintln!(
                    "PLD | passes={pld_passes} proposed={pld_proposed} accepted={pld_accepted} rate={:.0}%",
                    100.0 * pld_accepted as f64 / pld_proposed.max(1) as f64
                );
            }
            eprintln!(
                "[{n} tok | prefill {prefill_ms:.0} ms | decode {decode_tps:.1} tok/s | ctx {} | stop={stop:?}]",
                self.cache.len
            );
        }

        Ok(TurnStats {
            reply,
            prompt_tokens,
            cached_prompt_tokens,
            prefilled_prompt_tokens,
            gen_tokens: n,
            prefill_ms,
            decode_ms,
            decode_tps,
            prefill_tps,
            ttft_ms,
            tokenize_ms,
            ctx_before,
            ctx_len: self.cache.len,
            max_seq: self.cache.max_seq,
            max_new: self.max_new,
            wall_ms: tokenize_ms + wall.elapsed().as_secs_f64() * 1000.0,
            stop,
            hit_max_new,
            first,
        })
    }

    pub fn run_repl(&mut self) -> Result<()> {
        println!("ready — type a message (/quit /reset)");
        let stdin = io::stdin();
        loop {
            print!("\nuser: ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            if stdin.read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if line == "/quit" || line == "/exit" {
                break;
            }
            if line == "/reset" {
                self.reset();
                println!("(reset)");
                continue;
            }
            if let Err(e) = self.turn(line) {
                eprintln!("error: {e:#}");
            }
        }
        Ok(())
    }
}

impl Session<'_> {
    fn choose_next(&mut self, greedy: u32) -> Result<u32> {
        if self.sampling.temperature <= 0.0 {
            return Ok(greedy);
        }
        let logits = self.model.current_logits()?;
        Ok(sample_logits(
            logits,
            &self.history,
            self.sampling,
            &mut self.rng_state,
        ))
    }
}
