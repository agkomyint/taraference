//! OpenAI-compatible HTTP server (`--serve`).

mod openai;

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use openai::{
    ChatChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessageIn,
    ChunkChoice, Delta, EmbeddingInput, EmbeddingObject, EmbeddingRequest, EmbeddingResponse,
    EmbeddingUsage, ErrorBody, ErrorResponse, ModelObject, ModelsResponse, PromptTokensDetails,
    Usage,
};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use taraference_core::{ChatMessage, ChatRole, InferenceEngine, StopReason};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::{error, info, warn};
use uuid::Uuid;

/// Shared GPU engine (serialized — single CUDA context).
#[derive(Clone)]
struct AppState {
    engine: Arc<Mutex<InferenceEngine>>,
}

pub async fn run(engine: InferenceEngine, port: u16) -> Result<()> {
    let model_id = engine.model_id.clone();
    let max_seq = engine.max_seq;
    let max_new = engine.max_new;
    let decode = engine.decode().name();
    let weight_gib = engine.weight_gib;
    let prefix_cache =
        !engine.cfg().is_hybrid() && std::env::var_os("TARAFER_PREFIX_CACHE_OFF").is_none();

    let state = AppState {
        engine: Arc::new(Mutex::new(engine)),
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/score", post(score))
        .route("/v1/next", post(next_words))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    info!(
        %addr,
        model = %model_id,
        decode,
        max_seq,
        max_new,
        weight_gib = format!("{weight_gib:.2}"),
        prefix_cache,
        "OpenAI-compatible server ready"
    );
    warn!(
        %addr,
        "authentication is disabled; do not expose this server directly to an untrusted network"
    );
    info!("  GET  /health");
    info!("  GET  /v1/models");
    info!("  POST /v1/embeddings");
    info!("  POST /v1/chat/completions  (stream=true|false)");
    info!(
        "  curl example:  curl http://127.0.0.1:{port}/v1/chat/completions -H \"Content-Type: application/json\" -d '{{\"model\":\"{model_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"stream\":true}}'"
    );

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    info!(%addr, "listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server")?;
    info!("server stopped");
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("Ctrl-C received, shutting down…");
}

async fn health() -> impl IntoResponse {
    tracing::debug!("GET /health");
    Json(serde_json::json!({ "status": "ok" }))
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let (id, created) = {
        let eng = state.engine.lock().expect("engine lock");
        (eng.model_id.clone(), now_secs())
    };
    info!(model = %id, "GET /v1/models");
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelObject {
            id,
            object: "model",
            created,
            owned_by: "taraference".into(),
        }],
    })
}

/// POST /v1/score {"input": ["text", ...]} -> per-text naturalness under the model.
/// bits_per_byte = total NLL / ln 2 / UTF-8 bytes (lower = more natural).
async fn score(State(state): State<AppState>, Json(req): Json<serde_json::Value>) -> Response {
    let inputs: Vec<String> = match &req["input"] {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    };
    if inputs.is_empty() {
        return api_err(StatusCode::BAD_REQUEST, "input must be a string or array of strings");
    }
    info!(n = inputs.len(), "POST /v1/score");
    let result = tokio::task::spawn_blocking(move || {
        let mut eng = state.engine.lock().expect("engine lock");
        // Score in sorted order so texts sharing a beginning reuse work, then restore order.
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_by(|&a, &b| inputs[a].cmp(&inputs[b]));
        let mut data = vec![serde_json::Value::Null; inputs.len()];
        for index in order {
            let text = &inputs[index];
            let n_tok = eng.tokenizer().encode(text, false).len();
            let t0 = std::time::Instant::now();
            let (pieces, total, bytes) = eng.score(text)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            data[index] = serde_json::json!({
                "index": index,
                "pieces_count": pieces.len(),
                "bytes": bytes,
                "nll": total,
                "bits_per_byte": total / std::f64::consts::LN_2 / bytes.max(1) as f64,
                "tokens": n_tok,
                "ms": ms,
                "pieces": pieces.iter().map(|(t, n)| serde_json::json!([t, n])).collect::<Vec<_>>(),
            });
        }
        Ok::<_, anyhow::Error>(data)
    })
    .await;
    match result {
        Ok(Ok(data)) => Json(serde_json::json!({ "object": "list", "data": data })).into_response(),
        Ok(Err(e)) => api_err(StatusCode::BAD_REQUEST, &format!("{e:#}")),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, &format!("score task join: {e}")),
    }
}

/// POST /v1/next {"text": "...", "k": 5, "heal": true} -> keyboard suggestions.
async fn next_words(State(state): State<AppState>, Json(req): Json<serde_json::Value>) -> Response {
    let text = req["text"].as_str().unwrap_or("").to_string();
    let k = req["k"].as_u64().unwrap_or(5).clamp(1, 20) as usize;
    let heal = req["heal"].as_bool().unwrap_or(true);
    let result = tokio::task::spawn_blocking(move || {
        let mut eng = state.engine.lock().expect("engine lock");
        eng.next_suggestions(&text, k, heal)
    })
    .await;
    match result {
        Ok(Ok((partial, sugg))) => Json(serde_json::json!({
            "partial": partial,
            "suggestions": sugg.iter().map(|(c, p)| serde_json::json!({"completion": c, "prob": p})).collect::<Vec<_>>(),
        }))
        .into_response(),
        Ok(Err(e)) => api_err(StatusCode::BAD_REQUEST, &format!("{e:#}")),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, &format!("next task join: {e}")),
    }
}

async fn embeddings(State(state): State<AppState>, Json(req): Json<EmbeddingRequest>) -> Response {
    if req.encoding_format.as_deref().unwrap_or("float") != "float" {
        return api_err(
            StatusCode::BAD_REQUEST,
            "only encoding_format=\"float\" is supported",
        );
    }
    let inputs = match req.input {
        EmbeddingInput::One(input) => vec![input],
        EmbeddingInput::Many(inputs) => inputs,
    };
    if inputs.is_empty() {
        return api_err(StatusCode::BAD_REQUEST, "input must not be empty");
    }

    let result = tokio::task::spawn_blocking(move || {
        let mut eng = state.engine.lock().expect("engine lock");
        let model = eng.model_id.clone();
        let (vectors, total_tokens) = eng.embeddings(&inputs, req.dimensions)?;
        Ok::<_, anyhow::Error>((model, vectors, total_tokens))
    })
    .await;

    let (model, vectors, total_tokens) = match result {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => return api_err(StatusCode::BAD_REQUEST, &format!("{e:#}")),
        Err(e) => {
            return api_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("embedding task join: {e}"),
            )
        }
    };
    let total_tokens = u32::try_from(total_tokens).unwrap_or(u32::MAX);
    Json(EmbeddingResponse {
        object: "list",
        data: vectors
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| EmbeddingObject {
                object: "embedding",
                embedding,
                index,
            })
            .collect(),
        model,
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    })
    .into_response()
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let t_req = Instant::now();
    let n_msgs = req.messages.len();
    let last_user = last_user_preview(&req.messages);
    let max_tokens = req.max_tokens.or(req.max_completion_tokens);
    let stream = req.stream.unwrap_or(false);
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(1.0);
    let top_k = req.top_k.unwrap_or(256);
    let repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
    let seed = req.seed.unwrap_or(42);
    // One process = one GGUF; request `model` is ignored (always the loaded weights).
    let served_id = {
        let eng = state.engine.lock().expect("engine lock");
        eng.model_id.clone()
    };

    info!(
        stream,
        n_msgs,
        max_tokens = ?max_tokens,
        model = %served_id,
        last_user = %last_user,
        "POST /v1/chat/completions"
    );

    if req.messages.is_empty() {
        warn!("reject: empty messages");
        return api_err(StatusCode::BAD_REQUEST, "messages must not be empty");
    }

    let messages = match map_messages(&req.messages) {
        Ok(m) => m,
        Err(e) => {
            warn!(error = %e, "reject: bad messages");
            return api_err(StatusCode::BAD_REQUEST, &e);
        }
    };

    if stream {
        return stream_chat(
            state,
            messages,
            max_tokens,
            served_id,
            t_req,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            seed,
        )
        .into_response();
    }

    // Non-streaming: GPU work off the async worker.
    let result = tokio::task::spawn_blocking(move || {
        let wait = Instant::now();
        let mut eng = state.engine.lock().expect("engine lock");
        let lock_ms = wait.elapsed().as_secs_f64() * 1000.0;
        if lock_ms > 5.0 {
            info!(lock_ms = format!("{lock_ms:.0}"), "waited for GPU lock");
        }
        let model_id = eng.model_id.clone();
        let gen = Instant::now();
        let stats = eng.chat_completion_stream_sampled(
            &messages,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            seed,
            |_| {},
        )?;
        let gen_ms = gen.elapsed().as_secs_f64() * 1000.0;
        Ok::<_, anyhow::Error>((model_id, stats, gen_ms, lock_ms))
    })
    .await;

    let (model_id, stats, gen_ms, lock_ms) = match result {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            error!(error = %format!("{e:#}"), "completion failed");
            return api_err(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e:#}"));
        }
        Err(e) => {
            error!(error = %e, "join error");
            return api_err(StatusCode::INTERNAL_SERVER_ERROR, &format!("join: {e}"));
        }
    };

    let finish = match stats.stop {
        StopReason::Eos | StopReason::Empty => "stop",
        StopReason::MaxNew => "length",
    };
    let wall_ms = t_req.elapsed().as_secs_f64() * 1000.0;
    let reply_preview = truncate(&stats.reply, 80);

    info!(
        model = %model_id,
        stream = false,
        finish,
        prompt_tok = stats.prompt_tokens,
        cached_prompt_tok = stats.cached_prompt_tokens,
        prefilled_prompt_tok = stats.prefilled_prompt_tokens,
        gen_tok = stats.gen_tokens,
        prefill_ms = format!("{:.0}", stats.prefill_ms),
        decode_tps = format!("{:.1}", stats.decode_tps),
        gen_ms = format!("{gen_ms:.0}"),
        lock_ms = format!("{lock_ms:.0}"),
        wall_ms = format!("{wall_ms:.0}"),
        reply = %reply_preview,
        "completion ok"
    );

    let resp = ChatCompletionResponse {
        id: format!("chatcmpl-{}", Uuid::new_v4()),
        object: "chat.completion",
        created: now_secs(),
        model: model_id,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessageIn {
                role: "assistant".into(),
                content: stats.reply,
            },
            finish_reason: Some(finish.into()),
        }],
        usage: Usage {
            prompt_tokens: stats.prompt_tokens as u32,
            completion_tokens: stats.gen_tokens as u32,
            total_tokens: (stats.prompt_tokens + stats.gen_tokens) as u32,
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: stats.cached_prompt_tokens as u32,
            }),
        },
    };

    (StatusCode::OK, Json(resp)).into_response()
}

/// OpenAI SSE stream: `data: {json}\n\n` … `data: [DONE]\n\n`
fn stream_chat(
    state: AppState,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    model_id: String,
    t_req: Instant,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    seed: u64,
) -> Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    let id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = now_secs();
    let id_log = id.clone();

    tokio::task::spawn_blocking(move || {
        let send = |payload: String| {
            // Drop send errors if client disconnected.
            let _ = tx.blocking_send(payload);
        };

        let wait = Instant::now();
        let mut eng = match state.engine.lock() {
            Ok(g) => g,
            Err(e) => {
                error!(error = %e, "engine lock poisoned");
                send(format!(
                    "{{\"error\":{{\"message\":\"lock: {e}\",\"type\":\"server_error\"}}}}"
                ));
                return;
            }
        };
        let lock_ms = wait.elapsed().as_secs_f64() * 1000.0;
        if lock_ms > 5.0 {
            info!(
                id = %id_log,
                lock_ms = format!("{lock_ms:.0}"),
                "waited for GPU lock"
            );
        }

        info!(
            id = %id_log,
            model = %model_id,
            stream = true,
            "generation start"
        );

        // First chunk: role
        let first = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_id.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant".into()),
                    content: Some(String::new()),
                },
                finish_reason: None,
            }],
        };
        if let Ok(s) = serde_json::to_string(&first) {
            send(s);
        }

        let gen = Instant::now();
        let mut streamed_chars = 0usize;
        let result = eng.chat_completion_stream_sampled(
            &messages,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            seed,
            |piece| {
                streamed_chars += piece.len();
                let chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model_id.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta {
                            role: None,
                            content: Some(piece.to_string()),
                        },
                        finish_reason: None,
                    }],
                };
                if let Ok(s) = serde_json::to_string(&chunk) {
                    send(s);
                }
            },
        );

        match result {
            Ok(stats) => {
                let finish = match stats.stop {
                    StopReason::Eos | StopReason::Empty => "stop",
                    StopReason::MaxNew => "length",
                };
                let gen_ms = gen.elapsed().as_secs_f64() * 1000.0;
                let wall_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                let reply_preview = truncate(&stats.reply, 80);
                info!(
                    id = %id_log,
                    model = %model_id,
                    stream = true,
                    finish,
                    prompt_tok = stats.prompt_tokens,
                    cached_prompt_tok = stats.cached_prompt_tokens,
                    prefilled_prompt_tok = stats.prefilled_prompt_tokens,
                    gen_tok = stats.gen_tokens,
                    prefill_ms = format!("{:.0}", stats.prefill_ms),
                    decode_tps = format!("{:.1}", stats.decode_tps),
                    gen_ms = format!("{gen_ms:.0}"),
                    lock_ms = format!("{lock_ms:.0}"),
                    wall_ms = format!("{wall_ms:.0}"),
                    streamed_chars,
                    reply = %reply_preview,
                    "completion ok"
                );
                let end = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model_id,
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta {
                            role: None,
                            content: None,
                        },
                        finish_reason: Some(finish.into()),
                    }],
                };
                if let Ok(s) = serde_json::to_string(&end) {
                    send(s);
                }
                send("[DONE]".into());
            }
            Err(e) => {
                error!(id = %id_log, error = %format!("{e:#}"), "stream completion failed");
                send(format!(
                    "{{\"error\":{{\"message\":\"{e:#}\",\"type\":\"server_error\"}}}}"
                ));
            }
        }
    });

    let stream =
        ReceiverStream::new(rx).map(|data| Ok::<_, Infallible>(Event::default().data(data)));
    Sse::new(stream).keep_alive(KeepAlive::default())
}

fn map_messages(raw: &[ChatMessageIn]) -> Result<Vec<ChatMessage>, String> {
    let mut out = Vec::with_capacity(raw.len());
    for m in raw {
        let role = match m.role.to_ascii_lowercase().as_str() {
            "system" => ChatRole::System,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            other => {
                return Err(format!(
                    "unsupported role {other:?} (use system|user|assistant)"
                ))
            }
        };
        out.push(ChatMessage {
            role,
            content: m.content.clone(),
        });
    }
    Ok(out)
}

fn api_err(status: StatusCode, message: &str) -> Response {
    warn!(%status, %message, "API error response");
    let body = ErrorResponse {
        error: ErrorBody {
            message: message.into(),
            type_: "invalid_request_error".into(),
            code: None,
        },
    };
    (status, Json(body)).into_response()
}

fn last_user_preview(messages: &[ChatMessageIn]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role.eq_ignore_ascii_case("user"))
        .map(|m| truncate(&m.content, 60))
        .unwrap_or_else(|| "(no user message)".into())
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut it = s.chars();
    let head: String = it.by_ref().take(max_chars).collect();
    if it.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
