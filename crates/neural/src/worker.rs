//! Dedicated actor thread owning the native Metal 3.1 GPU reranker + `Multi-LoRA`
//! sidecar adapters, communicating strictly via `flume` channels.

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use flume::{Receiver, Sender, TrySendError};

use crate::{
    BeamCancelToken, LoraMountSpec, ModelConfig, NeuralBeamCandidate, NeuralError,
    SafetensorsReranker, ScoringMode, Tier2Config,
};

/// Request for Route A (Pinyin-constrained autoregressive neural beam search + exact-lexicon
/// Bayesian fusion) dispatched to the dedicated Metal GPU actor thread.
#[derive(Debug, Clone)]
pub struct RouteADecodeRequest {
    /// Active `macOS` host application bundle identifier (for `Multi-LoRA` dynamic routing).
    pub app_bundle_id: String,
    /// Left context string before the cursor.
    pub left_context: String,
    /// Raw preedit keystroke buffer.
    pub raw_input: String,
    /// Active keyboard scheme (`Full` or Shuangpin).
    pub scheme: ShuangpinScheme,
    /// Active fuzzy Pinyin configuration.
    pub fuzzy: FuzzyConfig,
    /// Whether to apply Pangu spacing around English tokens.
    pub pangu_spacing: bool,
    /// Scoring mode (`ClosedSentence` vs `OpenContextual`).
    pub scoring_mode: ScoringMode,
    /// Autoregressive beam width (typically `8`).
    pub beam_width: usize,
    /// Optional full-span Stage-1 lexicon / `.imepack` / fuzzy / typo proposals `(surface,
    /// acoustic_channel_cost, is_exact)` scored strictly on the exact same Bayesian
    /// `log P_LM(Y | C) + channel_cost` scale (zero static unigram bias).
    pub extra_stage1_candidates: Vec<(String, f32, bool)>,
    /// Recently committed cross-window session entities (`2..=6` chars, RAM-only) boosted cleanly
    /// on exact-pinyin matches without polluting Transformer `left_context`.
    pub session_entities: Vec<String>,
    /// Personal/session entities `(compact_pinyin, surface, boost)` injected directly as
    /// multi-token span edges inside Route A neural beam search so rare names and project
    /// codenames survive early pruning inside long sentences.
    pub dynamic_entities: Vec<(String, String, f32)>,
}

/// Asynchronous rerank job dispatched off the synchronous keystroke hot path.
#[derive(Debug, Clone)]
pub struct RerankJob {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Active `macOS` host application bundle identifier (for `Multi-LoRA` dynamic routing).
    pub app_bundle_id: String,
    /// Left context string before the cursor.
    pub left_context: String,
    /// Candidate surface strings from Stage 1.
    pub candidate_texts: Vec<String>,
    /// Scoring mode (closed sentence vs mid-sentence open contextual continuation).
    pub scoring_mode: ScoringMode,
    /// Timestamp when the keystroke arrived.
    pub dispatched_at: Instant,
}

/// Completed Stage-2 rerank scores delivered back to the session coordinator.
#[derive(Debug, Clone)]
pub struct RerankResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Additive neural score deltas aligned with `candidate_texts`.
    pub bonus_scores: Vec<f32>,
    /// End-to-end elapsed time in milliseconds since `dispatched_at`.
    pub elapsed_ms: u64,
}

/// Completed asynchronous Route A neural beam decode delivered back to the session coordinator
/// whenever a keystroke's GPU beam search exceeds the frame-0 synchronous budget.
#[derive(Debug, Clone)]
pub struct RouteAResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic keystroke generation ID.
    pub generation_id: u64,
    /// Ranked Route A neural beam candidates.
    pub candidates: Vec<NeuralBeamCandidate>,
    /// End-to-end elapsed time in milliseconds since `dispatched_at`.
    pub elapsed_ms: u64,
    /// True when this result came from the Phase-2 Tier-2 reranker upgrade rather than Phase-1
    /// Tier-1 Route A (`RFC-64 M0.7`).
    pub is_tier2: bool,
}

/// Asynchronous post-commit neural ghost suggestion job (`SmartPunctHead` + `EagleGhostHead`),
/// strictly lowest priority so it never delays active keystroke decoding.
#[derive(Debug, Clone)]
pub struct GhostJob {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic session generation ID (drops stale ghost if user starts typing).
    pub generation_id: u64,
    /// Trailing committed context ending at cursor.
    pub left_context: String,
    /// Whether `EAGLE-1L` multi-char phrase continuation is enabled.
    pub enable_eagle: bool,
    /// Whether `SmartPunctHead` punctuation prediction is enabled.
    pub enable_smart_punct: bool,
}

/// Completed asynchronous post-commit ghost suggestion delivered back to the coordinator.
#[derive(Debug, Clone)]
pub struct GhostResult {
    /// Target session ID.
    pub session_id: u64,
    /// Monotonic session generation ID.
    pub generation_id: u64,
    /// High-confidence ghost text (`⇥ Tab` to accept).
    pub ghost_text: String,
}

enum ActorCmd {
    Async(RerankJob),
    TimedOrAsync {
        job: RerankJob,
        sync_reply_tx: Sender<Vec<f32>>,
    },
    Sync {
        left_context: String,
        app_bundle_id: String,
        candidate_texts: Vec<String>,
        scoring_mode: ScoringMode,
        deadline: Option<Instant>,
        reply_tx: Sender<Vec<f32>>,
    },
    MeanCharLogProb {
        left_context: String,
        candidate_texts: Vec<String>,
        deadline: Option<Instant>,
        reply_tx: Sender<Vec<Option<f32>>>,
    },
    RouteADecode {
        req: RouteADecodeRequest,
        reply_tx: Sender<Vec<NeuralBeamCandidate>>,
    },
    RouteATimedOrAsync {
        session_id: u64,
        generation_id: u64,
        seq: u64,
        coalesce: Duration,
        dispatched_at: Instant,
        req: RouteADecodeRequest,
        sync_reply_tx: Sender<Vec<NeuralBeamCandidate>>,
    },
    /// Wakes a pending `RouteATimedOrAsync` out of its burst-typing coalesce sleep immediately
    /// when the user commits with Space or punctuation right after typing the last letter.
    FlushRouteA,
    /// Releases transient KV/beam caches and MLX Metal cached buffers back to macOS unified memory.
    TrimMemory,
    Ghost(GhostJob),
    ConfigureTier2 {
        model_dir: Option<PathBuf>,
        config: Tier2Config,
        reply_tx: Option<Sender<Result<bool, String>>>,
    },
    SetSearchConfig {
        beam_cfg: crate::BeamSearchConfig,
        channel_cfg: crate::ChannelConfig,
    },
}

/// Push-notification wake callback invoked by the GPU worker thread immediately upon emitting
/// an asynchronous result so the host UI wakes without fixed polling latency (`clade:RFC-64` M4.2).
pub type AsyncWakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Thread-safe (`Send + Sync`) handle to the dedicated MLX Metal GPU actor thread.
#[derive(Clone)]
pub struct AsyncRerankHandle {
    cmd_tx: Sender<ActorCmd>,
    result_rx: Receiver<RerankResult>,
    route_a_result_rx: Receiver<RouteAResult>,
    ghost_result_rx: Receiver<GhostResult>,
    config: ModelConfig,
    lora_count: usize,
    has_constrained_decoder: bool,
    has_neural_ghost: bool,
    tier2_active: Arc<AtomicBool>,
    worker_busy: Arc<AtomicBool>,
    route_a_seq: Arc<AtomicU64>,
    tier2_changed_top1: Arc<AtomicU64>,
    wake_cb: Arc<Mutex<Option<AsyncWakeCallback>>>,
}

impl std::fmt::Debug for AsyncRerankHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncRerankHandle")
            .field("lora_count", &self.lora_count)
            .field("has_constrained_decoder", &self.has_constrained_decoder)
            .field("has_neural_ghost", &self.has_neural_ghost)
            .finish_non_exhaustive()
    }
}
