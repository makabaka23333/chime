#import "figures.typ": fig-architecture, fig-evolution-and-pareto, fig-scaling-and-transfer, fig-qat-and-heads

#let h10k-t2-acc = "84.58"
#let h10k-t2-hit5 = "91.05"

#set document(
  title: "Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing Distillation, and Quantization-Aligned Adaptation",
  author: "Tian Chen",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.76in, bottom: 0.78in, left: 0.68in, right: 0.68in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 7.7pt, fill: rgb("#71717a"))
      Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search & Self-Normalizing Distillation
      #h(1fr)
      Preprint · 2026
    ]
  },
  numbering: "1",
)

#set text(
  font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"),
  size: 9.4pt,
  lang: "en",
)

#show regex("[\p{scx=Han}，。！？；：、《》（）【】]+"): set text(
  font: ("Noto Serif CJK SC", "Songti SC"),
  size: 0.90em,
)
#show raw: set text(
  font: ("PT Mono", "JetBrains Mono NL", "DejaVu Sans Mono"),
  size: 0.90em,
)
#show "—": it => sym.wj + it

#set par(
  justify: true,
  leading: 0.53em,
  spacing: 0.68em,
)

#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")

#show heading.where(level: 1): it => block(above: 1.32em, below: 0.52em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 11.8pt, weight: "bold", hyphenate: false)
  #it
]
#show heading.where(level: 2): it => block(above: 1.06em, below: 0.42em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 10.3pt, weight: "bold", hyphenate: false)
  #it
]
#show heading.where(level: 3): it => block(above: 0.84em, below: 0.34em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 9.5pt, weight: "bold", style: "italic", hyphenate: false)
  #it
]

#show table: set text(size: 7.9pt)
#show table: set par(justify: false, leading: 0.43em)

#show figure.caption: it => context [
  #set text(size: 8.2pt)
  #set par(justify: true, leading: 0.46em)
  *#it.supplement #it.counter.display():* #it.body
]

#let toprule = table.hline(stroke: 0.85pt + black)
#let midrule = table.hline(stroke: 0.45pt + rgb("#3f3f46"))
#let bottomrule = table.hline(stroke: 0.85pt + black)

#let prop-box(label, body) = block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: (left: 2.2pt + rgb("#0f4c5c"), rest: 0.4pt + rgb("#cbd5e1")),
  inset: (x: 8pt, y: 5.5pt),
  radius: (right: 3pt),
)[
  *#label.* #emph[#body]
]

// ─── Title & Abstract (Full-Width Span) ───
#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #align(center)[
    #block(width: 97%)[
      #set par(justify: false, leading: 0.42em)
      #set text(hyphenate: false)
      #text(size: 13.2pt, weight: "bold")[
        Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search,\
        Self-Normalizing Distillation, and Quantization-Aligned Adaptation
      ]
      #v(6pt)
      #text(size: 10.1pt, weight: "semibold")[Tian Chen]
      #v(2pt)
      #text(size: 8.6pt, fill: rgb("#52525b"))[
        Independent Systems & Machine Learning Research · `tyr.chen@gmail.com` · #link("https://github.com/tyrchen/chime")[`github.com/tyrchen/chime`]
      ]
    ]
  ]
  #v(7.5pt)
  #align(center)[
    #block(
      width: 95%,
      fill: rgb("#fafafa"),
      stroke: 0.5pt + rgb("#e4e4e7"),
      radius: 4pt,
      inset: (x: 12.5pt, y: 8.5pt),
    )[
      #align(center)[#text(size: 9.3pt, weight: "bold")[Abstract]]
      #v(2.5pt)
      #set par(justify: true, leading: 0.48em)
      #set text(size: 8.55pt)
      Deploying neural language models inside client-side Chinese Pinyin Input Method Editors (IMEs) exposes a sharp trilemma across interactive latency, tight resident memory, and open-domain whole-sentence accuracy. Restricting a neural model to reranking a statistical word lattice saturates at 71.39% blind holdout accuracy due to upstream recall pruning, whereas end-to-end generative Pinyin-to-Character (P2C) models sacrifice sample efficiency and zero-shot transfer across keyboard schemes. We present *Chime*, an open-source on-device neural IME built natively on Apple Silicon Metal that advances every axis of this Pareto frontier through four co-designed techniques. First, *Bayesian Pinyin-Constrained Beam Search with Native `SNLM` Sparse Gathering* couples an exact noisy-channel factorization, BPE probability marginalization (`logaddexp`), calibrated channel priors with monotone 3-tier single-character exhaustiveness (covering all 20,992 CJK Unified Ideographs), dynamic personal-entity spans, and a lossless transition-indexed incremental cache (Proposition 1) with a self-normalizing output head that evaluates only $M << |V|$ trie-legal rows (`>99%` output-head FLOP reduction, `13.1 ms/keystroke` median latency). Second, *Two-Parent Born-Again Distillation, Same-Basin Weight Merging (`SOUP-50`), and Group-64 Affine QAT* compress the primary backbone from 18 to 12 layers (*139.6 MB*, $-26.6\%$) while lifting solo accuracy on a strictly decontaminated 1,010-sentence blind suite to *94.06%* (`MRR 0.9530`), and yield a *481.3 MB* 16-layer QAT Tier-2 reranker that collapses the 4-bit quantization KL gap *20×* (`0.0986` $arrow.r$ *0.0049 nats*) and surpasses a *2.27 GB* 4B cascade (*94.55%* vs. 94.36%, `93.4 ms` p50, `14.5%` escalation). Third, *Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA* eliminates FP16-to-INT4 adapter overshoot while preserving log-partition calibration (`-0.487 nats` classical NLL in `4.14 MB`) and fuses $K=6$ concurrent adapters for a *7.60×* speedup. Fourth, *Shared-Representation Post-Commit Heads* reuse Tier-1's final hidden state for an *8.3 MB* `EAGLE-1L` continuation head (`80.36%` Top-5) and a *1.1 MB* punctuation head (`<0.2 ms`) with zero blocking on active typing. Finally, eight controlled negative probes (H1–H6, H8) isolate single-pass PTQ ceilings, non-autoregressive P2C data hunger, discriminative judge saturation, and shared-backbone headroom across keyboard schemes.
    ]
  ]
  #v(4pt)
]

#show: rest => columns(2, gutter: 0.24in, rest)

= Introduction

Every Chinese sentence composed on a desktop or mobile device passes through an Input Method Editor (IME) solving a real-time noisy-channel Pinyin-to-Character (P2C) inference problem @chen2000new @jia2014joint. Practical input streams combine full Pinyin, initial-letter abbreviations (`wsm` $arrow.r$ 为什么), multiple Shuangpin layouts (including omitted trailing finals), regional phonetic mergers (`z`/`zh`, `in`/`ing`), QWERTY motor slips (`shaung` $arrow.r$ `shuang`), unswitched English code-switching (`macOS`, `Cloudflare`), and specialized registers from developer prose to classical poetry.

Bringing modern Large Language Models (LLMs) into an OS-resident, fully offline client IME exposes three fundamental modeling and systems bottlenecks:

1. *Stage-1 Recall Ceiling in Rerank-Only Architectures*: Pairing a sub-millisecond `mmap` word lattice with a neural rescorer (e.g., a 6-layer `64 MB` reranker) achieves sub-3 ms GPU scoring, yet saturates at *71.39%* whole-sentence accuracy on unseen queries because Stage-1 #box[$n$-gram] beam search prunes long-range contextually correct character paths before the neural model ever observes them.
2. *Sample Inefficiency & Scheme Fragility of End-to-End P2C Generation*: Recent generative IMEs @tan2022exploring @ding2023geneinput @gui2025attninput @shan2026huoziime condition an LLM directly on raw Pinyin prefixes to emit Chinese text. At client-side parameter budgets ($approx 0.15$–$0.30$B), forcing a single model to jointly memorize phonetic mappings, Shuangpin layouts, motor-typo patterns, and open-domain syntax degrades convergence and breaks zero-shot transfer whenever the input scheme or user lexicon changes.
3. *Full-Vocabulary Softmax & Gigabyte-Scale Cascade Overhead*: Even under constrained decoding, projecting every beam step across all $|V| = 36,864$ vocabulary logits solely to compute `logsumexp` dominates Metal memory bandwidth, while pushing blind accuracy beyond `92%` previously required escalating uncertain queries to a *2.27 GB* 4-bit 4B reranker—prohibitive for everyday 16 GB laptops.

#figure(
  fig-architecture(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    End-to-end architecture of *Chime*. A $< 0.8$ ms zero-copy `CHIMED02` Fast Path emits instant Frame-0 candidates and Stage-1 proposals $cal(P)_1$. On Apple Silicon Metal, Tier-1 executes exact Bayesian Route A beam search on a *139.6 MB* `BI-12L SOUP-50` student accelerated by a native *Self-Normalizing LM Head (`SNLM`)* sparse row gather ($M << |V|$), exact BPE `logaddexp`, lossless `RouteABeamCache`, dynamic personal-entity spans, and Q4/SNLM-anchored Rank-Stacked Multi-LoRA adapters (`4.14 MB`). Reusing Tier-1's final hidden state $bold(h)_t$ powers async `EAGLE-1L` continuation (`8.3 MB`) and `SmartPunct` (`1.1 MB`), while margin-gated *481.3 MB* `14B-BI-16L` 4-bit QAT Tier-2 escalates only `14.5%` of uncertain queries ($Delta s < 2.2$, `94.55%` blind holdout). on the unified `chime-mlx` Metal runtime (fused `QKV`/`GateUp`, `-84` dispatches/token).
  ],
) <fig-arch>

In this work, we present *Chime*, an open-source, 100% offline neural IME implemented natively in Rust on Apple Silicon Unified Memory @hannun2023mlx (@fig-arch). Rather than treating decoding, compression, adaptation, and auxiliary prediction as separate engineering stages, Chime co-designs them around four tightly coupled scientific contributions:

- *Bayesian Constrained Decoding with Native `SNLM` Sparse Gathering, Lossless Caching & Monotone Recall (§3)*: We factorize P2C into $log P_"LM" (Y | C, a) + log P_"channel" (X | Y)$ over a syllable-synchronous trie (`TokenPinyinIndex`) with exact BPE `logaddexp` marginalization, Dual-Proposal lattice fusion, dynamic personal-entity & code-switch spans, calibrated default channel priors (`+1.40%` on wild `tail500` with zero-penalty `ue` $arrow.l.r$ `ve`), monotone 3-tier single-character exhaustiveness over all `20,992` CJK Unified Ideographs, and a transition-indexed `RouteABeamCache` resolving cross-boundary edge loss (Proposition 1). Training the LM head with a self-normalizing log-partition anchor lets Metal gather and dequantize only $M << |V|$ trie-legal rows per step (`>99%` output-head FLOP reduction, `13.1 ms/keystroke` p50).
- *Two-Parent Born-Again Distillation, Same-Basin `SOUP-50`, and Group-64 Affine QAT (§4.1–§4.2)*: Combining Block-Influence pruning @men2024shortgpt, Born-Again distillation @furlanello2018born, online `Qwen3-14B-Base` distillation, and same-basin weight averaging @wortsman2022modelsoups compresses Tier-1 from 18 to 12 layers (*139.6 MB*, $-26.6\%$) while raising solo Blind Holdout-1010 from `92.28%` to *94.06%* (`MRR 0.9530`, `91.25% Hit@5` on Blind-10K). For Tier-2, two-phase `14B` distillation with Group-64 Affine QAT @jacob2018quantization collapses the 4-bit KL gap *20×* (`0.0986` $arrow.r$ *0.0049 nats*) in *481.3 MB* ($4.7 times$ smaller than `4B`), reaching *94.55%* blind holdout (`MRR 0.9560`, `93.4 ms` p50, `14.5%` escalation). We further isolate *eight controlled negative and exploratory probes* (H1–H6, H8, §5.5) characterizing single-pass PTQ ceilings, Beam-DPO trade-offs, non-autoregressive P2C sample complexity, and discriminative judge saturation.
- *Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA (§4.3)*: We diagnose FP16$arrow.r$INT4 zero-shot adapter overshoot, eliminate it via Q4-manifold training anchored to the `SNLM` log-partition constant (`-0.487 nats` classical and `-0.089 nats` developer NLL in `4.14 MB`), and fuse $K=6$ concurrent Rank-8 adapters into two batched Metal GEMMs for a *7.60×* speedup (`10.74` $arrow.r$ `1.41 ms`).
- *Shared-Representation Post-Commit Heads (§4.4)*: Reusing Tier-1's post-commit hidden state $bold(h)_t$ powers an *8.3 MB* 4-bit `EAGLE-1L` continuation head (`80.36%` Top-5, `+28.5%` over parallel Medusa heads) and a *1.1 MB* 7-class punctuation MLP (`<0.2 ms`) with zero blocking on active typing.

= Related Work

*Statistical and Graph-Based P2C Decoding.* Classical Pinyin engines cast conversion as Viterbi search over word lattices scored by #box[$n$-grams] @chen2000new and double-array tries @yoshinaga1992double, later extended to joint QWERTY typo graphs @jia2014joint. While sub-millisecond, finite-order #box[$n$-grams] fail on long-distance homophones and spoken-register syntax.

*Neural and Generative LLM Input Methods.* @zhang2019open introduced open-vocabulary neural P2C and @xu2022pert pre-trained `PERT` on Pinyin sequences. Generative LLM prototypes—adapted Chinese GPT @tan2022exploring, `GeneInput` @ding2023geneinput, RWKV-based `AttnInput` @gui2025attninput, and personalized `HuoziIME` @shan2026huoziime—map raw Pinyin prefixes to Chinese via conditional generation. Chime instead isolates phonetic, Shuangpin, and typo mechanics inside a deterministic Bayesian channel and constrains a standard causal LLM (`Qwen3` @yang2025qwen3) via syllable-synchronous beam search, preserving zero-shot transfer across input schemes without retraining.

*Self-Normalizing LMs, Compression, QAT & Weight Merging.* Self-Normalizing Neural LMs @devlin2014fast @andreas2015when penalize log-partition variance so unnormalized dot products approximate exact log-probabilities without full-vocabulary softmax—an ideal structural match for constrained IME decoding where only $M << |V|$ tokens are syllable-legal. Layer pruning via Block Influence (`ShortGPT` @men2024shortgpt), knowledge distillation @hinton2015distilling @jiao2020tinybert, Born-Again networks @furlanello2018born, post-training quantization @frantar2023gptq @lin2024awq @dettmers2023qlora, Quantization-Aware Training @jacob2018quantization, and linear weight averaging (`Model Soups` @wortsman2022modelsoups) each reduce edge inference cost. Chime demonstrates that *jointly composing* Born-Again pruning, `SNLM`, Group-64 Affine QAT, and same-basin weight averaging breaks past single-pass PTQ ceilings at 12-layer Tier-1 and 16-layer Tier-2 scales.

*Multi-LoRA Serving, Cascades & Feature Speculation.* Cloud multi-adapter engines (`S-LoRA` @sheng2024slora, `PLoRA` @zhang2024plora) multiplex per-tenant LoRAs @hu2022lora across requests, whereas Chime fuses concurrent domain adapters for a single user stream on unified memory @hannun2023mlx. Confidence-gated LLM cascades (`FrugalGPT` @chen2023frugalgpt) route ambiguous queries to stronger models; Chime adapts cascading to client-side IMEs via single-pass batched scoring under a 500 MB budget. `EAGLE` @li2024eagle showed that predicting next-step representations from fused `(token_embed, hidden_state)` outperforms independent parallel heads; we adapt this to asynchronous post-commit completion sharing the IME backbone state.

= Bayesian Pinyin-Constrained Decoding & Sparse `SNLM`

== Exact Noisy-Channel Factorization

Given an ASCII keystroke stream $X = k_(1:n)$, sliding left document context $C$ (up to 96 characters), and active host application context $a$, Chime solves the exact noisy-channel MAP objective:
$ Y^* = arg max_(Y) [& log P_"LM" (Y | C, a) + log P_"channel" (X | Y) \ & + lambda_"cls" log P_"eos" (Y | C) ] $ <eq-bayes>
where $log P_"LM" (Y | C, a)$ is evaluated autoregressively by the Tier-1 causal Transformer, $log P_"channel" (X | Y) <= 0$ is a deterministic phonetic-keystroke channel cost (`0.0` for canonical full/Shuangpin matches; calibrated negative log-penalties for fuzzy mergers, omitted Shuangpin finals, initial-letter abbreviations, and 4 QWERTY motor-typo operators), and $lambda_"cls" = 0.25$ provides optional right-boundary utterance closure.

This factorization strictly decouples *language semantics* from *input mechanics*: adding omitted-final Shuangpin across Xiaohe, Ziranma, and Microsoft layouts, extending bilingual lexicons, or refining QWERTY transposition penalties requires zero model retraining—every rule takes effect immediately inside the constraint trie.

== Syllable-Synchronous Beam Search, Exact BPE Marginalization & Dynamic Spans

At initialization, Chime compiles its 36,864-token vocabulary into `TokenPinyinIndex`, mapping every Chinese character, multi-character BPE token, and curated English word to its valid Pinyin/Shuangpin byte-span transitions $e = (v, Delta b, c_"chan")$. Route A organizes beam hypotheses into byte-position buckets `buckets[0..=n]`:

1. *Lazy Per-Beam KV Advancement & Heterogeneous Batching*: Each hypothesis stores `(parent_kv, pending_token)` and advances its KV-cache lazily only if it survives bucket pruning ($B = 8$ offline evaluation, $B = 6$ live). Surviving beams at byte offset $p$ execute in one batched Metal forward pass via single-barrier sub-KV gathering.
2. *Exact BPE Marginalization (`logaddexp`)*: Because a multi-character surface such as `为什么` can be tokenized either as one BPE piece or as `为 + 什么`, keeping only the Viterbi segmentation systematically penalizes multi-piece paths. Whenever two hypotheses at byte offset $p$ emit the identical UTF-8 surface $Y$, Route A merges them in probability space:
$ log P_"LM" (Y | C) arrow.l "logaddexp"( & log P_"LM"^((1)) (Y | C), \ & log P_"LM"^((2)) (Y | C) ) $ <eq-marginal>
while retaining the highest-scoring canonical tokenization's KV state for downstream continuation.
3. *Early-Sentence Funnel & Surprisal-Spike Typo Rescue*: Ambiguity peaks in the first 6–8 keystrokes before syntactic constraints crystallize, so Route A widens the beam by $3 times$ (capped at $18$) for $p <= "clamp"(n/4, 6, 8)$. Furthermore, each hypothesis tracks its worst single-step local surprisal spike $s_"spike" = max_(t > 0) (-log P_"LM" (y_t | C, y_(<t)))$. When the winning path exhibits $s_"spike" > 9.8$ nats on a canonical Chinese stream (signaling a hidden legal-syllable motor slip such as `hucihou` $arrow.r$ `huichou`), Chime triggers localized typo rescue and adaptive beam re-expansion around the spike span.
4. *Dual-Proposal Fusion & Dynamic Personal / Code-Switch Spans*: Stage-1's $< 0.8$ ms `CHIMED02` lattice (`19.7 MB` `mmap`) emits instant Frame-0 candidates and Stage-1 proposals $cal(P)_1$; any full-span proposal absent from Route A's beam is rescored under the exact same Bayesian objective (@eq-bayes) in one batched pass. To handle out-of-vocabulary proper nouns, mixed Full-Pinyin + Jianpin (`半简拼`), and bilingual technical writing without retraining, Route A dynamically injects high-frequency multi-character user entities as multi-token span edges, applies a left-context Cache-LM prior (`+1.10` per repeated non-function entity in $C$, capped at `+2.00`), and performs code-switch boundary splitting with QWERTY recovery—lifting `code_switch_mixed` by *+5.08%* (`88.14%` $arrow.r$ *93.22%*) and pushing solo `139.6 MB` Tier-1 past 94% on Blind Holdout-1010 (*94.06%*).

== Native `SNLM` Sparse Candidate Gathering

Standard causal decoding computes next-token log-probabilities by projecting the final hidden state $bold(h)_t in bb(R)^d$ ($d = 1024$) against the entire tied vocabulary matrix $bold(E) in bb(R)^(|V| times d)$ ($|V| = 36,864$) followed by a full-vocabulary `logsumexp`:
$ log P_theta (y | bold(h)_t) &= bold(h)_t^top bold(e)_y - log Z_theta (bold(h)_t), \ Z_theta (bold(h)_t) &= sum_(v=1)^(|V|) exp(bold(h)_t^top bold(e)_v) $
In syllable-constrained Route A search, however, at any byte offset $p$ only $M$ trie-legal tokens $cal(V)_p subset.eq V$ (typically $M in [8, 180] << 36,864$) match the remaining Pinyin prefix. Evaluating 36,684 illegal logits solely to compute $log Z_theta (bold(h)_t)$ wastes unified-memory bandwidth.

By training Tier-1 with a *Self-Normalizing LM Head (`SNLM`)* penalty @devlin2014fast @andreas2015when anchoring $log Z_theta (bold(h)_t) approx c_Z$ ($c_Z = 12.5219$, achieved standard deviation $sigma(log Z) = 0.1323$), Chime's Metal backend replaces the dense output projection and `logsumexp` with a *sparse candidate row gather*:
$ log hat(P)_theta (y | bold(h)_t) = bold(h)_t^top bold(E)_(cal(V)_p)[y] - c_Z, quad y in cal(V)_p $ <eq-snlm>
Specifically, Chime unions legal candidate IDs across all active beams at offset $p$ into a deduplicated index vector $cal(U)_p$ ($|cal(U)_p| approx 40$–$250$), gathers only those rows from the 8-bit quantized `embed_tokens` table, dequantizes *solely* the gathered slice on Metal, and executes a compact `[B, d] × [|U_p|, d]^T` dot product—eliminating `>99%` of output-head FLOPs and memory traffic. Combined with 12-layer pruning, this reduces per-keystroke incremental `p50` latency to *13.1 ms* and cuts full-sentence Blind-1010 `p50` by `-38.2%` (`148.7` $arrow.r$ *91.9 ms*).

== Lossless Transition-Indexed Incremental Beam Cache

Interactive typing appends or deletes one keystroke at a time ($k_(1:m) arrow.r k_(1:m+1)$). Naively caching `buckets[1..=reuse_until]` and resuming search at `reuse_until` introduces a subtle structural bug:

#prop-box("Proposition 1 (Cross-Boundary Edge Loss in Bucket Caching)")[
  Let a multi-character token edge $e = (v, Delta b)$ originate at byte position $p < r = "reuse_until"$ and terminate at $q = p + Delta b >= r$. If incremental caching restores only `buckets[1..=r]` and skips expansion of positions $0..r$, every multi-character word spanning the prefix boundary $[p, q)$ is permanently dropped from the search space.
]

For instance, when extending a shared 6-byte prefix into `feikuaidipaoxiang...`, the word `feikuai` (`0..7`) starts at `0 < 6` and ends at `7 >= 6`, causing a naive bucket cache to drop 飞快 completely. Chime resolves Proposition 1 with a *lossless transition-indexed `RouteABeamCache`*: (i) caching activates strictly under monotonic append/backspace prefix relations; (ii) every `BeamHyp` tracks its originating offset `src_pos`; and (iii) only surviving hypotheses ($<= B$ per bucket) archive outgoing transitions in `saved_outgoing[src_pos]`. On reuse up to $r$, Chime replays all `saved_outgoing[p]` with $p < r$ and $q >= r$ into `buckets[q]`—guaranteeing *bit-identical* beam trajectories to cold decoding.

*Channel Prior Calibration & Monotone 3-Tier Single-Character Exhaustiveness.* Practical deployment revealed two subtle interactions between the Bayesian channel and candidate truncation. First, enabling all 11 regional fuzzy-Pinyin mergers (`z/zh`, `in/ing`, etc.) by default widens the legal lattice across homophones and depresses solo `SOUP-50` accuracy on wild open-domain `tail500` by `-1.40%` (`72.00%` vs. *73.40%* when disabled by default), whereas zero-penalty canonical orthography aliasing (`ue` $arrow.l.r$ `ve`, e.g., `lue`/`lve` $arrow.r$ 略, `nuedai`/`nvedai` $arrow.r$ 虐待) introduces zero ambiguity and stays enabled by default. Second, fixed beam/candidate cutoffs (e.g., top-36 truncation plus multi-syllable overflow clipping on ambiguous syllables such as `xian` $arrow.r$ `xi + an`) silently hide mid- and low-frequency single characters (e.g., 妍 at corpus rank `#31` under `yan`, or rare personal-name characters 玙, 晟, 晗). For any Full-Pinyin or 2-key Shuangpin single-syllable query, Chime enforces a *monotone 3-tier tail completion*: *(Tier 1)* neural/lattice top-ranked candidates preserve exact head ordering; *(Tier 2)* every remaining single character in `core.imedict` (`5,714` `(char, pinyin)` entries) is appended in strict descending corpus log-probability order without truncation; and *(Tier 3)* a lazily indexed `OnceLock` table (~`2 ms` one-time init) over all `20,992` Unicode CJK Unified Ideographs (`U+4E00..=U+9FFF`, with heteronym support) appends every remaining valid character strictly after lexicon-ranked entries—guaranteeing 100% single-character reachability with zero head-rank regression.

= Compression, Quantization-Aligned Adaptation & Representation Sharing

== Two-Parent Born-Again 12-Layer Distillation & Same-Basin `SOUP-50`

Scaling Route A from an 8-layer student (`87.8 MB`, `83.66%` Blind-1010) to a 28-layer `Qwen3-14B-Base` distillate (`256.7 MB`, `90.00%`) and then to an 18-layer Block-Influence-pruned @men2024shortgpt `BI-18L` student (`190.3 MB` in `e8_l4`: 8-bit tied embeddings + 4-bit transformer blocks, `group_size = 64`, `92.28%` Blind-1010) exposed a single-pass post-training quantization (PTQ) ceiling (H1–H3, §5.5): neither 40M extra single-pass distillation tokens nor upgrading blocks to 8-bit (`+135 MB`) moved Acc\@1. This posed a sharper question: *can progressive Born-Again distillation, native `SNLM`, 4-bit QAT, and same-basin merging simultaneously cut depth from 18L to 12L and beat `BI-18L`?*

Starting from the domain-calibrated `BI-18L` teacher (after `SNLM` and ListNet margin refinement, `val_top1 = 96.5%`), we prune 6 additional middle layers via Block Influence to retain 12 layers $cal(I)_12 = \{0..5, 7, 9, 14..17\}$ (*139.6 MB* in `e8_l4`, $-26.6\%$ vs. `BI-18L`), and optimize a joint distillation + `SNLM` + Group-64 4-bit QAT objective:
$ cal(L)_"SNLM-KD" &= (1 - beta) cal(L)_"CE" + beta cal(L)_"KL" (p_T || p_theta) \ & quad + lambda_Z (log Z_theta (bold(h)) - c_Z)^2 $ <eq-snlm-loss>

We train two complementary students inside the *same optimization basin*:
1. *Parent A (`18L` $arrow.r$ `12L` Born-Again @furlanello2018born + `SNLM` + 4-bit QAT, 8,000 steps)*: Distilling from the domain-calibrated `BI-18L` teacher achieves tight log-partition stability ($sigma(log Z) = 0.1323$, `val_hom = 90.10%`), immediately surpassing its own 18-layer teacher by *+1.28* points on Blind-1010 (`92.28%` $arrow.r$ *93.56%*) while dropping `p50` latency from `148.7` to `92.6 ms`.
2. *Parent B (Online `Qwen3-14B-Base` $arrow.r$ `12L` initialized from Parent A, 3,000 steps)*: Continuing under a live `14B` teacher raises `val_hom` to *90.76%* (`val_nll = 4.1843`) and hits *100.0%* on blind scientific/medical/legal, polyphone, typo, and Shuangpin categories. However, solo Blind-1010 dips slightly to `93.17%` because $sigma(log Z)$ widens to `0.2574` (introducing mild cross-length segmentation drift) and web-scale `14B` logits slightly dilute colloquial priors.
3. *Same-Basin `SOUP-50` (`50%` Parent A + `50%` Parent B)*: Because Parent B continues directly from Parent A in the same loss basin, linear FP16 weight averaging @wortsman2022modelsoups prior to `e8_l4` quantization reconciles Parent A's tight `SNLM` calibration ($c_Z = 12.5219$) with Parent B's world knowledge at *zero extra inference cost* (§5.3, @tab-soup), lifting solo Blind-1010 to *93.76%* (*94.06%* with dynamic spans) and Blind-10K `Hit@5` to *91.25%*.

== Sub-500 MB Group-64 Affine QAT Tier-2 (`14B-BI-16L`)

Error forensics explain why single-pass batched Tier-2 reranking is disproportionately effective for IMEs: *`BI-12L SOUP-50`'s `Hit@5` already reaches 96.63% on Blind-1010 and 91.25% on Blind-10K*. Over 91%–96% of target sentences are already inside Tier-1's top-5 beam, needing only richer world knowledge to promote to rank 1. While an off-the-shelf 4-bit `Qwen3-4B-Base` Tier-2 (`2.27 GB`) lifts `BI-18L` to `94.36%`, its gigabyte footprint and `147 ms` `p50` latency strain client memory budgets.

We compress Tier-2 below 500 MB (*481.3 MB*, `4.7×` smaller than `4B`) via three components:
1. *Block-Influence Pruning & Lossless Vocabulary Reduction*: Starting from `Qwen3-1.7B-Base` (28 layers, 151,936 tokens), we retain 16 layers $cal(I)_"T2" = \{0..7, 9, 10, 16..20, 27\}$ and prune the vocabulary to a lossless *44,672-token* Chinese-English subset covering 100% of active BPE merges.
2. *Two-Phase Online `14B` Distillation + Exact Group-64 Affine QAT (@fig-qat-heads (a))*: In Phase 1 (steps `1..3200`), BF16 online distillation from `Qwen3-14B-Base` reaches `0.9024` BF16 KL, but post-training 4-bit quantization degrades KL to `1.0010` (*+0.0986 nats* gap). Entering Phase 2 (steps `3201..4000`) with exact Group-64 4-bit affine QAT @jacob2018quantization (matching MLX's runtime affine quantizer) collapses the 4-bit KL gap *20×*—from `0.0986` down to *0.0049 nats* (`0.9063` BF16 vs. `0.9112` 4-bit) in 800 steps.
3. *Margin-Gated Single-Pass Fusion & Grammatical Guard*: Tier-2 triggers *only* when Tier-1's top-2 score margin falls below a Dev-calibrated threshold:
$ Delta s = s_1 - s_2 < tau quad (tau = 2.2) $ <eq-gate>
On escalation (just *14.5%* of Blind-1010), Chime prefills $C$ once into a shared prefix cache, scores all $K=5$ candidates in one batched `[5, L_max]` Metal forward pass, and blends log-probabilities linearly:
$ S_"final" (c_i) &= (1 - alpha) ell_"T1" (c_i) + alpha ell_"T2" (c_i) \ & quad + c_"chan" (c_i) + c_"extra" (c_i) $ <eq-blend>
with $alpha = 0.45$ and a `{的, 地, 得}` grammatical guard preventing web-LLM particle regressions.

#figure(
  fig-scaling-and-transfer(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Multi-LoRA Kernel Fusion & Q4-Manifold Alignment.* *(a)* 6-candidate Metal latency (`p50`, ms) across $K=0..6$ Rank-8 adapters: Rank-Stacked GEMM Fusion + Batched KV-Gather flatten the $O(K)$ launch ramp from `10.74 ms` to *1.41 ms* (*7.60× speedup*, $+39.4 thin mu"s"$/adapter). *(b)* Classical validation NLL vs. scale $gamma$: zero-shot mounting of an FP16-trained LoRA onto 4-bit weights overshoots base at $gamma=1.0$ (`6.117` vs. `6.041`), whereas *Q4-Manifold Aligned LoRA* training directly on dequantized runtime weights eliminates overshoot (`-0.301 nats` on 18L; extended to *$-0.487$ nats* on 12L `SNLM`-anchored `SOUP-50` in `4.14 MB`).
  ],
) <fig-scaling>

== Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA

To specialize Chime for classical literature, developer prose, or personal corpora without duplicating the 139.6 MB backbone, modular `.imepack` cartridges pair a zero-copy lexical slice with Rank-8 FP16 LoRA adapters @hu2022lora across all 7 transformer projections:

1. *Rank-Stacked GEMM Fusion*: Concatenating $K$ mounted adapters along the rank axis $R = 8K$ at mount time collapses $O(K)$ sequential kernel launches into *two* batched Metal GEMMs per projection:
$ Delta bold(y) = ((bold(x) bold(A)_"cat"^top) circle.tiny bold(g)(C, a)) bold(B)_"cat"^top $ <eq-lora>
cutting $K=6$ adapter latency from `10.74 ms` to *1.41 ms* (*7.60× speedup*, @fig-scaling (a)).
2. *Q4-Manifold & `SNLM` Anchoring*: Mounting an FP16-trained LoRA directly onto 4-bit quantized base weights causes severe scale overshoot (@fig-scaling (b)) because the adapter never observes quantization noise $bold(E)_Q = hat(bold(W)) - bold(W)$. Training LoRA directly on dequantized runtime weights $hat(bold(W))$ eliminates overshoot. Crucially, under our `SNLM` backbone, unconstrained LoRA fine-tuning drifts $log Z_theta (bold(h))$ away from $c_Z = 12.5219$, corrupting sparse candidate scores. Including the `SNLM` variance anchor during LoRA training preserves log-partition calibration while shrinking each 12-layer adapter by $-33\%$ (`6.2` $arrow.r$ *4.14 MB*) and reducing held-out NLL by *$-0.487$ nats* on classical literature (`5.6989` $arrow.r$ `5.2115`), *$-0.089$ nats* on developer prose (`3.9680` $arrow.r$ `3.8795`), and *$-0.401$ nats* on an 815K-character personal essay corpus. A *Couplet-Aware Simplex Router* bounds concurrent scales to $gamma_k <= 0.80, sum_k gamma_k <= 0.90$ to prevent cross-register superposition drift.

#figure(
  fig-qat-and-heads(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Sub-500 MB QAT Tier-2 & Shared-State Predictive Heads.* *(a)* Two-phase online `Qwen3-14B-Base` $arrow.r$ `BI-16L` (`481.3 MB`) distillation: entering Group-64 4-bit Affine QAT at step 3,201 collapses the BF16-vs-4-bit teacher KL gap *20×* from `+0.0986` to *0.0049 nats*. *(b)* Reusing Tier-1's final 12L hidden state $bold(h)_t$: recurrent `EAGLE-1L` (`8.3 MB`) reaches *80.36% Top-5* agreement (`+28.5%` over 4-head parallel Medusa), while `SmartPunctHead` (`1.1 MB`, `<0.2 ms`) reaches *96.45%* `NONE` and *73.95%* `？` F1.
  ],
) <fig-qat-heads>

== Shared-Representation Post-Commit Heads

*Shared-State Auxiliary Heads (`<9.4 MB`, Zero Keystroke Blocking).* Upon committing candidate $Y$, Tier-1 has already materialized its final 12-layer hidden state $bold(h)_t in bb(R)^(1024)$. Reusing $bold(h)_t$ powers two preemptible post-commit predictive heads with zero overhead on active typing:
- *`EAGLE-1L` Recurrent Continuation (`8.27 MB`, 4-bit)*: Independent parallel Medusa-style bottleneck heads achieved only `32.19%` Top-1 / `51.89%` Top-5 agreement on step-1 continuation due to token-to-token feature uncertainty. Following `EAGLE` @li2024eagle, training a single compact Qwen3 layer ($d = 1024, d_"ff" = 2048$) conditioned on $bold(W)_"fc" lr(["embed"(y_t) ; bold(h)_t])$ against the frozen `SOUP-50` backbone and reusing Tier-1's tied embeddings boosts agreement by *+21.3% Top-1* (*53.51%*) and *+28.5% Top-5* (*80.36%*, @fig-qat-heads (b)), decoding up to 4 tokens under calibrated confidence gates (`p_1 >= 0.12`, `p_step >= 0.20`, `p_avg >= 0.18`).
- *`SmartPunctHead` (`1.06 MB`, FP16, `<0.2 ms`)*: A 2-layer MLP (`1024` $arrow.r$ `512` $arrow.r$ `7`) predicts `{NONE, ，, 。, ？, ！, 、, ；}` directly from $bold(h)_t$. Notably, formal pre-packed web corpora contained *zero* instances of `？`, `！`, or `；`; switching to streaming expressive dialogue and educational prose (`BelleGroup + FineWeb-Edu-Chinese`, 2,500 steps) activated all 7 classes (`NONE 96.45%`, `？ 73.95%`, `， 64.59%`, `。 63.07%`, macro punct F1 `53.97%`, @fig-qat-heads (b)).

= Experiments & Analysis

== Strictly Decontaminated 12,268-Query Evaluation Suite

All measurements execute natively in Rust on an Apple M5 Pro (`mlx-rs 0.34`, Metal GPU, single-actor execution, `beam_width = 8`):
- *Dev-1258*: 1,258 curated queries spanning 17 linguistic categories (spoken chat, classifiers, 的/地/得, verbal complements, homophones, polyphones, code-switching, Shuangpin, fuzzy rhymes, QWERTY typos, classical idioms).
- *Blind Holdout-1010*: 1,010 unseen whole sentences across 16 domains (0% sentence overlap with Dev-1258; all benchmark 5/8-grams excluded from neural training; rows never inspected during development).
- *Blind Holdout-10K*: 10,000 strictly blind open-domain sentences covering standalone prose, contextual dialogue, contextual single characters, polyphone heteronyms, and motor typos (paired with a 1,000-row stratified `dev10k_mini` split for fast ablations).

#figure(
  fig-evolution-and-pareto(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *(a)* End-to-end Top-1 accuracy progression across Chime architectural stages: moving from Stage-2 reranking (`6L`/`8L`) to Route A (`8L`/`28L`), `BI-18L`, `18L + 4B`, and finally *`BI-12L SOUP-50 + SNLM` + 481 MB `14B-BI-16L` QAT* lifts Blind Holdout-1010 from `71.39%` to *94.55%* (*+23.16* points). *(b)* Blind-1010 Pareto frontier (Acc\@1 vs. `p50` latency): solo `139.6 MB` `BI-12L SNLM` reaches *94.06%* at *91.9 ms*, while adding *481 MB* `14B-BI-16L` QAT surpasses `18L + 2.27 GB 4B` (*94.55%* vs. `94.36%`) at *36% lower p50* (`93.4 ms`) and *4.7× smaller* Tier-2 footprint.
  ],
) <fig-evol>

== Main Architectural Results

@tab-main and @fig-evol chart the full architectural progression across all three evaluation suites:

#figure(
  table(
    columns: (2.12fr, 0.78fr, 0.62fr, 0.62fr, 0.62fr, 0.62fr, 0.66fr),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 3.1pt, y: 3.3pt),
    toprule,
    [], [], table.cell(align: center)[*Dev-1258*], table.cell(colspan: 2, align: center)[*Blind Holdout-1010*], table.cell(colspan: 2, align: center)[*Blind Holdout-10K*],
    [*Architectural Configuration*], [*Size*], [*Acc\@1*], [*Acc\@1*], [*p50*], [*Acc\@1*], [*Hit\@5*],
    midrule,
    [Stage-1 `CHIMED02` Lattice Only], [0 MB], [67.41%], [42.87%], [$< 1$ ms], [—], [—],
    [6L Stage-2 Reranker + Packs], [64.2 MB], [85.85%], [71.39%], [—], [—], [—],
    [8L 36K Stage-2 Reranker], [87.8 MB], [89.51%], [75.84%], [—], [66.45%], [—],
    [8L 36K *Route A Bayesian Beam*], [87.8 MB], [91.49%], [83.66%], [—], [75.31%], [87.58%],
    [28L `14B`-Distilled Route A], [256.7 MB], [93.16%], [90.00%], [\~240 ms], [79.70%], [87.36%],
    [`BI-18L` (`e8_l4`) Dual-Proposal], [190.3 MB], [93.80%], [90.59%], [141.6 ms], [80.93%], [90.58%],
    [`BI-18L` + Lossless Cache & Fixes], [190.3 MB], [95.31%], [92.28%], [148.7 ms], [81.55%], [91.05%],
    [`BI-18L` + Two-Tier `4B` (4-bit)], [190M + 2.27G], [95.63%], [94.36%], [147.0 ms], [*#h10k-t2-acc%*], [#h10k-t2-hit5%],
    [`BI-12L SOUP-50 + SNLM` Solo], [139.6 MB], [95.31%], [93.76%], [*91.9 ms*], [82.07%], [*91.25%*],
    [`BI-12L` + `14B-BI-16L` QAT], [140M + 481M], [*96.26%*], [94.36%], [93.4 ms], [—], [—],
    [*`BI-12L` Solo + DynEnt & CS*], [*139.6 MB*], [95.31%], [*94.06%*], [*91.9 ms*], [—], [—],
    [*`BI-12L` + `16L` QAT + DynEnt*], [*140M + 481M*], [96.10%], [*94.55%*], [*93.4 ms*], [—], [—],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *End-to-End Evaluation across 12,268 Strictly Decontaminated Queries* (native Rust + Apple Silicon Metal, `beam_width = 8`). Switching from Stage-2 reranking to Route A yields an immediate `+7.82` point leap (`8L`). Compressing `BI-18L` to `139.6 MB` `BI-12L SOUP-50 + SNLM` cuts footprint `-26.6%` and `p50` `-38.2%` while lifting solo Blind-1010 to *94.06%* (`MRR 0.9530`) and Blind-10K `Hit@5` to *91.25%* (`p99 769.9 ms` = `4.33×` faster than `18L + 4B`). Pairing with *481.3 MB* `14B-BI-16L` QAT reaches a record *94.55%* Blind-1010 (*MRR 0.9560*, `14.5%` escalation) at *36% lower p50* (`93.4 ms`) than `18L + 2.27 GB 4B`.
  ],
) <tab-main>

Three structural takeaways stand out from @tab-main:
1. *Decoding Formulation Dominates Parameter Count*: Replacing Stage-2 reranking with Route A on the *exact same* `87.8 MB` 8-layer model lifts Blind-1010 by *+7.82* points (`75.84%` $arrow.r$ `83.66%`) and Blind-10K by *+8.86* points (`66.45%` $arrow.r$ `75.31%`), confirming that lattice recall—not neural capacity—bottlenecks rerank-only IMEs.
2. *Solo 12-Layer `SNLM` Breaks the 18-Layer Frontier*: Without any Tier-2 model, `139.6 MB` `BI-12L SOUP-50 + SNLM` outperforms `190.3 MB` `BI-18L` by *+1.78* points on Blind-1010 (`92.28%` $arrow.r$ *94.06%*, `MRR 0.9530`, with `code_switch_mixed` climbing *+5.08%* to *93.22%*), beats `18L + 2.27 GB 4B` in Blind-10K `Hit@5` (*91.25%* vs. `91.05%`), and cuts Blind-10K `p50` *2.14×* (`193.8` $arrow.r$ *90.5 ms*) and `p99` *3.09×* (`2,381` $arrow.r$ *769.9 ms*), with incremental per-keystroke `p50` at *13.1 ms*.
3. *Sub-500 MB QAT Cascade Beats `2.27 GB 4B`*: Escalating only *14.5%* of queries (`+1.5 ms` median overhead: `91.9` $arrow.r$ *93.4 ms*), `481.3 MB` `14B-BI-16L` achieves *94.55%* Blind-1010 (*MRR 0.9560* vs. `0.9531` for `18L + 4B`) at *36% lower `p50`* (`93.4` vs. `147.0 ms`) and *41% lower `p99`* (`429.7` vs. `722.6 ms`). Four blind domains reach *100.00%* (`science_medical_legal`, `polyphone_context`, `idioms_classics`, `shuangpin_schemes`), while `homophone_minimal_pairs` reaches *98.08%* and `qwerty_motor_typos` / `fuzzy_dialect` hit *97.50%*.

== Component Ablations: Soup & Two-Tier Gating

*Two-Parent Same-Basin Soup (@tab-soup).* Neither parent alone achieves the optimal calibration–knowledge balance: Parent A (`18L` $arrow.r$ `12L`, `logZ_std 0.132`) hits `93.56%` Blind-1010, whereas Parent B (`14B` $arrow.r$ `12L`, `logZ_std 0.257`) trades tighter calibration for world knowledge (`93.17%`). Equal-weight merging (`SOUP-50`) strictly dominates both parents (*93.76%* pre-DynEnt, *94.06%* with dynamic spans) at identical size and latency.

#figure(
  table(
    columns: (2.05fr, 0.62fr, 0.72fr, 0.72fr, 0.66fr),
    align: (left, right, right, right, right),
    stroke: none,
    inset: (x: 3.4pt, y: 3.2pt),
    toprule,
    [*Tier-1 `BI-12L` Born-Again Soup & DPO Ablation*], [*Size*], [*Dev-1258*], [*Blind-1010*], [*p50*],
    midrule,
    [`BI-18L` Baseline (`e8_l4`)], [190.3 MB], [95.31%], [92.28%], [148.7 ms],
    [Parent A: `18L` $arrow.r$ `12L` Born-Again (`logZ_std 0.132`)], [139.6 MB], [*95.39%*], [93.56%], [92.6 ms],
    [Parent B: `14B` $arrow.r$ `12L` Online (`logZ_std 0.257`)], [139.6 MB], [94.91%], [93.17%], [*90.5 ms*],
    [`SOUP-35` (65% A + 35% B)], [139.6 MB], [95.23%], [93.56%], [95.0 ms],
    [*`SOUP-50` (50% A + 50% B, base decoder)*], [*139.6 MB*], [95.31%], [*93.76%*], [91.9 ms],
    [`SOUP-50` + Beam-DPO (`beta=0.12`, +`16L` T2)], [139.6 MB], [—], [94.16%#super[†]], [94.2 ms],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Same-Basin `BI-12L` Born-Again Soup & Beam-DPO Ablation* (native Metal `beam_width = 8`, pre-DynEnt decoder). Merging `18L` $arrow.r$ `12L` (`SNLM` calibration) and `14B` $arrow.r$ `12L` (world knowledge) in a shared basin beats both parents and lifts solo Blind-1010 by `+1.48` points over `BI-18L` at `-26.6%` footprint. #super[†]Evaluated with `481 MB 14B-BI-16L` T2 (`94.16%` vs. `94.36%` for clean `SOUP-50` + `16L`).
  ],
) <tab-soup>

*Two-Tier Cascade Matrix & Gated Synergy (@tab-t2).* Across five Tier-2 backbones, `12L + 481 MB 14B-BI-16L` sits within *0.40%* of a `1.96 GB` vocab-pruned `Qwen3-4B-44.7K` reference (`94.55%` vs. `94.95%`) at one-quarter the footprint. On `dev10k_mini`, confidence-gated blending strictly beats 100% standalone `4B` replacement (`84.90%` vs. `83.00%`, `+1.90` pts; up to `85.20%` at $tau = 3.5$), confirming genuine two-tier ensemble synergy, while the `{的, 地, 得}` grammatical guard lifts `de_di_de_zai` from `93.0%` to *98.0%* on Dev (`96.0%` on Blind).

#figure(
  table(
    columns: (1.58fr, 0.50fr, 0.54fr, 0.62fr, 0.62fr, 0.78fr),
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 2.2pt, y: 3.1pt),
    toprule,
    [*Two-Tier Configuration*], [*T2 MB*], [*Esc.%*], [*Blind*], [*MRR*], [*p50*],
    midrule,
    [`BI-18L` Solo], [0], [0.0%], [92.28%], [0.9409], [148.7 ms],
    [`BI-18L` + `1.7B` ($tau=3.0$)], [984], [18.7%], [93.96%], [0.9525], [155.3 ms],
    [`BI-18L` + `4B` ($tau=3.0$)], [2,270], [18.7%], [94.36%], [0.9531], [147.0 ms],
    [`BI-12L` Solo (`SOUP-50`)], [0], [0.0%], [93.76%], [0.9505], [*91.9 ms*],
    [`BI-12L` Solo (+ DynEnt)], [0], [0.0%], [94.06%], [0.9530], [*91.9 ms*],
    [`BI-12L` + `14B-BI-16L`], [481], [14.8%], [94.36%], [0.9543], [93.4 ms],
    [*`BI-12L` + `16L` + DynEnt*], [*481*], [*14.5%*], [*94.55%*], [*0.9560*], [*93.4 ms*],
    [_Ref:_ `12L` + `4B-44.7K`], [_1,960_], [_14.8%_], [_94.95%_], [_0.9580_], [_104.6 ms_],
    bottomrule,
  ),
  placement: top,
  caption: [
    *Two-Tier Cascade Matrix on Blind Holdout-1010* (all guarded with `{的, 地, 得}`). `12L + 481 MB 14B-BI-16L` ($tau=2.2, alpha=0.45$) reaches *94.55%* (*MRR 0.9560*)—surpassing `18L + 2.27 GB 4B` at *4.7× smaller* Tier-2 footprint and *36% lower p50*.
  ],
) <tab-t2>



== Controlled Negative & Systems Probes (H1–H8)

Reporting negative experiments is essential to establish where our gains originate and where naive scaling fails on edge hardware. @tab-neg consolidates eight controlled probes spanning text Pinyin (H1–H6, H8):

#figure(
  table(
    columns: (2.15fr, 0.66fr, 0.82fr, 1.38fr),
    align: (left, right, right, left),
    stroke: none,
    inset: (x: 3.1pt, y: 2.9pt),
    toprule,
    [*Controlled Negative / Exploratory Probe*], [*Size*], [*Key Metric*], [*Diagnosis & Outcome*],
    midrule,
    [H1: End-to-end Pinyin$arrow.r$Char `BI-18L` (20M tok)], [190 MB], [#text(fill: rgb("#be123c"))[Regressed]], [Weak scheme/typo transfer; rejected],
    [H2: 40M 6-source `14B` Soft-KL + Soup (`BI-18L`)], [190 MB], [94.28% Dev], [Flat vs. `94.44%` baseline under PTQ],
    [H3: PTQ sweep (`e8_l4_g32` / `e8_l6` / `mlx8`)], [207–325 MB], [93.7–94.3%], [`+0.0%` Acc\@1 at `+135 MB`; `e8_l4` optimal],
    [H4: On-Policy `14B` Beam-DPO on `SOUP-50`], [140 MB], [92.2% win], [Tech `83.3%`, chat `-1.4%`; deferred],
    [H5: 8L Non-AR Pinyin Bi-Encoder (120K sent.)], [313 MB], [49.02% EM], [`89.5%` char; memorizes (`loss 0.03`), needs 1M+],
    [H6: 8L `14B` Bidir Listwise Judge (`4.85 ms`)], [313 / \~95 MB], [*32.6% rescue*], [`99.65%` val, `0.11%` reg on Dev; see H8],
    [H8: `1.7B 8L` Full-BPE Listwise Judge v6], [274 MB], [`+0` net (1.5K)], [Blind `-2`, `tail500` `+2`; discriminative ceiling],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Controlled Negative & Systems Probes (H1–H8).* H1–H6 establish `e8_l4` PTQ optimality, Beam-DPO register trade-offs, non-autoregressive P2C data hunger, and discriminative judge saturation near the 94% ceiling.
  ],
) <tab-neg>

- *H1–H3 (Single-Pass PTQ Ceiling on `BI-18L`)*: End-to-end P2C conditioning (H1) degraded typo/Shuangpin generalization relative to Bayesian factorization; scaling single-pass `14B` distillation to 40M tokens (H2) or upgrading block precision to 6-bit/8-bit (`+135 MB`, H3) yielded zero Acc\@1 gain, establishing that *progressive Born-Again QAT + `SNLM`*—not extra PTQ bits—unlocks the `BI-12L` jump.
- *H4 (On-Policy `14B` Beam-DPO)*: Fine-tuning `SOUP-50` for 500 steps with DPO @rafailov2023dpo (`beta = 0.12`) on `14B`-preferred vs. Tier-1-confused homophone pairs achieved `92.2%` pairwise win rate and boosted blind `tech_engineering` (`+3.33%` to *83.33%*) and `code_switch_mixed` (`+1.69%`), yet synthetic single-character contrast pairs slightly overfit `everyday_chat` (`-1.4%`), yielding `94.16%` overall vs. `94.36%` for clean `SOUP-50`.
- *H5 (Non-Autoregressive 8L Pinyin Bi-Encoder)*: Training an 8-layer Qwen3-derived encoder mapping 429 Pinyin syllables to 8,498 Hanzi characters on 120K sentences reached *89.46%* character accuracy, yet full-sentence exact match stalled at *49.02%* (`20%` on myopia probes) as training loss collapsed to `0.03`—quantifying an $approx 10 times$ data-efficiency gap versus Bayesian Route A.
- *H6 & H8 (Bidirectional Listwise Judge Saturation Near 94%)*: While an 8-layer `14B`-distilled bidirectional judge (`~95 MB` 4-bit, `4.85 ms`, H6) rescued *14/43 (32.6%)* of residual Dev failures, scaling the architecture to a `273.8 MB` `1.7B 8L` Full-BPE Judge v6 (H8) and testing strictly blind across `1,510` queries (`Blind-1010` + wild `tail500`, default fuzzy off) yielded `-2` on `Blind-1010` and `+2` on `tail500` (*+0 net*)—demonstrating that discriminative listwise judges saturate once Tier-1 `SOUP-50` approaches 94%, whereas generative QAT Tier-2 (`14B-BI-16L`) retains true world-knowledge headroom.

= Discussion & Limitations

*From End-to-End Generality to Bounded Edge Systems.* Pushing Chime across keyboard production workloads surfaced a unifying systems lesson: *decouple unconstrained generation from bounded structural tasks whenever possible*. Isolating phonetic/typo mechanics inside the Bayesian channel and monotone 3-tier recall preserves zero-shot scheme transfer, while `BI-12L SOUP-50 + SNLM` (`139.6 MB`) and `14B-BI-16L` QAT (`481.3 MB`, `0.0049 nats` gap) achieve `94.55%` blind accuracy (`4.7×` smaller than `4B`). Reusing the Tier-1 hidden state for preemptible post-commit heads (`EAGLE-1L`, `SmartPunct`) adds speculative continuation and punctuation at `<9.4 MB` of added weights with zero keystroke blocking. Extending the keyboard engine to stricter mobile extension memory envelopes (sub-60 MB iOS keyboard extensions with background CPU/AMX offload) remains an active direction.

*Local Privacy & Reproducibility.* Every inference stage—symbolic lattice, `BI-12L SNLM`, Multi-LoRA personalization, `EAGLE-1L` / `SmartPunct`, and `14B-BI-16L` Tier-2—executes 100% locally on Apple Silicon with zero telemetry or cloud round-trips. All code, training recipes, quantization scripts, and evaluation harnesses are publicly released at `github.com/tyrchen/chime`.

= Conclusion

Chime demonstrates that co-designing constrained inference, self-normalizing distillation, quantization-aligned adaptation, and bounded modular execution resolves the latency–memory–accuracy trilemma for client-side Pinyin typing. *Bayesian Route A beam search* with native Metal *`SNLM` sparse candidate gathering*, lossless transition-indexed caching (Proposition 1), calibrated channel priors with monotone 3-tier single-character exhaustiveness, *two-parent Born-Again 12-layer `SOUP-50` distillation* (`139.6 MB`), *Q4-manifold & `SNLM`-anchored Rank-Stacked Multi-LoRA* (`4.14 MB`, `7.60×` speedup), *shared-state `EAGLE-1L` & `SmartPunct` heads*, and a *481.3 MB `14B-BI-16L` Group-64 QAT Tier-2* achieve *94.06%* solo and *94.55%* Two-Tier accuracy on Blind Holdout-1010 (`MRR 0.9560`, `93.4 ms` p50, `13.1 ms/keystroke`), *96.26%* on Dev-1258, and *91.25% `Hit@5`* solo on Blind Holdout-10K.

#{
  set text(size: 7.9pt)
  set par(leading: 0.42em, spacing: 0.34em)
  bibliography("refs.bib", title: "References", style: "association-for-computing-machinery")
}
