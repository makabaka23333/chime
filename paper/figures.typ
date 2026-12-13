// Pure-vector publication figures for Chime Paper v4 (zero raster bitmaps).

#let ink = rgb("#18181b")
#let muted = rgb("#52525b")
#let faint = rgb("#a1a1aa")
#let border-col = rgb("#d4d4d8")
#let bg-soft = rgb("#f8fafc")
#let teal = rgb("#0f4c5c")
#let teal-soft = rgb("#e6f2f5")
#let blue = rgb("#1d4ed8")
#let blue-soft = rgb("#eff6ff")
#let amber = rgb("#b45309")
#let amber-soft = rgb("#fef3c7")
#let crimson = rgb("#be123c")
#let crimson-soft = rgb("#ffe4e6")
#let emerald = rgb("#047857")
#let emerald-soft = rgb("#ecfdf5")
#let violet = rgb("#6d28d9")
#let violet-soft = rgb("#f5f3ff")

#let arch-box(title, subtitle, body, fill-c, stroke-c) = box(
  width: 100%,
  fill: fill-c,
  stroke: 0.8pt + stroke-c,
  radius: 5pt,
  inset: (x: 6.2pt, y: 5.2pt),
)[
  #set par(justify: false, leading: 0.42em)
  #set text(hyphenate: false)
  #text(size: 7.7pt, weight: "bold", fill: stroke-c)[#title]
  #if subtitle != "" [
    #h(2.2pt)
    #text(size: 6.2pt, fill: muted)[(#subtitle)]
  ]
  #v(2.4pt)
  #text(size: 6.9pt, fill: ink)[#body]
]

#let fig-architecture() = block(
  width: 100%,
  stroke: 0.6pt + border-col,
  radius: 6pt,
  inset: 8.5pt,
  fill: white,
)[
  #set par(justify: false, leading: 0.42em)
  #show raw: set text(font: ("PT Mono", "JetBrains Mono NL", "DejaVu Sans Mono"), size: 0.89em)
  #grid(
    columns: (0.96fr, 9pt, 1.40fr, 9pt, 1.38fr, 9pt, 1.16fr),
    align: (left + horizon, center + horizon, left + horizon, center + horizon, left + horizon, center + horizon, left + horizon),
    arch-box(
      "1. Fast Path",
      "< 0.8 ms · mmap",
      [
        • `CHIMED02` lattice (19.7 MB)\
        • Full / Shuangpin / fuzzy\
        • 4 motor-typo operators\
        • Instant Frame-0 candidates\
        • Stage-1 proposals $cal(P)_1$
      ],
      teal-soft,
      teal,
    ),
    text(size: 10pt, weight: "bold", fill: teal)[$arrow.r$],
    arch-box(
      "2. Tier-1 Route A + SNLM",
      "139.6 MB · BI-12L SOUP-50",
      [
        • Syllable-sync `TokenPinyinIndex` (36K)\
        • Sparse *SNLM* row gather ($M << |V|$)\
        • Exact BPE `logaddexp` + lossless cache\
        • Dynamic personal spans + code-switch\
        • Q4/SNLM-anchored Multi-LoRA (4.1 MB)
      ],
      blue-soft,
      blue,
    ),
    text(size: 10pt, weight: "bold", fill: blue)[$arrow.r$],
    arch-box(
      "3. Shared Heads & QAT T2",
      "Async + 14.5% Gate",
      [
        • Shared-$h_t$ `EAGLE-1L` continuation (8.3 MB)\
        • Shared-$h_t$ `SmartPunct` MLP (1.1 MB)\
        • Optional `14B-BI-16L` QAT (481 MB)\
        • Margin gate ($Delta s < 2.2$) + `{的, 地, 得}`\
        • Single batched `[5, L]` Metal pass
      ],
      violet-soft,
      violet,
    ),
    text(size: 10pt, weight: "bold", fill: violet)[$arrow.r$],
    arch-box(
      "4. Native Metal Runtime",
      "Zero-Copy Lattice + GPU",
      [
        • Fused QKV/GateUp (`-84` dispatches)\
        • Fused Metal `GEMM` kernels\
        • `mmap CHIMED02` (19.7 MB)\
        • SNLM sparse row gather\
        • 100% offline Apple Silicon
      ],
      emerald-soft,
      emerald,
    ),
  )
  #v(5.2pt)
  #block(
    width: 100%,
    fill: amber-soft,
    stroke: (thickness: 0.6pt, paint: amber, dash: "dashed"),
    radius: 4pt,
    inset: (x: 8pt, y: 4.2pt),
  )[
    #set par(justify: true, leading: 0.42em)
    #text(size: 6.95pt, fill: ink)[
      *Unified Mixed-Precision & Representation Sharing*: Across 12L Tier-1 (`e8_l4`, 139.6 MB) and 16L Tier-2 (`14B-BI-16L`, 481.3 MB), protecting tied embeddings while aggressively quantizing transformer blocks to 4 bits preserves rare-token fidelity and collapses the 4-bit KL gap 20× to `0.0049 nats`. Reusing Tier-1's $h_t$ powers preemptible `EAGLE-1L` and `SmartPunct` heads with zero keystroke blocking.
    ]
  ]
]

#let fig-evolution-and-pareto() = {
  set par(justify: false, leading: 0.42em)
  show raw: set text(font: ("PT Mono", "JetBrains Mono NL", "DejaVu Sans Mono"), size: 0.89em)
  grid(
    columns: (1.06fr, 0.94fr),
    gutter: 11pt,

    // Panel (a): Multi-Generation Accuracy Trajectory (v0.8 -> v0.17.0)
    block(
      width: 100%,
      stroke: 0.6pt + border-col,
      radius: 5pt,
      inset: 8pt,
      fill: white,
    )[
      #align(center)[
        #text(size: 7.5pt, weight: "bold", fill: ink)[(a) End-to-End Top-1 Accuracy Across Architectures (%)]
      ]
      #v(4pt)
      #let w = 220pt
      #let h = 118pt
      #let ymin = 62.0
      #let ymax = 99.0
      #let nsteps = 7.0
      #align(center)[
        #box(width: w + 28pt, height: h + 28pt)[
          #for (val, lbl) in ((65.0, "65"), (70.0, "70"), (75.0, "75"), (80.0, "80"), (85.0, "85"), (90.0, "90"), (95.0, "95")) {
            let y = h - ((val - ymin) / (ymax - ymin)) * h
            place(dx: 24pt, dy: y, line(length: w, stroke: 0.4pt + rgb("#e4e4e7")))
            place(dx: 0pt, dy: y - 4pt, box(width: 20pt, align(right, text(size: 6.2pt, fill: muted)[#lbl])))
          }
          // Vertical divider: Stage-2 Rerank -> Route A
          #let x_routea = 24pt + (1.5 / nsteps) * w
          #place(dx: x_routea, dy: 0pt, line(end: (0pt, h), stroke: (thickness: 0.65pt, paint: amber, dash: "dashed")))
          #place(dx: x_routea + 2.5pt, dy: 2.5pt, text(size: 5.5pt, fill: amber, weight: "bold")[Route A])

          // Vertical divider: BI-12L SNLM era
          #let x_v17 = 24pt + (5.5 / nsteps) * w
          #place(dx: x_v17, dy: 0pt, line(end: (0pt, h), stroke: (thickness: 0.65pt, paint: teal, dash: "dashed")))
          #place(dx: x_v17 + 2.5pt, dy: 2.5pt, text(size: 5.5pt, fill: teal, weight: "bold")[SNLM+QAT])

          // Axes
          #place(dx: 24pt, dy: 0pt, line(end: (0pt, h), stroke: 0.7pt + ink))
          #place(dx: 24pt, dy: h, line(length: w, stroke: 0.7pt + ink))

          #let labels = ("6L\nRerank", "8L\nRerank", "8L\nRoute A", "28L\nDistill", "BI-18L\nCache", "18L\n+4B", "BI-12L\nSNLM", "12L\n+16L")
          #for i in range(0, 8) {
            let x = 24pt + (i / nsteps) * w
            place(dx: x - 13.5pt, dy: h + 3pt, box(width: 27pt, align(center, text(size: 5.3pt, fill: muted)[#labels.at(i)])))
          }

          // Dev-1258 (blue dashed)
          #let dev = ((0, 85.85), (1, 89.51), (2, 91.49), (3, 93.16), (4, 95.31), (5, 95.63), (6, 95.31), (7, 96.10))
          // Blind Holdout-1010 (emerald solid)
          #let h1k = ((0, 71.39), (1, 75.84), (2, 83.66), (3, 90.00), (4, 92.28), (5, 94.36), (6, 94.06), (7, 94.55))
          // Blind Holdout-10K (violet solid, solo v0.17 12L = 82.07%)
          #let h10k = ((1, 66.45), (2, 75.31), (3, 79.70), (4, 81.55), (5, 84.58), (6, 82.07))

          #for i in range(0, dev.len() - 1) {
            let (x1i, v1) = dev.at(i)
            let (x2i, v2) = dev.at(i + 1)
            place(line(
              start: (24pt + (x1i / nsteps) * w, h - ((v1 - ymin) / (ymax - ymin)) * h),
              end: (24pt + (x2i / nsteps) * w, h - ((v2 - ymin) / (ymax - ymin)) * h),
              stroke: (thickness: 1.1pt, paint: blue, dash: "densely-dashed"),
            ))
          }
          #for (xi, v) in dev {
            place(dx: 24pt + (xi / nsteps) * w - 1.8pt, dy: h - ((v - ymin) / (ymax - ymin)) * h - 1.8pt, rect(width: 3.6pt, height: 3.6pt, fill: blue))
          }

          #for i in range(0, h1k.len() - 1) {
            let (x1i, v1) = h1k.at(i)
            let (x2i, v2) = h1k.at(i + 1)
            place(line(
              start: (24pt + (x1i / nsteps) * w, h - ((v1 - ymin) / (ymax - ymin)) * h),
              end: (24pt + (x2i / nsteps) * w, h - ((v2 - ymin) / (ymax - ymin)) * h),
              stroke: 1.5pt + emerald,
            ))
          }
          #for (xi, v) in h1k {
            place(dx: 24pt + (xi / nsteps) * w - 2.0pt, dy: h - ((v - ymin) / (ymax - ymin)) * h - 2.0pt, circle(radius: 2.0pt, fill: emerald))
          }

          #for i in range(0, h10k.len() - 1) {
            let (x1i, v1) = h10k.at(i)
            let (x2i, v2) = h10k.at(i + 1)
            place(line(
              start: (24pt + (x1i / nsteps) * w, h - ((v1 - ymin) / (ymax - ymin)) * h),
              end: (24pt + (x2i / nsteps) * w, h - ((v2 - ymin) / (ymax - ymin)) * h),
              stroke: 1.4pt + violet,
            ))
          }
          #for (xi, v) in h10k {
            place(dx: 24pt + (xi / nsteps) * w - 1.9pt, dy: h - ((v - ymin) / (ymax - ymin)) * h - 1.9pt, circle(radius: 1.9pt, fill: violet))
          }

          // Clean non-overlapping legend labels
          #place(dx: 108pt, dy: h - ((98.0 - ymin) / (ymax - ymin)) * h - 1pt, text(size: 5.8pt, weight: "bold", fill: blue)[Dev-1258 (96.26% / 96.10%)])
          #place(dx: 106pt, dy: h - ((88.6 - ymin) / (ymax - ymin)) * h, text(size: 5.8pt, weight: "bold", fill: emerald)[Blind-1010 (94.55% record)])
          #place(dx: 108pt, dy: h - ((75.0 - ymin) / (ymax - ymin)) * h, text(size: 5.8pt, weight: "bold", fill: violet)[Blind-10K (84.58% / 82.07% solo)])
        ]
      ]
    ],

    // Panel (b): Accuracy–Latency–Size Pareto Leap on Blind Holdout-1010
    block(
      width: 100%,
      stroke: 0.6pt + border-col,
      radius: 5pt,
      inset: 8pt,
      fill: white,
    )[
      #align(center)[
        #text(size: 7.5pt, weight: "bold", fill: ink)[(b) Blind-1010 Pareto Frontier (Acc\@1 vs. p50 Latency)]
      ]
      #v(4pt)
      #let w = 196pt
      #let h = 118pt
      #let xmin = 80.0
      #let xmax = 258.0
      #let ymin = 89.0
      #let ymax = 96.0
      #align(center)[
        #box(width: w + 28pt, height: h + 28pt)[
          // Grid
          #for (val, lbl) in ((90.0, "90"), (91.0, "91"), (92.0, "92"), (93.0, "93"), (94.0, "94"), (95.0, "95"), (96.0, "96")) {
            let y = h - ((val - ymin) / (ymax - ymin)) * h
            place(dx: 24pt, dy: y, line(length: w, stroke: 0.4pt + rgb("#e4e4e7")))
            place(dx: 0pt, dy: y - 4pt, box(width: 20pt, align(right, text(size: 6.2pt, fill: muted)[#lbl])))
          }
          #for (xv, lbl) in ((90.0, "90"), (130.0, "130"), (170.0, "170"), (210.0, "210"), (250.0, "250")) {
            let x = 24pt + ((xv - xmin) / (xmax - xmin)) * w
            place(dx: x, dy: 0pt, line(end: (0pt, h), stroke: 0.35pt + rgb("#f1f5f9")))
            place(dx: x - 10pt, dy: h + 3pt, box(width: 20pt, align(center, text(size: 6.0pt, fill: muted)[#lbl])))
          }
          #place(dx: 24pt, dy: h + 15pt, box(width: w, align(center, text(size: 6.2pt, fill: ink)[Blind Holdout-1010 Median Latency p50 (ms) — lower is faster])))

          // Axes
          #place(dx: 24pt, dy: 0pt, line(end: (0pt, h), stroke: 0.7pt + ink))
          #place(dx: 24pt, dy: h, line(length: w, stroke: 0.7pt + ink))

          // Subtle v0.17 fast-zone band
          #place(dx: 24.5pt, dy: 0.5pt, rect(width: 26pt, height: h - 1pt, fill: emerald-soft))

          // Helper coordinates: (x_ms, y_acc)
          #let p_v14   = (240.0, 90.00)
          #let p_v15   = (148.7, 92.28)
          #let p_17b   = (155.3, 93.96)
          #let p_4b    = (147.0, 94.36)
          #let p_12l   = (91.9,  94.06)
          #let p_16l   = (93.4,  94.55)
          #let p_4bref = (104.6, 94.95)

          // Connect v0.17 frontier line
          #place(line(
            start: (24pt + ((p_12l.at(0) - xmin) / (xmax - xmin)) * w, h - ((p_12l.at(1) - ymin) / (ymax - ymin)) * h),
            end: (24pt + ((p_16l.at(0) - xmin) / (xmax - xmin)) * w, h - ((p_16l.at(1) - ymin) / (ymax - ymin)) * h),
            stroke: 1.4pt + emerald,
          ))
          #place(line(
            start: (24pt + ((p_16l.at(0) - xmin) / (xmax - xmin)) * w, h - ((p_16l.at(1) - ymin) / (ymax - ymin)) * h),
            end: (24pt + ((p_4bref.at(0) - xmin) / (xmax - xmin)) * w, h - ((p_4bref.at(1) - ymin) / (ymax - ymin)) * h),
            stroke: (thickness: 1.0pt, paint: muted, dash: "dotted"),
          ))

          // Horizontal tie arrow from v0.16 + 4B (2.27 GB) to v0.17 + 16L (481 MB)
          #place(line(
            start: (24pt + ((p_4b.at(0) - xmin) / (xmax - xmin)) * w - 4.5pt, h - ((p_4b.at(1) - ymin) / (ymax - ymin)) * h),
            end: (24pt + ((p_16l.at(0) - xmin) / (xmax - xmin)) * w + 4.5pt, h - ((p_16l.at(1) - ymin) / (ymax - ymin)) * h),
            stroke: (thickness: 0.9pt, paint: teal, dash: "densely-dashed"),
          ))
          // Leader line from top-left label down to v0.17 + 16L dot
          #place(line(
            start: (24pt + ((93.4 - xmin) / (xmax - xmin)) * w, h - ((95.42 - ymin) / (ymax - ymin)) * h),
            end: (24pt + ((93.4 - xmin) / (xmax - xmin)) * w, h - ((94.62 - ymin) / (ymax - ymin)) * h),
            stroke: 0.7pt + teal,
          ))

          // Plot points
          #let plot-pt(pt, r, col) = {
            let x = 24pt + ((pt.at(0) - xmin) / (xmax - xmin)) * w
            let y = h - ((pt.at(1) - ymin) / (ymax - ymin)) * h
            place(dx: x - r, dy: y - r, circle(radius: r, fill: col, stroke: 0.5pt + white))
          }
          #plot-pt(p_v14, 3.0pt, rgb("#94a3b8"))
          #plot-pt(p_v15, 3.0pt, rgb("#64748b"))
          #plot-pt(p_17b, 3.5pt, blue)
          #plot-pt(p_4b,  4.2pt, crimson)
          #plot-pt(p_4bref, 3.5pt, muted)
          #plot-pt(p_12l, 3.4pt, emerald)
          #plot-pt(p_16l, 3.9pt, teal)

          // Clean non-overlapping labels
          #place(dx: 24pt + ((83.0 - xmin) / (xmax - xmin)) * w, dy: h - ((95.92 - ymin) / (ymax - ymin)) * h, text(size: 5.6pt, weight: "bold", fill: teal)[12L + 16L QAT (481 MB · 94.55%)])
          #place(dx: 24pt + ((111.0 - xmin) / (xmax - xmin)) * w, dy: h - ((95.22 - ymin) / (ymax - ymin)) * h, text(size: 5.3pt, fill: muted)[Ref: 12L + 4B-44K (1.96 GB)])
          #place(dx: 24pt + ((154.0 - xmin) / (xmax - xmin)) * w, dy: h - ((94.60 - ymin) / (ymax - ymin)) * h, text(size: 5.4pt, weight: "bold", fill: crimson)[18L + 4B (2.27 GB T2)])
          #place(dx: 24pt + ((161.0 - xmin) / (xmax - xmin)) * w, dy: h - ((93.96 - ymin) / (ymax - ymin)) * h - 1pt, text(size: 5.4pt, fill: blue)[18L + 1.7B (984 MB T2)])
          #place(dx: 24pt + ((100.0 - xmin) / (xmax - xmin)) * w, dy: h - ((94.34 - ymin) / (ymax - ymin)) * h, text(size: 4.9pt, weight: "bold", fill: teal)[-36% p50 · 4.7×])
          #place(dx: 24pt + ((97.5 - xmin) / (xmax - xmin)) * w, dy: h - ((93.72 - ymin) / (ymax - ymin)) * h, text(size: 5.5pt, weight: "bold", fill: emerald)[BI-12L SNLM Solo (94.06%)])
          #place(dx: 24pt + ((154.0 - xmin) / (xmax - xmin)) * w, dy: h - ((92.48 - ymin) / (ymax - ymin)) * h, text(size: 5.4pt, fill: ink)[BI-18L (190 MB)])
          #place(dx: 24pt + ((172.0 - xmin) / (xmax - xmin)) * w, dy: h - ((90.22 - ymin) / (ymax - ymin)) * h, text(size: 5.4pt, fill: muted)[28L Distill (257 MB)])
        ]
      ]
    ],
  )
}

// Pure-vector Multi-LoRA Scaling + Q4-Manifold Transfer chart for Section 5.
#let fig-scaling-and-transfer() = {
  set par(justify: false, leading: 0.42em)
  show raw: set text(font: ("PT Mono", "JetBrains Mono NL", "DejaVu Sans Mono"), size: 0.89em)
  grid(
    columns: (1fr, 1fr),
    gutter: 12pt,
    // Panel (a): K = 0..6 Adapter Scaling Latency
    block(
      width: 100%,
      stroke: 0.6pt + border-col,
      radius: 5pt,
      inset: 8pt,
      fill: white,
    )[
      #align(center)[
        #text(size: 7.5pt, weight: "bold", fill: ink)[(a) 6-Candidate Latency (ms) vs. Mounted LoRAs ($K$)]
      ]
      #v(4pt)
      #let w = 205pt
      #let h = 112pt
      #align(center)[
        #box(width: w + 28pt, height: h + 22pt)[
          #for (val, lbl) in ((0.0, "0"), (3.0, "3"), (6.0, "6"), (9.0, "9"), (12.0, "12")) {
            let y = h - (val / 12.0) * h
            place(dx: 24pt, dy: y, line(length: w, stroke: 0.4pt + rgb("#e4e4e7")))
            place(dx: 0pt, dy: y - 4pt, box(width: 20pt, align(right, text(size: 6.2pt, fill: muted)[#lbl])))
          }
          #let y10 = h - (10.0 / 12.0) * h
          #place(dx: 24pt, dy: y10, line(length: w, stroke: (thickness: 0.7pt, paint: amber, dash: "dashed")))
          #place(dx: 28pt, dy: y10 - 9pt, text(size: 5.9pt, fill: amber, weight: "bold")[10 ms perceptual budget])

          #place(dx: 24pt, dy: 0pt, line(end: (0pt, h), stroke: 0.7pt + ink))
          #place(dx: 24pt, dy: h, line(length: w, stroke: 0.7pt + ink))

          #let unfused = ((0, 1.411), (1, 2.907), (2, 4.494), (3, 5.973), (4, 7.525), (5, 9.143), (6, 10.741))
          #let fused   = ((0, 1.405), (1, 2.948), (2, 2.981), (3, 3.050), (4, 3.030), (5, 3.106), (6, 3.105))
          #let batched = ((0, 0.846), (1, 1.216), (2, 1.340), (3, 1.357), (4, 1.375), (5, 1.403), (6, 1.413))

          #for k in range(0, 7) {
            let x = 24pt + (k / 6.0) * w
            place(dx: x - 3pt, dy: h + 4pt, text(size: 6.2pt, fill: muted)[#str(k)])
          }
          #place(dx: 24pt, dy: h + 13pt, box(width: w, align(center, text(size: 6.5pt, fill: ink)[Mounted Rank-8 Adapters ($K$)])))

          #for i in range(0, 6) {
            let (k1, v1) = unfused.at(i)
            let (k2, v2) = unfused.at(i + 1)
            place(line(start: (24pt + (k1 / 6.0) * w, h - (v1 / 12.0) * h), end: (24pt + (k2 / 6.0) * w, h - (v2 / 12.0) * h), stroke: 1.3pt + crimson))
          }
          #for (k, v) in unfused {
            place(dx: 24pt + (k / 6.0) * w - 2.0pt, dy: h - (v / 12.0) * h - 2.0pt, circle(radius: 2.0pt, fill: crimson))
          }

          #for i in range(0, 6) {
            let (k1, v1) = fused.at(i)
            let (k2, v2) = fused.at(i + 1)
            place(line(start: (24pt + (k1 / 6.0) * w, h - (v1 / 12.0) * h), end: (24pt + (k2 / 6.0) * w, h - (v2 / 12.0) * h), stroke: (thickness: 1.1pt, paint: blue, dash: "densely-dashed")))
          }
          #for (k, v) in fused {
            place(dx: 24pt + (k / 6.0) * w - 1.9pt, dy: h - (v / 12.0) * h - 1.9pt, rect(width: 3.8pt, height: 3.8pt, fill: blue))
          }

          #for i in range(0, 6) {
            let (k1, v1) = batched.at(i)
            let (k2, v2) = batched.at(i + 1)
            place(line(start: (24pt + (k1 / 6.0) * w, h - (v1 / 12.0) * h), end: (24pt + (k2 / 6.0) * w, h - (v2 / 12.0) * h), stroke: 1.5pt + emerald))
          }
          #for (k, v) in batched {
            place(dx: 24pt + (k / 6.0) * w - 2.1pt, dy: h - (v / 12.0) * h - 2.1pt, circle(radius: 2.1pt, fill: emerald))
          }

          #place(dx: 48pt, dy: 24pt, text(size: 5.9pt, weight: "bold", fill: crimson)[Unfused Sequential (10.74 ms)])
          #place(dx: 88pt, dy: h - (3.11 / 12.0) * h - 10.5pt, text(size: 5.9pt, weight: "bold", fill: blue)[Rank-Stacked Only (3.11 ms)])
          #place(dx: 56pt, dy: h - (1.41 / 12.0) * h + 4.5pt, text(size: 5.9pt, weight: "bold", fill: emerald)[Batched KV + Rank-Stacked (1.41 ms, 7.60×)])
        ]
      ]
    ],

    // Panel (b): FP16 Zero-Shot vs Q4-Manifold Aligned LoRA Scale Curves
    block(
      width: 100%,
      stroke: 0.6pt + border-col,
      radius: 5pt,
      inset: 8pt,
      fill: white,
    )[
      #align(center)[
        #text(size: 7.5pt, weight: "bold", fill: ink)[(b) Classical Validation NLL (nats) vs. LoRA Scale ($gamma$)]
      ]
      #v(4pt)
      #let w = 205pt
      #let h = 112pt
      #let ymin = 5.66
      #let ymax = 6.16
      #align(center)[
        #box(width: w + 30pt, height: h + 22pt)[
          #let sx1 = 26pt + 0.40 * w
          #let sx2 = 26pt + 0.75 * w
          #place(dx: sx1, dy: 0pt, rect(width: sx2 - sx1, height: h, fill: emerald-soft))
          #place(dx: sx1 + 4pt, dy: 4pt, text(size: 5.8pt, weight: "bold", fill: emerald)[Calibrated router zone])

          #for (val, lbl) in ((5.70, "5.70"), (5.80, "5.80"), (5.90, "5.90"), (6.00, "6.00"), (6.10, "6.10")) {
            let y = h - ((val - ymin) / (ymax - ymin)) * h
            place(dx: 26pt, dy: y, line(length: w, stroke: 0.4pt + rgb("#e4e4e7")))
            place(dx: 0pt, dy: y - 4pt, box(width: 22pt, align(right, text(size: 6.1pt, fill: muted)[#lbl])))
          }

          #let ybase = h - ((6.041 - ymin) / (ymax - ymin)) * h
          #place(dx: 26pt, dy: ybase, line(length: w, stroke: (thickness: 0.6pt, paint: muted, dash: "dotted")))
          #place(dx: 30pt, dy: ybase - 9pt, text(size: 5.8pt, fill: muted)[4-bit Base ($gamma = 0$: 6.041)])

          #place(dx: 26pt, dy: 0pt, line(end: (0pt, h), stroke: 0.7pt + ink))
          #place(dx: 26pt, dy: h, line(length: w, stroke: 0.7pt + ink))

          #for (g, lbl) in ((0.0, "0.0"), (0.2, "0.2"), (0.4, "0.4"), (0.6, "0.6"), (0.8, "0.8"), (1.0, "1.0")) {
            let x = 26pt + g * w
            place(dx: x - 5pt, dy: h + 4pt, text(size: 6.2pt, fill: muted)[#lbl])
          }
          #place(dx: 26pt, dy: h + 13pt, box(width: w, align(center, text(size: 6.5pt, fill: ink)[Effective Adapter Scale ($gamma$)])))

          #let pts_fp16 = ((0.0, 6.0410), (0.2, 5.8973), (0.35, 5.8719), (0.5, 5.8694), (0.65, 5.8911), (0.8, 5.9523), (1.0, 6.1165))
          #let pts_q4   = ((0.0, 6.0410), (0.2, 5.8545), (0.35, 5.7972), (0.5, 5.7595), (0.65, 5.7399), (0.8, 5.7521), (1.0, 5.8427))

          #for i in range(0, pts_fp16.len() - 1) {
            let (g1, n1) = pts_fp16.at(i)
            let (g2, n2) = pts_fp16.at(i + 1)
            place(line(start: (26pt + g1 * w, h - ((n1 - ymin) / (ymax - ymin)) * h), end: (26pt + g2 * w, h - ((n2 - ymin) / (ymax - ymin)) * h), stroke: (thickness: 1.2pt, paint: blue, dash: "densely-dashed")))
          }
          #for (g, n) in pts_fp16 {
            place(dx: 26pt + g * w - 1.9pt, dy: h - ((n - ymin) / (ymax - ymin)) * h - 1.9pt, rect(width: 3.8pt, height: 3.8pt, fill: blue))
          }

          #for i in range(0, pts_q4.len() - 1) {
            let (g1, n1) = pts_q4.at(i)
            let (g2, n2) = pts_q4.at(i + 1)
            place(line(start: (26pt + g1 * w, h - ((n1 - ymin) / (ymax - ymin)) * h), end: (26pt + g2 * w, h - ((n2 - ymin) / (ymax - ymin)) * h), stroke: 1.5pt + emerald))
          }
          #for (g, n) in pts_q4 {
            place(dx: 26pt + g * w - 2.1pt, dy: h - ((n - ymin) / (ymax - ymin)) * h - 2.1pt, circle(radius: 2.1pt, fill: emerald))
          }

          #place(dx: 26pt + 0.76 * w, dy: 9pt, text(size: 5.7pt, weight: "bold", fill: crimson)[FP16 overshoot\ (6.117 at $gamma=1$)])
          #place(dx: 26pt + 0.27 * w, dy: h - ((5.8694 - ymin) / (ymax - ymin)) * h - 11pt, text(size: 5.8pt, weight: "bold", fill: blue)[FP16 Zero-Shot (5.869)])
          #place(dx: 26pt + 0.34 * w, dy: h - ((5.7399 - ymin) / (ymax - ymin)) * h + 5.5pt, text(size: 5.9pt, weight: "bold", fill: emerald)[Q4-Aligned Min: 5.740 ($-0.301$)])
        ]
      ]
    ],
  )
}

// NEW Figure for v3: (a) 14B-BI-16L 4-bit QAT Collapse of Quantization Gap, (b) Shared-State Predictive Heads
#let fig-qat-and-heads() = {
  set par(justify: false, leading: 0.42em)
  show raw: set text(font: ("PT Mono", "JetBrains Mono NL", "DejaVu Sans Mono"), size: 0.89em)
  grid(
    columns: (1.02fr, 0.98fr),
    gutter: 11pt,

    // Panel (a): 14B -> BI-16L Two-Phase BF16 -> 4-bit QAT KL Curves
    block(
      width: 100%,
      stroke: 0.6pt + border-col,
      radius: 5pt,
      inset: 8pt,
      fill: white,
    )[
      #align(center)[
        #text(size: 7.5pt, weight: "bold", fill: ink)[(a) `14B` $arrow.r$ `BI-16L` (481 MB): 4-bit QAT Gap Collapse (Val KL)]
      ]
      #v(4pt)
      #let w = 206pt
      #let h = 112pt
      #let xmin = 1900.0
      #let xmax = 4100.0
      #let ymin = 0.86
      #let ymax = 1.14
      #align(center)[
        #box(width: w + 30pt, height: h + 24pt)[
          // Phase 2 QAT shaded zone
          #let xqat = 26pt + ((3200.0 - xmin) / (xmax - xmin)) * w
          #place(dx: xqat, dy: 0pt, rect(width: 26pt + w - xqat, height: h, fill: emerald-soft))
          #place(dx: xqat, dy: 0pt, line(end: (0pt, h), stroke: (thickness: 0.75pt, paint: emerald, dash: "dashed")))
          #place(dx: xqat + 3pt, dy: 3pt, text(size: 5.5pt, weight: "bold", fill: emerald)[Phase 2: Group-64\ 4-bit Affine QAT])

          #for (val, lbl) in ((0.90, "0.90"), (0.95, "0.95"), (1.00, "1.00"), (1.05, "1.05"), (1.10, "1.10")) {
            let y = h - ((val - ymin) / (ymax - ymin)) * h
            place(dx: 26pt, dy: y, line(length: w, stroke: 0.4pt + rgb("#e4e4e7")))
            place(dx: 0pt, dy: y - 4pt, box(width: 22pt, align(right, text(size: 6.1pt, fill: muted)[#lbl])))
          }
          #place(dx: 26pt, dy: 0pt, line(end: (0pt, h), stroke: 0.7pt + ink))
          #place(dx: 26pt, dy: h, line(length: w, stroke: 0.7pt + ink))

          #for (st, lbl) in ((2000.0, "2.0k"), (2500.0, "2.5k"), (3000.0, "3.0k"), (3500.0, "3.5k"), (4000.0, "4.0k")) {
            let x = 26pt + ((st - xmin) / (xmax - xmin)) * w
            place(dx: x - 10pt, dy: h + 3.5pt, box(width: 20pt, align(center, text(size: 6.1pt, fill: muted)[#lbl])))
          }
          #place(dx: 26pt, dy: h + 13.5pt, box(width: w, align(center, text(size: 6.4pt, fill: ink)[Distillation Step (Online `Qwen3-14B-Base` Teacher)])))

          #let bf16 = ((2000.0, 1.0026), (2500.0, 0.9416), (3000.0, 0.9024), (3500.0, 0.9121), (4000.0, 0.9063))
          #let q4   = ((2000.0, 1.1035), (2500.0, 1.0350), (3000.0, 1.0010), (3500.0, 0.9258), (4000.0, 0.9112))

          // BF16 line (blue dashed)
          #for i in range(0, bf16.len() - 1) {
            let (s1, v1) = bf16.at(i)
            let (s2, v2) = bf16.at(i + 1)
            place(line(
              start: (26pt + ((s1 - xmin) / (xmax - xmin)) * w, h - ((v1 - ymin) / (ymax - ymin)) * h),
              end: (26pt + ((s2 - xmin) / (xmax - xmin)) * w, h - ((v2 - ymin) / (ymax - ymin)) * h),
              stroke: (thickness: 1.2pt, paint: blue, dash: "densely-dashed"),
            ))
          }
          #for (s, v) in bf16 {
            place(dx: 26pt + ((s - xmin) / (xmax - xmin)) * w - 1.9pt, dy: h - ((v - ymin) / (ymax - ymin)) * h - 1.9pt, rect(width: 3.8pt, height: 3.8pt, fill: blue))
          }

          // 4-bit QAT line (crimson -> emerald)
          #for i in range(0, q4.len() - 1) {
            let (s1, v1) = q4.at(i)
            let (s2, v2) = q4.at(i + 1)
            let col = if i >= 2 { emerald } else { crimson }
            place(line(
              start: (26pt + ((s1 - xmin) / (xmax - xmin)) * w, h - ((v1 - ymin) / (ymax - ymin)) * h),
              end: (26pt + ((s2 - xmin) / (xmax - xmin)) * w, h - ((v2 - ymin) / (ymax - ymin)) * h),
              stroke: 1.5pt + col,
            ))
          }
          #for i in range(0, q4.len()) {
            let (s, v) = q4.at(i)
            let col = if i >= 3 { emerald } else { crimson }
            place(dx: 26pt + ((s - xmin) / (xmax - xmin)) * w - 2.1pt, dy: h - ((v - ymin) / (ymax - ymin)) * h - 2.1pt, circle(radius: 2.1pt, fill: col))
          }

          // Gap callouts at 3000 and 4000
          #let x3k = 26pt + ((3000.0 - xmin) / (xmax - xmin)) * w
          #place(line(
            start: (x3k, h - ((1.0010 - ymin) / (ymax - ymin)) * h + 2pt),
            end: (x3k, h - ((0.9024 - ymin) / (ymax - ymin)) * h - 2pt),
            stroke: 0.8pt + crimson,
          ))
          #place(dx: x3k - 52pt, dy: h - ((0.992 - ymin) / (ymax - ymin)) * h, text(size: 5.6pt, weight: "bold", fill: crimson)[Pre-QAT gap:\ +0.0986 nats])

          #place(dx: 26pt + ((2030.0 - xmin) / (xmax - xmin)) * w, dy: h - ((1.124 - ymin) / (ymax - ymin)) * h, text(size: 5.7pt, weight: "bold", fill: crimson)[4-bit Eval (e4_l4)])
          #place(dx: 26pt + ((2000.0 - xmin) / (xmax - xmin)) * w, dy: h - ((0.916 - ymin) / (ymax - ymin)) * h, text(size: 5.7pt, weight: "bold", fill: blue)[BF16 Teacher-KL])
          #place(dx: xqat + 4pt, dy: h - ((0.892 - ymin) / (ymax - ymin)) * h, text(size: 5.7pt, weight: "bold", fill: emerald)[Final gap: 0.0049 nats (20×)])
        ]
      ]
    ],

    // Panel (b): Shared-State Predictive Heads (EAGLE-1L vs Medusa + SmartPunct F1)
    block(
      width: 100%,
      stroke: 0.6pt + border-col,
      radius: 5pt,
      inset: 8pt,
      fill: white,
    )[
      #align(center)[
        #text(size: 7.5pt, weight: "bold", fill: ink)[(b) Shared-State Heads: `EAGLE-1L` & `SmartPunctHead` (%)]
      ]
      #v(3.5pt)
      #let rows = (
        ("EAGLE-1L Top-5", 80.36, emerald, "8.3 MB · +28.5%"),
        ("Medusa-4H Top-5", 51.89, rgb("#94a3b8"), "4.0 MB baseline"),
        ("EAGLE-1L Top-1", 53.51, teal, "+21.3% vs 32.2%"),
        ("Punct: NONE F1", 96.45, blue, "1.1 MB · <0.2 ms"),
        ("Punct: ？ F1", 73.95, violet, "Question"),
        ("Punct: ， / 。 F1", 64.59, violet, "64.6 / 63.1%"),
        ("Punct: 、 F1", 53.43, violet, "Enumeration"),
      )
      #let barw = 88pt
      #box(width: 100%)[
        #for (name, val, col, note) in rows {
          grid(
            columns: (58pt, barw + 2pt, 54pt),
            align: (right + horizon, left + horizon, left + horizon),
            column-gutter: 4pt,
            text(size: 5.9pt, fill: ink)[#name],
            box(width: barw, height: 9.2pt, fill: bg-soft, radius: 2pt)[
              #place(dx: 0pt, dy: 1.0pt, rect(width: (val / 100.0) * barw, height: 7.2pt, radius: 1.5pt, fill: col))
            ],
            text(size: 5.6pt, weight: "semibold", fill: muted)[#note],
          )
          v(2.4pt)
        }
        #v(2pt)
        #align(center)[
          #box(fill: bg-soft, stroke: 0.4pt + border-col, radius: 3pt, inset: (x: 5pt, y: 2.5pt))[
            #text(size: 5.6pt, fill: ink)[
              Both heads reuse Tier-1's 12L hidden state $h_t$ asynchronously (0 ms typing cost)
            ]
          ]
        ]
      ]
    ],
  )
}
