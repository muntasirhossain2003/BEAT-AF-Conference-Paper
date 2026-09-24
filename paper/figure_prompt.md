# Prompts for regenerating the four paper figures with another AI

## Read this first

Only **Figure 1 (the framework)** is a schematic, so an image model may draw it.

**Figures 2, 3 and 4 are plots of measured data.** If an image model "draws" them it invents the
waveform, the probability stream, the 84 record points and the bar heights, and fabricated data in a
paper is misconduct rather than a style choice. Prompts B, C and D are therefore written for a coding
AI: each names the exact source file or record and every value that must appear, so the figure is
plotted from the analysis instead of imagined. If you do paste them into an image model anyway, the
tables in each prompt are the values it must reproduce exactly.

Every number in these prompts comes from `configs/beat_af.json` and `results/`. Do not let the model
round, rename or "improve" any of them.

---

## Errors found in `beat_af_framework_conference.pdf`

Fix these in whatever replaces it.

1. **The joint objective is wrong.** It shows four terms — State, RR, Events, Smoothness. The real
   objective has five, and "RR — rhythm consistency" does not exist; there is no RR loss. Two of the
   paper's distinctive terms are missing entirely:

   | term | what it is | weight |
   |---|---|---|
   | `L_state` | soft occupancy BCE | λ = 1 |
   | `L_tr` | focal onset / offset | λ = 1 |
   | `L_burden` | chunk burden Huber | λ = 0.2 |
   | `L_topo` | total-variation count | λ = 0.2 |
   | `L_smooth` | stable-region penalty | λ = 0.05 |

   The weights must be shown. Burden and topology are the terms the paper claims novelty for; dropping
   them and adding a loss that does not exist misrepresents the method.

2. **The decoder is wrong.** It shows `state → gate → AF` under the heading "gated transition prior".
   That terminology is invented. The decoder is a three-state machine — **non-AF → U → AF**, with a
   return path **AF → non-AF** — driven by the smoothed logit
   `s_t = α·s_{t−S} + (1−α)·logit p_cal_t` (α = 0.85), with entry confirmed over `K_on` = 2 decisions
   at `θ_on` = 0.7, exit over `K_off` = 2 at `θ_off` = 0.7, followed by `D_min` = 30 s suppression and
   `G_merge` merging.

3. **The GRU indices are wrong.** `h(t-1)` and `h(t)` imply a one-second step. The recurrence runs over
   windows at stride S = 5 s, so it is `h(t−S)`, `h(t)`.

4. **Calibration is missing.** Temperature scaling sits between the heads and the decoder; the decoder
   consumes the calibrated probability `p_cal`, which is why its equation names it.

5. **Minor.** The input does not say two leads; tensor shapes are absent (`(K, 2, 3840) → (K, 128)`);
   the encoder kernels `[15, 9, 7, 5]` and dropout 0.2 are not shown; the skip connection should note
   it becomes a 1×1 conv when the shape changes.

---

## Prompt A — Figure 1, framework (image model is fine)

> A flat vector schematic for a biomedical engineering conference paper. White background, no
> photographs, no 3-D, no drop shadows, thin clean outlines, generous white space, sans-serif labels.
> Landscape, roughly 7 units wide by 3 tall.
>
> Title at top left, bold: "BEAT-AF framework". At top right in small grey text, a legend:
> "solid: causal path — dashed: optional — dotted: supervision".
>
> A single left-to-right row of five stages, each with a small bold coloured heading above its box and
> a thick arrow of that colour leading to the next stage. Use one basic colour per stage and no red:
> blue, green, orange, purple, teal.
>
> 1. **input** (blue): a stack of three overlapping rounded rectangles holding a thin two-lead ECG
>    trace. Above: "K=12 windows, L=30 s, S=5 s". Below, a left-to-right arrow labelled
>    "past only, up to t". Underneath in small grey: "(K, 2, 3840)".
> 2. **encoder** (green): a box reading "residual CNN encoder / [32,64,96,128] / GAP → e_t".
>    Underneath in grey: "(K, 128)".
> 3. **temporal** (orange): a box titled "unidirectional GRU" containing two small linked cells
>    labelled "h(t−S)" and "h(t)" with an ellipsis before them, and the note
>    "hidden 128, no future windows".
> 4. **heads** (purple): three stacked small boxes, "state p_t", "onset p_on_t", "offset p_off_t",
>    fed by three arrows fanning out from the GRU.
> 5. **decoder** (teal): a box titled "causal state decoder" containing the equation
>    "s_t = α·s_{t−S} + (1−α)·logit p_cal_t" and a three-state machine drawn as three ellipses,
>    "non-AF" → "U" → "AF", with a return arrow from AF back to non-AF underneath. Small labels:
>    "g_on ≥ θ_on" on the forward arrow, "g_off ≥ θ_off, then D_min / G_merge" on the return arrow.
>    Below the box in bold teal: "episodes, onset/offset, burden".
>
> Below the input box, a green dashed box "RR branch (optional), g_φ(u_t)", with a dashed green arrow
> into it from the input and a dashed orange arrow out of it up into the GRU.
>
> Two wide panels along the bottom.
> **Left, green outline, white fill**, titled "residual CNN encoder", subtitle
> "one residual block, repeated 4 times: widths [32, 64, 96, 128], kernels [15, 9, 7, 5]", containing a
> chain of small boxes "conv k → GN → GELU → drop 0.2 → conv k → GN" ending in a ⊕, with a line looping
> under the chain into the ⊕ labelled "skip (1×1 conv when the shape changes)".
> **Right, brown outline, white fill**, titled "joint objective", listing five rows, each with a symbol
> on the left, a description in the middle and its weight right-aligned:
> L_state — soft occupancy BCE — λ = 1; L_tr — focal onset/offset — λ = 1; L_burden — chunk burden
> Huber — λ = 0.2; L_topo — total-variation count — λ = 0.2; L_smooth — stable-region penalty —
> λ = 0.05. A dotted brown arrow runs from the heads box down to this panel.
>
> Every arrow must start and end outside the boxes, never crossing one. No text may touch or cross a
> box border. Do not invent any loss term, state name or parameter that is not listed above.

---

## Prompt B — Figure 2, boundary-aware targets

**What it shows.** How one annotated AF episode becomes the three supervision signals the model is
trained on. Single-column figure, 3.6 × 3.35 inches, white background, three stacked panels sharing one
time axis.

**Data.** LTAFDB record 120, the isolated reference episode lasting 246 s — the first episode whose
duration is between 120 and 420 s with no other episode within 180 s on either side. Plot the window
index from 100 s before its onset to 100 s after its offset. Time axis in minutes, zero at the onset,
so the offset falls at +4.1 min.

**Parameters that must appear correctly.** Window length L = 30 s, stride S = 5 s, boundary half-width
δ_b = 30 s, Gaussian width σ_b = 10 s, stable band thresholds 0.1 and 0.9.

> Write matplotlib code that produces a single-column scientific figure, 3.6 × 3.35 inches, white
> background, with three vertically stacked panels that share one x-axis in minutes running from about
> −1.7 to +5.8, with 0 at the annotated onset of an AF episode and +4.1 at its offset. Draw thin
> vertical dashed lines at 0 and +4.1 through all three panels, labelled "onset" and "offset" once, at
> the top.
>
> **Top panel — RR tachogram.** Scatter or thin step line of RR interval in seconds against time, from
> the record's R-peaks. Inside the episode the intervals are visibly irregular and scattered over
> roughly 0.4 to 1.1 s; outside it they are regular and tightly clustered. Y-label "RR (s)".
>
> **Middle panel — soft occupancy target.** A single curve r_t against time, where r_t is the fraction
> of the 30 s window ending at t that the reference annotation marks as AF, so the curve rises smoothly
> from 0 to 1 over 30 s after the onset, sits at 1 through the episode, and falls back to 0 over 30 s
> after the offset. Shade the horizontal band r ≤ 0.1 and label it "stable non-AF", the band
> 0.1 < r < 0.9 and label it "transition", and the band r ≥ 0.9 and label it "stable AF", using three
> tints of one colour. Y-ticks at 0 and 1 only. Y-label "$r_t$".
>
> **Bottom panel — one-sided transition targets.** Two curves. $q^{on}_t$ is a Gaussian bump of width
> σ = 10 s that peaks at the onset and is **exactly zero everywhere before the onset**; $q^{off}_t$ is
> the same shape at the offset and is **exactly zero everywhere before the offset**. Draw $q^{on}$ as a
> solid line and $q^{off}$ dashed, in two different basic colours. This one-sidedness is the point of
> the panel: the targets never appear before the event they mark, so the task stays detection and never
> becomes forecasting. Y-ticks at 0 and 1 only. Y-label "$q_t$". X-label "time (min)".
>
> **Style for all three panels.** Arial bold throughout; tick labels 5.8 pt, axis titles 6.5 pt, inline
> annotations 5.2 pt. No top or right spine. Basic colours, no red. Y-axis labels horizontal and
> right-aligned rather than rotated, all three aligned at the same x offset so they form a clean column
> down the left edge. One legend per panel where needed, frameless, placed where it covers no data.
> Nothing may overlap a tick label or a panel border.

---

## Prompt C — Figure 3, novelty evidence

**What it shows.** The three measurements that carry the paper's claim, side by side. Double-column
figure, 7.16 × 2.75 inches, white background, three panels. Two methods throughout: **CNN-GRU**
(orange, circles) and **BEAT-AF** (teal, squares). No red anywhere.

**Panel (a) data** — from `results/figures/fig3a_tradeoff.csv`, decoder threshold sweep:

| method | threshold | episode sensitivity | false episodes / 24 h |
|---|---|---|---|
| CNN-GRU | 0.30 | 0.294 | 80.6 |
| CNN-GRU | 0.40 | 0.297 | 72.2 |
| CNN-GRU | 0.50 | 0.318 | 62.2 |
| CNN-GRU | 0.60 | 0.335 | 62.2 |
| CNN-GRU | 0.70 | 0.357 | 77.1 |
| CNN-GRU | 0.80 | 0.355 | 104.2 |
| CNN-GRU | 0.90 | 0.324 | 151.2 |
| BEAT-AF | 0.50 | 0.153 | 8.32 |
| BEAT-AF | 0.60 | 0.145 | 6.54 |
| BEAT-AF | 0.70 | 0.138 | 5.24 |
| BEAT-AF | 0.80 | 0.129 | 3.97 |
| BEAT-AF | 0.90 | 0.115 | 2.41 |

**Panel (b) data** — 84 records per method; CNN-GRU bias −2.69 pp, limits of agreement −39.6 to +34.2;
BEAT-AF bias −0.56 pp, limits −39.9 to +38.8.

**Panel (c) data** — fragmentation index by reference episode duration:

| duration group | CNN-GRU | BEAT-AF |
|---|---|---|
| 30–60 s | 0.096 | 0.001 |
| 1–5 min | 0.290 | 0.005 |
| 5–30 min | 0.945 | 0.034 |
| > 30 min | 18.37 | 1.32 |

> Write matplotlib code producing a double-column scientific figure, 7.16 × 2.75 inches, white
> background, with three panels side by side comparing two methods, CNN-GRU in orange and BEAT-AF in
> teal. No red. Each panel carries a bold left-aligned title, a small grey one-line subtitle directly
> underneath it explaining what a single marker means, and its **legend below the axes rather than
> inside the data area**, all three legends sitting on the same baseline.
>
> **Panel (a)** — title "(a)  alarms vs sensitivity", subtitle "one marker per decoder threshold; lower
> is better". Plot false episodes per 24 h on a logarithmic y-axis against episode sensitivity on a
> linear x-axis, one connected line per method through its own threshold points, circles for CNN-GRU
> and squares for BEAT-AF. The two methods form two widely separated clusters with empty space between
> them: that separation is the finding, so do not rescale, crop or bridge it. X-label "episode
> sensitivity", y-label "false episodes / 24 h". Legend below: two entries in one row.
>
> **Panel (b)** — title "(b)  burden agreement", subtitle "one marker per record; dashed: 95% LoA".
> A Bland–Altman plot of record-level AF burden: x is the mean of predicted and reference burden in
> percent, spanning 0 to 100; y is predicted minus reference in percentage points, spanning about −100
> to +100. One small semi-transparent marker per record for each method, overlaid. For each method draw
> a solid horizontal line at its bias and dashed horizontal lines at bias ± 1.96 SD, in that method's
> colour. Put a thin grey line at y = 0 behind everything. Label the three BEAT-AF lines inside the
> right edge of the axes with small grey text: "+1.96 SD", "bias", "−1.96 SD". X-label "mean burden
> (%)", y-label "predicted − reference (pp)". Legend below, two rows, each naming the method and its
> bias in pp.
>
> **Panel (c)** — title "(c)  fragmentation by duration", subtitle "extra episodes per reference
> episode". Grouped bars, four duration categories on the x-axis labelled "30-60 s", "1-5 min",
> "5-30 min", "> 30 min", two bars per category. Logarithmic y-axis, because the values span 0.001 to
> 18.4 and a linear axis erases everything but the last group; floor the plotted value at 0.001 so that
> a near-zero bar is still a visible stub. Print each bar's value above it to two decimals. X-label
> "reference episode duration", y-label "fragmentation index (log)". Legend below: two entries in one
> row.
>
> **Style for all three.** Arial bold; tick labels 6.4 pt, axis titles 7.4 pt, panel titles 7.6 pt,
> subtitles 5.9 pt in grey, bar value labels 5.8 pt. No top or right spines. Leave enough horizontal
> space between panels that no y-axis label, tick or inline annotation of one panel touches its
> neighbour.

---

## Prompt D — Figure 4, representative record timeline

**What it shows.** A full day of one recording, with both methods decoded against the reference, so a
reader can see the difference the paper measures. Double-column figure, 7.16 × 3.35 inches, white
background, five stacked panels sharing one x-axis in hours.

**Which record, and why.** LTAFDB record **10**, chosen by a reproducible rule, not by eye: the record
with the **median** improvement in false episodes per 24 h between the two methods. State that rule in
the caption — a reviewer will ask.

**The numbers for record 10.** 25.57 valid hours; 16 reference episodes; CNN-GRU decodes **26**
episodes, BEAT-AF decodes **9**; reference burden 66.98%, CNN-GRU 64.68% (−2.30 pp), BEAT-AF 67.01%
(+0.03 pp); false episodes per 24 h 23.5 against 6.6; fragmentation 1.31 against 0.00.

> Write matplotlib code producing a double-column scientific figure, 7.16 × 3.35 inches, white
> background, with five stacked panels of unequal height sharing one x-axis in hours from 0 to about
> 25.6. Two methods throughout, CNN-GRU in orange and BEAT-AF in teal, each keeping its colour in every
> row. No red.
>
> **Row 1, short** — the reference rhythm as a single thin horizontal ribbon along the row, filled dark
> gold where the annotation marks AF and left blank elsewhere. Y-label "reference AF".
>
> **Row 2** — the CNN-GRU calibrated probability $p_t$ as a thin line, y from 0 to 1 with ticks at 0 and
> 1 only. Directly beneath the axes, outside the plotting area, a thin bar showing that method's decoded
> episodes as filled blocks. Y-label "CNN-GRU, $p_t$", and a small label "episodes" beside the bar.
>
> **Row 3** — the same for BEAT-AF. The visual contrast between rows 2 and 3 is the point of the figure:
> 26 decoded blocks against 9.
>
> **Row 4** — cumulative AF burden over the recording: the reference as a thick neutral line, each
> method as a thinner coloured line. Y-label "cumulative burden".
>
> **Row 5, short** — the running burden error of each method, predicted minus reference in percentage
> points, with a thin grey line at zero. Y-label "burden error (pp)". X-label "time (h)".
>
> **Style.** Arial bold; tick labels 5.8 pt, axis titles 6 pt, inline labels 5.2 pt. No top or right
> spines. Every y-axis label horizontal and right-aligned, and all five aligned at the same x offset so
> they form a clean column down the left edge — none may rotate, wrap or collide with a tick. A single
> shared legend below the bottom panel, frameless, naming the reference and the two methods. The episode
> bars must sit outside the probability axes, never drawn on top of the curves.
