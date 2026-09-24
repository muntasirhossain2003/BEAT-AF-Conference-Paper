# Prompts for regenerating the four paper figures with another AI

## Read this first

Only **Figure 1 (the framework)** is a schematic, so an image model may draw it.

**Figures 1b, 2 and 3 are plots of measured data.** If an image model "draws" them it invents the
waveform, the probability stream, the 84 record points and the bar heights. Putting fabricated data in
a paper is misconduct, not a style choice. For those three, give the prompt to a *coding* AI and have
it write matplotlib code that reads the files named below. Prompts B, C and D are written that way.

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

## Prompt B — Figure 1b, boundary-aware targets (coding AI)

> Write matplotlib code producing a single-column figure, 3.6 × 3.35 inches, white background, three
> stacked panels sharing one time axis in minutes, for one annotated AF episode.
>
> Data: load LTAFDB record 120 through this repository's `RecordStore`, take the isolated reference
> episode of 246 s (duration between 120 and 420 s, no other episode within 180 s), and plot the window
> index rows from 100 s before its onset to 100 s after its offset.
>
> Panel 1: the RR tachogram from the record's R-peaks, visibly irregular inside the episode.
> Panel 2: the soft occupancy target r_t, with the stable and transition bands shaded.
> Panel 3: the one-sided onset and offset targets q_on and q_off, each exactly zero before its own
> boundary.
>
> Style: Arial bold throughout; tick labels 5.8 pt, axis titles 6.5 pt; no top or right spines; basic
> colours, no red; y-axis labels horizontal and right-aligned so they never rotate into the ticks;
> legends outside the data area. Mark the annotated onset and offset with thin vertical lines across
> all three panels.

---

## Prompt C — Figure 2, representative record timeline (coding AI)

> Write matplotlib code producing a double-column figure, 7.16 × 3.35 inches, white background, five
> stacked panels sharing a time axis in hours, for one full ~24 h LTAFDB record.
>
> Choose the record by a reproducible rule, not by eye: the record with the **median** improvement in
> false episodes per 24 h between the baseline and BEAT-AF. State the rule in the caption.
>
> Rows, top to bottom: (1) the reference rhythm as a thin ribbon; (2) the baseline calibrated
> probability with its decoded episodes drawn as a bar underneath; (3) the BEAT-AF calibrated
> probability with its decoded episodes likewise; (4) the cumulative burden estimate of both methods
> against the reference; (5) the running burden error.
>
> Style: white background, Arial bold, tick labels 5.8 pt, axis titles 6 pt, basic colours and no red;
> the two methods keep one colour each across every row. Y-axis labels horizontal, right-aligned,
> aligned with one another at a fixed x offset so they form a clean column. One shared legend below the
> last panel. No label may overlap a tick, and the episode bars must sit outside the probability axes,
> not on top of the curves.

---

## Prompt D — Figure 3, novelty evidence (coding AI)

> Write matplotlib code producing a double-column figure, 7.16 × 2.75 inches, white background, three
> panels side by side, comparing "CNN-GRU" (orange) against "BEAT-AF" (teal). No red.
>
> Each panel has a bold left-aligned title and a small grey one-line subtitle under it explaining what
> a marker means. Each panel's legend sits **below** its axes, not inside the data area.
>
> (a) "alarms vs sensitivity", subtitle "one marker per decoder threshold; lower is better".
>     Read `results/figures/fig3a_tradeoff.csv`; plot `fe24` against `episode_sensitivity`, one line per
>     method, circles for the baseline and squares for BEAT-AF. Logarithmic y-axis.
> (b) "burden agreement", subtitle "one marker per record; dashed: 95% LoA". A Bland–Altman plot of
>     record-level AF burden: x is the mean of predicted and reference burden in percent, y is
>     predicted minus reference in percentage points, one marker per record for each method, a solid
>     line at each method's bias and dashed lines at bias ± 1.96 SD, labelled "+1.96 SD", "bias",
>     "−1.96 SD" inside the right edge. The legend below must carry each method's bias.
> (c) "fragmentation by duration", subtitle "extra episodes per reference episode". Grouped bars of the
>     fragmentation index by reference episode duration, categories "30-60 s", "1-5 min", "5-30 min",
>     "> 30 min", logarithmic y-axis so near-zero bars stay visible, each bar labelled with its value to
>     two decimals.
>
> Style: Arial bold, tick labels 6.4 pt, axis titles 7.4 pt, titles 7.6 pt, subtitles 5.9 pt grey; no
> top or right spines. Nothing may overlap between neighbouring panels.
