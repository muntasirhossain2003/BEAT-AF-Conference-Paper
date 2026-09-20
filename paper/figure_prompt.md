# Prompt for generating the graphical overview (Fig. 1) with an image model

Paste the prompt below into Nano Banana / Gemini image generation. Two reference images help a lot:
attach the two example figures you showed (the EEG sleep-staging figure and the EEG/HAR methodology
figure) and say "match this visual style".

---

## Prompt

> A clean scientific methodology figure for a biomedical engineering conference paper, in the style of
> the attached reference images: a tall white poster-style diagram divided into four horizontal bands,
> each band labelled with a vertical coloured tab on the far left, thin rounded rectangular cards inside
> each band, and bold coloured arrows flowing left to right between the cards. Flat vector style, white
> background, no photographs, no 3-D, no drop shadows, thin clean outlines, generous white space.
>
> **Band 1, blue, labelled "DATA".** A two-channel ECG waveform drawn as a thin dark-blue line, one
> stretch irregular and one regular. An arrow leads to a card listing preprocessing steps. An arrow
> leads to a stack of three overlapping rounded rectangles representing sliding time windows, with a
> left-to-right arrow underneath meaning "past only". An arrow leads to a small line plot showing a
> trapezoid-shaped curve with two narrow peaks beside it.
>
> **Band 2, green, labelled "MODEL".** A card showing stacked convolution blocks, an arrow to a card
> showing three small linked boxes in a chain (a recurrent unit), an arrow to a card with three small
> stacked output boxes, and an arrow to a card listing five loss terms.
>
> **Band 3, orange, labelled "DECODE".** A small state machine of three ellipses connected left to
> right with a return arrow underneath, an arrow to a card listing episode metrics, and two small line
> and bar charts on the right.
>
> **Band 4, teal, labelled "EVALUATE".** A 5x5 grid of small squares with the diagonal highlighted
> (cross-validation folds), an arrow to a card about external testing, and an arrow to a small results
> table with two numeric columns.
>
> Colour scheme: blue #1f77b4, green #2ca02c, orange #ff7f0e, teal #00868b, on white. Bold sans-serif
> (Arial) headings in the band colour. Portrait orientation, roughly 7 by 8 inches, print quality.

---

## Important cautions

1. **Image models garble text.** Ask for the layout and the shapes, then either request very few words
   or plan to overlay the real labels yourself (Inkscape, PowerPoint, Illustrator). For a paper, wrong
   or nonsense text in a figure is worse than no text.
2. **Never let the model invent numbers.** The results table in band 4 must carry the real values:

   | Metric | CNN-GRU | BEAT-AF |
   |---|---|---|
   | Window AUROC | 0.967 | 0.973 |
   | False episodes / 24 h | 90.0 | 6.5 |
   | Fragmentation | 1.69 | 0.11 |
   | Burden MAE (pp) | 8.15 | 7.77 |
   | NSRDB median FE24 | 13.79 | 0.00 |

3. **Keep the data panels real.** The ECG traces, the target curves, the trade-off plot and the ceiling
   bars in `results/figures/fig_overview.pdf` are plotted from the actual analysis. If the generated
   figure replaces them with drawn look-alikes, the figure is an illustration, not a result: say so in
   the caption, or paste the real panels over the generated layout.
4. **Resolution.** Ask for the largest size available and export to PDF or 600-dpi PNG before placing it
   in LaTeX, otherwise it will look soft next to the vector figures.

## What the paper currently expects

`\includegraphics[width=0.86\textwidth]{figures/fig_overview.pdf}` in `beat_af.tex`. Drop the generated
file in `paper/figures/` under that name (or change the filename in the `\includegraphics` line) and it
will be used without any other edit.
