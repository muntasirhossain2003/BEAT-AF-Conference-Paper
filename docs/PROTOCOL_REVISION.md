# Protocol revision record (blueprint Sec. 8.4: "Any revision must be documented with date and rationale")

## Revision 1 — 18 September 2026

**Trigger.** Internal run v1 completed. The Sec. 8.5 training diagnostics fired
"high transition count and fragmentation: increase stable-region smoothness or decoder persistence"
in 61 of 75 training units, and every method showed false episodes per 24 h two to three orders of
magnitude above the Table 3 target.

**Cause.** Implementation defect in the Sec. 8.4 selection rule. Step 1 discards configurations with
validation episode sensitivity below 0.90 for episodes of at least 2 min. No configuration reached that
floor, and the implementation then fell back to keeping *only* the highest-sensitivity candidates before
applying steps 2-5. Because the floor was never met, every decoder tuning and every search step selected
the most sensitive, and therefore most fragmenting, operating point.

**Changes.**

1. **Selection rule (defect fix).** A discard step that would remove every candidate is not binding; the
   remaining steps (minimize false episodes per 24 h, then burden MAE, then fragmentation, then the
   smaller model) now decide. Configurations that detect no episode at all remain unselectable.
2. **Comparator for Sec. 9 relative improvements.** The "strongest fair causal baseline" is the
   encoder-matched CNN-GRU state model, as required by Sec. 3.3 ("holds the window encoder approximately
   constant") and Sec. 5.11 ("encoder capacity should be matched between the CNN-GRU baseline and
   BEAT-AF"). Revision 1's fallback had selected the RR-rule baseline, which is not a fair comparator.
   All baselines remain reported in Table II.
3. **Epoch selection.** The blueprint does not specify the early-stopping criterion, epoch count or steps
   per epoch. v1 stopped on validation window state loss and produced 2-3 epoch models. Epoch selection
   now uses the Sec. 8.4 rule on decoded validation episodes, which is the blueprint's own validation
   selection criterion, with `min_epochs = 5`, `patience = 4`, `max_epochs = 20` and 600 steps per epoch.

**Scope.** The whole nested cross-validation, including the inner search, is re-run, because the v1
hyperparameter selections (loss weights, decoder persistence, smoothness) were made with the defective
rule. The dataset audit, caches and cross-validation splits are unchanged.

### Amendment, 19 September 2026 — relaxation ladder for the Sec. 8.4 sensitivity floor

The first candidates of the re-run showed that removing the unreachable floor entirely lets step 2 select
configurations that simply predict less (validation episode sensitivity 0.055-0.084 at 0.19-0.81 false
episodes per 24 h). Step 1 exists precisely to prevent that, so the floor is now relaxed one rung at a time
(0.85, 0.80, ... 0.05) to the highest level any configuration attains, and steps 2-5 are applied inside that
set. Sensitivity is therefore still protected first, as the rule intends. If a configuration ever reaches
0.90, the rule behaves exactly as written in the blueprint.

**Zero-shot status.** The revision is driven by internal diagnostics and a code defect, not by inspection
of external results. AFDB and NSRDB were evaluated once under v1; they are evaluated again under the
corrected protocol. This repetition must be declared in the manuscript: the external evaluation is no
longer a single untouched look, and the v1 external numbers are retained in `results_v1_defective_selection/`
for transparency.
