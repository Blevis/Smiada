# Team E handoff: status for 2 Dec (Blevis absent)

Gjergj, Sejbi: everything for the hand-in is finished and sits at the **repo root** on `main`. Your job tomorrow is to check it, fill in the paper-prediction slips, and present. **Don't change any results.**

## 1. The result in one sentence

**On the 200 test applicants, our tuned logistic regression costs exactly as much as the checking-account rule (104 vs 104), and the F1 difference is not distinguishable from 0. We did not beat the baseline.**

| Test set (200 rows, 60 bad) | F1 (bad) | Total cost | Missed bad · rejected good |
|---|---|---|---|
| Always good | 0 | 300 [240, 360] | 60 · 0 |
| Rule: `checking_status` < 200 DM (incl. overdrawn) | 0.600 [0.506, 0.688] | 104 [75, 135] | 9 · 59 |
| **Model: balanced L2 LR, C ≈ 0.066, t = 0.36** | 0.582 [0.491, 0.663] | **104 [78, 132]** | 7 · 69 |
| Model at t = 0.50 (fixed in advance, for F1 only) | 0.627 [0.531, 0.711] | 108 [76, 143] | 13 · 43 |

Paired gaps, model minus rule, over the same 200 rows:

| Gap (model − rule) | Value [95% range] |
|---|---|
| Cost, t = 0.36 | 0 [−30, +27] |
| F1, t = 0.36 | −0.018 [−0.074, +0.045] |
| F1, t = 0.50 | +0.027 [−0.046, +0.100] |

All three ranges include 0.

**Why CV said "18% cheaper" and test says "tie"** (expect this question):
- The model held up: cost per applicant was 0.51 in CV and 0.52 on test.
- The rule did *better* on these 200 rows than in CV (0.52 vs 0.62 per applicant).
- The CV gap, scaled to 200 rows, is about −23, which sits inside the test range [−30, +27]. 60 bad applicants are too few to confirm a gap that small.
- Honest wording: "at least as good as the rule, possibly a bit cheaper, but the test set gives no evidence that it is better."

## 2. What is in the repo (hand-in = root)

| File | What it is |
|---|---|
| `data/raw/credit-g.csv` | cached dataset; the notebook loads only this |
| `notebook.ipynb` | the full record, objectives 0–7, all outputs saved |
| `poster.pdf` | one landscape A3 page, in the spec's frame |
| `shared/setup_cell.py` | shared setup + helpers (`%run` it in scratch work) |
| `shared/make_poster.py` | regenerates `poster.pdf`; numbers copied from the notebook, no data loaded |
| `docs/paper_predictions.md` | slips for the paper predictions (see section 4) |
| `execution_plan.md` | the original plan; root layout is now the agreed hand-in |

Gjergj: your PR `gjergj-models` is already integrated into `notebook.ipynb`. **Close it, don't merge it.** Merging would add `notebook_with_gjergj.ipynb` and `gjergj_cells.py` to the hand-in.

## 3. Checks to do tomorrow morning (15 min)

1. `git pull` on `main`. Make sure `poster.pdf` and `docs/` are there; if not, Blevis hasn't pushed yet.
2. Open `notebook.ipynb`. The outputs are already saved, so you don't need to run anything to present.
3. Optional: wifi off, **Kernel → Restart & Run All**. It must finish without errors and print **exactly** the numbers above, because the split, CV and bootstrap all use seed 42.
   - This re-runs the test cell, but nothing above the freeze changes, so it reproduces the same single result rather than giving a second look.
   - If any number differs, **stop**. Don't edit anything; message Blevis. A different sklearn version is the likely cause; we used 1.9.1.
4. **Don't edit anything above the "Freeze" cell, or the freeze cell itself.** Changing the model or threshold after seeing the test result would make the result an overestimate, which is the one thing the spec forbids.
5. Typos in markdown are fine to fix. If you change the poster text, edit `shared/make_poster.py` and run `python shared/make_poster.py` from the repo root. Or rebuild it in Canva with the same text; keep the frame and the numbers.

## 4. Paper predictions

Print `docs/paper_predictions.md`. Each of you fills in your own slip **by hand**: expected baseline F1(bad) and expected best-model F1(bad).
- If you wrote numbers down on 30 Nov, copy those.
- If not, write what you remember and tick "written after the results were known". Don't present a backfilled guess as a blind one.
- Blevis's slip: leave it blank unless he sends his numbers.

Hand the slips to the instructor. Use the table at the bottom of that file if they ask "how close were you?"

## 5. Presentation: who answers what

Blevis's two questions move to Gjergj, since he built the pipeline and the threshold. All answers are written out in full in notebook section 7.

| Question | Who | Short answer |
|---|---|---|
| 1. What does your baseline score, and how much did you beat it by, give or take? | **Gjergj** (was Blevis) | Rule: F1 0.600 [0.51, 0.69], cost 104. Model: F1 0.582, cost 104. Gaps 0 [−30, +27] cost, −0.02 [−0.07, +0.05] F1. **We didn't beat it**; every range includes 0. Then the "why CV said 18%" explanation from section 1 above. |
| 2. How did you split, and how do you know nothing leaked? | **Gjergj** (was Blevis) | Stratified 80/20, seed 42. All choices (rule, model, hyper-parameters, threshold) made by 5-fold CV on the 800 training rows. Encoders and scalers live inside a `Pipeline`. One cell touches the test set, after a freeze cell whose asserts check the frozen model matches what CV picked. Both thresholds were fixed before that cell ran. |
| 3. Show one case where the model is badly wrong. Why? | **Sejbi** | Row 190: a 54-year-old homeowner with no checking account and ≥ 1,000 DM in savings, approved at P(bad) = 0.16, who defaulted (cost 5). "No checking" is the model's strongest *good* signal (12% bad in training). Nothing in the 20 columns flags them, and the rule approves them too. Backup: row 435, which the rule catches and the model misses (small, short loan outvotes the checking warning). |
| 4. What did you try that did not work? | **Gjergj** | Untuned LR scored below the rule (CV F1 0.49 vs 0.56). The RBF SVM was no better than linear. The CV cost gain came almost entirely from the threshold, and it didn't survive to test. Lesson: one column holds most of the signal. |
| 5. If someone used this tomorrow, what should worry them? | **Sejbi** | 1,000 historical German loans; wide ranges; not better than an auditable rule; sensitive columns as inputs (dropping them changes CV cost by +19 [−18, +55], not measurable, so drop them); probabilities are not calibrated (balanced weights); the 5:1 cost is an assumption; very large loans get extreme scores. |

Likely follow-up: **"Why is your threshold 0.36, not 1/6?"** Gjergj:
- 1/6 is the cost-optimal threshold for calibrated probabilities.
- `class_weight="balanced"` inflates the odds of *bad* by 0.7/0.3 ≈ 2.33.
- So the optimal odds become 0.2 × 2.33 = 0.47, which is P ≈ 0.32. The CV sweep found 0.36, close to that.

## 6. If something breaks

- `FileNotFoundError` for the CSV: you're not running from the repo root.
- `ModuleNotFoundError`: you need numpy, pandas, scikit-learn and matplotlib, and nothing else.
- An assert fails in the freeze cell: CV picked something different from what was frozen (different sklearn version). Don't "fix" it by editing the freeze. Present the saved outputs and mention the version.
