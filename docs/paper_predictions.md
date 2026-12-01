# Paper predictions — Team E, Project 4 (German Credit)

The spec asks every team, **before training anything**, to write two numbers on paper, fold it and give it to the instructor:
the expected **baseline** score and the expected **best-model** score. Our metric is **F1 on the "bad" class** (did not repay).

Print this page, cut along the dashed lines, and each person fills in their own slip by hand.

> **Honesty note.** The real results are now known, and they're listed at the bottom of this page. If you wrote your numbers down before training (30 Nov), copy those exact numbers. If you didn't, write what you remember predicting and tick the "written after the results were known" box. A backfilled guess presented as a blind prediction defeats the purpose of the exercise.

---

### Slip 1 — Blevis

| | My prediction |
|---|---|
| Baseline F1 (bad): checking-account rule | ____________ |
| Best-model F1 (bad) | ____________ |
| Date written | ____________ |
| ☐ Written before training  ☐ Written after the results were known | |

Signature: ______________________

✂ - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

### Slip 2 — Gjergj

| | My prediction |
|---|---|
| Baseline F1 (bad): checking-account rule | ____________ |
| Best-model F1 (bad) | ____________ |
| Date written | ____________ |
| ☐ Written before training  ☐ Written after the results were known | |

Signature: ______________________

✂ - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

### Slip 3 — Sejbi

| | My prediction |
|---|---|
| Baseline F1 (bad): checking-account rule | ____________ |
| Best-model F1 (bad) | ____________ |
| Date written | ____________ |
| ☐ Written before training  ☐ Written after the results were known | |

Signature: ______________________

✂ - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

## For the presentation: predictions vs what happened

Fill in the left columns from the slips; the right columns are the real test-set results (`notebook.ipynb`, section 5).

| Person | Predicted baseline F1 | Predicted model F1 | Actual baseline F1 (rule) | Actual model F1 (t = 0.36) |
|---|---|---|---|---|
| Blevis | | | 0.600 [0.506, 0.688] | 0.582 [0.491, 0.663] |
| Gjergj | | | 0.600 [0.506, 0.688] | 0.582 [0.491, 0.663] |
| Sejbi | | | 0.600 [0.506, 0.688] | 0.582 [0.491, 0.663] |

For reference, the always-good baseline scores F1 = 0. At the pre-declared t = 0.50 the model scores F1 0.627 [0.531, 0.711].

The spec says most teams overestimate the model and underestimate the baseline. Check whether we did: compare each prediction with the actual number, and note whether the gap is bigger than the range.
