# Gjergj — cells for notebook.ipynb. Each '# %%' block is one cell, in order.
# Sections 3 + 4 replace the '3 · Models' and '4 · Tuning' TODO cells;
# the last 4 blocks replace the 'Extension' TODO cell.

# %% [markdown]
# ## 3 · Models
#
# Three candidates, every one wrapped in a `Pipeline` with `make_pre()` so one-hot encoding and scaling are refit inside each CV training fold:
#
# - **A, plain logistic regression:** default L2 penalty, `C = 1`, no class weights. The simplest linear model, and the reference for whether tuning helps.
# - **B, regularised logistic regression:** grid over L1 vs L2 penalty, strength `C` (12 values from 0.001 to 100) and `class_weight` (`None` or `"balanced"`). L1 can switch off one-hot columns that do not help; `"balanced"` makes a missed bad applicant count about 2.3× more during fitting, which matters because only 30% are bad.
# - **C, RBF SVM:** grid over `C` × `gamma` × `class_weight`. It can bend the decision boundary where LR cannot, so it tests whether the problem needs a non-linear model.
#
# All tuning uses `GridSearchCV(scoring="f1", cv=cv)` on the 800 training rows, the same 5 folds as the baselines, so every number in the comparison table is from the same splits.

# %%
from IPython.display import display
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV

# sklearn >= 1.8 replaces penalty="l1"/"l2" with l1_ratio=1/0; same models, new spelling.
NEW_LR_API = tuple(int(v) for v in SKLEARN_VERSION.split(".")[:2]) >= (1, 8)
PENALTY_GRID = {"clf__l1_ratio": [0.0, 1.0]} if NEW_LR_API else {"clf__penalty": ["l2", "l1"]}
print("sklearn", SKLEARN_VERSION)

# --- Model A: plain logistic regression ---
model_a = Pipeline([("pre", make_pre()), ("clf", LogisticRegression(max_iter=1000))])

# --- Model B: regularised logistic regression ---
grid_b = GridSearchCV(
    Pipeline([("pre", make_pre()),
              ("clf", LogisticRegression(solver="liblinear", max_iter=1000))]),
    param_grid={**PENALTY_GRID,
                "clf__C": np.logspace(-3, 2, 12),
                "clf__class_weight": [None, "balanced"]},
    scoring="f1", cv=cv, n_jobs=-1)
grid_b.fit(X_train, y_train)

# --- Model C: RBF SVM (tuned on its own predictions; probabilities added later only if chosen) ---
grid_c = GridSearchCV(
    Pipeline([("pre", make_pre()), ("clf", SVC(kernel="rbf"))]),
    param_grid={"clf__C": [0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.01, 0.1],
                "clf__class_weight": [None, "balanced"]},
    scoring="f1", cv=cv, n_jobs=-1)
grid_c.fit(X_train, y_train)

print("B best:", grid_b.best_params_, f"CV F1 {grid_b.best_score_:.3f}")
print("C best:", grid_c.best_params_, f"CV F1 {grid_c.best_score_:.3f}")

# %%
# Same 5 folds for everything, so rows are directly comparable (at default threshold 0.5).
candidates = {
    "always good": always_good,
    rule_name: rule,
    "A: plain LR": model_a,
    "B: tuned LR": grid_b.best_estimator_,
    "C: tuned RBF SVM": grid_c.best_estimator_,
}
model_table = pd.DataFrame({name: cv_summary(m, X_train, y_train)
                            for name, m in candidates.items()}).T
model_table.round(3)

# %%
# Unweighted vs balanced, each at its own best C/penalty: shows why class_weight matters here.
res_b = pd.DataFrame(grid_b.cv_results_)
wt = (res_b.assign(weight=res_b["params"].map(lambda p: str(p["clf__class_weight"])))
          .sort_values("mean_test_score", ascending=False)
          .groupby("weight").head(1)
          [["weight", "param_clf__C", "mean_test_score", "std_test_score"]])
wt.rename(columns={"mean_test_score": "CV F1 mean", "std_test_score": "CV F1 std"}).round(3)

# %% [markdown]
# **Reading the table.** All rows are at the default 0.5 threshold, which is not yet what we will use (section 4 moves it). The tuned rows carry a small optimistic bias: their hyper-parameters were picked as the best of 48 (B) or 24 (C) combinations on these same folds. The fold std is the uncertainty to compare gaps against.

# %% [markdown]
# ## 4 · Model choice and cost-optimal threshold
#
# **Choice rule (decided before looking):** highest mean CV F1(bad); if the tuned LR and the SVM are within one CV std of each other, take LR: it is simpler, and its coefficients can be read off in the failure analysis.

# %%
f1_b, sd_b = model_table.loc["B: tuned LR", ["CV F1 mean", "CV F1 std"]]
f1_c, sd_c = model_table.loc["C: tuned RBF SVM", ["CV F1 mean", "CV F1 std"]]
if f1_c - f1_b > max(sd_b, sd_c):
    chosen_name = "C: tuned RBF SVM"
    # SVC has no reliable predict_proba of its own: Platt-scale it with internal CV.
    best = CalibratedClassifierCV(grid_c.best_estimator_, method="sigmoid", cv=5, ensemble=False)
else:
    chosen_name = "B: tuned LR"
    best = grid_b.best_estimator_
print(f"B {f1_b:.3f} ± {sd_b:.3f} | C {f1_c:.3f} ± {sd_c:.3f}  ->  chosen: {chosen_name}")

# %% [markdown]
# ### Threshold
#
# A probability model flags *bad* when P(bad) ≥ t. The default t = 0.5 treats both mistakes as equally bad; ours are not (5 vs 1). We get an honest P(bad) for every training row from **out-of-fold** predictions (each row is scored by a model that never saw it), then sweep t from 0.05 to 0.94 and keep the t with the lowest total cost on the 800 rows.
#
# **Sanity anchor.** For calibrated probabilities the best rule is "flag when P(bad) > 1/(1+5) ≈ 0.17". But `class_weight="balanced"` deliberately inflates P(bad): it trains as if the classes were 50/50 instead of 70/30, multiplying the odds of *bad* by 0.7/0.3 ≈ 2.33. The equivalent threshold on those inflated probabilities is odds 0.2 × 2.33 ≈ 0.47, i.e. **t ≈ 0.32**. So the anchor depends on the weighting the grid chose; we print both.

# %%
p_oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

thresholds = np.round(np.arange(0.05, 0.95, 0.01), 2)
sweep = pd.DataFrame({
    "t": thresholds,
    "cost": [cost(y_train, (p_oof >= t).astype(int)) for t in thresholds],
    "F1 (bad)": [f1_bad(y_train, (p_oof >= t).astype(int)) for t in thresholds],
})
THRESHOLD_CV = float(sweep.loc[sweep["cost"].idxmin(), "t"])

balanced = str(best.get_params().get("clf__class_weight")) == "balanced"
anchor = 0.2 * (0.7 / 0.3) / (1 + 0.2 * (0.7 / 0.3)) if balanced else 1 / 6
print(f"class_weight balanced: {balanced} -> anchor t = {anchor:.2f} | chosen t = {THRESHOLD_CV:.2f}")

near = sweep[sweep["cost"] <= sweep["cost"].min() * 1.02]
print(f"thresholds within 2% of the minimum cost: {near.t.min():.2f}–{near.t.max():.2f}")

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(sweep.t, sweep.cost, color="#1f4e79", lw=2, label="out-of-fold total cost (800 rows)")
ax.axvline(anchor, color="grey", ls=":", label=f"theory anchor ≈ {anchor:.2f}")
ax.axvline(THRESHOLD_CV, color="#c0392b", ls="--", label=f"chosen t = {THRESHOLD_CV:.2f}")
ax.axhline(cost(y_train, oof_rule), color="#e67e22", lw=1, label="checking-status rule")
ax.set(xlabel="threshold t (flag bad if P(bad) ≥ t)", ylabel="total cost (5·FN + 1·FP)",
       title="Cost vs threshold, cross-validated on the training set")
ax.legend(fontsize=8); fig.tight_layout(); plt.show()

# %%
oof_05 = (p_oof >= 0.5).astype(int)
oof_t = (p_oof >= THRESHOLD_CV).astype(int)
cv_compare = score_table(y_train, {
    "always good": oof_always,
    rule_name: oof_rule,
    f"{chosen_name} @ 0.50": oof_05,
    f"{chosen_name} @ t = {THRESHOLD_CV:.2f}": oof_t,
})
display(cv_compare)

# Paired gap, model @ t minus rule, on the same 800 out-of-fold rows
cv_gaps = {
    "F1 (bad) @ 0.50": bootstrap_diff(y_train, oof_05, oof_rule, f1_bad),
    f"F1 (bad) @ t = {THRESHOLD_CV:.2f}": bootstrap_diff(y_train, oof_t, oof_rule, f1_bad),
    f"total cost @ t = {THRESHOLD_CV:.2f}": bootstrap_diff(y_train, oof_t, oof_rule, cost),
}
pd.DataFrame(cv_gaps, index=["model − rule", "lo", "hi"]).T.round(3)

# %% [markdown]
# **Final model: class-balanced logistic regression, L2 penalty, C ≈ 0.066.** CV F1(bad) is 0.607 ± 0.066 against 0.596 ± 0.038 for the RBF SVM. That is within one std, so our rule picks LR, which also has the higher mean.
#
# **Threshold t = 0.36.** Total cost stays within 2% of its minimum from t = 0.34 to 0.36, so the choice is stable. It sits close to the 0.32 anchor for balanced weights. The usual 0.17 only applies to unweighted, calibrated probabilities, so 0.36 is not a warning sign here.
#
# **What the threshold trades.** Going from 0.5 to 0.36 raises recall from 0.72 to 0.89 and lowers precision from 0.52 to 0.44. F1 drops from 0.607 to 0.587, while total cost drops from 492 to 408.
#
# **Against the rule (paired, same 800 out-of-fold rows):**
# - F1 at t = 0.5 is +0.045 [0.007, 0.081], so the range excludes 0.
# - F1 at t = 0.36 is +0.025 [−0.006, 0.056], so the range includes 0.
# - Cost at t = 0.36 is −91 [−159, −26], about 18% cheaper (408 vs 499), and the range excludes 0.
#
# So the F1 claim holds at the default threshold and the cost claim holds at the cost threshold. Both thresholds are fixed now, before the test run.

# %% [markdown]
# ## Extension: without `personal_status` and `foreign_worker`
#
# Same procedure, same folds, only the two columns removed: re-tune the chosen model family, re-pick the threshold on out-of-fold probabilities, then compare with the full model. The comparison is **paired** (both models score the same 800 out-of-fold rows), so the range answers directly: *is the difference bigger than our uncertainty?*

# %%
SENSITIVE = ["personal_status", "foreign_worker"]
cats_ns = [c for c in cat_cols if c not in SENSITIVE]

grid_ns = GridSearchCV(
    Pipeline([("pre", make_pre(cats=cats_ns)),
              ("clf", LogisticRegression(solver="liblinear", max_iter=1000))]),
    param_grid={**PENALTY_GRID,
                "clf__C": np.logspace(-3, 2, 12),
                "clf__class_weight": [None, "balanced"]},
    scoring="f1", cv=cv, n_jobs=-1)
grid_ns.fit(X_train, y_train)
best_ns = grid_ns.best_estimator_

p_oof_ns = cross_val_predict(best_ns, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
cost_ns = [cost(y_train, (p_oof_ns >= t).astype(int)) for t in thresholds]
THRESHOLD_NS = float(thresholds[int(np.argmin(cost_ns))])
oof_t_ns = (p_oof_ns >= THRESHOLD_NS).astype(int)

print("without sensitive cols:", grid_ns.best_params_, f"t = {THRESHOLD_NS:.2f}")
display(score_table(y_train, {f"full model @ {THRESHOLD_CV:.2f}": oof_t,
                              f"without 2 cols @ {THRESHOLD_NS:.2f}": oof_t_ns}))

ext_gaps = {m: bootstrap_diff(y_train, oof_t_ns, oof_t, f)
            for m, f in [("F1 (bad)", f1_bad), ("total cost", cost)]}
pd.DataFrame(ext_gaps, index=["without − full", "lo", "hi"]).T.round(3)

# %% [markdown]
# **Result.** Without the two columns, the grid picks much stronger regularisation (C ≈ 0.008) and the cost sweep picks t = 0.43.
# - CV F1(bad) is 0.570 vs 0.587 for the full model: the gap is −0.017 [−0.035, 0.001].
# - Total cost is 427 vs 408: the gap is +19 [−18, +55], about 5% more.
#
# **Both ranges include 0, so removing `personal_status` and `foreign_worker` costs nothing we can measure with 800 applicants.** The F1 range only just touches 0, so a small loss is possible. Even so, the measurable price of leaving out the two columns that describe who someone is (rather than what they did) is at most a few percent.
#
# This is a CV result on training rows, not a fairness guarantee: age, housing and job can still act as proxies (see the sensitive-features note in section 0).

# %% [markdown]
# ### What did not work
#
# - **Untuned logistic regression was worse than the one-column rule:** CV F1 0.494 ± 0.101 vs 0.562, with the widest fold-to-fold spread of any model.
# - **Unweighted models missed too many bad applicants.** The best unweighted LR reached F1 0.506 ± 0.100, against 0.607 for the balanced one. With 70% good applicants, an unweighted fit mostly learns to say "good".
# - **The RBF SVM did not beat the linear model:** F1 0.596 ± 0.038 and a higher cost per fold (105.8 vs 98.4). We see no sign that a non-linear boundary helps on 800 rows, and the SVM is harder to explain.
# - **At the default threshold, the tuned model barely saves money:** total cost 492 vs 499 for the rule. Almost all of the cost gain comes from moving the threshold to 0.36.

