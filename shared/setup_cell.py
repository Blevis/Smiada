"""Shared setup + Blevis helpers, identical to notebook.ipynb sections 0 and the scoring-helpers cell.
In a scratch notebook saved at the repo root:  %run shared/setup_cell.py
Do not edit: if something here is wrong, tell Blevis and it gets fixed in the notebook too."""

import numpy as np, pandas as pd
from pathlib import Path
from sklearn import datasets
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

SEED = 42
RAW = Path("data/raw/credit-g.csv")
if not RAW.exists():                      # first run only, needs internet
    RAW.parent.mkdir(parents=True, exist_ok=True)
    datasets.fetch_openml("credit-g", version=1, as_frame=True).frame.to_csv(RAW, index=False)

df = pd.read_csv(RAW)
y = (df["class"] == "bad").astype(int)    # 1 = bad = the class we care about
X = df.drop(columns="class")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)   # 800 / 200 rows, 30% bad in both
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

cat_cols = X.select_dtypes("object").columns.tolist()   # 13 text columns
num_cols = X.select_dtypes("number").columns.tolist()   # 7 numeric columns

def make_pre(cats=cat_cols, nums=num_cols):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ("num", StandardScaler(), nums)])

def cost(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = ((y_true == 1) & (y_pred == 0)).sum()   # approved a bad applicant: 5
    fp = ((y_true == 0) & (y_pred == 1)).sum()   # rejected a good applicant: 1
    return 5 * fn + 1 * fp

def f1_bad(y_true, y_pred):
    return f1_score(y_true, y_pred, zero_division=0)

def bootstrap(y_true, y_pred, metric, n=2000, seed=SEED):
    """95% percentile interval of metric over resampled test rows."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    stats = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        stats.append(metric(y_true[i], y_pred[i]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return metric(y_true, y_pred), lo, hi

assert X_train.shape == (800, 20) and X_test.shape == (200, 20)
assert len(cat_cols) == 13 and len(num_cols) == 7
print(f"train {X_train.shape}, bad rate {y_train.mean():.3f} | "
      f"test {X_test.shape}, bad rate {y_test.mean():.3f}")

import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_predict, cross_validate

# --- extra metrics, all for the positive class "bad" (y = 1) ---
def precision_bad(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)

def recall_bad(y_true, y_pred):
    return recall_score(y_true, y_pred, zero_division=0)

def cost_per_applicant(y_true, y_pred):
    return cost(y_true, y_pred) / len(y_true)

# scorer for cross_validate / GridSearchCV: sklearn maximises, so cost is negated
cost_scorer = make_scorer(cost, greater_is_better=False)
CV_SCORING = {"f1": "f1", "cost": cost_scorer}

METRICS = {"F1 (bad)": f1_bad, "precision (bad)": precision_bad,
           "recall (bad)": recall_bad, "cost / applicant": cost_per_applicant,
           "total cost": cost}

def score_table(y_true, preds, n=2000):
    """One row per model: point estimate [95% bootstrap range] for every metric.
    `preds` maps model name -> 0/1 predictions for the same rows as y_true."""
    rows = {}
    for name, y_pred in preds.items():
        cells = {}
        for m_name, m in METRICS.items():
            pt, lo, hi = bootstrap(y_true, y_pred, m, n=n)
            fmt = "{:.0f}" if m_name == "total cost" else "{:.3f}"
            cells[m_name] = f"{fmt.format(pt)} [{fmt.format(lo)}, {fmt.format(hi)}]"
        rows[name] = cells
    return pd.DataFrame(rows).T

def bootstrap_diff(y_true, pred_a, pred_b, metric, n=2000, seed=SEED):
    """Paired bootstrap of metric(a) - metric(b): same resampled rows for both,
    so the range reflects the gap itself, not two independent noisy numbers."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    stats = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        stats.append(metric(y_true[i], pred_a[i]) - metric(y_true[i], pred_b[i]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return metric(y_true, pred_a) - metric(y_true, pred_b), lo, hi

def cv_summary(model, X_, y_):
    """5-fold CV on the given (training) rows: mean ± std over folds."""
    r = cross_validate(model, X_, y_, cv=cv, scoring=CV_SCORING)
    f1, c = r["test_f1"], -r["test_cost"]
    return {"CV F1 mean": f1.mean(), "CV F1 std": f1.std(),
            "CV cost/fold mean": c.mean(), "CV cost/fold std": c.std()}

def plot_confusions(y_true, preds, title=""):
    fig, axes = plt.subplots(1, len(preds), figsize=(4 * len(preds), 3.6))
    for ax, (name, y_pred) in zip(np.atleast_1d(axes), preds.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=[0, 1]),
                               display_labels=["good (0)", "bad (1)"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\ncost = {cost(y_true, y_pred)}")
        ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    fig.suptitle(title); fig.tight_layout()
    return fig

class CategoryRule(BaseEstimator, ClassifierMixin):
    """Baseline: flag "bad" iff `col` takes one of the values in `flag`.
    Learns nothing in fit, so it can be cross-validated like any model."""
    def __init__(self, col="checking_status", flag=()):
        self.col, self.flag = col, flag
    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self
    def predict(self, X):
        return X[self.col].isin(list(self.flag)).astype(int).to_numpy()

# --- baselines (section 2), so `rule`, `rule_name`, `always_good` exist in scratch work ---
from IPython.display import display
always_good = DummyClassifier(strategy="constant", constant=0)
oof_always = cross_val_predict(always_good, X_train, y_train, cv=cv)
levels = sorted(X_train["checking_status"].unique())
rows = []
for k in range(1, len(levels) + 1):                 # 15 non-empty subsets
    for subset in combinations(levels, k):
        rows.append({"flag as bad": " + ".join(subset), "subset": subset,
                     **cv_summary(CategoryRule(flag=subset), X_train, y_train)})
rule_search = (pd.DataFrame(rows).sort_values("CV F1 mean", ascending=False)
               .reset_index(drop=True))
best_subset = rule_search.loc[0, "subset"]
rule = CategoryRule(col="checking_status", flag=best_subset)
rule_name = "rule: checking_status in " + " | ".join(best_subset)
oof_rule = cross_val_predict(rule, X_train, y_train, cv=cv)
print(rule_name)
