"""Regression diagnostics on the compound-held-out out-of-fold predictions (best rung).
python diagnostics.py  ->  results/diagnostics.txt, results/residuals.png
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

o = pd.read_csv("results/oof_predictions.csv")
y, p = o.y.values, o.pred.values
rng = np.random.default_rng(0)
L = []


def say(s=""):
    """Print a report line and keep it for results/diagnostics.txt."""
    L.append(s)
    print(s)


# floor: predict-the-training-mean under the same compound-grouped folds
base = np.zeros(len(y))
for tr, te in GroupKFold(5).split(y, y, o.inchikey):
    base[te] = y[tr].mean()
rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
mae = lambda a, b: float(np.mean(np.abs(a - b)))
say("1. ERROR METRICS (compound-held-out, ln RER units)")
say(f"   model  RMSE {rm(y, p):.3f}  MAE {mae(y, p):.3f}")
say(f"   mean   RMSE {rm(y, base):.3f}  MAE {mae(y, base):.3f}")

# paired cluster bootstrap (resample papers) of the squared-error difference
d = (y - p) ** 2 - (y - base) ** 2
g = o.groupby("pmcid").indices
keys = list(g)
bs = [np.mean(np.concatenate([d[g[k]] for k in rng.choice(keys, len(keys))])) for _ in range(2000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
say(
    f"   paired paper-cluster bootstrap, MSE(model) - MSE(mean): {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
    f"  -> {'model worse' if lo > 0 else 'model better' if hi < 0 else 'no detectable difference'}"
)

say("\n2. PERMUTATION TEST (do predictions carry any information about y?)")
obs = rm(y, p)
null = np.array([rm(rng.permutation(y), p) for _ in range(5000)])
say(
    f"   observed RMSE {obs:.3f}; permuted-label RMSE mean {null.mean():.3f}; p(null<=obs) = {(null <= obs).mean():.3f}"
)
r, pr = stats.spearmanr(p, y)
say(f"   Spearman rho(pred, y) = {r:.3f} (p={pr:.3f})")

say("\n3. RESIDUAL DIAGNOSTICS")
res = y - p
say(
    f"   mean residual {res.mean():+.3f}, sd {res.std():.3f}, skew {stats.skew(res):+.2f}, excess kurtosis {stats.kurtosis(res):+.2f}"
)
w, pw = stats.shapiro(res)
say(f"   Shapiro-Wilk W={w:.3f} p={pw:.2g}  ({'non-normal' if pw < 0.05 else 'consistent with normal'})")
ad = stats.anderson(res)
say(f"   Anderson-Darling A2={ad.statistic:.2f} (5% critical {ad.critical_values[2]:.2f})")
# Breusch-Pagan by hand: regress res^2 on pred
X = np.c_[np.ones(len(p)), p]
u = res**2
beta = np.linalg.lstsq(X, u, rcond=None)[0]
r2 = 1 - ((u - X @ beta) ** 2).sum() / ((u - u.mean()) ** 2).sum()
lm = len(p) * r2
say(
    f"   Breusch-Pagan LM={lm:.2f} p={stats.chi2.sf(lm, 1):.3g}  ({'heteroscedastic' if stats.chi2.sf(lm, 1) < 0.05 else 'no evidence of heteroscedasticity'})"
)
say("   Durbin-Watson: not applicable (rows are not a time/space series)")

say("\n4. EXTRAPOLATION / DOMAIN")
say(
    f"   predictions span {p.min():.2f}..{p.max():.2f} but observed y spans {y.min():.2f}..{y.max():.2f}: "
    f"model never predicts beyond {np.percentile(p, 5):.2f}..{np.percentile(p, 95):.2f} (5th-95th pct)"
)
say(
    f"   observed y outside the model's 5th-95th prediction range: {np.mean((y < np.percentile(p, 5)) | (y > np.percentile(p, 95))):.0%}"
)

say("\n5. CLASSIFICATION VIEW (does the carrier help? RER>1, i.e. ln RER>0), score = predicted ln RER")
yb = (y > 0).astype(int)
n1 = yb.sum()
auc = (
    stats.mannwhitneyu(p[yb == 1], p[yb == 0]).statistic / (n1 * (len(yb) - n1))
    if 0 < n1 < len(yb)
    else float("nan")
)
say(f"   positives {n1}/{len(yb)} = {n1 / len(yb):.1%}  -> always-'yes' accuracy {n1 / len(yb):.1%}")
say(f"   ROC-AUC {auc:.3f}")
for t in (0.0, 0.5, 1.0):
    pb = (p > t).astype(int)
    tp = ((pb == 1) & (yb == 1)).sum()
    fp = ((pb == 1) & (yb == 0)).sum()
    fn = ((pb == 0) & (yb == 1)).sum()
    pre = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * pre * rec / max(pre + rec, 1e-9)
    say(
        f"   cutoff pred>{t:.1f}: acc {(pb == yb).mean():.1%} precision {pre:.1%} recall {rec:.1%} F1 {f1:.2f}"
    )
say(
    "\n6. NOT APPLICABLE: adjusted R2 / AIC / BIC (tree/ridge models on resampled folds, not nested OLS specs; the CV ladder does this job)"
)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].scatter(p, res, s=9, alpha=0.6)
ax[0].axhline(0, c="k", lw=0.8)
ax[0].set(xlabel="predicted ln RER", ylabel="residual", title="Residuals vs fitted")
stats.probplot(res, plot=ax[1])
ax[1].set_title("QQ plot of residuals")
ax[2].scatter(p, y, s=9, alpha=0.6)
lim = [min(y.min(), p.min()), max(y.max(), p.max())]
ax[2].plot(lim, lim, "k--", lw=0.8)
ax[2].set(xlabel="predicted", ylabel="observed", title="Observed vs predicted (held-out)")
plt.tight_layout()
plt.savefig("results/residuals.png", dpi=130)
open("results/diagnostics.txt", "w").write("\n".join(L))
