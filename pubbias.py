"""Publication-bias / small-study check. Read-only on dataset.csv; does NOT change the pipeline.
The +/- values now live in dataset.csv (pm_values.py, via normalize.py): sd_nano, sd_comp, relerr_ln_rer.
SD vs SEM and n are mostly unstated, so the precision measure is a PROXY: the delta-method relative
error of ln RER on the printed values. Rows without both +/- values are excluded.
    python pubbias.py -> results/pubbias.{txt,png}
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("dataset.csv")
N = len(d)
w = d[(d.retention_unit != "fold_change_only") & d.relerr_ln_rer.notna()].copy()
w["se"] = w.relerr_ln_rer
w = w[w.se > 0]
rng = np.random.default_rng(0)
L = []


def say(s=""):
    """Print a report line and keep it for results/pubbias.txt."""
    L.append(s)
    print(s)


idx = pd.Series(np.arange(len(w))).groupby(w.pmcid.values).apply(list).tolist()


def cboot(f, B=4000):
    """Paper-cluster bootstrap 95% interval of statistic f over the rows in w."""
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(idx), len(idx))
        out.append(f(w.iloc[np.concatenate([idx[i] for i in pick])]))
    return np.percentile(out, [2.5, 97.5])


say("1. HEADLINE (all rows, no +/- needed)")
say(
    f"   RER > 1 in {100 * (d.rer > 1).mean():.1f}% of {N} rows; mean ln RER {d.ln_rer.mean():.2f}; median RER {d.rer.median():.2f}"
)
say("   Under no benefit and no selection, about half of comparisons would fall below 1.")
g = d.groupby("pmcid").ln_rer.mean()
say(f"   Paper-level: {100 * (g > 0).mean():.0f}% of {len(g)} papers have mean ln RER > 0")

say(f"\n2. SMALL-STUDY EFFECT  ({len(w)} of {N} rows with both +/- values; {w.pmcid.nunique()} papers)")
say(
    "   Regress ln RER on se_proxy (PET-style / Egger-type). Slope > 0 means noisier comparisons report larger effects."
)
sl = lambda x: stats.linregress(x.se, x.ln_rer).slope
r = stats.linregress(w.se, w.ln_rer)
ci = cboot(sl)
say(
    f"   slope {r.slope:.2f}, paper-cluster 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]; intercept (ln RER at se->0) {r.intercept:.2f}"
)
rho, p = stats.spearmanr(w.se, w.ln_rer)
say(f"   Spearman(se_proxy, ln RER) = {rho:.2f} (p={p:.3g}; ignores clustering, so treat p as optimistic)")
lo, hi = w[w.se <= w.se.median()], w[w.se > w.se.median()]
say(
    f"   more precise half: mean ln RER {lo.ln_rer.mean():.2f} (n={len(lo)});  noisier half: {hi.ln_rer.mean():.2f} (n={len(hi)})"
)
say(f"   median se_proxy {w.se.median():.2f}  (vs ln RER spread sd {d.ln_rer.std():.2f})")

say("\n3. CAVEATS")
say(
    "   - se_proxy is built from SD/SEM as printed (mixed, rarely labelled) and an unknown n, so it is a noise proxy, not a true standard error."
)
say("   - Only ~55% of rows qualify (174 of 314); papers that print +/- may differ from those that do not.")
say(
    "   - A positive slope is consistent with selective reporting but is not proof: real effects can also vary with assay noise."
)
say(
    "   - Mean RER inflation is a reason to read the model's baseline (mean ln RER ~1) as optimistic for a NEW formulation."
)
open("results/pubbias.txt", "w").write("\n".join(L))

fig, ax = plt.subplots(figsize=(6, 4.8))
for f, c, lab in [(0, "#8aa0b8", "other"), (1, "#c0392b", "marine")]:
    g2 = w[w.marine == f]
    ax.scatter(g2.ln_rer, g2.se, s=20, c=c, alpha=0.75, label=lab)
xs = np.linspace(0, w.se.max(), 50)
ax.plot(r.intercept + r.slope * xs, xs, "k--", lw=1, label="fit")
ax.axvline(0, c="#bbb", lw=0.8)
ax.axvline(d.ln_rer.mean(), c="#2c7", lw=1, ls=":")
ax.invert_yaxis()
ax.set_xlabel("ln RER")
ax.set_ylabel("se proxy (rel. error of ln RER; top = more precise)")
ax.set_title("Funnel-style plot")
ax.legend()
fig.tight_layout()
fig.savefig("results/pubbias.png", dpi=150)
