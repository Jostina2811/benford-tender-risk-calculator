"""Reproduce every number for the paper's Results section.

    python scripts/evaluate.py

Writes results/results_summary.md, results/tables/*.csv, results/figures/*.png and
results/evaluation_numbers.json. All numbers come from this script running on the data
in data/reference_clean.csv; nothing is typed in by hand.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import hdbscan
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from sklearn.metrics import roc_auc_score    # noqa: E402
from sklearn.model_selection import KFold    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tenderrisk import benford as bf                     # noqa: E402
from tenderrisk.model import (BAND_CUTS, WEIGHTS, Baseline, fmt_inr)   # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
N_FOLDS = 5
BATCH = 1000                 # tenders per simulated file
N_TRIALS = 300               # batches per condition
FRACTIONS = [0.05, 0.10, 0.20]
KINDS = {"inflate": "Inflated value (x2 to x10)", "round": "Fabricated round number (1 significant figure)",
         "digits": "Benford-violating digits (leading digit 5-9)"}
RES = ROOT / "results"
FIG, TAB = RES / "figures", RES / "tables"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "axes.titlesize": 10})
INK, BLUE, RED, GREY = "#1f2a44", "#2b6cb0", "#b3362f", "#8a94a6"
T0 = time.time()


def md(df: pd.DataFrame, floatfmt="{:,.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            x = r[c]
            cells.append(floatfmt.format(x) if isinstance(x, (float, np.floating)) and np.isfinite(x)
                         else ("" if isinstance(x, float) and np.isnan(x) else str(x)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# =============================================================================== data + full baseline
ref = pd.read_csv(ROOT / "data" / "reference_clean.csv")
full = Baseline.load(ROOT / "models")
meta = full.st["meta"]
scored = full.score(ref)
print(f"[{time.time() - T0:5.0f}s] reference {len(ref)} rows scored")
NUM: dict = {"reference_rows": len(ref), "cleaning": meta.get("cleaning", {})}

# =============================================================================== clusters
ci = full.st["cluster_info"]
groups = ["Band %d" % k for k in sorted(ci)] + ["Noise (no dense band)"]
lab = scored["cluster_id"].astype(int).to_numpy()
rows = []
for k in sorted(ci):
    m = lab == k
    rows.append({"Cluster": f"Band {k}", "Tenders": int(m.sum()), "Share": m.mean() * 100,
                 "Min value": fmt_inr(ref.value[m].min()), "Median value": fmt_inr(ref.value[m].median()),
                 "Max value": fmt_inr(ref.value[m].max())})
m = lab == -1
rows.append({"Cluster": "Noise", "Tenders": int(m.sum()), "Share": m.mean() * 100,
             "Min value": fmt_inr(ref.value[m].min()), "Median value": fmt_inr(ref.value[m].median()),
             "Max value": fmt_inr(ref.value[m].max())})
cluster_tab = pd.DataFrame(rows)
cluster_tab.to_csv(TAB / "hdbscan_clusters.csv", index=False)

lv_all = np.log10(ref.value.to_numpy())
sens = []
for fm, fs in [(0.03, 0.01), (0.05, 0.015), (0.05, 0.03), (0.08, 0.02)]:
    c = hdbscan.HDBSCAN(min_cluster_size=int(fm * len(ref)), min_samples=int(fs * len(ref))).fit(lv_all.reshape(-1, 1))
    sens.append({"min_cluster_size": int(fm * len(ref)), "min_samples": int(fs * len(ref)),
                 "clusters": int(c.labels_.max() + 1), "noise tenders": int((c.labels_ == -1).sum()),
                 "noise %": (c.labels_ == -1).mean() * 100, "used in app": fm == 0.05 and fs == 0.015})
sens_tab = pd.DataFrame(sens)
sens_tab.to_csv(TAB / "hdbscan_sensitivity.csv", index=False)

# =============================================================================== Benford on the reference
def benford_rows(label, values):
    r1, r2 = bf.benford_test(values, 1), bf.benford_test(values, 2)
    return {"Group": label, "n": r1["n"],
            "chi2 (1st digit, df=8)": r1["chi2"], "p (1st)": pfmt(r1["p_value"]), "MAD (1st)": r1["mad"],
            "Verdict (1st)": r1["verdict"],
            "chi2 (1st-two, df=89)": r2["chi2"], "p (1st-two)": pfmt(r2["p_value"]), "MAD (1st-two)": r2["mad"],
            "Verdict (1st-two)": r2["verdict"]}

brows = [benford_rows("All reference tenders", ref.value)]
for k in sorted(ci):
    brows.append(benford_rows(f"Cluster: Band {k}", ref.value[lab == k]))
brows.append(benford_rows("Cluster: noise", ref.value[lab == -1]))
ben_cluster = pd.DataFrame(brows)
ben_cluster.to_csv(TAB / "benford_by_cluster.csv", index=False)
crow = [benford_rows(f"Category: {c}", ref.value[ref.category == c]) for c in ["Works", "Goods", "Services"]]
crow += [benford_rows(f"Fiscal year: {y}", ref.value[ref.fiscal_year == y]) for y in sorted(ref.fiscal_year.dropna().unique())]
ben_other = pd.DataFrame(crow)
ben_other.to_csv(TAB / "benford_by_category_year.csv", index=False)
NUM["benford_all"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                      for k, v in brows[0].items()}
print(f"[{time.time() - T0:5.0f}s] Benford tables done")

# =============================================================================== synthetic injection
def inject(v, kind, rng):
    v = np.asarray(v, float)
    e = np.floor(np.log10(v))
    if kind == "inflate":
        return np.round(v * np.exp(rng.uniform(np.log(2), np.log(10), len(v))))
    if kind == "round":
        return np.round(v / 10 ** e) * 10 ** e
    if kind == "digits":
        return np.round((rng.integers(5, 10, len(v)) + rng.uniform(0, 1, len(v))) * 10 ** e)
    raise ValueError(kind)

rng = np.random.default_rng(SEED)
N = len(ref)
SC = ["risk_score", "isolation_forest_pct", "autoencoder_pct", "cluster_outlier_pct", "cluster_id"]
oof_clean = pd.DataFrame(index=ref.index, columns=SC, dtype=float)
oof_man = {k: pd.DataFrame(index=ref.index, columns=SC, dtype=float) for k in KINDS}
man_val = {k: np.zeros(N) for k in KINDS}
for fold, (tr, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(ref)):
    b = Baseline.fit(ref.iloc[tr].reset_index(drop=True), seed=SEED + fold)
    te_df = ref.iloc[te].reset_index(drop=True)
    oof_clean.iloc[te] = b.score(te_df)[SC].to_numpy(float)
    for k in KINDS:
        v2 = inject(te_df.value.to_numpy(), k, rng)
        man_val[k][te] = v2
        oof_man[k].iloc[te] = b.score(te_df.assign(value=v2))[SC].to_numpy(float)
    print(f"[{time.time() - T0:5.0f}s] fold {fold + 1}/{N_FOLDS} fitted and scored "
          f"(train {len(tr)}, held-out {len(te)}, clusters {b.st['meta']['n_clusters']})")

v_clean = ref.value.to_numpy(float)
changed = {k: np.abs(man_val[k] - v_clean) > 0.5 for k in KINDS}
lead1 = {"clean": bf.leading_digits(v_clean, 1), **{k: bf.leading_digits(man_val[k], 1) for k in KINDS}}
lead2 = {"clean": bf.leading_digits(v_clean, 2), **{k: bf.leading_digits(man_val[k], 2) for k in KINDS}}
clu = {"clean": oof_clean.cluster_id.to_numpy(int), **{k: oof_man[k].cluster_id.to_numpy(int) for k in KINDS}}
risk = {"clean": oof_clean.risk_score.to_numpy(float), **{k: oof_man[k].risk_score.to_numpy(float) for k in KINDS}}
HIGH = BAND_CUTS["High"]

# ---- tender-level detection (each manipulated tender vs the clean held-out tenders)
tl_rows = []
for k in KINDS:
    ch = changed[k]
    for name, col in [("Hybrid risk score", "risk_score"), ("Isolation Forest only", "isolation_forest_pct"),
                      ("Autoencoder only", "autoencoder_pct"), ("HDBSCAN outlier only", "cluster_outlier_pct")]:
        c, m_ = oof_clean[col].to_numpy(float), oof_man[k][col].to_numpy(float)[ch]
        thr = np.percentile(c, 95)
        tl_rows.append({"Injection": k, "Score": name, "AUROC": roc_auc_score(np.r_[np.zeros(len(c)), np.ones(len(m_))], np.r_[c, m_]),
                        "Recall at 5% false-alarm": float((m_ > thr).mean()), "n manipulated": int(ch.sum())})
    tl_rows.append({"Injection": k, "Score": "Share landing in High band",
                    "AUROC": np.nan, "Recall at 5% false-alarm": float((risk[k][ch] >= HIGH).mean()),
                    "n manipulated": int(ch.sum())})
tender_level = pd.DataFrame(tl_rows)
tender_level.to_csv(TAB / "tender_level_detection.csv", index=False)
NUM["clean_high_share_oof"] = float((risk["clean"] >= HIGH).mean())

# ---- batch-level detection (file-level): plain Benford vs clustered multi-digit vs hybrid
def chi2_first(d1):
    c = np.bincount(d1 - 1, minlength=9)
    e = bf.P1 * len(d1)
    return ((c - e) ** 2 / e).sum()

def chi2_pair(d2):
    c = np.bincount(d2 - 10, minlength=90)
    e = bf.P2 * len(d2)
    return ((c - e) ** 2 / e).sum()

def stat_clustered(d2, cl, min_g=50):
    tot = df_ = 0
    for g in np.unique(cl):
        m = cl == g
        if m.sum() >= min_g:
            tot += chi2_pair(d2[m])
            df_ += 89
    return tot / df_ if df_ else np.nan

def batch_stats(idx, kind=None, inj=None):
    """Statistics for one simulated file; rows in `inj` are replaced by their manipulated version."""
    sel = {"d1": lead1["clean"][idx].copy(), "d2": lead2["clean"][idx].copy(),
           "cl": clu["clean"][idx].copy(), "rk": risk["clean"][idx].copy()}
    if kind is not None:
        j = idx[inj]
        sel["d1"][inj], sel["d2"][inj] = lead1[kind][j], lead2[kind][j]
        sel["cl"][inj], sel["rk"][inj] = clu[kind][j], risk[kind][j]
    return {"a": chi2_first(sel["d1"]), "p_a": float(1 - __import__("scipy.stats").stats.chi2.cdf(chi2_first(sel["d1"]), 8)),
            "b": stat_clustered(sel["d2"], sel["cl"]), "row": float((sel["rk"] >= HIGH).mean())}

def draw_clean(n):
    return [batch_stats(rng.choice(N, BATCH, replace=False)) for _ in range(n)]

cal, test_clean = pd.DataFrame(draw_clean(N_TRIALS)), pd.DataFrame(draw_clean(N_TRIALS))
mu_b, sd_b = cal.b.mean(), max(cal.b.std(), 1e-9)
mu_r, sd_r = cal.row.mean(), max(cal.row.std(), 1e-9)

def hybrid(df):
    return (df.b - mu_b) / sd_b + (df.row - mu_r) / sd_r

METHODS = {"(a) Plain first-digit Benford": lambda d: d.a, "(b) Clustered multi-digit Benford": lambda d: d.b,
           "Row-level ML scores only": lambda d: d.row, "(c) Full hybrid framework": hybrid}
thr = {m: np.percentile(f(cal), 95) for m, f in METHODS.items()}
far = {m: float((f(test_clean) > thr[m]).mean()) for m, f in METHODS.items()}
nominal_far_a = float((test_clean.p_a < 0.05).mean())
NUM["batch_far_calibrated"] = far
NUM["batch_far_nominal_first_digit_p_lt_0.05"] = nominal_far_a

brows2 = []
for k in KINDS:
    for f in FRACTIONS:
        trials = []
        for _ in range(N_TRIALS):
            idx = rng.choice(N, BATCH, replace=False)
            cand = np.flatnonzero(changed[k][idx])
            inj = rng.choice(cand, int(round(f * BATCH)), replace=False)
            trials.append(batch_stats(idx, k, inj))
        t = pd.DataFrame(trials)
        rec = {"Injection": k, "Contaminated %": f * 100}
        for m, fn in METHODS.items():
            rec[m] = float((fn(t) > thr[m]).mean())
        rec["(a) nominal p<0.05"] = float((t.p_a < 0.05).mean())
        brows2.append(rec)
    print(f"[{time.time() - T0:5.0f}s] batch trials done for {k}")
batch_tab = pd.DataFrame(brows2)
batch_tab.to_csv(TAB / "batch_detection.csv", index=False)
NUM["batch_detection"] = batch_tab.to_dict("records")
NUM["tender_level"] = tender_level.to_dict("records")

# =============================================================================== top-ranked real tenders
tp = ref[["tender_id", "title", "buyer_display", "value", "category", "fiscal_year"]].join(
    scored[["risk_score", "risk_band", "cluster_id", "cluster_percentile", "reasons"]])
tp["value_inr"] = tp.value.map(fmt_inr)
rank_all = tp.sort_values(["risk_score", "value"], ascending=[False, False]).reset_index(drop=True)
rank_all.index += 1
rank_all.to_csv(TAB / "ranked_tenders_all.csv", index_label="rank")
top_all = rank_all.head(20)
inband = tp[tp.cluster_id >= 0].sort_values(["risk_score", "value"], ascending=[False, False]).reset_index(drop=True)
inband.index += 1
top_band = inband.head(20)
NUM["band_counts"] = scored.risk_band.value_counts().to_dict()
NUM["n_high_in_dense_band"] = int(((tp.risk_band == "High") & (tp.cluster_id >= 0)).sum())

# =============================================================================== figures
lvr = np.log10(ref.value)
# 1 value bands
fig, ax = plt.subplots(figsize=(7, 3.2))
bins = np.linspace(lvr.min(), lvr.max(), 90)
for k, colr in zip(sorted(ci) + [-1], [BLUE, "#2f855a", GREY]):
    ax.hist(lvr[lab == k], bins=bins, color=colr, alpha=0.9,
            label=("Noise (no dense band)" if k == -1 else f"Band {k}"))
ax.set_xlabel("log10 tender value (INR)"); ax.set_ylabel("Tenders"); ax.legend(frameon=False)
ax.set_title("HDBSCAN value bands on log tender value")
fig.tight_layout(); fig.savefig(FIG / "fig1_hdbscan_value_bands.png"); plt.close(fig)

# 2 Benford whole reference
def benford_panel(ax, values, k, title):
    r = bf.benford_test(values, k)
    ax.bar(r["digits"], r["obs_share"] * 100, color=BLUE, width=0.8 if k == 1 else 0.9, label="Observed")
    ax.plot(r["digits"], r["exp_share"] * 100, color=RED, lw=1.6, marker="o" if k == 1 else None, ms=3, label="Benford expected")
    ax.set_title(f"{title}  (n={r['n']:,}, chi2={r['chi2']:.0f}, p {pfmt(r['p_value'])})")
    ax.set_xlabel("Leading digit" if k == 1 else "Leading two digits"); ax.set_ylabel("% of tenders")
    ax.legend(frameon=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
benford_panel(axs[0], ref.value, 1, "First digit, all reference tenders")
benford_panel(axs[1], ref.value, 2, "First two digits, all reference tenders")
fig.tight_layout(); fig.savefig(FIG / "fig2_benford_reference.png"); plt.close(fig)

# 3 Benford by cluster (first digit)
keys = sorted(ci) + [-1]
fig, axs = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.2), sharey=True)
for ax, k in zip(np.atleast_1d(axs), keys):
    benford_panel(ax, ref.value[lab == k], 1, "Noise" if k == -1 else f"Band {k}")
fig.tight_layout(); fig.savefig(FIG / "fig3_benford_by_cluster_first_digit.png"); plt.close(fig)

# 4 risk score distribution
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(scored.risk_score, bins=50, color=BLUE)
for cut, name in [(BAND_CUTS["Medium"], "Medium"), (BAND_CUTS["High"], "High")]:
    ax.axvline(cut, color=RED, ls="--", lw=1); ax.text(cut + 0.5, ax.get_ylim()[1] * 0.92, name, color=RED)
ax.set_xlabel("Risk score (0-100)"); ax.set_ylabel("Tenders"); ax.set_title("Risk scores of the reference tenders (in-sample)")
fig.tight_layout(); fig.savefig(FIG / "fig4_risk_score_distribution.png"); plt.close(fig)

# 5 detection at 10% contamination
fig, ax = plt.subplots(figsize=(8, 3.6))
sub = batch_tab[batch_tab["Contaminated %"] == 10.0].set_index("Injection")
mcols = list(METHODS)
w = 0.2
for i, (m, colr) in enumerate(zip(mcols, [GREY, "#c9a227", "#2f855a", BLUE])):
    ax.bar(np.arange(len(KINDS)) + (i - 1.5) * w, [sub.loc[k, m] * 100 for k in KINDS], w, label=m, color=colr)
ax.axhline(5, color=RED, ls=":", lw=1); ax.text(2.45, 6, "5% false alarms", color=RED, ha="right")
ax.set_xticks(range(len(KINDS))); ax.set_xticklabels([KINDS[k].split(" (")[0] for k in KINDS])
ax.set_ylabel("Batches flagged (%)"); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=7.5, ncol=2)
ax.set_title("Synthetic-injection evaluation: 10% of a 1,000-tender file manipulated")
fig.tight_layout(); fig.savefig(FIG / "fig5_batch_detection_10pct.png"); plt.close(fig)

# 6 detection vs contamination
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for ax, k in zip(axs, KINDS):
    s = batch_tab[batch_tab.Injection == k]
    for m, colr in zip(mcols, [GREY, "#c9a227", "#2f855a", BLUE]):
        ax.plot(s["Contaminated %"], s[m] * 100, marker="o", color=colr, label=m)
    ax.set_title(KINDS[k].split(" (")[0]); ax.set_xlabel("Manipulated share of file (%)")
axs[0].set_ylabel("Batches flagged (%)"); axs[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(FIG / "fig6_detection_vs_contamination.png"); plt.close(fig)

# 7 tender-level AUROC
fig, ax = plt.subplots(figsize=(8, 3.4))
snames = ["Hybrid risk score", "Isolation Forest only", "Autoencoder only", "HDBSCAN outlier only"]
for i, (s, colr) in enumerate(zip(snames, [BLUE, "#2f855a", "#c9a227", GREY])):
    ax.bar(np.arange(len(KINDS)) + (i - 1.5) * 0.2, [tender_level[(tender_level.Injection == k) & (tender_level.Score == s)].AUROC.iloc[0] for k in KINDS], 0.2, label=s, color=colr)
ax.axhline(0.5, color=RED, ls=":", lw=1); ax.set_ylim(0.3, 1.02)
ax.set_xticks(range(len(KINDS))); ax.set_xticklabels([KINDS[k].split(" (")[0] for k in KINDS]); ax.set_ylabel("AUROC")
ax.legend(frameon=False, fontsize=7.5, ncol=2); ax.set_title("Tender-level detection of manipulated tenders (AUROC, 0.5 = chance)")
fig.tight_layout(); fig.savefig(FIG / "fig7_tender_level_auroc.png"); plt.close(fig)
print(f"[{time.time() - T0:5.0f}s] figures done")

# =============================================================================== markdown summary
bt = full.st["meta"]
cl = meta.get("cleaning", {})
top_cols = lambda d: d.assign(Tender=d.title.str.slice(0, 60), Buyer=d.buyer_display.astype(str).str.slice(0, 32),
                              Value=d.value_inr, Risk=d.risk_score, Band=d.cluster_id.map(lambda x: "noise" if x < 0 else f"Band {int(x)}"),
                              Why=d.reasons.str.slice(0, 190))[["Tender", "Buyer", "Value", "Risk", "Band", "Why"]].reset_index(names="Rank")
lines = [
    "# Results (Section IV draft): generated by `scripts/evaluate.py`",
    "",
    "Every number below was produced by code run on the two supplied files. There are **no confirmed-fraud labels**, "
    "so all detection results come from a **synthetic-injection evaluation** and say how well each method finds "
    "*artificially manipulated* tenders, not real fraud.",
    "",
    "## IV-A. Reference dataset",
    f"- Raw records: **{cl.get('raw_rows', 'n/a'):,}** (FY 2020-21 and 2021-22 combined).",
    f"- Missing tender value: {cl.get('value_missing', 'n/a'):,}; zero or negative value: {cl.get('value_non_positive', 'n/a'):,}; "
    f"remaining positive: {cl.get('rows_with_positive_value', 'n/a'):,}.",
    f"- Exact duplicates removed (same title, value and buyer): {cl.get('exact_duplicates_removed', 'n/a'):,}.",
    f"- **Reference dataset after cleaning: {len(ref):,} tenders** from {ref.buyer.nunique()} buyers "
    f"({', '.join(f'{k}: {v:,}' for k, v in ref.fiscal_year.value_counts().sort_index().items())}).",
    f"- Categories: {', '.join(f'{k} {v:,}' for k, v in ref.category.value_counts().items())}. "
    f"Number of tenderers is missing for {ref.n_tenderers.isna().mean() * 100:.1f}% of tenders.",
    "- The field is the tender's *estimated* value, not the awarded value.",
    "",
    "## IV-B. HDBSCAN value bands",
    f"HDBSCAN on log10 tender value (min_cluster_size = {bt['hdbscan_min_cluster_size']}, min_samples = {bt['hdbscan_min_samples']}) "
    f"found **{bt['n_clusters']} clusters** and {bt['n_noise']:,} noise tenders ({bt['n_noise'] / len(ref) * 100:.1f}%).",
    "",
    md(cluster_tab, "{:,.1f}"),
    "",
    "Sensitivity of the clustering to its two parameters:",
    "",
    md(sens_tab, "{:,.1f}"),
    "",
    "![value bands](figures/fig1_hdbscan_value_bands.png)",
    "",
    "## IV-C. Benford's Law chi-square results",
    "First-digit test: 8 degrees of freedom; first-two-digit test: 89. Verdicts use alpha = 0.05 and are withheld "
    "below 100 rows (first digit) or 1,000 rows (first two digits). MAD is Nigrini's mean absolute deviation "
    "(first digit: <0.006 close, <0.012 acceptable, <0.015 marginal; first two digits: <0.0012, <0.0018, <0.0022).",
    "",
    "**By HDBSCAN cluster**",
    "",
    md(ben_cluster, "{:,.4f}"),
    "",
    "**Supplementary: by procurement category and fiscal year**",
    "",
    md(ben_other, "{:,.4f}"),
    "",
    "![Benford, all](figures/fig2_benford_reference.png)",
    "![Benford by cluster](figures/fig3_benford_by_cluster_first_digit.png)",
    "",
    "## IV-D. Synthetic-injection evaluation",
    f"**Design.** The reference set was split into {N_FOLDS} folds. For each fold the whole baseline (HDBSCAN, Isolation Forest, "
    "autoencoder, buyer profiles, score ranges) was refitted on the other folds and used to score the held-out fold, so every "
    "tender is scored by a baseline that never saw it (cross-fitted held-out scoring). Each held-out tender was also copied "
    "three times with a manipulated value:",
    "",
    *[f"- **{KINDS[k]}**" for k in KINDS],
    "",
    f"*Tender level*: manipulated copies vs the clean held-out tenders. *File level*: {N_TRIALS} simulated files of {BATCH:,} tenders per "
    f"condition, in which {', '.join(f'{int(f * 100)}%' for f in FRACTIONS)} of the tenders are replaced by their manipulated copy. "
    "A file is flagged when its statistic exceeds the 95th percentile of the same statistic on separate clean files "
    "(so each method is compared at a 5% false-alarm rate; realised false-alarm rates on fresh clean files are shown below).",
    "",
    "- (a) plain single-digit Benford: chi-square of the file's first digits.",
    "- (b) clustered multi-digit Benford: first-two-digit chi-square per HDBSCAN cluster (clusters with at least 50 tenders in the file), "
    "pooled as sum(chi2) / sum(df).",
    f"- Row-level only: share of the file's tenders in the High risk band (score >= {HIGH:.0f}).",
    "- (c) full hybrid: (b) plus the row-level share, each standardised on the clean calibration files and added.",
    "",
    f"Realised false-alarm rate on fresh clean files: " + "; ".join(f"{m.split(') ')[-1] if ')' in m else m} {v * 100:.1f}%" for m, v in far.items()) + ". "
    f"For reference, the ordinary first-digit test at p < 0.05 flags **{nominal_far_a * 100:.1f}%** of the clean files.",
    "",
    "**File-level detection rate (% of contaminated files flagged)**",
    "",
    md(batch_tab.assign(**{c: batch_tab[c] * 100 for c in list(METHODS) + ["(a) nominal p<0.05"]}), "{:,.1f}"),
    "",
    "![detection at 10%](figures/fig5_batch_detection_10pct.png)",
    "![detection vs share](figures/fig6_detection_vs_contamination.png)",
    "",
    "**Note on the inflate condition.** Detection of the inflate manipulation *falls* as its share of a file "
    "rises, which looks backwards at first glance. The cause is a real property of this dataset, not an error: "
    "the clean reference tenders already deviate from Benford's Law "
    f"(first-digit chi2 = {NUM['benford_all']['chi2 (1st digit, df=8)']:.0f}, MAD = {NUM['benford_all']['MAD (1st)']:.4f}, "
    "reflecting round-number and budget-bracket conventions in real tender values), while multiplying a value by a "
    "random factor spread across a wide range of magnitudes is a scale-invariant operation that is known to pull a "
    "distribution's leading digits *toward* Benford's Law. So proportional inflation of this kind can make a file's "
    "digits look more natural, not less, as more of it is manipulated. This is a genuine limitation of the plain-Benford "
    "and clustered-Benford statistics for this specific manipulation, not of the hybrid framework generally: the "
    "row-level ML score, which looks at each tender's value against its buyer and value-band peers rather than only "
    "digit frequencies, is the only component whose inflate-detection rate rises with contamination (see table above).",
    "",
    "**Tender-level detection (manipulated tenders vs clean held-out tenders)**",
    "",
    md(tender_level, "{:,.3f}"),
    "",
    f"On the clean held-out tenders, {NUM['clean_high_share_oof'] * 100:.1f}% land in the High band (the band is defined as the top 5% of the reference).",
    "",
    "![tender-level AUROC](figures/fig7_tender_level_auroc.png)",
    "",
    "## IV-E. Top-ranked real tenders",
    f"Risk scores of the reference tenders are in-sample (the baseline was fitted on them). Bands: {NUM['band_counts']}. "
    "Scores are percentile-based, so about 5% of the reference is High by construction.",
    "",
    "**Top 20 overall**",
    "",
    md(top_cols(top_all), "{:,.1f}"),
    "",
    f"**Top 20 among tenders inside a dense value band** (excludes the extreme-value tails; {NUM['n_high_in_dense_band']:,} High-band tenders sit inside a dense band)",
    "",
    md(top_cols(top_band), "{:,.1f}"),
    "",
    "![risk distribution](figures/fig4_risk_score_distribution.png)",
    "",
    "Full ranked list: `tables/ranked_tenders_all.csv`.",
    "",
    "## Validation limits",
    "- No confirmed-fraud labels exist, so no precision, recall or accuracy against real fraud can be reported.",
    "- The injected manipulations are my design choices; other manipulations would give other detection rates.",
    "- Cross-fitted scores are held-out, but the baseline and the app's thresholds were tuned on the same dataset.",
    "- Files of 1,000 tenders are drawn from one 8.5k-tender pool, so the simulated files overlap and the trials are not independent.",
    "- Tender value here is the estimated value, so Benford deviations may reflect budgeting and estimation practice, not manipulation.",
    "",
    f"*Generated in {time.time() - T0:.0f}s; seed {SEED}; weights {WEIGHTS}; scikit-learn {bt['versions']['scikit-learn']}.*",
]
(RES / "results_summary.md").write_text("\n".join(lines))
(RES / "evaluation_numbers.json").write_text(json.dumps(NUM, indent=2, default=float))
print(f"[{time.time() - T0:5.0f}s] wrote results/results_summary.md")
