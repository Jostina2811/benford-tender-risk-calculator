"""Baseline fitting, per-tender features, hybrid risk scoring and plain-language reasons.

The baseline is fitted once, offline, on the cleaned reference tenders:
  * HDBSCAN on log10(tender value)       -> value bands (clusters) + density outlier score
  * Isolation Forest on the feature vector -> isolation score
  * Small autoencoder (MLP) on the same features -> reconstruction-error score
Everything a new tender needs is saved to disk, so the app only loads and scores.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import hdbscan
import joblib
import numpy as np
import pandas as pd
import sklearn
from hdbscan.prediction import approximate_predict, approximate_predict_scores
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from . import benford as bf
from .preprocess import CATEGORIES, CONTRACTS, METHODS, norm_buyer, norm_category, norm_contract, norm_method

# ----------------------------------------------------------------------------- configuration
FEATURES = (
    ["log_value", "cluster_pct", "buyer_z", "buyer_median_log", "benford_d1_rarity",
     "benford_d12_rarity", "trailing_zeros", "round_frac", "log_tenderers"]
    + [f"cat_{c}" for c in CATEGORIES]
    + [f"m_{m}" for m in METHODS]
    + [f"ct_{c}" for c in CONTRACTS]
)
FEATURE_GROUP = {
    "log_value": "tender value", "cluster_pct": "position within its value band",
    "buyer_z": "value compared with the buyer's norm", "buyer_median_log": "buyer's typical value",
    "benford_d1_rarity": "first-digit rarity", "benford_d12_rarity": "leading-digit-pair rarity",
    "trailing_zeros": "round-number pattern", "round_frac": "round-number pattern",
    "log_tenderers": "number of tenderers",
    **{f"cat_{c}": "procurement category" for c in CATEGORIES},
    **{f"m_{m}": "procurement method" for m in METHODS},
    **{f"ct_{c}": "contract type" for c in CONTRACTS},
}
WEIGHTS = {"iforest": 0.4, "autoencoder": 0.4, "cluster": 0.2}   # weights of the three components
BAND_CUTS = {"Medium": 80.0, "High": 95.0}                        # risk-score percentile cut-offs
HDB_FRACTIONS = (0.05, 0.015)   # min_cluster_size, min_samples as a fraction of the reference size
MIN_BUYER_N = 10                # buyers with fewer baseline tenders fall back to the category profile
SCALE_FLOOR = 0.20              # minimum spread (log10 units) for a buyer / category profile
ROUND_SHARE_MAX = 0.10          # "round number" reason only if <= 10% of the baseline is that round
BENFORD_RARE_SHARE = 0.005      # leading pair expected in < 0.5% of values under Benford
SEED = 42


# ----------------------------------------------------------------------------- helpers
def fmt_inr(x: float) -> str:
    """Rupee amount in lakh / crore notation."""
    if x is None or not np.isfinite(x):
        return "n/a"
    if x >= 1e7:
        return f"₹{x / 1e7:,.2f} crore"
    if x >= 1e5:
        return f"₹{x / 1e5:,.2f} lakh"
    return f"₹{x:,.0f}"


def _midrank(sorted_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Share of the reference at or below x (ties counted half): a 0-1 percentile."""
    left = np.searchsorted(sorted_ref, x, side="left")
    right = np.searchsorted(sorted_ref, x, side="right")
    return (left + right) / 2.0 / len(sorted_ref)


def _levels(series, levels, default):
    s = pd.Series(series).astype(object)
    known = s.isin(levels).to_numpy()
    return s.where(known, default).to_numpy(object), known


def _trailing_zeros(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trailing zeros of the integer part (0 if the value has paise) and digit count."""
    iv = np.round(v).astype(np.int64)
    whole = np.abs(v - iv) < 1e-6
    tz = np.zeros(len(v), dtype=int)
    for k in range(1, 10):
        tz += (iv % (10 ** k) == 0) & (iv > 0)
    tz = np.where(whole, np.minimum(tz, 9), 0)
    ndig = np.floor(np.log10(np.maximum(v, 1))).astype(int) + 1
    return tz, ndig


def band_of(risk: np.ndarray) -> np.ndarray:
    return np.select([risk >= BAND_CUTS["High"], risk >= BAND_CUTS["Medium"]], ["High", "Medium"], "Low")


class Baseline:
    """Fitted reference baseline. Use Baseline.fit(...) offline and Baseline.load(dir) in the app."""

    def __init__(self, clusterer, iforest, scaler, autoencoder, stats: dict):
        self.clusterer, self.iforest, self.scaler, self.ae, self.st = clusterer, iforest, scaler, autoencoder, stats

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, ref: pd.DataFrame, seed: int = SEED, cleaning_log: dict | None = None,
            hdb_fractions=HDB_FRACTIONS) -> "Baseline":
        ref = ref.reset_index(drop=True)
        n = len(ref)
        lv = np.log10(ref["value"].to_numpy(float))
        mcs, ms = max(20, int(hdb_fractions[0] * n)), max(5, int(hdb_fractions[1] * n))
        clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, cluster_selection_method="eom",
                                    prediction_data=True).fit(lv.reshape(-1, 1))
        labels = clusterer.labels_

        st: dict = {}
        st["cluster_sorted"] = {int(k): np.sort(lv[labels == k]) for k in np.unique(labels) if k >= 0}
        st["cluster_sorted"][-1] = np.sort(lv)          # key -1: percentile among all tenders (noise points)
        st["cluster_info"] = {int(k): {"n": int((labels == k).sum()),
                                       "lo": float(10 ** lv[labels == k].min()),
                                       "hi": float(10 ** lv[labels == k].max())}
                              for k in np.unique(labels) if k >= 0}
        st["n_noise"] = int((labels == -1).sum())

        # categorical defaults (used for fields a user leaves blank) and rarity tables
        def mode(col, levels):
            vc = ref[col][ref[col].isin(levels)].value_counts()
            return vc.index[0] if len(vc) else levels[0]
        st["defaults"] = {"category": mode("category", CATEGORIES), "method": mode("method", METHODS),
                          "contract_type": mode("contract_type", CONTRACTS),
                          "n_tenderers": float(ref["n_tenderers"].median()) if ref["n_tenderers"].notna().any() else 2.0}
        st["shares"] = {
            "method": ref["method"].value_counts(normalize=True).to_dict(),
            "contract_type": ref["contract_type"].value_counts(normalize=True).to_dict(),
            "category": ref["category"].value_counts(normalize=True).to_dict(),
            "n_tenderers": ref["n_tenderers"].dropna().round().astype(int).value_counts(normalize=True).to_dict(),
        }
        tz, _ = _trailing_zeros(ref["value"].to_numpy(float))
        st["round_tail"] = np.array([(tz >= k).mean() for k in range(10)])

        # value profiles: per buyer (n >= MIN_BUYER_N), per category, and global
        def profile(x):
            med = float(np.median(x))
            mad = float(np.median(np.abs(x - med))) * 1.4826
            return med, max(mad, SCALE_FLOOR)
        st["buyers"] = {}
        for b, g in ref.assign(lv=lv).groupby("buyer"):
            if b and len(g) >= MIN_BUYER_N:
                med, sc = profile(g["lv"].to_numpy())
                disp = g["buyer_display"].mode().iloc[0] if "buyer_display" in g and g["buyer_display"].notna().any() else b
                st["buyers"][b] = {"median": med, "scale": sc, "n": int(len(g)), "display": str(disp)}
        st["cat_profile"] = {c: profile(lv[(ref["category"] == c).to_numpy()])
                             for c in CATEGORIES if (ref["category"] == c).sum() >= 20}
        st["global_profile"] = profile(lv)
        st["_pending_norm"] = None

        base = cls(clusterer, None, None, None, st)
        X, ctx = base._features(ref)
        iforest = IsolationForest(n_estimators=300, random_state=seed, n_jobs=1).fit(X.to_numpy())
        scaler = StandardScaler().fit(X.to_numpy())
        Xs = scaler.transform(X.to_numpy())
        ae = MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="tanh", solver="adam", alpha=1e-4,
                          learning_rate_init=1e-3, max_iter=3000, tol=1e-6, n_iter_no_change=60,
                          random_state=seed).fit(Xs, Xs)
        base.iforest, base.scaler, base.ae = iforest, scaler, ae

        # score-normalisation ranges: sorted reference raw scores, then composite
        raw = base._raw_scores(X, ctx)
        st["norm"] = {"iforest": np.sort(raw["iforest"]), "autoencoder": np.sort(raw["autoencoder"]),
                      "cluster": np.sort(raw["cluster"])}
        comp = base._composite(raw)[0]
        st["norm"]["composite"] = np.sort(comp)
        st["meta"] = {
            "n_reference": int(n), "n_clusters": len(st["cluster_info"]), "n_noise": st["n_noise"],
            "hdbscan_min_cluster_size": int(mcs), "hdbscan_min_samples": int(ms),
            "weights": WEIGHTS, "band_cuts": BAND_CUTS, "features": FEATURES,
            "ae_iterations": int(ae.n_iter_), "ae_final_loss": float(ae.loss_),
            "ae_converged": bool(ae.n_iter_ < ae.max_iter),
            "cleaning": cleaning_log or {}, "seed": seed,
            "fitted_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__},
        }
        return base

    # ------------------------------------------------------------------ persistence
    def save(self, directory) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.clusterer, d / "hdbscan.joblib", compress=3)
        joblib.dump(self.iforest, d / "isolation_forest.joblib", compress=3)
        joblib.dump({"scaler": self.scaler, "model": self.ae}, d / "autoencoder.joblib", compress=3)
        joblib.dump(self.st, d / "reference_stats.joblib", compress=3)
        meta = dict(self.st["meta"])
        meta["clusters"] = {str(k): v for k, v in self.st["cluster_info"].items()}
        (d / "baseline_meta.json").write_text(json.dumps(meta, indent=2, default=float))

    @classmethod
    def load(cls, directory) -> "Baseline":
        d = Path(directory)
        ae = joblib.load(d / "autoencoder.joblib")
        return cls(joblib.load(d / "hdbscan.joblib"), joblib.load(d / "isolation_forest.joblib"),
                   ae["scaler"], ae["model"], joblib.load(d / "reference_stats.joblib"))

    # ------------------------------------------------------------------ features
    def _features(self, df: pd.DataFrame):
        """Feature matrix for rows with a valid value, plus context needed for scoring / reasons."""
        st = self.st
        v = df["value"].to_numpy(float)
        lv = np.log10(v)
        x1 = lv.reshape(-1, 1)
        labels, _ = approximate_predict(self.clusterer, x1)
        glosh = approximate_predict_scores(self.clusterer, x1)
        cpct = np.zeros(len(v))
        for lab in np.unique(labels):
            m = labels == lab
            cpct[m] = _midrank(st["cluster_sorted"][int(lab)], lv[m])

        cat, cat_known = _levels(df["category"], CATEGORIES, st["defaults"]["category"])
        met, met_known = _levels(df["method"], METHODS, st["defaults"]["method"])
        con, con_known = _levels(df["contract_type"], CONTRACTS, st["defaults"]["contract_type"])
        nt_raw = df["n_tenderers"].to_numpy(float)
        nt_known = np.isfinite(nt_raw)
        nt = np.where(nt_known, nt_raw, st["defaults"]["n_tenderers"])

        buyer = df["buyer"].fillna("").to_numpy(object)
        bprof = st["buyers"]
        buyer_known = np.array([b in bprof for b in buyer])
        med = np.array([bprof[b]["median"] if b in bprof else np.nan for b in buyer])
        sc = np.array([bprof[b]["scale"] if b in bprof else np.nan for b in buyer])
        for c, (m_, s_) in st["cat_profile"].items():                   # fallback 1: category profile
            f = np.isnan(med) & (cat == c)
            med[f], sc[f] = m_, s_
        f = np.isnan(med)                                                # fallback 2: global profile
        med[f], sc[f] = st["global_profile"]
        bz = np.clip((lv - med) / sc, -6, 6)

        tz, ndig = _trailing_zeros(v)
        d1, d12 = bf.leading_digits(v, 1), bf.leading_digits(v, 2)
        cols = {"log_value": lv, "cluster_pct": cpct, "buyer_z": bz, "buyer_median_log": med,
                "benford_d1_rarity": bf.rarity(d1, 1), "benford_d12_rarity": bf.rarity(d12, 2),
                "trailing_zeros": tz.astype(float), "round_frac": tz / ndig, "log_tenderers": np.log1p(nt)}
        for c in CATEGORIES:
            cols[f"cat_{c}"] = (cat == c).astype(float)
        for m_ in METHODS:
            cols[f"m_{m_}"] = (met == m_).astype(float)
        for c in CONTRACTS:
            cols[f"ct_{c}"] = (con == c).astype(float)
        X = pd.DataFrame(cols)[FEATURES]
        ctx = {"v": v, "lv": lv, "labels": labels, "glosh": glosh, "cpct": cpct, "cat": cat,
               "cat_known": cat_known, "method": met, "method_known": met_known, "contract_known": con_known,
               "nt_raw": nt_raw, "nt_known": nt_known, "buyer": buyer, "buyer_known": buyer_known,
               "bmed": med, "bz": bz, "tz": tz, "d12": d12,
               "buyer_display": df["buyer_display"].to_numpy(object) if "buyer_display" in df else buyer}
        return X, ctx

    def _raw_scores(self, X: pd.DataFrame, ctx: dict) -> dict:
        Xa = X.to_numpy()
        Xs = self.scaler.transform(Xa)
        err = (Xs - self.ae.predict(Xs)) ** 2
        return {"iforest": -self.iforest.score_samples(Xa), "autoencoder": err.mean(axis=1),
                "cluster": ctx["glosh"], "ae_err_by_feature": err}

    def _composite(self, raw: dict):
        nrm = self.st.get("norm")
        if nrm is None:      # during fitting: percentile against the raw scores themselves
            pct = {k: _midrank(np.sort(raw[k]), raw[k]) * 100 for k in ("iforest", "autoencoder", "cluster")}
        else:
            pct = {k: _midrank(nrm[k], raw[k]) * 100 for k in ("iforest", "autoencoder", "cluster")}
        comp = sum(WEIGHTS[k] * pct[k] for k in WEIGHTS)
        return comp, pct

    # ------------------------------------------------------------------ scoring
    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score every row of a standardised frame (columns from preprocess.standardise)."""
        out = pd.DataFrame(index=df.index)
        valid = (df["value"].notna() & (df["value"] > 0)).to_numpy()
        cols = ["risk_score", "risk_band", "cluster_id", "cluster", "cluster_percentile",
                "isolation_forest_pct", "autoencoder_pct", "cluster_outlier_pct", "reasons"]
        for c in cols:
            out[c] = np.nan if c not in ("risk_band", "cluster", "reasons") else ""
        out["risk_band"] = out["risk_band"].astype(object)
        if not valid.any():
            out["reasons"] = "Value missing or not positive: row not scored."
            return out
        X, ctx = self._features(df[valid])
        raw = self._raw_scores(X, ctx)
        comp, pct = self._composite(raw)
        risk = np.clip(_midrank(self.st["norm"]["composite"], comp) * 100, 0, 100)
        idx = out.index[valid]
        out.loc[idx, "risk_score"] = np.round(risk, 1)
        out.loc[idx, "risk_band"] = band_of(risk)
        out.loc[idx, "cluster_id"] = ctx["labels"]
        out.loc[idx, "cluster"] = [self.cluster_name(int(k)) for k in ctx["labels"]]
        out.loc[idx, "cluster_percentile"] = np.round(ctx["cpct"] * 100, 1)
        out.loc[idx, "isolation_forest_pct"] = np.round(pct["iforest"], 1)
        out.loc[idx, "autoencoder_pct"] = np.round(pct["autoencoder"], 1)
        out.loc[idx, "cluster_outlier_pct"] = np.round(pct["cluster"], 1)
        out.loc[idx, "reasons"] = self._reasons(ctx, pct, raw["ae_err_by_feature"])
        out.loc[~valid, "reasons"] = "Value missing or not positive: row not scored."
        return out

    def cluster_name(self, k: int) -> str:
        if k < 0:
            return "No dense value band (HDBSCAN noise)"
        info = self.st["cluster_info"][k]
        return f"Band {k}: {fmt_inr(info['lo'])} to {fmt_inr(info['hi'])}"

    def score_one(self, value, category=None, buyer=None, method=None, contract_type=None, n_tenderers=None):
        """Score one tender. Blank optional fields are treated as typical baseline values."""
        row = pd.DataFrame({
            "value": [float(value)], "category": [norm_category(category) if category else None],
            "method": [norm_method(method) if method else None],
            "contract_type": [norm_contract(contract_type) if contract_type else None],
            "buyer": [norm_buyer(buyer) if buyer else ""], "buyer_display": [buyer or ""],
            "n_tenderers": [float(n_tenderers) if n_tenderers not in (None, "") else np.nan]})
        res = self.score(row).iloc[0]
        X, ctx = self._features(row)
        ctx_info = {"value_log10": float(ctx["lv"][0]), "buyer_profile_used": bool(ctx["buyer_known"][0]),
                    "assumed": [f for f, k in (("category", ctx["cat_known"][0]), ("procurement method", ctx["method_known"][0]),
                                               ("contract type", ctx["contract_known"][0]),
                                               ("number of tenderers", ctx["nt_known"][0]),
                                               ("buyer profile", ctx["buyer_known"][0])) if not k]}
        return res, ctx_info

    # ------------------------------------------------------------------ reasons
    def _reasons(self, ctx: dict, pct: dict, err: np.ndarray) -> list[str]:
        st = self.st
        n = len(ctx["v"])
        R: list[list[str]] = [[] for _ in range(n)]
        # 1. value unusual for its value band
        for i in np.flatnonzero((ctx["cpct"] >= 0.95) | (ctx["cpct"] <= 0.05)):
            hi = ctx["cpct"][i] >= 0.5
            p = ctx["cpct"][i] if hi else 1 - ctx["cpct"][i]
            where = "its value band" if ctx["labels"][i] >= 0 else "all baseline tenders"
            extra = "" if ctx["labels"][i] >= 0 else " and it falls outside every dense value band"
            how = "every tender" if p >= 0.9995 else f"{100 * p:.1f}% of tenders"
            R[i].append(f"Unusually {'high' if hi else 'low'} value for {where}: {fmt_inr(ctx['v'][i])} is "
                        f"{'higher' if hi else 'lower'} than {how} there{extra}")
        # 2. value unusual for this buyer
        for i in np.flatnonzero(ctx["buyer_known"] & (np.abs(ctx["bz"]) >= 2.5)):
            R[i].append(f"Much {'larger' if ctx['bz'][i] > 0 else 'smaller'} than this buyer's usual tenders "
                        f"(typical about {fmt_inr(10 ** ctx['bmed'][i])})")
        # 3. round number
        share = st["round_tail"][np.minimum(ctx["tz"], 9)]
        for i in np.flatnonzero((ctx["tz"] >= 4) & (share <= ROUND_SHARE_MAX)):
            R[i].append(f"Very round number ({ctx['tz'][i]} trailing zeros); only {100 * share[i]:.1f}% of baseline "
                        f"tenders are this round")
        # 4. rare leading digits under Benford
        exp12 = bf.expected_share(ctx["d12"], 2)
        for i in np.flatnonzero(exp12 < BENFORD_RARE_SHARE):
            R[i].append(f"Leading digits '{ctx['d12'][i]}' are uncommon under Benford's Law "
                        f"(expected in about {100 * exp12[i]:.2f}% of values)")
        # 5. isolation forest
        for i in np.flatnonzero(pct["iforest"] >= 90):
            R[i].append(f"Isolation Forest isolates this tender easily: more unusual than {pct['iforest'][i]:.0f}% "
                        f"of baseline tenders")
        # 6. autoencoder
        groups: dict[str, list[int]] = {}
        for j, f in enumerate(FEATURES):
            groups.setdefault(FEATURE_GROUP[f], []).append(j)
        for i in np.flatnonzero(pct["autoencoder"] >= 90):
            top = sorted(groups, key=lambda g: -err[i, groups[g]].sum())[:2]
            R[i].append(f"Autoencoder reconstructs this tender poorly (worse than {pct['autoencoder'][i]:.0f}% of "
                        f"baseline); main gaps: {' and '.join(top)}")
        # 7. bidders and 8. method (only when the user supplied them)
        nsh = st["shares"]["n_tenderers"]
        for i in np.flatnonzero(ctx["nt_known"] & (ctx["nt_raw"] <= 1)):
            k = int(ctx["nt_raw"][i])
            R[i].append(f"{'Single bidder' if k == 1 else 'No bidders'} recorded; "
                        f"{100 * nsh.get(k, 0):.0f}% of baseline tenders have {k}")
        msh = st["shares"]["method"]
        for i in np.flatnonzero(ctx["method_known"]):
            s = msh.get(ctx["method"][i], 0)
            if s < 0.02:
                R[i].append(f"Procurement method '{ctx['method'][i]}' is used in only {100 * s:.2f}% of baseline tenders")
        return ["; ".join(r) if r else "No single feature stands out; the pattern is close to the baseline."
                for r in R]
