"""Tender Risk Calculator — Streamlit app.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from tenderrisk import benford as bf
from tenderrisk.charts import benford_chart, risk_gauge, score_hist
from tenderrisk.model import Baseline, fmt_inr
from tenderrisk.preprocess import (CATEGORIES, CONTRACTS, FIELD_LABELS, FIELDS, METHODS,
                                   detect_columns, standardise)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DISCLAIMER = "Risk score indicates statistical unusualness compared to a baseline, not proof of fraud."

st.set_page_config(page_title="Tender Risk Calculator", page_icon="📋", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.disclaimer {background:#fff4e5; border:1px solid #f0c987; border-radius:6px; padding:0.6rem 0.9rem;
             font-size:0.92rem; color:#5c4413; margin-bottom:0.9rem;}
.band-High {color:#b3362f; font-weight:600;}
.band-Medium {color:#a3760a; font-weight:600;}
.band-Low {color:#2f855a; font-weight:600;}
.small-note {color:#667085; font-size:0.85rem;}
div[data-testid="stMetricValue"] {font-size:1.7rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the fitted baseline...")
def load_baseline() -> Baseline:
    return Baseline.load(MODELS_DIR)


def band_html(band: str) -> str:
    return f'<span class="band-{band}">{band}</span>'


def require_baseline() -> Baseline | None:
    if not (MODELS_DIR / "baseline_meta.json").exists():
        st.error("No fitted baseline found in `models/`. Run `python scripts/fit_baseline.py --raw <your CSVs>` "
                 "first (see the README), then reload this app.")
        return None
    return load_baseline()


def sidebar_status(base: Baseline):
    m = base.st["meta"]
    with st.sidebar:
        st.markdown("### About this tool")
        st.write("A calculator-style screening tool for government tender values. It flags tenders that look "
                 "statistically unusual next to a baseline of past tenders, for a human auditor to review.")
        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
        with st.expander("Baseline details"):
            st.write(f"Fitted on **{m['n_reference']:,}** reference tenders ({m['fitted_utc']} UTC).")
            st.write(f"HDBSCAN found **{m['n_clusters']} value bands**; "
                     f"{m['n_noise']:,} reference tenders ({m['n_noise'] / m['n_reference'] * 100:.1f}%) "
                     "fall outside any dense band.")
            st.write("Score blend: Isolation Forest 40%, autoencoder 40%, value-band density 20%.")
            st.caption("Not fraud prediction — statistical unusualness only.")


# --------------------------------------------------------------------------------- Single tender page
def page_single(base: Baseline):
    st.subheader("Score a single tender")
    st.info("Benford's Law is **not** applied here. It is a test on the distribution of many leading digits and "
            "is meaningless for one value — it only appears in Upload File mode.", icon="ℹ️")

    with st.form("single_form"):
        c1, c2 = st.columns(2)
        with c1:
            value_str = st.text_input("Tender value, INR (required)", placeholder="e.g. 45,00,000 or 4500000")
            category = st.selectbox("Procurement category", ["(not specified)"] + CATEGORIES)
            buyer = st.text_input("Buyer / department (optional)", placeholder="e.g. Public Works Roads Department")
        with c2:
            method = st.selectbox("Procurement method", ["(not specified)"] + METHODS)
            contract_type = st.selectbox("Contract type", ["(not specified)"] + CONTRACTS)
            n_tenderers = st.text_input("Number of tenderers (optional)", placeholder="e.g. 3")
        submitted = st.form_submit_button("Calculate risk score", type="primary")

    if not submitted:
        return
    value = pd.to_numeric(pd.Series([value_str]).str.replace(r"(?i)rs\.?|inr|[₹$,\s]", "", regex=True),
                          errors="coerce").iloc[0]
    if pd.isna(value) or value <= 0:
        st.error("Enter a positive tender value to calculate a risk score.")
        return
    nt = pd.to_numeric(pd.Series([n_tenderers]), errors="coerce").iloc[0]
    res, ctx = base.score_one(value=value, category=None if category.startswith("(") else category,
                              buyer=buyer or None, method=None if method.startswith("(") else method,
                              contract_type=None if contract_type.startswith("(") else contract_type,
                              n_tenderers=nt if pd.notna(nt) else None)

    st.divider()
    left, right = st.columns([1, 1.4])
    with left:
        st.markdown(f"### Risk score: **{res.risk_score:.0f} / 100** &nbsp; {band_html(res.risk_band)}",
                    unsafe_allow_html=True)
        st.pyplot(risk_gauge(res.risk_score, res.risk_band), width="content")
        band_short = "No dense band (outlier)" if res.cluster_id < 0 else f"Band {int(res.cluster_id)}"
        st.metric("Value band", band_short)
        st.caption(res.cluster)
        if res.cluster_id >= 0:
            st.metric("Percentile within its value band", f"{res.cluster_percentile:.0f}th")
        st.caption(f"Entered value: {fmt_inr(value)}")
        if ctx["assumed"]:
            st.caption("Left blank, treated as typical baseline values: " + ", ".join(ctx["assumed"]) + ".")
    with right:
        st.markdown("**Why it scored this way**")
        no_standout = "No single feature stands out" in (res.reasons or "")
        reasons = [] if no_standout else ([r.strip() for r in res.reasons.split(";")] if res.reasons else [])
        if reasons and reasons != [""]:
            for r in reasons:
                st.markdown(f"- {r}")
        else:
            st.write("No single feature stands out — the pattern is close to the baseline.")
        with st.expander("Component scores (percentile vs. the reference baseline)"):
            st.write(f"Isolation Forest: {res.isolation_forest_pct:.0f}th percentile")
            st.write(f"Autoencoder reconstruction error: {res.autoencoder_pct:.0f}th percentile")
            st.write(f"Value-band density outlier score: {res.cluster_outlier_pct:.0f}th percentile")
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------------- Upload file page
def read_upload(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    return pd.read_csv(file, low_memory=False)


def column_mapper(columns: list[str], guess: dict) -> dict:
    st.markdown("**Column mapping** — auto-detected; change any that look wrong.")
    mapping = {}
    opts = ["(none)"] + columns
    cols = st.columns(3)
    for i, field in enumerate(FIELDS):
        default = guess.get(field)
        idx = opts.index(default) if default in opts else 0
        with cols[i % 3]:
            sel = st.selectbox(FIELD_LABELS[field], opts, index=idx, key=f"map_{field}")
        mapping[field] = None if sel == "(none)" else sel
    return mapping


def benford_block(values: np.ndarray, title_prefix: str = ""):
    n = len(values)
    c1, c2 = st.columns(2)
    for col, k in zip((c1, c2), (1, 2)):
        r = bf.benford_test(values, k)
        with col:
            label = "First digit" if k == 1 else "First two digits"
            st.markdown(f"**{title_prefix}{label}** (n = {r['n']:,})")
            if not r["reliable"]:
                st.warning(r["message"])
            else:
                st.write(f"chi-square = {r['chi2']:.1f} (df={r['df']}), p-value "
                        f"{p_text}, "
                        f"MAD = {r['mad']:.4f} ({r['mad_class']})")
                verdict_color = "band-Low" if r["verdict"] == "Conforms" else "band-High"
                st.markdown(f'Verdict: <span class="{verdict_color}">{r["verdict"]}</span>', unsafe_allow_html=True)
            st.pyplot(benford_chart(r), width="stretch")
    return


def page_upload(base: Baseline):
    st.subheader("Score a file of tenders")
    up = st.file_uploader("Upload a CSV or Excel file of tenders", type=["csv", "xlsx", "xls"])
    if up is None:
        st.caption("Try the sample files in `sample_data/` if you don't have one handy — one tiny, one large, "
                   "to see how the row-count warnings and Benford charts behave.")
        return
    try:
        raw = read_upload(up)
    except Exception as e:
        st.error(f"Could not read that file: {e}")
        return
    if raw.empty:
        st.error("The file has no rows.")
        return
    st.write(f"Loaded **{len(raw):,} rows**, **{len(raw.columns)} columns**.")

    guess = detect_columns(raw.columns)
    mapping = column_mapper(list(raw.columns), guess)
    if not mapping.get("value"):
        st.error("No value column selected. Pick the column holding the tender value above to continue.")
        return

    std = standardise(raw, mapping)
    n_missing_value = int(std["value"].isna().sum() + (std["value"] <= 0).sum())
    if n_missing_value:
        st.warning(f"{n_missing_value:,} of {len(std):,} rows have a missing or non-positive value and will not "
                   "be risk-scored (they are still counted in the file).")

    with st.spinner("Scoring every row..."):
        scores = base.score(std)
    result = pd.concat([raw.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)
    result = result.sort_values("risk_score", ascending=False, na_position="last")

    st.divider()
    st.markdown("### Row-level risk scores")
    band_counts = scores["risk_band"].value_counts()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows scored", f"{scores['risk_score'].notna().sum():,}")
    m2.metric("High risk", f"{band_counts.get('High', 0):,}")
    m3.metric("Medium risk", f"{band_counts.get('Medium', 0):,}")
    m4.metric("Low risk", f"{band_counts.get('Low', 0):,}")

    show_cols = [c for c in [mapping.get("value"), mapping.get("buyer"), mapping.get("category")] if c]
    display_cols = show_cols + ["risk_score", "risk_band", "cluster", "cluster_percentile", "reasons"]
    st.dataframe(result[display_cols], width="stretch", height=420,
                hide_index=True,
                column_config={"risk_score": st.column_config.NumberColumn("Risk score", format="%.1f"),
                              "reasons": st.column_config.TextColumn("Why", width="large")})
    csv_bytes = result.to_csv(index=False).encode("utf-8")
    st.download_button("Download ranked results as CSV", csv_bytes, file_name="tender_risk_scores.csv",
                       mime="text/csv")
    st.pyplot(score_hist(scores["risk_score"].dropna().to_numpy()), width="stretch")

    st.divider()
    st.markdown("### Multi-digit Benford's Law test (whole file)")
    values = std.loc[std["value"] > 0, "value"].to_numpy()
    benford_block(values)

    if scores["cluster_id"].notna().any():
        st.markdown("### Benford's Law by value band (first digit)")
        st.caption("Run separately within each value band the file has enough rows for; small bands are skipped.")
        joined = std.assign(cluster_id=scores["cluster_id"].to_numpy(), cluster=scores["cluster"].to_numpy())
        for cid, g in joined[joined.cluster_id.notna() & (joined.cluster_id >= 0)].groupby("cluster_id"):
            v = g.loc[g.value > 0, "value"].to_numpy()
            if len(v) < bf.MIN_N[1]:
                continue
            with st.expander(f"{g['cluster'].iloc[0]}  (n={len(v):,})"):
                r = bf.benford_test(v, 1)
                p_value = r["p_value"]
                p_text = "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"

                st.write(f"chi-square = {r['chi2']:.1f}, p-value {p_text}, "
                        f"verdict: {r['verdict']}")
                st.pyplot(benford_chart(r), width="stretch")

    st.divider()
    st.markdown("### Summary")
    r1, r2 = bf.benford_test(values, 1), bf.benford_test(values, 2)
    bullets = []
    if r1["reliable"]:
        p_value = r1["p_value"]
        p_text = "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"
        bullets.append(
            f"First-digit Benford test on the file: **{r1['verdict']}** (p {p_text})."
        )

    if r2["reliable"]:
        p_value = r2["p_value"]
        p_text = "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"
        bullets.append(
            f"First-two-digit Benford test on the file: **{r2['verdict']}** (p {p_text})."
        )

    high = int(band_counts.get("High", 0))
    bullets.append(
        f"**{high:,}** of {scores['risk_score'].notna().sum():,} scored tenders "
        "fall in the High risk band and are worth an auditor's first look."
    )
    for b in bullets:
        st.markdown(f"- {b}")
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------------- How it works page
def page_how_it_works(base: Baseline):
    m = base.st["meta"]
    st.subheader("How it works")
    st.markdown(f"""
This tool screens government tenders for **statistical unusualness**, to help an auditor decide what to look at
first. It does not decide fraud, and it does not use any labelled fraud examples — there aren't any confirmed-fraud
labels in this data.

**1. The baseline.** {m['n_reference']:,} past tenders (FY 2020-21 and 2021-22) were cleaned and used to fit three
models, once, offline:
- **HDBSCAN**, clustering tenders by log tender value into dense *value bands* ({m['n_clusters']} bands were found);
  a tender far from any band, or far from its own band's typical value, scores as unusual.
- **Isolation Forest**, which isolates each tender using its value, category, buyer profile, round-number pattern
  and Benford digit rarity — tenders that are easy to isolate score as unusual.
- A small **autoencoder** trained to reconstruct normal tenders from those same features; tenders it reconstructs
  poorly score as unusual.

**2. The risk score.** The three models' outputs are each converted to a percentile against the baseline, then
combined (Isolation Forest 40%, autoencoder 40%, value-band density 20%) into a single 0-100 score. Low is below
the 80th percentile, Medium is 80-95, High is above the 95th percentile of the baseline.

**3. Single-tender mode** scores one tender against this baseline. Benford's Law is not used here — it needs a
distribution of many values to mean anything.

**4. Upload-file mode** scores every row the same way, and separately runs the classic Benford's Law chi-square
test (first digit and first-two-digit) on the whole file, and again within each value band if there are enough
rows. A file's Benford result and its row-level risk scores are two different signals: Benford flags the file as a
whole; risk score flags individual tenders.

**5. Honesty limits.** There is no ground truth for which tenders in this data are actually fraudulent. The
`results/` folder has a synthetic-injection evaluation instead: known manipulations (inflated values, round-number
fabrication, Benford-violating digits) are injected into held-out data and the detection rate is measured. That
tells you how well the tool catches *those specific manipulations*, not how well it would catch real fraud.
""")
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------------- main
def main():
    base = require_baseline()
    if base is None:
        return
    st.title("Tender Risk Calculator")
    st.caption("A hybrid statistical / machine-learning screening tool for government procurement tenders")
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
    sidebar_status(base)
    tab1, tab2, tab3 = st.tabs(["Single Tender", "Upload File", "How it works"])
    with tab1:
        page_single(base)
    with tab2:
        page_upload(base)
    with tab3:
        page_how_it_works(base)


if __name__ == "__main__":
    main()
