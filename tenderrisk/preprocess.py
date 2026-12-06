"""Cleaning and column standardisation shared by the offline fit and the app."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

FIELDS = ["value", "category", "buyer", "method", "contract_type", "n_tenderers"]
FIELD_LABELS = {
    "value": "Tender value (required)",
    "category": "Procurement category",
    "buyer": "Buyer / department",
    "method": "Procurement method",
    "contract_type": "Contract type",
    "n_tenderers": "Number of tenderers",
}
# Header aliases (compared after lower-casing and removing non-alphanumerics)
ALIASES = {
    "value": ["tender/value/amount", "tendervalue", "estimatedvalue", "estimatedcost", "tenderamount",
              "estimatedamount", "contractvalue", "value", "amount"],
    "category": ["tender/mainprocurementcategory", "mainprocurementcategory", "procurementcategory",
                 "maincategory", "category"],
    "buyer": ["buyer/name", "buyername", "buyer", "department", "procuringentity", "organisation",
              "organization", "dept"],
    "method": ["tender/procurementmethod", "procurementmethod", "tendertype", "method"],
    "contract_type": ["tender/contracttype", "contracttype"],
    "n_tenderers": ["tender/numberoftenderers", "numberoftenderers", "numberofbidders", "bidders",
                    "tenderers", "numbids"],
}
ID_ALIASES = ["tender/id", "tenderid", "ocid", "id", "reference"]
TITLE_ALIASES = ["tender/title", "title", "tendertitle", "description", "name"]

CATEGORIES = ["Works", "Goods", "Services"]
METHODS = ["Open Tender", "Limited", "Single", "Global"]
CONTRACTS = ["Item Rate", "Works", "Supply", "Lump-sum", "Turn-key", "Other"]


def _flat(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def detect_columns(columns) -> dict:
    """Best-guess mapping {field: column name or None} from a file's headers."""
    cols = list(columns)
    flat = {c: _flat(c) for c in cols}
    used, mapping = set(), {}
    for field in FIELDS:
        found = None
        for alias in ALIASES[field]:                       # exact match first
            for c in cols:
                if c not in used and flat[c] == _flat(alias):
                    found = c
                    break
            if found:
                break
        if not found and field != "value":                  # then loose containment
            for alias in ALIASES[field]:
                a = _flat(alias)
                if len(a) < 6:
                    continue
                for c in cols:
                    if c not in used and a in flat[c]:
                        found = c
                        break
                if found:
                    break
        if not found and field == "value":
            for c in cols:
                if c not in used and any(t in flat[c] for t in ("value", "amount", "cost", "estimate")):
                    found = c
                    break
        mapping[field] = found
        if found:
            used.add(found)
    return mapping


def find_column(columns, aliases) -> str | None:
    flat = {c: _flat(c) for c in columns}
    for a in aliases:
        for c in columns:
            if flat[c] == _flat(a):
                return c
    return None


def parse_value(series: pd.Series) -> pd.Series:
    """Numeric tender values; tolerates '1,25,000.50' / '₹ 5,000' style text."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    # strip thousands separators (incl. Indian 12,34,567 grouping), spaces and currency marks
    cleaned = series.astype(str).str.replace(r"(?i)rs\.?|inr|[₹$,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def norm_buyer(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    t = re.sub(r"\blimited\b", "ltd", t)
    return re.sub(r"\s+", " ", t).strip()


def norm_category(s) -> str | None:
    t = str(s).strip().lower() if s is not None and not (isinstance(s, float) and np.isnan(s)) else ""
    if t.startswith("work"):
        return "Works"
    if t.startswith(("good", "suppl")):
        return "Goods"
    if t.startswith(("serv", "consult")):
        return "Services"
    return None


def norm_method(s) -> str | None:
    t = str(s).strip().lower() if s is not None and not (isinstance(s, float) and np.isnan(s)) else ""
    if not t or t == "nan":
        return None
    if "single" in t:
        return "Single"
    if "global" in t:
        return "Global"
    if "limited" in t:
        return "Limited"
    if "open" in t:
        return "Open Tender"
    return None


def norm_contract(s) -> str | None:
    t = str(s).strip().lower() if s is not None and not (isinstance(s, float) and np.isnan(s)) else ""
    if not t or t == "nan":
        return None
    if "item" in t:
        return "Item Rate"
    if t.startswith("work"):
        return "Works"
    if t.startswith(("suppl", "buy")):
        return "Supply"
    if "lump" in t:
        return "Lump-sum"
    if "turn" in t:
        return "Turn-key"
    return "Other"


def standardise(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Return a frame with the standard columns, one row per input row (index kept)."""
    out = pd.DataFrame(index=df.index)
    out["value"] = parse_value(df[mapping["value"]]) if mapping.get("value") else np.nan

    def col(field):
        c = mapping.get(field)
        return df[c] if c else pd.Series([None] * len(df), index=df.index)

    out["category"] = col("category").map(norm_category)
    out["method"] = col("method").map(norm_method)
    out["contract_type"] = col("contract_type").map(norm_contract)
    out["buyer"] = col("buyer").map(norm_buyer)
    out["buyer_display"] = col("buyer").astype(object).where(col("buyer").notna(), "")
    nt = pd.to_numeric(col("n_tenderers"), errors="coerce")
    out["n_tenderers"] = nt.where(nt >= 0)
    return out


def clean_reference(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the combined raw OCDS tender data into the reference dataset.

    Steps: parse value -> drop missing / non-positive -> normalise names -> drop exact
    duplicates (same title, value and buyer) so a repeated record cannot sit on both sides of
    a train / test split.
    """
    mapping = detect_columns(raw.columns)
    std = standardise(raw, mapping)
    tid = find_column(raw.columns, ID_ALIASES)
    ttl = find_column(raw.columns, TITLE_ALIASES)
    std["tender_id"] = raw[tid].astype(str) if tid else raw.index.astype(str)
    std["title"] = raw[ttl].astype(str) if ttl else ""
    if "fiscal_year" in raw.columns:
        std["fiscal_year"] = raw["fiscal_year"]
    cls = find_column(raw.columns, ["tenderclassification/description"])
    if cls:
        std["classification"] = raw[cls]
    log = {"raw_rows": int(len(std))}
    log["value_missing"] = int(std["value"].isna().sum())
    log["value_non_positive"] = int((std["value"] <= 0).sum())
    ok = std[std["value"] > 0].copy()
    log["rows_with_positive_value"] = int(len(ok))
    dup = ok.duplicated(["title", "value", "buyer"], keep="first")
    log["exact_duplicates_removed"] = int(dup.sum())
    ok = ok[~dup].reset_index(drop=True)
    log["final_rows"] = int(len(ok))
    log["buyers"] = int(ok["buyer"].nunique())
    return ok, log
