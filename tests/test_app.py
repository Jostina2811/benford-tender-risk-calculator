"""End-to-end tests of app.py using Streamlit's AppTest (no browser needed).

    python tests/test_app.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest   # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  OK  " if cond else "FAIL  ") + name + (f" — {detail}" if detail and not cond else ""))


def fresh_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    return at


def test_loads_without_error():
    print("\n== App loads ==")
    at = fresh_app()
    check("no exception on load", not at.exception, str(at.exception[0].value) if at.exception else "")
    check("title rendered", any("Tender Risk Calculator" in t.value for t in at.title))
    check("disclaimer visible", any("not proof of fraud" in m.value for m in at.markdown))
    return at


def test_single_tender_high_risk():
    print("\n== Single tender: extreme low value (expect High) ==")
    at = fresh_app()
    at.tabs[0].text_input(key="single_form-value_str" if False else None)  # placeholder, real lookup below
    ti = [w for w in at.text_input if "Tender value" in w.label][0]
    ti.set_value("1000")
    sb = [w for w in at.selectbox if w.label == "Procurement category"][0]
    sb.set_value("Goods")
    btn = at.button[0]
    btn.click().run()
    check("no exception after submit", not at.exception, str(at.exception[0].value) if at.exception else "")
    md = " ".join(m.value for m in at.markdown)
    check("risk score shown", "Risk score:" in md)
    check("High band shown for extreme low value", "band-High" in md, md[:300])
    check("reasons shown", any("Unusually" in m.value or "Isolation" in m.value for m in at.markdown))
    check("pyplot rendered (gauge)", len(at.image) >= 1)
    return at


def test_single_tender_requires_value():
    print("\n== Single tender: blank value rejected ==")
    at = fresh_app()
    btn = at.button[0]
    btn.click().run()
    check("no exception on empty submit", not at.exception, str(at.exception[0].value) if at.exception else "")
    check("error shown for missing value", len(at.error) >= 1 and "positive tender value" in at.error[0].value)


def test_upload_tiny_file():
    print("\n== Upload file: tiny (40 rows) — expect reliability warnings ==")
    at = fresh_app()
    content = (ROOT / "sample_data" / "sample_tiny_40rows.csv").read_bytes()
    at.file_uploader[0].set_value(("sample_tiny_40rows.csv", content, "text/csv"))
    at.run()
    check("no exception after upload", not at.exception, str(at.exception[0].value) if at.exception else "")
    check("row count detected", any("40 rows" in m.value for m in at.markdown))
    check("value column auto-detected", any(sb.label == "Tender value (required)" and sb.value == "Tender Value (INR)"
                                             for sb in at.selectbox))
    warn_text = " ".join(w.value for w in at.warning)
    check("first-digit reliability warning", "100" in warn_text and "first-digit" in warn_text, warn_text[:200])
    check("first-two-digit reliability warning", "1,000" in warn_text or "1000" in warn_text, warn_text[:200])
    check("download button present", len(at.download_button) >= 1)
    return at


def test_upload_large_messy_headers():
    print("\n== Upload file: large (3000 rows), messy/renamed headers ==")
    at = fresh_app()
    content = (ROOT / "sample_data" / "sample_large_3000rows.csv").read_bytes()
    at.file_uploader[0].set_value(("sample_large_3000rows.csv", content, "text/csv"))
    at.run()
    check("no exception after upload", not at.exception, str(at.exception[0].value) if at.exception else "")
    value_sb = [sb for sb in at.selectbox if sb.label == "Tender value (required)"][0]
    check("value column auto-detected despite rename", value_sb.value == "tender_value_amount", value_sb.value)
    buyer_sb = [sb for sb in at.selectbox if "Buyer" in sb.label][0]
    check("buyer column auto-detected", buyer_sb.value == "buyer_name", buyer_sb.value)
    md = " ".join(m.value for m in at.markdown)
    check("row-level scores section shown", "Row-level risk scores" in md)
    metrics = {m.label: m.value for m in at.metric}
    check("rows scored metric present", "Rows scored" in metrics, str(metrics))
    check("High risk metric present", "High risk" in metrics, str(metrics))
    check("dataframe of results rendered", len(at.dataframe) >= 1)
    check("benford section shown", "Multi-digit Benford" in md)
    check("per-band benford section shown (large file)", "Benford's Law by value band" in md)
    check("summary section shown", "Summary" in md)
    check("at least 3 pyplot figures (hist + benford charts)", len(at.image) >= 3, str(len(at.image)))
    return at


def test_upload_missing_value_column():
    print("\n== Upload file: no usable value column ==")
    at = fresh_app()
    bad = b"name,department\nfoo,bar\nbaz,qux\n"
    at.file_uploader[0].set_value(("no_value_col.csv", bad, "text/csv"))
    at.run()
    check("no exception", not at.exception, str(at.exception[0].value) if at.exception else "")
    sel = [sb for sb in at.selectbox if sb.label == "Tender value (required)"][0]
    check("value column left unset", sel.value == "(none)", sel.value)
    check("missing-value-column error shown", any("No value column selected" in e.value for e in at.error))


def test_how_it_works_tab():
    print("\n== How it works tab ==")
    at = fresh_app()
    md = " ".join(m.value for m in at.markdown)
    check("how it works content present", "HDBSCAN" in md and "autoencoder" in md and "synthetic-injection" in md)


if __name__ == "__main__":
    t0 = time.time()
    test_loads_without_error()
    test_single_tender_high_risk()
    test_single_tender_requires_value()
    test_upload_tiny_file()
    test_upload_large_messy_headers()
    test_upload_missing_value_column()
    test_how_it_works_tab()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed, in {time.time() - t0:.1f}s")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
