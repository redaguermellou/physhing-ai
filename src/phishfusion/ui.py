"""Interface SOC Streamlit pour PhishFusion AI."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from phishfusion import __version__
from phishfusion.audit import generate_markdown_report, log_analysis, read_audit_logs
from phishfusion.config import EVAL_RESULTS_PATH, SAMPLES_DATA_DIR
from phishfusion.email_parser import parse_eml_bytes, parse_raw_input
from phishfusion.models.fusion import AnalysisResult, PhishFusionAnalyzer

st.set_page_config(
    page_title="PhishFusion AI — Email & URL Threat Analyzer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .pf-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
    }
    .pf-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .pf-meta {
        font-family: monospace;
        font-size: 0.82rem;
        opacity: 0.75;
    }
    .pf-verdict-card {
        border-left: 5px solid;
        padding: 1rem 1.25rem;
        border-radius: 4px;
        background: rgba(128, 128, 128, 0.06);
        margin-bottom: 1rem;
    }
    .pf-verdict-PHISHING { border-color: #dc2626; }
    .pf-verdict-SUSPICIOUS { border-color: #d97706; }
    .pf-verdict-LEGITIMATE { border-color: #16a34a; }
    .pf-verdict-label {
        font-family: monospace;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .pf-score-big {
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.15;
        margin: 0.2rem 0 0.4rem 0;
    }
    .pf-signal-item {
        padding: 0.45rem 0.65rem;
        margin-bottom: 0.35rem;
        border-radius: 3px;
        background: rgba(128, 128, 128, 0.07);
        font-size: 0.9rem;
    }
    .pf-section-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.7;
        margin: 1rem 0 0.45rem 0;
    }
</style>
"""


@st.cache_resource
def load_analyzer() -> PhishFusionAnalyzer:
    return PhishFusionAnalyzer()


def _render_result(result: AnalysisResult) -> None:
    verdict_colors = {
        "PHISHING": "#dc2626",
        "SUSPICIOUS": "#d97706",
        "LEGITIMATE": "#16a34a",
    }
    accent = verdict_colors.get(result.verdict, "#64748b")

    st.markdown(
        f"""
        <div class="pf-verdict-card pf-verdict-{result.verdict}">
            <div class="pf-verdict-label" style="color: {accent};">{result.verdict}</div>
            <div class="pf-score-big">{result.risk_score:.1f} <span style="font-size:1rem;font-weight:400;opacity:0.65;">/ 100 risk score</span></div>
            <div style="font-size:0.9rem;opacity:0.9;">{result.explanation}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Text ({result.text_backend})", f"{result.text_score * 100:.1f}%")
    m2.metric("URL (XGBoost)", f"{result.url_score * 100:.1f}%")
    m3.metric("Headers / HTML", f"{result.header_score * 100:.1f}%")

    st.markdown('<div class="pf-section-title">Detected Signals</div>', unsafe_allow_html=True)
    for sig in result.signals:
        st.markdown(f'<div class="pf-signal-item">{sig}</div>', unsafe_allow_html=True)

    if result.urls_analyzed:
        st.markdown(
            '<div class="pf-section-title">Extracted URLs (Passive Inspection)</div>',
            unsafe_allow_html=True,
        )
        url_df = pd.DataFrame(result.urls_analyzed)
        url_df.columns = ["URL", "Risk Score"]
        st.dataframe(url_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="pf-section-title">Verification Steps</div>', unsafe_allow_html=True)
    for adv in result.verification_advice:
        st.write(f"- {adv}")

    md_report = generate_markdown_report(result)
    st.download_button(
        "Export Report (.md)",
        data=md_report,
        file_name="phishfusion_report.md",
        mime="text/markdown",
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        analyzer = load_analyzer()
    except Exception as exc:
        st.error(
            f"Models not loaded ({exc}). Run `python scripts/prepare_data.py` and `python scripts/train_and_eval.py`."
        )
        return

    st.markdown(
        f"""
        <div class="pf-header">
            <div class="pf-title">PhishFusion AI</div>
            <div class="pf-meta">v{__version__} &nbsp;|&nbsp; backend: {analyzer.text_model.backend} &nbsp;|&nbsp; passive URL inspection (no outbound requests)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_analyze, tab_eval, tab_audit = st.tabs(["Analyzer", "Evaluation & Ablation", "Audit Log"])

    with tab_analyze:
        col_in, col_out = st.columns([5, 6], gap="large")

        result: AnalysisResult | None = None

        with col_in:
            mode = st.radio(
                "Input source",
                ["Demo sample (.eml)", "Upload .eml", "Text + URL"],
                horizontal=True,
                label_visibility="collapsed",
            )

            if mode == "Demo sample (.eml)":
                samples = sorted(SAMPLES_DATA_DIR.glob("*.eml")) if SAMPLES_DATA_DIR.exists() else []
                if not samples:
                    st.warning("No .eml files found in data/samples/.")
                else:
                    chosen = st.selectbox(
                        "Select sample",
                        samples,
                        format_func=lambda p: p.name,
                    )
                    raw_bytes = chosen.read_bytes()
                    st.text_area(
                        "Raw .eml preview",
                        value=raw_bytes.decode("utf-8", errors="replace"),
                        height=260,
                        disabled=True,
                    )
                    if st.button("Run Analysis", type="primary", use_container_width=True):
                        t0 = time.perf_counter()
                        parsed = parse_eml_bytes(raw_bytes)
                        result = analyzer.analyze(parsed)
                        log_analysis(
                            result, "eml_sample", chosen.name, (time.perf_counter() - t0) * 1000.0
                        )

            elif mode == "Upload .eml":
                uploaded = st.file_uploader("Upload an .eml file", type=["eml"])
                if uploaded is not None:
                    raw_bytes = uploaded.read()
                    st.text_area(
                        "File preview",
                        value=raw_bytes.decode("utf-8", errors="replace")[:2500],
                        height=220,
                        disabled=True,
                    )
                    if st.button("Run Analysis", type="primary", use_container_width=True):
                        t0 = time.perf_counter()
                        parsed = parse_eml_bytes(raw_bytes)
                        result = analyzer.analyze(parsed)
                        log_analysis(
                            result,
                            "eml_upload",
                            raw_bytes.decode("utf-8", errors="replace"),
                            (time.perf_counter() - t0) * 1000.0,
                        )

            else:
                sender = st.text_input("From", placeholder="security@example.com")
                reply_to = st.text_input("Reply-To (optional)", placeholder="support@other-domain.xyz")
                subject = st.text_input("Subject", placeholder="Urgent: account verification required")
                body = st.text_area("Body (plain text or HTML)", height=150)
                urls_raw = st.text_area("Additional URLs (one per line)", height=70)
                if st.button("Run Analysis", type="primary", use_container_width=True) and body.strip():
                    explicit_urls = [u.strip() for u in urls_raw.splitlines() if u.strip()]
                    t0 = time.perf_counter()
                    parsed = parse_raw_input(
                        subject=subject,
                        body=body,
                        sender=sender,
                        reply_to=reply_to,
                        explicit_urls=explicit_urls,
                    )
                    result = analyzer.analyze(parsed)
                    log_analysis(
                        result, "text", f"{subject}\n{body}", (time.perf_counter() - t0) * 1000.0
                    )

        with col_out:
            if result is not None:
                _render_result(result)
            else:
                st.caption("Select an email or enter text on the left, then click **Run Analysis**.")

    with tab_eval:
        if EVAL_RESULTS_PATH.exists():
            eval_data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            metrics_df = pd.DataFrame(eval_data["models"]).T
            st.markdown("#### Held-out Test Set Comparison (Baseline vs Ablation)")
            st.dataframe(metrics_df, use_container_width=True)

            st.bar_chart(metrics_df[["macro_f1", "phishing_recall", "pr_auc"]])

            err = eval_data.get("error_analysis", {})
            c1, c2 = st.columns(2)
            c1.metric("False Positives (FP)", err.get("false_positives_count", 0))
            c2.metric("False Negatives (FN)", err.get("false_negatives_count", 0))
            if err.get("examples"):
                st.markdown("#### Misclassified Test Samples")
                st.dataframe(pd.DataFrame(err["examples"]), use_container_width=True, hide_index=True)
        else:
            st.info("Run `python scripts/train_and_eval.py` to generate evaluation metrics.")

    with tab_audit:
        entries = read_audit_logs(limit=100)
        if entries:
            df_logs = pd.DataFrame(entries)
            verdicts = ["ALL"] + sorted(df_logs["verdict"].unique().tolist())
            selected_verdict = st.selectbox("Filter by verdict", verdicts)
            if selected_verdict != "ALL":
                df_logs = df_logs[df_logs["verdict"] == selected_verdict]
            st.dataframe(df_logs, use_container_width=True, hide_index=True)
        else:
            st.caption("No audit entries recorded yet.")


if __name__ == "__main__":
    main()
