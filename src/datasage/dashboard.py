"""Streamlit dashboard for evidence-based diagnostics.

Uploaded files are handled in temporary storage and deleted after analysis.
"""
from __future__ import annotations

from hashlib import sha256
from html import escape as escape_html
import json
import os
from pathlib import Path
import tempfile

import pandas as pd

from datasage.ingestion import MAX_BYTES, SUPPORTED, load_dataset
from datasage.explanations import explain_finding, overall_summary
from datasage.history_store import save_investigation, list_investigations
from datasage.llm_explanations import explain_with_llm
from datasage.reporting import render_html
from datasage.ui_theme import hero, install, sidebar
from datasage.workflow import build_workflow

# Public deployments must not persist visitors' reports on a shared host.
PUBLIC_DEMO = os.getenv("DATASAGE_PUBLIC_DEMO") == "1"
MIB = 1024 * 1024
PUBLIC_LIMIT_BYTES = 10 * MIB
PUBLIC_MAX_ROWS = 100_000
PUBLIC_MAX_COLUMNS = 100
FINDINGS_PER_PAGE = 15


def _upload_policy(raw: bytes, filename: str) -> tuple[str, dict[str, int]]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError("Unsupported file format")
    max_bytes = PUBLIC_LIMIT_BYTES if PUBLIC_DEMO else MAX_BYTES
    if PUBLIC_DEMO and suffix != ".csv":
        raise ValueError("Public demo accepts CSV files only")
    if len(raw) > max_bytes:
        raise ValueError(f"File exceeds the {max_bytes // MIB} MiB limit")
    limits = {"max_rows": PUBLIC_MAX_ROWS, "max_columns": PUBLIC_MAX_COLUMNS} if PUBLIC_DEMO else {}
    return suffix, limits


def analyze_upload(uploaded_bytes: bytes, filename: str, target_column: str | None = None,
                   prediction_context: str | None = None, investigation_mode: str = "rules") -> dict:
    """Analyze uploaded bytes using existing read-only workflow."""
    suffix, limits = _upload_policy(uploaded_bytes, filename)
    with tempfile.TemporaryDirectory(prefix="datasage-") as folder:
        path = Path(folder) / ("upload" + suffix)
        path.write_bytes(uploaded_bytes)
        state = {"dataset_path": str(path), "ingestion_limits": limits}
        if target_column is not None:
            state["target_column"] = target_column
        if prediction_context:
            state["prediction_context"] = prediction_context
        state["investigation_mode"] = investigation_mode
        return build_workflow().invoke(state)["final_report"]


def filter_findings(report: dict, statuses: list[str] | None = None,
                    severities: list[str] | None = None) -> list[dict]:
    """Filter findings without modifying verification status."""
    statuses = statuses if statuses is not None else ["verified", "rejected", "not_verified"]
    rows = []
    for status in statuses:
        for item in report["findings"].get(status, []):
            if severities is None or item["severity"] in severities:
                rows.append(item)
    return rows


def make_sample_csv() -> bytes:
    """Small deterministic synthetic dataset; never presented as real customer data."""
    data = pd.DataFrame({
        "customer_id": [f"C-{i:03d}" for i in range(1, 81)],
        "segment": ["retail" if i % 5 else "enterprise" for i in range(80)],
        "monthly_spend": [None if i % 11 == 0 else (59 + i * 4 if i < 72 else 1100 + i * 9)
                          for i in range(80)],
        "days_active": [i * 2 % 91 for i in range(80)],
        "churn": [int(i % 7 == 0) for i in range(80)],
        "churn_proxy": [int(i % 7 == 0) for i in range(80)],
    })
    data["renewals"] = [(i % 91) // 7 for i in range(80)]
    data.loc[79, "renewals"] = data.loc[78, "renewals"]
    data.loc[79, ["customer_id", "segment", "monthly_spend", "days_active",
                  "churn", "churn_proxy"]] = data.loc[
        78, ["customer_id", "segment", "monthly_spend", "days_active",
             "churn", "churn_proxy"]
    ].to_numpy()
    return data.to_csv(index=False).encode("utf-8")


def _heading(st, title: str, description: str = "") -> None:
    st.markdown(
        '<div class="ds-section"><div>'
        f'<h2>{escape_html(title)}</h2>'
        f'<p>{escape_html(description)}</p></div></div>',
        unsafe_allow_html=True,
    )


def _render_columns(st, columns: list[dict]) -> None:
    if not columns:
        st.info("This report has no column profiles.")
        return

    selected = st.selectbox("Column", range(len(columns)),
                            format_func=lambda index: columns[index]["name"], key="ds_column")
    column = columns[selected]
    metrics = st.columns(4)
    metrics[0].metric("Data type", column["dtype"])
    metrics[1].metric("Observed", f"{column['non_null_count']:,}")
    metrics[2].metric("Missing", f"{column['null_count']:,}")
    metrics[3].metric("Distinct observed", f"{column['unique_non_null']:,}")
    if "quantiles" in column:
        st.caption(f"{column['finite_count']:,} finite values · "
                   f"{column['nonfinite_count']:,} non-finite values excluded")
        stats_col, chart_col = st.columns([1, 2], gap="large")
        with stats_col:
            st.dataframe(pd.DataFrame(column["quantiles"].items(), columns=["Statistic", "Value"]),
                         hide_index=True, use_container_width=True)
            st.caption("Percentiles use the nearest observed value.")
        with chart_col:
            bins = column["histogram"]
            if len(bins) > 1:
                import altair as alt

                histogram = alt.Chart(pd.DataFrame(bins)).mark_bar(color="#59e2cd").encode(
                    x=alt.X("start:Q", title="Value", scale=alt.Scale(zero=False)),
                    x2="end:Q",
                    y=alt.Y("count:Q", title="Rows"),
                    tooltip=["start:Q", "end:Q", "count:Q"],
                )
                st.altair_chart(histogram, use_container_width=True)
            else:
                st.info("The finite values in this column are identical.")
    elif "frequencies" in column:
        st.bar_chart(pd.DataFrame(column["frequencies"]), x="value", y="count",
                     color="#59e2cd", use_container_width=True)
        st.caption("Category counts exclude missing values.")
    elif column["non_null_count"] == 0:
        st.info("This column has no observed values.")
    elif "finite_count" in column:
        st.info("This column has no finite values to summarize.")
    else:
        st.caption("Category charts are available for columns with up to 20 distinct values.")


def _render_relationships(st, relationships: dict) -> None:
    examined = relationships.get("examined_columns", [])
    pairs = relationships.get("pairs", [])
    if not pairs:
        st.info("No numeric pairs had enough shared finite values and variation for correlation.")
    else:
        left, right = st.columns(2)
        focus = left.selectbox("Focus on a column", [None, *examined],
                               format_func=lambda value: value if value is not None else "All columns",
                               key="ds_relationship_column")
        min_strength = right.slider("Minimum absolute correlation", 0.0, 1.0, 0.0, 0.05)
        matching = [pair for pair in pairs if abs(pair["pearson_r"]) >= min_strength
                    and (focus is None or focus in (pair["left"], pair["right"]))]
        if matching:
            table = pd.DataFrame(matching).rename(columns={
                "left": "Column A", "right": "Column B",
                "paired_rows": "Shared finite rows", "pearson_r": "Pearson r",
            })
            st.dataframe(table, height=min(480, 38 + len(table) * 36), hide_index=True,
                         use_container_width=True,
                         column_config={"Pearson r": st.column_config.NumberColumn(format="%.3f")})
        else:
            st.info("No pairs match these filters.")
    if examined:
        st.caption(
            f"Examined {len(examined)} of {relationships['eligible_columns']} eligible numeric columns "
            f"in dataset order. Each reported pair uses at least {relationships['minimum_paired_rows']} "
            "shared finite rows. Correlation measures linear association."
        )


def _footnote(st) -> None:
    st.markdown(
        '<div class="ds-foot">DataSage Studio · Evidence before explanations · '
        'Read-only dataset analysis</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="DataSage Studio",
        page_icon="🧬", layout="wide", initial_sidebar_state="expanded"
    )
    install(st)
    sidebar(st, PUBLIC_DEMO)
    hero(st)

    upload_mib = (PUBLIC_LIMIT_BYTES if PUBLIC_DEMO else MAX_BYTES) // MIB
    formats = ["csv"] if PUBLIC_DEMO else ["csv", "xlsx", "parquet"]
    left, right = st.columns([2.2, 1], gap="large")
    with left:
        _heading(st, "Upload a dataset")
        uploaded = st.file_uploader(
            "Dataset file",
            type=formats,
            max_upload_size=upload_mib,
            label_visibility="collapsed",
        )
        if PUBLIC_DEMO:
            st.caption(f"CSV · {upload_mib} MiB · {PUBLIC_MAX_ROWS:,} rows · "
                       f"{PUBLIC_MAX_COLUMNS} columns · Non-sensitive data only")
        else:
            st.caption(f"CSV, Excel or Parquet · {upload_mib} MiB per file")
    with right:
        _heading(st, "Explore the sample", "Try the analysis on a synthetic customer dataset.")
        if uploaded is None and not st.session_state.get("ds_demo_active"):
            if st.button("Load sample dataset", key="ds_load_sample", use_container_width=True):
                st.session_state["ds_demo_active"] = True

    if uploaded is not None:
        raw, filename = uploaded.getvalue(), uploaded.name
        using_sample = False
    elif st.session_state.get("ds_demo_active"):
        raw, filename = make_sample_csv(), "datasage_synthetic_customers.csv"
        using_sample = True
    else:
        st.session_state.pop("ds_preview", None)
        _footnote(st)
        return

    if using_sample:
        st.caption("Synthetic customer dataset loaded.")
        if st.button("Clear sample"):
            st.session_state["ds_demo_active"] = False
            st.session_state.pop("datasage_report", None)
            st.session_state.pop("datasage_file", None)
            st.session_state.pop("ds_preview", None)
            st.rerun()

    try:
        suffix, limits = _upload_policy(raw, filename)
        preview_key = (filename, sha256(raw).hexdigest(), PUBLIC_DEMO)
        cached = st.session_state.get("ds_preview")
        if cached is None or cached[0] != preview_key:
            with tempfile.TemporaryDirectory(prefix="datasage-preview-") as folder:
                path = Path(folder) / ("preview" + suffix)
                path.write_bytes(raw)
                frame, metadata = load_dataset(path, **limits)
                preview = frame.head(15).copy()
                del frame
            cached = (preview_key, preview, metadata)
            st.session_state["ds_preview"] = cached
        _, preview, metadata = cached
        columns = list(preview.columns)
    except (ValueError, OSError, UnicodeError, ImportError, KeyError) as exc:
        st.session_state.pop("ds_preview", None)
        st.error(f"Unable to read dataset: {exc}")
        return

    _heading(st, "Dataset preview", filename)
    metrics = st.columns(3)
    metrics[0].metric("Rows", f"{metadata.rows:,}")
    metrics[1].metric("Columns", f"{metadata.columns:,}")
    metrics[2].metric("File size", f"{len(raw) / MIB:.2f} MiB" if len(raw) >= MIB
                      else f"{len(raw) / 1024:.1f} KiB")
    with st.expander("Preview first 15 rows"):
        st.dataframe(preview, use_container_width=True, hide_index=True)

    _heading(st, "Analysis settings", "Choose a target to include model-risk checks.")
    target_col, planner_col = st.columns([1, 1], gap="large")
    with target_col:
        target = st.selectbox(
            "Prediction target (optional)", [None] + columns,
            format_func=lambda v: "No target selected" if v is None else str(v),
        )
    with planner_col:
        planner_label = st.selectbox(
            "Investigation supervisor",
            ["Evidence-driven (local, no API)"] if PUBLIC_DEMO else
            ["Evidence-driven (local, no API)", "LLM-guided (opt-in API)"],
        )
    investigation_mode = "llm" if planner_label.startswith("LLM") else "rules"
    if investigation_mode == "llm" and not os.getenv("OPENAI_API_KEY"):
        st.warning("LLM planning requires OPENAI_API_KEY. Use local mode without credentials.")

    with st.expander("⚙  Advanced · Prediction context and source evidence"):
        context = st.text_area(
            "Prediction-time context (optional)",
            placeholder="Describe the prediction context, or paste JSON with prediction_time_column, feature_time_columns, and missing_reason_columns.",
            help="Recorded timestamps and collection reasons still require independent verification.",
            height=105,
        )
        st.caption("Free-form context is recorded; structured JSON enables specific provenance checks.")
    run_col, note_col = st.columns([1, 1.5], gap="large")
    with run_col:
        run_clicked = st.button("Run analysis", key="ds_run_analysis", type="primary",
                                use_container_width=True)
    with note_col:
        st.caption("Read-only diagnostics")

    fingerprint = (filename, metadata.fingerprint, target, context, investigation_mode)
    if run_clicked:
        try:
            with st.spinner("Coordinating agents and validating evidence…"):
                report = analyze_upload(raw, filename, target, context, investigation_mode)
            st.session_state["datasage_report"] = report
            st.session_state["datasage_file"] = fingerprint
            history = st.session_state.setdefault("datasage_history", [])
            history.insert(0, {
                "file": filename, "fingerprint": metadata.fingerprint,
                "target": target or "(No target)", "summary": dict(report["summary"]),
                "report": report,
            })
            del history[10:]
        except (ValueError, OSError, UnicodeError, KeyError, TypeError, RuntimeError) as exc:
            st.error(f"Analysis failed: {exc}")
            return

    if st.session_state.get("datasage_file") != fingerprint:
        _footnote(st)
        return
    report = st.session_state.get("datasage_report")
    if report is None:
        return

    _heading(st, "Analysis results")
    values = report["summary"]
    findings = [f for group in report["findings"].values() for f in group]
    top_metrics = st.columns(4, gap="medium")
    top_metrics[0].metric("Observations", len(findings))
    top_metrics[1].metric("Verified calculations", values.get("verified", 0))
    top_metrics[2].metric("High or critical", sum(
        finding["severity"] in ("high", "critical") for finding in findings
    ))
    top_metrics[3].metric("Follow-up checks", len(report.get("follow_up_investigations", [])))
    st.markdown(
        '<div class="ds-note"><strong>Evidence ≠ diagnosis.</strong> '
        'A verified result means the supporting calculation passed independent checking. '
        'It does not prove a data-quality defect, target leakage, unfairness, or ML readiness.</div>',
        unsafe_allow_html=True,
    )

    overview_tab, columns_tab, pairs_tab, findings_tab, followup_tab, history_tab, export_tab = st.tabs([
        "Overview", "Columns", "Relationships", "Findings", "Investigations", "History", "Exports"
    ])
    exploratory = report.get("exploratory_analysis", {})
    column_profiles = exploratory.get("columns", [])

    with overview_tab:
        st.write(overall_summary(report))
        if column_profiles:
            chart_col, table_col = st.columns([1, 1.4], gap="large")
            profile = pd.DataFrame(column_profiles).rename(columns={
                "name": "Column", "dtype": "Type", "null_count": "Missing",
                "null_percentage": "Missing %", "unique_non_null": "Distinct",
            })
            with chart_col:
                st.markdown("#### Most missing values")
                missing = profile.loc[profile["Missing"] > 0].nlargest(12, "Missing")
                if missing.empty:
                    st.info("No missing values were observed.")
                else:
                    st.bar_chart(missing[["Column", "Missing"]], x="Column", y="Missing",
                                 color="#59e2cd", height=260, use_container_width=True)
            with table_col:
                st.markdown("#### Column profile")
                st.dataframe(profile[["Column", "Type", "Missing", "Missing %", "Distinct"]],
                             use_container_width=True, hide_index=True, height=290,
                             column_config={"Missing %": st.column_config.ProgressColumn(
                                 min_value=0, max_value=100, format="%.1f%%")})

    with columns_tab:
        _render_columns(st, column_profiles)

    with pairs_tab:
        _render_relationships(st, exploratory.get("relationships", {}))

    with findings_tab:
        st.markdown("#### Diagnostic findings")
        status_col, severity_col = st.columns(2, gap="large")
        with status_col:
            statuses = st.multiselect(
                "Validation status", ["verified", "rejected", "not_verified"],
                default=["verified", "not_verified"]
            )
        with severity_col:
            severities = st.multiselect(
                "Severity", ["low", "medium", "high", "critical"],
                default=["low", "medium", "high", "critical"],
            )
        query = st.text_input("Search by column, title or finding type").strip().casefold()
        selected = [
            item for item in filter_findings(report, statuses, severities)
            if any(query in str(item.get(field) or "").casefold()
                   for field in ("column", "title", "category"))
        ]
        priority = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        selected.sort(key=lambda item: priority[item["severity"]])
        pages = (len(selected) + FINDINGS_PER_PAGE - 1) // FINDINGS_PER_PAGE
        page = st.selectbox("Findings page", range(1, pages + 1),
                            format_func=lambda number: f"{number} of {pages}") if pages > 1 else 1
        start = (page - 1) * FINDINGS_PER_PAGE
        limit = min(start + FINDINGS_PER_PAGE, len(selected))
        if selected:
            st.caption(f"{start + 1}–{limit} of {len(selected)} matching findings")
        else:
            st.info("No findings match these filters.")
        for item in selected[start:limit]:
            status = item["validation_status"]
            with st.expander(
                f"◉  {item['title']}   ·   {item.get('column') or 'Dataset'}   ·   {status.replace('_',' ')}"
            ):
                st.caption(
                    f"Severity: {item['severity'].upper()} · "
                    f"Evidence confidence: {item['confidence']} · Status: {status}"
                )
                explanation = explain_finding(item)
                left_e, right_e = st.columns([1, 1], gap="large")
                with left_e:
                    st.markdown("**What we observed**")
                    st.write(explanation["observation"])
                    st.markdown("**What this might mean**")
                    st.write(explanation["meaning"])
                with right_e:
                    st.markdown("**Suggested next check**")
                    st.write(explanation["next_step"])
                    st.markdown("**Validation**")
                    st.write(item["validation_reason"])
                if not PUBLIC_DEMO and os.getenv("OPENAI_API_KEY"):
                    key = f"llm-{metadata.fingerprint}-{target}-{item['finding_id']}"
                    if st.button("✦  Generate optional AI explanation", key=key):
                        try:
                            st.session_state[f"text-{key}"] = explain_with_llm(item)
                        except (ValueError, ImportError, RuntimeError, OSError) as exc:
                            st.error(f"AI explanation unavailable: {exc}")
                    if st.session_state.get(f"text-{key}"):
                        st.info("AI-generated commentary (not verified evidence): " + st.session_state[f"text-{key}"])
                with st.expander("View source metrics and limitations"):
                    st.json(item["evidence"])
                    st.write("Limitations:", item.get("limitations", []))

    with followup_tab:
        st.markdown("#### Adaptive investigations")
        plan = report.get("follow_up_plan", [])
        planner = report.get("follow_up_planner", {})
        if plan:
            st.caption("Supervisor: " + planner.get("source", "evidence_rules"))
            st.write(planner.get("reason", ""))
            for item in report.get("follow_up_investigations", []):
                with st.expander(
                    item["check"].replace("_", " ").title() + "   ·   " +
                    item["status"].replace("_", " ")
                ):
                    st.markdown("**What the evidence supports**")
                    st.write(item["interpretation"])
                    st.markdown("**What to verify next**")
                    st.write(item["next_step"])
                    st.markdown("**Recorded observations**")
                    st.json(item["observations"])
        else:
            st.info("No targeted follow-up checks were eligible. Provide source logs or prediction-time metadata to enable deeper checks.")
        st.caption(
            "Temporal comparisons and recorded missing-value reasons cannot alone establish leakage or the causal missingness mechanism."
        )

    with history_tab:
        st.markdown("#### Recent analyses")
        st.caption("The last 10 reports stay in the current browser session only.")
        for index, entry in enumerate(st.session_state.get("datasage_history", [])):
            with st.expander(
                f"Run {index + 1} · {entry['file']} · Target: {entry['target']}"
            ):
                st.write(overall_summary(entry["report"]))
                st.caption(f"Source fingerprint: {entry['fingerprint'][:16]}…")
        if not PUBLIC_DEMO:
            st.markdown("#### Optional local report storage")
            st.caption("Stores findings and metadata on this computer, not raw uploaded rows.")
            if st.button("Save current report locally"):
                try:
                    save_investigation(report, filename, target)
                    st.success("Report saved locally.")
                except (ValueError, OSError, TypeError) as exc:
                    st.error(f"Save failed: {exc}")
            if st.checkbox("Browse saved reports"):
                for saved in list_investigations():
                    with st.expander(
                        f"{saved['saved_at_utc'][:16]} · {saved['source_filename']} · "
                        f"{saved['target'] or '(No target)'}"
                    ):
                        st.write(overall_summary(saved["report"]))
                        st.download_button(
                            "Download saved JSON",
                            data=json.dumps(saved["report"], indent=2, ensure_ascii=False),
                            file_name=f"datasage-saved-{saved['id']}.json",
                            mime="application/json", key=f"saved-{saved['id']}",
                        )

    with export_tab:
        st.markdown("#### Export reproducible evidence")
        st.write("Keep the calculations, limitations, and follow-up observations with your research notes.")
        json_col, html_col = st.columns(2, gap="large")
        with json_col:
            st.download_button(
                "↓  Download full JSON report",
                data=json.dumps(report, indent=2, ensure_ascii=False),
                file_name="datasage-report.json", mime="application/json",
                use_container_width=True,
            )
            st.caption("Structured metrics and validation details.")
        with html_col:
            st.download_button(
                "↓  Download readable HTML report",
                data=render_html(report), file_name="datasage-report.html",
                mime="text/html", use_container_width=True,
            )
            st.caption("Human-readable, static diagnostic summary.")
    _footnote(st)


if __name__ == "__main__":
    main()
