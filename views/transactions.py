"""Page Transactions : pagination serveur, filtres sauvegardés, exports et import robuste."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, db, export, imports, ml, services
from ui import components, details, theme

RISK_ICONS = {"LOW": "🟢", "MEDIUM": "🔵", "HIGH": "🟠", "CRITICAL": "🔴"}
DECISION_ICONS = {"ACCEPT": "✅", "REVIEW": "🟠", "BLOCK": "⛔"}

SORT_LABELS = {
    "occurred_at": "common.date",
    "amount": "common.amount",
    "score": "common.score",
    "external_id": "tx.id",
    "channel": "common.channel",
    "risk_level": "common.risk",
    "decision": "common.decision",
}


def _display(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        theme.t("tx.id"): df["external_id"],
        theme.t("common.channel"): df["channel"].map(
            {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        theme.t("common.amount"): df["amount"].map(lambda v: f"{v:,.2f} $"),
        theme.t("common.score"): df["score"].round(0).astype(int),
        theme.t("common.risk"): df["risk_level"].map(lambda v: f"{RISK_ICONS.get(v, '')} {v}"),
        theme.t("common.decision"): df["decision"].map(
            lambda v: f"{DECISION_ICONS.get(v, '')} {v}"),
        theme.t("common.date"): df["occurred_at"],
    })


def _export_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "transaction_id": df["external_id"],
        "channel": df["channel"].map({c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "amount_usd": df["amount"].round(2),
        "risk_score": df["score"].round(1),
        "risk_level": df["risk_level"],
        "decision": df["decision"],
        "occurred_at": df["occurred_at"],
        "model": df["model_name"],
        "model_version": df["model_version"],
        "explanation_ref": df["explanation_ref"],
    })


def _filter_state() -> tuple[dict, dict, str, str, str]:
    """Construit les filtres persistants, le tri et le périmètre d'export."""
    bounds = db.query_one("SELECT MIN(amount) AS lo, MAX(amount) AS hi FROM transactions") or {}
    lo = float(bounds.get("lo") or 0.0)
    hi = float(bounds.get("hi") or max(lo, 1.0))
    if hi <= lo:
        hi = lo + 1.0

    st.session_state.setdefault("tx_channel", "Tous")
    st.session_state.setdefault("tx_risk", list(ml.RISK_ORDER))
    st.session_state.setdefault("tx_decision", ["ACCEPT", "REVIEW", "BLOCK"])
    st.session_state.setdefault("tx_sort", "occurred_at")
    st.session_state.setdefault("tx_order", "desc")
    amount = st.session_state.get("tx_amount")
    if not isinstance(amount, (list, tuple)) or len(amount) != 2:
        st.session_state["tx_amount"] = (lo, hi)
    else:
        st.session_state["tx_amount"] = (
            max(min(float(amount[0]), hi), lo),
            max(min(float(amount[1]), hi), lo),
        )

    with st.expander("🔎 " + theme.t("common.advanced_filters"), expanded=False):
        c1, c2, c3 = st.columns(3)
        channel = c1.selectbox(
            theme.t("common.channel"), ["Tous"] + list(ml.CHANNELS),
            format_func=lambda c: theme.t("common.all") if c == "Tous" else ml.CHANNELS[c]["label"],
            key="tx_channel",
        )
        risk = c2.multiselect(theme.t("common.risk"), ml.RISK_ORDER, key="tx_risk")
        decision = c3.multiselect(
            theme.t("common.decision"), ["ACCEPT", "REVIEW", "BLOCK"], key="tx_decision",
        )
        c4, c5 = st.columns([2, 1])
        amin, amax = c4.slider(
            theme.t("common.amount") + " ($)", lo, hi, key="tx_amount",
        )
        sort = c5.selectbox(
            theme.t("common.sort_by"), list(SORT_LABELS),
            format_func=lambda key: theme.t(SORT_LABELS[key]), key="tx_sort",
        )
        order = c5.radio(
            theme.t("common.order"), ["desc", "asc"],
            format_func=lambda value: theme.t("common.sort_desc" if value == "desc"
                                              else "common.sort_asc"),
            horizontal=True, key="tx_order",
        )

    filters = {
        "tx_channel": channel,
        "tx_risk": list(risk),
        "tx_decision": list(decision),
        "tx_amount": [float(amin), float(amax)],
        "tx_sort": sort,
        "tx_order": order,
    }
    common = dict(
        period_days=st.session_state.get("period_days", 30), channel=channel,
        risk=risk or None, decision=decision or None,
        search=st.session_state.get("global_search", ""),
        min_amount=amin, max_amount=amax,
    )
    scope = (
        f"channel={channel}; risk={','.join(risk) or 'none'}; "
        f"decision={','.join(decision) or 'none'}; amount={amin:.2f}-{amax:.2f}; "
        f"period={common['period_days']}d; sort={sort} {order}"
    )
    return filters, common, sort, order, scope


def _import_tab(ctx: dict) -> None:
    theme.section(theme.t("tx.import_title"), theme.t("tx.import_hint"))
    if not auth.has_perm(ctx["user"], "transactions.import"):
        components.access_denied()
        return

    c1, c2 = st.columns([1, 2])
    channel = c1.selectbox(
        theme.t("tx.import_channel"), list(ml.CHANNELS),
        format_func=lambda c: ml.CHANNELS[c]["label"], key="import_channel",
    )
    required = ml.CHANNELS[channel]["required"]
    c2.caption(theme.t("tx.import_required") + " : " + ", ".join(required))

    fichier = st.file_uploader(theme.t("tx.import_file"), type=["csv"], key="import_file")
    if fichier is None:
        theme.empty(theme.t("tx.import_no_file"))
        _import_history()
        return

    try:
        preview, info = imports.preview_csv(fichier, channel, nrows=50)
    except Exception as exc:
        st.error(f"{theme.t('common.error')} ({type(exc).__name__})")
        return
    if info.get("error"):
        st.error(info["error"])
        return

    c1, c2, c3 = st.columns(3)
    c1.metric(theme.t("tx.import_preview"), len(preview))
    c2.metric(theme.t("common.total"), f"{len(preview)}+" if len(preview) == 50 else len(preview))
    c3.metric(theme.t("tx.import_columns"), len(info.get("columns", [])))
    if info.get("missing"):
        st.error(" · ".join(info["missing"][:10]))
        return
    if info.get("anomalies"):
        st.warning(" · ".join(info["anomalies"]))
    st.dataframe(preview.head(15), width="stretch", hide_index=True)
    st.caption(
        "Le fichier est lu par blocs de 1 000 lignes. Aucune limite de 500 lignes : "
        "l'import parcourt l'intégralité du fichier et calcule une empreinte métier par ligne."
    )

    confirm = st.checkbox(theme.t("tx.import_confirm"), key="import_confirm")
    if st.button(theme.t("tx.import_run"), type="primary", disabled=not confirm,
                 key="do_import"):
        if hasattr(fichier, "seek"):
            fichier.seek(0)
        with st.spinner(theme.t("tx.import_processing")):
            report = imports.run_import(
                fichier, channel, ctx["user"]["email"], ctx["role"], fichier.name,
            )
        st.session_state["import_report"] = report.as_dict()

    report = st.session_state.get("import_report")
    if report:
        st.success(theme.t("tx.import_done"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(theme.t("common.total"), report["total"])
        c2.metric(theme.t("tx.import_inserted"), report["inserted"])
        c3.metric(theme.t("tx.import_duplicates"), report["duplicates"])
        c4.metric(theme.t("tx.import_rejected"), report["rejected"])
        st.caption(f"{theme.t('tx.import_batch')} : {report['batch_id']} · {report['status']}")
        if report.get("rejected_rows"):
            rejected = pd.DataFrame(report["rejected_rows"])
            data, name = export.dataframe_to_csv(
                rejected, f"{report['batch_id']}_rejected.csv")
            st.download_button(
                "⬇ " + theme.t("tx.import_rejected_download"), data=data,
                file_name=name, mime="text/csv", key="download_rejected",
            )
        if report.get("errors"):
            with st.expander(theme.t("tx.import_errors")):
                st.dataframe(pd.DataFrame(report["errors"]), width="stretch", hide_index=True)

    _import_history()


def _import_history() -> None:
    theme.section(theme.t("tx.import_history"))
    history = imports.import_batches(limit=20)
    if history.empty:
        theme.empty(theme.t("common.no_data"))
    else:
        st.dataframe(history, width="stretch", hide_index=True)


def render(ctx: dict) -> None:
    components.apply_pending_filters("tx")
    theme.page_header(
        "⇄", theme.t("tx.eyebrow"), theme.t("page.transactions.title"),
        theme.t("page.transactions.subtitle"),
    )
    tabs = st.tabs([theme.t("tx.supervision_tab"), theme.t("tx.import_tab")])
    with tabs[0]:
        filters, common, sort, order, scope = _filter_state()
        components.saved_views("tx", "transactions", filters, ctx["user"], ctx["role"])
        summary = services.transactions_summary(**common)
        total = summary["count"]
        page, page_size = components.page_state("tx", total)
        df, total = services.transactions_page(
            page=page, page_size=page_size, sort=sort, order=order, **common,
        )

        theme.stat_grid([
            {"label": theme.t("tx.displayed"), "value": f"{total:,}".replace(",", " "),
             "icon": "⇄", "accent": theme.PRIMARY,
             "delta": theme.t("common.showing", start=0, end=len(df), total=total)},
            {"label": theme.t("tx.avg_score"), "value": f"{summary['avg_score']:.1f}" if total else "—",
             "icon": "◎", "accent": theme.CYAN, "delta": theme.t("common.score")},
            {"label": theme.t("tx.blocks"), "value": f"{summary['blocks']:,}",
             "icon": "⛔", "accent": ml.RISK_COLORS["CRITICAL"],
             "delta": f"{summary['reviews']} {theme.t('common.decision').lower()} REVIEW"},
            {"label": theme.t("tx.volume"), "value": f"{summary['volume']:,.0f} $".replace(",", " "),
             "icon": "◆", "accent": ml.RISK_COLORS["LOW"], "delta": theme.t("common.filters")},
        ])

        c1, c2 = st.columns([1, 4], vertical_alignment="bottom")
        with c1:
            if auth.has_perm(ctx["user"], "transactions.export"):
                export_df = _export_frame(services.transactions_export_df(
                    sort=sort, order=order, **common))
                components.export_controls(
                    export_df, theme.t("page.transactions.title"), "transactions", "tx_export",
                    ctx["user"], ctx["role"], scope,
                )
        with c2:
            components.pagination("tx", total)

        if df.empty:
            theme.empty(theme.t("tx.empty"))
            return

        event = st.dataframe(
            _display(df), width="stretch", hide_index=True, height=430,
            on_select="rerun", selection_mode="single-row", key="tx_table",
        )
        st.caption(theme.t("tx.select_hint"))
        try:
            rows = event["selection"]["rows"]
        except Exception:
            rows = []
        if rows:
            tx = services.get_transaction(df.iloc[rows[0]]["id"])
            if tx:
                theme.section(theme.t("page.detection.title"), tx["external_id"])
                details.transaction_panel(tx)

    with tabs[1]:
        _import_tab(ctx)
