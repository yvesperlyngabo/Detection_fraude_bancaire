"""Composants transverses : pagination serveur, exports et vues sauvegardées.

Ces composants ne contiennent aucune logique d'autorisation implicite : les vues
vérifient `auth.has_perm()` avant de les appeler. Les exports sont journalisés et
ne dépassent jamais le périmètre de filtres de l'utilisateur.
"""
from __future__ import annotations

import hashlib
import math

import pandas as pd
import streamlit as st

from core import auth, db, export, services
from ui import theme

PAGE_SIZES = (25, 50, 100, 250)


def _reset_page(prefix: str) -> None:
    st.session_state[f"{prefix}_page"] = 1


def _total_pages(prefix: str, total: int, default_size: int = 50) -> tuple[int, int, int]:
    page_size = int(st.session_state.get(f"{prefix}_size", default_size))
    if page_size not in PAGE_SIZES:
        page_size = default_size
    total_pages = max(1, math.ceil(int(total) / max(page_size, 1)))
    page = min(max(int(st.session_state.get(f"{prefix}_page", 1)), 1), total_pages)
    st.session_state[f"{prefix}_page"] = page
    return page, page_size, total_pages


def page_state(prefix: str, total: int, default_size: int = 50) -> tuple[int, int]:
    """Calcule (page, taille) sans rendre de widget, pour la requête serveur."""
    page, page_size, _ = _total_pages(prefix, total, default_size)
    return page, page_size


def apply_pending_filters(prefix: str) -> None:
    """Applique une vue sauvegardée avant l'instanciation des widgets de filtre."""
    pending = st.session_state.pop(f"{prefix}_pending_filters", None)
    if not pending:
        return
    for key, value in pending.items():
        st.session_state[key] = value
    st.session_state[f"{prefix}_page"] = 1


def pagination(prefix: str, total: int, default_size: int = 50) -> tuple[int, int]:
    """Affiche les contrôles de pagination et retourne (page, taille de page).

    Le total vient de la requête `COUNT(*)` serveur. Aucun plafond de lignes
    n'est appliqué : seules les lignes de la page courante sont chargées.
    """
    page, page_size, total_pages = _total_pages(prefix, total, default_size)

    start = 0 if total == 0 else (page - 1) * page_size + 1
    end = min(page * page_size, total)
    label = theme.t("common.showing", start=start, end=end, total=total)

    c1, c2, c3, c4, c5 = st.columns([0.7, 2.4, 0.7, 1.6, 1.4], vertical_alignment="center")
    with c1:
        if st.button("← " + theme.t("common.previous"), key=f"{prefix}_prev",
                     disabled=page <= 1, width="stretch"):
            st.session_state[f"{prefix}_page"] = page - 1
            st.rerun()
    with c2:
        st.markdown(
            f'<div style="text-align:center;color:var(--muted);font-size:.82rem">'
            f'{label}<br><b>{theme.t("common.page")} {page} / {total_pages}</b></div>',
            unsafe_allow_html=True,
        )
    with c3:
        if st.button(theme.t("common.next") + " →", key=f"{prefix}_next",
                     disabled=page >= total_pages, width="stretch"):
            st.session_state[f"{prefix}_page"] = page + 1
            st.rerun()
    with c4:
        st.selectbox(
            theme.t("common.rows"), PAGE_SIZES,
            index=PAGE_SIZES.index(page_size) if page_size in PAGE_SIZES else 1,
            key=f"{prefix}_size", on_change=_reset_page, args=(prefix,),
            label_visibility="collapsed",
        )
    with c5:
        if total_pages > 1:
            target = st.number_input(
                theme.t("common.page"), min_value=1, max_value=total_pages,
                value=page, step=1, key=f"{prefix}_goto", label_visibility="collapsed",
            )
            if int(target) != page:
                st.session_state[f"{prefix}_page"] = int(target)
                st.rerun()
    return page, page_size


def _fingerprint(df: pd.DataFrame) -> str:
    try:
        return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
    except Exception:
        return str(len(df))


@st.cache_data(show_spinner=False, max_entries=12)
def _csv_bytes(df: pd.DataFrame) -> bytes:
    return export.dataframe_to_csv(df)[0]


@st.cache_data(show_spinner=False, max_entries=8)
def _pdf_bytes(df: pd.DataFrame, title: str, subtitle: str) -> bytes:
    return export.dataframe_to_pdf(df, title, subtitle)[0]


def _audit_export(actor: str, role: str, entity: str, fmt: str, rows: int, scope: str) -> None:
    db.record_audit(actor, role, f"{entity.upper()}_EXPORTED", fmt.upper(),
                    {"rows": int(rows), "filters": scope})


def export_controls(df: pd.DataFrame, title: str, entity: str, prefix: str,
                    user: dict, role: str, scope: str = "") -> None:
    """Boutons CSV/PDF pour le jeu de lignes filtré complet (pas la page courante)."""
    if df is None or df.empty:
        st.caption(theme.t("common.no_data"))
        return
    stamp = db.now().replace(" ", "_").replace(":", "").replace("-", "")
    base = f"fraudguard_{entity.lower()}_{stamp}"
    with st.popover("⬇ " + theme.t("common.export"), width="stretch"):
        st.caption(theme.t("common.export_scope", rows=len(df)))
        st.download_button(
            "⬇ " + theme.t("common.export_csv"), data=_csv_bytes(df),
            file_name=f"{base}.csv", mime="text/csv", width="stretch",
            key=f"{prefix}_csv",
            on_click=_audit_export,
            args=(user["email"], role, entity, "csv", len(df), scope),
        )
        st.download_button(
            "⬇ " + theme.t("common.export_pdf"), data=_pdf_bytes(df, title, scope),
            file_name=f"{base}.pdf", mime="application/pdf", width="stretch",
            key=f"{prefix}_pdf",
            on_click=_audit_export,
            args=(user["email"], role, entity, "pdf", len(df), scope),
        )
    st.caption(theme.t("common.export_hint"))


def saved_views(prefix: str, page: str, filters: dict, user: dict, role: str) -> None:
    """Sauvegarde, charge et supprime des filtres personnels ou partagés par rôle."""
    current = services.list_saved_views(user["email"], page, role)
    with st.expander("💾 " + theme.t("common.saved_views"), expanded=False):
        if current:
            labels = [
                f"{v['name']} · "
                + ("rôle " + auth.role_label(v.get('role_scope'), theme.lang())
                   if v.get("role_scope") else
                   ("personnel" if v["owner_email"] == user["email"] else "partagé"))
                for v in current
            ]
            selected = st.selectbox(theme.t("common.saved_views"), labels,
                                    key=f"{prefix}_view_select")
            view = current[labels.index(selected)]
            c1, c2 = st.columns(2)
            if c1.button("↺ " + theme.t("common.load"), key=f"{prefix}_view_load",
                         width="stretch"):
                st.session_state[f"{prefix}_pending_filters"] = view.get("filters") or {}
                db.record_audit(user["email"], role, "SAVED_VIEW_LOADED", view["name"],
                                {"page": page})
                st.rerun()
            if c2.button("🗑 " + theme.t("common.delete"), key=f"{prefix}_view_delete",
                         width="stretch"):
                try:
                    services.delete_saved_view(
                        view["id"], user["email"], role == "admin",
                        user["email"], role,
                    )
                    st.success(theme.t("common.saved_view_deleted"))
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        else:
            st.caption(theme.t("common.no_saved_view"))

        with st.form(f"{prefix}_save_view"):
            name = st.text_input(theme.t("common.view_name"),
                                 placeholder=theme.t("common.view_name_placeholder"))
            share = st.checkbox(theme.t("common.share_role"),
                                help=theme.t("common.share_role_help"))
            submitted = st.form_submit_button(theme.t("common.save_view"), type="primary")
        if submitted:
            try:
                services.save_view(
                    user["email"], name, page, filters, False, user["email"], role,
                    role_scope=role if share else None,
                )
                st.success(theme.t("common.view_saved"))
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def access_denied() -> None:
    st.warning(theme.t("common.permission_denied"))
