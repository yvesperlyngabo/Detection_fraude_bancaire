"""Page Paramètres : profil, apparence, accessibilité, sécurité et gouvernance."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from core import auth, db, ml, security, services
from ui import theme


def _save_preferences(user: dict, values: dict) -> None:
    auth.update_preferences(user["id"], values)
    for key, value in values.items():
        if key == "locale":
            st.session_state["lang"] = value
        elif key == "theme":
            st.session_state["theme"] = value
        elif key == "density":
            st.session_state["density"] = value
        elif key in {"high_contrast", "reduced_motion", "large_text"}:
            st.session_state[key] = bool(value)


def _profile_tab(ctx: dict) -> None:
    user = ctx["user"]
    c1, c2 = st.columns(2)
    with c1:
        theme.section(theme.t("settings.profile"))
        st.markdown(f"**{user['name']}**")
        st.caption(f"{user['email']} · {auth.role_label(user['role'], theme.lang())}")
        mfa_state = (theme.t("settings.mfa_enabled") if user.get("mfa_enrolled")
                     else theme.t("settings.mfa_disabled"))
        st.markdown(theme.badge(mfa_state, "active" if user.get("mfa_enrolled") else "warning"),
                    unsafe_allow_html=True)
        st.caption(theme.t("settings.mfa_note"))
    with c2:
        theme.section(theme.t("settings.appearance"))
        with st.form("appearance_form"):
            themes = ["dark", "light"]
            mode = st.radio(
                theme.t("settings.theme"), themes,
                index=themes.index(st.session_state.get("theme", "dark")),
                format_func=lambda value: theme.t("settings.dark" if value == "dark"
                                                  else "settings.light"),
                horizontal=True,
            )
            langs = list(theme.i18n.LANGS)
            lang = st.selectbox(
                theme.t("settings.language"), langs,
                index=langs.index(theme.lang()) if theme.lang() in langs else 0,
                format_func=lambda code: theme.i18n.LANGS[code],
            )
            densities = ["compact", "comfortable", "spacious"]
            current_density = st.session_state.get("density", user.get("density") or "comfortable")
            density = st.select_slider(
                theme.t("settings.density"), densities,
                value=current_density if current_density in densities else "comfortable",
                format_func=lambda value: theme.t(f"settings.{value}"),
            )
            submitted = st.form_submit_button(theme.t("settings.save_appearance"),
                                              type="primary")
        if submitted:
            _save_preferences(user, {"theme": mode, "locale": lang, "density": density})
            db.record_audit(user["email"], ctx["role"], "SETTINGS_UPDATED", "appearance",
                            {"theme": mode, "locale": lang, "density": density})
            st.success(theme.t("settings.appearance_saved"))
            st.rerun()


def _notifications_tab(ctx: dict) -> None:
    user = ctx["user"]
    st.caption(theme.t("settings.notifications_note"))
    c1, c2 = st.columns(2)
    with c1:
        critical = st.toggle(
            theme.t("settings.notify_critical"),
            value=db.get_setting("notify_critical", "1") == "1",
        )
        models = st.toggle(
            theme.t("settings.notify_models"),
            value=db.get_setting("notify_models", "1") == "1",
        )
    with c2:
        incidents = st.toggle(
            theme.t("settings.notify_incidents"),
            value=db.get_setting("notify_incidents", "1") == "1",
        )
        digest = st.toggle(
            theme.t("settings.notify_digest"),
            value=db.get_setting("notify_digest", "0") == "1",
        )
    if st.button(theme.t("settings.save_preferences"), type="primary", key="save_notif"):
        db.set_setting("notify_critical", int(critical))
        db.set_setting("notify_models", int(models))
        db.set_setting("notify_incidents", int(incidents))
        db.set_setting("notify_digest", int(digest))
        db.record_audit(user["email"], ctx["role"], "SETTINGS_UPDATED", "notifications",
                        {"critical": critical, "models": models, "incidents": incidents,
                         "digest": digest})
        st.success(theme.t("settings.preferences_saved"))


def _security_tab(ctx: dict) -> None:
    user = ctx["user"]
    c1, c2 = st.columns(2)
    with c1:
        theme.section(theme.t("settings.change_password"))
        with st.form("change_password_form"):
            current = st.text_input(theme.t("settings.current_password"), type="password")
            new = st.text_input(theme.t("settings.new_password"), type="password")
            confirm = st.text_input(theme.t("settings.confirm_password"), type="password")
            submitted = st.form_submit_button(theme.t("settings.update_password"),
                                              type="primary")
        if submitted:
            ok, message = auth.change_password(user, current, new, confirm)
            if ok:
                st.success(theme.t("settings.password_changed"))
            else:
                st.error(message)

        theme.section(theme.t("settings.mfa"))
        if user.get("mfa_enrolled"):
            st.success(theme.t("settings.mfa_enrolled_note"))
        else:
            st.warning(theme.t("settings.mfa_note"))
            key = f"settings_enroll_secret_{user['id']}"
            if key not in st.session_state:
                st.session_state[key] = auth.begin_mfa_enrollment(user)
            secret = st.session_state[key]
            st.markdown(f"**{theme.t('auth.enroll_secret')}**")
            st.markdown(f'<div class="fg-mfa-secret">{security.format_secret(secret)}</div>',
                        unsafe_allow_html=True)
            st.code(security.provisioning_uri(user["email"], secret), language="text")
            with st.form("settings_enroll_form"):
                code = st.text_input(theme.t("auth.mfa_code"), max_chars=6,
                                     placeholder="000000")
                if st.form_submit_button(theme.t("settings.enroll_mfa"), type="primary"):
                    if auth.confirm_mfa_enrollment(user, secret, code):
                        st.session_state.pop(key, None)
                        st.success(theme.t("settings.mfa_enabled"))
                        st.rerun()
                    else:
                        st.error(theme.t("auth.mfa_invalid"))

    with c2:
        theme.section(theme.t("settings.sessions"))
        st.caption(theme.t("settings.sessions_note"))
        sessions = auth.active_sessions(user["id"])
        if sessions:
            st.dataframe(pd.DataFrame(sessions), width="stretch", hide_index=True)
        else:
            theme.empty(theme.t("users.no_sessions"))
        confirm = st.checkbox(theme.t("settings.revoke_confirm"), key="revoke_confirm")
        if st.button(theme.t("settings.revoke_sessions"), disabled=not confirm,
                     key="revoke_others", width="stretch"):
            auth.revoke_user_sessions(user["id"], keep_token=st.session_state.get(auth.SESSION_KEY))
            st.success(theme.t("settings.revoke_done"))
            st.rerun()


def _governance_tab(ctx: dict) -> None:
    st.warning(theme.t("settings.governance_note"))
    rows = []
    for channel in ml.CHANNELS:
        model = services.get_active_model(channel)
        bands = ml.score_bands(channel)
        rows.append({
            theme.t("common.channel"): ml.CHANNELS[channel]["label"],
            theme.t("nav.models"): model["name"] if model else "—",
            "Seuil F1": round(bands["p_f1"], 4),
            "Seuil F2": round(bands["p_f2"], 4),
            "Score LOW max": bands["low_max"],
            "Score HIGH max": bands["high_max"],
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(theme.t("settings.governance_hint"))
    retention = st.number_input(
        theme.t("settings.retention"), 30, 3650, 365, step=30,
        disabled=ctx["role"] != "admin",
    )
    if ctx["role"] == "admin" and st.button(theme.t("settings.save_policy"), key="save_policy"):
        db.set_setting("audit_retention_days", int(retention))
        db.record_audit(ctx["user"]["email"], ctx["role"], "SETTINGS_UPDATED", "governance_ml",
                        {"audit_retention_days": int(retention)})
        st.success(theme.t("settings.preferences_saved"))


def _data_tab(ctx: dict) -> None:
    user = ctx["user"]
    c1, c2 = st.columns(2)
    with c1:
        theme.section(theme.t("settings.accessibility"))
        high_contrast = st.toggle(theme.t("settings.high_contrast"),
                                  value=bool(st.session_state.get("high_contrast")))
        reduced_motion = st.toggle(theme.t("settings.reduced_motion"),
                                   value=bool(st.session_state.get("reduced_motion")))
        large_text = st.toggle(theme.t("settings.large_text"),
                               value=bool(st.session_state.get("large_text")))
        if st.button(theme.t("settings.save_accessibility"), type="primary",
                     key="save_accessibility"):
            _save_preferences(user, {
                "high_contrast": int(high_contrast),
                "reduced_motion": int(reduced_motion),
                "large_text": int(large_text),
            })
            db.record_audit(user["email"], ctx["role"], "SETTINGS_UPDATED", "accessibility",
                            {"high_contrast": high_contrast,
                             "reduced_motion": reduced_motion, "large_text": large_text})
            st.success(theme.t("settings.accessibility_saved"))
            st.rerun()
    with c2:
        theme.section(theme.t("settings.principles"))
        st.markdown(theme.t("settings.principles_list"))
        st.caption(theme.t("settings.audit_note"))
        st.caption(theme.t("settings.base_path"))

    config = {
        "application": "FraudGuard AI",
        "version": "1.0.0",
        "theme": st.session_state.get("theme"),
        "locale": theme.lang(),
        "roles": auth.ROLE_LABELS,
        "channels": {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS},
        "audit_retention_days": db.get_setting("audit_retention_days", "365"),
        "auto_retrain": False,
        "auto_activation": False,
    }
    st.download_button(
        "⬇ " + theme.t("settings.export_config"),
        data=json.dumps(config, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="fraudguard_config.json", mime="application/json",
    )


def render(ctx: dict) -> None:
    theme.page_header(
        "⚙", theme.t("nav.settings"), theme.t("page.settings.title"),
        theme.t("page.settings.subtitle"),
    )
    tabs = st.tabs([
        theme.t("settings.tab.profile"),
        theme.t("settings.tab.notifications"),
        theme.t("settings.tab.security"),
        theme.t("settings.tab.governance"),
        theme.t("settings.tab.data"),
    ])
    with tabs[0]:
        _profile_tab(ctx)
    with tabs[1]:
        _notifications_tab(ctx)
    with tabs[2]:
        _security_tab(ctx)
    with tabs[3]:
        _governance_tab(ctx)
    with tabs[4]:
        _data_tab(ctx)
