"""Pages d'authentification : connexion, MFA, enrôlement obligatoire, réinitialisation."""
from __future__ import annotations

import streamlit as st

from core import auth, security
from ui import theme

_PENDING_ENROLL = "fg_enroll_secret"
_PENDING_ENROLL_FOR = "fg_enroll_for"


def _goto(view: str | None) -> None:
    st.session_state["auth_view"] = view
    st.rerun()


def _finish_login(user: dict) -> None:
    token = auth.create_session(user)
    auth.set_session(token)
    auth.clear_pending()
    st.session_state["auth_view"] = None
    st.session_state["page"] = "dashboard"
    st.session_state["auth_flash"] = "login_ok"
    st.rerun()


def _visual() -> None:
    st.markdown(f"""
    <div class="fg-auth-art">
      <div class="grid"></div>
      <div class="content">
        <div class="fg-brand" style="padding:0">
          <div class="fg-shield">🛡</div>
          <div><div class="name">FraudGuard AI</div>
          <div class="tag">Financial Crime Intelligence</div></div>
        </div>
        <h2>{theme.t('auth.slogan')}</h2>
        <p>{theme.t('auth.claim')}</p>
        <div class="quote">“{theme.t('auth.restricted')}”<br>
          <span style="color:var(--muted);font-size:.78rem">
            {theme.t('landing.footer.signature')}
          </span>
        </div>
      </div>
      <div class="content" style="display:flex;gap:8px;flex-wrap:wrap">
        {theme.badge('MFA', 'info')}
        {theme.badge('RBAC', 'low')}
        {theme.badge('AUDIT', 'medium')}
      </div>
    </div>""", unsafe_allow_html=True)


def _shell(box_html: str) -> None:
    left, right = st.columns([1.02, 0.98], gap="large")
    with left:
        _visual()
    with right:
        st.markdown('<div class="fg-auth-box">', unsafe_allow_html=True)
        st.markdown(box_html, unsafe_allow_html=True)
        yield_block = st.container()
        st.markdown("</div>", unsafe_allow_html=True)
        return yield_block


def _box_open(title: str, subtitle: str, badge_text: str | None = None) -> None:
    badge = f'<div style="margin-bottom:12px">{theme.badge(badge_text or "SECURE ACCESS", "info")}</div>'
    st.markdown(
        f'<div class="fg-auth-badge">🛡 Accès sécurisé</div>'
        f'<h1 style="margin-top:14px">{title}</h1><div class="sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def _back_link(label: str | None = None) -> None:
    if st.button(label or theme.t("auth.back"), key=f"back_{label or 'login'}", width="stretch"):
        auth.clear_pending()
        st.session_state.pop(_PENDING_ENROLL, None)
        st.session_state.pop(_PENDING_ENROLL_FOR, None)
        _goto("login")


# ---------------------------------------------------------------------------
# Connexion
# ---------------------------------------------------------------------------
def render_login() -> None:
    left, right = st.columns([1.02, 0.98], gap="large")
    with left:
        _visual()
    with right:
        st.markdown('<div class="fg-auth-box">', unsafe_allow_html=True)
        _box_open(theme.t("auth.title"), theme.t("auth.subtitle"))
        flash = st.session_state.pop("auth_flash", None)
        if flash == "enroll_ok":
            st.success(theme.t("auth.enroll_success"))
        elif flash == "login_ok":
            st.success(theme.t("common.system_ok"))
        if st.session_state.pop("auth_error", None):
            st.error(theme.t("auth.invalid"))

        show_password = st.toggle(theme.t("auth.show_password"), key="show_login_password")
        with st.form("login_form", clear_on_submit=False):
            email = st.text_input(theme.t("auth.email"), key="login_email",
                                  placeholder="prenom.nom@organisation.com")
            password = st.text_input(
                theme.t("auth.password"), key="login_password",
                type="default" if show_password else "password",
            )
            submitted = st.form_submit_button(theme.t("auth.submit"), type="primary",
                                              width="stretch")
        if submitted:
            result = auth.authenticate(email, password)
            if not result.get("ok"):
                reason = result.get("reason")
                st.session_state["auth_error"] = reason
                message = {
                    "invalid": theme.t("auth.invalid"),
                    "locked": theme.t("auth.locked"),
                    "inactive": theme.t("auth.inactive"),
                }.get(reason, theme.t("auth.invalid"))
                st.error(message)
            else:
                user = result["user"]
                if auth.mfa_required(user):
                    auth.set_pending_user(user["id"])
                    st.session_state["auth_view"] = "enroll" if not user.get("mfa_enrolled") else "mfa"
                    st.rerun()
                else:
                    _finish_login(user)

        if st.button(theme.t("auth.forgot"), key="forgot_password", width="stretch"):
            _goto("reset")
        st.markdown(
            f'<div class="meta" style="margin-top:14px">{theme.t("auth.restricted")}<br>'
            f'{theme.t("landing.footer.signature")}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if st.button("← " + theme.t("landing.nav.home"), key="login_home"):
        _goto(None)


# ---------------------------------------------------------------------------
# MFA
# ---------------------------------------------------------------------------
def render_mfa() -> None:
    user = auth.pending_user()
    if not user:
        _goto("login")
        return
    left, right = st.columns([1.02, 0.98], gap="large")
    with left:
        _visual()
    with right:
        st.markdown('<div class="fg-auth-box">', unsafe_allow_html=True)
        _box_open(theme.t("auth.mfa_title"), theme.t("auth.mfa_subtitle"))
        st.caption(f"{user['email']} · {auth.role_label(user['role'], theme.lang())}")
        with st.form("mfa_form"):
            code = st.text_input(theme.t("auth.mfa_code"), max_chars=6,
                                 placeholder="000000", key="mfa_code")
            submitted = st.form_submit_button(theme.t("auth.mfa_verify"), type="primary",
                                              width="stretch")
        if submitted:
            if auth.verify_mfa(user, code):
                _finish_login(user)
            else:
                st.error(theme.t("auth.mfa_invalid"))
        _back_link()
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Enrôlement MFA obligatoire
# ---------------------------------------------------------------------------
def render_enroll() -> None:
    user = auth.pending_user()
    if not user:
        _goto("login")
        return
    if st.session_state.get(_PENDING_ENROLL_FOR) != user["id"] or not st.session_state.get(_PENDING_ENROLL):
        st.session_state[_PENDING_ENROLL] = auth.begin_mfa_enrollment(user)
        st.session_state[_PENDING_ENROLL_FOR] = user["id"]
    secret = st.session_state[_PENDING_ENROLL]
    uri = security.provisioning_uri(user["email"], secret)

    left, right = st.columns([1.02, 0.98], gap="large")
    with left:
        _visual()
    with right:
        st.markdown('<div class="fg-auth-box">', unsafe_allow_html=True)
        _box_open(theme.t("auth.enroll_title"), theme.t("auth.enroll_subtitle"))
        st.info(f"{user['email']} · {auth.role_label(user['role'], theme.lang())}")
        st.markdown(f"**{theme.t('auth.enroll_secret')}**")
        st.markdown(f'<div class="fg-mfa-secret">{security.format_secret(secret)}</div>',
                    unsafe_allow_html=True)
        st.caption(theme.t("auth.enroll_uri"))
        st.code(uri, language="text")
        st.caption(
            "Ajoutez ce secret dans votre application d'authentification (Google Authenticator, "
            "Microsoft Authenticator, 1Password…), puis saisissez le code à 6 chiffres."
        )
        with st.form("enroll_form"):
            code = st.text_input(theme.t("auth.mfa_code"), max_chars=6,
                                 placeholder="000000", key="enroll_code")
            submitted = st.form_submit_button(theme.t("auth.enroll_confirm"), type="primary",
                                              width="stretch")
        if submitted:
            if auth.confirm_mfa_enrollment(user, secret, code):
                auth.clear_pending()
                st.session_state.pop(_PENDING_ENROLL, None)
                st.session_state.pop(_PENDING_ENROLL_FOR, None)
                st.session_state["auth_flash"] = "enroll_ok"
                st.session_state["auth_view"] = "login"
                st.rerun()
            else:
                st.error(theme.t("auth.mfa_invalid"))
        _back_link(theme.t("auth.back"))
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Réinitialisation
# ---------------------------------------------------------------------------
def render_reset() -> None:
    left, right = st.columns([1.02, 0.98], gap="large")
    with left:
        _visual()
    with right:
        st.markdown('<div class="fg-auth-box">', unsafe_allow_html=True)
        _box_open(theme.t("auth.reset_title"), theme.t("auth.reset_text"))
        with st.form("reset_form"):
            email = st.text_input(theme.t("auth.email"), key="reset_email")
            submitted = st.form_submit_button(theme.t("auth.reset_submit"), type="primary",
                                              width="stretch")
        if submitted:
            auth.request_password_reset(email)
            st.success(theme.t("auth.reset_done"))
        _back_link()
        st.markdown("</div>", unsafe_allow_html=True)
