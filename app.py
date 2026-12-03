"""FraudGuard AI — plateforme de détection de fraude financière.

Point d'entrée Streamlit. Le routage distingue trois états :

1. visiteur non authentifié : page d'accueil publique ou parcours de connexion ;
2. authentification en cours : MFA ou enrôlement MFA obligatoire ;
3. session validée : application privée, filtrée par les permissions du rôle.

Lancement :
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="FraudGuard AI — Financial Crime Intelligence",
    page_icon="🛡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core import auth, db, seed  # noqa: E402
from ui import theme  # noqa: E402
from views import (  # noqa: E402
    alerts,
    audit,
    dashboard,
    detection,
    incidents,
    investigations,
    landing,
    login,
    models,
    monitoring,
    settings,
    transactions,
    users,
)

RENDERERS = {
    "dashboard": dashboard.render,
    "transactions": transactions.render,
    "detection": detection.render,
    "alerts": alerts.render,
    "investigations": investigations.render,
    "models": models.render,
    "monitoring": monitoring.render,
    "users": users.render,
    "audit": audit.render,
    "incidents": incidents.render,
    "settings": settings.render,
}

_AUTH_VIEWS = {"login", "mfa", "enroll", "reset"}


def _public_router() -> None:
    view = st.session_state.get("auth_view")
    pending = auth.pending_user()
    if view == "mfa":
        if pending:
            login.render_mfa()
        else:
            st.session_state["auth_view"] = "login"
            st.rerun()
        return
    if view == "enroll":
        if pending:
            login.render_enroll()
        else:
            st.session_state["auth_view"] = "login"
            st.rerun()
        return
    if view == "reset":
        login.render_reset()
        return
    if view == "login":
        login.render_login()
        return
    landing.render()


def _authenticated(user: dict) -> None:
    if not st.session_state.get("fg_seeded"):
        with st.spinner("Initialisation du centre de supervision…"):
            seed.ensure_seeded()
        st.session_state["fg_seeded"] = True

    theme.sync_user(user)
    theme.inject_css()

    current = st.session_state.get("page", "dashboard")
    if not auth.can(user, current):
        current = "dashboard"
        st.session_state["page"] = current

    page = theme.sidebar(user)
    if not auth.can(user, page):
        page = "dashboard"
    st.session_state["page"] = page

    search, period = theme.topbar(user)
    ctx = {
        "user": user,
        "role": auth.LEGACY_ROLE_MAP.get(user["role"], user["role"]),
        "period": period,
        "search": search,
        "page": page,
        "lang": theme.lang(),
    }

    try:
        RENDERERS[page](ctx)
    except Exception as exc:  # pragma: no cover - garde-fou d'exploitation
        st.error(
            "Une erreur est survenue pendant le rendu de cette page. "
            "L'incident a été journalisé ; aucune donnée n'a été modifiée."
        )
        with st.expander("Détails techniques"):
            st.exception(exc)
        db.record_audit(user["email"], user["role"], "PAGE_RENDER_ERROR", page,
                        {"error": type(exc).__name__})


def main() -> None:
    theme.init_state()
    with st.spinner("Préparation de la plateforme…"):
        seed.ensure_base()

    user = auth.current_user()
    if not user:
        st.session_state.pop("fg_seeded", None)
        theme.inject_css()
        _public_router()
        return

    if st.session_state.get("auth_view") in _AUTH_VIEWS:
        st.session_state["auth_view"] = None
    _authenticated(user)


main()
