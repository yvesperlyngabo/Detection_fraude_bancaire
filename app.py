"""FraudGuard AI — plateforme de détection de fraude financière.

Point d'entrée Streamlit. L'application fonctionne sans authentification : le rôle
courant est un profil de démonstration, mais les permissions de navigation restent
appliquées pour illustrer la séparation des responsabilités.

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


def main() -> None:
    theme.init_state()
    with st.spinner("Initialisation du centre de supervision…"):
        seed.ensure_seeded()

    user = theme.current_user()
    current = st.session_state.get("page", "dashboard")
    if not auth.can(user, current):
        current = "dashboard"
        st.session_state["page"] = current

    theme.inject_css()
    page = theme.sidebar(user)
    if not auth.can(user, page):
        page = "dashboard"
        st.session_state["page"] = page
    else:
        st.session_state["page"] = page

    search, period = theme.topbar(user)
    ctx = {
        "user": user,
        "role": user["role"],
        "period": period,
        "search": search,
        "page": page,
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


main()
