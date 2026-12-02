"""Thème, navigation et composants visuels FraudGuard AI."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import auth, db, ml

PRIMARY = "#2563EB"
CYAN = "#06B6D4"
DARK = {
    "bg": "#0B1220", "bg2": "#0E1729", "surface": "#14243A", "surface2": "#1B2E4A",
    "text": "#F8FAFC", "muted": "#94A3B8", "border": "rgba(148,163,184,0.16)",
    "grid": "rgba(148,163,184,0.10)", "input": "#101F35",
}
LIGHT = {
    "bg": "#F1F5F9", "bg2": "#FFFFFF", "surface": "#FFFFFF", "surface2": "#F8FAFC",
    "text": "#0B1220", "muted": "#475569", "border": "rgba(11,18,32,0.10)",
    "grid": "rgba(11,18,32,0.07)", "input": "#FFFFFF",
}


def init_state() -> None:
    st.session_state.setdefault("theme", "dark")
    st.session_state.setdefault("role", "admin")
    st.session_state.setdefault("period_days", 30)
    st.session_state.setdefault("page", "dashboard")
    st.session_state.setdefault("flash", None)


def current_user() -> dict:
    email = {"admin": "admin@fraudguard.ai", "analyst": "analyst@fraudguard.ai",
             "investigator": "investigator@fraudguard.ai", "auditor": "auditor@fraudguard.ai",
             "viewer": "viewer@fraudguard.ai"}.get(st.session_state.get("role", "admin"))
    return auth.get_user_by_email(email) or auth.list_users(active_only=True)[0]


def palette() -> dict:
    return DARK if st.session_state.get("theme", "dark") == "dark" else LIGHT


def inject_css() -> None:
    p = palette()
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {{
  --bg:{p['bg']}; --bg2:{p['bg2']}; --surface:{p['surface']}; --surface2:{p['surface2']};
  --text:{p['text']}; --muted:{p['muted']}; --border:{p['border']}; --grid:{p['grid']};
  --input:{p['input']}; --primary:{PRIMARY}; --cyan:{CYAN};
  --low:{ml.RISK_COLORS['LOW']}; --medium:{ml.RISK_COLORS['MEDIUM']};
  --high:{ml.RISK_COLORS['HIGH']}; --critical:{ml.RISK_COLORS['CRITICAL']};
  --radius:16px;
}}
html, body, [class*="css"] {{ font-family:'Inter', system-ui, -apple-system, sans-serif; }}
.stApp {{ background:
  radial-gradient(1200px 600px at 85% -10%, rgba(37,99,235,0.16), transparent 55%),
  radial-gradient(900px 500px at 5% 5%, rgba(6,182,212,0.08), transparent 50%),
  var(--bg); color:var(--text); }}
header[data-testid="stHeader"] {{ background:transparent; height:0; }}
[data-testid="stToolbar"] {{ right:12px; }}
.block-container {{ padding-top:0.6rem; padding-bottom:3rem; max-width:1500px; }}
[data-testid="stSidebar"] {{ background:var(--bg2); border-right:1px solid var(--border); min-width:272px; max-width:272px; }}
[data-testid="stSidebar"] > div:first-child {{ padding-top:1.1rem; }}
[data-testid="stSidebar"] .block-container {{ padding-top:0; }}
h1,h2,h3,h4 {{ font-family:'Space Grotesk', 'Inter', sans-serif; color:var(--text); letter-spacing:-0.02em; }}
p, span, label, div {{ color:var(--text); }}
[data-testid="stCaptionContainer"], .stCaption {{ color:var(--muted) !important; }}
a {{ color:var(--cyan); }}
hr {{ border-color:var(--border); }}
.block-container {{ animation:fgFade .35s ease; }}
@keyframes fgFade {{ from {{ opacity:0; transform:translateY(6px); }} to {{ opacity:1; transform:none; }} }}

/* ---------- Barre supérieure ---------- */
.st-key-topbar {{
  background:color-mix(in srgb, var(--bg2) 88%, transparent);
  border:1px solid var(--border); border-radius:18px; padding:10px 14px 4px 14px;
  margin-bottom:18px; backdrop-filter:blur(10px);
}}
.st-key-topbar [data-testid="stTextInput"] input,
.st-key-topbar [data-baseweb="select"] > div {{
  background:var(--input); border-color:var(--border); border-radius:10px;
}}
.st-key-topbar .stButton>button {{ background:var(--surface); border:1px solid var(--border); }}
.st-key-topbar .stButton>button:hover {{ border-color:var(--primary); }}

/* ---------- Cartes ---------- */
.fg-stat-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; margin:4px 0 18px 0; }}
.fg-stat {{ position:relative; background:linear-gradient(150deg,var(--surface) 0%, color-mix(in srgb, var(--surface2) 65%, transparent) 100%);
  border:1px solid var(--border); border-radius:var(--radius); padding:18px 20px; overflow:hidden;
  transition:transform .18s ease, border-color .18s ease, box-shadow .18s ease; }}
.fg-stat:hover {{ transform:translateY(-2px); border-color:rgba(37,99,235,.45); box-shadow:0 12px 36px rgba(2,8,23,.28); }}
.fg-stat::after {{ content:''; position:absolute; inset:0 auto auto 0; width:100%; height:3px;
  background:linear-gradient(90deg, var(--accent,var(--primary)), transparent 70%); }}
.fg-stat .fg-top {{ display:flex; align-items:center; justify-content:space-between; gap:10px; }}
.fg-stat .fg-label {{ color:var(--muted); font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em; }}
.fg-stat .fg-icon {{ width:34px; height:34px; display:grid; place-items:center; border-radius:10px;
  background:color-mix(in srgb, var(--accent,var(--primary)) 16%, transparent); font-size:1rem; }}
.fg-stat .fg-value {{ font-family:'Space Grotesk',sans-serif; font-size:1.95rem; font-weight:700; margin-top:12px; line-height:1.1; }}
.fg-stat .fg-delta {{ color:var(--muted); font-size:.78rem; margin-top:6px; }}
.fg-stat .fg-delta b {{ color:var(--accent,var(--primary)); }}

.fg-card {{ background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:18px 20px; }}
.fg-page-head {{ display:flex; align-items:flex-start; justify-content:space-between; gap:16px; margin:2px 0 18px 0; flex-wrap:wrap; }}
.fg-page-head .fg-eyebrow {{ color:var(--cyan); font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.14em; }}
.fg-page-head h1 {{ margin:4px 0 4px 0; font-size:1.72rem; }}
.fg-page-head p {{ margin:0; color:var(--muted); font-size:.92rem; }}
.fg-kicker {{ color:var(--muted); font-size:.82rem; }}

/* ---------- Badges ---------- */
.fg-badge {{ display:inline-flex; align-items:center; gap:6px; padding:3px 9px; border-radius:999px;
  font-size:.72rem; font-weight:700; letter-spacing:.04em; white-space:nowrap; }}
.fg-badge .dot {{ width:6px; height:6px; border-radius:50%; background:currentColor; }}
.fg-low {{ color:var(--low); background:rgba(34,197,94,.13); }}
.fg-medium {{ color:var(--medium); background:rgba(37,99,235,.14); }}
.fg-high {{ color:var(--high); background:rgba(245,158,11,.14); }}
.fg-critical {{ color:var(--critical); background:rgba(239,68,68,.15); }}
.fg-accept {{ color:var(--low); background:rgba(34,197,94,.13); }}
.fg-review {{ color:var(--high); background:rgba(245,158,11,.14); }}
.fg-block {{ color:var(--critical); background:rgba(239,68,68,.15); }}
.fg-neutral {{ color:var(--muted); background:color-mix(in srgb, var(--muted) 14%, transparent); }}
.fg-info {{ color:var(--cyan); background:rgba(6,182,212,.13); }}

/* ---------- Sidebar ---------- */
.fg-brand {{ display:flex; align-items:center; gap:12px; padding:0 4px 16px 4px; }}
.fg-shield {{ width:44px; height:44px; border-radius:13px; display:grid; place-items:center;
  background:linear-gradient(145deg,var(--primary),var(--cyan)); color:#fff; font-size:1.25rem;
  box-shadow:0 8px 24px rgba(37,99,235,.35); }}
.fg-brand .name {{ font-family:'Space Grotesk',sans-serif; font-size:1.12rem; font-weight:700; line-height:1.15; }}
.fg-brand .tag {{ color:var(--muted); font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; }}
.fg-side-label {{ color:var(--muted); font-size:.66rem; font-weight:700; letter-spacing:.14em;
  text-transform:uppercase; margin:14px 0 2px 6px; }}
.fg-user-card {{ background:var(--surface); border:1px solid var(--border); border-radius:13px; padding:10px 12px; margin-top:6px; }}
.fg-user-card .nm {{ font-weight:600; font-size:.86rem; }}
.fg-user-card .em {{ color:var(--muted); font-size:.72rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.fg-status {{ display:flex; align-items:center; gap:8px; color:var(--muted); font-size:.74rem; padding:10px 6px 0 6px; }}
.fg-pulse {{ width:8px; height:8px; border-radius:50%; background:var(--low); box-shadow:0 0 0 0 rgba(34,197,94,.5); animation:fgPulse 2.4s infinite; }}
@keyframes fgPulse {{ 0% {{ box-shadow:0 0 0 0 rgba(34,197,94,.45); }} 70% {{ box-shadow:0 0 0 7px rgba(34,197,94,0); }} 100% {{ box-shadow:0 0 0 0 rgba(34,197,94,0); }} }}

[data-testid="stSidebar"] [role="radiogroup"] {{ gap:2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding:9px 12px; border-radius:10px; margin:1px 0; width:100%;
  transition:background .15s ease, color .15s ease; color:var(--muted);
}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:color-mix(in srgb, var(--primary) 10%, transparent); color:var(--text); }}
[data-testid="stSidebar"] label:has(input:checked) {{
  background:linear-gradient(90deg, rgba(37,99,235,.22), rgba(6,182,212,.08));
  color:var(--text); font-weight:600; border-left:2px solid var(--cyan);
}}
[data-testid="stSidebar"] [role="radiogroup"] div[data-testid="stMarkdownContainer"] p {{ font-size:.87rem; }}

/* ---------- Widgets ---------- */
.stButton>button, .stDownloadButton>button, .stFormSubmitButton>button {{
  border-radius:10px; border:1px solid var(--border); background:var(--surface); color:var(--text);
  font-weight:600; font-size:.86rem; transition:all .15s ease;
}}
.stButton>button:hover, .stDownloadButton>button:hover, .stFormSubmitButton>button:hover {{
  border-color:var(--primary); color:var(--text); transform:translateY(-1px);
}}
.stButton>button[kind="primary"], .stFormSubmitButton>button[kind="primary"] {{
  background:linear-gradient(135deg,var(--primary),#3B82F6); border:none; color:#fff;
  box-shadow:0 8px 22px rgba(37,99,235,.28);
}}
.stTextInput input, .stNumberInput input, .stDateInput input, .stTimeInput input,
[data-baseweb="select"] > div, [data-baseweb="textarea"] textarea {{
  background:var(--input) !important; color:var(--text) !important;
  border-color:var(--border) !important; border-radius:10px !important;
}}
[data-baseweb="tag"] {{ background:color-mix(in srgb, var(--primary) 22%, transparent) !important; }}
[data-testid="stExpander"] {{ border:1px solid var(--border); border-radius:13px; background:var(--surface); }}
[data-testid="stExpander"] summary {{ font-weight:600; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--border); border-radius:13px; overflow:hidden; }}
[data-testid="stDataFrame"] * {{ font-family:'Inter',sans-serif; }}
[data-testid="stAlert"] {{ border-radius:12px; border:1px solid var(--border); }}
[data-testid="stMetric"] {{ background:var(--surface); border:1px solid var(--border); border-radius:13px; padding:12px 14px; }}
[data-testid="stMetricLabel"] {{ color:var(--muted); }}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap:6px; }}
[data-testid="stTabs"] [data-baseweb="tab"] {{ background:var(--surface); border-radius:9px; border:1px solid var(--border); padding:5px 14px; }}
[data-testid="stTabs"] [aria-selected="true"] {{ background:color-mix(in srgb, var(--primary) 20%, transparent); }}
[data-testid="stPopover"] > button {{ background:var(--surface); border:1px solid var(--border); border-radius:10px; }}
[data-testid="stPopoverBody"] {{ background:var(--surface); border:1px solid var(--border); }}

/* ---------- Détail / listes ---------- */
.fg-section {{ display:flex; align-items:center; justify-content:space-between; margin:22px 0 10px 0; }}
.fg-section h3 {{ margin:0; font-size:1.05rem; }}
.fg-section .fg-hint {{ color:var(--muted); font-size:.76rem; }}
.fg-list-item {{ display:flex; align-items:center; justify-content:space-between; gap:12px; padding:11px 0; border-bottom:1px solid var(--border); }}
.fg-list-item:last-child {{ border-bottom:none; }}
.fg-list-item .l {{ display:flex; flex-direction:column; gap:2px; }}
.fg-list-item .t {{ font-weight:600; font-size:.88rem; }}
.fg-list-item .s {{ color:var(--muted); font-size:.74rem; }}
.fg-empty {{ text-align:center; color:var(--muted); padding:28px 10px; font-size:.9rem; }}
.fg-score-hero {{ background:linear-gradient(145deg,var(--surface),color-mix(in srgb,var(--surface2) 60%,transparent));
  border:1px solid var(--border); border-radius:18px; padding:20px; }}
.fg-score-hero .score {{ font-family:'Space Grotesk',sans-serif; font-size:3.2rem; font-weight:700; line-height:1; }}
.fg-score-hero .score small {{ font-size:1rem; color:var(--muted); font-weight:500; }}
.fg-signal {{ display:flex; align-items:center; gap:12px; padding:9px 0; border-bottom:1px solid var(--border); }}
.fg-signal:last-child {{ border-bottom:none; }}
.fg-signal .bar {{ height:6px; border-radius:3px; background:linear-gradient(90deg,var(--primary),var(--cyan)); min-width:4px; }}
.fg-signal .nm {{ flex:1; font-size:.85rem; }}
.fg-signal .vl {{ color:var(--muted); font-size:.76rem; font-variant-numeric:tabular-nums; }}
.fg-timeline {{ border-left:1px solid var(--border); margin-left:6px; padding-left:16px; }}
.fg-timeline .ev {{ position:relative; padding:0 0 14px 0; }}
.fg-timeline .ev::before {{ content:''; position:absolute; left:-21px; top:4px; width:8px; height:8px; border-radius:50%; background:var(--cyan); }}
.fg-timeline .ev .h {{ font-size:.82rem; font-weight:600; }}
.fg-timeline .ev .m {{ font-size:.76rem; color:var(--muted); }}
.fg-login-art {{ min-height:520px; border-radius:22px; border:1px solid var(--border);
  background:radial-gradient(500px 300px at 30% 20%, rgba(37,99,235,.35), transparent 60%),
             radial-gradient(400px 300px at 80% 80%, rgba(6,182,212,.20), transparent 60%), var(--surface);
  position:relative; overflow:hidden; display:grid; place-items:center; }}
.fg-grid-bg {{ position:absolute; inset:0; background-image:linear-gradient(var(--grid) 1px,transparent 1px),linear-gradient(90deg,var(--grid) 1px,transparent 1px); background-size:32px 32px; mask-image:radial-gradient(circle at center, #000 30%, transparent 75%); }}

@media (max-width: 900px) {{
  .block-container {{ padding-left:.8rem; padding-right:.8rem; }}
  .fg-stat {{ padding:14px 16px; }}
  .fg-stat .fg-value {{ font-size:1.55rem; }}
  .fg-page-head h1 {{ font-size:1.35rem; }}
  .st-key-topbar {{ border-radius:14px; padding:8px 10px 2px 10px; }}
}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Composants HTML
# ---------------------------------------------------------------------------
def badge(label: str, kind: str | None = None) -> str:
    label = str(label)
    kind = kind or label.lower()
    css = {
        "low": "fg-low", "medium": "fg-medium", "high": "fg-high", "critical": "fg-critical",
        "accept": "fg-accept", "review": "fg-review", "block": "fg-block",
        "open": "fg-high", "acknowledged": "fg-medium", "investigating": "fg-info",
        "closed": "fg-low", "pending": "fg-neutral", "confirmed_fraud": "fg-critical",
        "false_positive": "fg-low", "inconclusive": "fg-neutral", "validated": "fg-low",
        "experimental": "fg-high", "in_progress": "fg-info", "mitigated": "fg-medium",
    }.get(kind.lower(), "fg-neutral")
    return f'<span class="fg-badge {css}"><span class="dot"></span>{label}</span>'


def risk_badge(level: str) -> str:
    return badge(level, level)


def decision_badge(decision: str) -> str:
    return badge(decision, decision)


def stat_grid(items: list[dict]) -> None:
    cards = []
    for item in items:
        accent = item.get("accent", PRIMARY)
        cards.append(f"""
        <div class="fg-stat" style="--accent:{accent}">
          <div class="fg-top">
            <span class="fg-label">{item['label']}</span>
            <span class="fg-icon">{item.get('icon','◫')}</span>
          </div>
          <div class="fg-value">{item['value']}</div>
          <div class="fg-delta">{item.get('delta','')}</div>
        </div>""")
    st.markdown(f'<div class="fg-stat-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def page_header(icon: str, eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(f"""
    <div class="fg-page-head">
      <div>
        <div class="fg-eyebrow">{icon} &nbsp;{eyebrow}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
    </div>""", unsafe_allow_html=True)


def section(title: str, hint: str = "") -> None:
    st.markdown(
        f'<div class="fg-section"><h3>{title}</h3><span class="fg-hint">{hint}</span></div>',
        unsafe_allow_html=True,
    )


def empty(message: str) -> None:
    st.markdown(f'<div class="fg-empty">{message}</div>', unsafe_allow_html=True)


def metric_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items):
        with col:
            st.metric(label, value, help=help_text or None)


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def sidebar(user: dict) -> str:
    st.sidebar.markdown("""
    <div class="fg-brand">
      <div class="fg-shield">🛡</div>
      <div><div class="name">FraudGuard AI</div><div class="tag">Financial Crime Intelligence</div></div>
    </div>""", unsafe_allow_html=True)

    items = auth.nav_items(user)
    labels = [f"{icon}   {label}" for icon, label, _ in items]
    keys = [key for _, _, key in items]
    current = st.session_state.get("page", "dashboard")
    index = keys.index(current) if current in keys else 0
    st.sidebar.markdown('<div class="fg-side-label">Supervision</div>', unsafe_allow_html=True)
    choice = st.sidebar.radio("Navigation", labels, index=index, label_visibility="collapsed", key="nav_radio")
    page = keys[labels.index(choice)]

    st.sidebar.markdown('<div class="fg-side-label">Profil de démonstration</div>', unsafe_allow_html=True)
    roles = list(auth.ROLE_LABELS.keys())
    role_labels = [auth.ROLE_LABELS[r] for r in roles]
    current_role = st.session_state.get("role", "admin")
    selected = st.sidebar.selectbox(
        "Rôle courant", role_labels, index=roles.index(current_role),
        label_visibility="collapsed", key="role_select",
    )
    new_role = roles[role_labels.index(selected)]
    if new_role != current_role:
        st.session_state["role"] = new_role
        allowed = auth.PAGES.get(new_role, [])
        if page not in allowed:
            st.session_state["page"] = "dashboard"
        st.session_state.pop("nav_radio", None)
        actor = auth.get_user_by_email(
            {"admin": "admin@fraudguard.ai", "analyst": "analyst@fraudguard.ai",
             "investigator": "investigator@fraudguard.ai", "auditor": "auditor@fraudguard.ai",
             "viewer": "viewer@fraudguard.ai"}[new_role]
        )
        db.record_audit(actor["email"] if actor else "demo", new_role, "ROLE_SWITCHED",
                        "session", {"from": current_role, "to": new_role})
        st.rerun()

    st.sidebar.markdown(f"""
    <div class="fg-user-card">
      <div class="nm">{user['name']}</div>
      <div class="em">{user['email']}</div>
      <div style="margin-top:7px">{badge(auth.role_label(user['role']), 'info')}</div>
    </div>
    <div class="fg-status"><span class="fg-pulse"></span> Tous les systèmes sont opérationnels</div>
    <div class="fg-status" style="padding-top:4px;opacity:.7">FraudGuard AI · v1.0.0</div>
    """, unsafe_allow_html=True)
    return page


def topbar(user: dict) -> tuple[str, int]:
    unread = db.scalar("SELECT COUNT(*) FROM notifications WHERE email = ? AND read = 0", (user["email"],))
    with st.container(key="topbar"):
        c = st.columns([3.0, 1.4, 0.9, 1.5, 0.55, 1.15], vertical_alignment="center")
        with c[0]:
            search = st.text_input(
                "Recherche", placeholder="Rechercher une transaction, un dossier, une alerte…",
                label_visibility="collapsed", key="global_search",
            )
        with c[1]:
            periods = {"7 derniers jours": 7, "30 derniers jours": 30,
                       "90 derniers jours": 90, "12 derniers mois": 365}
            current = st.session_state.get("period_days", 30)
            labels = list(periods.keys())
            values = list(periods.values())
            idx = values.index(current) if current in values else 1
            choice = st.selectbox("Période", labels, index=idx, label_visibility="collapsed", key="period_select")
            st.session_state["period_days"] = periods[choice]
        with c[2]:
            with st.popover(f"🔔 {unread}", width="stretch"):
                st.markdown("**Notifications**")
                notes = db.query_df(
                    "SELECT * FROM notifications WHERE email = ? ORDER BY created_at DESC LIMIT 8",
                    (user["email"],),
                )
                if notes.empty:
                    empty("Aucune notification.")
                else:
                    for _, n in notes.iterrows():
                        dot = {"critical": "🔴", "warning": "🟠", "success": "🟢"}.get(n["level"], "🔵")
                        st.markdown(
                            f"{dot} **{n['title']}**  \n<span style='color:var(--muted);font-size:.78rem'>{n['message']}</span>",
                            unsafe_allow_html=True,
                        )
                    if st.button("Tout marquer comme lu", key="read_all", width="stretch"):
                        db.execute("UPDATE notifications SET read = 1 WHERE email = ?", (user["email"],))
                        st.rerun()
        with c[3]:
            st.markdown(
                '<div style="display:flex;align-items:center;gap:8px;font-size:.78rem;color:var(--muted)">'
                '<span class="fg-pulse"></span> Système opérationnel · 99,98 %</div>',
                unsafe_allow_html=True,
            )
        with c[4]:
            moon = "☀️" if st.session_state.get("theme") == "dark" else "🌙"
            if st.button(moon, key="theme_toggle", help="Basculer le thème clair / sombre"):
                st.session_state["theme"] = "light" if st.session_state.get("theme") == "dark" else "dark"
                st.rerun()
        with c[5]:
            initials = "".join(part[0] for part in user["name"].split()[:2]).upper()
            with st.popover(f"👤 {initials} · {user['name'].split()[0]}", width="stretch"):
                st.markdown(f"**{user['name']}**")
                st.caption(f"{user['email']} · {auth.role_label(user['role'])}")
                st.markdown(badge("Session de démonstration", "info"), unsafe_allow_html=True)
                st.divider()
                if st.button("Réinitialiser la session", width="stretch", key="reset_session"):
                    for key in ["global_search", "period_select", "nav_radio"]:
                        st.session_state.pop(key, None)
                    st.session_state["page"] = "dashboard"
                    st.rerun()
    return search, st.session_state["period_days"]


# ---------------------------------------------------------------------------
# Graphiques
# ---------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    p = palette()
    fig.update_layout(
        template="plotly_dark" if st.session_state.get("theme") == "dark" else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=p["muted"], size=12),
        margin=dict(l=10, r=10, t=44, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=p["surface"], font_color=p["text"], bordercolor=p["border"]),
    )
    fig.update_xaxes(gridcolor=p["grid"], zeroline=False, linecolor=p["border"])
    fig.update_yaxes(gridcolor=p["grid"], zeroline=False, linecolor=p["border"])
    if height:
        fig.update_layout(height=height)
    return fig


def gauge(score: float, channel: str, height: int = 260) -> go.Figure:
    bands = ml.score_bands(channel)
    p = palette()
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(score),
        number={"suffix": " / 100", "font": {"size": 34, "family": "Space Grotesk"}},
        title={"text": "Score de risque", "font": {"size": 13, "color": p["muted"]}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": p["muted"],
                     "tickfont": {"size": 10}, "nticks": 6},
            "bar": {"color": ml.RISK_COLORS[ml.risk_level(channel, score)], "thickness": 0.32},
            "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
            "steps": [
                {"range": [0, bands["low_max"]], "color": "rgba(34,197,94,.18)"},
                {"range": [bands["low_max"], bands["medium_max"]], "color": "rgba(37,99,235,.18)"},
                {"range": [bands["medium_max"], bands["high_max"]], "color": "rgba(245,158,11,.18)"},
                {"range": [bands["high_max"], 100], "color": "rgba(239,68,68,.18)"},
            ],
            "threshold": {"line": {"color": p["text"], "width": 2}, "thickness": 0.8,
                          "value": bands["high_max"]},
        },
    ))
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=40, b=4),
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": p["text"]})
    return fig


def score_bar(score: float, channel: str) -> None:
    level = ml.risk_level(channel, score)
    color = ml.RISK_COLORS[level]
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px">
      <div style="flex:1;height:8px;border-radius:4px;background:var(--surface2);overflow:hidden">
        <div style="width:{min(max(score,0),100)}%;height:100%;background:{color};border-radius:4px"></div>
      </div>
      <span style="font-weight:700;font-size:.9rem">{score:.0f}</span>
    </div>""", unsafe_allow_html=True)


def timeline(events: pd.DataFrame) -> None:
    if events.empty:
        empty("Aucun événement.")
        return
    items = []
    for _, ev in events.iterrows():
        items.append(
            f'<div class="ev"><div class="h">{ev["action"]} · {ev["actor"]}</div>'
            f'<div class="m">{ev["created_at"]} — {ev.get("note","") or ""}</div></div>'
        )
    st.markdown(f'<div class="fg-timeline">{"".join(items)}</div>', unsafe_allow_html=True)


def score_distribution(df: pd.DataFrame) -> None:
    pass
