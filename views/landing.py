"""Page d'accueil publique FraudGuard AI (aucune donnée métier exposée)."""
from __future__ import annotations

import streamlit as st

from ui import theme


def _goto(view: str | None) -> None:
    st.session_state["auth_view"] = view
    st.rerun()


def render() -> None:
    top = st.columns([4.6, 1.2], vertical_alignment="center")
    with top[0]:
        st.markdown(
            '<div class="fg-nav" style="padding-bottom:0">'
            '<div class="fg-brand" style="padding:0">'
            '<div class="fg-shield">🛡</div>'
            '<div><div class="name">FraudGuard AI</div>'
            '<div class="tag">Financial Crime Intelligence</div></div></div>'
            f'<div class="links">'
            f'<a href="#capabilities">{theme.t("landing.nav.features")}</a>'
            f'<a href="#how">{theme.t("landing.nav.home")}</a>'
            f'<a href="#about">{theme.t("landing.nav.about")}</a>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with top[1]:
        if st.button(theme.t("landing.nav.login"), type="primary", width="stretch",
                     key="landing_login"):
            _goto("login")

    st.markdown('<div class="fg-landing">', unsafe_allow_html=True)

    left, right = st.columns([1.12, 0.88], gap="large")
    with left:
        st.markdown(f"""
        <div style="padding-top:26px">
          <span class="fg-eyebrow">◉ {theme.t('landing.hero.eyebrow')}</span>
          <h1>{theme.t('landing.hero.title')}<br><span>{theme.t('landing.hero.subtitle')}</span></h1>
          <p class="lead">{theme.t('landing.hero.description')}</p>
        </div>""", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button(theme.t("landing.hero.cta"), type="primary", width="stretch",
                         key="hero_cta"):
                _goto("login")
        with c2:
            st.markdown(
                f'<a class="fg-cta secondary" href="#capabilities" '
                f'style="width:100%;justify-content:center">{theme.t("landing.hero.secondary")}</a>',
                unsafe_allow_html=True,
            )
        st.caption(theme.t("auth.restricted"))
    with right:
        st.markdown("""
        <div class="fg-hero-art">
          <div class="grid"></div>
          <div class="orb"></div>
          <div class="chip a">◆ Détection temps réel</div>
          <div class="chip b">◇ Score explicable</div>
          <div class="chip c">◈ Trois canaux</div>
          <div class="chip d">⬡ Traçabilité</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div id="capabilities" style="height:26px"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="margin:12px 0 16px 0">
      <span class="fg-eyebrow">{theme.t('landing.capabilities.eyebrow')}</span>
      <h2 style="margin:12px 0 4px 0">{theme.t('landing.capabilities.title')}</h2>
    </div>
    <div class="fg-cap-grid">
      <div class="fg-cap"><div class="ico">💳</div><h3>Card Banking</h3>
        <p>{theme.t('landing.capabilities.card')}. Analyse des composantes de la transaction,
        du montant et du calendrier de paiement.</p></div>
      <div class="fg-cap"><div class="ico">📱</div><h3>Mobile Money</h3>
        <p>{theme.t('landing.capabilities.mobile')}. Suivi des transferts et paiements mobiles
        avec un modèle dédié au canal.</p></div>
      <div class="fg-cap"><div class="ico">🛒</div><h3>E-commerce Payment</h3>
        <p>{theme.t('landing.capabilities.ecommerce')}. Prise en compte de la catégorie,
        du marchand, de la distance et du profil de dépense.</p></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div id="how" style="height:30px"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="margin:12px 0 16px 0">
      <span class="fg-eyebrow">{theme.t('landing.how.eyebrow')}</span>
      <h2 style="margin:12px 0 4px 0">{theme.t('landing.how.title')}</h2>
    </div>
    <div class="fg-steps">
      <div class="fg-step"><div class="n">01</div><h3>{theme.t('landing.how.1.title')}</h3>
        <p>{theme.t('landing.how.1.text')}</p></div>
      <div class="fg-step"><div class="n">02</div><h3>{theme.t('landing.how.2.title')}</h3>
        <p>{theme.t('landing.how.2.text')}</p></div>
      <div class="fg-step"><div class="n">03</div><h3>{theme.t('landing.how.3.title')}</h3>
        <p>{theme.t('landing.how.3.text')}</p></div>
      <div class="fg-step"><div class="n">04</div><h3>{theme.t('landing.how.4.title')}</h3>
        <p>{theme.t('landing.how.4.text')}</p></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div id="about" style="height:30px"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="fg-card" style="margin-top:8px">
      <span class="fg-eyebrow">{theme.t('landing.about.eyebrow')}</span>
      <h2 style="margin:12px 0 8px 0">{theme.t('landing.about.title')}</h2>
      <p style="color:var(--muted);line-height:1.65;max-width:900px">{theme.t('landing.about.text')}</p>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:18px;margin-top:18px">
        <div><div class="fg-kicker">{theme.t('landing.about.tech')}</div>
          <div style="font-size:.88rem;margin-top:4px">{theme.t('landing.about.tech.text')}</div></div>
        <div><div class="fg-kicker">{theme.t('landing.about.privacy')}</div>
          <div style="font-size:.88rem;margin-top:4px">{theme.t('landing.about.privacy.text')}</div></div>
        <div><div class="fg-kicker">{theme.t('landing.about.contact')}</div>
          <div style="font-size:.88rem;margin-top:4px">{theme.t('landing.about.contact.text')}</div></div>
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="fg-footer">
      <div>© {theme.t('landing.hero.title')} — {theme.t('landing.footer.signature')}<br>
        <span>{theme.t('landing.footer.tagline')}</span></div>
      <div>{theme.t('landing.footer.rights')}</div>
    </div></div>""", unsafe_allow_html=True)
