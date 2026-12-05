"""Shared visual language for the Green AI Streamlit interface."""
from html import escape

import streamlit as st


def inject_styles() -> None:
    """Apply the product palette and reusable responsive components."""
    st.markdown("""
    <style>
    :root { --forest:#173F35; --green:#387653; --sage:#A8C8A0; --page:#F4F6EF;
            --card:#FFFFFF; --ink:#202923; --muted:#718078; --amber:#F4E9C9; --red:#F2DEDA; }
    .stApp { background:var(--page); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(244,246,239,.92); }
    [data-testid="stSidebar"] { background:var(--forest); }
    [data-testid="stSidebar"] * { color:#F7FAF5; }
    [data-testid="stSidebar"] button { border:1px solid rgba(255,255,255,.13); border-radius:10px; text-align:left; }
    [data-testid="stSidebar"] button:hover { border-color:var(--sage); background:#245344; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#D4E2D8; }
    [data-testid="stBaseButton-primary"] { background:var(--forest); border-color:var(--forest); }
    [data-testid="stBaseButton-primary"]:hover { background:var(--green); border-color:var(--green); }
    .block-container { padding-top:2.1rem; padding-bottom:3rem; max-width:1320px; }
    h1,h2,h3 { color:var(--forest); letter-spacing:-.025em; }
    p, label, [data-testid="stCaptionContainer"] { color:var(--muted); }
    .hero { background:linear-gradient(120deg,#173F35 0%,#285C49 66%,#387653 100%);
            padding:2.3rem 2.5rem; border-radius:24px; color:#fff; margin:.5rem 0 1.5rem;
            box-shadow:0 16px 40px rgba(23,63,53,.13); }
    .hero h1 { color:#fff; font-size:clamp(2rem,4vw,3.2rem); margin:0 0 .6rem; }
    .hero p { color:#E1ECE3; font-size:1.05rem; max-width:720px; margin:0; }
    .eyebrow { color:#C3DDBA; text-transform:uppercase; letter-spacing:.14em; font-size:.75rem; font-weight:700; }
    .ui-card { background:var(--card); border:1px solid #E5EAE2; border-radius:18px;
               padding:1.15rem 1.25rem; min-height:118px; box-shadow:0 6px 20px rgba(31,53,41,.035); }
    .ui-card h3 { font-size:1.02rem; margin:.2rem 0 .45rem; color:var(--forest); }
    .ui-card p { margin:0; font-size:.9rem; line-height:1.45; color:var(--muted); }
    .metric-card { background:#fff; border:1px solid #E5EAE2; border-radius:16px; padding:1rem 1.1rem;
                   min-height:112px; box-shadow:0 5px 16px rgba(31,53,41,.035); }
    .metric-label { color:var(--muted); font-size:.82rem; font-weight:600; }
    .metric-value { color:var(--forest); font-size:1.65rem; font-weight:750; margin:.28rem 0; }
    .metric-help { color:var(--muted); font-size:.76rem; line-height:1.35; }
    .recommend-card { background:#E9F1E5; border-left:5px solid var(--green); border-radius:14px;
                      padding:1.1rem 1.25rem; color:var(--forest); }
    .notice-card { background:#fff; border:1px solid #E5EAE2; border-radius:16px; padding:1.2rem; }
    .section-kicker { color:var(--green); text-transform:uppercase; font-size:.72rem; font-weight:750; letter-spacing:.12em; }
    div[data-testid="stExpander"] { background:#fff; border:1px solid #E5EAE2; border-radius:14px; }
    [data-testid="stDataFrame"] { border:1px solid #E5EAE2; border-radius:14px; overflow:hidden; }
    @media (max-width:760px) { .hero { padding:1.5rem; border-radius:18px; } .block-container { padding-top:1rem; } }
    </style>
    """, unsafe_allow_html=True)


def page_header(title: str, description: str, eyebrow: str = "GREEN AI OPTIMIZER") -> None:
    st.markdown(f'<div class="section-kicker">{escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(description)


def metric_card(label: str, value: str, explanation: str) -> None:
    st.markdown(
        '<div class="metric-card">'
        f'<div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(value)}</div>'
        f'<div class="metric-help">{escape(explanation)}</div></div>',
        unsafe_allow_html=True,
    )


def info_card(title: str, description: str, icon: str = "🌱") -> None:
    st.markdown(f'<div class="ui-card"><h3>{escape(icon)}&nbsp; {escape(title)}</h3>'
                f'<p>{escape(description)}</p></div>', unsafe_allow_html=True)


def recommendation_card(text: str, title: str = "Green AI recommendation") -> None:
    st.markdown(f'<div class="recommend-card"><strong>{escape(title)}</strong><br>{escape(text)}</div>',
                unsafe_allow_html=True)


def empty_state(title: str, message: str) -> None:
    st.markdown(f'<div class="notice-card"><h3>{escape(title)}</h3><p>{escape(message)}</p></div>',
                unsafe_allow_html=True)
