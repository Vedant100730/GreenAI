"""Green AI Optimizer — sustainability dashboard entry point."""
import streamlit as st

from database.db_manager import initialize_database
from ui_components import inject_styles
from ui_pages import VIEWS

st.set_page_config(page_title="Green AI Optimizer", page_icon="🌿", layout="wide")
initialize_database()
inject_styles()
st.session_state.setdefault("current_page", "Dashboard")


def navigate(page: str) -> None:
    st.session_state.current_page = page


with st.sidebar:
    st.markdown("<div style='font-size:1.35rem;font-weight:800;color:#fff'>🌿 Green AI</div>", unsafe_allow_html=True)
    st.caption("A clearer view of AI's environmental footprint")
    navigation_groups = {
        "GET STARTED": ["Dashboard", "Model Library", "Upload Model"],
        "ANALYZE": ["Model Analysis", "Energy Monitoring", "Batch Experiments"],
        "OPTIMIZE": ["Optimization", "Model Comparison", "Pareto Frontier", "Break-even Analysis"],
        "INSIGHTS": ["Recommendations", "AI Green Advisor", "Experiment History", "Reports"],
    }
    for heading, pages in navigation_groups.items():
        st.markdown(f"<p class='section-kicker' style='margin:1.2rem 0 .35rem'>{heading}</p>", unsafe_allow_html=True)
        for page in pages:
            active = st.session_state.current_page == page
            if st.button(("●  " if active else "　 ") + page, key=f"nav_{page}",
                         type="primary" if active else "secondary", use_container_width=True):
                navigate(page)
                st.rerun()
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.caption("Measurements run on this computer. Energy and carbon values are estimates.")

page = st.session_state.current_page
try:
    VIEWS[page]()
except Exception as exc:
    st.error(f"This page could not be displayed: {exc}")
    st.caption("Your saved experiments remain in the local history database.")
