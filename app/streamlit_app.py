import streamlit as st

from common import CSS, author_note

st.set_page_config(page_title="Football international", page_icon="⚽", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

pages = [
    st.Page("views/accueil.py", title="Accueil", icon=":material/home:", default=True),
    st.Page("views/equipe.py", title="Équipe", icon=":material/shield:", url_path="equipe"),
    st.Page("views/comparaison.py", title="Comparaison", icon=":material/compare_arrows:", url_path="comparaison"),
    st.Page("views/prediction.py", title="Prédiction", icon=":material/insights:", url_path="prediction"),
]
page = st.navigation(pages)
with st.sidebar:
    author_note()
page.run()
