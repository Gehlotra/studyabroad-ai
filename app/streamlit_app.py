"""
StudyAbroad AI - main entry point.

Run locally:   streamlit run app/streamlit_app.py
On the Azure VM: runs as a systemd service (see deploy/setup_vm.sh)
"""
import streamlit as st

from auth import log_in, sign_up
from db import ensure_seed_data, get_engine, using_azure

st.set_page_config(page_title="StudyAbroad AI", layout="wide")

get_engine()
ensure_seed_data()


def login_page():
    st.title("StudyAbroad AI")
    st.caption("Find, compare and plan study abroad programs. Please log in or create an account.")
    tab_login, tab_signup = st.tabs(["Log in", "Sign up"])

    with tab_login:
        with st.form("login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                email = log_in(username, password)
                if email:
                    st.session_state.user = {"username": username.strip(), "email": email}
                    st.rerun()
                else:
                    st.error("Wrong username or password.")

    with tab_signup:
        with st.form("signup"):
            username = st.text_input("Username", key="su_user")
            email = st.text_input("Email", key="su_email")
            password = st.text_input("Password (8+ characters)", type="password", key="su_pw")
            if st.form_submit_button("Create account", type="primary"):
                err = sign_up(username, email, password)
                if err:
                    st.error(err)
                else:
                    st.success("Account created. You can log in now.")


if "user" not in st.session_state:
    nav = st.navigation([st.Page(login_page, title="Log in")])
else:
    pages = {
        "Data": [
            st.Page("views/home.py", title="Home", default=True),
            st.Page("views/student_10.py", title="Student 10 data pull"),
            st.Page("views/search.py", title="Search a student"),
            st.Page("views/upload.py", title="Upload data"),
        ],
        "Analytics": [
            st.Page("views/dashboard.py", title="Dashboard"),
            st.Page("views/basket.py", title="Basket analysis"),
            st.Page("views/churn.py", title="Churn analysis"),
            st.Page("views/clv.py", title="CLV (ML)"),
            st.Page("views/forecast.py", title="Exchange rates & forecast"),
        ],
    }
    nav = st.navigation(pages)
    with st.sidebar:
        st.write(f"Signed in as **{st.session_state.user['username']}**")
        st.caption(st.session_state.user["email"])
        st.caption("Database: Azure SQL" if using_azure() else "Database: local SQLite (testing)")
        if st.button("Log out"):
            del st.session_state.user
            st.rerun()

nav.run()
