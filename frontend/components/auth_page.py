"""Login and Registration page (PRD Section 10.1)."""

import streamlit as st

from frontend.api_client import APIClientError, EnterpriseIQClient


def render_auth_page(client: EnterpriseIQClient) -> None:
    """Render the Login and Registration view."""
    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        st.markdown(
            """
            <div style="text-align:center; padding: 1.5rem 0 1rem 0;">
                <h1 style="margin-bottom:0.25rem;">EnterpriseIQ</h1>
                <p style="color:#6b7280; font-size:1.05rem;">
                    AI-Powered Enterprise Knowledge Assistant
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        login_tab, register_tab = st.tabs(["Sign In", "Create Account"])

        with login_tab:
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email", placeholder="employee@company.com")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")

                if submitted:
                    if not email.strip() or not password:
                        st.error("Please enter both email and password.")
                    else:
                        try:
                            data = client.login(email=email.strip(), password=password)
                            st.session_state["auth_token"] = data["access_token"]
                            st.session_state["current_user"] = data["user"]
                            st.session_state["active_page"] = "Dashboard"
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))

        with register_tab:
            with st.form("register_form", clear_on_submit=False):
                name = st.text_input("Full Name", placeholder="Jane Doe")
                reg_email = st.text_input("Work Email", placeholder="jane.doe@company.com")
                reg_password = st.text_input(
                    "Password", type="password", placeholder="Minimum 6 characters"
                )
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submitted = st.form_submit_button(
                    "Register Account", use_container_width=True, type="primary"
                )

                if reg_submitted:
                    if not name.strip() or not reg_email.strip() or not reg_password:
                        st.error("All fields are required.")
                    elif len(reg_password) < 6:
                        st.error("Password must be at least 6 characters long.")
                    elif reg_password != reg_confirm:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            data = client.register(
                                name=name.strip(),
                                email=reg_email.strip(),
                                password=reg_password,
                            )
                            st.session_state["auth_token"] = data["access_token"]
                            st.session_state["current_user"] = data["user"]
                            st.session_state["active_page"] = "Dashboard"
                            st.success("Account created! Welcome to EnterpriseIQ.")
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))

