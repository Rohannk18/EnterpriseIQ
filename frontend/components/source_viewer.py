"""Source Viewer page for inspecting original PDF pages and highlighted excerpts (PRD Section 10.5)."""

import streamlit as st

from frontend.api_client import APIClientError, EnterpriseIQClient


def render_source_viewer_page(client: EnterpriseIQClient) -> None:
    """Render an interactive PDF page viewer with page navigation and excerpt highlights."""
    st.title("Source Viewer")
    st.caption("Verify AI citations directly against the original uploaded PDF page.")

    try:
        docs = client.list_documents()
    except APIClientError as exc:
        st.error(f"Unable to load documents: {exc}")
        return

    if not docs:
        st.info("No documents uploaded yet. Upload a PDF on the Documents page first.")
        return

    doc_map = {d["document_id"]: d for d in docs}
    default_doc_id = st.session_state.get("viewer_document_id")
    if default_doc_id not in doc_map:
        default_doc_id = docs[0]["document_id"]
        st.session_state["viewer_document_id"] = default_doc_id

    doc_ids = list(doc_map.keys())
    selected_idx = doc_ids.index(default_doc_id)

    selected_doc_id = st.selectbox(
        "Select Document",
        options=doc_ids,
        index=selected_idx,
        format_func=lambda did: f"{doc_map[did]['filename']} ({doc_map[did]['total_pages']} pages)",
    )

    if selected_doc_id != st.session_state.get("viewer_document_id"):
        st.session_state["viewer_document_id"] = selected_doc_id
        st.session_state["viewer_page"] = 1
        st.session_state["viewer_highlight"] = None

    doc = doc_map[selected_doc_id]
    total_pages = max(1, int(doc.get("total_pages") or 1))
    current_page = int(st.session_state.get("viewer_page", 1))
    current_page = max(1, min(current_page, total_pages))

    nav1, nav2, nav3, nav4 = st.columns([1, 2, 1, 2])
    with nav1:
        if st.button("◀ Previous", disabled=current_page <= 1, use_container_width=True):
            st.session_state["viewer_page"] = current_page - 1
            st.rerun()
    with nav2:
        chosen_page = st.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            value=current_page,
            step=1,
            label_visibility="collapsed",
        )
        if int(chosen_page) != current_page:
            st.session_state["viewer_page"] = int(chosen_page)
            st.rerun()
    with nav3:
        if st.button("Next ▶", disabled=current_page >= total_pages, use_container_width=True):
            st.session_state["viewer_page"] = current_page + 1
            st.rerun()
    with nav4:
        try:
            pdf_bytes = client.download_document_bytes(selected_doc_id)
            st.download_button(
                label="Download Original PDF",
                data=pdf_bytes,
                file_name=doc["filename"],
                mime="application/pdf",
                use_container_width=True,
            )
        except APIClientError:
            pass

    highlight_text = st.session_state.get("viewer_highlight")
    if highlight_text:
        with st.container(border=True):
            h_col1, h_col2 = st.columns([5, 1])
            h_col1.markdown(f"**Highlighted Citation Excerpt (Page {current_page}):**")
            h_col1.info(highlight_text)
            if h_col2.button("Clear Highlight", use_container_width=True):
                st.session_state["viewer_highlight"] = None
                st.rerun()

    try:
        page_png = client.get_document_page_png(
            document_id=selected_doc_id,
            page_num=current_page,
            highlight=highlight_text,
        )
        st.image(
            page_png,
            caption=f"{doc['filename']} — Page {current_page} of {total_pages}",
            use_container_width=True,
        )
    except APIClientError as exc:
        st.error(f"Could not render PDF page: {exc}")

