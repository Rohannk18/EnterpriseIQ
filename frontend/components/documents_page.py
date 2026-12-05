"""Document Upload and Management page (PRD Section 10.3 & FR-03/04/05)."""

import streamlit as st

from frontend.api_client import APIClientError, EnterpriseIQClient


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def render_documents_page(client: EnterpriseIQClient) -> None:
    """Render multi-PDF upload area, search/filter bar, and document table."""
    st.title("Document Management")
    st.caption("Upload PDF files (max 20 MB each). Text is extracted, chunked, and indexed automatically.")

    with st.container(border=True):
        st.subheader("Upload PDF Documents")
        uploaded_files = st.file_uploader(
            "Drag and drop PDF files here or browse",
            type=["pdf"],
            accept_multiple_files=True,
            help="Text-based PDFs up to 20 MB are supported. Scanned image-only PDFs will be flagged.",
        )

        if uploaded_files:
            if st.button("Upload & Process Selected PDFs", type="primary"):
                payload_files = [(f.name, f.getvalue()) for f in uploaded_files]
                progress = st.progress(0.25, text="Uploading PDFs to EnterpriseIQ...")
                try:
                    result = client.upload_documents(payload_files)
                    progress.progress(1.0, text="Upload complete!")

                    for item in result.get("uploaded", []):
                        doc = item["document"]
                        if item.get("duplicate"):
                            st.warning(f"**{doc['filename']}**: {item['message']}")
                        else:
                            st.success(f"**{doc['filename']}**: {item['message']}")

                    for err in result.get("errors", []):
                        st.error(f"**{err['filename']}**: {err['error']}")
                except APIClientError as exc:
                    progress.empty()
                    st.error(f"Upload failed: {exc}")

    st.divider()

    # Search and filter bar
    if "doc_search_query" in st.session_state:
        st.session_state["doc_search_input"] = st.session_state.pop("doc_search_query")

    f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
    with f_col1:
        search_text = st.text_input(
            "Search by filename",
            key="doc_search_input",
            placeholder="Filter documents by filename...",
        )
    with f_col2:
        status_filter = st.selectbox(
            "Processing Status",
            options=["All", "Processed", "Processing", "Uploaded", "Failed"],
        )
    with f_col3:
        st.write("")
        st.write("")
        if st.button("Refresh List", use_container_width=True):
            st.rerun()

    try:
        docs = client.list_documents(search=search_text.strip() or None, status=status_filter)
    except APIClientError as exc:
        st.error(f"Failed to load documents: {exc}")
        return

    if not docs:
        st.info("No matching documents found.")
        return

    for doc in docs:
        status = doc["processing_status"]
        status_icon = {
            "Processed": "✅",
            "Processing": "⏳",
            "Uploaded": "📤",
            "Failed": "❌",
        }.get(status, "📄")

        with st.container(border=True):
            c_info, c_actions = st.columns([3, 2])
            with c_info:
                st.markdown(f"### {status_icon} {doc['filename']}")
                st.caption(
                    f"Status: **{status}** · Size: {_format_size(doc['file_size'])} · "
                    f"Pages: {doc['total_pages']} · Chunks: {doc['chunk_count']} · "
                    f"Uploaded: {doc['upload_date'][:19].replace('T', ' ')}"
                )
                if doc.get("error_message"):
                    st.error(f"Processing error: {doc['error_message']}")

            with c_actions:
                b1, b2, b3 = st.columns(3)
                if b1.button("View PDF", key=f"view_{doc['document_id']}", use_container_width=True):
                    st.session_state["viewer_document_id"] = doc["document_id"]
                    st.session_state["viewer_page"] = 1
                    st.session_state["viewer_highlight"] = None
                    st.session_state["active_page"] = "Source Viewer"
                    st.rerun()

                can_reprocess = status in ("Failed", "Uploaded", "Processed")
                if b2.button(
                    "Reprocess",
                    key=f"reproc_{doc['document_id']}",
                    disabled=not can_reprocess,
                    use_container_width=True,
                ):
                    try:
                        client.process_document(doc["document_id"], force=(status == "Processed"))
                        st.success(f"Reprocessing queued for {doc['filename']}.")
                        st.rerun()
                    except APIClientError as exc:
                        st.error(str(exc))

                if b3.button("Delete", key=f"del_{doc['document_id']}", use_container_width=True):
                    try:
                        client.delete_document(doc["document_id"])
                        st.success(f"Deleted {doc['filename']}.")
                        st.rerun()
                    except APIClientError as exc:
                        st.error(str(exc))

