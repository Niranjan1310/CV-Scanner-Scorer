"""
History & Past Reports View (Tab 2)
"""

import streamlit as st


def render_history_view(client):
    st.markdown("## 📜 Past Resume Evaluations")
    st.markdown("View previous analyses stored in your Supabase database.")

    if st.button("🔄 Refresh History"):
        st.rerun()

    try:
        history_records = client.get_history(token=st.session_state.token)
        if not history_records:
            st.info("No past analyses found for your user account yet.")
        else:
            for item in history_records:
                with st.expander(f"📄 {item.get('filename')} • Score: {item.get('ats_score')}/100 • {item.get('date', '')[:10]}"):
                    c1, c2, c3 = st.columns([2, 1, 1])
                    c1.write(f"**Keywords Match:** {item.get('keyword_match', 0)}%")
                    c1.write(f"**Missing Keywords:** {', '.join(item.get('missing_keywords', []))[:100]}...")

                    pdf_key = f"cached_pdf_{item.get('id')}"
                    if pdf_key not in st.session_state:
                        st.session_state[pdf_key] = None

                    if st.session_state[pdf_key] is None:
                        if c2.button("📥 Prepare PDF", key=f"pdf_{item.get('id')}"):
                            with st.spinner("Fetching PDF report..."):
                                try:
                                    st.session_state[pdf_key] = client.get_history_pdf(item["id"], token=st.session_state.token)
                                    st.rerun()
                                except Exception as err:
                                    st.error(f"Download failed: {err}")
                    else:
                        c2.download_button(
                            "⬇️ Click to Download",
                            data=st.session_state[pdf_key],
                            file_name=f"report_{item.get('filename')}.pdf",
                            mime="application/pdf",
                            key=f"dl_{item.get('id')}",
                        )

                    if c3.button("🗑️ Delete Record", key=f"del_{item.get('id')}"):
                        if client.delete_history_entry(item["id"], token=st.session_state.token):
                            st.success("Deleted!")
                            st.rerun()
                        else:
                            st.error("Could not delete record.")
    except Exception as exc:
        st.warning(f"Could not load history: {exc}. Ensure Supabase is configured.")

