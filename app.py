import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag import RAG

load_dotenv()
st.set_page_config(page_title="DocuChat", page_icon="📄", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "upload_in_sidebar" not in st.session_state:
    st.session_state.upload_in_sidebar = False
if not st.session_state.upload_in_sidebar:
    st.markdown(
        "<style>[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'], "
        "[data-testid='collapsedControl'] { display: none; }</style>",
        unsafe_allow_html=True,
    )

ICON_UPLOAD = '<svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>'
ICON_SEARCH = '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>'
ICON_DOC = '<svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>'


def card(icon, title, sub):
    return f'<div class="fcard"><div class="ficon">{icon}</div><div class="ftitle">{title}</div><div class="fsub">{sub}</div></div>'


def hero_html(n_docs: int, show_cards: bool) -> str:
    hint = (
        f'<div class="hint ok">{n_docs} document{"s" if n_docs != 1 else ""} ready · ask away</div>'
        if n_docs
        else '<div class="hint">Upload a PDF below to get started</div>'
    )
    html = (
        '<div class="nav"><div class="brand">Docu<span>Chat</span></div><div class="nav-pill">Powered by Gemini</div></div>'
        '<div class="hero"><div class="badge">✦ RAG · ChromaDB · Gemini</div>'
        '<h1>Ask <span class="hl">Anything</span><br>About Your PDFs</h1>'
        '<p>Upload your documents and get answers grounded in their content, with page citations for every response.</p>'
        f'{hint}</div>'
    )
    if show_cards:
        html += (
            '<div class="cards">'
            + card(ICON_UPLOAD, "Upload PDFs", "Multiple files, indexed instantly")
            + card(ICON_SEARCH, "Smart Retrieval", "Semantic search with ChromaDB")
            + card(ICON_DOC, "Cited Answers", "Page-level sources, no guessing")
            + "</div>"
        )
    return html


hero_slot = st.empty()

api_key = os.getenv("GEMINI_API_KEY", "")
if not api_key:
    hero_slot.markdown(hero_html(0, False), unsafe_allow_html=True)
    st.error("GEMINI_API_KEY not found. Add it to your .env file and restart the app.")
    st.stop()

rag = RAG(api_key)

def process_files(files):
    indexed = False
    for f in files:
        with st.spinner(f"Indexing {f.name}..."):
            try:
                status, n = rag.add_pdf(f.name, f.getvalue())
            except Exception as e:  # API/quota/parse errors
                st.error(f"{f.name}: {e}")
                continue
        if status == "added":
            st.success(f"{f.name}: {n} chunks indexed")
            indexed = True
        elif status == "exists":
            st.info(f"{f.name}: already indexed")
            indexed = True
        else:
            st.warning(f"{f.name}: no extractable text (scanned PDF?)")
    return indexed


docs = rag.list_documents()
hero_slot.markdown(hero_html(len(docs), show_cards=not st.session_state.messages), unsafe_allow_html=True)

if not st.session_state.upload_in_sidebar:
    center_upload = st.columns([1, 3, 1])[1]
    with center_upload:
        st.subheader("Upload your PDFs")
        with st.form("center_upload_form"):
            files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True, key="center_pdf_uploader")
            index_clicked = st.form_submit_button("Index documents", type="primary", use_container_width=True)
        if index_clicked:
            if files and process_files(files):
                st.session_state.upload_in_sidebar = True
                docs = rag.list_documents()
            elif not files:
                st.warning("Choose at least one PDF to index.")
        if not st.session_state.upload_in_sidebar:
            top_k = st.slider(
                "Text sections to search",
                1,
                100,
                5,
                help="Higher values add more context but can increase answer time and token usage.",
                key="center_top_k",
            )

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    if st.session_state.upload_in_sidebar:
        st.header("Upload PDFs")
        with st.form("sidebar_upload_form"):
            files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True, key="sidebar_pdf_uploader")
            index_clicked = st.form_submit_button("Index documents", type="primary", use_container_width=True)
        if index_clicked:
            if files and process_files(files):
                docs = rag.list_documents()
            elif not files:
                st.warning("Choose at least one PDF to index.")
        top_k = st.slider(
            "Text sections to search",
            1,
            100,
            5,
            help="Higher values add more context but can increase answer time and token usage.",
            key="sidebar_top_k",
        )

    st.header("Indexed documents")
    selected: list[str] = []
    if not docs:
        st.caption("Nothing indexed yet.")
    for doc_id, name in docs.items():
        c1, c2 = st.columns([5, 1])
        if c1.checkbox(name, value=True, key=f"sel-{doc_id}"):
            selected.append(doc_id)
        if c2.button("🗑", key=f"del-{doc_id}", help=f"Remove {name}"):
            rag.delete_document(doc_id)
            st.rerun()

    col_a, col_b = st.columns(2)
    if col_a.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if col_b.button("Reset all", use_container_width=True):
        rag.reset()
        st.session_state.messages = []
        st.rerun()


# ------------------------------------------------------------------- chat --
def show_sources(hits):
    with st.expander(f"Sources ({len(hits)})"):
        for i, h in enumerate(hits, start=1):
            st.markdown(f"**[{i}] {h['source']} — page {h['page']}** · similarity {1 - h['distance']:.2f}")
            st.caption(h["text"][:400] + ("…" if len(h["text"]) > 400 else ""))


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            show_sources(msg["hits"])

if question := st.chat_input("Ask something about your documents…"):
    if not docs:
        st.warning("Upload and process at least one PDF first.")
        st.stop()
    if not selected:
        st.warning("Select at least one document in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            hits = rag.retrieve(question, k=top_k, doc_ids=selected)
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
            answer = st.write_stream(rag.answer_stream(question, hits, history))
            hit_dicts = [h.__dict__ for h in hits]
            show_sources(hit_dicts)
            st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hit_dicts})
        except Exception as e:
            st.error(f"Something went wrong: {e}")