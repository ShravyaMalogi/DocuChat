# Chat with Your Documents (RAG)

Upload PDFs and ask questions. Answers come from Gemini, grounded in retrieved chunks, with page citations.

## Pipeline
1. **Upload PDFs**: Streamlit file uploader (multiple files)
2. **Extract**: `pypdf`, page by page
3. **Chunk**: ~1000 chars with 200 overlap, split on sentence boundaries, page number kept as metadata
4. **Embed**: Gemini `gemini-embedding-001` (768-dim; `RETRIEVAL_DOCUMENT` for chunks, `RETRIEVAL_QUERY` for questions)
5. **Store**: ChromaDB persistent store (`./chroma_db`, cosine similarity)
6. **Retrieve**: top-k similar chunks, optionally filtered to selected documents
7. **Generate**: Gemini `gemini-2.5-flash` streams an answer using only the retrieved context

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your key from https://aistudio.google.com/apikey
streamlit run app.py
```

## Files
- `rag.py`: pipeline (extract, chunk, embed, store, retrieve, generate)
- `app.py`: Streamlit chat UI

## Notes
- Re-uploading the same PDF is skipped (content hash).
- Scanned PDFs without a text layer need OCR first.
- Model names can be changed via `CHAT_MODEL` / `EMBED_MODEL` env vars.
- Ideas to extend: query rewriting for follow-ups, reranking, DOCX/TXT support, evaluation set.
