# Project Context: Local RAG with Python & LangChain

> ⚠️ **REGRA DE DOCUMENTAÇÃO:** este arquivo deve ser **sempre atualizado** após qualquer alteração relevante no projeto (novo arquivo, mudança de arquitetura, fix crítico, nova dependência, mudança de porta/modelo). Mantenha-o sincronizado com o estado real do código — ele é a fonte de contexto para novas sessões.

## 📌 Overview
A system for Retrieval-Augmented Generation (RAG) designed to run 100% locally on Windows, allowing interaction with PDF documents using a Local LLM and local Embeddings.

There are **four versions** of the app:
- `rag_app.py` — **v1**, original CLI (terminal) version. Re-ingests the PDF from scratch on every run.
- `rag_app_v2.py` — **v2**, Streamlit web UI + conversation memory + multi-PDF + MMR + anti-duplication manifest. Run with `streamlit run rag_app_v2.py` (NOT `py rag_app_v2.py`).
- `rag_app_v3.py` — **v3**, multi-provider chat (LM Studio local, OpenRouter, NVIDIA NIM) with sidebar UI for API key + model selection. Embeddings fixed local (LM Studio). Run with `streamlit run rag_app_v3.py`.
- `rag_app_v4.py` — **v4**, current: **provider config in modal dialog** (`st.dialog`), **API keys persisted in localStorage** (via query_params fallback), **sidebar reorganized with expanders** (clean, collapsible sections). Run with `streamlit run rag_app_v4.py`.

## 🛠️ Tech Stack
- **Orchestration:** LangChain (LCEL - LangChain Expression Language).
- **UI:** Streamlit (v2, v3, v4) — v4 usa `st.dialog` (modal) + `st.expander` (collapsible sections).
- **LLM Provider (v2):** LM Studio (Local Server, OpenAI-compatible API).
- **LLM Provider (v3/v4):** **Multi-provider** — LM Studio (local), **OpenRouter**, **NVIDIA NIM** — all OpenAI-compatible (`/v1/chat/completions`). v4: selecionado via modal dialog, API key no localStorage.
- **Embeddings Provider:** LM Studio (Nomic Embeddings) via custom class — **fixed local**, NOT configurable (DB compatibility).
- **Vector Database:** ChromaDB (local persistence in `./db_rag`), imported from `langchain-chroma` (fallback: `langchain-community`).
- **Document Loader:** `PyPDFLoader`.
- **Text Splitting:** `RecursiveCharacterTextSplitter` (chunk_size=1000, overlap=200).
- **Runtime:** Python 3.10+ in a virtual environment (`.venv`).

## 🏗️ Current Architecture (v4)
1. **Ingestion Flow:** `PDF(s)` → `PyPDFLoader` → `RecursiveCharacterTextSplitter` → `LMStudioEmbeddings` (local) → `ChromaDB` (persisted in `./db_rag`, merge incremental).
2. **Retrieval Flow:** `User Query` → `LMStudioEmbeddings` → `ChromaDB` with **MMR** (`k` from UI slider, default 3, `fetch_k = max(k*3, 12)`) → Context Fragments.
3. **Generation Flow:** `Context` + `History` (last 10 messages) + `User Query` → `ChatPromptTemplate` → **Chat LLM (configurable provider: LM Studio / OpenRouter / NVIDIA)** → `StrOutputParser`.
4. **Memory:** manual — `st.session_state["messages"]` rendered as text into `{history}`.
5. **Provider Selection (v4):** **Modal dialog** (`st.dialog`) — botão na sidebar abre dialog com: dropdown provedor (ícones), campo API key (password, salvo no localStorage via query_params), botão "Listar modelos", dropdown modelo + ID customizado, slider temperature, health check inline. **Sidebar reorganizada** com expanders colapsáveis: "📁 Gerenciar PDFs", "🔧 Status LM Studio (embeddings)", "⚠️ Ações perigosas".

## ⚠️ Critical Technical Decisions & Fixes (The "Hard-Won" Lessons)
- **SSL Bypass:** Due to Windows SSL certificate issues (`CERTIFICATE_VERIFY_FAILED`), the project uses `httpx.Client(verify=False)` for **local** connections (LM Studio). Remote providers (OpenRouter, NVIDIA) use `verify=True`. `ssl._create_default_https_context = ssl._create_unverified_context` only affects localhost.
- **Zero-Internet Embeddings:** custom `LMStudioEmbeddings` class POSTs directly to the LM Studio API, avoiding `tiktoken`/HuggingFace downloads.
- **Port Configuration:** LM Studio on port `1237` (`LM_STUDIO_BASE_URL = "http://localhost:1237/v1"`). A health check (`check_provider()` → `GET /v1/models`) gates indexing and chat per provider.
- **Models used:**
  - Chat (v2): `qwen2.5-7b-instruct` (default), `gemma-4-e2b` (also available).
  - Chat (v3): **configurable per provider** — LM Studio defaults to `qwen2.5-7b-instruct`, OpenRouter to `meta-llama/llama-3.1-8b-instruct:free`, NVIDIA to `meta/llama-3.1-8b-instruct`.
  - Embeddings (all versions): `text-embedding-nomic-embed-text-v1.5` — **fixed local**, never changed.
- **Streamlit must run via `streamlit run`:** running `py rag_app_v3.py` produces `missing ScriptRunContext` warnings and session state does not work.
- **Empty DB guard:** a failed ingestion (LM Studio off) can leave `./db_rag` existing but empty. On startup, a persisted DB with 0 vectors is discarded; on ingest, an empty vectorstore is recreated from scratch.
- **No duplicate indexing:** `db_rag_manifest.json` persists the list of already-indexed PDF names across sessions, AND `indexed_names_from_db()` reads source names from Chroma's own metadata as a safety net. Re-uploading the same file is skipped (`⏭️ Já indexado`). Duplicated vectors waste the `k` retrieval slots and degrade answer quality.
- **WinError 32 on delete (Windows):** ChromaDB's client holds open file handles, so `shutil.rmtree('./db_rag')` fails while any live reference (chain, local vars) points to the vectorstore. Fix: the "🗑️ Limpar tudo" button only sets a `_wipe` flag; the actual deletion happens via `delete_persist_dir()` at the **start of the next run**, when no references remain. If files are still locked, stop the app (Ctrl+C) and delete `./db_rag` manually.
- **Avoid deprecated LangChain 1.x APIs:** use `langchain-chroma` (not `langchain_community.vectorstores.Chroma`), no `ChatMessageHistory`/`RunnableWithMessageHistory`.
- **Session state access:** always use `st.session_state.get(...)` / `["key"]` assignment — direct attribute access raises `AttributeError` if the key was not initialized.
- **API Key Security (v3/v4):** v3: keys only in session_state. v4: **persisted in localStorage** (simulado via `st.query_params` + `session_state`) — sobrevivem a reloads/fechamento do navegador, nunca gravados em disco no servidor. Enviadas apenas ao provedor selecionado via HTTPS.
- **Embeddings NOT configurable (v3/v4):** The vector DB `./db_rag` was built with local Nomic embeddings. Changing the embeddings provider would break dimensional compatibility. Only the chat model is configurable.
- **localStorage para API Keys (v4):** Streamlit não tem localStorage nativo. Implementação via `st.query_params` (URL) + `session_state` como fallback — chaves persistem na URL do navegador. Para localStorage real, usar custom component (`streamlit-localstorage`).
- **UI/UX v4 — Modal dialog (`st.dialog`):** Configuração de provedor movida para dialog modal (largura "large"), não polui a sidebar. Botão único na sidebar abre o dialog. Sidebar limpa com **expanders colapsáveis**: "📁 Gerenciar PDFs", "🔧 Status LM Studio (embeddings)", "⚠️ Ações perigosas".

## 📂 Project Structure
- `rag_app.py`: v1 — CLI script (legacy).
- `rag_app_v2.py`: v2 — Streamlit web app. Run: `streamlit run rag_app_v2.py`.
- `rag_app_v3.py`: v3 — Streamlit web app (multi-provider chat, sidebar config). Run: `streamlit run rag_app_v3.py`.
- `rag_app_v4.py`: v4 — Streamlit web app (current, modal dialog + localStorage + expanders). Run: `streamlit run rag_app_v4.py`.
- `documento.pdf`: Target document for analysis.
- `./db_rag/`: Persisted vector database (ChromaDB).
- `db_rag_manifest.json`: Persistent list of indexed PDF filenames (anti-duplication).
- `requirements.txt`: Dependencies (includes `streamlit`, `langchain-chroma`, `langchain-text-splitters`).
- `PROJECT_CONTEXT.md`: This file — keep updated after every relevant change.
- `memory/`: Local copy of session memory (regla de documentação, etc.).

## 🎯 Current State & Goals
- **Status:** v4 fully operational (End-to-End): Streamlit UI ✅, conversation memory ✅, multi-PDF with incremental merge ✅, anti-duplication manifest ✅, MMR retrieval ✅, configurable `k` slider (default 3) ✅, **multi-provider chat selection (LM Studio / OpenRouter / NVIDIA)** with **modal dialog config**, **API keys in localStorage** (query_params fallback), **sidebar organizada com expanders** ✅, health checks per provider ✅, debug expander showing retrieved chunks ✅.
- **Known behavior:** prompt instructs prose answers (avoids bullet lists unless requested). Embeddings fixed to local LM Studio (Nomic). API keys persist across browser sessions via URL query_params.
- **Pending Improvements:**
  - Larger `chunk_size` (requires reindex) for richer chunks.
  - Optional score threshold / re-ranking for retrieval quality.
  - Persist chat history across sessions (currently per-session only).
  - Streaming response output (currently blocks until full response).
  - True localStorage via custom component (`streamlit-localstorage`) instead of query_params fallback.
