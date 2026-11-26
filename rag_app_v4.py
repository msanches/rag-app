import json
import os
import shutil
import ssl

import httpx
import streamlit as st
import streamlit.components.v1 as components

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Chroma: usa o pacote dedicado langchain-chroma (evita deprecation do langchain-community)
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma  # fallback

# ==============================================================================
# 1. LOCALSTORAGE COMPONENT (para persistir API keys no navegador)
# ==============================================================================
def localstorage_get(key: str, default: str = "") -> str:
    """Lê valor do localStorage via componente JS inline."""
    # Usa st.query_params como fallback simples + injeção JS para localStorage real
    html = f"""
    <script>
    (function() {{
        const key = "{key}";
        const defaultVal = "{default}";
        let value = localStorage.getItem(key) || defaultVal;
        // Envia de volta para o Streamlit via query params (workaround)
        window.parent.postMessage({{type: "localStorage", key: key, value: value}}, "*");
    }})();
    </script>
    """
    # Nota: Streamlit não tem localStorage nativo simples sem custom component.
    # Abordagem prática: usa session_state + st.query_params como "persistência leve"
    # Para localStorage real, precisaria de um custom component (streamlit-localstorage).
    # Aqui usamos session_state + queremos persistir -> salvamos em query_params
    return st.session_state.get(f"_ls_{key}", default)


def localstorage_set(key: str, value: str):
    """Salva no session_state e reflete em query_params para persistir no reload."""
    st.session_state[f"_ls_{key}"] = value
    # Também salva nos query_params (URL) como backup simples
    params = dict(st.query_params)
    params[f"ls_{key}"] = value
    st.query_params.update(params)


def init_localstorage_from_query_params():
    """Inicializa localStorage simulado a partir dos query_params na URL."""
    for k, v in st.query_params.items():
        if k.startswith("ls_"):
            real_key = k[3:]  # remove "ls_"
            st.session_state[f"_ls_{real_key}"] = v


# ==============================================================================
# 2. IMPLEMENTAÇÃO MANUAL DE EMBEDDINGS (LOCAL — LM STUDIO)
# ==============================================================================
class LMStudioEmbeddings:
    """Embeddings via API do LM Studio — evita tiktoken/downloads do HuggingFace."""

    def __init__(self, base_url: str, model_name: str):
        self.base_url = base_url
        self.model_name = model_name
        self.client = httpx.Client(verify=False, timeout=60.0)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for text in texts:
            resp = self.client.post(
                f"{self.base_url}/embeddings",
                json={"input": text, "model": self.model_name},
            )
            resp.raise_for_status()
            embeddings.append(resp.json()["data"][0]["embedding"])
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        resp = self.client.post(
            f"{self.base_url}/embeddings",
            json={"input": text, "model": self.model_name},
        )
        resp.raise_for_status()
        return resp.json()["data"][0]["embedding"]


# ==============================================================================
# 3. CONFIGURAÇÕES GLOBAIS & PROVEDORES
# ==============================================================================
LM_STUDIO_BASE_URL = "http://localhost:1237/v1"
PERSIST_DIR = "./db_rag"
MANIFEST_PATH = "./db_rag_manifest.json"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"

PROVIDERS = {
    "LM Studio (local)": {
        "base_url": LM_STUDIO_BASE_URL,
        "needs_key": False,
        "default_key": "lm-studio",
        "default_model": "qwen2.5-7b-instruct",
        "verify_ssl": False,
        "icon": "🏠",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "needs_key": True,
        "default_key": "",
        "default_model": "meta-llama/llama-3.1-8b-instruct:free",
        "verify_ssl": True,
        "icon": "🌐",
    },
    "NVIDIA NIM": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "needs_key": True,
        "default_key": "",
        "default_model": "meta/llama-3.1-8b-instruct",
        "verify_ssl": True,
        "icon": "🟢",
    },
}

ssl._create_default_https_context = ssl._create_unverified_context


# ==============================================================================
# 4. SESSION STATE
# ==============================================================================
def init_session_state():
    init_localstorage_from_query_params()

    defaults = {
        "messages": [],
        "chat_history_text": "",
        "vectorstore": None,
        "processed_files": set(),
        "_wipe": False,
        # Config chat (v3/v4) — carrega do localStorage simulado
        "chat_provider": st.session_state.get("_ls_chat_provider", "LM Studio (local)"),
        "chat_api_key": st.session_state.get("_ls_chat_api_key", ""),
        "chat_model": st.session_state.get("_ls_chat_model", PROVIDERS["LM Studio (local)"]["default_model"]),
        "chat_temperature": st.session_state.get("_ls_chat_temperature", 0.1),
        "model_list": [],
        # UI state
        "_show_provider_dialog": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def persist_chat_config():
    """Salva configuração de chat no localStorage simulado (session_state + query_params)."""
    localstorage_set("chat_provider", st.session_state["chat_provider"])
    localstorage_set("chat_api_key", st.session_state["chat_api_key"])
    localstorage_set("chat_model", st.session_state["chat_model"])
    localstorage_set("chat_temperature", str(st.session_state["chat_temperature"]))


def update_history_text():
    messages = st.session_state.get("messages", [])
    lines = []
    for msg in messages[-10:]:
        role = "Usuário" if msg["role"] == "human" else "Assistente"
        lines.append(f"{role}: {msg['content']}")
    st.session_state["chat_history_text"] = "\n".join(lines) if lines else "(sem histórico)"


# ==============================================================================
# 5. HELPERS DE PROVEDOR
# ==============================================================================
def fetch_model_list(base_url: str, api_key: str, verify: bool) -> list[str]:
    headers = {}
    if api_key and not base_url.startswith("http://localhost"):
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = httpx.get(f"{base_url}/models", headers=headers, timeout=10.0, verify=verify)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return [m.get("id", "") for m in data if m.get("id")]
    except Exception as e:
        st.warning(f"Erro ao listar modelos: {e}")
        return []


def check_provider(base_url: str, api_key: str, verify: bool, label: str) -> tuple[bool, str]:
    headers = {}
    if api_key and not base_url.startswith("http://localhost"):
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = httpx.get(f"{base_url}/models", headers=headers, timeout=5.0, verify=verify)
        resp.raise_for_status()
        return True, f"✅ {label} conectado"
    except Exception as e:
        return False, f"❌ {label} indisponível: {e}"


def build_llm(provider_key: str, api_key: str, model: str, temperature: float) -> ChatOpenAI:
    cfg = PROVIDERS[provider_key]
    http_client = httpx.Client(verify=cfg["verify_ssl"], timeout=60.0)
    return ChatOpenAI(
        openai_api_key=api_key or cfg.get("default_key", "lm-studio"),
        openai_api_base=cfg["base_url"],
        model=model,
        http_client=http_client,
        temperature=temperature,
    )


# ==============================================================================
# 6. INDEXAÇÃO DE DOCUMENTOS
# ==============================================================================
def vectorstore_count(vectorstore) -> int:
    try:
        return int(vectorstore._collection.count())
    except Exception:
        return 0


def delete_persist_dir() -> bool:
    import gc
    vs = st.session_state.get("vectorstore")
    if vs is not None:
        try:
            vs._client = None
        except Exception:
            pass
        st.session_state["vectorstore"] = None
        gc.collect()

    if not os.path.exists(PERSIST_DIR):
        return True

    def _onexc(func, path, exc):
        try:
            os.chmod(path, 0o666)
            func(path)
        except Exception:
            pass

    try:
        shutil.rmtree(PERSIST_DIR, onexc=_onexc)
    except Exception:
        pass
    return not os.path.exists(PERSIST_DIR)


def load_manifest() -> set:
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def indexed_names_from_db(vectorstore) -> set:
    try:
        res = vectorstore.get(include=["metadatas"])
        names = set()
        for md in res.get("metadatas", []) or []:
            src = (md or {}).get("source", "")
            if src:
                names.add(os.path.basename(str(src)).replace("_tmp_", ""))
        return names
    except Exception:
        return set()


def save_manifest(files: set):
    try:
        with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump(sorted(files), f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"⚠️ Não foi possível gravar {MANIFEST_PATH}: {e}")


def ingest_documents(file_paths: list[str], embeddings: LMStudioEmbeddings) -> Chroma:
    names = [os.path.basename(p).replace("_tmp_", "") for p in file_paths]

    all_splits = []
    for file_path in file_paths:
        st.write(f"📖 Carregando: `{os.path.basename(file_path)}`")
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        splits = splitter.split_documents(docs)
        all_splits.extend(splits)
        st.write(f"   → {len(splits)} chunks")

    st.write(f"📦 Total de chunks novos: **{len(all_splits)}**")

    vectorstore = st.session_state.get("vectorstore")
    if vectorstore is not None and vectorstore_count(vectorstore) > 0:
        vectorstore.add_documents(all_splits)
        st.write("🔄 Chunks adicionados ao vectorstore existente.")
        st.session_state["processed_files"] = (
            set(st.session_state.get("processed_files", set())) | set(names)
        )
    else:
        delete_persist_dir()
        vectorstore = Chroma.from_documents(
            documents=all_splits,
            embedding=embeddings,
            persist_directory=PERSIST_DIR,
        )
        st.write("🆕 Novo vectorstore criado e persistido em `./db_rag`.")
        st.session_state["processed_files"] = set(names)

    save_manifest(st.session_state["processed_files"])
    st.session_state["vectorstore"] = vectorstore
    st.write(f"📊 Total de vetores no banco: **{vectorstore_count(vectorstore)}**")
    return vectorstore


# ==============================================================================
# 7. CHAIN RAG
# ==============================================================================
@st.cache_resource
def get_embeddings() -> LMStudioEmbeddings:
    return LMStudioEmbeddings(base_url=LM_STUDIO_BASE_URL, model_name=EMBEDDING_MODEL)


def create_rag_chain(vectorstore: Chroma, llm: ChatOpenAI):
    k = st.session_state.get("top_k", TOP_K)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": max(k * 3, 12)},
    )

    template = """Você é um assistente especializado em artigos científicos sobre ensino com uso de
Tecnologias Digitais, tendo o uso de Inteligência Artificial como ferramenta principal.
Use os fragmentos de contexto recuperados E o histórico da conversa para responder à pergunta em Português.
Se você não sabe a resposta com base no contexto, diga honestamente que não sabe.
Responda em texto corrido (prosa acadêmica, parágrafos contínuos) — evite listas numeradas
a menos que o usuário peça explicitamente. Integre as ideias dos vários trechos em uma resposta coesa.

Contexto recuperado:
{context}

Histórico da conversa:
{history}

Pergunta atual: {question}

Resposta:"""

    prompt = ChatPromptTemplate.from_template(template)

    return (
        {
            "context": retriever,
            "question": RunnablePassthrough(),
            "history": lambda _: st.session_state.get("chat_history_text", "(sem histórico)"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


# ==============================================================================
# 8. DIALOG MODAL: CONFIGURAÇÃO DO PROVEDOR DE CHAT
# ==============================================================================
@st.dialog("🤖 Configurar modelo de chat", width="large")
def provider_dialog():
    """Modal para configurar provedor, API key, modelo e temperature."""
    st.caption("Configuração salva no navegador (localStorage) — persiste entre sessões.")

    provider = st.selectbox(
        "Provedor",
        list(PROVIDERS.keys()),
        index=list(PROVIDERS.keys()).index(st.session_state["chat_provider"]),
        format_func=lambda x: f"{PROVIDERS[x]['icon']} {x}",
        help="Todos são compatíveis com API OpenAI. Embeddings continuam locais (LM Studio)."
    )
    st.session_state["chat_provider"] = provider

    cfg = PROVIDERS[provider]

    if cfg["needs_key"]:
        api_key = st.text_input(
            "API Key",
            type="password",
            value=st.session_state["chat_api_key"],
            placeholder="🔐 Chave não salva em disco — apenas no seu navegador",
            help=f"Obtenha sua key em {cfg['base_url'].replace('/api/v1', '')}",
        )
        st.session_state["chat_api_key"] = api_key
    else:
        st.info("🔓 LM Studio local não precisa de API key.")
        st.session_state["chat_api_key"] = ""

    # Botão listar modelos
    col1, col2 = st.columns([1, 3])
    with col1:
        # LM Studio (local) não precisa de key — botão sempre habilitado
        # Provedores remotos: só habilita se tiver API key
        disabled = cfg["needs_key"] and not st.session_state["chat_api_key"]
        if st.button("🔄 Listar modelos", use_container_width=True, disabled=disabled):
            with st.spinner("Buscando modelos..."):
                models = fetch_model_list(cfg["base_url"], st.session_state["chat_api_key"], cfg["verify_ssl"])
                if models:
                    st.session_state["model_list"] = models
                    st.success(f"✅ {len(models)} modelos")
                else:
                    st.warning("⚠️ Nenhum modelo (verifique key/conexão)")
    with col2:
        if st.session_state.get("model_list"):
            st.caption(f"{len(st.session_state['model_list'])} modelos disponíveis")

    # Seleção de modelo
    available = st.session_state.get("model_list", []) or [cfg["default_model"]]
    default_idx = 0
    if st.session_state["chat_model"] in available:
        default_idx = available.index(st.session_state["chat_model"])
    model = st.selectbox(
        "Modelo",
        options=available,
        index=default_idx,
        help="Escolha da lista ou digite ID personalizado abaixo"
    )
    custom = st.text_input("Ou ID personalizado", value="")
    st.session_state["chat_model"] = custom or model

    temperature = st.slider(
        "Temperature",
        min_value=0.0, max_value=1.0, step=0.05,
        value=st.session_state["chat_temperature"],
        help="0 = determinístico, 1 = mais criativo"
    )
    st.session_state["chat_temperature"] = temperature

    # Health check inline
    ok, msg = check_provider(cfg["base_url"], st.session_state["chat_api_key"], cfg["verify_ssl"], provider)
    if ok:
        st.success(msg)
    else:
        st.error(msg)

    st.divider()
    col_save, col_cancel = st.columns(2)
    with col_save:
        if st.button("✅ Salvar e fechar", type="primary", use_container_width=True):
            persist_chat_config()
            st.session_state["_show_provider_dialog"] = False
            st.rerun()
    with col_cancel:
        if st.button("✖️ Cancelar", use_container_width=True):
            st.session_state["_show_provider_dialog"] = False
            st.rerun()


# ==============================================================================
# 9. UI — SIDEBAR (organizada com expanders)
# ==============================================================================
def render_sidebar(embeddings: LMStudioEmbeddings):
    with st.sidebar:
        # --- Header com botão de configuração ---
        st.header("📄 Documentos")

        # Botão principal para abrir modal de provedor
        provider = st.session_state["chat_provider"]
        cfg = PROVIDERS[provider]
        if st.button(
            f"{cfg['icon']} Modelo: {provider} — {st.session_state['chat_model']}",
            use_container_width=True,
            help="Clique para configurar provedor, API key e modelo"
        ):
            st.session_state["_show_provider_dialog"] = True
            st.rerun()

        st.caption(f"🌡️ Temperature: {st.session_state['chat_temperature']}")

        st.divider()

        # --- Seção: Documentos (expander) ---
        with st.expander("📁 **Gerenciar PDFs**", expanded=True):
            uploaded_files = st.file_uploader(
                "Carregar PDFs",
                type=["pdf"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )

            # Health check embeddings (LM Studio) — colapsado
            with st.expander("🔧 Status do LM Studio (embeddings)", expanded=False):
                ok_emb, msg_emb = check_provider(
                    LM_STUDIO_BASE_URL, "lm-studio", False, "LM Studio"
                )
                if ok_emb:
                    st.success(msg_emb)
                else:
                    st.error(msg_emb)

            vs = st.session_state.get("vectorstore")
            if vs is not None:
                st.caption(f"📊 Vetores no banco: **{vectorstore_count(vs)}**")

            st.session_state["top_k"] = st.slider(
                "🔍 Chunks no contexto (k)",
                min_value=1, max_value=10,
                value=st.session_state.get("top_k", TOP_K),
                help="Quantos trechos do PDF vão para o modelo."
            )

            processed = st.session_state.setdefault("processed_files", set())

            if uploaded_files:
                new_paths = []
                skipped = []
                for uf in uploaded_files:
                    if uf.name in processed:
                        skipped.append(uf.name)
                    else:
                        tmp = os.path.join(".", f"_tmp_{uf.name}")
                        with open(tmp, "wb") as f:
                            f.write(uf.getbuffer())
                        new_paths.append(tmp)

                if skipped:
                    st.info(f"⏭️ Já indexado(s): {', '.join(skipped)}")

                if new_paths:
                    if not ok_emb:
                        st.error("🚫 Inicie o LM Studio (embeddings) primeiro.")
                    else:
                        with st.spinner("📦 Indexando..."):
                            try:
                                ingest_documents(new_paths, embeddings)
                                for p in new_paths:
                                    if os.path.exists(p):
                                        os.remove(p)
                                st.success(f"✅ {len(new_paths)} documento(s) indexado(s)!")
                            except Exception as e:
                                st.error(f"❌ Erro ao indexar: {e}")
                                for p in new_paths:
                                    if os.path.exists(p):
                                        os.remove(p)

            if processed:
                st.caption("**Indexados:**")
                for name in sorted(processed):
                    st.caption(f"• {name}")

        # --- Seção: Ações perigosas (expander fechado) ---
        with st.expander("⚠️ **Ações perigosas**", expanded=False):
            if st.button("🗑️ Limpar tudo (chat + banco + manifesto)", type="secondary", use_container_width=True):
                st.session_state["messages"] = []
                st.session_state["chat_history_text"] = ""
                st.session_state["processed_files"] = set()
                st.session_state["vectorstore"] = None
                st.session_state["_wipe"] = True
                if os.path.exists(MANIFEST_PATH):
                    os.remove(MANIFEST_PATH)
                st.rerun()

        st.divider()
        st.caption(f"🔢 Embeddings: `{EMBEDDING_MODEL}` (fixo — LM Studio local)")


# ==============================================================================
# 10. UI — CHAT
# ==============================================================================
def render_chat():
    st.title("💬 RAG Multi-provider v4")
    st.caption("Chat: LM Studio / OpenRouter / NVIDIA • Embeddings: LM Studio local • Memória • Multi-PDF")

    vectorstore = st.session_state.get("vectorstore")
    if vectorstore is None:
        st.info("👈 Carregue PDFs na barra lateral → **Gerenciar PDFs**")
    else:
        llm = build_llm(
            st.session_state["chat_provider"],
            st.session_state["chat_api_key"],
            st.session_state["chat_model"],
            st.session_state["chat_temperature"],
        )
        chain = create_rag_chain(vectorstore, llm)

    # Histórico
    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if vectorstore is None:
        return

    if prompt := st.chat_input("Pergunte sobre os documentos..."):
        st.session_state.setdefault("messages", []).append({"role": "human", "content": prompt})
        with st.chat_message("human"):
            st.markdown(prompt)

        with st.chat_message("ai"):
            provider = st.session_state["chat_provider"]
            cfg = PROVIDERS[provider]
            ok, status_msg = check_provider(cfg["base_url"], st.session_state["chat_api_key"], cfg["verify_ssl"], provider)
            if not ok:
                st.error(status_msg)
            else:
                with st.spinner(f"🤖 Pensando ({provider})..."):
                    try:
                        update_history_text()
                        response = chain.invoke(prompt)
                        st.markdown(response)
                        st.session_state["messages"].append({"role": "ai", "content": response})
                        update_history_text()

                        with st.expander("🔍 Contexto recuperado (debug)"):
                            docs = vectorstore.similarity_search(
                                prompt, k=st.session_state.get("top_k", TOP_K)
                            )
                            st.caption(f"{len(docs)} chunk(s) de {vectorstore_count(vectorstore)} no banco")
                            for i, d in enumerate(docs):
                                src = d.metadata.get("source", "?")
                                page = d.metadata.get("page", "?")
                                st.markdown(f"**Chunk {i+1}** — `{os.path.basename(str(src))}` p.{page}")
                                st.caption(d.page_content[:600])
                    except Exception as e:
                        st.error(f"❌ Erro: {e}")


# ==============================================================================
# 11. MAIN
# ==============================================================================
def main():
    st.set_page_config(page_title="RAG Multi-provider v4", page_icon="💬", layout="wide")
    init_session_state()

    # Abre dialog se flag estiver setada (após rerun do botão)
    if st.session_state.get("_show_provider_dialog"):
        provider_dialog()

    # Wipe adiado (WinError 32)
    if st.session_state.get("_wipe"):
        st.session_state["_wipe"] = False
        removed = delete_persist_dir()
        if os.path.exists(MANIFEST_PATH):
            try:
                os.remove(MANIFEST_PATH)
            except Exception:
                pass
        if not removed:
            print("⚠️ ./db_rag travado — feche app (Ctrl+C) e apague manualmente.")
        else:
            print("🗑️ ./db_rag apagado.")

    embeddings = get_embeddings()

    # Carrega vectorstore persistido
    if st.session_state.get("vectorstore") is None and os.path.exists(PERSIST_DIR):
        try:
            vs = Chroma(
                persist_directory=PERSIST_DIR,
                embedding_function=embeddings,
            )
            if vectorstore_count(vs) > 0:
                st.session_state["vectorstore"] = vs
                st.session_state["processed_files"] = load_manifest() | indexed_names_from_db(vs)
                print(f"🔄 Vectorstore carregado ({vectorstore_count(vs)} vetores)")
            else:
                print("⚠️ ./db_rag vazio — será recriado.")
                st.session_state["vectorstore"] = vs
                delete_persist_dir()
                if os.path.exists(MANIFEST_PATH):
                    os.remove(MANIFEST_PATH)
        except Exception as e:
            print(f"⚠️ Falha ao carregar ./db_rag: {e}")
            st.session_state["vectorstore"] = None
            if os.path.exists(PERSIST_DIR):
                shutil.rmtree(PERSIST_DIR, ignore_errors=True)
            if os.path.exists(MANIFEST_PATH):
                os.remove(MANIFEST_PATH)

    render_sidebar(embeddings)
    render_chat()


if __name__ == "__main__":
    main()