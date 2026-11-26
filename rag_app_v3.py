import json
import os
import shutil
import ssl

import httpx
import streamlit as st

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
# 1. IMPLEMENTAÇÃO MANUAL DE EMBEDDINGS (LOCAL — LM STUDIO)
# ==============================================================================
# Embeddings NÃO são configuráveis: o banco ./db_rag já foi indexado com
# text-embedding-nomic-embed-text-v1.5 do LM Studio. Trocar provedor de
# embeddings quebraria a compatibilidade de dimensões. Só o modelo de CHAT
# é configurável na v3.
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
# 2. CONFIGURAÇÕES GLOBAIS & PROVEDORES
# ==============================================================================
LM_STUDIO_BASE_URL = "http://localhost:1237/v1"
PERSIST_DIR = "./db_rag"
MANIFEST_PATH = "./db_rag_manifest.json"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"

# Provedores de chat (todos OpenAI-compatíveis)
PROVIDERS = {
    "LM Studio (local)": {
        "base_url": LM_STUDIO_BASE_URL,
        "needs_key": False,
        "default_key": "lm-studio",
        "default_model": "qwen2.5-7b-instruct",
        "verify_ssl": False,  # localhost HTTP
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "needs_key": True,
        "default_key": "",
        "default_model": "meta-llama/llama-3.1-8b-instruct:free",
        "verify_ssl": True,
    },
    "NVIDIA NIM": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "needs_key": True,
        "default_key": "",
        "default_model": "meta/llama-3.1-8b-instruct",
        "verify_ssl": True,
    },
}

# SSL bypass global (problemas de certificado no Windows) — só afeta localhost
ssl._create_default_https_context = ssl._create_unverified_context


# ==============================================================================
# 3. SESSION STATE (Streamlit)
# ==============================================================================
def init_session_state():
    """Inicializa as chaves do session_state uma única vez."""
    defaults = {
        "messages": [],
        "chat_history_text": "",
        "vectorstore": None,
        "processed_files": set(),
        "_wipe": False,
        # Configuração de modelo de chat (v3)
        "chat_provider": "LM Studio (local)",
        "chat_api_key": "",
        "chat_model": PROVIDERS["LM Studio (local)"]["default_model"],
        "chat_temperature": 0.1,
        "model_list": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def update_history_text():
    """Converte st.session_state.messages em texto para injetar no prompt."""
    messages = st.session_state.get("messages", [])
    lines = []
    for msg in messages[-10:]:
        role = "Usuário" if msg["role"] == "human" else "Assistente"
        lines.append(f"{role}: {msg['content']}")
    st.session_state["chat_history_text"] = "\n".join(lines) if lines else "(sem histórico)"


# ==============================================================================
# 4. HELPERS DE PROVEDOR (listar modelos, health check, construir LLM)
# ==============================================================================
def fetch_model_list(base_url: str, api_key: str, verify: bool) -> list[str]:
    """Busca /v1/models do provedor e retorna lista de IDs."""
    headers = {}
    if api_key and not base_url.startswith("http://localhost"):
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = httpx.get(f"{base_url}/models", headers=headers, timeout=10.0, verify=verify)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return [m.get("id", "") for m in data if m.get("id")]
    except Exception:
        return []


def check_provider(base_url: str, api_key: str, verify: bool, label: str) -> tuple[bool, str]:
    """Health check genérico: tenta listar modelos."""
    headers = {}
    if api_key and not base_url.startswith("http://localhost"):
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = httpx.get(f"{base_url}/models", headers=headers, timeout=5.0, verify=verify)
        resp.raise_for_status()
        return True, f"✅ {label} no ar em {base_url}"
    except Exception as e:
        return False, (
            f"❌ {label} NÃO está acessível ({e}). "
            f"Verifique a URL e a API key."
        )


def build_llm(provider_key: str, api_key: str, model: str, temperature: float) -> ChatOpenAI:
    """Constrói o ChatOpenAI apontando para o provedor escolhido."""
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
# 5. INDEXAÇÃO DE DOCUMENTOS (Multi-PDF + merge incremental)
# ==============================================================================
def vectorstore_count(vectorstore) -> int:
    """Retorna quantos vetores existem na collection (0 se vazio/erro)."""
    try:
        return int(vectorstore._collection.count())
    except Exception:
        return 0


def delete_persist_dir() -> bool:
    """Apaga ./db_rag com segurança no Windows (WinError 32)."""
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
    """Nomes dos arquivos já indexados lidos do metadata do Chroma (rede de segurança)."""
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
# 6. CHAIN RAG COM MEMÓRIA (manual — sem APIs depreciadas)
# ==============================================================================
@st.cache_resource
def get_embeddings() -> LMStudioEmbeddings:
    """Embeddings SEMPRE locais (LM Studio) — NÃO mudam com o provedor de chat."""
    return LMStudioEmbeddings(base_url=LM_STUDIO_BASE_URL, model_name=EMBEDDING_MODEL)


def create_rag_chain(vectorstore: Chroma, llm: ChatOpenAI):
    """Chain RAG: retriever + prompt com histórico injetado como texto."""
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
# 7. UI — SIDEBAR (upload de PDFs + configuração de modelo de chat)
# ==============================================================================
def render_sidebar(embeddings: LMStudioEmbeddings):
    with st.sidebar:
        # --- Seção: Modelo de chat (v3) ---
        st.header("🤖 Modelo de chat")

        provider = st.selectbox(
            "Provedor",
            list(PROVIDERS.keys()),
            index=list(PROVIDERS.keys()).index(st.session_state.get("chat_provider", "LM Studio (local)")),
            help="Todos são compatíveis com API OpenAI. Embeddings continuam locais (LM Studio)."
        )
        st.session_state["chat_provider"] = provider

        cfg = PROVIDERS[provider]
        key_placeholder = "🔐 API key (não salva em disco)"
        api_key = st.text_input(
            "API Key",
            type="password",
            value=st.session_state.get("chat_api_key", ""),
            placeholder=key_placeholder,
            disabled=not cfg["needs_key"],
            help="Fica apenas na sessão atual. Para OpenRouter e NVIDIA, obtenha a key no site do provedor."
        )
        st.session_state["chat_api_key"] = api_key

        # Botão listar modelos
        if st.button("🔄 Listar modelos", use_container_width=True):
            with st.spinner("Buscando modelos..."):
                models = fetch_model_list(cfg["base_url"], api_key, cfg["verify_ssl"])
                if models:
                    st.session_state["model_list"] = models
                    st.success(f"✅ {len(models)} modelos encontrados")
                else:
                    st.warning("⚠️ Nenhum modelo retornado (verifique API key / conexão)")

        # Seleção de modelo
        available = st.session_state.get("model_list", []) or [cfg["default_model"]]
        default_idx = 0
        if st.session_state.get("chat_model") in available:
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
            value=st.session_state.get("chat_temperature", 0.1),
        )
        st.session_state["chat_temperature"] = temperature

        # Health check do provedor de chat
        ok_chat, msg_chat = check_provider(cfg["base_url"], api_key, cfg["verify_ssl"], provider)
        if ok_chat:
            st.success(msg_chat)
        else:
            st.error(msg_chat)

        st.divider()

        # --- Seção: Documentos (inalterado) ---
        st.header("📄 Documentos")

        uploaded_files = st.file_uploader(
            "Carregar PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )

        # Health check do LM Studio (embeddings) — necessário para indexar
        ok_emb, msg_emb = check_provider(
            LM_STUDIO_BASE_URL, "lm-studio", False, "LM Studio (embeddings)"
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
            help="Quantos trechos do PDF são enviados ao modelo."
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
                st.info(f"⏭️ Já indexado(s), ignorado(s): {', '.join(skipped)}")

            if new_paths:
                if not ok_emb:
                    st.error("🚫 Indexação bloqueada: inicie o servidor do LM Studio (embeddings) primeiro.")
                else:
                    with st.spinner("📦 Indexando no LM Studio + ChromaDB..."):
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
            st.subheader("📚 Indexados")
            for name in sorted(processed):
                st.caption(f"• {name}")

        st.divider()
        if st.button("🗑️ Limpar tudo", type="secondary", use_container_width=True):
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
# 8. UI — CHAT
# ==============================================================================
def render_chat():
    st.title("💬 RAG Local + Cloud — Multi-provider")
    st.caption("Chat configurável (LM Studio / OpenRouter / NVIDIA) • Embeddings locais • Memória • Multi-PDF")

    vectorstore = st.session_state.get("vectorstore")
    if vectorstore is None:
        st.info("👈 Carregue um ou mais PDFs na barra lateral para começar.")
    else:
        # Constrói o LLM com a configuração atual da sidebar
        llm = build_llm(
            st.session_state["chat_provider"],
            st.session_state["chat_api_key"],
            st.session_state["chat_model"],
            st.session_state["chat_temperature"],
        )
        chain = create_rag_chain(vectorstore, llm)

    # Renderiza histórico
    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if vectorstore is None:
        return

    if prompt := st.chat_input("Faça sua pergunta sobre os documentos..."):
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
                            st.caption(f"{len(docs)} chunk(s) recuperado(s) de {vectorstore_count(vectorstore)} no banco")
                            for i, d in enumerate(docs):
                                src = d.metadata.get("source", "?")
                                page = d.metadata.get("page", "?")
                                st.markdown(f"**Chunk {i+1}** — `{os.path.basename(str(src))}` p.{page}")
                                st.caption(d.page_content[:600])
                    except Exception as e:
                        st.error(f"❌ Erro: {e}")


# ==============================================================================
# 9. MAIN
# ==============================================================================
def main():
    st.set_page_config(page_title="RAG Multi-provider", page_icon="💬", layout="wide")
    init_session_state()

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
            print("⚠️ ./db_rag continua travado — feche o app (Ctrl+C) e apague a pasta manualmente.")
        else:
            print("🗑️ ./db_rag apagado com sucesso.")

    embeddings = get_embeddings()

    # Carrega vectorstore persistido, se existir — mas só se tiver vetores
    if st.session_state.get("vectorstore") is None and os.path.exists(PERSIST_DIR):
        try:
            vs = Chroma(
                persist_directory=PERSIST_DIR,
                embedding_function=embeddings,
            )
            if vectorstore_count(vs) > 0:
                st.session_state["vectorstore"] = vs
                st.session_state["processed_files"] = load_manifest() | indexed_names_from_db(vs)
                print(f"🔄 Vectorstore carregado de ./db_rag ({vectorstore_count(vs)} vetores)")
            else:
                print("⚠️ ./db_rag existe mas está vazio — será recriado no próximo upload.")
                st.session_state["vectorstore"] = vs
                delete_persist_dir()
                if os.path.exists(MANIFEST_PATH):
                    os.remove(MANIFEST_PATH)
        except Exception as e:
            print(f"⚠️ Não foi possível carregar ./db_rag: {e}")
            st.session_state["vectorstore"] = None
            if os.path.exists(PERSIST_DIR):
                shutil.rmtree(PERSIST_DIR, ignore_errors=True)
            if os.path.exists(MANIFEST_PATH):
                os.remove(MANIFEST_PATH)

    render_sidebar(embeddings)
    render_chat()


if __name__ == "__main__":
    main()