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
# 1. IMPLEMENTAÇÃO MANUAL DE EMBEDDINGS (SEM DOWNLOADS EXTERNOS)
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
# 2. CONFIGURAÇÕES GLOBAIS
# ==============================================================================
LM_STUDIO_BASE_URL = "http://localhost:1237/v1"
PERSIST_DIR = "./db_rag"
MANIFEST_PATH = "./db_rag_manifest.json"  # lembrete persistente de PDFs já indexados
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3
CHAT_MODEL = "gemma-4-e2b" #"qwen2.5-7b-instruct"
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"

# SSL bypass global (problemas de certificado no Windows)
ssl._create_default_https_context = ssl._create_unverified_context


# ==============================================================================
# 3. SESSION STATE (Streamlit)
# ==============================================================================
def init_session_state():
    """Inicializa as chaves do session_state uma única vez."""
    defaults = {
        "messages": [],            # histórico visual: [{"role": "human"|"ai", "content": str}]
        "chat_history_text": "",   # histórico formatado em texto para o prompt
        "vectorstore": None,
        "processed_files": set(),
        "_wipe": False,            # flag: apagar ./db_rag no início da PRÓXIMA execução
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def update_history_text():
    """Converte st.session_state.messages em texto para injetar no prompt."""
    messages = st.session_state.get("messages", [])
    lines = []
    for msg in messages[-10:]:  # últimas 10 mensagens (limita tokens)
        role = "Usuário" if msg["role"] == "human" else "Assistente"
        lines.append(f"{role}: {msg['content']}")
    st.session_state["chat_history_text"] = "\n".join(lines) if lines else "(sem histórico)"


# ==============================================================================
# 4. HEALTH CHECK DO LM STUDIO
# ==============================================================================
def check_lm_studio() -> tuple[bool, str]:
    """Verifica se o servidor do LM Studio responde em LM_STUDIO_BASE_URL.

    Returns (ok, mensagem). ok=True quando /v1/models responde com os modelos.
    """
    try:
        resp = httpx.get(f"{LM_STUDIO_BASE_URL}/models", timeout=5.0, verify=False)
        resp.raise_for_status()
        return True, f"✅ LM Studio no ar em {LM_STUDIO_BASE_URL}"
    except Exception as e:
        return False, (
            f"❌ LM Studio NÃO está acessível em {LM_STUDIO_BASE_URL} ({e}).\n"
            "Verifique: (1) LM Studio aberto, (2) aba 'Local Server' → botão **Start Server**, "
            "(3) porta 1237, (4) modelo de embeddings carregado."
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
    """Apaga ./db_rag com segurança no Windows.

    O client do ChromaDB mantém os arquivos abertos (WinError 32), então
    liberamos a referência do client e forçamos o GC antes de apagar.
    Retorna True se o diretório foi removido.
    """
    import gc

    vs = st.session_state.get("vectorstore")
    if vs is not None:
        try:
            vs._client = None  # solta o PersistentClient do Chroma
        except Exception:
            pass
        st.session_state["vectorstore"] = None
        gc.collect()

    if not os.path.exists(PERSIST_DIR):
        return True

    def _onexc(func, path, exc):
        # Tenta liberar permissão e apagar de novo; se ainda estiver travado, ignora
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
    """Lê o manifesto persistente de PDFs já indexados."""
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def indexed_names_from_db(vectorstore) -> set:
    """Extrai os nomes dos arquivos já indexados diretamente do metadata do Chroma.

    Serve de rede de segurança caso o manifesto seja perdido: evita reindexar
    PDFs que já estão no banco (duplicação de vetores).
    """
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
    """Grava o manifesto persistente de PDFs já indexados."""
    try:
        with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump(sorted(files), f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"⚠️ Não foi possível gravar {MANIFEST_PATH}: {e}")


def ingest_documents(file_paths: list[str], embeddings: LMStudioEmbeddings) -> Chroma:
    """Carrega múltiplos PDFs, fragmenta e adiciona ao ChromaDB persistido.

    Se o vectorstore existente estiver vazio (ex.: indexação anterior falhou
    com o LM Studio desligado), ele é recriado do zero e o manifesto é refeito.
    """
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
        # Banco vazio ou inexistente: recria do zero (comportamento da v1)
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
# 5. CHAIN RAG COM MEMÓRIA (manual — sem APIs depreciadas)
# ==============================================================================
@st.cache_resource
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        openai_api_key="lm-studio",
        openai_api_base=LM_STUDIO_BASE_URL,
        model=CHAT_MODEL,
        http_client=httpx.Client(verify=False),
        temperature=0.1,
    )


@st.cache_resource
def get_embeddings() -> LMStudioEmbeddings:
    return LMStudioEmbeddings(base_url=LM_STUDIO_BASE_URL, model_name=EMBEDDING_MODEL)


def create_rag_chain(vectorstore: Chroma):
    """Chain RAG: retriever + prompt com histórico injetado como texto."""
    k = st.session_state.get("top_k", TOP_K)
    # MMR: busca k chunks diversos entre fetch_k candidatos (reduz redundância/duplicados)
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
        | get_llm()
        | StrOutputParser()
    )


# ==============================================================================
# 6. UI — SIDEBAR (upload de PDFs)
# ==============================================================================
def render_sidebar(embeddings: LMStudioEmbeddings):
    with st.sidebar:
        st.header("📄 Documentos")

        uploaded_files = st.file_uploader(
            "Carregar PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )

        # Health check do LM Studio (mostra status sempre na sidebar)
        ok, status_msg = check_lm_studio()
        if ok:
            st.success(status_msg)
        else:
            st.error(status_msg)

        # Mostra quantos vetores existem no banco carregado
        vs = st.session_state.get("vectorstore")
        if vs is not None:
            st.caption(f"📊 Vetores no banco: **{vectorstore_count(vs)}**")

        # Slider: quantos chunks entram no contexto (k do retriever)
        st.session_state["top_k"] = st.slider(
            "🔍 Chunks no contexto (k)",
            min_value=1,
            max_value=10,
            value=st.session_state.get("top_k", TOP_K),
            help="Quantos trechos do PDF são enviados ao modelo. Valores maiores = mais contexto, porém prompt mais longo.",
        )

        processed = st.session_state.setdefault("processed_files", set())

        if uploaded_files:
            new_paths = []
            skipped = []
            for uf in uploaded_files:
                if uf.name in processed:
                    skipped.append(uf.name)  # já indexado (manifesto persistente)
                else:
                    tmp = os.path.join(".", f"_tmp_{uf.name}")
                    with open(tmp, "wb") as f:
                        f.write(uf.getbuffer())
                    new_paths.append(tmp)

            if skipped:
                st.info(f"⏭️ Já indexado(s), ignorado(s): {', '.join(skipped)}")

            if new_paths:
                if not ok:
                    st.error("🚫 Indexação bloqueada: inicie o servidor do LM Studio primeiro.")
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
            # Apaga na PRÓXIMA execução: aqui o vectorstore ainda tem referências
            # vivas (chain, variáveis locais) e o Windows trava os arquivos (WinError 32)
            st.session_state["_wipe"] = True
            if os.path.exists(MANIFEST_PATH):
                os.remove(MANIFEST_PATH)
            st.rerun()

        st.divider()
        st.caption(f"🔗 LM Studio: `{LM_STUDIO_BASE_URL}`")
        st.caption(f"🤖 Chat: `{CHAT_MODEL}`")
        st.caption(f"🔢 Embeddings: `{EMBEDDING_MODEL}`")


# ==============================================================================
# 7. UI — CHAT
# ==============================================================================
def render_chat():
    st.title("💬 RAG Local — LM Studio + ChromaDB")
    st.caption("100% local • Multi-PDF • Com memória de conversa")

    vectorstore = st.session_state.get("vectorstore")
    if vectorstore is None:
        st.info("👈 Carregue um ou mais PDFs na barra lateral para começar.")
    else:
        chain = create_rag_chain(vectorstore)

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
            ok, status_msg = check_lm_studio()
            if not ok:
                st.error(status_msg)
            else:
                with st.spinner("🤖 Pensando no LM Studio..."):
                    try:
                        update_history_text()  # atualiza antes de invocar (sem a msg atual)
                        response = chain.invoke(prompt)
                        st.markdown(response)
                        st.session_state["messages"].append({"role": "ai", "content": response})
                        update_history_text()

                        # Debug: mostra o que o retriever trouxe para o modelo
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
# 8. MAIN
# ==============================================================================
def main():
    st.set_page_config(page_title="RAG Local", page_icon="💬", layout="wide")
    init_session_state()

    # Wipe adiado: executa no início desta run, quando nenhuma referência
    # viva aponta para o vectorstore antigo — assim o Windows libera os arquivos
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
                # Anti-duplicação: manifesto + nomes lidos do próprio metadata do Chroma
                st.session_state["processed_files"] = load_manifest() | indexed_names_from_db(vs)
                print(f"🔄 Vectorstore carregado de ./db_rag ({vectorstore_count(vs)} vetores)")
            else:
                # Banco existe mas está vazio (indexação anterior falhou): descarta
                print("⚠️ ./db_rag existe mas está vazio — será recriado no próximo upload.")
                st.session_state["vectorstore"] = vs  # só para o delete_persist_dir liberar o client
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
