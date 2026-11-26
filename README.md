# 📚 Local RAG with Python & LangChain — Multi-Provider Edition

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-green.svg)](https://langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4%2B-purple.svg)](https://www.trychroma.com/)
[![LM Studio](https://img.shields.io/badge/LM%20Studio-compatible-orange.svg)](https://lmstudio.ai/)

> **Privacidade total + flexibilidade de nuvem.** Converse com seus PDFs usando modelos locais (LM Studio) **ou** APIs de nuvem (OpenRouter, NVIDIA NIM) — embeddings sempre locais para compatibilidade do banco vetorial.

---

## 🎯 Visão Geral

Sistema **RAG (Retrieval-Augmented Generation)** 100% local-first para Windows. Permite "conversar" com documentos PDF usando LLM + Embeddings rodando no seu computador via **LM Studio**, com opção de trocar o modelo de **chat** para provedores de nuvem (OpenRouter, NVIDIA NIM) mantendo os **embeddings locais** (compatibilidade do ChromaDB).

| Versão | Interface | Memória | Multi-PDF | Provedores de Chat | Configuração |
|--------|-----------|---------|-----------|-------------------|--------------|
| **v1** (`rag_app.py`) | Terminal (CLI) | ❌ | ❌ | LM Studio only | Hardcoded |
| **v2** (`rag_app_v2.py`) | Streamlit | ✅ Manual | ✅ Merge | LM Studio only | Sidebar |
| **v3** (`rag_app_v3.py`) | Streamlit | ✅ Manual | ✅ Merge | **LM Studio / OpenRouter / NVIDIA** | Sidebar |
| **v4** (`rag_app_v4.py`) | Streamlit | ✅ Manual | ✅ Merge | **LM Studio / OpenRouter / NVIDIA** | **Modal dialog + localStorage** |

---

## 🏗️ Arquitetura

```
┌─────────────────────────────────────────────────────────────────┐
│                        INGESTÃO (v2–v4)                         │
│  PDF(s) → PyPDFLoader → RecursiveCharacterTextSplitter          │
│       → LMStudioEmbeddings (local) → ChromaDB (./db_rag)        │
│       └── Manifesto anti-duplicação (db_rag_manifest.json)      │
│       └── Wipe adiado (WinError 32 safe)                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        RECUPERAÇÃO (v2–v4)                      │
│  Query → LMStudioEmbeddings → ChromaDB MMR                      │
│       (k chunks diversos, fetch_k = 3×k)                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        GERAÇÃO (v1–v4)                          │
│  Contexto + Histórico (últimas 10 msgs) + Pergunta              │
│       → ChatPromptTemplate → LLM (configurável v3/v4)           │
│       → StrOutputParser → Resposta em prosa                     │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Início Rápido

### 1. Pré-requisitos

- **Python 3.10+**
- **LM Studio** instalado ([lmstudio.ai](https://lmstudio.ai/))
- Modelos no LM Studio (aba **Local Server**, porta `1237`):
  - **Chat:** `qwen2.5-7b-instruct` (ou `llama-3.1-8b-instruct`, `gemma-4-e2b`, etc.)
  - **Embeddings:** `text-embedding-nomic-embed-text-v1.5`

> ⚠️ Inicie o servidor no LM Studio antes de rodar a app.

### 2. Ambiente Virtual

```bash
# Clone o repo
git clone https://github.com/seu-usuario/rag-teste-claude.git
cd rag-teste-claude

# Crie e ative o venv
python -m venv .venv
.\.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS

# Instale dependências
pip install -r requirements.txt
```

### 3. Execute a versão desejada

```bash
# v1 — Terminal (legacy)
python rag_app.py

# v2 — Streamlit básico (memória + multi-PDF)
streamlit run rag_app_v2.py

# v3 — Streamlit + multi-provider (sidebar config)
streamlit run rag_app_v3.py

# v4 — Streamlit completo (modal + localStorage + expanders) ⭐ RECOMENDADA
streamlit run rag_app_v4.py
```

> **Importante:** Sempre use `streamlit run` — rodar `py rag_app_vX.py` não funciona (Streamlit precisa do próprio runner).

---

## 📦 requirements.txt

```text
langchain
langchain-community
langchain-openai
langchain-core
langchain-chroma
langchain-text-splitters
chromadb
pypdf
httpx
streamlit
```

---

## ⚙️ Configuração de Provedores (v3/v4)

| Provedor | Base URL | Precisa Key? | Modelo Default | SSL Verify |
|----------|----------|--------------|----------------|------------|
| **LM Studio (local)** | `http://localhost:1237/v1` | ❌ | `qwen2.5-7b-instruct` | `False` |
| **OpenRouter** | `https://openrouter.ai/api/v1` | ✅ | `meta-llama/llama-3.1-8b-instruct:free` | `True` |
| **NVIDIA NIM** | `https://integrate.api.nvidia.com/v1` | ✅ | `meta/llama-3.1-8b-instruct` | `True` |

### Na v4 (recomendada):

1. Abra `streamlit run rag_app_v4.py`
2. Na sidebar, clique no botão **`🏠 Modelo: LM Studio — qwen2.5-7b-instruct`**
3. No **modal dialog**:
   - Escolha o provedor (ícones: 🏠 🌐 🟢)
   - Se **OpenRouter/NVIDIA**: cole sua **API Key** (campo senha, salva no localStorage do navegador)
   - Clique **🔄 Listar modelos** → escolha no dropdown ou digite ID customizado
   - Ajuste **Temperature** (0.0–1.0)
   - Clique **✅ Salvar e fechar**
4. Pronto! A configuração persiste entre reloads/fechamento do navegador.

> 🔐 **Segurança:** API keys ficam **apenas no seu navegador** (via `localStorage` simulado com `query_params`). Nunca são gravadas em disco no servidor, nunca logadas.

---

## 📁 Estrutura do Projeto

```
rag-teste-claude/
├── rag_app.py              # v1 — CLI terminal (legacy)
├── rag_app_v2.py           # v2 — Streamlit básico
├── rag_app_v3.py           # v3 — Multi-provider (sidebar)
├── rag_app_v4.py           # v4 — Completo (modal + localStorage) ⭐
├── documento.pdf           # Exemplo de documento para testar
├── requirements.txt        # Dependências
├── PROJECT_CONTEXT.md      # Contexto técnico detalhado (para IA)
├── db_rag/                 # Banco vetorial ChromaDB (criado em runtime)
├── db_rag_manifest.json    # Manifesto anti-duplicação (criado em runtime)
├── memory/                 # Cópia local da memória de sessão
│   ├── MEMORY.md
│   └── project-context-always-update.md
└── README.md               # Este arquivo
```

---

## 🔧 Detalhes Técnicos & "Hard-Won Lessons"

### SSL Bypass (Windows)
Problemas de certificado (`CERTIFICATE_VERIFY_FAILED`) em conexões locais:
```python
httpx.Client(verify=False)  # só localhost
ssl._create_default_https_context = ssl._create_unverified_context
```
Provedores remotos (OpenRouter, NVIDIA) usam `verify=True`.

### Zero-Internet Embeddings
Classe custom `LMStudioEmbeddings` faz POST direto no `/v1/embeddings` do LM Studio — evita downloads de `tiktoken`/HuggingFace.

### Anti-Duplicação (v2+)
- **Manifesto persistente:** `db_rag_manifest.json` com nomes dos PDFs já indexados
- **Fallback no metadata do Chroma:** `indexed_names_from_db()` lê `source` dos metadados
- Re-upload do mesmo PDF → `⏭️ Já indexado` (não duplica vetores)

### WinError 32 (Windows) — Wipe Adiado (v2+)
ChromaDB mantém handles abertos nos arquivos do `./db_rag`. Tentar apagar na mesma execução falha.
**Solução:** botão "Limpar tudo" só seta flag `_wipe`; deleção real roda no **início da próxima execução** (`delete_persist_dir()`), quando não há referências vivas.

### Memória Manual (v2+)
Evita APIs depreciadas (`RunnableWithMessageHistory`, `ChatMessageHistory`):
```python
st.session_state["messages"] = [{"role": "human", "content": "..."}, ...]
# Histórico injetado no prompt como texto simples ({history})
```

### APIs Depreciadas Evitadas
| Depreciado | Substituição |
|------------|--------------|
| `langchain_community.vectorstores.Chroma` | `langchain_chroma.Chroma` |
| `ChatMessageHistory` / `RunnableWithMessageHistory` | Memória manual via `session_state` |

---

## 🐛 Troubleshooting

| Problema | Solução |
|----------|---------|
| **`WinError 10061` — conexão recusada** | LM Studio não está rodando. Abra → aba Local Server → **Start Server** (porta 1237). |
| **`missing ScriptRunContext` / session_state não funciona** | Rode com `streamlit run rag_app_v4.py`, **não** `py rag_app_v4.py`. |
| **Respostas superficiais / em tópicos** | Use modelo maior (7B/8B), aumente `k` (slider na sidebar), ou ajuste o prompt no código. |
| **Vetores duplicados (ex.: 154 → 385 → 693)** | Clique **🗑️ Limpar tudo** na sidebar → reindexe uma vez. O manifesto impede re-duplicação. |
| **Botão "Listar modelos" desabilitado no LM Studio** | Corrigido na v4 — LM Studio não precisa de key, botão sempre ativo. |
| **API Key não persiste** | v4 usa `localStorage` via `query_params` — verifique se o navegador permite (não modo privado/incógnito). |

---

## 📈 Log de Evolução

| Versão | Data | Principais Mudanças |
|--------|------|---------------------|
| **v1** | — | CLI terminal, re-indexa do zero a cada execução, hardcoded LM Studio |
| **v2** | — | Streamlit UI, memória manual, multi-PDF merge incremental, MMR retrieval, slider `k`, manifesto anti-duplicação, wipe adiado, health check LM Studio, debug expander |
| **v3** | — | **Multi-provider chat** (LM Studio / OpenRouter / NVIDIA), sidebar com dropdown + API key + listar modelos + temperature, embeddings fixos locais |
| **v4** | — | **Modal dialog** (`st.dialog`) para config de provedor, **localStorage** para API keys (query_params fallback), **sidebar reorganizada** com 3 expanders colapsáveis (Gerenciar PDFs, Status LM Studio, Ações perigosas), botão compacto mostra provedor/modelo atual |

---

## 🗺️ Roadmap / Próximos Passos

- [ ] **Streaming response** — saída token a token (não bloquear até resposta completa)
- [ ] **Persistência de histórico** — salvar/restaurar conversa entre sessões (arquivo JSON ou SQLite)
- [ ] **Chunk size configurável** — reindexação sob demanda com `CHUNK_SIZE` maior (ex.: 1500–2000)
- [ ] **Score threshold / Re-ranking** — filtro de similaridade + cross-encoder opcional
- [ ] **True localStorage** — custom component `streamlit-localstorage` em vez de `query_params`
- [ ] **Testes automatizados** — pytest + mocks para ingestion/retrieval/generation
- [ ] **Dockerfile** — containerização para deploy fácil

---

## 📄 Licença

MIT License — sinta-se livre para usar, modificar e distribuir.

---

## 🤝 Créditos

- **LangChain** — orquestração LCEL
- **LM Studio** — servidor local OpenAI-compatível
- **ChromaDB** — banco vetorial leve e local
- **Streamlit** — UI web em minutos
- **Nomic Embeddings** — embeddings locais de qualidade

---

> **Dica:** Leia `PROJECT_CONTEXT.md` para contexto técnico completo (pensado para sessões de IA). A pasta `memory/` contém cópia local das decisões de arquitetura.