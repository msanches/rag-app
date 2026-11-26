# 📚 Local RAG with Python & LangChain

Este projeto implementa um sistema de **RAG (Retrieval-Augmented Generation)** totalmente local. Ele permite que você "converse" com seus documentos PDF, utilizando um Modelo de Linguagem (LLM) e um Modelo de Embeddings rodando no seu próprio computador via **LM Studio**.

## 🚀 Funcionalidades
- **Privacidade Total**: Seus documentos não saem da sua máquina.
- **Processamento Local**: Utiliza modelos GGUF via LM Studio.
- **Banco de Vetores**: Armazenamento local de embeddings com ChromaDB.
- **Modular**: Fácil troca entre modelos locais e APIs de nuvem (como OpenRouter).


## 🛠️ Configuração e Instalação

### 1. Software Necessário
- **Python 3.10+**
- **LM Studio** instalado ([lmstudio.ai](https://lmstudio.ai/))

### 2. Modelos Recomendados (Baixar no LM Studio)
Para que o script funcione, você deve baixar e carregar no LM Studio:
- **LLM (Chat):** `qwen2.5-7b-instruct` ou `llama-3.1-8b-instruct`
- **Embeddings:** `text-embedding-nomic-embed-text-v1.5`

### 3. Subindo o Servidor Local
1. Abra o **LM Studio**.
2. Carregue os modelos de Chat e Embeddings na memória.
3. Vá para a aba **Local Server** (ícone de servidor na lateral).
4. Inicie o servidor. 
   - *Nota:* Verifique a porta (ex: `1237`). Se for diferente, altere a variável `LM_STUDIO_BASE_URL` no `rag_app.py`.
   - Alternativamente, use a CLI: `lms server start`

### 4. Setup do Ambiente Python
Recomenda-se o uso de um ambiente virtual para evitar conflitos de dependências:

```bash
# 1. Criar ambiente virtual
python -m venv .venv

# 2. Ativar ambiente (Windows)
.\.venv\Scripts\activate

# 3. Instalar dependências (Conteúdo do requirements.txt)
pip install langchain langchain-community langchain-openai langchain-core chromadb pypdf httpx
```

### 5. Executando o Projeto
1. Coloque o arquivo que deseja analisar na pasta raiz com o nome `documento.pdf` (ou altere a variável `PDF_PATH` no código).
2. Execute o script:
```bash
python rag_app.py
```


## ☁️ Migrando para OpenRouter (Nuvem)

Se você preferir utilizar modelos de alta performance na nuvem (como Claude 3.5 ou GPT-4), siga estas alterações:

1. **Obter API Key**: Cadastre-se em [openrouter.ai](https://openrouter.ai/) e gere sua chave de API.
2. **Alterações no Código (`rag_app.py`)**:
   - Substitua o `LM_STUDIO_BASE_URL` por `"https://openrouter.ai/api/v1"`.
   - Altere a `openai_api_key` de `"lm-studio"` para a sua chave do OpenRouter.
   - Troque o `model` para um disponível no OpenRouter (ex: `"meta-llama/llama-3.1-8b-instruct:free"`).
   - **Importante**: Para embeddings na nuvem, você deve voltar a utilizar a classe `OpenAIEmbeddings` do LangChain (conforme as versões iniciais do projeto).


## 🧠 Como funciona a Arquitetura
1. **Ingestão**: O `PyPDFLoader` lê o PDF $\rightarrow$ O `RecursiveCharacterTextSplitter` quebra o texto em pedaços $\rightarrow$ O modelo de embeddings do LM Studio transforma texto em vetores.
2. **Armazenamento**: Os vetores são salvos localmente na pasta `./db_rag` via **ChromaDB**.
3. **Consulta**: A pergunta do usuário é vetorizada $\rightarrow$ O sistema busca os 3 fragmentos mais similares no banco $\rightarrow$ O LLM gera a resposta baseada apenas nesses fragmentos.


## ⚠️ Solução de Problemas (Troubleshooting)

- **Erro de SSL (`CERTIFICATE_VERIFY_FAILED`)**: O script já inclui um bypass de SSL (`verify=False`) para conexões locais. Isso evita que o Python tente validar certificados em `localhost` ou baixar arquivos de tokenização da OpenAI.
- **Respostas Superficiais**: Tente utilizar modelos com mais parâmetros (ex: trocar 1.5B por 7B ou 8B) e ajustar o `template` de prompt no código para pedir respostas mais detalhadas e fundamentadas.
- **Erro de Módulo Não Encontrado**: Certifique-se de que o ambiente virtual (`.venv`) está ativado antes de rodar o script.


## 🏁 Próximos Passos sugeridos para evolução:
Para quem deseja expandir este projeto, aqui estão algumas sugestões:
1. **Interface Gráfica**: Integrar com **Streamlit** para criar um dashboard web onde você faz upload do PDF via navegador.
2. **Memória de Conversa**: Implementar `ConversationBufferMemory` para que o bot lembre de perguntas feitas anteriormente na mesma sessão.
3. **Múltiplos Documentos**: Alterar o loader para ler todos os PDFs de uma pasta inteira em vez de apenas um arquivo.
4. **Hibridização**: Combinar a busca vetorial (semântica) com a busca por palavras-chave (BM25) para maior precisão.
```
