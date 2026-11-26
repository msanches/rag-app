import os
import httpx
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ==============================================================================
# 1. IMPLEMENTAÇÃO MANUAL DE EMBEDDINGS (SEM DOWNLOADS)
# ==============================================================================
# Criamos uma classe simples que apenas repassa o texto para o seu LM Studio.
# Isso evita que o LangChain tente usar o 'tiktoken' ou baixar modelos do HF.
class LMStudioEmbeddings:
    def __init__(self, base_url, model_name):
        self.base_url = base_url
        self.model_name = model_name
        self.client = httpx.Client(verify=False)

    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            response = self.client.post(
                f"{self.base_url}/embeddings",
                json={"input": text, "model": self.model_name},
                timeout=30.0
            )
            response.raise_for_status()
            embeddings.append(response.json()["data"][0]["embedding"])
        return embeddings

    def embed_query(self, text):
        response = self.client.post(
            f"{self.base_url}/embeddings",
            json={"input": text, "model": self.model_name},
            timeout=30.0
        )
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]

# ==============================================================================
# 2. CONFIGURAÇÕES
# ==============================================================================
LM_STUDIO_BASE_URL = "http://localhost:1237/v1"

# LLM via LM Studio
llm = ChatOpenAI(
    openai_api_key="lm-studio",
    openai_api_base=LM_STUDIO_BASE_URL,
    model="qwen2.5-7b-instruct", # <--- Mude de 1.5b para 7b ou gemma-4-e2b aqui
    http_client=httpx.Client(verify=False)
)

# Embeddings usando nossa classe manual (ZERO downloads externos)
embeddings = LMStudioEmbeddings(
    base_url=LM_STUDIO_BASE_URL,
    model_name="text-embedding-nomic-embed-text-v1.5"
)

# ==============================================================================
# 3. FASE DE INDEXAÇÃO
# ==============================================================================
def ingest_document(file_path):
    print(f"📖 Carregando documento: {file_path}...")
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    print("✂️ Fragmentando texto (Chunking)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200 
    )
    splits = text_splitter.split_documents(docs)

    print("📦 Criando Banco de Vetores Local (ChromaDB)...")
    if os.path.exists("./db_rag"):
        import shutil
        shutil.rmtree("./db_rag")
        
    # Agora o Chroma usará nossa classe manual sem tentar baixar nada da web
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings, 
        persist_directory="./db_rag"
    )
    return vectorstore

# ==============================================================================
# 4. FASE de CONSULTA
# ==============================================================================
def create_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) 

    template = """Você é um assistente especializado em artigos científicos sobre ensino com uso de 
    Tecnologias Digitais, tendo o uso de Inteligência Artificial como ferramenta principal. Use os fragmentos de contexto recuperados 
    para responder à pergunta em Português. Se você não sabe a resposta com base no contexto, 
    diga honestamente que não sabe.

    Contexto:
    {context}

    Pergunta: 
    {question}

    Resposta:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()} 
        | prompt 
        | llm 
        | StrOutputParser()
    )
    return rag_chain

if __name__ == "__main__":
    PDF_PATH = "documento.pdf" 
    
    if not os.path.exists(PDF_PATH):
        print(f"❌ Erro: O arquivo {PDF_PATH} não foi encontrado!")
    else:
        try:
            vectorstore = ingest_document(PDF_PATH)
            chain = create_rag_chain(vectorstore)
            
            print("\n✅ Sistema de RAG 100% LOCAL pronto! Digite 'sair' para encerrar.")
            while True:
                query = input("\n❓ Pergunta: ")
                if query.lower() == 'sair':
                    break
                
                print("🤖 Processando no LM Studio...")
                response = chain.invoke(query)
                print(f"\n💡 Resposta:\n{response}")
        except Exception as e:
            print(f"\n❌ Erro: {e}")