# Tutorial Rápido: Ollama e LM Studio

Guia integrado para baixar, carregar, listar, descarregar e servir modelos de linguagem localmente com Ollama e LM Studio. Ambas as ferramentas rodam totalmente no seu computador, sem depender de nuvem para inferência.

---

## Visão geral comparativa

Ollama é focado em linha de comando e automação por scripts. Sua API padrão roda na porta `11434`. LM Studio é focado em interface gráfica, mas também expõe uma CLI chamada `lms` e uma API local compatível com OpenAI na porta `1234`. Escolha o Ollama se prefere terminal e scripts; escolha o LM Studio se prefere interface visual e clientes compatíveis com o ecossistema OpenAI.

---

## Ollama — comandos de terminal

### Instalação (resumo)

Linux e macOS:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Windows: baixe o instalador em ollama.com.

### Comandos principais

| Ação                                  | Comando                             | Exemplo                                 |
| ------------------------------------- | ----------------------------------- | --------------------------------------- |
| Baixar um modelo                      | `ollama pull <nome>`                | `ollama pull llama3.2`                  |
| Listar modelos locais                 | `ollama list`                       | —                                       |
| Executar/carregar um modelo           | `ollama run <nome>`                 | `ollama run llama3.2`                   |
| Ver detalhes de um modelo             | `ollama show <nome>`                | `ollama show llama3.2`                  |
| Remover um modelo do disco            | `ollama rm <nome>`                  | `ollama rm llama3.2`                    |
| Copiar um modelo                      | `ollama cp <origem> <destino>`      | `ollama cp llama3.2 meu-modelo`         |
| Enviar modelo para o registry         | `ollama push <nome>`                | `ollama push meu-modelo`                |
| Criar modelo a partir de um Modelfile | `ollama create <nome> -f <arquivo>` | `ollama create meu-modelo -f Modelfile` |
| Iniciar o servidor da API             | `ollama serve`                      | —                                       |

### Carregar e descarregar modelos

O Ollama carrega o modelo na memória (RAM ou VRAM) somente quando você executa `ollama run` ou faz uma requisição à API. Quando encerra a sessão, o modelo é liberado automaticamente.

No modo interativo do `ollama run`, pressione `Ctrl+D` ou digite `/bye` para sair. Se estiver rodando `ollama serve`, interrompa com `Ctrl+C`. Para liberar também o espaço em disco, use `ollama rm <nome>`.

### Exemplo prático com Ollama

```bash
# 1. Baixa o modelo
ollama pull phi3:mini

# 2. Executa no terminal (modo chat interativo)
ollama run phi3:mini

# 3. Em outro terminal, testa a API local
curl http://localhost:11434/api/generate -d '{
  "model": "phi3:mini",
  "prompt": "Olá, tudo bem?",
  "stream": false
}'
```

---

## LM Studio — interface gráfica e CLI

### Principais ações na interface gráfica

| Ação                                | Como fazer no LM Studio                                             |
| ----------------------------------- | ------------------------------------------------------------------- |
| Baixar modelo                       | Aba **Discover** → busca o modelo → clica em **Download**           |
| Listar modelos baixados             | Aba **My Models** ou seletor de modelo no chat                      |
| Carregar modelo no chat             | Seleciona o modelo no seletor de modelo da conversa                 |
| Iniciar servidor local              | Aba **Local Server** → escolhe o modelo → clica em **Start Server** |
| Parar servidor                      | Clica em **Stop Server** na aba Local Server                        |
| Remover modelo do disco             | Em **My Models**, clica nos três pontos → **Delete**                |
| Ajustar contexto, temperatura, etc. | Painel de configurações do chat ou do servidor local                |

### CLI do LM Studio (`lms`)

| Ação                                  | Comando                   | Exemplo                       |
| ------------------------------------- | ------------------------- | ----------------------------- |
| Ver versão do CLI                     | `lms version`             | —                             |
| Informações do sistema/status         | `lms info`                | —                             |
| Iniciar servidor local                | `lms server start`        | —                             |
| Parar servidor local                  | `lms server stop`         | —                             |
| Listar modelos carregados em execução | `lms ps`                  | —                             |
| Listar modelos baixados localmente    | `lms model ls`            | —                             |
| Carregar modelo na memória            | `lms model load <nome>`   | `lms model load phi-3-mini`   |
| Descarregar modelo da memória         | `lms model unload <nome>` | `lms model unload phi-3-mini` |

### Exemplo prático com LM Studio

```bash
# 1. Inicia o servidor local (API OpenAI-compatível na porta 1234)
lms server start

# 2. Confere quais modelos estão rodando
lms ps

# 3. Lista modelos disponíveis no disco
lms model ls

# 4. Carrega um modelo na memória
lms model load phi-3-mini

# 5. Testa a API com curl
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "phi-3-mini",
    "messages": [{"role": "user", "content": "Olá!"}],
    "temperature": 0.7
  }'

# 6. Descarrega o modelo para liberar RAM/VRAM
lms model unload phi-3-mini

# 7. Para o servidor quando não precisar mais
lms server stop
```

---

## Fluxo integrado lado a lado

A tabela abaixo mostra as operações equivalentes nas duas ferramentas:

| Operação               | Ollama                    | LM Studio (GUI)                         | LM Studio (CLI `lms`)                     |
| ---------------------- | ------------------------- | --------------------------------------- | ----------------------------------------- |
| Baixar modelo          | `ollama pull <nome>`      | aba **Discover** → **Download**         | baixar na GUI, depois gerenciar com `lms` |
| Listar modelos         | `ollama list`             | aba **My Models**                       | `lms model ls`                            |
| Carregar/rodar         | `ollama run <nome>`       | selecionar modelo no chat               | `lms model load <nome>`                   |
| Ver detalhes           | `ollama show <nome>`      | painel de detalhes do modelo            | `lms info`                                |
| Descarregar da memória | encerrar `run` ou `serve` | parar servidor ou trocar modelo         | `lms model unload <nome>`                 |
| Remover do disco       | `ollama rm <nome>`        | **My Models** → **Delete**              | (geralmente via GUI)                      |
| Iniciar servidor API   | `ollama serve`            | aba **Local Server** → **Start Server** | `lms server start`                        |
| Parar servidor API     | `Ctrl+C`                  | aba **Local Server** → **Stop Server**  | `lms server stop`                         |
| Porta da API           | `11434`                   | `1234`                                  | `1234`                                    |

---

## Exemplos práticos de API

### Testando Ollama via curl

```bash
curl http://localhost:11434/api/generate \
  -d '{
    "model": "llama3.2",
    "prompt": "Explique o que é um LLM em duas frases.",
    "stream": false
  }'
```

### Testando LM Studio via curl

```bash
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "phi-3-mini",
    "messages": [{"role": "user", "content": "Explique o que é um LLM em duas frases."}],
    "temperature": 0.7
  }'
```

---

## Dicas rápidas

Mantenha apenas os modelos que usa ativamente baixados para economizar espaço em disco. No Ollama, basta rodar `ollama run <outro-modelo>` para mudar de modelo. No LM Studio, se o modelo não couber na VRAM, ele será executado na RAM, o que é mais lento. Ambos expõem APIs locais que você pode consumir com qualquer cliente compatível, seja `curl`, SDKs oficiais ou ferramentas de automação.