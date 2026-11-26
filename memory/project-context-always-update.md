---
name: project-context-always-update
description: PROJECT_CONTEXT.md do projeto RAG deve ser atualizado após toda alteração relevante, sempre que necessário
metadata:
  type: feedback
---

No projeto RAG local (rag-teste-claude), o arquivo `PROJECT_CONTEXT.md` é a fonte de contexto para novas sessões e **deve ser sempre atualizado** após qualquer mudança relevante: novo arquivo de app, mudança de arquitetura, fix crítico (ex.: WinError 32, banco vazio), nova dependência, mudança de porta/modelo, nova regra de documentação.

**Why:** sesiones novas leem esse arquivo para entender o projeto; se ficar desatualizado, decisiones erradas são tomadas com base em contexto antigo (já aconteceu: v2 vs v1, slider de k, manifesto anti-duplicação).

**How to apply:** ao fazer qualquer alteração no projeto nesta sessão, edite `PROJECT_CONTEXT.md` no mesmo turno e registre a regra no topo do arquivo ("REGRA DE DOCUMENTAÇÃO"). Não deixar para depois.
