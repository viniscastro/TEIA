# Correções do Agente e Pipeline RAG (Unidade 2)

Registro das correções aplicadas ao núcleo agêntico e ao pipeline RAG do **GameFinder RAG** (disciplina TEIA - IFPE), com causa raiz, solução e forma de validação de cada alteração.

## Visão Geral

| # | Correção | Arquivo | O que mudou |
|---|----------|---------|-------------|
| 1 | Contador de passos consumido em confirmações pendentes | `src/agent.py:285` | `step_count` movido para depois das validações |
| 2 | Filtros manuais da UI ignorados na busca vetorial | `src/recommender.py:139` | Retriever passou a receber `parsed_dict` |
| 3 | Comando de indexação incorreto na mensagem de erro | `src/retriever.py:89` | Aponta `python -m src.indexer` |
| 4 | Erro ao confirmar ação na interface do agente | `app.py` | Generators explícitos com `yield from` |

## Detalhamento

### 1. Contador de passos consumido em confirmações pendentes

**Arquivo:** `src/agent.py` (linha 285)

- **Problema:** O laço ReAct (`_loop`) incrementava `session.step_count` antes de validar se a ação exigia confirmação humana. Ações com efeito (`salvar_wishlist`, `gerar_relatorio`) entravam em estado `pending` sem executar, mas já consumiam um passo, fazendo o agente atingir `AGENT_MAX_ITERATIONS` (padrão 8) prematuramente e encerrar antes de concluir.
- **Causa raiz:** `session.step_count += 1` estava posicionado logo após a decisão da ação e antes do bloco `if spec.requires_confirmation:`, contando o passo independentemente de a ferramenta ter sido executada.
- **Solução:** O incremento foi movido para depois de todas as validações (ferramenta existe, argumentos válidos, chamada não duplicada, limite de buscas não atingido) e imediatamente antes do bloqueio de `requires_confirmation`. Confirmações pendentes deixam de consumir iterações do laço.

**Como validar:**

1. Inicie o app (`python app.py`) e acesse a aba **Agente (U2)**.
2. Envie um pedido que gere ação com efeito: `"Monte uma wishlist de até R$ 40 com jogos cooperativos para PC"`.
3. O agente deve parar no estado `confirmation` (não `max_steps`).
4. Clique em **Confirmar ação**; a wishlist é gravada em `data/wishlists/` e o agente finaliza com `final_answer`.

### 2. Filtros manuais da UI ignorados na busca vetorial

**Arquivo:** `src/recommender.py` (linha 139)

- **Problema:** Os filtros definidos na interface Gradio (preço máximo via slider, plataforma via dropdown) eram mesclados em `parsed_dict`, mas a chamada ao retriever passava o objeto `parsed` original, sem os overrides. Os filtros manuais eram silenciosamente ignorados pelo ChromaDB.
- **Causa raiz:** `retrieve_candidates(parsed, ...)` usava o `ParsedQuery` retornado pelo parser, descartando o dicionário `parsed_dict` que continha os `override_filters` da interface.
- **Solução:** A chamada foi alterada para `retrieve_candidates(parsed_dict, ...)`, garantindo que preço máximo e plataforma selecionados pelo usuário restrinjam a busca vetorial.

**Como validar:**

1. Na aba **Recomendar**, defina preço máximo baixo (ex.: R$ 20) e plataforma (ex.: `windows`).
2. Envie um pedido genérico.
3. Confira os candidatos recuperados: todos devem respeitar preço e plataforma.

### 3. Comando de indexação incorreto na mensagem de erro

**Arquivo:** `src/retriever.py` (linha 89)

- **Problema:** A mensagem de erro orientava a rodar `python src/indexer.py`, que falha porque o módulo usa imports do tipo `from src import config`, compatíveis apenas com `python -m src.indexer` (a partir da raiz).
- **Solução:** A mensagem foi corrigida para apontar ao comando válido:

```bash
python -m src.indexer
```

### 4. Erro ao confirmar ação na interface do agente

**Arquivo:** `app.py` (funções `agente_confirmar_aprovado` / `agente_confirmar_recusado`)

- **Problema:** Os botões **Confirmar ação** e **Cancelar** usavam uma `lambda` que retornava o generator de `agente_confirmar(...)` sem iterá-lo. O Gradio só trata uma função como *streaming* quando ela é um *generator function* de verdade, então tentava mapear o objeto generator único para 6 saídas e lançava `ValueError: needed 6 outputs, returned 1`.
- **Solução:** Foram criadas duas funções generator explícitas e os botões passaram a referenciá-las diretamente:

```python
def agente_confirmar_aprovado(historico, sessao):
    yield from agente_confirmar(True, historico, sessao)


def agente_confirmar_recusado(historico, sessao):
    yield from agente_confirmar(False, historico, sessao)
```

**Como validar:**

1. Na aba **Agente (U2)**, gere uma wishlist ou relatório até a tela de confirmação.
2. Clique em **Confirmar ação** (ou **Cancelar**).
3. O agente deve executar (ou recusar) a ação e retornar uma resposta final, sem o `ValueError`.

## Matriz de Validação

| Correção | Arquivo | Comando de teste | Resultado esperado |
|----------|---------|------------------|--------------------|
| Contador de passos | `src/agent.py` | Pedido de wishlist + confirmar | Status `confirmation` → `final`, não `max_steps` |
| Filtros da UI | `src/recommender.py` | Aba Recomendar com preço/plataforma | Candidatos respeitam filtros manuais |
| Comando indexação | `src/retriever.py` | `python -m src.indexer` | Indexa coleções com sucesso |
| Confirmação UI | `app.py` | Botão Confirmar na aba Agente | Executa ação sem `ValueError` |
| Testes unitários | `tests/test_agent_unit.py` | `python -m pytest tests -q` | 9 testes passando |

## Como Executar os Testes

```bash
# Testes unitários do agente (sem LLM)
python -m pytest tests -q

# Validação dos cenários do agente (sem LLM)
python -m eval.agent_evaluate --dry-run
```

## Notas para o Professor

- Nenhum limite do agente (`AGENT_MAX_ITERATIONS=8`, `requires_confirmation=True`) foi alterado; apenas o consumo indevido de passos foi corrigido.
- A confirmação humana continua obrigatória para `salvar_wishlist` e `gerar_relatorio`, preservando o requisito de segurança da Unidade 2.
- Artefatos de ações confirmadas ficam em `data/wishlists/` e `data/reports/`; as trajetórias, em `logs/agent/`.
