# Documentação - Correções do Agente GameFinder (Unidade 2)

Este documento registra as correções aplicadas ao núcleo agêntico do projeto **GameFinder RAG** (disciplina TEIA - IFPE), descrevendo o problema, a causa raiz, a solução e como validar cada alteração.

---

## 1. Contador de passos consumido em confirmações pendentes

**Arquivo:** `src/agent.py` (linhas 248–285)

### Problema
O laço ReAct do agente (`_loop`) incrementava `session.step_count` **antes** de validar se a ação exigia confirmação humana. Quando o LLM decidia executar uma ferramenta com efeito (`salvar_wishlist` ou `gerar_relatorio`), o passo já era contado embora a ferramenta ainda não tivesse sido executada — ela apenas entrava em estado `pending` aguardando aprovação. Isso fazia o agente atingir `AGENT_MAX_ITERATIONS` (padrão 8) prematuramente e encerrar o laço antes de concluir wishlists ou relatórios.

### Causa raiz
`session.step_count += 1` estava posicionado logo após a validação de argumentos e antes do bloco `if spec.requires_confirmation:`, ou seja, o incremento ocorria independentemente de a ação ser ou não executada naquele momento.

### Solução aplicada
O incremento de `session.step_count` foi movido para **após** todas as validações (ferramenta existe, argumentos válidos, chamada não duplicada, limite de buscas não atingido) e **imediatamente antes** do bloqueio de `requires_confirmation`. Assim, confirmações pendentes não consomem iterações do laço ReAct; o passo só é contado quando a ação está prestes a ser executada ou já está em espera de confirmação.

### Como validar
1. Inicie o app (`python app.py`) e acesse a aba **Agente (U2)**.
2. Envie um pedido que gere ação com efeito, ex.: `"Monte uma wishlist de até R$ 40 com jogos cooperativos para PC"`.
3. O agente deve parar no estado `confirmation` (não `max_steps`).
4. Clique em **Confirmar ação**.
5. O agente executa a ferramenta, grava os arquivos em `data/wishlists/` e finaliza com `final_answer`.

---

## 2. Filtros manuais da UI ignorados na busca vetorial

**Arquivo:** `src/recommender.py` (linha 139)

### Problema
Os filtros definidos na interface Gradio (preço máximo via slider, plataforma via dropdown) eram mesclados em `parsed_dict`, mas a chamada ao retriever passava o objeto `parsed` original, que não continha esses overrides. Como resultado, filtros manuais da UI eram silenciosamente ignorados pelo ChromaDB.

### Causa raiz
`retrieve_candidates(parsed, ...)` usava o objeto `ParsedQuery` retornado pelo parser, descartando o dicionário `parsed_dict` que incluía os `override_filters` da interface.

### Solução aplicada
A chamada foi alterada para `retrieve_candidates(parsed_dict, ...)`, garantindo que preço máximo e plataforma selecionados pelo usuário realmente restrinjam a busca vetorial no ChromaDB.

### Como validar
1. Na aba **Recomendar**, defina um preço máximo baixo (ex.: R$ 20) e uma plataforma (ex.: `windows`).
2. Envie um pedido genérico.
3. Confira os candidatos recuperados: todos devem respeitar o preço e a plataforma informados.

---

## 3. Comando de indexação incorreto na mensagem de erro

**Arquivo:** `src/retriever.py` (linha 89)

### Problema
A mensagem de erro orientava o usuário a rodar `python src/indexer.py`, mas isso falha porque o módulo usa imports do tipo `from src import config`, que só funcionam com `python -m src.indexer` (executado a partir da raiz do projeto).

### Solução aplicada
A mensagem foi corrigida para apontar ao comando válido:
```
python -m src.indexer
```

---

## 4. Erro ao confirmar ação na interface do agente

**Arquivo:** `app.py` (funções `agente_confirmar_aprovado` / `agente_confirmar_recusado`, botões Confirmar/Cancelar)

### Problema
Os botões **Confirmar ação** e **Cancelar** usavam uma `lambda` que retornava o *generator* de `agente_confirmar(...)` sem iterá-lo:

```python
btn_confirmar.click(
    lambda historico, sessao: agente_confirmar(True, historico, sessao),
    ...
)
```

O Gradio só trata uma função como *streaming* quando a própria função é um *generator function* (`inspect.isgeneratorfunction` é True). A `lambda` não é, então o Gradio tentava mapear o objeto generator único para 6 saídas, gerando:
```
ValueError: A function didn't return enough output values (needed: 6, returned: 1).
```

### Solução aplicada
Foram criadas duas funções generator explícitas:

```python
def agente_confirmar_aprovado(historico, sessao):
    yield from agente_confirmar(True, historico, sessao)


def agente_confirmar_recusado(historico, sessao):
    yield from agente_confirmar(False, historico, sessao)
```

E os botões agora as referenciam diretamente, permitindo que o Gradio itere o generator e emita as 6 saídas esperadas (`chatbot`, `state`, `dataframe`, `textbox`, `markdown`, `group`).

### Como validar
1. Na aba **Agente (U2)**, gere uma wishlist ou relatório até chegar na tela de confirmação.
2. Clique em **Confirmar ação** (ou **Cancelar**).
3. O agente deve executar (ou recusar) a ação e retornar uma resposta final, sem o `ValueError`.

---

## 5. Matriz de validação

| Correção | Arquivo | Comando de teste | Resultado esperado |
|----------|---------|------------------|-------------------|
| Contador de passos | `src/agent.py` | Pedido de wishlist + confirmar | Status `confirmation` → `final`, não `max_steps` |
| Filtros da UI | `src/recommender.py` | Aba Recomendar com preço/plataforma | Candidatos respeitam filtros manuais |
| Comando indexação | `src/retriever.py` | `python -m src.indexer` | Indexa coleções com sucesso |
| Confirmação UI | `app.py` | Botão Confirmar na aba Agente | Executa ação sem `ValueError` |
| Testes unitários | `tests/test_agent_unit.py` | `python -m pytest tests -q` | 9 testes passando |

---

## 6. Como executar os testes

```powershell
# Ative o ambiente virtual
.venv\Scripts\activate

# Testes unitários do agente (sem LLM)
python -m pytest tests -q

# Avaliação dos cenários do agente (sem LLM)
python -m eval.agent_evaluate --dry-run
```

---

## 7. Notas para o professor

- Nenhum dos limites do agente (`AGENT_MAX_ITERATIONS=8`, `requires_confirmation=True`) foi alterado; apenas corrigimos o consumo indevido de passos.
- A confirmação humana continua sendo obrigatória para `salvar_wishlist` e `gerar_relatorio`, preservando o requisito de segurança da Unidade 2.
- Os arquivos gerados por ações confirmadas ficam em `data/wishlists/` e `data/reports/`; as trajetórias em `logs/agent/`.
