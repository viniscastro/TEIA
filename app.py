"""Interface Gradio do GameFinder RAG (Fase 7)."""

import json
import sys
from pathlib import Path

import gradio as gr
import plotly.express as px
import pandas as pd

# Adiciona raiz ao path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config
from src import tools as toolmod
from src import wishlist
from src.indexer import COLLECTION_BGE, COLLECTION_NOMIC
from src.llm import chat, embed
from src.recommender import recommend
from src.similar import find_similar, get_all_games_for_dropdown
from src.tokens import count_tokens, tokenize_preview, stats_doc_text
from src.agent import (
    AgentSession,
    confirm_agent,
    pending_markdown,
    start_agent,
    status_text,
    trajectory_dataframe,
)

# Carrega dados para dropdown (Gradio espera lista de tuplas (label, value))
try:
    games_dropdown_raw = get_all_games_for_dropdown(COLLECTION_NOMIC)
    if not games_dropdown_raw:
        games_dropdown_raw = get_all_games_for_dropdown(COLLECTION_BGE)
except Exception as e:
    print(f"Erro ao carregar jogos para dropdown: {e}")
    games_dropdown_raw = []

games_dropdown = [(g["label"], g["value"]) for g in games_dropdown_raw]
games_default_value = games_dropdown[0][1] if games_dropdown else None


def recomendar(
    query,
    preco_max_slider,
    plataforma,
    embed_model_choice,
    temperatura,
    usar_rag,
):
    if not query or not query.strip():
        return "<p>Digite um pedido para receber recomendações.</p>", "", "", "", "", gr.update(choices=[], value=None)

    # Mapear escolha de modelo
    if embed_model_choice == "A - nomic-embed-text":
        collection = COLLECTION_NOMIC
    else:
        collection = COLLECTION_BGE

    # Filtros manuais da UI têm prioridade sobre os extraídos pelo parser
    override_filters = {}
    if preco_max_slider is not None:
        override_filters["preco_max"] = float(preco_max_slider)
    if plataforma and plataforma != "Todas":
        override_filters["plataforma"] = plataforma

    try:
        res = recommend(
            user_query=query.strip(),
            collection_name=collection,
            use_rag=usar_rag,
            temperature=float(temperatura),
            k_candidates=20,
            max_results=5,
            override_filters=override_filters or None,
        )
    except Exception as e:
        return f"<p>Erro: {e}</p>", "", "", "", "", gr.update(choices=[], value=None)

    # Montar cards HTML
    cards_html = "<div style='display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px;'>"
    if not res["recommendations"]:
        cards_html += "<p>Nenhuma recomendação válida encontrada.</p>"
    else:
        for r in res["recommendations"]:
            app_id = r["app_id"]
            name = r.get("name", "Nome não disponível")
            price = r.get("price") or 0.0
            tags = r.get("tags", "")
            motivo = r.get("motivo", "")
            steam_url = f"https://store.steampowered.com/app/{app_id}"
            cards_html += f"""
            <div style='border: 1px solid #333; border-radius: 8px; padding: 16px; background: #1e1e1e;'>
                <h3 style='margin: 0 0 8px 0;'>{name}</h3>
                <p style='margin: 4px 0;'><strong>Preço:</strong> ${price:.2f}</p>
                <p style='margin: 4px 0;'><strong>Tags:</strong> {tags[:100]}</p>
                <p style='margin: 8px 0;'><strong>Motivo:</strong> {motivo}</p>
                <a href='{steam_url}' target='_blank' style='color: #66c0f4;'>Ver na Steam →</a>
            </div>
            """
    cards_html += "</div>"

    # JSON de filtros
    filtros_json = json.dumps(res["parsed"], indent=2, ensure_ascii=False)

    # Candidatos recuperados
    candidatos_txt = ""
    if res.get("retrieval") and res["retrieval"].get("candidates"):
        for c in res["retrieval"]["candidates"][:10]:
            meta = c.get("metadata", {}) or {}
            dist = c.get("distance")
            price = meta.get("price") or 0.0
            dist_str = f"{dist:.4f}" if dist is not None else "N/A"
            candidatos_txt += f"- {meta.get('name')} (ID: {c['app_id']}) | Dist: {dist_str} | ${price:.2f}\n"
        if len(res["retrieval"]["candidates"]) > 10:
            candidatos_txt += f"\n... e mais {len(res['retrieval']['candidates']) - 10} candidatos\n"
    if res.get("retrieval", {}).get("relaxed"):
        candidatos_txt += f"\n[AVISO] {res['retrieval'].get('message', 'Filtros relaxados')}\n"

    # Métricas
    metricas = f"Tokens do contexto: {res['context_tokens']}\n"
    metricas += f"Parser: {res['timings'].get('parser', 0):.3f}s | "
    metricas += f"Retriever: {res['timings'].get('retriever', 0):.3f}s | "
    metricas += f"LLM: {res['timings'].get('llm_generation', 0):.3f}s | "
    metricas += f"Total: {res['timings'].get('total', 0):.3f}s\n"
    metricas += f"Modo RAG: {res['use_rag']} | Coleção: {res['collection_name']}"

    rec_choices = [
        (f"{r.get('name', 'Nome não disponível')} (${float(r.get('price') or 0.0):.2f})", str(r["app_id"]))
        for r in res["recommendations"]
    ]
    return cards_html, filtros_json, candidatos_txt, metricas, "", gr.update(choices=rec_choices, value=None)


def buscar_similares(jogo_selecionado, embed_model_choice_sim):
    if not jogo_selecionado:
        return "<p>Selecione um jogo.</p>"

    app_id = None
    try:
        if isinstance(jogo_selecionado, dict):
            app_id = jogo_selecionado.get("value") or jogo_selecionado.get("label")
        else:
            val = str(jogo_selecionado)
            if "(" in val and ")" in val:
                app_id = val.split("(")[-1].replace(")", "").strip()
            else:
                app_id = val.strip()
    except Exception:
        app_id = str(jogo_selecionado).strip()

    if not app_id:
        return "<p>Erro: Não foi possível extrair o ID do jogo.</p>"

    if embed_model_choice_sim == "A - nomic-embed-text":
        collection = COLLECTION_NOMIC
    else:
        collection = COLLECTION_BGE

    try:
        similares = find_similar(app_id, collection_name=collection, k=8)
    except Exception as e:
        # Tentar com a outra coleção
        try:
            fallback = COLLECTION_NOMIC if collection == COLLECTION_BGE else COLLECTION_BGE
            similares = find_similar(app_id, collection_name=fallback, k=8)
        except Exception as e2:
            return f"<p>Erro: {e2}</p>"

    if not similares:
        return "<p>Nenhum jogo similar encontrado.</p>"

    cards_html = "<div style='display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px;'>"
    for s in similares:
        meta = s.get("metadata", {}) or {}
        name = meta.get("name", "N/A")
        price = meta.get("price", 0.0)
        dist = s.get("distance")
        dist_str = f"{dist:.4f}" if dist is not None else "N/A"
        app_id_s = s["app_id"]
        steam_url = f"https://store.steampowered.com/app/{app_id_s}"
        cards_html += f"""
        <div style='border: 1px solid #333; border-radius: 8px; padding: 12px; background: #1e1e1e;'>
            <h4 style='margin: 0 0 6px 0;'>{name}</h4>
            <p style='margin: 2px 0; font-size: 0.9em;'>Preço: ${price:.2f} | Dist: {dist_str}</p>
            <a href='{steam_url}' target='_blank' style='color: #66c0f4; font-size: 0.9em;'>Ver na Steam →</a>
        </div>
        """
    cards_html += "</div>"
    return cards_html


def tokenizar_texto(texto):
    if not texto:
        return "Digite um texto para visualizar a tokenização.", ""
    tokens = tokenize_preview(texto)
    html = "<div style='display: flex; flex-wrap: wrap; gap: 4px;'>"
    for t in tokens:
        html += f"<span style='background: #4a4a4a; padding: 2px 6px; border-radius: 4px; font-family: monospace;' title='ID: {t['id']}'>{t['token']}</span>"
    html += "</div>"
    info = f"Total de tokens: {len(tokens)} (cl100k_base)"
    return html, info


def comparar_embeddings(frase1, frase2, modelo):
    if not frase1 or not frase2:
        return "Digite ambas as frases."
    try:
        if modelo == "A - nomic-embed-text":
            v1 = embed([frase1], model=config.EMBED_MODEL_A)[0]
            v2 = embed([frase2], model=config.EMBED_MODEL_A)[0]
        else:
            v1 = embed([frase1], model=config.EMBED_MODEL_B)[0]
            v2 = embed([frase2], model=config.EMBED_MODEL_B)[0]
        # Cosine similarity
        import numpy as np
        v1n = np.array(v1) / np.linalg.norm(v1)
        v2n = np.array(v2) / np.linalg.norm(v2)
        sim = np.dot(v1n, v2n)
        return f"Similaridade de Cosseno ({modelo}): {sim:.4f}"
    except Exception as e:
        return f"Erro: {e}"


def testar_temperatura(query):
    if not query:
        return "Digite um pedido.", "Digite um pedido."
    try:
        messages = [{"role": "user", "content": f"Recomende 2 jogos para: {query}. Responda em português."}]
        r1 = chat(messages, temperature=0.0)
        r2 = chat(messages, temperature=1.2)
        return r1, r2
    except Exception as e:
        return f"Erro: {e}", f"Erro: {e}"


# ---- Wishlist pessoal (handlers finos: a lógica fica em src/wishlist.py e src/tools.py)

def wishlist_refresh():
    items = wishlist.load()
    return wishlist.render_html(items), gr.update(choices=wishlist.choices_for(items), value=None)


def wishlist_buscar(texto):
    games = wishlist.search_catalog(texto or "", toolmod._catalog(), limit=10)
    choices = [
        (f"{g.get('name', '')} (${float(g.get('price') or 0.0):.2f})", str(g["app_id"])) for g in games
    ]
    return gr.update(choices=choices, value=None)


def _adicionar_por_id(app_id):
    if not app_id:
        return "Escolha um jogo primeiro."
    try:
        games, _missing = toolmod._resolve_games([app_id])
        if not games:
            return "Jogo não encontrado no catálogo."
        outcome = wishlist.add(games[0])
    except Exception as e:
        return f"Erro ao adicionar: {e}"
    if outcome == "added":
        return f"Adicionado à wishlist: **{games[0]['name']}**"
    return f"Já estava na wishlist: **{games[0]['name']}**"


def recomendacao_adicionar(app_id):
    return _adicionar_por_id(app_id)


def wishlist_adicionar(app_id):
    status = _adicionar_por_id(app_id)
    html_out, dropdown = wishlist_refresh()
    return status, html_out, dropdown


def wishlist_remover(app_id):
    if not app_id:
        return "Escolha um jogo da lista para remover.", *wishlist_refresh()
    try:
        item = next((i for i in wishlist.load() if i.get("app_id") == str(app_id)), None)
        removed = wishlist.remove(app_id)
    except Exception as e:
        return f"Erro ao remover: {e}", *wishlist_refresh()
    if removed:
        status = f"Removido da wishlist: **{(item or {}).get('name', app_id)}**"
    else:
        status = "Esse jogo já não estava na wishlist."
    return status, *wishlist_refresh()


def agente_enviar(mensagem, historico, sessao):
    historico = list(historico or [])
    if not mensagem or not mensagem.strip():
        yield (
            historico,
            sessao,
            trajectory_dataframe(sessao),
            status_text(sessao),
            pending_markdown(sessao),
            gr.update(visible=bool(sessao and sessao.pending)),
        )
        return
    if sessao is None:
        sessao = AgentSession()
    historico += [
        {"role": "user", "content": mensagem.strip()},
        {"role": "assistant", "content": "Consultando o modelo e executando ferramentas..."},
    ]
    yield (
        historico,
        sessao,
        trajectory_dataframe(sessao),
        "Processando...",
        pending_markdown(sessao),
        gr.update(visible=bool(sessao.pending)),
    )
    resultado = start_agent(sessao, mensagem.strip())
    if resultado.status == "final":
        texto = resultado.final_answer
    elif resultado.status == "confirmation":
        texto = resultado.final_answer or f"Aguardando confirmação para executar '{resultado.pending['tool']}'."
    else:
        texto = resultado.final_answer or "Não foi possível concluir a solicitação."
    historico[-1] = {"role": "assistant", "content": texto}
    yield (
        historico,
        sessao,
        trajectory_dataframe(sessao),
        status_text(sessao),
        pending_markdown(sessao),
        gr.update(visible=bool(sessao.pending)),
    )


def _lista_jogos_confirmados(pendente):
    """Markdown com os jogos da ação confirmada (relatório/wishlist), para mostrar na conversa."""
    app_ids = (pendente or {}).get("args", {}).get("app_ids") or []
    if not app_ids:
        return ""
    try:
        jogos, _ = toolmod._resolve_games(app_ids)
    except Exception:
        return ""
    linhas = [
        f"{i}. [{j['name']}]({wishlist.steam_url(j['app_id'])}) — ${float(j.get('price') or 0):.2f}"
        for i, j in enumerate(jogos, start=1)
    ]
    return "\n".join(linhas)


def agente_confirmar(aprovado, historico, sessao):
    historico = list(historico or [])
    if sessao is None or not sessao.pending:
        yield (
            historico,
            sessao,
            trajectory_dataframe(sessao),
            status_text(sessao),
            pending_markdown(sessao),
            gr.update(visible=False),
        )
        return
    prefixo = "Ação confirmada." if aprovado else "Ação cancelada."
    historico.append({"role": "assistant", "content": f"{prefixo} Processando..."})
    yield (
        historico,
        sessao,
        trajectory_dataframe(sessao),
        "Processando...",
        pending_markdown(sessao),
        gr.update(visible=True),
    )
    pendente = dict(sessao.pending)
    inicio = len(sessao.trajectory)
    resultado = confirm_agent(sessao, aprovado)
    if resultado.status == "final":
        texto = resultado.final_answer
    elif resultado.status == "confirmation":
        texto = f"Aguardando confirmação para executar '{resultado.pending['tool']}'."
    else:
        texto = resultado.final_answer or "Ação processada."
    executou = aprovado and any(
        r.get("action") == pendente["tool"] and r.get("status") == "ok"
        for r in sessao.trajectory[inicio:]
    )
    lista = _lista_jogos_confirmados(pendente) if executou else ""
    if lista:
        texto = f"{texto}\n\n**Jogos incluídos:**\n{lista}"
    historico[-1] = {"role": "assistant", "content": f"{prefixo} {texto}"}
    yield (
        historico,
        sessao,
        trajectory_dataframe(sessao),
        status_text(sessao),
        pending_markdown(sessao),
        gr.update(visible=bool(sessao.pending)),
    )


def agente_confirmar_aprovado(historico, sessao):
    yield from agente_confirmar(True, historico, sessao)


def agente_confirmar_recusado(historico, sessao):
    yield from agente_confirmar(False, historico, sessao)


def agente_resetar():
    return [], None, trajectory_dataframe(None), "Sessão nova.", "", gr.update(visible=False)


# Interface Gradio
with gr.Blocks(title="GameFinder RAG") as demo:
    gr.Markdown("# GameFinder RAG - Recomendador de Jogos Steam")
    gr.Markdown("Busca semântica com RAG, filtros extraídos por LLM e prevenção de alucinações")

    with gr.Tabs():
        # ABA 0: Agente (Unidade 2)
        with gr.Tab("Agente (U2)"):
            gr.Markdown("## GameFinder Agent")
            gr.Markdown(
                "O agente decide quando buscar (RAG), calcula orçamento e, **com sua confirmação**, "
                "grava a wishlist (deep links da Steam) e gera relatórios. Toda a trajetória fica registrada."
            )
            gr.Markdown(f"Modelo do agente: `{config.AGENT_MODEL}` — em CPU, cada passo leva poucos segundos (a primeira mensagem pode levar ~20s para carregar o modelo).")
            sessao_state = gr.State(None)
            chatbot = gr.Chatbot(label="Conversa", height=340)
            with gr.Row():
                msg_input = gr.Textbox(
                    label="Mensagem",
                    placeholder="Ex: Monte uma wishlist de até R$ 60... ou: coloque Stardew Valley na minha wishlist",
                    scale=4,
                )
                btn_enviar = gr.Button("Enviar", variant="primary", scale=1)
            with gr.Group(visible=False) as confirm_group:
                gr.Markdown("### Ação com efeito — confirmação necessária")
                pending_box = gr.Markdown()
                with gr.Row():
                    btn_confirmar = gr.Button("Confirmar ação", variant="primary")
                    btn_cancelar = gr.Button("Cancelar", variant="secondary")
            with gr.Accordion("Trajetória do agente", open=True):
                traj_df = gr.Dataframe(
                    label="Chamadas, argumentos, resultados e status",
                    interactive=False,
                )
                status_box = gr.Textbox(label="Status", interactive=False)
            btn_reset = gr.Button("Nova sessão")

            outputs_agente = [
                chatbot,
                sessao_state,
                traj_df,
                status_box,
                pending_box,
                confirm_group,
            ]
            ev_enviar = btn_enviar.click(
                agente_enviar,
                inputs=[msg_input, chatbot, sessao_state],
                outputs=outputs_agente,
            ).then(lambda: "", outputs=[msg_input])
            ev_submit = msg_input.submit(
                agente_enviar,
                inputs=[msg_input, chatbot, sessao_state],
                outputs=outputs_agente,
            ).then(lambda: "", outputs=[msg_input])
            ev_confirmar = btn_confirmar.click(
                agente_confirmar_aprovado,
                inputs=[chatbot, sessao_state],
                outputs=outputs_agente,
            )
            ev_cancelar = btn_cancelar.click(
                agente_confirmar_recusado,
                inputs=[chatbot, sessao_state],
                outputs=outputs_agente,
            )
            btn_reset.click(agente_resetar, inputs=[], outputs=outputs_agente)

        # ABA 1: Recomendar
        with gr.Tab("Recomendar"):
            with gr.Row():
                with gr.Column(scale=2):
                    query_input = gr.Textbox(
                        label="Seu pedido",
                        placeholder="Ex: jogo cooperativo relaxante para jogar com amigos até R$ 50",
                        lines=2,
                    )
                    with gr.Accordion("Opções Avançadas", open=False):
                        preco_slider = gr.Slider(0, 200, value=100, label="Preço máximo (aplicado como filtro)")
                        plataforma_dd = gr.Dropdown(["Todas", "windows", "mac", "linux"], value="Todas", label="Plataforma")
                        embed_choice = gr.Radio(["A - nomic-embed-text", "B - bge-m3"], value="A - nomic-embed-text", label="Modelo de Embedding")
                        temp_slider = gr.Slider(0.0, 1.5, value=0.2, step=0.1, label="Temperatura do LLM")
                        usar_rag_cb = gr.Checkbox(value=True, label="Usar RAG (contexto vetorial)")
                    btn_recomendar = gr.Button("Buscar Recomendações", variant="primary")
                with gr.Column(scale=1):
                    metricas_out = gr.Textbox(label="Métricas", lines=6, interactive=False)

            cards_out = gr.HTML(label="Recomendações")
            with gr.Row():
                rec_dropdown = gr.Dropdown(
                    choices=[], value=None, label="Jogos recomendados — escolha um para guardar", scale=3
                )
                btn_rec_add = gr.Button("Adicionar à wishlist", variant="secondary", scale=1)
            rec_status = gr.Markdown()
            
            with gr.Accordion("Por baixo dos panos", open=False):
                with gr.Row():
                    filtros_out = gr.Code(label="Filtros extraídos (JSON)", language="json")
                    candidatos_out = gr.Textbox(label="Candidatos recuperados (top 10)", lines=12, interactive=False)
                debug_out = gr.Textbox(label="Debug", visible=False)

            btn_recomendar.click(
                recomendar,
                inputs=[query_input, preco_slider, plataforma_dd, embed_choice, temp_slider, usar_rag_cb],
                outputs=[cards_out, filtros_out, candidatos_out, metricas_out, debug_out, rec_dropdown],
            )
            ev_rec_add = btn_rec_add.click(recomendacao_adicionar, inputs=[rec_dropdown], outputs=[rec_status])

        # ABA: Minha Wishlist
        with gr.Tab("Minha Wishlist") as tab_wishlist:
            gr.Markdown("## Minha Wishlist")
            gr.Markdown(
                "Jogos que você guardou, com link direto para a página na Steam. "
                "Você também pode pedir ao agente: *coloque tal jogo na minha wishlist* / *tire tal jogo da minha wishlist*."
            )
            wl_html = gr.HTML()
            wl_status = gr.Markdown()
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Remover")
                    wl_remove_dd = gr.Dropdown(choices=[], value=None, label="Jogo da wishlist")
                    btn_wl_remove = gr.Button("Remover da wishlist", variant="secondary")
                with gr.Column():
                    gr.Markdown("### Adicionar manualmente")
                    wl_search_box = gr.Textbox(label="Buscar jogo por nome", placeholder="Ex: stardew valley")
                    wl_search_dd = gr.Dropdown(choices=[], value=None, label="Resultados da busca")
                    btn_wl_add = gr.Button("Adicionar à wishlist", variant="primary")
            wl_outputs = [wl_html, wl_remove_dd]
            tab_wishlist.select(wishlist_refresh, inputs=[], outputs=wl_outputs)
            btn_wl_remove.click(wishlist_remover, inputs=[wl_remove_dd], outputs=[wl_status, *wl_outputs])
            btn_wl_add.click(wishlist_adicionar, inputs=[wl_search_dd], outputs=[wl_status, *wl_outputs])
            wl_search_box.change(wishlist_buscar, inputs=[wl_search_box], outputs=[wl_search_dd])
            wl_search_box.submit(wishlist_buscar, inputs=[wl_search_box], outputs=[wl_search_dd])

        # ABA 2: Parecidos com...
        with gr.Tab("Parecidos com..."):
            gr.Markdown("Encontre jogos vetorialmente similares a um jogo escolhido")
            with gr.Row():
                if games_dropdown:
                    jogo_dropdown = gr.Dropdown(
                        choices=games_dropdown,
                        label="Selecione um jogo",
                        interactive=True,
                        value=games_default_value,
                    )
                else:
                    jogo_dropdown = gr.Dropdown(
                        choices=[],
                        label="Selecione um jogo",
                        interactive=True,
                    )
                embed_sim = gr.Radio(["A - nomic-embed-text", "B - bge-m3"], value="A - nomic-embed-text", label="Modelo")
            btn_similares = gr.Button("Buscar Similares", variant="primary")
            similares_out = gr.HTML(label="Jogos Similares")

            btn_similares.click(
                buscar_similares,
                inputs=[jogo_dropdown, embed_sim],
                outputs=[similares_out],
            )

        # ABA 3: Como Funciona
        with gr.Tab("Como Funciona"):
            gr.Markdown("## Painel Didático")
            
            with gr.Accordion("Tokenizador Interativo (cl100k_base)", open=True):
                token_input = gr.Textbox(label="Digite um texto", placeholder="Ex: jogo cooperativo relaxante")
                btn_tokenizar = gr.Button("Tokenizar")
                token_html = gr.HTML()
                token_info = gr.Textbox(label="Informação", interactive=False)
                btn_tokenizar.click(tokenizar_texto, inputs=[token_input], outputs=[token_html, token_info])

            with gr.Accordion("Comparador de Embeddings (Similaridade de Cosseno)", open=True):
                with gr.Row():
                    frase1 = gr.Textbox(label="Frase 1", placeholder="Hollow Knight é um metroidvania desafiador")
                    frase2 = gr.Textbox(label="Frase 2", placeholder="Celeste é um platformer difícil e recompensador")
                modelo_emb = gr.Radio(["A - nomic-embed-text", "B - bge-m3"], value="A - nomic-embed-text")
                btn_comp = gr.Button("Comparar")
                comp_out = gr.Textbox(label="Resultado", interactive=False)
                btn_comp.click(comparar_embeddings, inputs=[frase1, frase2, modelo_emb], outputs=[comp_out])

            with gr.Accordion("Efeito da Temperatura", open=True):
                temp_query = gr.Textbox(label="Pedido", placeholder="Recomende jogos de fazenda relaxantes")
                btn_temp = gr.Button("Gerar com temperaturas diferentes")
                with gr.Row():
                    temp0 = gr.Textbox(label="Temperatura = 0.0 (Determinística)", lines=6, interactive=False)
                    temp12 = gr.Textbox(label="Temperatura = 1.2 (Criativa)", lines=6, interactive=False)
                btn_temp.click(testar_temperatura, inputs=[temp_query], outputs=[temp0, temp12])

            gr.Markdown("""
            ## Conceitos Didáticos
            
            **Tokenização (BPE)**: O modelo divide o texto em unidades menores (tokens). Usa-se `cl100k_base` (compatível com modelos modernos GPT).
            
            **Embeddings**: Representação vetorial numérica do significado textual em alta dimensão (768 ou 1024 dimensões). Jogos com significado similar ficam próximos no espaço vetorial.
            
            **Busca Semântica**: Ao invés de buscar por palavras exatas, busca por similaridade de cosseno entre vetores.
            
            **RAG (Retrieval-Augmented Generation)**: Combina busca vetorial com LLM. O contexto recuperado é fornecido ao modelo para evitar alucinações.
            
            **Temperatura**: Controla a aleatoriedade da geração. Valores baixos (0.0) geram respostas mais determinísticas. Valores altos aumentam a criatividade, mas também o risco de alucinações.
            """)

        # ABA 4: Mapa Vetorial 2D
        with gr.Tab("Mapa Vetorial 2D"):
            gr.Markdown("## Projeção UMAP do Espaço Vetorial")
            gr.Markdown("Visualização 2D dos embeddings. Pontos próximos representam jogos semanticamente similares.")
            try:
                # Tentar carregar dados UMAP se existirem
                umap_path_a = config.PROCESSED_DATA_DIR / "umap_games_nomic.parquet"
                umap_path_b = config.PROCESSED_DATA_DIR / "umap_games_bge.parquet"
                if umap_path_a.exists():
                    df_umap = pd.read_parquet(umap_path_a)
                    if len(df_umap) > 3000:
                        df_umap = df_umap.sample(3000, random_state=42)
                    fig = px.scatter(
                        df_umap,
                        x="x",
                        y="y",
                        hover_name="name",
                        hover_data=["price", "tags"],
                        color="genre" if "genre" in df_umap.columns else None,
                        title="Mapa Vetorial 2D - Coleção Nomic",
                    )
                    plot_out = gr.Plot(value=fig)
                else:
                    plot_out = gr.Markdown("*Mapa UMAP não gerado ainda. Execute a Fase 8 para gerar as projeções.*")
            except Exception as e:
                plot_out = gr.Markdown(f"*Erro ao carregar mapa: {e}*")
            plot_out

    # A wishlist se atualiza ao abrir a página e depois de cada ação que pode mexer nela
    demo.load(wishlist_refresh, inputs=[], outputs=wl_outputs)
    for _evento in (ev_enviar, ev_submit, ev_confirmar, ev_cancelar, ev_rec_add):
        _evento.then(wishlist_refresh, inputs=[], outputs=wl_outputs)

# Lançar app
if __name__ == "__main__":
    demo.launch(
        server_name=config.SERVER_NAME,
        server_port=config.SERVER_PORT,
        theme=gr.themes.Soft(),
        share=False,
    )
