"""Dar corpo aos gêmeos estatísticos: um LLM responde a uma situação ou pergunta no lugar de cada um.

Para cada segmento, sorteia alguns gêmeos da população sintética. Cada gêmeo vira um prompt próprio com
o perfil do segmento e os números dele (sessões, funil, receita, canal, dispositivo, país), e responde
em primeira pessoa. O resultado total pesa cada segmento pela parte dele na população.

De onde vem cada coisa: **quem** responde vem dos dados (conferido pela fidelidade); **como** responde
vem do LLM, do que ele sabe sobre pessoas em geral. Essa parte não é validada aqui: LLMs no papel de
usuários tendem a ser otimistas, pouco variados e estereotipados. O resultado serve para explorar e
priorizar, não para decidir.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from product_analytics_synthetic_population.esquema import FUNIL

MODELO_PADRAO = "claude-opus-5-5"
PRECO_POR_MTOK = {  # entrada, saída (US$ por milhão de tokens)
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
MAX_CHAMADAS = 150
PARALELO = 6
AVISO = ("Quem responde vem dos seus dados; como responde vem do LLM e não foi validado contra pessoas reais. "
         "Use para explorar e priorizar, não para decidir.")

SISTEMA = (
    "Você dá voz a um usuário real de uma loja on-line, descrito por números de comportamento. Responda em primeira "
    "pessoa, em português, como essa pessoa responderia de verdade, e não como um assistente prestativo. Pessoas "
    "reais costumam ser indiferentes, desconfiadas, distraídas ou sem dinheiro; muitas diriam não. Deixe o "
    "comportamento descrito pesar mais que a simpatia pela ideia: quem nunca compra não vira comprador por causa de "
    "uma frase. Não invente fatos sobre a loja além do que foi dito."
)
NOMES_FUNIL = {"view_item": "viu produto", "add_to_cart": "pôs no carrinho", "begin_checkout": "iniciou checkout",
               "purchase": "comprou"}


# --------------------------------------------------------------------------------------------------
# População
# --------------------------------------------------------------------------------------------------


def ler_populacao(caminho: str | Path) -> list[dict]:
    with open(caminho, newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    if not linhas or "segmento" not in linhas[0]:
        raise ValueError("Use o populacao_sintetica.csv gravado por gerar_populacao (falta a coluna segmento).")
    return linhas


def perfil_segmento(linhas: list[dict]) -> dict:
    n = len(linhas)
    meses = np.maximum([int(l["meses_ativos"]) for l in linhas], 1)

    def top(col):
        c = Counter(l[col] for l in linhas)
        return {k: round(v / n, 2) for k, v in c.most_common(3)}

    return {
        "meses_ativos": round(float(np.mean(meses)), 1),
        "sessoes_por_mes": round(float(np.mean([int(l["sessoes"]) for l in linhas] / meses)), 1),
        "funil": {e: round(sum(int(l[e]) > 0 for l in linhas) / n, 2) for e in FUNIL},
        "receita_media": round(float(np.mean([float(l["receita"]) for l in linhas])), 2),
        "canais": top("canal"), "dispositivos": top("dispositivo"), "paises": top("pais"),
    }


def _texto_perfil(nome: str, parte: float, p: dict) -> str:
    funil = ", ".join(f"{100 * v:.0f}% {NOMES_FUNIL[e]}" for e, v in p["funil"].items())
    canais = ", ".join(f"{k} {100 * v:.0f}%" for k, v in p["canais"].items())
    disp = ", ".join(f"{k} {100 * v:.0f}%" for k, v in p["dispositivos"].items())
    return (f"Grupo: {nome} ({100 * parte:.0f}% dos usuários). Em média {p['meses_ativos']} meses ativos e "
            f"{p['sessoes_por_mes']} sessões por mês. Funil do grupo: {funil}. Receita média: {p['receita_media']:.2f}. "
            f"Canais: {canais}. Dispositivos: {disp}.")


def _texto_gemeo(g: dict) -> str:
    funil = ", ".join(f"{NOMES_FUNIL[e]} {g[e]}×" for e in FUNIL)
    return (f"Você: chegou por {g['canal']}, usa {g['dispositivo']}, mora em {g['pais']}. Em {g['meses_ativos']} "
            f"meses ativos fez {g['sessoes']} sessões; {funil}; gastou {float(g['receita']):.2f} no total.")


# --------------------------------------------------------------------------------------------------
# Chamada ao LLM
# --------------------------------------------------------------------------------------------------


def _esquema(opcoes: list[str] | None) -> dict:
    resposta = {"type": "string", "enum": opcoes} if opcoes else {"type": "string"}
    return {
        "type": "object",
        "properties": {"resposta": resposta, "intencao_0a10": {"type": "integer"}, "motivo": {"type": "string"}},
        "required": ["resposta", "intencao_0a10", "motivo"],
        "additionalProperties": False,
    }


def _custo(modelo: str, uso) -> float:
    entrada, saida = PRECO_POR_MTOK.get(modelo, PRECO_POR_MTOK[MODELO_PADRAO])
    return (uso.input_tokens * entrada + uso.output_tokens * saida) / 1e6


def _perguntar_gemeo(cliente, modelo: str, perfil: str, gemeo: dict, pergunta: str, contexto: str | None,
                     opcoes: list[str] | None) -> dict:
    partes = [perfil, _texto_gemeo(gemeo)]
    if contexto:
        partes.append(f"Situação: {contexto}")
    partes.append(f"Pergunta: {pergunta}")
    if opcoes:
        partes.append("Escolha uma destas respostas: " + " | ".join(opcoes))
    else:
        partes.append("Responda em poucas palavras.")
    partes.append("Dê também sua intenção de 0 (nenhuma) a 10 (certeza) e o motivo em uma frase, em primeira pessoa.")
    resposta = cliente.beta.messages.create(
        model=modelo,
        max_tokens=16000,
        system=SISTEMA,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # se o modelo recusar, a API repete no modelo de reserva
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _esquema(opcoes)}},
        messages=[{"role": "user", "content": "\n\n".join(partes)}],
    )
    custo = _custo(modelo, resposta.usage)
    if resposta.stop_reason == "refusal":
        return {"falha": "recusa", "custo": custo}
    texto = next((b.text for b in resposta.content if b.type == "text"), None)
    if texto is None or resposta.stop_reason == "max_tokens":
        return {"falha": f"sem resposta ({resposta.stop_reason})", "custo": custo}
    dados = json.loads(texto)
    return {"resposta": str(dados["resposta"]).strip(), "intencao": int(np.clip(dados["intencao_0a10"], 0, 10)),
            "motivo": str(dados["motivo"]).strip(), "custo": custo}


def _seguro(*args) -> dict:
    import anthropic

    try:
        return _perguntar_gemeo(*args)
    except (anthropic.APIStatusError, anthropic.APIConnectionError, json.JSONDecodeError, KeyError, ValueError) as erro:
        return {"falha": f"{type(erro).__name__}: {erro}"[:200]}


def cliente_anthropic(modelo: str = MODELO_PADRAO):
    """Cliente com a chave colada na página, ou com as credenciais do ambiente. Devolve (cliente, problema)."""
    import anthropic

    from product_analytics_synthetic_population import credencial

    chave = credencial.ler()
    try:
        cliente = anthropic.Anthropic(api_key=chave, max_retries=2) if chave else anthropic.Anthropic(max_retries=2)
        cliente.models.retrieve(modelo)  # confere a chave sem gastar tokens
    except anthropic.AuthenticationError:
        return None, "sem_chave" if not chave else "chave_recusada"
    except anthropic.PermissionDeniedError:
        return None, f"A chave não tem acesso ao modelo {modelo}."
    except anthropic.NotFoundError:
        return None, f"O modelo {modelo} não está disponível para esta chave."
    except (anthropic.APIStatusError, anthropic.APIConnectionError):
        return None, "Não consegui falar com a Anthropic agora. Tente de novo em instantes."
    except (anthropic.AnthropicError, TypeError):  # nenhuma credencial: o SDK só reclama ao montar o pedido
        return None, "sem_chave"
    return cliente, None


# --------------------------------------------------------------------------------------------------
# Pergunta à população
# --------------------------------------------------------------------------------------------------


def perguntar(cliente, populacao: str | Path, pergunta: str, contexto: str | None = None,
              opcoes: list[str] | None = None, gemeos_por_segmento: int = 5, segmentos: list[str] | None = None,
              modelo: str = MODELO_PADRAO, semente: int = 0) -> dict:
    pergunta = pergunta.strip()
    if not pergunta:
        return {"ok": False, "erro": "Escreva a pergunta."}
    opcoes = [o.strip() for o in opcoes or [] if o and o.strip()] or None
    if opcoes and len(opcoes) < 2:
        return {"ok": False, "erro": "Dê pelo menos duas opções, ou nenhuma para resposta livre."}
    bloqueio = _privacidade_bloqueia(Path(populacao))
    if bloqueio:
        return {"ok": False, "erro": bloqueio}
    linhas = ler_populacao(populacao)
    por_seg: dict[str, list[dict]] = defaultdict(list)
    for l in linhas:
        por_seg[l["segmento"]].append(l)
    if segmentos:
        desconhecidos = [s for s in segmentos if s not in por_seg]
        if desconhecidos:
            return {"ok": False, "erro": "Segmentos que não existem: " + ", ".join(desconhecidos) + ".",
                    "segmentos_disponiveis": sorted(por_seg)}
        por_seg = {s: por_seg[s] for s in segmentos}
    if not 1 <= gemeos_por_segmento <= 20 or gemeos_por_segmento * len(por_seg) > MAX_CHAMADAS:
        return {"ok": False, "erro": f"Até 20 gêmeos por segmento e {MAX_CHAMADAS} no total."}

    total = sum(len(v) for v in por_seg.values())
    rng = np.random.default_rng(semente)
    tarefas, info = [], {}
    for nome, gente in sorted(por_seg.items(), key=lambda kv: -len(kv[1])):
        parte = len(gente) / len(linhas)
        info[nome] = {"parte": parte, "peso": len(gente) / total}
        texto = _texto_perfil(nome, parte, perfil_segmento(gente))
        for i in rng.choice(len(gente), size=min(gemeos_por_segmento, len(gente)), replace=False):
            ordem = [str(o) for o in rng.permutation(opcoes)] if opcoes else None  # ordem das opções muda por gêmeo
            tarefas.append((nome, gente[i], (cliente, modelo, texto, gente[i], pergunta, contexto, ordem)))
    with ThreadPoolExecutor(PARALELO) as pool:
        respostas = list(pool.map(lambda t: _seguro(*t[2]), tarefas))

    resultado = _agregar(tarefas, respostas, info, opcoes)
    resultado.update({
        "ok": True, "pergunta": pergunta, "contexto": contexto, "opcoes": opcoes, "modelo": modelo,
        "gemeos_por_segmento": gemeos_por_segmento, "populacao": str(Path(populacao).resolve()),
        "custo_usd": round(sum(r.get("custo", 0.0) for r in respostas), 4), "aviso": AVISO,
    })
    resultado["resumo"] = resumo_md(resultado)
    resultado["arquivos"] = _gravar(resultado, Path(populacao).resolve().parent)
    return resultado


def _privacidade_bloqueia(populacao: Path) -> str | None:
    """Só pergunta a populações com a conferência de privacidade aprovada (relatorio.json ao lado do CSV)."""
    relatorio = populacao.resolve().parent / "relatorio.json"
    if not relatorio.exists():
        return ("Não achei o relatorio.json ao lado da população. Use a pasta gravada por gerar_populacao: sem a "
                "conferência de privacidade, os gêmeos não vão para a API.")
    status = json.loads(relatorio.read_text(encoding="utf-8")).get("privacidade", {}).get("status")
    if status != "ok":
        return (f"A privacidade desta população não foi aprovada ({status}): algum gêmeo pode estar perto demais de um "
                "usuário real, então os dados não vão para a API. Gere de novo com mais usuários no export.")
    return None


def _agregar(tarefas, respostas, info, opcoes) -> dict:
    grupos: dict[str, list] = defaultdict(list)
    falhas: dict[str, list] = defaultdict(list)
    for (nome, gemeo, _), r in zip(tarefas, respostas):
        if "falha" in r:
            falhas[nome].append(r["falha"])
        else:
            grupos[nome].append({**r, "gemeo": gemeo["user_pseudo_id"]})
    por_segmento, dist_total, intencao_total, peso_ok = [], Counter(), 0.0, 0.0
    for nome, i in info.items():
        rs = grupos.get(nome, [])
        dist = Counter(r["resposta"] for r in rs)
        item = {
            "segmento": nome, "parte": round(i["parte"], 4), "n_respostas": len(rs),
            "distribuicao": {k: round(v / len(rs), 3) for k, v in dist.most_common()} if rs else {},
            "intencao_media": round(float(np.mean([r["intencao"] for r in rs])), 1) if rs else None,
            "falas": [{"gemeo": r["gemeo"], "resposta": r["resposta"], "intencao": r["intencao"], "motivo": r["motivo"]}
                      for r in rs],
            "falhas": falhas.get(nome, []),
        }
        por_segmento.append(item)
        if rs:
            peso_ok += i["peso"]
            intencao_total += i["peso"] * item["intencao_media"]
            for k, v in item["distribuicao"].items():
                dist_total[k] += i["peso"] * v
    if peso_ok:
        dist_total = {k: round(v / peso_ok, 3) for k, v in sorted(dist_total.items(), key=lambda kv: -kv[1])}
    return {
        "total": {"distribuicao": dict(dist_total) if peso_ok else {},
                  "intencao_media": round(intencao_total / peso_ok, 1) if peso_ok else None,
                  "n_respostas": sum(len(v) for v in grupos.values()),
                  "n_falhas": sum(len(v) for v in falhas.values())},
        "por_segmento": por_segmento,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def resumo_md(r: dict) -> str:
    t = r["total"]
    linhas = [f"# {r['pergunta']}", ""]
    if r.get("contexto"):
        linhas += [f"Situação: {r['contexto']}", ""]
    if t["distribuicao"]:
        dist = "; ".join(f"{k} {_pct(v)}" for k, v in t["distribuicao"].items())
        linhas.append(f"**População (pesada pela parte de cada segmento):** {dist}" if r["opcoes"] else
                      "**População (pesada pela parte de cada segmento):** respostas livres, ver falas abaixo.")
    linhas += [f"Intenção média: {t['intencao_media']} de 10, em {t['n_respostas']} gêmeos.", "",
               "| Segmento | Parte | Intenção (0–10) | Respostas |", "| --- | --- | --- | --- |"]
    for s in r["por_segmento"]:
        dist = "; ".join(f"{k} {_pct(v)}" for k, v in s["distribuicao"].items()) if r["opcoes"] else f"{s['n_respostas']} livres"
        intencao = "—" if s["intencao_media"] is None else s["intencao_media"]
        linhas.append(f"| {s['segmento']} | {_pct(s['parte'])} | {intencao} | {dist or '—'} |")
    linhas += ["", "## Falas dos gêmeos", ""]
    for s in r["por_segmento"]:
        for f in s["falas"][:2]:
            linhas.append(f"- **{s['segmento']}** ({f['resposta']}, {f['intencao']}/10): \"{f['motivo']}\"")
    linhas += ["", f"{r['gemeos_por_segmento']} gêmeos por segmento: com tão poucos, diferenças pequenas entre "
               "segmentos são ruído.", f"Custo: US$ {r['custo_usd']:.3f} ({r['modelo']}).", "", f"_{AVISO}_"]
    if t["n_falhas"]:
        linhas.insert(-2, f"{t['n_falhas']} respostas falharam e ficaram de fora (ver o .json).")
    return "\n".join(linhas) + "\n"


def _gravar(r: dict, pasta: Path) -> dict:
    nome = re.sub(r"[^a-z0-9]+", "_", r["pergunta"].lower())[:40].strip("_") or "pergunta"
    base = pasta / "perguntas" / f"{datetime.now():%Y%m%d-%H%M%S}_{nome}"
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".md").write_text(r["resumo"], encoding="utf-8")
    dados = {k: v for k, v in r.items() if k != "resumo"}
    base.with_suffix(".json").write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"resumo": str(base.with_suffix(".md")), "json": str(base.with_suffix(".json"))}
