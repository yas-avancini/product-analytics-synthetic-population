"""As três ferramentas, sem MCP: inspecionar o export, gerar a população e criar um export de exemplo.

Tudo roda na máquina de quem usa. O arquivo não sai dela: o assistente da IDE vê só a amostra
mascarada que `inspecionar` devolve, e a população e o relatório são gravados numa pasta local.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from product_analytics_synthetic_population.esquema import validar_modelo
from product_analytics_synthetic_population.importacao import (
    CAMPOS, ETAPAS, converter, descobrir_mapa, ler_data, mapa_de_dict, mascarar, valores_por_coluna,
)
from product_analytics_synthetic_population.populacao import escrever_csv, gerar_populacao, perfis_de_usuarios, tamanho

MIN_USUARIOS = 500
MAX_POPULACAO = 100_000
N_AMOSTRA_ASSISTENTE = 8
LOJA_EXEMPLO = Path(__file__).parent / "loja_exemplo.json"


def _arquivo(caminho: str) -> Path:
    p = Path(caminho).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {p}")
    return p


def _mapa_publico(mapa) -> dict:
    """O mapa no mesmo formato que `gerar_populacao` aceita de volta."""
    if mapa.formato == "interno":
        return {"formato": "interno"}
    return {**{c: getattr(mapa, c) for c in CAMPOS}, "eventos": {e: mapa.eventos.get(e, []) for e in ETAPAS}}


def inspecionar(caminho: str) -> dict:
    """Como o export foi entendido pelas regras, com uma amostra mascarada para o assistente completar."""
    arquivo = _arquivo(caminho)
    mapa, amostra = descobrir_mapa(arquivo)
    falta = mapa.faltando()
    saida = {
        "arquivo": str(arquivo),
        "formato_arquivo": amostra.formato,
        "colunas": amostra.colunas,
        "mapa_sugerido": _mapa_publico(mapa),
        "faltando": falta,
        "pronto_para_gerar": not falta,
    }
    if mapa.formato == "interno":
        saida["observacao"] = "O arquivo já está no modelo interno (uma linha por usuário e mês)."
        return saida
    comuns = valores_por_coluna(arquivo)
    amostra.linhas = amostra.linhas[:N_AMOSTRA_ASSISTENTE]
    saida["amostra_mascarada"] = mascarar(amostra, _colunas_de_id(amostra, comuns, mapa.usuario))
    saida["valores_comuns_por_coluna"] = {c: v[:25] for c, v in comuns.items()}
    saida["proximo_passo"] = (
        "Pronto: chame gerar_populacao com este caminho." if not falta else
        "Complete o mapa olhando colunas, amostra e valores comuns, e chame gerar_populacao com mapa="
        "{usuario, data, evento, sessao, receita, canal, dispositivo, pais, eventos: {view_item, add_to_cart, "
        "begin_checkout, purchase}}. Use só nomes de coluna e de evento que aparecem aqui. Obrigatórios: usuário, "
        "data, evento e o evento de compra."
    )
    return saida


NOMES_PESSOAIS = re.compile(r"(cpf|cnpj|rg|document|doc_|phone|telefone|celular|whats|mobile_number|e?-?mail|"
                            r"nome|name|endere|address|cep|zip|ip_?addr|^ip$)", re.I)


def _parece_documento(texto: str) -> bool:
    """CPF, CNPJ, telefone: 8 dígitos ou mais, sem letras, com ou sem pontuação, e que não é data."""
    return (not re.search(r"[A-Za-z]", texto) and len(re.sub(r"\D", "", texto)) >= 8
            and not re.fullmatch(r"\d+[.,]\d{1,2}", texto) and ler_data(texto) is None)


def _parece_id(valor) -> bool:
    """Texto que não é data nem número curto (receita, contagem): tratado como identificador."""
    texto = str(valor).strip()
    if not texto:
        return False
    if _parece_documento(texto):
        return True
    if ler_data(texto) is not None:
        return False
    try:
        float(texto.replace(",", "."))
        return len(texto) > 12
    except ValueError:
        return True


def _colunas_de_id(amostra, comuns: dict, usuario: str | None) -> list[str]:
    """Colunas mascaradas na amostra: a de usuário, as com nome de id ou de dado pessoal, as com documento ou
    telefone em algum valor e as de muitos valores com cara de id."""
    saida = {usuario} if usuario else set()
    for c in amostra.colunas:
        if c.lower().endswith(("id", "uuid", "ref")) or NOMES_PESSOAIS.search(c):
            saida.add(c)
        else:
            valores = [str(l.get(c)).strip() for l in amostra.linhas if l.get(c) not in (None, "")]
            if any(_parece_documento(v) for v in valores) or (c not in comuns and any(_parece_id(v) for v in valores)):
                saida.add(c)
    return sorted(saida)


def _pasta_saida(arquivo: Path, saida: str | None) -> Path:
    pasta = Path(saida).expanduser().resolve() if saida else arquivo.parent / f"populacao_sintetica_{arquivo.stem}"
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def gerar(caminho: str, mapa: dict | None = None, n: int = 2000, saida: str | None = None, semente: int = 0) -> dict:
    """Converte o export, gera a população, confere fidelidade e privacidade e grava tudo numa pasta local."""
    inicio = time.time()
    arquivo = _arquivo(caminho)
    if not 100 <= n <= MAX_POPULACAO:
        return {"ok": False, "erro": f"n precisa estar entre 100 e {MAX_POPULACAO}."}
    base, _ = descobrir_mapa(arquivo)
    avisos: list[str] = []
    if mapa and mapa.get("formato") != "interno" and base.formato != "interno":
        base, avisos = mapa_de_dict(mapa, arquivo, base)
    falta = base.faltando()
    if falta:
        return {"ok": False, "erro": "Não identifiquei no arquivo: " + ", ".join(falta) + ".", "avisos_mapa": avisos,
                "proximo_passo": "Chame inspecionar_export e informe o mapa que falta."}

    with tempfile.TemporaryDirectory() as tmp:
        modelo = Path(tmp) / "modelo.csv"
        conversao = converter(arquivo, base, modelo)
        v = validar_modelo(modelo)
        if not v["ok"]:
            return {"ok": False, "erro": "Depois de converter, os dados ficaram incompletos.", "problemas": v["problemas"],
                    "avisos_mapa": avisos}
        perfis = perfis_de_usuarios(modelo)
    n_reais = tamanho(perfis)
    if n_reais < MIN_USUARIOS:
        return {"ok": False, "erro": f"Só {n_reais} usuários no arquivo. São precisos pelo menos {MIN_USUARIOS} para "
                "aprender o comportamento sem copiar ninguém."}

    r = gerar_populacao(perfis, n, semente)
    pasta = _pasta_saida(arquivo, saida)
    csv_saida = pasta / "populacao_sintetica.csv"
    escrever_csv(r["populacao"], csv_saida)
    partes_sint = _partes(r["populacao"]["segmento"])
    relatorio = {
        "arquivo": str(arquivo), "n_usuarios_reais": n_reais, "n_sinteticos": n, "semente": semente,
        "mapa": _mapa_publico(base), "origem_mapa": base.origem, "avisos_mapa": avisos,
        "linhas_ignoradas": (conversao.get("linhas_sem_data") or 0) + (conversao.get("linhas_sem_usuario") or 0),
        "segmentos": r["segmentos"], "segmentos_na_populacao": partes_sint,
        "segmentacao": r["segmentacao"].resumo(), "fidelidade": r["fidelidade"], "privacidade": r["privacidade"],
    }
    (pasta / "relatorio.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False, default=_json), encoding="utf-8")
    md = relatorio_md(relatorio)
    (pasta / "relatorio.md").write_text(md, encoding="utf-8")
    return {
        "ok": True, "privacidade": relatorio["privacidade"]["status"], "segundos": round(time.time() - inicio, 1),
        "arquivos": {"populacao": str(csv_saida), "relatorio": str(pasta / "relatorio.md"),
                     "relatorio_json": str(pasta / "relatorio.json")},
        "resumo": md,
    }


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _partes(rotulos: np.ndarray) -> list[dict]:
    nomes, contagem = np.unique(rotulos, return_counts=True)
    ordem = np.argsort(-contagem)
    return [{"segmento": str(nomes[i]), "parte": round(float(contagem[i] / len(rotulos)), 4)} for i in ordem]


TITULOS = {"fiel": "fiel", "infiel": "não fiel", "inconclusivo": "inconclusiva"}
ZONAS = {"equivalente": "igual", "inconclusivo": "inconclusivo", "diferente": "diferente"}


def _nome(x: dict) -> str:
    return x.get("par") or (f"{x['coluna']} = {x['categoria']}" if "categoria" in x else f"{x['coluna']} (distribuição)")


def _linha_privacidade(priv: dict) -> str:
    """Informação, não trava: a resposta sai sempre. Só a reprovação vira alerta."""
    if priv["status"] == "ok":
        return "**Privacidade: ok.** Nenhum gêmeo ficou mais perto dos usuários reais do que usuários reais novos ficariam."
    if priv["status"] == "inconclusiva":
        return ("**Privacidade: sem amostra suficiente para conclusões.** É o normal em bases com menos de ~20 mil "
                "usuários (detalhe em relatorio.json).")
    return ("**Atenção: alguns gêmeos ficaram perto demais de usuários reais.** Evite compartilhar esta população "
            "fora da sua máquina (detalhe em relatorio.json).")


def relatorio_md(r: dict) -> str:
    fid, priv = r["fidelidade"], r["privacidade"]
    c = fid["contagem"]
    linhas = [
        f"# População sintética: {r['n_sinteticos']:,} usuários a partir de {r['n_usuarios_reais']:,} reais".replace(",", "."),
        "",
        f"**Fidelidade: {TITULOS[fid['veredito']]}.** Comparada com usuários reais que o gerador não viu: "
        f"{c['equivalente']} comparações iguais dentro da margem, {c['inconclusivo']} inconclusivas, {c['diferente']} diferentes.",
        "",
        _linha_privacidade(priv),
        "",
        "## Segmentos de comportamento",
        "",
        "| Segmento | Reais | Sintéticos | Zona |",
        "| --- | --- | --- | --- |",
    ]
    for s in r["segmentos"]:
        linhas.append(f"| {s['segmento']} | {100 * s['real']:.1f}% | {100 * s['sintetico']:.1f}% | {ZONAS[s['zona']]} |")
    todas = fid["categorias"] + fid["numericas"] + fid["correlacoes"]
    diferentes = [x for x in todas if x["zona"] == "diferente"]
    if diferentes:
        linhas += ["", "## Onde a população ficou diferente", "",
                   "| Comparação | Diferença | IC 90% |", "| --- | --- | --- |"]
        for x in diferentes:
            linhas.append(f"| {_nome(x)} | {x.get('diferenca_pp', x.get('ks', x.get('diferenca')))} | "
                          f"{x['ic90'][0]} a {x['ic90'][1]} |")
    inconclusivas = [_nome(x) for x in todas if x["zona"] == "inconclusivo"]
    if inconclusivas:
        linhas += ["", "Inconclusivas (detalhe em relatorio.json): " + ", ".join(inconclusivas) + "."]
    linhas += [
        "",
        f"Margens fixadas antes dos dados: ±{fid['margens']['proporcao_pp']:g} p.p. por categoria, KS ≤ {fid['margens']['ks']:g} "
        f"nas contagens, ±{fid['margens']['correlacao']:g} nas correlações; intervalo de 90%. Inconclusivo não quer dizer "
        "igual: a amostra não basta para afirmar.",
    ]
    if r["linhas_ignoradas"]:
        linhas.append(f"\n{r['linhas_ignoradas']:,} linhas sem usuário ou sem data ficaram de fora.".replace(",", "."))
    if r["avisos_mapa"]:
        linhas += ["", "Avisos do mapa: " + "; ".join(r["avisos_mapa"]) + "."]
    return "\n".join(linhas) + "\n"


def criar_exemplo(destino: str, formato: str = "amplitude", n_usuarios: int = 5000, semente: int = 7) -> dict:
    """Export de eventos de uma loja on-line fictícia, para testar sem dados próprios."""
    import csv

    from product_analytics_synthetic_population.esquema import COLUNAS_GA4
    from product_analytics_synthetic_population.exemplo_exportar import NOMES, exportar
    from product_analytics_synthetic_population.exemplo_ga4 import gerar_usuarios, linhas_csv

    if formato not in NOMES:
        return {"ok": False, "erro": "formato precisa ser um de: " + ", ".join(NOMES) + "."}
    if not MIN_USUARIOS <= n_usuarios <= 50_000:
        return {"ok": False, "erro": f"n_usuarios precisa estar entre {MIN_USUARIOS} e 50000."}
    cfg = json.loads(LOJA_EXEMPLO.read_text(encoding="utf-8"))
    cfg["n_usuarios"] = n_usuarios
    extensao = ".jsonl" if formato == "mixpanel" else ".csv"
    destino_p = Path(destino).expanduser().resolve()
    if destino_p.is_dir() or not destino_p.suffix:
        pasta, nome = destino_p, f"export_{formato}_exemplo"
        destino_p = pasta / f"{nome}{extensao}"
        k = 2
        while destino_p.exists():  # nunca sobrescreve: export_x_exemplo_2.csv, _3…
            destino_p, k = pasta / f"{nome}_{k}{extensao}", k + 1
    elif destino_p.suffix.lower() != extensao:
        return {"ok": False, "erro": f"Para o formato {formato}, o arquivo precisa terminar em {extensao}."}
    elif destino_p.exists():
        return {"ok": False, "erro": f"{destino_p} já existe. Escolha outro nome ou uma pasta; nada foi sobrescrito."}
    destino_p.parent.mkdir(parents=True, exist_ok=True)
    u = gerar_usuarios(cfg, np.random.default_rng(semente))
    with tempfile.TemporaryDirectory() as tmp:
        modelo = Path(tmp) / "modelo.csv"
        with open(modelo, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUNAS_GA4)
            w.writeheader()
            w.writerows(linhas_csv(u))
        exportar(modelo, formato, destino_p, semente)
    return {"ok": True, "arquivo": str(destino_p), "formato": formato, "n_usuarios": n_usuarios,
            "proximo_passo": "Chame inspecionar_export ou gerar_populacao com este caminho."}
