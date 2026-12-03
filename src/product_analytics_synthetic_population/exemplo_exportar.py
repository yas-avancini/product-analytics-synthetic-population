"""Exporta a loja de exemplo (modelo interno, usuário × mês) como eventos no formato de ferramentas reais.

Serve para experimentar sem dados próprios e para testar o importador com a resposta certa conhecida:
importar o export e converter tem de devolver as mesmas contagens do modelo interno.

Formatos (nomes de colunas e eventos como nos exports das ferramentas):
- mixpanel: JSON por linha, {"event", "properties": {"distinct_id", "time" (s), "$device_type",
  "mp_country_code", "utm_medium", "$session_id", "amount"}}; eventos "Product Viewed", "Product Added",
  "Checkout Started", "Order Completed".
- amplitude: CSV com user_id, event_type, event_time ("AAAA-MM-DD HH:MM:SS"), session_id, device_type,
  country, utm_medium, revenue; eventos "view product", "add to cart", "start checkout", "complete order".
- ga4: CSV com user_pseudo_id, event_name, event_timestamp (µs), ga_session_id, device.category,
  geo.country, traffic_source.medium, ecommerce.purchase_revenue; eventos do e-commerce do GA4.
- estranho: CSV com nomes que as regras não reconhecem (o assistente da IDE informa o mapa).
"""

from __future__ import annotations

import csv
import json
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ETAPAS = ["view_item", "add_to_cart", "begin_checkout", "purchase"]
NOMES = {
    "mixpanel": ["Product Viewed", "Product Added", "Checkout Started", "Order Completed"],
    "amplitude": ["view product", "add to cart", "start checkout", "complete order"],
    "ga4": ETAPAS,
    "estranho": ["pdp_hit", "bag_put", "chk_go", "ord_ok"],
}


def _eventos(caminho_modelo: Path, semente: int):
    """Gera (usuario, quando, nome_interno, sessao, receita, canal, dispositivo, pais) a partir do modelo interno."""
    rng = random.Random(semente)
    with open(caminho_modelo, newline="", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            ano, mes = map(int, l["mes"].split("-"))
            dias_mes = ((date(ano + (mes == 12), mes % 12 + 1, 1)) - date(ano, mes, 1)).days
            primeiro_dia = date.fromisoformat(l["primeira_visita"]).day if l["primeira_visita"][:7] == l["mes"] else 1
            sessoes = int(l["sessoes"])
            ids_sessao = [f"{l['user_pseudo_id']}-{l['mes']}-{k}" for k in range(sessoes)]
            dia_sessao = {s: rng.randint(primeiro_dia, dias_mes) for s in ids_sessao}
            dia_sessao[ids_sessao[0]] = primeiro_dia  # a primeira sessão cai no dia da primeira visita
            fixos = (l["canal"], l["dispositivo"], l["pais"])
            compras = int(l["purchase"])
            receita_cada = float(l["receita"]) / compras if compras else 0.0
            for s in ids_sessao:  # uma visualização de página por sessão
                quando = datetime(ano, mes, dia_sessao[s], rng.randint(0, 23), rng.randint(0, 59), tzinfo=timezone.utc)
                yield l["user_pseudo_id"], quando, "session_start", s, 0.0, *fixos
            for etapa in ETAPAS:
                for _ in range(int(l[etapa])):
                    s = rng.choice(ids_sessao)
                    quando = datetime(ano, mes, dia_sessao[s], rng.randint(0, 23), rng.randint(0, 59), tzinfo=timezone.utc)
                    yield (l["user_pseudo_id"], quando, etapa, s, receita_cada if etapa == "purchase" else 0.0, *fixos)


def exportar(caminho_modelo: str | Path, formato: str, destino: str | Path, semente: int = 0) -> Path:
    destino = Path(destino)
    mapa_nome = dict(zip(ETAPAS, NOMES[formato]))
    mapa_nome["session_start"] = {"mixpanel": "$mp_web_page_view", "amplitude": "[Amplitude] Page Viewed",
                                  "ga4": "page_view", "estranho": "pg"}[formato]
    eventos = _eventos(Path(caminho_modelo), semente)
    if formato == "mixpanel":
        with open(destino, "w", encoding="utf-8") as f:
            for uid, quando, etapa, s, receita, canal, disp, pais in eventos:
                props = {"distinct_id": uid, "time": int(quando.timestamp()), "$device_type": disp,
                         "mp_country_code": pais, "utm_medium": canal, "$session_id": s}
                if receita:
                    props["amount"] = round(receita, 2)
                f.write(json.dumps({"event": mapa_nome[etapa], "properties": props}) + "\n")
        return destino
    colunas = {
        "amplitude": ["user_id", "event_type", "event_time", "session_id", "device_type", "country", "utm_medium", "revenue"],
        "ga4": ["user_pseudo_id", "event_name", "event_timestamp", "ga_session_id", "device.category", "geo.country",
                "traffic_source.medium", "ecommerce.purchase_revenue"],
        "estranho": ["cliente_ref", "acao", "quando", "visita", "aparelho", "local", "origem", "grana"],
    }[formato]
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(colunas)
        for uid, quando, etapa, s, receita, canal, disp, pais in eventos:
            if formato == "ga4":
                tempo = int(quando.timestamp() * 1_000_000)
            elif formato == "estranho":
                tempo = quando.strftime("%d/%m/%Y %H:%M:%S")
            else:
                tempo = quando.strftime("%Y-%m-%d %H:%M:%S")
            w.writerow([uid, mapa_nome[etapa], tempo, s, disp, pais, canal, f"{receita:.2f}" if receita else ""])
    return destino
