"""Importação de dados de qualquer product analytics.

O arquivo chega no formato da ferramenta de quem testa (CSV ou JSON; uma linha por evento, como nos
exports de GA4, Mixpanel, Amplitude, PostHog e Heap). Em três passos:

1. `ler_amostra`: detecta o formato e lê o cabeçalho, 20 linhas e os nomes de evento mais comuns.
2. Um **mapa** diz qual coluna é o usuário, a data, o evento, a sessão, a receita, o canal, o
   dispositivo e o país, e quais eventos equivalem a ver produto, carrinho, checkout e compra. O mapa
   vem das regras (`mapa_por_regras`, nomes comuns) ou do assistente da IDE (`mapa_de_dict`): ele lê a
   amostra mascarada (ids e e-mails trocados por marcadores) e devolve o mapa, que o código confere
   contra as colunas e os eventos que existem de fato no arquivo.
3. `converter`: o código (não o LLM) aplica o mapa ao arquivo inteiro e escreve o modelo
   interno: uma linha por usuário e mês (`esquema.COLUNAS_GA4`).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from product_analytics_synthetic_population.esquema import COLUNAS_GA4, FUNIL

N_AMOSTRA = 20
N_EVENTOS = 60
ETAPAS = FUNIL  # view_item, add_to_cart, begin_checkout, purchase


# --------------------------------------------------------------------------------------------------
# Leitura
# --------------------------------------------------------------------------------------------------


def _achatar(obj: dict, prefixo: str = "") -> dict:
    """{"properties": {"amount": 10}} -> {"properties.amount": 10} (um nível de aninhamento por vez)."""
    saida = {}
    for k, v in obj.items():
        chave = f"{prefixo}{k}"
        if isinstance(v, dict):
            saida.update(_achatar(v, chave + "."))
        else:
            saida[chave] = v
    return saida


def _formato(caminho: Path) -> str:
    with open(caminho, "rb") as f:
        inicio = f.read(4096).lstrip()
    if inicio.startswith(b"["):
        return "json"
    if inicio.startswith(b"{"):
        return "jsonl"
    return "csv"


def linhas(caminho: str | Path):
    """Itera o arquivo inteiro como dicionários achatados."""
    caminho = Path(caminho)
    formato = _formato(caminho)
    if formato == "json":
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        for item in dados if isinstance(dados, list) else []:
            if isinstance(item, dict):
                yield _achatar(item)
    elif formato == "jsonl":
        with open(caminho, encoding="utf-8") as f:
            for linha in f:
                if linha.strip():
                    item = json.loads(linha)
                    if isinstance(item, dict):
                        yield _achatar(item)
    else:
        with open(caminho, newline="", encoding="utf-8-sig") as f:
            amostra = f.read(8192)
            f.seek(0)
            try:
                dialeto = csv.Sniffer().sniff(amostra, delimiters=",;\t|")
            except csv.Error:
                dialeto = csv.excel
            yield from csv.DictReader(f, dialect=dialeto)


@dataclass
class Amostra:
    formato: str
    colunas: list
    linhas: list  # as primeiras N_AMOSTRA
    n_lidas: int  # linhas lidas para montar a amostra e a contagem de eventos


def ler_amostra(caminho: str | Path, max_linhas: int = 50_000) -> Amostra:
    colunas: dict = {}
    primeiras = []
    n = 0
    for linha in linhas(caminho):
        for c in linha:
            colunas.setdefault(c, None)
        if len(primeiras) < N_AMOSTRA:
            primeiras.append(linha)
        n += 1
        if n >= max_linhas:
            break
    return Amostra(_formato(Path(caminho)), list(colunas), primeiras, n)


def contar_valores(caminho: str | Path, coluna: str, limite: int = N_EVENTOS, max_linhas: int = 200_000) -> list:
    """Os valores mais comuns de uma coluna (ex.: nomes de evento), do arquivo, não só da amostra."""
    contagem: Counter = Counter()
    for i, linha in enumerate(linhas(caminho)):
        v = linha.get(coluna)
        if v not in (None, ""):
            contagem[str(v)] += 1
        if i >= max_linhas:
            break
    return [v for v, _ in contagem.most_common(limite)]


def valores_por_coluna(caminho: str | Path, max_linhas: int = 50_000, max_distintos: int = 100, top: int = 40) -> dict:
    """Valores mais comuns das colunas com poucos valores distintos (nomes de evento, canal, dispositivo).

    Colunas com muitos valores (ids, datas, números) ficam de fora, e também as que têm e-mail: é
    isso que o assistente vê do arquivo inteiro, além da amostra mascarada.
    """
    contagens: dict = defaultdict(Counter)
    descartadas: set = set()
    for i, linha in enumerate(linhas(caminho)):
        for c, v in linha.items():
            if c in descartadas or v in (None, ""):
                continue
            texto = str(v)
            if EMAIL.search(texto) or len(texto) > 80:
                descartadas.add(c)
                contagens.pop(c, None)
                continue
            contagens[c][texto] += 1
            if len(contagens[c]) > max_distintos:
                descartadas.add(c)
                contagens.pop(c, None)
        if i >= max_linhas:
            break
    return {c: [v for v, _ in cont.most_common(top)] for c, cont in contagens.items()}


# --------------------------------------------------------------------------------------------------
# Mapa
# --------------------------------------------------------------------------------------------------


@dataclass
class Mapa:
    formato: str  # "eventos" (uma linha por evento) ou "interno" (já no modelo interno)
    usuario: str | None = None
    data: str | None = None
    evento: str | None = None
    eventos: dict = field(default_factory=dict)  # etapa -> [nomes de evento]
    sessao: str | None = None
    receita: str | None = None
    canal: str | None = None
    dispositivo: str | None = None
    pais: str | None = None
    origem: str = "regras"  # regras | ide | modelo_interno

    def faltando(self) -> list[str]:
        if self.formato == "interno":
            return []
        obrigatorios = {"usuário": self.usuario, "data": self.data, "evento": self.evento}
        falta = [nome for nome, v in obrigatorios.items() if not v]
        if not self.eventos.get("purchase"):
            falta.append("evento de compra")
        return falta

    def resumo(self) -> list[dict]:
        """Como os dados foram entendidos, para mostrar a quem usa."""
        if self.formato == "interno":
            return [{"campo": "Formato", "valor": "modelo interno (uma linha por usuário e mês)"}]
        itens = [("Usuário", self.usuario), ("Data", self.data), ("Evento", self.evento), ("Sessão", self.sessao),
                 ("Receita", self.receita), ("Canal", self.canal), ("Dispositivo", self.dispositivo), ("País", self.pais)]
        saida = [{"campo": c, "valor": v} for c, v in itens if v]
        nomes = {"view_item": "Ver produto", "add_to_cart": "Carrinho", "begin_checkout": "Checkout", "purchase": "Compra"}
        for etapa in ETAPAS:
            if self.eventos.get(etapa):
                saida.append({"campo": nomes[etapa], "valor": ", ".join(self.eventos[etapa])})
        return saida


COLUNAS_COMUNS = {
    "usuario": ["user_pseudo_id", "distinct_id", "properties.distinct_id", "user_id", "userid", "amplitude_id",
                "anonymous_id", "anonymousid", "visitor_id", "person_id", "client_id", "device_id", "usuario", "id_usuario"],
    "data": ["event_timestamp", "time", "properties.time", "timestamp", "event_time", "client_event_time",
             "server_upload_time", "created_at", "event_date", "date", "data", "datetime"],
    "evento": ["event_name", "event", "event_type", "name", "action", "evento"],
    "sessao": ["ga_session_id", "session_id", "properties.$session_id", "$session_id", "sessionid", "sessao"],
    "receita": ["ecommerce.purchase_revenue", "purchase_revenue", "revenue", "properties.revenue", "properties.amount",
                "properties.$revenue", "$revenue", "amount", "value", "price", "receita", "valor"],
    "canal": ["traffic_source.medium", "traffic_source.source", "session_default_channel_group", "channel", "utm_medium",
              "properties.utm_medium", "properties.$initial_utm_medium", "medium", "source", "canal"],
    "dispositivo": ["device.category", "device_category", "device_type", "properties.$device_type", "$device_type",
                    "properties.$os", "platform", "device", "dispositivo"],
    "pais": ["geo.country", "country", "properties.mp_country_code", "mp_country_code", "properties.$geoip_country_code",
             "$geoip_country_code", "pais", "país"],
}
EVENTOS_COMUNS = {
    "view_item": ["view_item", "product viewed", "product_viewed", "viewed product", "view product", "product view",
                  "item_view", "view_product", "visualizar produto"],
    "add_to_cart": ["add_to_cart", "product added", "added to cart", "add to cart", "addtocart", "add_cart",
                    "cart_add", "adicionar ao carrinho"],
    "begin_checkout": ["begin_checkout", "checkout started", "checkout_started", "start checkout", "initiate_checkout",
                       "initiatecheckout", "checkout", "iniciar checkout"],
    "purchase": ["purchase", "order completed", "order_completed", "checkout completed", "purchase completed",
                 "completed order", "complete order", "complete purchase", "order complete", "order placed",
                 "transaction", "compra", "pedido concluído"],
}


def _normal(texto: str) -> str:
    return re.sub(r"[\s_\-]+", " ", str(texto).strip().lower())


def mapa_por_regras(colunas: list, nomes_evento: list | None = None) -> Mapa:
    if list(colunas) == COLUNAS_GA4:
        return Mapa("interno", origem="modelo_interno")
    por_nome = {c.lower(): c for c in colunas}
    mapa = Mapa("eventos")
    for campo, candidatos in COLUNAS_COMUNS.items():
        for cand in candidatos:
            if cand.lower() in por_nome:
                setattr(mapa, campo, por_nome[cand.lower()])
                break
    for nome in nomes_evento or []:
        n = _normal(nome)
        for etapa, conhecidos in EVENTOS_COMUNS.items():
            if n in {_normal(k) for k in conhecidos}:
                mapa.eventos.setdefault(etapa, []).append(nome)
    return mapa


EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")


def mascarar(amostra: Amostra, colunas_id: list[str]) -> list[dict]:
    """Amostra para o assistente: ids trocados por u1, u2…; e-mails por [email]; textos longos cortados."""
    trocas: dict = {}
    saida = []
    for linha in amostra.linhas:
        nova = {}
        for c, v in linha.items():
            if v in (None, ""):
                nova[c] = v
            elif c in colunas_id:
                nova[c] = trocas.setdefault(str(v), f"u{len(trocas) + 1}")
            elif isinstance(v, str) and EMAIL.search(v):
                nova[c] = "[email]"
            else:
                nova[c] = v if not isinstance(v, str) else v[:80]
        saida.append(nova)
    return saida


# --------------------------------------------------------------------------------------------------
# Conversão
# --------------------------------------------------------------------------------------------------


def ler_data(valor) -> date | None:
    """Aceita ISO, 'AAAA-MM-DD HH:MM:SS', 'AAAAMMDD' (GA4) e epoch em segundos, milissegundos ou microssegundos."""
    if valor in (None, ""):
        return None
    texto = str(valor).strip()
    if re.fullmatch(r"\d{8}", texto):
        try:
            return datetime.strptime(texto, "%Y%m%d").date()
        except ValueError:
            return None
    if re.fullmatch(r"\d+(\.\d+)?", texto):
        numero = float(texto)
        for divisor in (1, 1e3, 1e6):  # segundos, ms, µs: o primeiro que cair entre 2000 e 2100
            segundos = numero / divisor
            if 946_684_800 <= segundos <= 4_102_444_800:
                return datetime.fromtimestamp(segundos, tz=timezone.utc).date()
        return None
    try:
        return datetime.fromisoformat(texto.replace("Z", "+00:00").replace(" UTC", "")).date()
    except ValueError:
        pass
    for formato in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y"):
        try:
            return datetime.strptime(texto, formato).date()
        except ValueError:
            continue
    return None


def _numero(valor) -> float:
    """Receita em qualquer formato comum: 129.9, "129,90", "R$ 1.234,56", "$1,234.56", "1.234.567"."""
    if valor in (None, ""):
        return 0.0
    if isinstance(valor, (int, float)):
        v = float(valor)
        return v if v == v and v >= 0 else 0.0
    s = re.sub(r"[^0-9,.\-]", "", str(valor))
    if "," in s and "." in s:  # o separador que vem por último é o decimal
        decimal, milhar = (",", ".") if s.rfind(",") > s.rfind(".") else (".", ",")
        s = s.replace(milhar, "").replace(decimal, ".")
    elif "," in s:
        s = s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s) else s.replace(",", ".")
    elif s.count(".") > 1:  # 1.234.567: pontos de milhar
        s = s.replace(".", "")
    try:
        v = float(s)
    except ValueError:
        return 0.0
    return v if v == v and v >= 0 else 0.0


def _dispositivo(valor) -> str:
    v = str(valor or "").lower()
    if any(k in v for k in ("tablet", "ipad")):
        return "tablet"
    if any(k in v for k in ("mobile", "phone", "android", "ios", "iphone", "celular")):
        return "mobile"
    if v:
        return "desktop"
    return "desconhecido"


def converter(caminho: str | Path, mapa: Mapa, destino: str | Path) -> dict:
    """Aplica o mapa ao arquivo inteiro e escreve o modelo interno (uma linha por usuário e mês)."""
    if mapa.formato == "interno":
        Path(destino).write_bytes(Path(caminho).read_bytes())
        return {"linhas_lidas": None, "linhas_sem_data": 0, "linhas_sem_usuario": 0}
    etapa_de = {nome: etapa for etapa, nomes in mapa.eventos.items() for nome in nomes}
    mes = defaultdict(lambda: {"sessoes": set(), "dias": set(), **{e: 0 for e in ETAPAS}, "receita": 0.0})
    primeira: dict = {}
    fixo: dict = {}
    lidas = sem_data = sem_usuario = 0
    for linha in linhas(caminho):
        lidas += 1
        uid = linha.get(mapa.usuario)
        if uid in (None, ""):
            sem_usuario += 1
            continue
        uid = str(uid)
        dia = ler_data(linha.get(mapa.data))
        if dia is None:
            sem_data += 1
            continue
        if uid not in primeira or dia < primeira[uid]:
            primeira[uid] = dia
        if uid not in fixo:
            fixo[uid] = ["", "", ""]
        for i, campo in enumerate((mapa.canal, mapa.dispositivo, mapa.pais)):
            if campo and not fixo[uid][i] and linha.get(campo) not in (None, ""):
                fixo[uid][i] = str(linha.get(campo))
        m = mes[(uid, f"{dia.year:04d}-{dia.month:02d}")]
        m["dias"].add(dia)
        if mapa.sessao and linha.get(mapa.sessao) not in (None, ""):
            m["sessoes"].add(str(linha.get(mapa.sessao)))
        etapa = etapa_de.get(str(linha.get(mapa.evento)))
        if etapa:
            m[etapa] += 1
            if etapa == "purchase" and mapa.receita:
                m["receita"] += _numero(linha.get(mapa.receita))
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUNAS_GA4)
        for (uid, m_) in sorted(mes):
            m = mes[(uid, m_)]
            # Funil coerente: quem chegou a uma etapa passou pelas anteriores (exports nem sempre têm todas).
            cont = [m[e] for e in ETAPAS]
            for i in range(len(cont) - 2, -1, -1):
                if cont[i + 1] > 0 and cont[i] == 0:
                    cont[i] = 1
            sessoes = len(m["sessoes"]) or len(m["dias"])
            canal, disp, pais = fixo[uid]
            w.writerow([uid, m_, primeira[uid].isoformat(), canal or "(desconhecido)", _dispositivo(disp),
                        pais or "(desconhecido)", max(sessoes, 1), *cont, f"{m['receita']:.2f}"])
    return {"linhas_lidas": lidas, "linhas_sem_data": sem_data, "linhas_sem_usuario": sem_usuario,
            "usuarios": len(primeira)}


CAMPOS = ("usuario", "data", "evento", "sessao", "receita", "canal", "dispositivo", "pais")


def descobrir_mapa(caminho: str | Path) -> tuple[Mapa, Amostra]:
    """Mapa pelas regras (nomes comuns de colunas e eventos), com a amostra lida."""
    amostra = ler_amostra(caminho)
    base = mapa_por_regras(amostra.colunas)
    if base.formato == "interno":
        return base, amostra
    nomes = contar_valores(caminho, base.evento) if base.evento else []
    return mapa_por_regras(amostra.colunas, nomes), amostra


def mapa_de_dict(dados: dict, caminho: str | Path, base: Mapa | None = None) -> tuple[Mapa, list[str]]:
    """Mapa informado pelo assistente da IDE, por cima do das regras.

    Só valem colunas que existem no arquivo e nomes de evento que aparecem na coluna de evento. O que
    não confere é ignorado e volta como aviso (o assistente não pode inventar coluna nem evento).
    """
    amostra = ler_amostra(caminho)
    reais = set(amostra.colunas)
    mapa = Mapa("eventos", origem="ide")
    if base is not None and base.formato == "eventos":
        for campo in CAMPOS:
            setattr(mapa, campo, getattr(base, campo))
        mapa.eventos = {k: list(v) for k, v in base.eventos.items()}
    avisos = []
    for campo in CAMPOS:
        v = dados.get(campo)
        if v in (None, ""):
            continue
        if v in reais:
            setattr(mapa, campo, v)
        else:
            avisos.append(f"coluna '{v}' ({campo}) não existe no arquivo")
    eventos = dados.get("eventos") or {k: dados[k] for k in ETAPAS if k in dados}
    if eventos and mapa.evento:
        existentes = set(contar_valores(caminho, mapa.evento, limite=10_000))
        for etapa in ETAPAS:
            nomes = eventos.get(etapa)
            if nomes is None:
                continue
            nomes = [nomes] if isinstance(nomes, str) else list(nomes)
            validos = [n for n in nomes if n in existentes]
            avisos += [f"evento '{n}' ({etapa}) não aparece na coluna {mapa.evento}" for n in nomes if n not in existentes]
            if validos:
                mapa.eventos[etapa] = validos
            else:
                mapa.eventos.pop(etapa, None)
    return mapa, avisos
