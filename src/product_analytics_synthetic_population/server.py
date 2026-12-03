"""Servidor MCP (stdio) do product-analytics-synthetic-population."""

from __future__ import annotations

import mcp_types as types
from mcp import UrlElicitationRequiredError
from mcp.server.mcpserver import Context, MCPServer

from product_analytics_synthetic_population import credencial, nucleo, simulacao

mcp = MCPServer(
    "product-analytics-synthetic-population",
    instructions=(
        "Gera uma população sintética quantitativa a partir do export de eventos de um product analytics "
        "(GA4, Mixpanel, Amplitude, PostHog, Heap…). Fluxo: inspecionar_export → (completar o mapa, se faltar algo) "
        "→ gerar_populacao. Sem dados próprios, criar_export_exemplo gera uma loja fictícia. Depois, "
        "perguntar_populacao dá voz aos gêmeos estatísticos com um LLM (na API key da pessoa) para ver como cada "
        "segmento reagiria a uma situação ou pergunta. Nunca peça a API key no chat: a ferramenta abre uma página "
        "local para isso. Mostre ao usuário o resumo devolvido, o aviso e onde os arquivos foram gravados."
    ),
)


@mcp.tool()
def inspecionar_export(caminho: str) -> dict:
    """Lê o export (CSV ou JSON, uma linha por evento) e diz como as regras entenderam as colunas e os eventos.

    Devolve colunas, uma amostra com ids e e-mails mascarados, os valores comuns das colunas de poucos valores
    e o mapa sugerido. Se faltar algo, complete o mapa a partir disso e passe para gerar_populacao.
    """
    return nucleo.inspecionar(caminho)


@mcp.tool()
def gerar_populacao(caminho: str, mapa: dict | None = None, n: int = 2000, saida: str | None = None,
                    semente: int = 0) -> dict:
    """Gera a população sintética e confere fidelidade e privacidade contra usuários reais que o gerador não viu.

    mapa (opcional): {usuario, data, evento, sessao, receita, canal, dispositivo, pais,
    eventos: {view_item: [...], add_to_cart: [...], begin_checkout: [...], purchase: [...]}}; só o que as regras
    não acharam. n: tamanho da população (100 a 100.000). saida: pasta de saída (padrão: ao lado do arquivo).
    Grava populacao_sintetica.csv, relatorio.md e relatorio.json.
    """
    return nucleo.gerar(caminho, mapa, n, saida, semente)


@mcp.tool()
def criar_export_exemplo(destino: str, formato: str = "amplitude", n_usuarios: int = 5000, semente: int = 7) -> dict:
    """Cria o export de eventos de uma loja on-line fictícia, para testar sem dados próprios.

    formato: amplitude, mixpanel, ga4 ou estranho (colunas que as regras não reconhecem, para testar o mapa).
    destino: pasta (recomendado) ou arquivo novo .csv (.jsonl para mixpanel); nunca sobrescreve um arquivo existente.
    """
    return nucleo.criar_exemplo(destino, formato, n_usuarios, semente)


def _suporta_url(ctx: Context) -> bool:
    cap = ctx.client_capabilities
    el = cap.elicitation if cap else None
    return el is not None and el.url is not None


@mcp.tool()
def perguntar_populacao(ctx: Context, populacao: str, pergunta: str, contexto: str | None = None,
                        opcoes: list[str] | None = None, gemeos_por_segmento: int = 5,
                        segmentos: list[str] | None = None, modelo: str = simulacao.MODELO_PADRAO) -> dict:
    """Dá voz aos gêmeos estatísticos: um LLM responde no lugar de alguns gêmeos de cada segmento.

    populacao: o populacao_sintetica.csv gravado por gerar_populacao (só com a privacidade aprovada).
    contexto: a situação (ex.: "a página de produto passa a mostrar frete grátis acima de R$ 150").
    opcoes: respostas fechadas (ex.: ["usaria", "talvez", "não usaria"]); sem opções, a resposta é livre. gemeos_por_segmento: 1 a 20 (padrão 5).
    Roda na API key da Anthropic de quem usa: se não houver, a ferramenta devolve um link local para colar a chave
    (nunca peça a chave no chat). Custa centavos por pergunta; o resultado vem com o custo e um aviso: a reação vem
    do LLM e não foi validada contra pessoas reais.
    """
    cliente, problema = simulacao.cliente_anthropic(modelo)
    if problema in ("sem_chave", "chave_recusada"):
        pagina = credencial.abrir(f"modelo {modelo}", credencial.guardar)
        motivo = "A chave guardada não foi aceita." if problema == "chave_recusada" else "Falta a API key da Anthropic."
        mensagem = (f"{motivo} Abra {pagina.url} (página local, de uso único) para colar a chave; ela não passa pelo "
                    "chat. Depois peça a pergunta de novo. Alternativa: `ant auth login` ou ANTHROPIC_API_KEY.")
        if _suporta_url(ctx):
            raise UrlElicitationRequiredError(
                [types.ElicitRequestURLParams(message=mensagem, url=pagina.url, elicitation_id=pagina.id)],
                message=mensagem,
            )
        return {"ok": False, "status": "precisa_chave", "url": pagina.url, "mensagem": mensagem}
    if problema:
        return {"ok": False, "erro": problema}
    return simulacao.perguntar(cliente, populacao, pergunta, contexto, opcoes, gemeos_por_segmento, segmentos, modelo)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
