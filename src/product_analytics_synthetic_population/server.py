"""Servidor MCP (stdio) do product-analytics-synthetic-population."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from product_analytics_synthetic_population import nucleo

mcp = MCPServer(
    "product-analytics-synthetic-population",
    instructions=(
        "Gera uma população sintética quantitativa a partir do export de eventos de um product analytics "
        "(GA4, Mixpanel, Amplitude, PostHog, Heap…). Fluxo: inspecionar_export → (completar o mapa, se faltar algo) "
        "→ gerar_populacao. Sem dados próprios, criar_export_exemplo gera uma loja fictícia. Tudo roda local; "
        "mostre ao usuário o resumo devolvido e onde os arquivos foram gravados."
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
    destino: arquivo ou pasta.
    """
    return nucleo.criar_exemplo(destino, formato, n_usuarios, semente)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
