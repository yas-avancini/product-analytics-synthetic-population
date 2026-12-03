# product-analytics-synthetic-population

Servidor MCP que gera uma **população sintética quantitativa** a partir do export de eventos do seu product analytics (GA4, Mixpanel, Amplitude, PostHog, Heap…). Você usa de dentro da IDE (Claude Code, Cursor ou outro cliente MCP), pedindo em linguagem natural.

Ele não tem interface e roda na sua máquina: o arquivo não sai dela. O assistente da IDE vê só uma amostra de 8 linhas com ids e e-mails mascarados e os valores mais comuns das colunas de poucos valores (nomes de evento, canal, país).

É um recorte da Uplift, um projeto de A/B testing com populações sintéticas: aqui está só a etapa de gerar a população.

## O que você pede, o que ele faz

> "Gere uma população sintética a partir de ~/Downloads/export_mixpanel.jsonl"

1. **Lê o export** e reconhece usuário, data, evento, sessão, receita, canal, dispositivo, país e as etapas do funil (ver produto, carrinho, checkout, compra). Se a ferramenta usa nomes próprios, o assistente da IDE completa o mapa; o código só aceita colunas e eventos que existem no arquivo.
2. **Resume cada usuário** (meses ativos, sessões, funil, receita, canal, dispositivo, país).
3. **Gera usuários novos** com síntese sequencial por árvores (método CART do synthpop): cada coluna é prevista pelas anteriores e o valor é sorteado entre pelo menos n ÷ 25 usuários reais parecidos. Ninguém é copiado inteiro de propósito.
4. **Separa em segmentos de comportamento**: 2 por regra (power users; uso intenso sem compra) e até 5 descobertos por k-means, com trava de estabilidade.
5. **Confere** contra usuários reais que o gerador não viu:
   - Fidelidade: proporções por categoria (±2 p.p.), distribuições (KS ≤ 0,05) e correlações (±0,10), com intervalo de 90% e veredito em três zonas (igual, inconclusivo, diferente).
   - Privacidade: a população não pode estar mais perto dos usuários de treino do que usuários reais novos estariam.

Saída, numa pasta ao lado do arquivo (`populacao_sintetica_<nome>/`): `populacao_sintetica.csv`, `relatorio.md` e `relatorio.json`.

## Ferramentas

| Ferramenta | O que faz |
| --- | --- |
| `inspecionar_export` | Diz como as colunas e os eventos foram entendidos e o que falta, com a amostra mascarada |
| `gerar_populacao` | Gera a população (100 a 100.000; padrão 2.000), confere fidelidade e privacidade e grava os arquivos |
| `criar_export_exemplo` | Cria o export de uma loja on-line fictícia (amplitude, mixpanel, ga4 ou estranho), para testar sem dados próprios |

Requisito: pelo menos 500 usuários no arquivo, uma linha por evento, com usuário, data, nome do evento e um evento de compra.

## Instalar

Precisa do [uv](https://docs.astral.sh/uv/). Claude Code:

```bash
claude mcp add product-analytics-synthetic-population -- \
  uvx --from git+https://github.com/yas-avancini/product-analytics-synthetic-population product-analytics-synthetic-population
```

Cursor (`~/.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "product-analytics-synthetic-population": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/yas-avancini/product-analytics-synthetic-population",
               "product-analytics-synthetic-population"]
    }
  }
}
```

Para testar sem dados: "crie um export de exemplo do Mixpanel em ~/Desktop e gere a população a partir dele".

Desenvolver:

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## Limites

- Funil de e-commerce (ver produto → carrinho → checkout → compra). Outros funis ainda não.
- Com poucos milhares de usuários, muitas comparações saem **inconclusivas**: não quer dizer igual, quer dizer que a amostra não basta para afirmar.
- A população reproduz o comportamento passado registrado no export. Ela não prevê como as pessoas reagiriam a algo novo (é isso que a Uplift tenta validar).

## Próximo passo

Conectar uma base de pesquisas qualitativas, para que cada segmento traga os temas e as falas das entrevistas que combinam com aquele comportamento.

## Licença

MIT.
