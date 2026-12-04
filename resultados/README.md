# Resultados

Resultados das 18 execuções completas (gerações entre 5 e 6 de novembro de 2026) e das 12 análises estatísticas (8 de novembro de 2026).

As pastas `execucoes/` e `logs_gerais/` foram extraídas de `resultados_completos.zip` com:

```powershell
python scripts/organizar_resultados.py resultados_completos.zip
```

**Sobre `analises/`:** as 12 análises estatísticas foram **regeneradas** a partir das avaliações em `execucoes/` com `executar.py compare` (métricas `bert_f1`, `sentence_bleu` e `sentence_chrf`), usando o mesmo código (os hashes de `slm/` conferem com os registrados em cada `metadata.json`). Só o campo `environment` de cada `analysis.json` muda (Linux, Python 3.12), e os caminhos foram deixados relativos à raiz do repositório. O `resumo_geral.csv` foi montado a partir dos 18 `summary.json` e usa **ponto** como separador decimal.

`pilotos/` traz os testes de 20 frases e os pilotos de 100 frases da entrega inicial (26/10), com a mesma estrutura.

## Estrutura

```
resultados/
├── analises/                      # conteúdo de analise_20261108_152452.zip
│   ├── resumo_geral.csv           # 1 linha por configuração (18)
│   ├── quantizacao/<conjunto>_<modelo>/   # FP16 x Q8_0 x Q4_K_M (6 análises)
│   └── tamanho/<conjunto>_<precisão>/     # 135M x 360M x 1,7B (6 análises)
│       ├── configurations.csv
│       ├── friedman.csv
│       ├── shapiro.csv
│       ├── wilcoxon_holm_effects.csv      # diferença média, vitórias, rank-biserial, diferença de vitórias, p de Holm
│       ├── analysis.json
│       └── comparison.png
├── execucoes/<conjunto>_<modelo>_<precisão>/   # 18 pastas
│   ├── translations.csv           # fonte, referência, saída bruta, tradução avaliada, tokens, tempo, flags
│   ├── metadata.json              # protocolo, hashes dos dados e do código, versões (impressão digital)
│   ├── server_properties.json, server.log, session_*.json   # motor, memória e tempo por sessão
│   └── evaluations/<id>/
│       ├── sentence_metrics.csv   # BLEU, chrF e BERTScore por frase
│       ├── summary.json / summary.csv
│       └── evaluation.json        # assinaturas das métricas
├── logs_gerais/                   # logs de execução, retomada e erros (*_erro.txt em UTF-16)
└── pilotos/                       # testes de 20 frases e pilotos de 100 frases
```

O cache do BERTScore não está incluído (pode ser recalculado com `executar.py evaluate`). Os registros brutos por frase (`records/`) só entram com `--com-records`; `translations.csv` já contém a saída bruta de cada frase.

## Origem dos números do artigo

| No artigo | Arquivo |
|---|---|
| Tabelas 2 e 3 (métricas agregadas) | `analises/resumo_geral.csv` |
| Tabelas 4 e 5 (testes e efeitos) | `analises/{tamanho,quantizacao}/*/wilcoxon_holm_effects.csv` |
| Tabela 6 (sinalizações) | `execucoes/*/translations.csv` |
| Tabela 7 (tamanho, memória, vazão) | `execucoes/*/session_*.json`, `translations.csv`, manifesto dos modelos |
