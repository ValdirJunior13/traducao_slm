# Guia do código

Este guia explica, módulo por módulo, o que cada parte do código faz e por quê.

**Por que os comentários estão aqui, e não reescritos dentro dos arquivos `.py`?**
A função `environment()` (`slm/core.py`) calcula o SHA-256 de cada arquivo da pasta `slm/`. Esse hash entra na impressão digital (`fingerprint`) gravada no `metadata.json` de cada execução. A retomada (`run`) e a comparação estatística (`compare`) recusam execuções com impressões digitais diferentes. Se mudássemos qualquer caractere desses arquivos, inclusive um comentário, depois dos experimentos:

1. o código publicado deixaria de ter os hashes registrados nos resultados, e não daria mais para provar que os resultados vieram dele;
2. as execuções existentes não poderiam ser retomadas nem comparadas com execuções novas.

Por isso os módulos de `slm/` estão exatamente como foram usados nos experimentos (commit `ce8186e`). A documentação detalhada fica neste arquivo. Scripts novos, fora de `slm/` (pasta `scripts/`), não afetam a impressão digital e têm comentários próprios.

## Fluxo geral

```
executar.py extract/validate  ->  data/ (4 arquivos de teste) + audit/
executar.py prepare           ->  models/<tam>/FP16.gguf, Q8_0.gguf, Q4_K_M.gguf + manifest.json
executar.py run               ->  outputs/<exec>/records/*.json, translations.csv, metadata.json, logs
executar.py evaluate          ->  outputs/<exec>/evaluations/<id>/sentence_metrics.csv, summary.json
executar.py compare           ->  pasta de análise: friedman.csv, wilcoxon_holm_effects.csv, shapiro.csv, comparison.png
```

## `executar.py`: linha de comando

Define cinco subcomandos com `argparse` e delega cada um a um módulo:

| Subcomando | Função | Parâmetros importantes (padrão) |
|---|---|---|
| `extract` | Extrai só os quatro arquivos de teste dos pacotes do FLORES (.zip) e do OPUS (.tar.gz). Recusa sobrescrever um arquivo com conteúdo diferente. | `--flores-zip`, `--opus-tar` |
| `validate` | Chama `core.pairs` para os dois conjuntos e grava `datasets.json/csv` com contagens e hashes. | `--data data` |
| `prepare` | `prepare.prepare`: baixa o checkpoint e gera os três GGUF. | `--model {135M,360M,1.7B}` |
| `run` | `generate.run`: gera as traduções. | `--limit 20` (0 = conjunto completo), `--seed 42`, `--gpu-layers 99`, `--threads 6`, `--context 4096`, `--max-tokens 512` |
| `evaluate` | `evaluate.evaluate`: calcula as métricas. | `--bert raw`, `--layers 24`, `--allow-bert-truncation` |
| `compare` | `statistics.compare`: testes estatísticos. | `--factor {quantization,size}`, `--metrics bert_f1`, `--alpha 0.05` |

`Ctrl+C` encerra com código 130 e uma mensagem lembrando que basta repetir o comando para retomar.

## `slm/core.py`: dados, hashes e E/S

- **`PROMPT`**: o prompt do artigo original, copiado literalmente (“Translate the following text from English to Portuguese. … Text: {text} … Translation:”). Só `{text}` é substituído.
- **`DATASETS`**: caminho do arquivo em inglês, do arquivo em português e número esperado de linhas (FLORES 1.012; OPUS 2.000).
- **`MODELS`**: repositórios oficiais `HuggingFaceTB/SmolLM2-<tam>-Instruct`.
- **`sha(path)`**: SHA-256 de um arquivo, lido em blocos de 1 MB.
- **`digest(obj)`**: SHA-256 de um objeto JSON serializado com chaves ordenadas. É usado para impressões digitais e para a ordem de seleção das frases.
- **`writej` / `csvout`**: gravação atômica. Escreve num `.tmp` e só então troca pelo arquivo final (`os.replace`), para que uma interrupção nunca deixe um JSON/CSV pela metade. Foi essa troca que gerou o `PermissionError [WinError 5]` relatado: o Windows bloqueou o arquivo de destino por um instante.
- **`environment()`**: versões do Python e das bibliotecas, sistema operacional e hash dos módulos de `slm/`.
- **`pairs(root, dataset, limit, seed)`**: lê fonte e referência e verifica alinhamento, número de linhas e ausência de linhas vazias (nada é descartado em silêncio). Ordena as frases pelo hash de `[dataset, seed, número_da_linha]`. Essa permutação é estável entre versões do Python e faz as amostras serem aninhadas (as 20 primeiras estão contidas nas 100, que estão no conjunto completo). Devolve as linhas e um resumo com hashes e número de pares duplicados (7 no OPUS).
- **`records(run)` / `export(run)`**: leem os registros por frase na ordem da seleção e reescrevem `translations.csv`.

## `slm/prepare.py`: modelos GGUF

1. Confere se o checkout do llama.cpp está limpo e registra o commit (`4762ad7`, tag `b6000`).
2. Fixa a revisão do checkpoint (`verified_sources.json`) em `models/<tam>/origin.json`. Uma segunda execução com revisão diferente é recusada.
3. Baixa só os arquivos necessários (pesos `safetensors`, configuração e tokenizador).
4. Converte para `FP16.gguf` (`convert_hf_to_gguf.py --outtype f16`) e deriva `Q8_0` e `Q4_K_M` **do mesmo FP16** com `llama-quantize`. Cada etapa grava primeiro um `.partial.gguf` e só renomeia quando termina sem erro.
5. Roda `inspect_gguf.py`, que lê `general.file_type` e conta os tipos reais de tensor. Foi assim que descobrimos que o “Q4_K_M” do 135M e do 360M usa principalmente Q5_0.
6. Grava `manifest.json` com hashes, tamanhos, comandos e o `pip freeze` do ambiente de conversão.

## `slm/generate.py`: geração das traduções

- **`quality(text, response)`**: sinalizações heurísticas por saída: vazia; truncada (o servidor parou pelo limite de tokens); idioma detectado pelo `langdetect` (semente 42); idioma suspeito (não `pt`); explicação extra (regex para “here is”, “translation:”, “tradução:” etc.). São só sinalizações: nenhuma saída é removida.
- **`server(a, out)`**: sobe o `llama-server` local (porta 8099, um slot, sem deslocamento de contexto), espera o `/health`, mede o pico de RSS a cada 0,2 s numa thread separada e, ao sair, encerra o processo e grava `session_<timestamp>.json` (tempo de carga e de sessão, picos de memória).
- **`run(a)`**:
  1. trava a pasta de saída (`portalocker`) para impedir dois processos escrevendo nela;
  2. confere os hashes do GGUF e do tokenizador contra o `manifest.json`;
  3. monta a configuração (dados, modelo, template de chat, prompt, parâmetros de decodificação, binários do motor, ambiente) e calcula a impressão digital. Se já existir `metadata.json` com impressão digital diferente, a execução é recusada;
  4. decodificação: `temperature=0`, `top_k=1`, sem penalidades, `seed=42`, até 512 tokens, parada no EOS do modelo, sem cache de prompt;
  5. para cada frase pendente, aplica o template de chat com o prompt, tokeniza no próprio servidor, verifica se prompt + 512 cabe no contexto, chama `/completion` e grava o registro **antes** de passar para a próxima frase. A referência humana nunca entra no prompt;
  6. em caso de erro, grava o registro com `status=error` e interrompe. Na retomada, só as frases pendentes ou com erro são refeitas.

## `slm/evaluate.py`: métricas

- Recusa avaliar execuções incompletas ou com erros.
- **BLEU de corpus**: sacreBLEU, tokenizador `13a`, sensível a maiúsculas, smoothing `exp`. **BLEU por frase**: igual, com `effective_order=True`.
- **chrF**: ordem 6 de caracteres, beta 2, sem n-gramas de palavras (chrF, não chrF++).
- **BERTScore**: `neuralmind/bert-large-portuguese-cased` na revisão fixada, camada 24, sem IDF, tokenizador lento, CPU. O padrão é **sem reescala** (`--bert raw`); `--bert rescaled` exige um baseline com proveniência documentada. Antes de calcular, conta os tokens de cada par. Se algum passar de 512, a avaliação para, a menos que se use `--allow-bert-truncation` (o truncamento é registrado por frase).
- O BERTScore é calculado em lotes com cache em `evaluations/<id>/cache/`, o que permite retomar.
- Saídas: `sentence_metrics.csv` (métricas e sinalizações por frase), `summary.json/csv` (BLEU/chrF de corpus, BERTScore F1 médio, contagens de sinalizações) e `evaluation.json` (assinaturas e versões). O `<id>` é derivado da configuração da avaliação, então configurações diferentes nunca se misturam.

## `slm/statistics.py`: testes estatísticos

- **`holm(p)`**: correção de Holm–Bonferroni (passo a passo descendente, com máximo acumulado).
- **`effects(d)`**: dadas as diferenças pareadas por frase `d = A − B` (arredondadas a 12 casas), calcula diferença média e mediana, vitórias/empates/derrotas, **correlação rank-biserial pareada** `(W+ − W−)/(W+ + W−)` e **diferença de vitórias** `(vitórias − derrotas)/N`.
- **`compare(a)`**:
  1. carrega as avaliações e recusa a comparação se as frases, o avaliador ou as condições de geração diferirem. Em quantização, exige o mesmo checkpoint; em tamanho, a mesma precisão;
  2. para cada métrica: Friedman (com 3 ou mais condições); Shapiro–Wilk só como diagnóstico; se Friedman der p < α (ou houver só 2 condições), Wilcoxon pareado bilateral para todos os pares, com correção de Holm dentro da métrica;
  3. grava `friedman.csv`, `wilcoxon_holm_effects.csv`, `shapiro.csv`, `configurations.csv`, `analysis.json` e o gráfico `comparison.png` (BLEU, chrF e BERTScore por configuração).

## `inspect_gguf.py`

Script auxiliar executado no ambiente do conversor. Usa `gguf.GGUFReader` para ler o tipo declarado do arquivo e contar os tipos de cada tensor.

## `tests/test_pipeline.py`

Cinco testes com dados sintéticos: alinhamento e amostras aninhadas; Holm e tamanhos de efeito; métricas lexicais reais e pareamento; bloqueio de avaliação de execução com erro; retomada simulada e garantia de que a referência não aparece nas requisições. Execute com `python -m unittest discover -s tests -v`.

## `scripts/`

- `baixar_dados.py`: baixa os pacotes oficiais, extrai os quatro arquivos de teste e confere os hashes registrados em `audit/`.
- `organizar_resultados.py`: copia dos `.zip` de resultados para `resultados/` os arquivos que vão para o repositório (sem o cache do BERTScore).
- `gerar_figuras.py`: gera as figuras do artigo a partir de `resultados/analises/resumo_geral.csv`.
