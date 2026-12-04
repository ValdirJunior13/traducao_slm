# SLMs na tradução inglês–português: impacto da escala e da quantização

Replicação parcial adaptada de:

> Tamiosso, G. L.; Nunes, R. O.; Balreira, D. G. **Evaluating Small Language Models for English-to-Portuguese Translation: Impact of Model Scale and Quantization.** In: *Proceedings of PROPOR 2026*, v. 1, p. 943–952. Salvador: ACL, 2026. <https://aclanthology.org/2026.propor-1.94/>

**Autores:** Valdir Zacarias, Alysson Costa e Mateus Chagas
**Disciplina:** Mineração de Texto (UFRPE – Unidade Acadêmica de Belo Jardim), prof. Anderson Cavalcanti, 2026.2

Avaliamos os três modelos **SmolLM2-Instruct (135M, 360M e 1,7B)** em três precisões GGUF (**FP16, Q8_0 e Q4_K_M**) no **FLORES-101 devtest** (1.012 pares) e no **OPUS-100 en–pt test** (2.000 pares), com inferência local no llama.cpp. São 18 configurações e 27.108 traduções, sem nenhum erro de inferência. As métricas são BLEU, chrF e BERTScore (BERTimbau Large), com Friedman e Wilcoxon pareado com correção de Holm.

## Principais resultados

| Modelo | Precisão | FLORES BLEU | FLORES chrF | FLORES BERTScore | OPUS BLEU | OPUS chrF | OPUS BERTScore |
|---|---|---:|---:|---:|---:|---:|---:|
| 135M | FP16 | 0,17 | 9,38 | 0,479 | 0,20 | 7,27 | 0,485 |
| 135M | Q8_0 | 0,18 | 9,63 | 0,482 | 0,18 | 7,36 | 0,489 |
| 135M | Q4_K_M | 0,18 | 9,16 | 0,487 | 0,19 | 7,34 | 0,516 |
| 360M | FP16 | 3,05 | 24,75 | 0,640 | 2,18 | 20,01 | 0,649 |
| 360M | Q8_0 | 3,15 | 24,63 | 0,640 | 2,26 | 19,98 | 0,651 |
| 360M | Q4_K_M | 1,75 | 20,12 | 0,609 | 1,35 | 16,24 | 0,630 |
| 1,7B | FP16 | 17,55 | 45,10 | 0,762 | 12,79 | 37,49 | 0,737 |
| 1,7B | Q8_0 | 17,06 | 44,88 | 0,760 | 12,43 | 37,35 | 0,735 |
| 1,7B | Q4_K_M | 14,74 | 42,01 | 0,737 | 12,16 | 35,15 | 0,714 |

BERTScore F1 **sem reescala** (camada 24). Por isso não é diretamente comparável ao BERTScore reescalado do artigo; ver `METODOLOGIA.md`, seção 4.

- **Tamanho:** é o fator de maior peso. Todas as comparações entre tamanhos têm p ajustado < 10⁻¹⁰⁰, e o 135M não chega a realizar a tarefa.
- **Q8_0:** sem diferença significativa em relação ao FP16 em nenhum dos 6 cenários, com arquivos cerca de 47% menores e até 1,7× mais vazão.
- **Q4_K_M:** perda significativa no 360M e no 1,7B (−16% de BLEU no 1,7B, FLORES), em troca de 61–69% menos armazenamento e até 2,2× mais vazão.
- **Em relação ao artigo:** a média da família SmolLM2 fica próxima no chrF do FLORES (25,5 contra 24,2) e acima nos demais casos; a discussão está no artigo.

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `executar.py` | Linha de comando: `extract`, `validate`, `prepare`, `run`, `evaluate`, `compare` |
| `slm/` | Pipeline (dados, GGUF, geração, métricas, estatística), **inalterado desde os experimentos** |
| `scripts/` | Download dos dados, organização dos resultados, figuras do artigo |
| `tests/` | Testes de integridade (`python -m unittest discover -s tests -v`) |
| `audit/` | Hashes e contagens dos conjuntos de teste usados |
| `verified_sources.json` | Revisões fixadas dos modelos, do BERTimbau e do llama.cpp |
| `METODOLOGIA.md` | Protocolo e todas as diferenças em relação ao artigo, com justificativa |
| `docs/GUIA_DO_CODIGO.md` | Explicação comentada de cada módulo e função |
| `docs/GUIA_EXECUCAO.md` | Passo a passo detalhado no Windows (instalação, piloto, matriz completa, retomada) |
| `resultados/` | Resultados e logs das 18 execuções e as análises estatísticas |
| `artigo/` | Artigo (LaTeX, modelo SBC), figuras e PDF |

> **Sobre os comentários no código.** O SHA-256 de cada arquivo de `slm/` faz parte da impressão digital gravada em cada `metadata.json`. Editar esses arquivos, mesmo só para comentar, quebraria a verificação de que os resultados vieram deste código. Por isso a explicação detalhada está em `docs/GUIA_DO_CODIGO.md`. Os experimentos usaram o commit `ce8186e`.

## Ambiente usado

Windows 10, Ryzen 5 5500, 32 GB de RAM, Radeon RX 6600 (8 GB), Vulkan. Python 3.11. llama.cpp `b6000` (commit `4762ad7`), 99 camadas na GPU, contexto de 4.096, 6 threads. BERTScore em CPU (PyTorch 2.6.0 CPU, bert-score 0.3.13, sacreBLEU 2.5.1). As demais versões estão em `requirements.txt` e no `metadata.json` de cada execução.

## Como reproduzir (resumo)

O passo a passo completo, incluindo a compilação do llama.cpp com Vulkan, está em [`docs/GUIA_EXECUCAO.md`](docs/GUIA_EXECUCAO.md).

```powershell
# 1. Ambiente (Python 3.11)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Dados: baixa os pacotes oficiais e confere os hashes de audit/
python scripts/baixar_dados.py
python executar.py validate

# 3. llama.cpp na revisão fixada (ver docs/GUIA_EXECUCAO.md) e modelos GGUF
python executar.py prepare --model 135M   # repetir para 360M e 1.7B

# 4. Uma configuração completa (repetir para as 18 combinações)
python executar.py run --model 1.7B --quant Q8_0 --dataset flores --limit 0 --output outputs/completo/flores_1.7B_Q8_0
python executar.py evaluate --run outputs/completo/flores_1.7B_Q8_0 --bert raw --allow-bert-truncation

# 5. Estatística (3 avaliações do mesmo modelo/conjunto, ou 3 tamanhos na mesma precisão)
python executar.py compare --factor quantization --evaluations <aval_FP16> <aval_Q8_0> <aval_Q4_K_M> --output outputs/comparacao/flores_1.7B
```

`--allow-bert-truncation` foi necessário porque algumas saídas longas passam de 512 tokens BERT (no 135M, de 12 a 114 casos por configuração; no 360M, até 8). O truncamento fica registrado por frase.

### Dados

Os arquivos de teste não estão versionados. O script `scripts/baixar_dados.py` baixa os pacotes oficiais:

- FLORES-101: <https://dl.fbaipublicfiles.com/flores101/dataset/flores101_dataset.tar.gz> (CC BY-SA 4.0), arquivos `devtest/eng.devtest` e `devtest/por.devtest`;
- OPUS-100: <https://object.pouta.csc.fi/OPUS-100/v1.0/opus-100-corpus-en-pt-v1.0.tar.gz> (sem licença explícita declarada; cite Zhang et al., 2020, e o projeto OPUS), arquivos `opus.en-pt-test.en` e `opus.en-pt-test.pt`.

O script compara os hashes com os de `audit/datasets.json`, que são os dos arquivos usados nos experimentos.

## Resultados

Ver [`resultados/README.md`](resultados/README.md). Os valores agregados vêm de `resultados/analises/resumo_geral.csv`, e os testes de `resultados/analises/*/wilcoxon_holm_effects.csv`.

## Licença e citação

Código para fins acadêmicos. Os modelos SmolLM2 (Apache 2.0) e o BERTimbau (MIT) mantêm as licenças originais. Ao usar este trabalho, cite também o artigo original.
