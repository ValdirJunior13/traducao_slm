# Guia de execução detalhado (Windows)

Este guia descreve como o experimento foi executado, passo a passo. Máquina usada: Windows 10, Ryzen 5 5500, 32 GB de RAM, Radeon RX 6600 de 8 GB. Não há treinamento de modelos. Os comandos partem da raiz do repositório clonado e os caminhos são relativos a ela (`README.md` e `METODOLOGIA.md` ficam na raiz).

A ordem seguida no trabalho foi: teste com 20 frases (135M, FP16), piloto de 100 frases e, por fim, a matriz completa de 18 configurações (seção 10).

## 1. Componentes

- Código completo, uma entrada principal: `python executar.py`.
- Os quatro arquivos de avaliação **não são versionados**: obtenha-os com `python scripts/baixar_dados.py` (seção 5). Treino e validação não são usados.
- Validação de 1.012 pares FLORES e 2.000 OPUS, sem linhas vazias; hashes em `audit/`.
- Geração sequencial, salvamento por frase, retomada e avaliação separada.
- CSVs de traduções, métricas por frase, resumo e estatística; gráfico PNG por comparação.
- Testes locais de alinhamento, ausência de referência na requisição, retomada simulada, recusa de mudanças de configuração, métricas lexicais reais e estatística com dados sintéticos.
- Os testes automatizados usam dados sintéticos e um servidor simulado; os resultados científicos vêm apenas das execuções reais em `resultados/`.

## 2. Organização

| Caminho | Conteúdo |
|---|---|
| `executar.py` | Comando principal |
| `slm/core.py` | Validação, seleção, hashes e I/O |
| `slm/prepare.py` | Download oficial, conversão e quantização |
| `slm/generate.py` | Servidor local, geração e retomada |
| `slm/evaluate.py` | BLEU, chrF e BERTScore |
| `slm/statistics.py` | Friedman, Wilcoxon/Holm, efeitos e gráfico |
| `scripts/` | Download dos dados, organização dos resultados, figuras |
| `data/flores/eng.devtest` | Fonte inglesa FLORES (baixada, não versionada) |
| `data/flores/por.devtest` | Referência portuguesa FLORES |
| `data/opus/opus.en-pt-test.en` | Fonte inglesa OPUS |
| `data/opus/opus.en-pt-test.pt` | Referência portuguesa OPUS |
| `models/135M/hf/` | Checkpoint original oficial |
| `models/135M/FP16.gguf` | GGUF de referência |
| `models/135M/Q8_0.gguf` | Quantização 8 bits |
| `models/135M/Q4_K_M.gguf` | Quantização K mista de 4 bits |
| `models/135M/manifest.json` | Origem, revisão, comandos, hashes e tamanhos |
| `vendor/llama.cpp/` | Motor C++ e conversor |
| `outputs/` | Experimentos gerados no seu PC |
| `METODOLOGIA.md` | Artigo, omissões, adaptações e interpretação |

Clone o repositório em uma pasta curta, por exemplo `C:\pesquisa\traducao_slm` (`git clone https://github.com/ValdirJunior13/traducao_slm C:\pesquisa\traducao_slm`). Todos os comandos abaixo são executados nessa pasta, no PowerShell.

## 3. Dependências no Windows

Instale uma vez:

1. [Python 3.11 para Windows](https://www.python.org/downloads/windows/), 64 bits, com Python Launcher (`py`) e PATH.
2. [Git for Windows](https://git-scm.com/downloads/win).
3. [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022), workload **Desenvolvimento para desktop com C++**, incluindo MSVC, Windows SDK e ferramentas CMake para Windows.
4. [Vulkan SDK da LunarG](https://vulkan.lunarg.com/sdk/home#windows), com opções padrão.
5. Driver da RX 6600 disponibilizado pela [AMD](https://www.amd.com/en/support/download/drivers.html).

Use **Developer PowerShell for VS 2022** na compilação. Reinicie esse terminal depois de instalar o Vulkan SDK para carregar as variáveis do SDK.

### Ambiente da pesquisa

```powershell
cd C:\pesquisa\traducao_slm
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

É um PyTorch **CPU**, usado para BERTScore e tokenização. A tradução usa o motor C++ com Vulkan, independentemente de `torch.cuda.is_available()`. Não instale CUDA para essa Radeon.

Nos exemplos seguintes, `python` significa o Python desse ambiente. Você pode ativá-lo:

```powershell
.\.venv\Scripts\Activate.ps1
```

Se o PowerShell bloquear a ativação, não precisa alterar políticas: substitua `python` por `.\.venv\Scripts\python.exe` em cada comando.

### Preparar llama.cpp b6000, com versão fixada

```powershell
git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
$verified = Get-Content verified_sources.json -Raw | ConvertFrom-Json
$llamaRevision = $verified.'ggml-org/llama.cpp'.revision
git -C vendor/llama.cpp checkout $llamaRevision
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DGGML_VULKAN=ON
cmake --build vendor/llama.cpp/build --config Release --target llama-server llama-quantize -j 6
.\vendor\llama.cpp\build\bin\Release\llama-server.exe --version
```

Se o CMake não localizar Vulkan, confirme que o SDK foi instalado e abra novamente o Developer PowerShell. O backend deve reconhecer a AMD; isso também será registrado no `server.log` de cada execução. O Windows pode exibir uma solicitação de firewall; o servidor deste projeto escuta somente em `127.0.0.1`.

### Ambiente separado para conversão

O conversor pertence à versão fixada do llama.cpp e pode exigir dependências diferentes das métricas. Por isso, use outro ambiente:

```powershell
py -3.11 -m venv .venv-convert
.\.venv-convert\Scripts\python.exe -m pip install --upgrade pip
.\.venv-convert\Scripts\python.exe -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv-convert\Scripts\python.exe -m pip install -r vendor/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt -c constraints-converter.txt
.\.venv-convert\Scripts\python.exe -m pip check
```

O projeto registra as versões efetivas do conversor no manifesto de cada modelo. Não atualize esse ambiente nem o llama.cpp entre as configurações da pesquisa. Guarde os ambientes e o checkout até concluir as comparações.

## 4. Modelos e arquivos exatos

Todos os modelos iniciais estão na Tabela 1 do artigo. Os commits oficiais foram verificados e estão fixados em `verified_sources.json`; `prepare` não usa automaticamente uma futura versão de `main`.

| Modelo | Repositório oficial | Precisões geradas |
|---|---|---|
| 135M | https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct | FP16, Q8_0, Q4_K_M |
| 360M | https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct | FP16, Q8_0, Q4_K_M |
| 1,7B | https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct | FP16, Q8_0, Q4_K_M |
| Avaliador | https://huggingface.co/neuralmind/bert-large-portuguese-cased | PyTorch CPU, sem quantização |

Para cada SmolLM2, o script baixa `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `merges.txt`, `vocab.json` e `README.md`. Não é necessário baixar ONNX, históricos de treinamento nem `training_args.bin`.

O avaliador baixa `pytorch_model.bin`, `config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json` e `vocab.txt`. Isso ocorre na primeira avaliação com BERTScore; não é necessário baixar a versão Flax. Internet é necessária para a instalação e os downloads iniciais.

Prepare primeiro apenas o menor modelo:

```powershell
python executar.py prepare --model 135M
```

O processo converte o checkpoint em FP16 e deriva **ambos os quantizados diretamente desse FP16**. A operação não treina nem faz fine-tuning. Em caso de erro do quantizador, não há substituição automática por outro formato.

Depois, quando o teste inicial funcionar:

```powershell
python executar.py prepare --model 360M
python executar.py prepare --model 1.7B
```

Os arquivos de saída têm nomes definidos: `FP16.gguf`, `Q8_0.gguf`, `Q4_K_M.gguf`. São criados localmente para preservar a origem comum; não são GGUF de procedência incerta baixados de terceiros. `manifest.json` registra o tamanho real em disco. Tamanho do arquivo não é o consumo total de RAM/VRAM.

## 5. Validar dados

Baixe os pacotes oficiais e confira os hashes contra `audit/datasets.json`:

```powershell
python scripts/baixar_dados.py
python executar.py validate
```

Saída: `outputs/audit/datasets.json` e `datasets.csv`. A contagem igual verifica o alinhamento estrutural, mas não prova que cada referência é uma tradução semanticamente correta; confira algumas linhas manualmente.

Alternativa, a partir de arquivos compactados já baixados (FLORES em .zip):

```powershell
python executar.py extract --flores-zip "C:\Downloads\archive (3).zip" --opus-tar "C:\Downloads\opus-100-corpus-en-pt-v1.0.tar.gz"
python executar.py validate
```

Ajuste os nomes se tiverem `(1)`. O extrator acessa somente os quatro membros conhecidos e não descompacta treino ou validação.

## 6. Teste inicial: 20 frases

```powershell
python executar.py run --model 135M --quant FP16 --dataset flores --limit 20 --output outputs/teste20/flores_135M_FP16
python executar.py evaluate --run outputs/teste20/flores_135M_FP16 --bert none
```

A segunda linha testa BLEU/chrF rapidamente, sem carregar BERTimbau. Em seguida, teste também o avaliador completo:

```powershell
python executar.py evaluate --run outputs/teste20/flores_135M_FP16 --bert raw
```

O servidor é iniciado e encerrado automaticamente pelo comando `run`. A avaliação ocorre depois, com o tradutor descarregado. Só há um modelo de tradução por processo.

Repita o teste de 20 frases com `--model 360M` e `--model 1.7B`, depois com `--quant Q8_0` e `--quant Q4_K_M`, sempre mudando a pasta de saída. Também teste `--dataset opus`. Antes do piloto, confirme:

- `server.log` identifica a GPU e o número de camadas transferidas;
- a geração termina sem erros de memória/contexto;
- `translations.csv` contém exatamente as 20 linhas e mantém respostas vazias;
- traduções e flags foram inspecionadas manualmente;
- a avaliação BERTScore termina, sem truncamento não declarado.

**Meça na sua máquina:** `session_*.json` registra tempo de carga, duração da sessão e amostras de pico RSS do servidor e RAM do sistema. No Gerenciador de Tarefas, anote também o pico de memória dedicada da GPU. Essa coleta RSS não mede VRAM e amostras de 0,2 s podem perder picos breves.

O resumo informa tempo médio por frase e `estimated_full_generation_seconds = média observada × total do dataset`. É uma extrapolação simples, sem carga inicial, avaliação ou downloads. Compare os testes dos dois datasets; comprimentos de frases variam e 20 exemplos não garantem desempenho uniforme no conjunto completo.

### Se faltar VRAM

Teste `--gpu-layers 0` para CPU em **nova pasta de saída**. Se decidir comparar precisões em CPU, rode as três em CPU com os mesmos parâmetros. Também é possível reduzir `--gpu-layers` para offload parcial, mas fixe a mesma configuração nas comparações. Não mude a condição de uma execução já iniciada.

## 7. Piloto: 100 frases e nove configurações

Para começar apenas com quantização do 360M:

```powershell
python executar.py run --model 360M --quant FP16 --dataset flores --limit 100 --output outputs/piloto100/flores_360M_FP16
python executar.py run --model 360M --quant Q8_0 --dataset flores --limit 100 --output outputs/piloto100/flores_360M_Q8_0
python executar.py run --model 360M --quant Q4_K_M --dataset flores --limit 100 --output outputs/piloto100/flores_360M_Q4_K_M
```

Para executar a matriz completa (3 modelos × 3 precisões × 2 datasets), **sequencialmente**, após os testes de viabilidade:

```powershell
foreach ($dataset in @("flores", "opus")) {
    foreach ($model in @("135M", "360M", "1.7B")) {
        foreach ($quant in @("FP16", "Q8_0", "Q4_K_M")) {
            $runFolder = "outputs/piloto100/${dataset}_${model}_${quant}"
            python executar.py run --model $model --quant $quant --dataset $dataset --limit 100 --output $runFolder
            if ($LASTEXITCODE -ne 0) { throw "Falha na geração: $runFolder" }
            python executar.py evaluate --run $runFolder --bert raw
            if ($LASTEXITCODE -ne 0) { throw "Falha na avaliação: $runFolder" }
        }
    }
}
```

A seleção é determinística por hash com seed 42. As primeiras 20 frases selecionadas são um subconjunto das 100. A seed não é escolhida com base nas referências ou nos resultados. Teste de 20 e piloto de 100 usam pastas separadas; este projeto não migra automaticamente traduções entre tamanhos de amostra.

## 8. Retomar e recalcular

Para parar, pressione `Ctrl+C`. Para retomar, execute **o mesmo comando `run`, com a mesma pasta e parâmetros**. Respostas com status `ok` não são geradas outra vez. Registros de erro são tentados novamente. A frase em processamento na interrupção pode precisar ser refeita.

A retomada confere dados, seleção, hashes, modelo, precisão, template, motor, ambiente e parâmetros. Em caso de divergência, inicia-se outro experimento em outra pasta. Não edite `metadata.json` para contornar a checagem.

```powershell
python executar.py run --model 360M --quant Q8_0 --dataset flores --limit 100 --output outputs/piloto100/flores_360M_Q8_0
python executar.py evaluate --run outputs/piloto100/flores_360M_Q8_0 --bert raw
```

A avaliação nunca chama o tradutor. BERTScore mantém cache por lote e retoma lotes concluídos. Para forçar recomputação com **as mesmas configurações**, remova somente a subpasta correspondente em `evaluations/`, preservando `records/`, `metadata.json` e `translations.csv`. Outra configuração de avaliação gera outro identificador de avaliação.

## 9. Estatística e gráficos

Cada avaliação imprime o caminho `.../evaluations/<identificador>`. Use o caminho da avaliação **com BERTScore raw**, não o de `--bert none`. O identificador depende do ambiente, portanto não é pré-fixado no guia.

No PowerShell, selecione os três caminhos automaticamente, desde que exista uma única avaliação raw por execução:

```powershell
$evalDirs = @()
foreach ($quant in @("FP16", "Q8_0", "Q4_K_M")) {
    $matches = @(Get-ChildItem "outputs/piloto100/flores_360M_${quant}/evaluations" -Directory | Where-Object {
        $metaFile = Join-Path $_.FullName "evaluation.json"
        (Get-Content $metaFile -Raw | ConvertFrom-Json).bert_mode -eq "raw"
    })
    if ($matches.Count -ne 1) { throw "Selecione manualmente uma avaliação raw compatível para $quant" }
    $evalDirs += $matches[0].FullName
}
python executar.py compare --factor quantization --evaluations $evalDirs --output outputs/comparacao/flores_360M
```

Por padrão, BERTScore F1 é a métrica estatística primária. Para as análises secundárias:

```powershell
python executar.py compare --factor quantization --evaluations $evalDirs --metrics bert_f1 sentence_bleu sentence_chrf --output outputs/comparacao/flores_360M_todas
```

Para comparar tamanho, escolha as avaliações de **135M, 360M e 1.7B na mesma precisão e dataset**, usando `--factor size`. O código recusa conjuntos de frases, avaliadores ou condições de geração diferentes.

Friedman exige pelo menos três condições. Se significativo, os testes Wilcoxon são executados com Holm sobre todos os pares dessa chamada/métrica. Com duas condições, usa-se Wilcoxon diretamente. O limiar proposto é 0,05. No piloto, resultados são exploratórios; não selecione apenas pares favoráveis para o experimento final.

## 10. Conjuntos completos

Use `--limit 0`, sempre separando FLORES e OPUS:

```powershell
python executar.py run --model 360M --quant Q8_0 --dataset flores --limit 0 --output outputs/completo/flores_360M_Q8_0
python executar.py evaluate --run outputs/completo/flores_360M_Q8_0 --bert raw
python executar.py run --model 360M --quant Q8_0 --dataset opus --limit 0 --output outputs/completo/opus_360M_Q8_0
python executar.py evaluate --run outputs/completo/opus_360M_Q8_0 --bert raw
```

Para toda a matriz, adapte o loop do piloto: troque `--limit 100` por `--limit 0` e `outputs/piloto100` por `outputs/completo`. São 18 execuções e 27.108 traduções no total (9 × 3.012). Amplie apenas após medir o custo do piloto. Não há promessa de tempo total.

## 11. Saídas e interpretação

| Arquivo | Uso |
|---|---|
| `translations.csv` | Tradução bruta, versão avaliada, fonte, referência e flags |
| `records/*.json` | Registro autoritativo por frase, prompt renderizado e resposta do servidor |
| `metadata.json` | Protocolo, template, seed, hashes e versões |
| `server.log`, `server_properties.json` | Backend e configurações do motor |
| `session_*.json` | Medições por sessão/retomada |
| `evaluations/*/sentence_metrics.csv` | BLEU/chrF por frase, BERT P/R/F e flags |
| `evaluations/*/summary.csv` | BLEU/chrF de corpus, média BERT F1 e contagens |
| `evaluations/*/evaluation.json` | Assinaturas das métricas, encoder e configuração |
| `friedman.csv`, `wilcoxon_holm_effects.csv`, `shapiro.csv` | Testes e efeitos |
| `configurations.csv`, `comparison.png` | Resumo conjunto e gráfico comparativo |

Quanto maiores BLEU e chrF, maior a correspondência lexical com a referência (escala 0–100). BERTScore mede similaridade contextual: média maior sugere maior proximidade, mas não garante fidelidade factual. Use somente valores produzidos pelo mesmo encoder/camada/reescala.

`p_holm < 0,05` indica evidência estatística de diferença nas condições do teste; não informa se a mudança importa na prática. Verifique a diferença média, tamanho de efeito e exemplos. Um p alto não demonstra equivalência. Respostas vazias continuam na avaliação; erros de infraestrutura impedem avaliar o conjunto incompleto.

As flags de idioma/explicação são **triagem heurística**, com falsos positivos e negativos, sobretudo em frases curtas, nomes próprios e textos mistos. Revise-as manualmente; não as use para excluir casos automaticamente. Respostas semanticamente interrompidas sem atingir o limite também podem escapar da flag de truncamento.

## 12. Limites importantes

Leia `METODOLOGIA.md` antes de escrever o relatório. Esta é uma **replicação parcial adaptada**, não uma reprodução numérica exata. Não compare a média da família do artigo com um resultado individual. APIs pagas não integram a execução; podem ser um estudo posterior, com autorização de custo, mesmo conjunto pareado e documentação própria.

Para rodar os testes de integridade:

```powershell
python -m unittest discover -s tests -v
```
