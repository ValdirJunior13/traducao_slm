# Protocolo, diferenças e fontes

Referência principal: Tamiosso, Nunes e Balreira, **Evaluating Small Language Models for English-to-Portuguese Translation: Impact of Model Scale and Quantization**, PROPOR 2026, pp. 943–952. <https://aclanthology.org/2026.propor-1.94/>. Este documento foi escrito antes da execução e registra as decisões de protocolo; os resultados estão em `resultados/` e no artigo (`artigo/`).

## 1. Artigo versus replicação

| Aspecto | Descrito no artigo | Implementação/adaptação |
|---|---|---|
| Dados | FLORES-101, 1.012; OPUS-100, 9.271 (seção 3 e 7.1) | FLORES devtest, 1.012; OPUS test público recebido, 2.000 |
| Denominação FLORES | Menciona `por_Latn` e “test” | Anexo FLORES-101 usa `por.devtest` e `eng.devtest`; nomes e hashes preservados |
| Modelos | Várias famílias/tamanhos (Tabela 1) | Inicialmente SmolLM2 Instruct 135M, 360M e 1,7B |
| Checkpoints | Variantes nominais, sem commits exatos | Repositórios oficiais/commits fixados; correspondência nominal, identidade bit a bit com autores não demonstrada |
| Quantização | FP16, Q8_0, Q4_K_M | GGUF FP16 e duas derivações desse mesmo arquivo via llama.cpp fixado |
| Prompt | Texto fornecido na seção 4 | Copiado literalmente; apenas `{text}` recebe a fonte inglesa |
| Sistema/chat | Neutro ou específico quando necessário | Template oficial salvo; mensagem de sistema padrão pode ser inserida pelo template |
| Fonte limpa | Remoção de wrappers mencionada | Arquivos plain text, sem wrappers; apenas separadores de linha removidos |
| Pós-processamento | Consistência mencionada, regras insuficientemente detalhadas | Somente `str.strip()` na saída; texto bruto sempre preservado |
| Geração | Temperatura, seed, limites e backend não especificados em detalhe | Greedy, temperatura 0, seed 42, limite 512 tokens, contexto 4.096, 6 threads, 1 slot |
| BERTScore | BERTimbau Large e reescala por baseline | Mesmo encoder; camada 24 e sem reescala por padrão, como adaptação |
| BLEU/chrF | Corpus, também aproximações por frase | SacreBLEU; configuração/assinatura registrada |
| Estatística | Friedman, Wilcoxon/Holm, Shapiro–Wilk | Implementados com pareamento estrito; BERT F1 primário |
| Efeito | “paired Cliff's delta”; sem fórmula/implementação | Não rotulado como Cliff; rank-biserial pareado e diferença de vitórias explícitos |
| Hardware/tempo | Sem detalhes suficientes para repetir ambiente | AMD/Vulkan; BERT CPU; medição local, sem promessa de desempenho |

**Divergência OPUS:** não foi identificado, no artigo, o procedimento que produz 9.271 pares a partir do teste público de 2.000 recebido. O total de 9.271 não será reconstruído com treino/validação, repetição de frases ou outra amostragem artificial. Comparações numéricas com OPUS do artigo não são diretamente equivalentes.

## 2. Escopo inicial e controle experimental

Etapa 1: 20 frases por dataset/configuração para validar software, formato, memória, tempo e flags. Etapa 2: piloto de 100. Etapa 3: 1.012 e 2.000 completos. Os limites são por dataset, não misturados.

Seleção: rank SHA-256 de `[dataset, seed, número_da_linha]`, crescente. O mesmo prefixo da permutação é reutilizado em todas as configurações. Os quatro arquivos recebem hashes, e IDs mantêm o número original da linha. Duplicatas são contabilizadas e preservadas; remoção posterior mudaria o protocolo e a interpretação de independência entre frases.

Quantização: três precisões de um único checkpoint por comparação. O checkpoint HF é convertido para GGUF F16; Q8_0 e Q4_K_M são criados desse F16. FP16 denomina o formato predominante dos pesos, não promete que todas as operações/tensores/ativações sejam FP16; o runtime pode manter tensores em FP32. Q4_K_M é uma receita mista do llama.cpp, não “todos os pesos exatamente 4 bits”. Não se usam NF4, GPTQ, AWQ ou bitsandbytes como equivalentes. O manifesto registra `general.file_type` e a contagem dos tipos reais de tensor. Dimensões incompatíveis com blocos K podem levar a tipos alternativos em alguns tensores pelo próprio quantizador; consulte `tensor_inspections` e os logs. Isso deve ser informado como composição da receita, sem chamar Q4_0 isolado de equivalente a Q4_K_M.

Tamanho: SmolLM2 135M, 360M e 1,7B na mesma precisão. A escolha controla parcialmente a família, **mas não isola causalmente tamanho**: model cards informam 2 trilhões, 4 trilhões e 11 trilhões de tokens de pré-treino, respectivamente. Pós-treino/dados também diferem, inclusive smol-smoltalk versus smoltalk. Registre essas diferenças no relatório; não atribua toda melhora ao número de parâmetros.

SmolLM2 tem foco inglês e é um ponto de partida de baixo custo para reprodução, não uma recomendação de melhor tradutor português. Desempenho ruim/instruções ignoradas fazem parte do resultado. A ampliação para outra família exigirá novo protocolo e verificação exata dos checkpoints; a CLI atual restringe-se deliberadamente à família inicial.

## 3. Geração reproduzível

- `temperature=0`, `top_k=1`, `top_p=1`, `min_p=0`, `typical_p=1`.
- `repeat_penalty=1`, penalidades de presença/frequência 0.
- Seed 42; até 512 tokens novos; contexto 4.096.
- Template do checkpoint aplicado com `add_generation_prompt=True` e única mensagem de usuário.
- O prompt renderizado é tokenizado pelo próprio servidor com reconhecimento de tokens especiais, sem inserir BOS adicional; os IDs são passados ao endpoint nativo `/completion`.
- O código não passa referência humana para o tokenizer gerador, prompt ou servidor. Ela só fica no registro de pesquisa para avaliação.
- Sem cache de prompt entre requisições; um slot; sem deslocamento automático de contexto.
- Se prompt + orçamento de saída ultrapassar o contexto, o programa para com erro registrado, sem truncar a entrada silenciosamente.
- Stop por EOS do checkpoint; limite atingido e truncamento informado pelo servidor são sinalizados. Tokens especiais de parada são tratados pelo motor, não removidos por uma limpeza linguística posterior.
- Temperatura zero/seed não garantem identidade bit a bit entre versões/drivers/backends. Preserve o ambiente e registre driver manualmente no relatório.
- `raw_output` preserva o conteúdo textual retornado, e `response` preserva o JSON do servidor. A tradução avaliada é apenas `.strip()`; não removemos explicações ou texto em inglês para favorecer métricas.

Os parâmetros acima são decisões do projeto, **não valores recuperados do artigo**. Caso o piloto indique muitas saídas limitadas a 512, revise o limite antes do experimento final e execute todas as condições com o novo limite em outras pastas.

## 4. BERTScore: impedimento de reprodução exata

O artigo nomeia `neuralmind/bert-large-portuguese-cased` e diz que houve reescala por baseline (seção 6), mas não fornece:

- camada utilizada;
- arquivo de baseline, versão, idioma/configuração ou sua origem;
- versão da biblioteca, tokenizer e uso de IDF;
- regra para sequências longas e detalhes suficientes do pós-processamento.

Foi inspecionado o wheel oficial `bert-score==0.3.13`:

- BERTimbau Large não consta do mapa de camadas `model2layers`;
- baselines `pt` disponíveis: `bert-base-multilingual-cased`, `xlm-mlm-100-1280`, `xlm-roberta-base`, `xlm-roberta-large`;
- **não há baseline BERTimbau Large** nesse pacote;
- para modelo personalizado, a camada precisa ser explícita; reescala requer baseline compatível.

Decisão inicial: **BERTimbau Large, camada 24 (última camada, escolha não otimizada), `idf=False`, tokenizer lento, CPU, sem reescala**. Reporte como `BERTScore F1 bruto, BERTimbau-large L24`. Não diga que reproduziu exatamente os valores do artigo. Não escolha a camada que melhor favoreça o teste.

Não usamos um baseline de outro encoder, nem normalização min–max dos próprios resultados. Tampouco estimamos baseline a partir dos pares corretos do conjunto de teste.

A reescala do BERTScore é, para cada componente, `(score − baseline) / (1 − baseline)`. Pode gerar valores negativos. Para habilitá-la, obtenha dos autores um baseline e a camada/configuração/proveniência, ou produza baseline próprio a partir de corpus independente, documentando isso como outra adaptação.

O código aceita:

```powershell
python executar.py evaluate --run outputs/piloto100/flores_360M_FP16 --bert rescaled --layers 24 --baseline baseline.csv --baseline-metadata baseline.json
```

Use a camada realmente correspondente ao baseline; 24 acima é somente exemplo de comando. A opção **não significa** que o baseline do artigo tenha sido obtido.

Formato de `baseline.csv`: tabela separada por vírgulas, mesmo que a biblioteca use extensão `.tsv`, com cabeçalho `LAYER,P,R,F` e linhas para camadas 0 até a camada desejada. BERTScore 0.3.13 seleciona `iloc[num_layers]`. O programa valida índice/valores; não inventa números de baseline.

`baseline.json` deve informar `model`, `revision`, `num_layers`, `lang` (`pt`), `idf` (`false`), `use_fast_tokenizer` (`false`), `baseline_sha256` e `provenance` (procedimento/corpus/configuração/fonte). A revisão deve ser a mesma de `models/bertimbau/origin.json`. Essas declarações são verificações de consistência, não prova de que um baseline recebido de terceiro foi corretamente estimado.

Sequências maiores que 512 tokens BERT: avaliação para por padrão. `--allow-bert-truncation` permite explicitamente o truncamento da biblioteca e marca as frases. Use a mesma opção em todas as configurações e reporte a contagem. Não descarta frases nem altera a tradução bruta. A métrica refletirá apenas o trecho que coube.

## 5. Métricas

- BLEU de corpus: SacreBLEU 2.5.1, tokenizador `13a`, case-sensitive, smoothing `exp`, `effective_order=False`. Não é a média dos BLEUs por frase.
- BLEU por frase: configuração equivalente, mas `effective_order=True` para frases curtas; análise secundária, não substitui BLEU de corpus.
- chrF de corpus/frase: caracteres até ordem 6, beta 2, palavras ordem 0 (chrF, não chrF++), sem whitespace, case-sensitive, `eps_smoothing=False`.
- BERTScore: P/R/F por frase; resumo usa a média aritmética de F1. Mantém todas as respostas, inclusive vazias; segue o comportamento documentado da biblioteca para strings vazias.
- As assinaturas e versões são salvas; métricas não são comparadas quando a assinatura difere.
- Uma única referência é usada por fonte; paráfrases e diferenças regionais legítimas podem reduzir métricas lexicais. Métricas automáticas não substituem avaliação humana.

As escolhas detalhadas de tokenização/smoothing/IDF não estão especificadas no artigo. O fato de uma implementação ser padrão não a torna a configuração dos autores.

## 6. Testes estatísticos e tamanho de efeito

Unidade de pareamento: frase identificada por dataset e número de linha. Matriz com N linhas e K condições. Não concatenar datasets. Não remover apenas as falhas de uma condição. Infraestrutura com erro precisa ser corrigida antes de avaliação; respostas ruins, vazias e truncadas permanecem.

- Friedman para K ≥ 3, por fator/dataset/métrica. Se todas as condições têm escores idênticos em cada linha, registra estatística 0 e p=1 em vez de NaN.
- Post-hoc Wilcoxon bilateral somente quando Friedman p<0,05; com K=2, Wilcoxon direto, sem simular Friedman.
- Wilcoxon: aproximação normal (`method='approx'`), sem correção de continuidade, `zero_method='wilcox'`; zeros excluídos do rank, empates recebem ranks médios. Diferenças são arredondadas a 12 casas antes de ranking/teste para controlar ruído numérico. Tudo isso é adaptação declarada.
- Se todas as diferenças são zero, registra W=0, p=1 e efeito 0.
- Holm: ordena p; multiplica o p na posição j por m−j, com máximo acumulado e limite 1. Família de hipóteses: **todos os pares da chamada dentro de uma métrica e dataset**. Correções não abrangem automaticamente outros modelos, datasets ou métricas em outras chamadas. Para uma afirmação global, predefina família global ou use correção adicional; este projeto não a presume.
- BERT F1 é primário; BLEU/chrF por frase são secundários exploratórios. Não confundir testes sobre aproximações por frase com um teste diretamente sobre BLEU de corpus.
- Shapiro–Wilk é apenas diagnóstico dos escores; usa até 5.000 frases em ordem determinística. Escores constantes ficam sinalizados sem p artificial. Não decide a escolha do teste.
- O teste exige pelo menos 10 frases neste projeto, mas pilotos pequenos/fortemente empatados ainda requerem cautela com aproximações. No experimento completo, inferência também presume unidades suficientemente independentes; duplicatas/domínios/subtítulos relacionados podem violar isso.

**Ambiguidade do artigo:** o Cliff delta convencional envolve comparações cruzadas entre todas as observações de dois grupos: `δ = Σ_i Σ_j sign(A_i − B_j) / (n_A n_B)`. Isso não preserva a correspondência frase a frase. O texto usa “paired Cliff's delta” sem fornecer uma fórmula que resolva essa diferença. Portanto, não é possível afirmar qual cálculo exato foi usado apenas lendo o artigo.

**Efeito implementado e explicitamente diferente:** correlação rank-biserial pareada. Para diferenças não nulas `d_i=A_i−B_i`, atribua ranks médios a `|d_i|`. Se `W+` é a soma dos ranks positivos e `W−` a dos negativos:

`r_rb = (W+ − W−) / (W+ + W−)`.

Se não há diferenças não nulas, define-se 0. Sinal positivo favorece A; negativo favorece B. Reportamos também diferença média, mediana, vitórias/empates/derrotas e `(vitórias − derrotas)/N`, chamada **diferença pareada de vitórias**, não Cliff delta. Não aplicamos a esses efeitos os limiares de Cliff (0,147 etc.) do artigo. Não produzimos um “Cliff reproduzido” sem esclarecimento dos autores.

P significativo não garante efeito relevante; p não significativo não prova equivalência. O protocolo não implementa teste formal de equivalência. Não escolhemos a melhor tradução por frase entre modelos (oracle); cada configuração é avaliada individualmente.

## 7. Como relatar

Sugestão de texto, ajustando números após executar:

> Realizamos uma replicação parcial adaptada, utilizando SmolLM2-Instruct de 135M, 360M e 1,7B parâmetros e formatos GGUF FP16, Q8_0 e Q4_K_M derivados do mesmo checkpoint por tamanho. Avaliamos separadamente FLORES-101 devtest (1.012 pares) e OPUS-100 test público (2.000 pares), diferindo dos 9.271 pares OPUS informados pelo artigo. Preservamos o prompt de usuário e o pareamento por frase. Por ausência de especificação da camada e do baseline dos autores, utilizamos BERTScore bruto com BERTimbau Large na camada 24; seus valores não são tratados como reprodução dos valores reescalados publicados. As condições de geração e os tamanhos de efeito adotados são documentados como adaptações.

Não preencher resultados sem executar. Médias por família do artigo combinam configurações e têm dispersões com definições distintas: BLEU/chrF entre modelos; BERTScore entre frases e modelos (seção 7.1/Tabela 2). Um único SmolLM2 do projeto não é a média daquela família.

## 8. Fontes oficiais verificadas

- Artigo original, seções 3–6, Tabelas 1–3, seção 7.1 e limitações.
- https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct
- https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct
- https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm2/README.md
- https://huggingface.co/neuralmind/bert-large-portuguese-cased
- https://github.com/neuralmind-ai/portuguese-bert
- https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- https://github.com/Tiiiger/bert_score
- Wheel `bert-score==0.3.13`: `bert_score/utils.py`, `scorer.py` e arquivos `rescale_baseline/pt/` inspecionados.
- https://github.com/mjpost/sacrebleu

As páginas de documentação são referências explicativas; os commits de modelos e do motor estão fixados em `verified_sources.json`. A instalação resolve dependências transitivas; o projeto registra versões efetivas para auditoria e continuidade. Conserve também `pip freeze` de cada ambiente no seu relatório local.
