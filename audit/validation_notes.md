# Validação realizada nesta entrega

- Arquivos de dados reais dos anexos: extração apenas de quatro membros conhecidos, contagens, ausência de vazios e hashes verificados.
- Python local: 3.12; execução alvo documentada: Python 3.11 no Windows 10.
- Cinco testes de integridade em `tests/test_pipeline.py`: alinhamento/seleção, Holm/efeito, avaliação lexical real/estatística com fixtures, bloqueio de execução incompleta e retomada simulada/ausência da referência nas requisições.
- Integração de geração no teste usa tokenizer e servidor simulados; não comprova execução de modelos.
- Nenhum teste real de inferência, conversão GGUF, GPU Vulkan ou BERTScore com pesos foi executado neste ambiente. A etapa de 20 frases é obrigatória antes do piloto.
- Baselines e mapa de camadas do wheel bert-score 0.3.13 foram inspecionados sem carregar encoder.
- Modelos oficiais e commits foram conferidos via API Hugging Face. Motor fixado em llama.cpp b6000; requisitos do conversor conferidos no commit correspondente.
- Não foram inventadas traduções, métricas experimentais, tempos ou picos de memória como resultados dos modelos.
