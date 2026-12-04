"""Baixa os conjuntos de teste oficiais e grava os quatro arquivos em data/.

Uso (na raiz do projeto):
    python scripts/baixar_dados.py
    python executar.py validate

O script não altera nenhum módulo de slm/ (os hashes desses módulos fazem parte
da impressão digital dos experimentos). Ele apenas:
  1. baixa os pacotes oficiais do FLORES-101 e do OPUS-100 (par en-pt);
  2. extrai somente os quatro arquivos de teste usados no trabalho;
  3. compara o SHA-256 de cada arquivo com o registrado em audit/datasets.json,
     avisando se a cópia baixada for diferente da usada nos experimentos.

Se algum endereço mudar, baixe o pacote manualmente e use:
    python executar.py extract --flores-zip <arquivo.zip> --opus-tar <arquivo.tar.gz>
(o comando extract espera o FLORES em .zip; este script aceita o .tar.gz oficial).
"""
import hashlib
import json
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

# Pacotes oficiais. Os caminhos internos são os mesmos esperados por executar.py.
FONTES = {
    "flores": {
        "url": "https://dl.fbaipublicfiles.com/flores101/dataset/flores101_dataset.tar.gz",
        "membros": {
            "flores101_dataset/devtest/eng.devtest": "flores/eng.devtest",
            "flores101_dataset/devtest/por.devtest": "flores/por.devtest",
        },
    },
    "opus": {
        "url": "https://object.pouta.csc.fi/OPUS-100/v1.0/opus-100-corpus-en-pt-v1.0.tar.gz",
        "membros": {
            "opus-100-corpus/v1.0/supervised/en-pt/opus.en-pt-test.en": "opus/opus.en-pt-test.en",
            "opus-100-corpus/v1.0/supervised/en-pt/opus.en-pt-test.pt": "opus/opus.en-pt-test.pt",
        },
    },
}


def sha256(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def hashes_esperados() -> dict:
    """Lê os hashes de fonte/referência registrados na auditoria dos experimentos."""
    auditoria = json.loads((RAIZ / "audit" / "datasets.json").read_text(encoding="utf-8"))
    esperado = {}
    for item in auditoria:
        nome = item["dataset"]
        destinos = list(FONTES[nome]["membros"].values())
        esperado[destinos[0]] = item["source_sha256"]     # arquivo em inglês
        esperado[destinos[1]] = item["reference_sha256"]  # arquivo em português
    return esperado


def main(destino_dados: str = "data") -> int:
    esperado = hashes_esperados()
    pasta = RAIZ / destino_dados
    divergencias = 0
    with tempfile.TemporaryDirectory() as tmp:
        for nome, fonte in FONTES.items():
            pacote = Path(tmp) / Path(fonte["url"]).name
            print(f"Baixando {nome}: {fonte['url']}")
            urllib.request.urlretrieve(fonte["url"], pacote)
            with tarfile.open(pacote, "r:gz") as tar:
                for membro, relativo in fonte["membros"].items():
                    arquivo = tar.extractfile(membro)
                    if arquivo is None:
                        raise SystemExit(f"Membro não encontrado no pacote: {membro}")
                    dados = arquivo.read()
                    saida = pasta / relativo
                    saida.parent.mkdir(parents=True, exist_ok=True)
                    saida.write_bytes(dados)
                    ok = sha256(dados) == esperado[relativo]
                    divergencias += not ok
                    print(f"  {relativo}: {'hash confere' if ok else 'HASH DIFERENTE do usado nos experimentos'}")
    if divergencias:
        print("Atenção: há arquivos diferentes dos usados no artigo. Os resultados podem não ser comparáveis.")
        return 1
    print("Dados idênticos aos dos experimentos. Rode: python executar.py validate")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
