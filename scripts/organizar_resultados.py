"""Copia os resultados dos experimentos para a pasta resultados/ do repositório.

Uso (na raiz do projeto):
    python scripts/organizar_resultados.py resultados_completos.zip analise_20261108_152452.zip
    python scripts/organizar_resultados.py resultados_completos.zip analise.zip --com-records

O que é copiado:
  * de resultados_completos.zip: para cada configuração <conjunto>_<modelo>_<precisão>,
    translations.csv, metadata.json, server_properties.json, server.log, session_*.json
    e, em evaluations/<id>/, sentence_metrics.csv, summary.csv, summary.json e
    evaluation.json; também os logs gerais de execução/retomada/erros;
  * de analise_*.zip: tudo (resumo_geral.csv e as pastas quantizacao/ e tamanho/).

O que NÃO é copiado: o cache do BERTScore (evaluations/<id>/cache/) e, salvo com
--com-records, os registros por frase em records/ (o translations.csv já contém fonte,
referência, saída bruta e flags de cada frase).

Ao final, o script informa o tamanho total e avisa se algum arquivo passa de 95 MB
(o GitHub recusa arquivos acima de 100 MB).
"""
import argparse
import re
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CONFIG = re.compile(r"(?:^|/)((?:flores|opus)_(?:135M|360M|1\.7B)_(?:FP16|Q8_0|Q4_K_M))/(.+)$")
AVALIACAO = {"sentence_metrics.csv", "summary.csv", "summary.json", "evaluation.json"}
RAIZ_CONFIG = re.compile(r"^(translations\.csv|metadata\.json|server_properties\.json|server\.log|session_.*\.json|.*\.log)$")


def copiar(zipf: zipfile.ZipFile, membro: str, destino: Path) -> int:
    destino.parent.mkdir(parents=True, exist_ok=True)
    dados = zipf.read(membro)
    destino.write_bytes(dados)
    return len(dados)


def manter(resto: str, com_records: bool) -> bool:
    """Decide se um arquivo dentro da pasta de uma configuração deve ir para o repositório."""
    partes = resto.split("/")
    if "cache" in partes:
        return False
    if partes[0] == "records":
        return com_records
    if partes[0] == "evaluations":
        return partes[-1] in AVALIACAO
    return len(partes) == 1 and bool(RAIZ_CONFIG.match(partes[0]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("completos", help="resultados_completos.zip")
    p.add_argument("analise", nargs="?", help="analise_<data>.zip (opcional)")
    p.add_argument("--destino", default="resultados")
    p.add_argument("--com-records", action="store_true")
    a = p.parse_args()
    destino = RAIZ / a.destino
    total, grandes = 0, []

    with zipfile.ZipFile(a.completos) as z:
        for membro in z.namelist():
            nome = membro.replace("\\", "/")  # zips criados no Windows usam barra invertida
            if nome.endswith("/"):
                continue
            m = CONFIG.search(nome)
            if m and manter(m.group(2), a.com_records):
                alvo = destino / "execucoes" / m.group(1) / m.group(2)
            elif not m and nome.lower().endswith((".log", ".txt", ".json")):
                alvo = destino / "logs_gerais" / Path(nome).name  # logs de execução/retomada/erros
            else:
                continue
            n = copiar(z, membro, alvo)
            total += n
            if n > 95 * 1024 * 1024:
                grandes.append(alvo)

    with (zipfile.ZipFile(a.analise) if a.analise else zipfile.ZipFile(__import__("io").BytesIO(), "w")) as z:
        for membro in z.namelist():
            nome = membro.replace("\\", "/")
            if not nome.endswith("/"):
                total += copiar(z, membro, destino / "analises" / nome)

    print(f"Copiado para {destino} ({total / 1024 / 1024:.1f} MB).")
    for g in grandes:
        print(f"Arquivo acima de 95 MB (use Git LFS ou um link externo): {g}")


if __name__ == "__main__":
    main()
