"""Gera as figuras do artigo (artigo/figuras/*.pdf).

Os valores abaixo são os agregados de resultados/analises/resumo_geral.csv
(Tabelas 2, 3 e 7 do artigo) e os valores da Tabela 2 de Tamiosso et al. (2026)
para a família SmolLM2. Ficam escritos aqui, e não lidos do CSV, para que as
figuras possam ser regeneradas sem os pacotes de resultados.

Uso: python scripts/gerar_figuras.py
"""
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAIDA = Path(__file__).resolve().parents[1] / "artigo" / "figuras"
SAIDA.mkdir(parents=True, exist_ok=True)

MODELOS = ["135M", "360M", "1,7B"]
PRECISOES = ["FP16", "Q8_0", "Q4_K_M"]
# Paleta categórica validada (azul, laranja, verde-água) + marcadores distintos,
# para que a precisão não dependa só da cor.
COR = {"FP16": "#257de0", "Q8_0": "#f47230", "Q4_K_M": "#00b894"}
MARCA = {"FP16": "o", "Q8_0": "s", "Q4_K_M": "^"}
TEXTO, GRADE, EIXO = "#333333", "#e7e7e7", "#c2c2c2"

# (conjunto, métrica) -> {precisão: [135M, 360M, 1,7B]}
R = {
    ("FLORES", "BLEU"): {"FP16": [0.17, 3.05, 17.55], "Q8_0": [0.18, 3.15, 17.06], "Q4_K_M": [0.18, 1.75, 14.74]},
    ("FLORES", "chrF"): {"FP16": [9.38, 24.75, 45.10], "Q8_0": [9.63, 24.63, 44.88], "Q4_K_M": [9.16, 20.12, 42.01]},
    ("FLORES", "BERTScore"): {"FP16": [.479, .640, .762], "Q8_0": [.482, .640, .760], "Q4_K_M": [.487, .609, .737]},
    ("OPUS", "BLEU"): {"FP16": [0.20, 2.18, 12.79], "Q8_0": [0.18, 2.26, 12.43], "Q4_K_M": [0.19, 1.35, 12.16]},
    ("OPUS", "chrF"): {"FP16": [7.27, 20.01, 37.49], "Q8_0": [7.36, 19.98, 37.35], "Q4_K_M": [7.34, 16.24, 35.15]},
    ("OPUS", "BERTScore"): {"FP16": [.485, .649, .737], "Q8_0": [.489, .651, .735], "Q4_K_M": [.516, .630, .714]},
}
# Tabela 7 (FLORES): tokens/s e tamanho do GGUF em MB
VAZAO = {"FP16": [231, 158, 46], "Q8_0": [267, 201, 77], "Q4_K_M": [309, 219, 99]}
GGUF = {"FP16": [271, 726, 3425], "Q8_0": [145, 386, 1820], "Q4_K_M": [106, 271, 1056]}
# Tamiosso et al. (2026), Tabela 2, linha SmolLM (média ± dp entre variantes)
ARTIGO = {("FLORES", "BLEU"): (4.20, 5.18), ("FLORES", "chrF"): (24.23, 13.96),
          ("OPUS", "BLEU"): (2.44, 3.40), ("OPUS", "chrF"): (14.70, 11.97)}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": EIXO,
                     "axes.labelcolor": TEXTO, "xtick.color": TEXTO, "ytick.color": TEXTO,
                     "axes.spines.top": False, "axes.spines.right": False})


def eixo(ax):
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


# Figura 1: qualidade x tamanho, por precisão (2 conjuntos x 3 métricas)
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
for i, conj in enumerate(["FLORES", "OPUS"]):
    for j, met in enumerate(["BLEU", "chrF", "BERTScore"]):
        ax = axes[i][j]
        for p in PRECISOES:
            ax.plot(MODELOS, R[(conj, met)][p], color=COR[p], marker=MARCA[p], markersize=5,
                    linewidth=1.6, label=p)
        ax.set_title(f"{conj}: {met}" + (" F1" if met == "BERTScore" else ""), fontsize=9, color=TEXTO)
        eixo(ax)
axes[1][1].set_xlabel("Tamanho do modelo SmolLM2")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(SAIDA / "fig1_qualidade_tamanho.pdf")
plt.close(fig)

# Figura 2: BLEU x vazão no FLORES (custo-benefício)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for p in PRECISOES:
    ax.plot(VAZAO[p], R[("FLORES", "BLEU")][p], linestyle="none", marker=MARCA[p], color=COR[p],
            markersize=7, markeredgecolor="white", markeredgewidth=1, label=p)
for k, m in enumerate(MODELOS):
    x = [VAZAO[p][k] for p in PRECISOES]
    y = [R[("FLORES", "BLEU")][p][k] for p in PRECISOES]
    ax.plot(x, y, color=EIXO, linewidth=0.8, zorder=0)
    ax.annotate(m, (max(x), max(y)), xytext=(6, 2), textcoords="offset points", color=TEXTO, fontsize=8)
ax.set_xlabel("Vazão (tokens gerados por segundo)")
ax.set_ylabel("BLEU de corpus (FLORES-101)")
ax.legend(frameon=False, loc="center right")
eixo(ax)
fig.tight_layout()
fig.savefig(SAIDA / "fig2_bleu_vazao.pdf")
plt.close(fig)

# Figura 3: média da família SmolLM2 - artigo x replicação
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6))
for ax, met in zip(axes, ["BLEU", "chrF"]):
    xs = range(2)
    for d, (fonte, cor) in enumerate([("Artigo", "#257de0"), ("Replicação", "#f47230")]):
        medias, dps = [], []
        for conj in ["FLORES", "OPUS"]:
            if fonte == "Artigo":
                m, s = ARTIGO[(conj, met)]
            else:
                v = [x for p in PRECISOES for x in R[(conj, met)][p]]
                m, s = st.mean(v), st.stdev(v)
            medias.append(m); dps.append(s)
        pos = [x + (d - 0.5) * 0.36 for x in xs]
        ax.bar(pos, medias, width=0.34, color=cor, label=fonte, yerr=dps, capsize=3,
               error_kw={"ecolor": TEXTO, "elinewidth": 0.8}, edgecolor="white", linewidth=1)
        for x, m in zip(pos, medias):
            ax.text(x, 0.6, f"{m:.1f}", ha="center", va="bottom", fontsize=7, color="white")
    ax.set_xticks(list(xs)); ax.set_xticklabels(["FLORES-101", "OPUS-100"])
    ax.set_title(f"{met} médio da família (± dp)", fontsize=9, color=TEXTO)
    eixo(ax)
axes[0].legend(frameon=False, loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(SAIDA / "fig3_artigo_vs_replicacao.pdf")
plt.close(fig)
print("Figuras em", SAIDA)
