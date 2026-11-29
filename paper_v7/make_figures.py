"""Figure de l'article v7 : gains mesurés sur notes humaines tenues à l'écart.

Toutes les valeurs proviennent des rapports du dépôt (aucune n'est un score du
leaderboard) :
- ParlaSent EN 6 niveaux : docs/V7_TEXT_MODEL.md (Spearman, TF-IDF+Ridge -> mélange PPMI+SVD) ;
- Cochrane V / A et Gennaro-Ash : docs/V7_POLITICAL_LABELS.md (CV 5 plis groupés par
  orateur, Spearman moyen par pli ; précision par paire en CV par paire) ;
- EmoBank test A : rapport de models/emobank_neural_polit_punct.joblib (Pearson,
  professeur politique sans puis avec ponctuation) ;
- Fidélité du pont : rapport de models/v7_mimic_polit_punct.joblib (Pearson hors pli,
  GroupKFold 5 plis par séance, 150 000 discours anglais ; colonnes v7 antérieures -> pont v2).

Usage : python paper_v7/make_figures.py
"""
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "fig_gains.png"

# (étape, mesure, avant, après)
ROWS = [
    ("1", "ParlaSent EN, valence (ρ)", 0.4925, 0.6170),
    ("2", "Cochrane, valence (ρ, CV)", 0.6209, 0.7264),
    ("2", "Cochrane, éveil (ρ, CV)", 0.2660, 0.3822),
    ("2", "Gennaro-Ash, précision par paire", 0.8124, 0.8515),
    ("3", "EmoBank test, éveil (r)", 0.3722, 0.4576),
    ("4", "Fidélité du pont, valence (r)", 0.9145, 0.9224),
    ("4", "Fidélité du pont, éveil (r)", 0.8650, 0.8955),
]

BEFORE = "#bdbcb6"  # gris neutre : configuration de référence
AFTER = "#2a78d6"   # bleu : composante ajoutée
INK = "#1f1f1e"
MUTED = "#5f5e5a"


def fr(x: float) -> str:
    """Formate un nombre à deux décimales avec la virgule française."""
    q = Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(q).replace(".", ",")


def main() -> None:
    """Trace le diagramme en barres avant/après et l'enregistre en PNG (300 dpi)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.4})
    fig, ax = plt.subplots(figsize=(3.45, 3.0), dpi=300)
    n = len(ROWS)
    h = 0.36
    for i, (step, label, b, a) in enumerate(ROWS):
        y = n - 1 - i
        ax.barh(y + h / 2 + 0.01, b, height=h, color=BEFORE, edgecolor="white", linewidth=0.6)
        ax.barh(y - h / 2 - 0.01, a, height=h, color=AFTER, edgecolor="white", linewidth=0.6)
        ax.text(1.03, y, f"{fr(b)} → {fr(a)}", va="center", fontsize=7.0, color=INK,
                clip_on=False)
        ax.text(-0.02, y, f"[{step}] {label}", va="center", ha="right", fontsize=7.0, color=INK)
    ax.set_yticks([])
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0,5", "1"], fontsize=6.8, color=MUTED)
    ax.xaxis.grid(True, color="#e4e3df", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#a9a8a3")
    ax.tick_params(axis="x", length=0)
    ax.bar(0, 0, color=BEFORE, label="avant")
    ax.bar(0, 0, color=AFTER, label="après")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=7.0, handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    fig.subplots_adjust(left=0.53, right=0.79, top=0.92, bottom=0.07)
    fig.savefig(OUT, dpi=300)
    print(OUT)


if __name__ == "__main__":
    main()
