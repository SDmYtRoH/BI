"""Re-creates the presentation pictures in img/ from the repository's results (after the data change).

    python docs/latex/make_figures.py          # first: the documentation figures (obr_*.pdf)
    python docs/prezentacia/make_figures.py    # then: img/obr_*.png and img/roc_*.png

img/ef_signal.png, img/rytmus_stlacenia.png and img/fourier_*.png show the raw signal of one healthy person
(made for the video from the raw recordings, which are not in the repository): they are kept as they are.
Needs matplotlib, pandas, scikit-learn and pymupdf.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pymupdf
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
IMG = HERE / "img"
BG, INK, MUTED = "#FCFCFB", "#1F2328", "#6B6E73"
HEALTHY, PATIENT = "#2A78D6", "#EB6834"
DOC_FIGURES = ["obr_ef_parametre", "obr_rytmus_parametre", "obr_normy", "obr_klasifikator"]

plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": MUTED,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def documentation_figures():
    for name in DOC_FIGURES:
        pymupdf.open(REPO / "docs" / "latex" / "obrazky" / f"{name}.pdf")[0].get_pixmap(dpi=200).save(IMG / f"{name}.png")


def roc_figures():
    """Slide 'ROC krivka a AUC': predictions of the model of both exercises for people it did not see."""
    oof = pd.read_csv(REPO / "outputs" / "combined" / "classifier_oof.csv")
    y, score = oof["patient"], oof["logistická regresia | EXACT_FORCE + rytmus"]
    threshold = 0.5

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    bins = np.linspace(0, 1, 21)
    ax.hist(score[y == 0], bins=bins, color=HEALTHY, alpha=0.65, label="zdraví")
    ax.hist(score[y == 1], bins=bins, color=PATIENT, alpha=0.75, label="pacienti")
    ax.axvline(threshold, color=INK, lw=2, ls="--")
    ax.text(threshold + 0.02, ax.get_ylim()[1] * 0.6, "hranica 0,5", color=INK, fontsize=15, va="top")
    ax.set_xlabel("pravdepodobnosť „pacient“ podľa modelu")
    ax.set_ylabel("počet osôb")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(IMG / "roc_histogram.png", dpi=200)
    plt.close(fig)

    fpr, tpr, thresholds = roc_curve(y, score)
    k = int(np.argmin(np.abs(thresholds - threshold)))
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.fill_between(fpr, tpr, color=HEALTHY, alpha=0.12, step="post")
    ax.plot(fpr, tpr, color=INK, lw=2.4, drawstyle="steps-post")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=":")
    ax.plot(fpr[k], tpr[k], "o", color=PATIENT, ms=11)
    ax.text(fpr[k] + 0.04, tpr[k] - 0.06, "hranica 0,5", color=PATIENT, fontsize=15)
    ax.text(0.55, 0.3, "plocha = AUC", color=HEALTHY, fontsize=17, fontweight="bold")
    ax.text(0.6, 0.52, "náhoda", color=MUTED, fontsize=14, rotation=38)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("1 − špecificita (zdraví označení za pacientov)")
    ax.set_ylabel("citlivosť (nájdení pacienti)")
    fig.tight_layout()
    fig.savefig(IMG / "roc_krivka.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    documentation_figures()
    roc_figures()
    print("img/ updated:", ", ".join(DOC_FIGURES + ["roc_histogram", "roc_krivka"]))
