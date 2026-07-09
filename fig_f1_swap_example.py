# -*- coding: utf-8 -*-
"""F1 (swap example) — modality-swap counterexample for the Intro motivation.
STRICTLY data-conforming clinical version: every entry is a real code from our MIMIC-IV ICD-9
global vocab (mimic_iv_icd9_code_to_index.pkl) — shown with its actual vocab token. A coherent
diabetes record (D_250 + M_INSULIN + L_50852 HbA1c + P_950 eye exam) has ONE modality (Lab tests)
swapped for another patient's same-modality code (cardiac L_51003 Troponin T). The data is code
PRESENCE only (no lab values), so no numeric values are shown. Every code stays individually real
and the code marginals are unchanged, yet the record is no longer one clinically consistent patient.
Pairs with F1_teaser to form the F1 motivation figure. Schematic; no data/torch."""
import os
from _env import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGDIR = os.path.join(ROOT, "figs")
BLUE, RED = "#4f86b8", "#d1495b"
MODS = ["Diagnoses", "Medications", "Lab tests", "Procedures"]
# one internally coherent diabetes record (Patient A); each is a REAL token in our vocab
REAL = [("Diabetes mellitus", "D_250"), ("Insulin", "M_INSULIN"),
        ("Hemoglobin A1c", "L_50852"), ("Eye examination", "P_950")]
# swapped record: the Lab modality is taken from another (cardiac) patient -> incongruous
SWAP = list(REAL); SWAP[2] = ("Troponin T", "L_51003")


def cell(ax, x, y, w, h, name, code, fc, ec, namecol):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.03",
                 fc=fc, ec=ec, lw=1.8))
    ax.text(x + w / 2, y + h * 0.60, name, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=namecol)
    ax.text(x + w / 2, y + h * 0.27, code, ha="center", va="center", fontsize=8,
            family="monospace", color="0.5")


def main():
    fig, ax = plt.subplots(figsize=(10.6, 4.7)); ax.axis("off")
    ax.set_xlim(0, 11); ax.set_ylim(0, 5)
    w, h, gap, x0 = 2.0, 1.12, 0.3, 1.75
    yR, yS = 3.0, 1.12                          # top (real) / bottom (swapped) row y
    ax.text(x0 - 0.22, yR + h / 2, "Real record\n(Patient A)", ha="right", va="center",
            fontsize=10.5, fontweight="bold", color=BLUE)
    ax.text(x0 - 0.22, yS + h / 2, "Modality-\nswapped", ha="right", va="center",
            fontsize=10.5, fontweight="bold", color=RED)
    for i, m in enumerate(MODS):
        ax.text(x0 + i * (w + gap) + w / 2, 4.55, m, ha="center", fontsize=10, color="0.3")
    for i in range(4):
        x = x0 + i * (w + gap)
        cell(ax, x, yR, w, h, REAL[i][0], REAL[i][1], "#eef3f8", BLUE, BLUE)
        if i == 2:
            cell(ax, x, yS, w, h, SWAP[i][0], SWAP[i][1], "#fdecee", RED, RED)
        else:
            cell(ax, x, yS, w, h, REAL[i][0], REAL[i][1], "#eef3f8", BLUE, BLUE)
    xc = x0 + 2 * (w + gap) + w / 2
    ax.annotate("", xy=(xc, yS + h + 0.03), xytext=(xc, yR - 0.03), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
    ax.text(xc + 0.18, (yR + yS + h) / 2, "swap one\nmodality", ha="left", va="center", fontsize=8.5, color=RED)
    ax.text(x0 + 2 * (w + gap) + w / 2, 0.42,
            "Every code is individually real and the code marginals are unchanged —\n"
            "yet the record no longer describes one clinically consistent patient.",
            ha="center", va="center", fontsize=10.5)
    p = os.path.join(FIGDIR, "F1_swap_example.png")
    fig.savefig(p, dpi=160, facecolor="white", bbox_inches="tight"); print("saved", p, flush=True)


if __name__ == "__main__":
    main()
