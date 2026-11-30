"""Fig. (dataset): annotated time per class and segment-length distribution.

    python make_dataset_figure.py [--data data]

Reads the segment annotations (metadata.csv) and writes dataset_stats.pdf next to this file.
"""
import argparse
import csv
import os
import statistics as st
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["Giới thiệu", "Sơ chế", "Cắt thái", "Tẩm ướp/Trộn", "Xào/Nấu", "Nêm nếm", "Trình bày"]
LABELS_EN = ["Introduction", "Preparation", "Cutting", "Marinating/Mixing", "Cooking", "Seasoning", "Plating"]
BLUE, INK, MUTED = "#2a78d6", "#0b0b0b", "#52514e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(args.data, "metadata.csv"), encoding="utf8")))
    lens = {l: [] for l in LABELS}
    for r in rows:
        lens[unicodedata.normalize("NFC", r["label"])].append(float(r["end"]) - float(r["start"]))
    allx = [x for v in lens.values() for x in v]

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 1.6), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) annotated minutes per class, sorted, with segment counts as direct labels
    order = sorted(range(len(LABELS)), key=lambda i: sum(lens[LABELS[i]]))
    mins = [sum(lens[LABELS[i]]) / 60 for i in order]
    names = [f"{LABELS_EN[i]}" for i in order]
    a.barh(range(len(order)), mins, color=BLUE, height=0.7)
    for y, (i, m) in enumerate(zip(order, mins)):
        a.text(m + 3, y, f"{len(lens[LABELS[i]])} seg.", va="center", fontsize=6.5, color=MUTED)
    a.set_yticks(range(len(order)), names)
    a.set_xlabel("Annotated time (min)")
    a.set_xlim(0, max(mins) * 1.32)
    a.set_title("(a) Time and segments per class", fontsize=8, color=INK)

    # (b) segment length histogram, 5 s bins, clipped at 80 s (longer ones in last bin)
    cap = 80
    b.hist([min(x, cap - 1e-6) for x in allx], bins=range(0, cap + 1, 5), color=BLUE,
           edgecolor="white", linewidth=0.8)
    med = st.median(allx)
    b.axvline(med, color=INK, lw=0.8, ls="--")
    b.text(med + 1.5, b.get_ylim()[1] * 0.9, f"median {med:.1f} s", fontsize=6.5, color=INK)
    b.set_xlabel(f"Segment length (s; last bin $\\geq${cap - 5})")
    b.set_ylabel("Segments")
    b.set_title("(b) Segment length", fontsize=8, color=INK)

    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    out = os.path.join(HERE, "dataset_stats.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print("wrote", out, "| segments", len(allx), "| >= cap:", sum(x >= cap for x in allx))


if __name__ == "__main__":
    main()
