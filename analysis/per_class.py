"""Per-class analysis (Sect. 6.4) from the saved test predictions of the 5-fold CV (protocol v2_cv5).

    python per_class.py        (lv env: needs torch + matplotlib)

Inputs: preds/<model>_ConvNeXtV2_<modality>_f<fold>_s0.pt written by the v2 notebooks 03/04
(keys videos, y_true, y_pred, annotated, confusion; frames on the 2 FPS timeline) for
  bilstm   = BiLSTM-CRF, visual+text
  visual   = MS-TCN++,   visual only
  vt       = MS-TCN++,   visual+text  (configuration selected on validation F1@50)
Every video is in exactly one test fold, so pooling the five folds gives one prediction per
video for all 200 videos. Per-class F1 is reported as mean +- std over the five folds.
Outputs: per_class.csv, table_per_class.tex, per_video_f1.csv, segment_lengths.csv,
         ../figures/confusion.pdf (MS-TCN++ visual+text), ../figures/timelines.pdf
(the fixed-split, three-seed versions are kept in ../archive/v1_fixed_split/).
"""
import csv
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import vitas_common as vc  # noqa: E402  (metric definitions used for the paper)

EN = vc.LABELS_EN
CFG = {"bilstm": "bilstm-crf_ConvNeXtV2_visual+text",
       "visual": "mstcn++_ConvNeXtV2_visual",
       "vt": "mstcn++_ConvNeXtV2_visual+text"}
FOLDS = [0, 1, 2, 3, 4]
SHORT_S = 5.0   # "short" predicted segment, seconds
# categorical palette (fixed order; validated reference palette of the dataviz skill)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#333333", "#6250d6"]
INK, MUTED = "#0b0b0b", "#52514e"


def load(cfg, fold):
    return torch.load(os.path.join(HERE, "preds", f"{CFG[cfg]}_f{fold}_s0.pt"), weights_only=False)


def frame_f1(cm):
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(cm.sum(1), 1)
    return 100 * 2 * p * r / np.maximum(p + r, 1e-9)


def seg_lengths(labels_list):
    out = []
    for lab in labels_list:
        _, s, e = vc.to_segments(lab)
        out += [(b - a) / vc.FPS for a, b in zip(s, e)]
    return np.array(out)


def pm(x, d=1):
    return f"{x.mean():.{d}f}$\\pm${x.std(ddof=1):.{d}f}"


def f1_at(o, thr=0.5):
    return np.array([100 * 2 * tp / max(2 * tp + fp + fn, 1)
                     for tp, fp, fn in [vc.f_score_counts(p, g, thr) for p, g in zip(o["y_pred"], o["y_true"])]])


def main():
    runs = {c: [load(c, k) for k in FOLDS] for c in CFG}
    for k in range(len(FOLDS)):   # same test videos and labels in every configuration of a fold
        ref = runs["vt"][k]
        for c in CFG:
            o = runs[c][k]
            assert o["videos"] == ref["videos"], (c, k)
            assert all((a == b).all() for a, b in zip(o["y_true"], ref["y_true"])), (c, k)
    # pooled over folds: one prediction per video
    pool = {c: {key: [x for o in runs[c] for x in o[key]] for key in ("videos", "y_true", "y_pred")} for c in CFG}
    ref = pool["vt"]
    assert len(set(ref["videos"])) == len(ref["videos"]), "a video is in more than one test fold"
    print(len(ref["videos"]), "test videos pooled over", len(FOLDS), "folds")

    # ---- per-class frame F1 (per fold, then mean +- std over folds)
    f1 = {c: np.array([frame_f1(vc.confusion_matrix(o["y_true"], o["y_pred"])) for o in runs[c]]) for c in CFG}
    support = np.bincount(np.concatenate(ref["y_true"]), minlength=vc.NUM_CLASSES)
    with open(os.path.join(HERE, "per_class.csv"), "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "test_frames"] + [f"f1_{c}_{s}" for c in CFG for s in ("mean", "std")]
                   + ["text_gain_mean", "text_gain_min_fold", "text_gain_max_fold", "text_gain_folds_positive",
                      "mstcn_minus_bilstm_mean", "mstcn_minus_bilstm_min_fold", "mstcn_minus_bilstm_max_fold",
                      "mstcn_minus_bilstm_folds_positive"])
        for k in range(vc.NUM_CLASSES):
            g = f1["vt"][:, k] - f1["visual"][:, k]
            m = f1["vt"][:, k] - f1["bilstm"][:, k]
            w.writerow([EN[k], support[k]] + [f"{v:.2f}" for c in CFG for v in (f1[c][:, k].mean(), f1[c][:, k].std(ddof=1))]
                       + [f"{g.mean():.2f}", f"{g.min():.2f}", f"{g.max():.2f}", int((g > 0).sum()),
                          f"{m.mean():.2f}", f"{m.min():.2f}", f"{m.max():.2f}", int((m > 0).sum())])
        mac = {c: f1[c].mean(1) for c in CFG}
        w.writerow(["macro", support.sum()] + [f"{v:.2f}" for c in CFG for v in (mac[c].mean(), mac[c].std(ddof=1))]
                   + [f"{(mac['vt'] - mac['visual']).mean():.2f}", "", "", int(((mac['vt'] - mac['visual']) > 0).sum()),
                      f"{(mac['vt'] - mac['bilstm']).mean():.2f}", "", "", int(((mac['vt'] - mac['bilstm']) > 0).sum())])

    lines = [r"\begin{tabular}{lrccc}", r"\toprule",
             r" & & BiLSTM-CRF & \multicolumn{2}{c}{MS-TCN++} \\", r"\cmidrule(lr){3-3}\cmidrule(lr){4-5}",
             r"Class & Frames & Visual + text & Visual & Visual + text \\", r"\midrule"]
    for k in range(vc.NUM_CLASSES):
        cells = []
        best = max(f1[c][:, k].mean() for c in CFG)
        for c in CFG:
            t = pm(f1[c][:, k])
            if abs(f1[c][:, k].mean() - best) < 1e-9:
                t = r"\textbf{" + t.split("$")[0] + "}$" + "$".join(t.split("$")[1:])
            cells.append(t)
        lines.append(f"{EN[k]} & {support[k]} & " + " & ".join(cells) + r" \\")
    # macro row: bold the best mean as in the class rows (the caption says "best mean per row")
    best_mac = max(f1[c].mean(1).mean() for c in CFG)
    mac_cells = []
    for c in CFG:
        t = pm(f1[c].mean(1))
        if abs(f1[c].mean(1).mean() - best_mac) < 1e-9:
            t = r"\textbf{" + t.split("$")[0] + "}$" + "$".join(t.split("$")[1:])
        mac_cells.append(t)
    lines += [r"\midrule", "Macro avg. & & " + " & ".join(mac_cells) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "table_per_class.tex"), "w", encoding="utf8").write("\n".join(lines) + "\n")

    # ---- predicted segment lengths (fragmentation), pooled over the 200 test videos
    gt_len = seg_lengths(ref["y_true"])
    with open(os.path.join(HERE, "segment_lengths.csv"), "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "segments", "median_s", f"share_shorter_than_{SHORT_S:g}s"])
        w.writerow(["ground_truth", len(gt_len), f"{np.median(gt_len):.2f}", f"{(gt_len < SHORT_S).mean():.4f}"])
        for c in CFG:
            L = seg_lengths(pool[c]["y_pred"])
            w.writerow([c, len(L), f"{np.median(L):.2f}", f"{(L < SHORT_S).mean():.4f}"])

    # ---- per-video F1@50 (one test prediction per video) to pick qualitative examples
    pv = {c: f1_at(pool[c]) for c in CFG}
    vids = ref["videos"]
    with open(os.path.join(HERE, "per_video_f1.csv"), "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "frames", "gt_segments"] + [f"f1@50_{c}" for c in CFG])
        for i, v in enumerate(vids):
            w.writerow([v, len(ref["y_true"][i]), len(vc.to_segments(ref["y_true"][i])[0])]
                       + [f"{pv[c][i]:.1f}" for c in CFG])

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "pdf.fonttype": 42})

    # ---- confusion matrix, MS-TCN++ visual+text, pooled over folds, row-normalised (recall)
    cm = vc.confusion_matrix(ref["y_true"], ref["y_pred"]).astype(float)
    cmn = 100 * cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 55 else INK)
    ax.set_xticks(range(7), EN, rotation=40, ha="right")
    ax.set_yticks(range(7), EN)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "confusion.pdf"))
    fig.savefig(os.path.join(FIG, "confusion.png"), dpi=200)

    # ---- timelines: (a) the video where text helps MS-TCN++ most, (b) the worst video for it
    order = np.argsort(pv["vt"])
    picks = [("a", int(np.argmax(pv["vt"] - pv["visual"]))), ("b", int(order[0]))]
    cmap = ListedColormap(PAL)
    fig, axes = plt.subplots(len(picks), 1, figsize=(4.8, 1.0 * len(picks) + 0.35))
    for ax, (tag, i) in zip(axes, picks):
        rows = [("Ground truth", ref["y_true"][i]),
                ("BiLSTM-CRF (V+T)", pool["bilstm"]["y_pred"][i]),
                ("MS-TCN++ (V)", pool["visual"]["y_pred"][i]),
                ("MS-TCN++ (V+T)", pool["vt"]["y_pred"][i])]
        T = len(ref["y_true"][i])
        for r, (_, lab) in enumerate(rows):
            ax.imshow(np.asarray(lab)[None, :], aspect="auto", cmap=cmap, vmin=-0.5, vmax=6.5,
                      extent=(0, T / vc.FPS, r + 0.85, r + 0.15), interpolation="nearest")
        ax.set_ylim(len(rows), 0)
        ax.set_yticks([r + 0.5 for r in range(len(rows))], [n for n, _ in rows], fontsize=7)
        ax.set_xlim(0, T / vc.FPS)
        ax.set_title(f"({tag}) F1@50: BiLSTM-CRF {pv['bilstm'][i]:.0f}, "
                     f"MS-TCN++ V {pv['visual'][i]:.0f}, V+T {pv['vt'][i]:.0f}",
                     fontsize=7.5, loc="left", color=INK)
        ax.tick_params(length=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[-1].set_xlabel("Time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PAL[k]) for k in range(7)]
    fig.legend(handles, EN, loc="lower center", ncol=7, fontsize=6, frameon=False, handlelength=1.0,
               columnspacing=0.8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "timelines.pdf"))
    fig.savefig(os.path.join(FIG, "timelines.png"), dpi=200)

    print(open(os.path.join(HERE, "per_class.csv"), encoding="utf8").read())
    print(open(os.path.join(HERE, "segment_lengths.csv"), encoding="utf8").read())
    for t, i in picks:
        segs = vc.to_segments(ref["y_true"][i])
        print("picked", t, vids[i], f"{len(ref['y_true'][i]) / vc.FPS:.0f}s", "gt:",
              [(EN[l], round(a / vc.FPS, 1), round(b / vc.FPS, 1)) for l, a, b in zip(*segs)],
              {c: round(float(pv[c][i]), 1) for c in CFG})
        for c in CFG:
            ps = vc.to_segments(pool[c]["y_pred"][i])
            print("   ", c, [(EN[l], round(a / vc.FPS), round(b / vc.FPS)) for l, a, b in zip(*ps)])
    for c in ("bilstm", "vt"):
        cmc = vc.confusion_matrix(pool[c]["y_true"], pool[c]["y_pred"]).astype(float)
        cmcn = 100 * cmc / cmc.sum(1, keepdims=True)
        off = cmc - np.diag(np.diag(cmc))
        top = np.dstack(np.unravel_index(np.argsort(-off.ravel()), off.shape))[0][:5]
        print(c, "top confusions (gt->pred, % of gt row):", [(EN[a], EN[b], round(float(cmcn[a, b]), 1)) for a, b in top])
    print("worst 5 videos (vt):", [(vids[i][:40], round(float(pv['vt'][i]), 1)) for i in order[:5]])


if __name__ == "__main__":
    main()
