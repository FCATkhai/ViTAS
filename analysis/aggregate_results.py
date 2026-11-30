"""Aggregate per-seed rows of runs.csv into mean ± std and a LaTeX table (R8).

    python aggregate_results.py                  # reads runs.csv next to this file
    python aggregate_results.py --eval-frames annotated

Writes summary_<eval_frames>.csv, table_main_<eval_frames>.tex (2 FPS, visual+text),
table_ablation_<eval_frames>.tex (2 FPS, input modalities) and table_fps_<eval_frames>.tex
(configurations run at more than one FPS). Only protocol=repair_v1 rows are used;
numbers are never typed by hand.
"""
import argparse
import csv
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ["F1@10", "F1@25", "F1@50", "Edit", "MoF", "OSR", "boundary_P", "boundary_R"]
MODEL_NAME = {"bilstm-crf": "BiLSTM-CRF", "mstcn++": "MS-TCN++"}
# columns that show "mean $\pm$ std" in the LaTeX tables; the others show the mean only (readability)
STD_COLS = {"F1@50"}


def with_std(col, txt, std):
    return f"{txt}$\\pm${std}" if col in STD_COLS else txt


BACKBONE_ORDER = ["ResNet50", "EfficientNet", "ViT", "ConvNeXtV2", "VideoMAE"]
BACKBONE_TEX = {"ResNet50": "ResNet-50", "EfficientNet": "EfficientNet-B0", "ViT": "ViT-B/16", "ConvNeXtV2": "ConvNeXt V2-B", "VideoMAE": "VideoMAE-B (video)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs_cv5.csv"))
    ap.add_argument("--eval-frames", default="all", choices=["all", "annotated"])
    ap.add_argument("--protocol", default="v2_cv5")
    args = ap.parse_args()
    # output names: unchanged for the fixed-split protocol, suffixed otherwise (e.g. table_main_all_v2_cv5.tex)
    sfx = "" if args.protocol == "repair_v1" else f"_{args.protocol}"

    rows = [r for r in csv.DictReader(open(args.runs, encoding="utf8"))
            if r["protocol"] == args.protocol and r["eval_frames"] == args.eval_frames]
    groups = defaultdict(list)
    for r in rows:
        # which ASR produced the text features: "" = ChunkFormer (main protocol), else e.g. "whisper-small"
        asr = r["text_encoder"].split("+", 1)[1] if "+" in r["text_encoder"] else ""
        groups[(r["model"], r["backbone"], r["modality"], f"{float(r['fps']):g}", asr)].append(r)

    all_summary = []
    for key, rs in sorted(groups.items()):
        # replicates: seeds on the fixed split (repair_v1) or folds in cross-validation (v2_cv5)
        rep = "fold" if rs[0].get("fold", "") != "" else "seed"
        seeds = sorted({r[rep] for r in rs})
        if len(seeds) != len(rs):
            print(f"WARNING duplicate {rep}s for {key}: {[r[rep] for r in rs]} (latest rows are not deduplicated)")
        out = {"model": key[0], "backbone": key[1], "modality": key[2], "fps": key[3],
               "asr": key[4] or "chunkformer", "n_seeds": len(rs), "seeds": " ".join(seeds)}
        for m in METRICS + ["val_F1@50"]:
            xs = [float(r[m]) for r in rs]
            out[f"{m}_mean"] = st.mean(xs)
            out[f"{m}_std"] = st.stdev(xs) if len(xs) > 1 else 0.0
        all_summary.append(out)
    # every table below uses the main protocol (ChunkFormer text) only, except the ASR table
    summary = [s for s in all_summary if s["asr"] == "chunkformer"]

    sfile = os.path.join(HERE, f"summary_{args.eval_frames}{sfx}.csv")
    with open(sfile, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summary[0]) if all_summary else ["model"])
        w.writeheader()
        for s in all_summary:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in s.items()})
    print("wrote", sfile, f"({len(summary)} configurations)")

    # LaTeX: main multimodal table, bold = best mean per column
    main_rows = [s for s in summary if s["modality"] == "visual+text" and s["fps"] == "2"]
    main_rows.sort(key=lambda s: (s["model"] != "bilstm-crf",
                                  BACKBONE_ORDER.index(s["backbone"]) if s["backbone"] in BACKBONE_ORDER else 99))
    cols = ["F1@10", "F1@25", "F1@50", "Edit", "MoF", "OSR"]
    best = {}
    for c in cols:
        vals = [s[f"{c}_mean"] for s in main_rows]
        if vals:
            best[c] = min(vals, key=lambda v: abs(v - 1)) if c == "OSR" else max(vals)
    lines = [
        r"\begin{tabular}{llcccccc}", r"\toprule",
        r"Model & Visual backbone & F1@10 & F1@25 & F1@50 & Edit & MoF & OSR \\", r"\midrule",
    ]
    prev = None
    for s in main_rows:
        if prev is not None and s["model"] != prev:
            lines.append(r"\midrule")
        cells = []
        for c in cols:
            txt = f"{s[c + '_mean']:.2f}" if c == "OSR" else f"{s[c + '_mean']:.1f}"
            std = f"{s[c + '_std']:.2f}" if c == "OSR" else f"{s[c + '_std']:.1f}"
            if abs(s[c + "_mean"] - best[c]) < 1e-9:
                txt = r"\textbf{" + txt + "}"
            cells.append(with_std(c, txt, std))
        name = MODEL_NAME.get(s["model"], s["model"]) if s["model"] != prev else ""
        lines.append(f"{name} & {BACKBONE_TEX.get(s['backbone'], s['backbone'])} & " + " & ".join(cells) + r" \\")
        prev = s["model"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    tfile = os.path.join(HERE, f"table_main_{args.eval_frames}{sfx}.tex")
    open(tfile, "w", encoding="utf8").write("\n".join(lines) + "\n")
    print("wrote", tfile)

    # LaTeX: modality ablation (R4), per model and backbone that has more than one modality
    MOD_ORDER = ["visual", "text", "visual+text"]
    MOD_TEX = {"visual": "Visual", "text": "Text (ASR)", "visual+text": "Visual + text"}
    abl = []
    for model in sorted({s["model"] for s in summary}, key=lambda m: m != "bilstm-crf"):
        for bb in BACKBONE_ORDER + sorted({s["backbone"] for s in summary} - set(BACKBONE_ORDER)):
            rs = [s for s in summary if s["model"] == model and s["backbone"] == bb and s["fps"] == "2"
                  and s["modality"] != "text"]
            if not any(s["modality"] == "visual" for s in rs):
                continue
            # text-only input does not use the visual backbone, so its row is shared by every backbone group
            rs += [s for s in summary if s["model"] == model and s["fps"] == "2" and s["modality"] == "text"][:1]
            if len({s["modality"] for s in rs}) > 1:
                abl.append(sorted(rs, key=lambda s: MOD_ORDER.index(s["modality"]) if s["modality"] in MOD_ORDER else 9))
    if abl:
        # compact layout for one temporal model: the text-only row once, then visual / visual+text per backbone
        def fmt_cells(s, best):
            cells = []
            for c in cols:
                txt = f"{s[c + '_mean']:.2f}" if c == "OSR" else f"{s[c + '_mean']:.1f}"
                std = f"{s[c + '_std']:.2f}" if c == "OSR" else f"{s[c + '_std']:.1f}"
                if best is not None and abs(s[c + "_mean"] - best[c]) < 1e-9:
                    txt = r"\textbf{" + txt + "}"
                cells.append(with_std(c, txt, std))
            return " & ".join(cells)
        lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
                 r"Visual backbone & Input & F1@10 & F1@25 & F1@50 & Edit & MoF & OSR \\", r"\midrule"]
        txt_row = next(s for s in abl[0] if s["modality"] == "text")
        lines.append(r"-- & Text (ASR) & " + fmt_cells(txt_row, None) + r" \\")
        for rs in abl:
            rs = [s for s in rs if s["modality"] != "text"]
            lines.append(r"\midrule")
            bestg = {c: (min if c == "OSR" else max)([s[f"{c}_mean"] for s in rs],
                                                      key=(lambda v: abs(v - 1)) if c == "OSR" else None)
                     for c in cols}
            for ri, s in enumerate(rs):
                bb = BACKBONE_TEX.get(s["backbone"], s["backbone"]) if ri == 0 else ""
                lines.append(f"{bb} & {MOD_TEX.get(s['modality'], s['modality'])} & " + fmt_cells(s, bestg) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        afile = os.path.join(HERE, f"table_ablation_{args.eval_frames}{sfx}.tex")
        open(afile, "w", encoding="utf8").write("\n".join(lines) + "\n")
        print("wrote", afile)

    # LaTeX: FPS sensitivity, per (model, backbone, modality) run at more than one FPS
    fgroups = defaultdict(list)
    for s in summary:
        fgroups[(s["model"], s["backbone"], s["modality"])].append(s)
    fgroups = {k: sorted(v, key=lambda s: float(s["fps"])) for k, v in fgroups.items() if len(v) > 1}
    # Boundary P/R in the FPS table: the 2.5 s tolerance of runs_cv5.csv is not a whole number of
    # frames at 1 and 5 FPS (effectively 2.0 s and 2.4 s), so use the equal 2.0 s tolerance
    # recomputed from the saved predictions by fps_boundaries.py.
    FPS_TOL_S = 2.0
    bfile = os.path.join(HERE, "fps_boundaries.csv")
    if fgroups and args.protocol == "v2_cv5" and os.path.exists(bfile):
        brows = [r for r in csv.DictReader(open(bfile, encoding="utf8"))
                 if r["eval_frames"] == args.eval_frames and float(r["tol_s"]) == FPS_TOL_S]
        for (model, bb, mod), rs in fgroups.items():
            if (model, bb, mod) != ("mstcn++", "ConvNeXtV2", "visual+text"):
                continue
            for s in rs:
                for m in ("boundary_P", "boundary_R"):
                    xs = [float(r[m]) for r in brows if float(r["fps"]) == float(s["fps"])]
                    assert len(xs) == 5, (s["fps"], m, len(xs))
                    s[f"{m}_mean"], s[f"{m}_std"] = st.mean(xs), st.stdev(xs)
        print(f"FPS table: boundary P/R at an equal {FPS_TOL_S} s tolerance from {os.path.basename(bfile)}")
    if fgroups:
        fcols = cols + ["boundary_P", "boundary_R"]
        single = len(fgroups) == 1   # one configuration: named in the caption, no Model/Input columns
        head = r"FPS & F1@10 & F1@25 & F1@50 & Edit & MoF & OSR & Bnd.\ P & Bnd.\ R \\"
        lines = [r"\begin{tabular}{" + ("" if single else "ll") + r"ccccccccc}", r"\toprule",
                 (head if single else r"Model & Input & " + head), r"\midrule"]
        for gi, (key, rs) in enumerate(sorted(fgroups.items())):
            if gi:
                lines.append(r"\midrule")
            bestg = {c: (min if c == "OSR" else max)([s[f"{c}_mean"] for s in rs],
                                                      key=(lambda v: abs(v - 1)) if c == "OSR" else None)
                     for c in fcols}
            for ri, s in enumerate(rs):
                cells = []
                for c in fcols:
                    txt = f"{s[c + '_mean']:.2f}" if c == "OSR" else f"{s[c + '_mean']:.1f}"
                    std = f"{s[c + '_std']:.2f}" if c == "OSR" else f"{s[c + '_std']:.1f}"
                    best_txt = f"{bestg[c]:.2f}" if c == "OSR" else f"{bestg[c]:.1f}"
                    if txt == best_txt:   # compare as printed, so ties after rounding are all bold
                        txt = r"\textbf{" + txt + "}"
                    cells.append(with_std(c, txt, std))
                if s["modality"] == "visual+text":
                    inp = BACKBONE_TEX.get(s["backbone"], s["backbone"]) + " + text"
                elif s["modality"] == "visual":
                    inp = BACKBONE_TEX.get(s["backbone"], s["backbone"])
                else:
                    inp = "Text (ASR)"
                name = MODEL_NAME.get(s["model"], s["model"]) if ri == 0 else ""
                prefix = "" if single else f"{name} & {inp if ri == 0 else ''} & "
                lines.append(prefix + f"{s['fps']} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        ffile = os.path.join(HERE, f"table_fps_{args.eval_frames}{sfx}.tex")
        open(ffile, "w", encoding="utf8").write("\n".join(lines) + "\n")
        print("wrote", ffile)

    # LaTeX: downstream ASR study, same (model, backbone, modality, fps) run with different transcripts
    agroups = defaultdict(list)
    for s in all_summary:
        if "text" in s["modality"]:
            bb = s["backbone"] if "visual" in s["modality"] else ""
            agroups[(s["model"], s["modality"], bb, s["fps"])].append(s)
    agroups = {k: v for k, v in agroups.items() if len({s["asr"] for s in v}) > 1}
    if agroups:
        ASR_TEX = {"chunkformer": "ChunkFormer", "whisper-small": "Whisper-small"}
        acols = cols + ["val_F1@50"]
        lines = [r"\begin{tabular}{llccccccc}", r"\toprule",
                 r"Input & ASR & F1@10 & F1@25 & F1@50 & Edit & MoF & OSR & Val.\ F1@50 \\", r"\midrule"]
        for gi, (key, rs) in enumerate(sorted(agroups.items())):
            if gi:
                lines.append(r"\midrule")
            rs = sorted(rs, key=lambda s: s["asr"] != "chunkformer")
            for ri, s in enumerate(rs):
                cells = []
                for c in acols:
                    d = 2 if c == "OSR" else 1
                    cells.append(f"{s[c + '_mean']:.{d}f}$\\pm${s[c + '_std']:.{d}f}")
                inp = "Text" if s["modality"] == "text" else "ConvNeXt V2 + text" if s["backbone"] == "ConvNeXtV2" else f"{BACKBONE_TEX.get(s['backbone'], s['backbone'])} + text"
                lines.append(f"{inp if ri == 0 else ''} & {ASR_TEX.get(s['asr'], s['asr'])} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        afile = os.path.join(HERE, f"table_asr_downstream_{args.eval_frames}{sfx}.tex")
        open(afile, "w", encoding="utf8").write("\n".join(lines) + "\n")
        print("wrote", afile)


if __name__ == "__main__":
    main()
