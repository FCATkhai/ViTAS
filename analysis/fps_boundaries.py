"""Boundary precision/recall for the sampling-rate study at a tolerance every rate can represent.

    python fps_boundaries.py        (lv env: needs torch)

The training notebooks evaluate boundaries with a 2.5 s tolerance. Boundary offsets are whole
frames, so 2.5 s is effectively 2.0 s at 1 FPS, 2.5 s at 2 FPS and 2.4 s at 5 FPS, which favors
2 FPS in Table 5. This script recomputes boundary P/R from the saved test predictions of the
MS-TCN++ ConvNeXt V2 + text runs at 1, 2 and 5 FPS with tolerances that are a whole number of
frames at every rate (2.0 s = 2/4/10 frames, 3.0 s = 3/6/15 frames), per fold and for all frames
and annotated frames only.

Inputs : analysis/preds/mstcn++_ConvNeXtV2_visual+text{_1fps,,_5fps}_f<fold>_s0.pt
         (keys y_true, y_pred, annotated; one array per test video)
Output : fps_boundaries.csv (fps, eval_frames, tol_s, fold, boundary_P, boundary_R), read by
         aggregate_results.py for the boundary columns of table_fps_<eval_frames>.tex.
"""
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import vitas_common as vc  # noqa: E402  (boundary_pr: the metric used for the paper)

RATES = {1: "_1fps", 2: "", 5: "_5fps"}
TOLS = (2.0, 3.0)


def main():
    rows = []
    for fps, tag in RATES.items():
        for fold in range(5):
            d = torch.load(os.path.join(HERE, "preds", f"mstcn++_ConvNeXtV2_visual+text{tag}_f{fold}_s0.pt"),
                           weights_only=False)
            for ev in ("all", "annotated"):
                if ev == "all":
                    ys = list(zip(d["y_pred"], d["y_true"]))
                else:
                    ys = [(np.asarray(p)[m], np.asarray(g)[m]) for p, g, m in zip(d["y_pred"], d["y_true"], d["annotated"])]
                for tol_s in TOLS:
                    tol = round(tol_s * fps)          # whole frames, exact at every rate
                    pr = [vc.boundary_pr(p, g, tol) for p, g in ys]
                    rows.append({"fps": fps, "eval_frames": ev, "tol_s": tol_s, "fold": fold,
                                 "boundary_P": round(100 * float(np.mean([a for a, _ in pr])), 4),
                                 "boundary_R": round(100 * float(np.mean([b for _, b in pr])), 4)})
    out = os.path.join(HERE, "fps_boundaries.csv")
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    for ev in ("all", "annotated"):
        for tol_s in TOLS:
            for fps in RATES:
                rs = [r for r in rows if r["fps"] == fps and r["eval_frames"] == ev and r["tol_s"] == tol_s]
                print(f"{ev:9s} tol={tol_s} fps={fps}: P={np.mean([r['boundary_P'] for r in rs]):.1f} "
                      f"R={np.mean([r['boundary_R'] for r in rs]):.1f} "
                      f"R per fold={[round(r['boundary_R'], 1) for r in rs]}")


if __name__ == "__main__":
    main()
