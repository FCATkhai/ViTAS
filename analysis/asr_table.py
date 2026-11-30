"""ASR comparison table (R3) from the per-video metrics of LV-project/utils/asr_compare.py.

    python asr_table.py [--src .../random10_seed0/metrics.csv] [--gold .../gold/metrics.csv]

Copies the per-video CSVs to asr_random10.csv and asr_gold.csv and writes table_asr.tex
(agreement with platform captions on 10 random videos + WER against the hand-checked
reference of LV-project/utils/asr_gold.py on 4 test videos). Rates are word-weighted
over videos (errors / reference words), as in the comparison script's metrics.txt.
"""
import argparse
import csv
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("ASR_RANDOM10_METRICS", "asr/asr_compare_out/random10_seed0/metrics.csv")
GOLD = os.environ.get("ASR_GOLD_METRICS", "asr/asr_compare_out/gold/metrics.csv")
NAMES = [("whisper-small", "Whisper-small~\\cite{radford2023whisper}"),
         ("whisper-large-v3", "Whisper-large-v3~\\cite{radford2023whisper}"),
         ("phowhisper-large", "PhoWhisper-large~\\cite{le2024phowhisper}"),
         ("wav2vec2", "wav2vec2-base-vi~\\cite{baevski2020wav2vec}"),
         ("chunkformer", "ChunkFormer~\\cite{le2025chunkformer}"),
         ("chunkformer-seg", "ChunkFormer + re-seg.\\ (ours)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--gold", default=GOLD)
    ap.add_argument("--raw", default="raw", help="raw_t4: read the Colab T4 run (all models, one GPU)")
    args = ap.parse_args()
    if args.raw != "raw":
        args.src = args.src.replace("random10_seed0/", f"random10_seed0_{args.raw}/")
        args.gold = args.gold.replace("/gold/", f"/gold_{args.raw}/")
        print("reading", args.src, "and", args.gold)
    dst = os.path.join(HERE, "asr_random10.csv")
    shutil.copyfile(args.src, dst)
    rows = list(csv.DictReader(open(dst, encoding="utf8")))
    gdst = os.path.join(HERE, "asr_gold.csv")
    shutil.copyfile(args.gold, gdst)
    grows = list(csv.DictReader(open(gdst, encoding="utf8")))

    def gold(key):
        rs = [r for r in grows if r["system"] == key]
        ref = sum(int(r["ref_words"]) for r in rs)
        return ({m: sum(float(r[m]) * int(r["ref_words"]) for r in rs) / ref
                 for m in ["WER", "WER_notone", "CER", "WER_win10s"]}, len(rs), ref)

    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{vs.\ captions (10 vid.)} & \multicolumn{3}{c}{vs.\ hand-checked (10 vid.)} & & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
             r"ASR model & WER & WER$_{10\,\text{s}}$ & WER & CER & WER$_{10\,\text{s}}$ & Seg.\ mean/max (s) & RTF \\",
             r"\midrule"]
    g, gv, gw = gold("platform-captions")
    lines.append(f"Platform captions & -- & -- & {100 * g['WER']:.1f} & {100 * g['CER']:.1f} & "
                 f"{100 * g['WER_win10s']:.1f} & -- & -- \\\\")
    print("gold reference:", gv, "videos,", gw, "words; captions", {k: round(v, 4) for k, v in g.items()})
    summary = {}
    for key, tex in NAMES:
        rs = [r for r in rows if r["model"] == key]
        if not rs:
            print("not in the results, skipped:", key)
            continue
        ref = sum(int(r["ref_words"]) for r in rs)
        w = lambda m: sum(float(r[m]) * int(r["ref_words"]) for r in rs) / ref
        nseg = sum(int(r["n_segs"]) for r in rs)
        seg_mean = sum(float(r["seg_mean_s"]) * int(r["n_segs"]) for r in rs) / nseg
        seg_max = max(float(r["seg_max_s"]) for r in rs)
        rtf = sum(float(r["runtime_s"]) for r in rs) / sum(float(r["duration_s"]) for r in rs)
        s = {"videos": len(rs), "ref_words": ref, "WER": w("WER"), "WER_notone": w("WER_notone"),
             "CER": w("CER"), "WER_win10s": w("WER_win10s"), "seg_mean": seg_mean, "seg_max": seg_max, "RTF": rtf}
        summary[key] = s
        g, _, _ = gold(key)
        s.update({f"gold_{k}": v for k, v in g.items()})
        # PhoWhisper has no usable timestamps: its segments are ~15 s pause cuts, so its segment
        # lengths are not the model's and its windowed WER uses interpolated word times
        pc = key == "phowhisper-large"
        dag = r"$^\dagger$" if pc else ""
        seg = "--" if pc else f"{seg_mean:.1f}/{seg_max:.0f}"
        lines.append(f"{tex} & {100 * s['WER']:.1f} & {100 * s['WER_win10s']:.1f}{dag} & {100 * g['WER']:.1f} & "
                     f"{100 * g['CER']:.1f} & {100 * g['WER_win10s']:.1f}{dag} & {seg} & {rtf:.3f} \\\\")
        print(key, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "table_asr.tex"), "w", encoding="utf8").write("\n".join(lines) + "\n")
    print("wrote table_asr.tex")


if __name__ == "__main__":
    main()
