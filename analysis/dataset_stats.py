"""ViTAS dataset statistics for the paper (P2). Numbers are computed, never typed by hand.

    python dataset_stats.py [--data data]

Reads metadata.csv (segment annotations) and video_split.csv from the repair upload folder
and probes every video with ffprobe (cached in video_probe.csv).
Writes dataset_stats.json, dataset_classes.csv and table_dataset_classes.tex next to this file.
"""
import argparse
import csv
import json
import os
import statistics as st
import subprocess
import unicodedata
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["Giới thiệu", "Sơ chế", "Cắt thái", "Tẩm ướp/Trộn", "Xào/Nấu", "Nêm nếm", "Trình bày"]
LABELS_EN = ["Introduction", "Preparation", "Cutting", "Marinating/Mixing", "Cooking", "Seasoning", "Plating"]
LABELS_TEX = [r"Gioi\_Thieu", r"So\_Che", r"Cat\_Thai", r"Tam\_Uop/Tron", "Xao/Nau", "Nem", r"Trinh\_Bay"]
# one-line visual criterion per class, condensed from the annotation guidelines
CUES = ["presenter addresses viewer; no food handled",
        "washing, peeling, cleaning, soaking",
        "knife/board changes size or shape",
        "combining components without heat",
        "heat applied: stove, pan, pot",
        "tasting or adjusting flavor",
        "arranging/garnishing the cooked dish"]


def nfc(s):
    return unicodedata.normalize("NFC", s)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,codec_name:stream_side_data=rotation:format=duration",
                          "-of", "json", path], capture_output=True, text=True, encoding="utf8").stdout
    j = json.loads(out)
    s = j["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []):
        rot = int(sd.get("rotation", 0))
    if abs(rot) == 90:
        w, h = h, w
    return {"width": w, "height": h, "codec": s["codec_name"], "duration": float(j["format"]["duration"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    # v2: relabelled inherited videos, 5-fold CV (splits/cv5_folds.csv), flat video/<file>
    folds_f = os.path.join(args.data, "splits", "cv5_folds.csv")
    folds = ({nfc(r["video"]): int(r["fold"]) for r in csv.DictReader(open(folds_f, encoding="utf8"))}
             if os.path.exists(folds_f) else None)

    split = {nfc(r["video"]): r for r in csv.DictReader(open(os.path.join(args.data, "video_split.csv"), encoding="utf8"))}
    segs = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(args.data, "metadata.csv"), encoding="utf8")):
        segs[nfc(r["video"])].append((float(r["start"]), float(r["end"]), nfc(r["label"])))
    assert set(segs) == set(split), "metadata and split disagree on videos"

    # ffprobe, cached
    cache_f = os.path.join(HERE, "video_probe.csv")
    cache = {}
    if os.path.exists(cache_f):
        cache = {nfc(r["video"]): r for r in csv.DictReader(open(cache_f, encoding="utf8"))}
    for v, r in split.items():
        if v not in cache:
            vp = os.path.join(args.data, "video", r["file"])
            if not os.path.exists(vp):
                vp = os.path.join(args.data, "video", r["split"], r["file"])
            p = probe(vp)
            cache[v] = {"video": v, **p}
    with open(cache_f, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "width", "height", "codec", "duration"])
        w.writeheader()
        for v in sorted(cache):
            w.writerow({k: cache[v][k] for k in w.fieldnames})

    vids = sorted(split)
    dur = {v: float(cache[v]["duration"]) for v in vids}
    portrait = [v for v in vids if int(cache[v]["height"]) > int(cache[v]["width"])]

    # per-class statistics (raw segment extents)
    cls = {l: {"n": 0, "time": 0.0, "lens": [], "videos": set()} for l in LABELS}
    gaps, overlaps, span_total, ann_total = [], 0, 0.0, 0.0
    seg_lens, nseg = [], []
    for v in vids:
        ss = sorted(segs[v])
        nseg.append(len(ss))
        for a, b, l in ss:
            assert l in cls, f"unknown label {l!r}"
            cls[l]["n"] += 1
            cls[l]["time"] += b - a
            cls[l]["lens"].append(b - a)
            cls[l]["videos"].add(v)
            seg_lens.append(b - a)
        # annotated time = union of segments; span = first start .. last end
        t0, t1 = ss[0][0], max(b for _, b, _ in ss)
        span_total += t1 - t0
        cur_a, cur_b = ss[0][0], ss[0][1]
        union = 0.0
        for a, b, _ in ss[1:]:
            if a < cur_b - 1e-6:
                overlaps += 1
            if a > cur_b:
                gaps.append(a - cur_b)
                union += cur_b - cur_a
                cur_a, cur_b = a, b
            else:
                cur_b = max(cur_b, b)
        union += cur_b - cur_a
        ann_total += union

    total_dur = sum(dur.values())
    stats = {
        "n_videos": len(vids),
        "n_inherited": sum(split[v]["source"] == "inherited" for v in vids),
        "n_new": sum(split[v]["source"] == "new" for v in vids),
        "split_videos": {s: sum(split[v]["split"] == s for v in vids) for s in ("train", "val", "test")},
        "split_segments": {s: sum(len(segs[v]) for v in vids if split[v]["split"] == s) for s in ("train", "val", "test")},
        "segments_by_source": {s: sum(len(segs[v]) for v in vids if split[v]["source"] == s)
                               for s in ("inherited", "new")},
        "duration_h_by_source": {s: sum(dur[v] for v in vids if split[v]["source"] == s) / 3600
                                 for s in ("inherited", "new")},
        "n_portrait": len(portrait),
        "n_landscape": len(vids) - len(portrait),
        "codecs": {c: sum(cache[v]["codec"] == c for v in vids) for c in sorted({cache[v]["codec"] for v in vids})},
        "duration_total_h": total_dur / 3600,
        "duration_mean_s": st.mean(dur.values()),
        "duration_median_s": st.median(dur.values()),
        "duration_min_s": min(dur.values()),
        "duration_max_s": max(dur.values()),
        "n_segments": len(seg_lens),
        "segments_per_video_mean": st.mean(nseg),
        "segments_per_video_min": min(nseg),
        "segments_per_video_max": max(nseg),
        "segment_len_mean_s": st.mean(seg_lens),
        "segment_len_median_s": st.median(seg_lens),
        "segment_len_min_s": min(seg_lens),
        "segment_len_max_s": max(seg_lens),
        "annotated_span_h": span_total / 3600,
        "annotated_union_h": ann_total / 3600,
        "annotated_fraction_of_video": ann_total / total_dur,
        "annotated_fraction_of_span": ann_total / span_total,
        "n_internal_gaps": len(gaps),
        "gap_total_min": sum(gaps) / 60,
        "n_overlapping_pairs": overlaps,
        "classes_per_video_mean": st.mean(len({l for _, _, l in segs[v]}) for v in vids),
    }
    if folds is not None:
        assert set(folds) == set(vids), "folds and metadata disagree on videos"
        stats["fold_videos"] = {k: sum(folds[v] == k for v in vids) for k in sorted(set(folds.values()))}
        stats["fold_segments"] = {k: sum(len(segs[v]) for v in vids if folds[v] == k) for k in sorted(set(folds.values()))}
        stats["fold_hours"] = {k: round(sum(dur[v] for v in vids if folds[v] == k) / 3600, 3)
                               for k in sorted(set(folds.values()))}
        stats["fold_new_videos"] = {k: sum(folds[v] == k and split[v]["source"] == "new" for v in vids)
                                    for k in sorted(set(folds.values()))}
    stats["n_short_segments_lt1s"] = sum(x < 1.0 for x in seg_lens)
    json.dump(stats, open(os.path.join(HERE, "dataset_stats.json"), "w", encoding="utf8"), indent=2, ensure_ascii=False)

    with open(os.path.join(HERE, "dataset_classes.csv"), "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "label_en", "segments", "videos", "time_min", "time_share", "len_mean_s", "len_median_s"])
        for l, e in zip(LABELS, LABELS_EN):
            c = cls[l]
            w.writerow([l, e, c["n"], len(c["videos"]), f"{c['time'] / 60:.2f}",
                        f"{c['time'] / sum(x['time'] for x in cls.values()):.4f}",
                        f"{st.mean(c['lens']):.2f}", f"{st.median(c['lens']):.2f}"])

    tot_time = sum(x["time"] for x in cls.values())
    lines = [r"\begin{tabular}{@{}ll>{\raggedright\arraybackslash}p{4.5cm}rrrr@{}}", r"\toprule",
             r"Label & English & Main visual criterion & Seg. & Vid. & Time (\%) & Len.\ (s) \\", r"\midrule"]
    for l, lt, e, cue in zip(LABELS, LABELS_TEX, LABELS_EN, CUES):
        c = cls[l]
        lines.append(f"\\vn{{{lt}}} & {e} & {cue} & {c['n']} & {len(c['videos'])} & "
                     f"{100 * c['time'] / tot_time:.1f} & {st.mean(c['lens']):.1f} \\\\")
    lines += [r"\midrule",
              f"Total & & & {len(seg_lens)} & {len(vids)} & 100.0 & {st.mean(seg_lens):.1f} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "table_dataset_classes.tex"), "w", encoding="utf8").write("\n".join(lines) + "\n")

    print(json.dumps(stats, indent=1, ensure_ascii=False))
    print(open(os.path.join(HERE, "dataset_classes.csv"), encoding="utf8").read())


if __name__ == "__main__":
    main()
