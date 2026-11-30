"""Lexical cue for Seasoning (Sect. 6.4): how often a step co-occurs with the spoken word "nêm".

    python analysis/narration_cues.py --transcripts <path>/transcripts/chunkformer

The ChunkFormer transcripts are in the Hugging Face dataset (FCATkhai/ViTAS, folder
transcripts/chunkformer). For every annotated segment, check whether a ChunkFormer ASR segment (the re-segmented
transcripts used for the text features) that contains the word "nêm" ("season") as a separate
token overlaps it, with the segment widened by delta = 0.5 s on each side (the same delta that
aligns text to frames, Eq. 1). Reports the share of segments per class.

Inputs : data/metadata.csv                  (annotated segments)
         <transcripts>/vitas_XXX.json        (one JSON per video, from Hugging Face)
Output : analysis/narration_cues.csv (class, segments, with_cue, percent)
"""
import argparse
import csv
import json
import os
import unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
META = os.path.join(HERE, "..", "data", "metadata.csv")
WORD = "nêm"
DELTA = 0.5
ORDER = ["Introduction", "Preparation", "Cutting", "Marinating/Mixing", "Cooking", "Seasoning", "Plating"]


def has_word(text):
    return WORD in unicodedata.normalize("NFC", text.lower()).split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", default=os.path.join(HERE, "..", "transcripts", "chunkformer"),
                    help="folder with the ChunkFormer transcripts from the Hugging Face dataset")
    args = ap.parse_args()
    segs = list(csv.DictReader(open(META, encoding="utf8")))
    asr = {}
    for v in {s["video"] for s in segs}:
        with open(os.path.join(args.transcripts, f"{v}.json"), encoding="utf8") as f:
            asr[v] = [a for a in json.load(f)["segments"] if has_word(a["text"])]
    total, hit = Counter(), Counter()
    for s in segs:
        a, b = float(s["start"]) - DELTA, float(s["end"]) + DELTA
        total[s["label_en"]] += 1
        hit[s["label_en"]] += any(x["start"] < b and x["end"] > a for x in asr[s["video"]])
    rows = [{"class": c, "segments": total[c], "with_cue": hit[c], "percent": round(100 * hit[c] / total[c], 1)}
            for c in ORDER]
    other_n = sum(total[c] for c in ORDER if c != "Seasoning")
    other_h = sum(hit[c] for c in ORDER if c != "Seasoning")
    rows.append({"class": "all but Seasoning", "segments": other_n, "with_cue": other_h,
                 "percent": round(100 * other_h / other_n, 1)})
    out = os.path.join(HERE, "narration_cues.csv")
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['class']:20s} {r['with_cue']:4d}/{r['segments']:4d}  {r['percent']:5.1f}%")
    print("wrote", out)


if __name__ == "__main__":
    main()
