"""Hand-checked ASR reference ("gold subset") for the paper (PAPER_PLAN: ASR gold subset).

Step 1 - make editable templates from the platform captions of a few TEST videos:

    set PYTHONIOENCODING=utf-8
    python asr_gold.py make --n 4 --max-minutes 15

  writes asr_gold/<video>.txt (one caption cue per line, "[mm:ss.ss --> mm:ss.ss] text")
  and asr_gold/<video>.wav (16 kHz mono audio to listen to while correcting).
  Existing .txt files are never overwritten.

Step 2 - correct every .txt by ear (see asr_gold/HOW_TO_CORRECT.txt), then set
  "STATUS: done" in its header.

Step 3 - score all ASR systems and the platform captions against the corrected text:

    python asr_gold.py score

  runs any model whose cached output is missing (asr_compare_out/raw/<model>/), then
  writes asr_compare_out/gold/metrics.csv and metrics.txt. Only files marked done are used.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import asr_compare as ac  # noqa: E402  (same VTT parsing, video matching, ASR runners and metrics)

GOLD = os.path.join(HERE, "asr_gold")
SPLIT_CSV = os.environ.get("VITAS_SPLIT_CSV", "data/video_split.csv")
CAPTIONS = "platform-captions"   # scored as an extra "system"
MODELS = ["whisper-small", "wav2vec2", "chunkformer", "chunkformer-seg"]
LINE = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\s*-->\s*(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$")

HOW_TO = """HOW TO CORRECT A GOLD TRANSCRIPT
================================

Goal: an accurate Vietnamese transcript of what is SAID, to measure ASR accuracy.
Do NOT look at any ASR model output while correcting (that would bias the reference).

1. Open <video>.txt in a UTF-8 editor (VS Code) and <video>.wav (or the .mp4) in a player
   that shows time (VLC, or VS Code's audio preview).
2. Listen line by line and fix the TEXT after the timestamp:
   - write exactly the spoken words, with correct Vietnamese tones and spelling;
   - keep filler words that are clearly spoken ("à", "nha", "nè", "thì");
   - English words as spoken (e.g. "ok", "air fryer"); numbers as words or digits, but
     stay consistent within a file;
   - delete words that are on screen but not spoken; add words that are spoken but missing
     (put them on the line whose time span they fall in, or add a new line);
   - remove [âm nhạc] / [music] tags and anything that is not speech;
   - punctuation and capitals do not matter (they are removed before scoring).
3. Timestamps: keep them unless a line is clearly wrong by more than ~2 s; then fix it.
   Format must stay [mm:ss.ss --> mm:ss.ss] text   (one line per segment).
4. A line with no speech: delete the line.
5. When the whole file is checked, change the header line "STATUS: todo" to "STATUS: done".
6. Note the time you spent at the end of the header (e.g. "TIME: 35 min") - useful for the paper.

Lines starting with # are comments and are ignored.
"""


def fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def parse_gold(path):
    status, segs = "todo", []
    for line in open(path, encoding="utf8"):
        line = line.rstrip("\n")
        if line.startswith("#"):
            if "STATUS:" in line:
                status = line.split("STATUS:", 1)[1].strip().split()[0].lower()
            continue
        m = LINE.match(line.strip())
        if m:
            a = int(m.group(1)) * 60 + float(m.group(2))
            b = int(m.group(3)) * 60 + float(m.group(4))
            if m.group(5).strip():
                segs.append({"start": a, "end": b, "text": m.group(5).strip()})
        elif line.strip():
            raise ValueError(f"{os.path.basename(path)}: cannot parse line: {line!r}")
    return status, segs


def test_videos():
    split = {}
    for r in csv.DictReader(open(SPLIT_CSV, encoding="utf8")):
        split[ac.nfc(r["video"])] = r["split"]
    return split


def candidates(splits=("train", "val", "test")):
    """Videos of the given splits that have a platform caption file whose length matches the video."""
    split = test_videos()
    videos = [os.path.join(dp, f) for dp, _, fs in os.walk(ac.VIDEO_ROOT) for f in fs if f.endswith(".mp4")]
    out = []
    for v in sorted(os.listdir(ac.VTT_DIR)):
        mp4 = ac.find_video(v, videos)
        if mp4 is None:
            continue
        name = ac.nfc(os.path.splitext(os.path.basename(mp4))[0])
        if split.get(name) not in splits:
            continue
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
                                   capture_output=True, text=True).stdout.strip())
        ref = ac.parse_vtt(os.path.join(ac.VTT_DIR, v))
        if not (0.5 * dur <= ref[-1]["end"] <= dur + 3):
            continue
        out.append({"vtt": v, "mp4": mp4, "name": name, "duration": dur, "ref": ref, "split": split[name],
                    "platform": "tiktok" if re.search(r"\[\d{15,}\]", v) else "youtube"})
    return out


def cmd_make(args):
    os.makedirs(GOLD, exist_ok=True)
    open(os.path.join(GOLD, "HOW_TO_CORRECT.txt"), "w", encoding="utf8").write(HOW_TO)
    cands = candidates(tuple(args.splits))
    print(f"{len(cands)} videos of splits {args.splits} have matching platform captions:")
    for c in cands:
        print(f"  {c['duration']:6.1f} s  {c['platform']:7s}  {c['split']:5s}  {c['name'][:70]}")
    # deterministic choice, split by split in the given order (test first): alternate platforms,
    # shortest first, until n videos or the time budget
    picked, total = [], 0.0
    for sp in args.splits:
        by = {p: sorted([c for c in cands if c["platform"] == p and c["split"] == sp], key=lambda c: c["duration"])
              for p in ("youtube", "tiktok")}
        while len(picked) < args.n and (by["youtube"] or by["tiktok"]):
            for p in ("tiktok", "youtube"):
                if by[p] and len(picked) < args.n:
                    c = by[p].pop(0)
                    if total + c["duration"] <= args.max_minutes * 60:
                        picked.append(c)
                        total += c["duration"]
    print(f"\npicked {len(picked)} videos, {total / 60:.1f} min of audio:")
    for c in picked:
        txt = os.path.join(GOLD, c["name"] + ".txt")
        ac.extract_wav(c["mp4"], os.path.join(GOLD, c["name"] + ".wav"))
        if os.path.exists(txt):
            print("  exists, not overwritten:", os.path.basename(txt))
            continue
        L = [f"# VIDEO: {c['name']}",
             f"# SOURCE CAPTIONS: {c['vtt']} ({c['platform']})",
             f"# DURATION: {c['duration']:.1f} s",
             "# STATUS: todo",
             "# TIME: ",
             "# Correct the text after each timestamp by listening (see HOW_TO_CORRECT.txt).",
             ""]
        L += [f"[{fmt(s['start'])} --> {fmt(s['end'])}] {s['text']}" for s in c["ref"]]
        open(txt, "w", encoding="utf8").write("\n".join(L) + "\n")
        print(f"  {c['duration']:6.1f} s  {c['platform']:7s}  {c['split']:5s}  {os.path.basename(txt)}")


def cmd_score(args):
    files = sorted(f for f in os.listdir(GOLD) if f.endswith(".txt") and f != "HOW_TO_CORRECT.txt")
    items = []
    cands = {c["name"]: c for c in candidates()}
    for f in files:
        status, gold = parse_gold(os.path.join(GOLD, f))
        name = ac.nfc(f[:-4])
        if status != "done" and not args.include_todo:
            print("skip (STATUS not done):", f)
            continue
        c = cands[name]
        items.append({"name": name, "gold": gold, "caps": c["ref"], "duration": c["duration"],
                      "wav": os.path.join(GOLD, name + ".wav"), "platform": c["platform"]})
    if not items:
        print("no corrected files yet")
        return
    for m in args.models:   # run missing models (cache shared with asr_compare.py)
        todo = [it for it in items if not os.path.exists(os.path.join(ac.OUT, args.raw, m, it["name"] + ".json"))]
        if not todo:
            continue
        r = ac.Runner(m, args.fp16)
        os.makedirs(os.path.join(ac.OUT, args.raw, m), exist_ok=True)
        for it in todo:
            t0 = time.time()
            segs = r(it["wav"])
            json.dump({"runtime_s": time.time() - t0, "timestamps": r.timestamps, "segments": segs},
                      open(os.path.join(ac.OUT, args.raw, m, it["name"] + ".json"), "w", encoding="utf8"),
                      ensure_ascii=False, indent=1)
        r.close()
    rows = []
    for it in items:
        hyps = {CAPTIONS: it["caps"]}
        for m in args.models:
            hyps[m] = json.load(open(os.path.join(ac.OUT, args.raw, m, it["name"] + ".json"), encoding="utf8"))["segments"]
        for m, segs in hyps.items():
            row = {"video": it["name"], "platform": it["platform"], "duration_s": it["duration"], "system": m}
            row.update(ac.measures(it["gold"], segs, it["duration"]))
            rows.append(row)
    out = os.path.join(ac.OUT, "gold" if args.raw == "raw" else f"gold_{args.raw}")
    os.makedirs(out, exist_ok=True)
    keys = ["video", "platform", "duration_s", "system", "ref_words", "hyp_words", "WER", "WER_notone", "CER",
            "WER_win10s", "sub", "del", "ins"]
    with open(os.path.join(out, "metrics.csv"), "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items() if k in keys})
    lines = [f"{'system':18s} {'WER':>6s} {'noTone':>6s} {'CER':>6s} {'WER10s':>6s}"]
    for m in [CAPTIONS] + args.models:
        rs = [r for r in rows if r["system"] == m]
        rw = sum(r["ref_words"] for r in rs)
        e = lambda k: sum(r[k] * r["ref_words"] for r in rs) / rw
        lines.append(f"{m:18s} {e('WER'):6.3f} {e('WER_notone'):6.3f} {e('CER'):6.3f} {e('WER_win10s'):6.3f}")
    lines.append(f"\ngold reference: {len(items)} videos, {sum(r['ref_words'] for r in rows if r['system'] == CAPTIONS)} words, "
                 f"{sum(it['duration'] for it in items) / 60:.1f} min")
    txt = "\n".join(lines)
    open(os.path.join(out, "metrics.txt"), "w", encoding="utf8").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("--n", type=int, default=4)
    a.add_argument("--max-minutes", type=float, default=15)
    a.add_argument("--splits", nargs="+", default=["test"], help="splits to draw from, in order of preference")
    b = sub.add_parser("score")
    b.add_argument("--models", nargs="+", default=MODELS)
    b.add_argument("--fp16", action="store_true")
    b.add_argument("--include-todo", action="store_true", help="also score files not marked done (for testing)")
    b.add_argument("--raw", default="raw", help="ASR cache folder inside asr_compare_out (raw_t4 = Colab T4 run)")
    args = ap.parse_args()
    cmd_make(args) if args.cmd == "make" else cmd_score(args)


if __name__ == "__main__":
    main()
