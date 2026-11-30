"""Compare Vietnamese ASR models against the downloaded VTT captions.

    set PYTHONIOENCODING=utf-8
    python asr_compare.py --n 5

Models
  whisper-small   openai-whisper "small" (what notebook 01 uses now)
  whisper-turbo   faster-whisper "large-v3-turbo"
  chunkformer     khanhld/chunkformer-ctc-large-vie (CTC, segments split at >=0.5 s silence)
  chunkformer-seg same model decoded with a 0.24 s silence threshold (~1-3-word pieces), then
                  regrouped by vitas_common.resegment_asr (split at the largest pause while
                  > 8 s or pause >= 0.6 s; merge pieces < 1.5 s into a neighbour). This is
                  the ASR used by training/repair notebook 01.
  wav2vec2        nguyenvulebinh/wav2vec2-base-vietnamese-250h (CTC greedy, no LM;
                  word timestamps grouped into segments at >=0.5 s silence, same rule
                  as ChunkFormer)
  whisper-large-v3  openai/whisper-large-v3 via transformers, Whisper's sequential long-form
                  decoding with segment timestamps (language="vi", temperature fallback,
                  compression/log-prob/no-speech thresholds, no conditioning on the previous
                  window); needs ~10 GB GPU memory -> run on Colab (asr_colab_runner.py)
  phowhisper-large  vinai/PhoWhisper-large (Whisper large fine-tuned on Vietnamese), same settings.
                  It returns no usable timestamps, so the audio is cut into ~15 s pieces at the
                  quietest point between 10 and 20 s and each piece becomes one segment
                  ("timestamps": "pause-cut~15s" in the cache file)

The VTT captions are YouTube/TikTok captions (often auto-generated), so they are a
proxy reference, not ground truth.

Outputs (in asr_compare_out/<first5 | random10_seed0>/; ASR cache and wav shared in asr_compare_out/):
  <k>_<video>.txt    timeline view: 10 s windows with every model's text side by side,
                     then each model's native segments
  raw/<model>/<video>.json   cached ASR output (rerun skips models already done)
  metrics.csv / metrics.txt  per video x model and overall
"""
import argparse
import csv
import gc
import json
import os
import re
import subprocess
import sys
import time
import unicodedata

import jiwer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import vitas_common as vc  # noqa: E402  (resegment_asr / chunkformer_transcribe used by notebook 01)

HERE = os.path.dirname(os.path.abspath(__file__))
VTT_DIR = os.path.join(HERE, "transcripts")
VIDEO_ROOT = os.environ.get("VITAS_VIDEO_ROOT", "videos")
OUT = os.environ.get("VITAS_ASR_OUT", os.path.join(HERE, "asr_compare_out"))
MODELS = ["whisper-small", "chunkformer", "chunkformer-seg", "wav2vec2"]  # "whisper-turbo" excluded (too slow on GTX 1650 Ti)
LARGE_MODELS = ["whisper-large-v3", "phowhisper-large"]                   # Colab only (GPU memory)
HF_WHISPER = {"whisper-large-v3": "openai/whisper-large-v3", "phowhisper-large": "vinai/PhoWhisper-large"}
FIXED_PIECE = 15.0   # s; fallback segmentation when a Whisper model returns no usable timestamps
SILENCE_SPLIT = 0.5  # seconds, for CTC word -> segment grouping
WINDOW = 10.0        # seconds, timeline view and windowed WER


def nfc(s):
    return unicodedata.normalize("NFC", s)


# ---------------------------------------------------------------- VTT reference
def ts(s):
    if s.count(":") == 3:  # ChunkFormer: hh:mm:ss:mmm
        h, m, sec, ms = (int(x) for x in s.strip().split(":"))
        return h * 3600 + m * 60 + sec + ms / 1000
    p = s.strip().replace(",", ".").split(":")
    p = [float(x) for x in p]
    return p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1]


def parse_vtt(path):
    cues, lines = [], open(path, encoding="utf8").read().replace("\r", "").split("\n")
    i = 0
    while i < len(lines):
        if "-->" in lines[i]:
            a, b = lines[i].split("-->")
            st, en = ts(a), ts(b.split()[0])
            i += 1
            txt = []
            while i < len(lines) and lines[i].strip():
                txt.append(lines[i])
                i += 1
            t = re.sub(r"<[^>]+>", "", " ".join(txt)).strip()
            if t and (not cues or t != cues[-1]["text"]):
                cues.append({"start": st, "end": en, "text": nfc(t)})
        i += 1
    # YouTube shows two lines at once, so cues overlap: a line is spoken until the next starts
    for a, b in zip(cues, cues[1:]):
        if b["start"] < a["end"]:
            a["end"] = max(b["start"], a["start"] + 0.05)
    return cues


# ---------------------------------------------------------------- video lookup
def norm_key(s):
    s = nfc(s).lower()
    s = re.sub(r"\[[^\]]*\]|\.vie?-vn|\.vi\.vtt|\.vtt|\.mp4", "", s)
    s = re.sub(r"#\w+", "", s)
    return re.sub(r"[^\w]+", "", s).replace("_", "")


# VTT title differs from the dataset file name (verified by duration and caption text)
ALIASES = {"7542548744923958546": "Đậu_hủ_sốt_me"}


def find_video(vtt_name, videos):
    vid = re.search(r"\[([^\]]+)\]", vtt_name)
    if vid and vid.group(1) in ALIASES:
        hit = [v for v in videos if nfc(os.path.splitext(os.path.basename(v))[0]) == nfc(ALIASES[vid.group(1)])]
        if hit:
            return hit[0]
    k = norm_key(vtt_name.split("[")[0])
    k = k.rstrip(".")
    best = [v for v in videos if norm_key(os.path.basename(v)).startswith(k[:25]) or k.startswith(norm_key(os.path.basename(v))[:25])]
    if len(best) == 1:
        return best[0]
    # longest common prefix
    def lcp(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n
    scored = sorted(videos, key=lambda v: -lcp(k, norm_key(os.path.basename(v))))
    return scored[0] if lcp(k, norm_key(os.path.basename(scored[0]))) >= 10 else None


def extract_wav(video, wav):
    if not os.path.exists(wav):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-ac", "1", "-ar", "16000", wav], check=True)
    return wav


# ---------------------------------------------------------------- ASR runners
def segs_from_words(words, gap=SILENCE_SPLIT):
    segs = []
    for w in words:
        if segs and w["start"] - segs[-1]["end"] < gap:
            s = segs[-1]
            s["text"] += " " + w["word"]
            s["end"] = w["end"]
            s["words"].append(w)
        else:
            segs.append({"start": w["start"], "end": w["end"], "text": w["word"], "words": [w]})
    return segs


class Runner:
    def __init__(self, name, fp16):
        self.name, self.fp16 = name, fp16
        self.timestamps = "model"   # how segment times were obtained (written to the cache file)
        import torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if name in HF_WHISPER:
            from transformers import pipeline
            dtype = torch.float16 if (fp16 and self.dev == "cuda") else torch.float32
            self.m = pipeline("automatic-speech-recognition", model=HF_WHISPER[name], torch_dtype=dtype,
                              device=0 if self.dev == "cuda" else -1)
        elif name == "whisper-small":
            import whisper
            self.m = whisper.load_model("small", device=self.dev)
        elif name == "whisper-turbo":
            # ctranslate2 needs cuBLAS/cuDNN DLLs; torch ships them
            os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), "lib"))
            from faster_whisper import WhisperModel
            ct = ("float16" if fp16 else "int8_float32") if self.dev == "cuda" else "int8"
            self.m = WhisperModel("large-v3-turbo", device=self.dev, compute_type=ct)
        elif name in ("chunkformer", "chunkformer-seg"):
            from chunkformer import ChunkFormerModel
            self.m = ChunkFormerModel.from_pretrained("khanhld/chunkformer-ctc-large-vie").to(self.dev).eval()
        elif name == "wav2vec2":
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, pipeline
            mid = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
            proc = Wav2Vec2Processor.from_pretrained(mid)
            model = Wav2Vec2ForCTC.from_pretrained(mid)
            self.m = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                              feature_extractor=proc.feature_extractor, device=0 if self.dev == "cuda" else -1)

    def _hf_whisper(self, wav):
        """Long-form transcription with Whisper's own sequential decoding (transformers).

        Same decoding safeguards as openai-whisper's transcribe(), which Whisper-small uses:
        temperature fallback, compression-ratio / log-prob / no-speech thresholds, and no
        conditioning on the previous window (reduces repetition loops on music).
        Uses the model's segment timestamps when they are present and increasing; otherwise
        (e.g. a fine-tuned model that lost its timestamp tokens) transcribes fixed 15 s pieces.
        """
        import soundfile as sf
        audio, sr = sf.read(wav, dtype="float32")
        dur = len(audio) / sr
        gen = {"language": "vi", "task": "transcribe"}
        long_form = dict(gen, condition_on_prev_tokens=False, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                         compression_ratio_threshold=1.35, logprob_threshold=-1.0, no_speech_threshold=0.6)
        try:
            if self.name == "phowhisper-large":
                # fine-tuned without timestamp tokens: long-form output is cut on the 30 s window
                # grid, has gaps, and can stop before the end of the audio (checked on the T4/L4 run)
                raise ValueError("model has no timestamp tokens")
            r = self.m({"raw": audio, "sampling_rate": sr}, return_timestamps=True, generate_kwargs=long_form)
            segs = []
            for c in r.get("chunks", []):
                a, b = c["timestamp"]
                if a is None:
                    continue
                b = dur if b is None else min(b, dur)
                if c["text"].strip() and b > a:
                    segs.append({"start": float(a), "end": float(b), "text": c["text"].strip()})
            # usable = increasing starts and no segment longer than Whisper's 30 s window
            # (PhoWhisper returns the whole file as one untimed "segment")
            ok = (segs and all(s2["start"] >= s1["start"] - 1.0 for s1, s2 in zip(segs, segs[1:]))
                  and max(s["end"] - s["start"] for s in segs) <= 30.0)
            # transformers >= 5 returns one chunk per 30 s decoding window when the model emits no
            # timestamp tokens (PhoWhisper): boundaries all on the 30 s grid are not real timestamps
            inner = [s["start"] for s in segs[1:]]
            if ok and inner and all(abs(t / 30.0 - round(t / 30.0)) < 0.01 for t in inner):
                ok = False
            if ok:
                self.timestamps = "model"
                return segs
            print(f"   {self.name}: unusable timestamps, falling back to {FIXED_PIECE:.0f} s pieces")
        except Exception as e:  # noqa: BLE001  (fall back rather than lose the run)
            print(f"   {self.name}: timestamp decoding failed ({type(e).__name__}: {e}); "
                  f"falling back to {FIXED_PIECE:.0f} s pieces")
        # pieces of ~15 s, each cut at the quietest 100 ms frame between 10 and 20 s so that
        # words are rarely split
        import numpy as np
        self.timestamps = f"pause-cut~{FIXED_PIECE:.0f}s"
        hop = int(0.1 * sr)
        rms = np.sqrt(np.convolve(audio.astype(np.float64) ** 2, np.ones(hop) / hop, mode="same"))
        cuts, t = [0], 0
        while len(audio) - t > int(20 * sr):
            lo, hi = t + int(10 * sr), t + int(20 * sr)
            t = lo + int(np.argmin(rms[lo:hi:hop])) * hop
            cuts.append(t)
        cuts.append(len(audio))
        pieces = [audio[a:b] for a, b in zip(cuts, cuts[1:])]
        outs = self.m([{"raw": p, "sampling_rate": sr} for p in pieces], batch_size=8, generate_kwargs=gen)
        segs = []
        for (a, b), o in zip(zip(cuts, cuts[1:]), outs):
            t = o["text"].strip()
            if t:
                segs.append({"start": a / sr, "end": b / sr, "text": t})
        return segs

    def __call__(self, wav):
        n = self.name
        if n in HF_WHISPER:
            return self._hf_whisper(wav)
        if n == "whisper-small":
            r = self.m.transcribe(wav, language="vi", fp16=self.fp16, condition_on_previous_text=False)
            return [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in r["segments"]]
        if n == "whisper-turbo":
            segs, _ = self.m.transcribe(wav, language="vi", condition_on_previous_text=False, beam_size=5)
            return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]
        if n == "chunkformer":
            r = self.m.endless_decode(wav, chunk_size=64, left_context_size=128, right_context_size=128,
                                      total_batch_duration=600, return_timestamps=True,
                                      max_silence_duration=SILENCE_SPLIT)
            return [{"start": ts(s["start"]), "end": ts(s["end"]), "text": s["decode"].strip()} for s in r]
        if n == "chunkformer-seg":
            return vc.chunkformer_transcribe(self.m, wav)  # same code as notebook 01
        if n == "wav2vec2":
            import soundfile as sf
            audio, sr = sf.read(wav, dtype="float32")
            r = self.m({"raw": audio, "sampling_rate": sr}, chunk_length_s=10, stride_length_s=2,
                       return_timestamps="word")
            words = [{"word": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in r["chunks"]]
            return [{k: s[k] for k in ("start", "end", "text")} for s in segs_from_words(words)]

    def close(self):
        del self.m
        gc.collect()
        import torch
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- metrics
def norm_text(s, tones=True):
    s = nfc(s).lower()
    s = re.sub(r"[^\w\s]", " ", s).replace("_", " ")
    if not tones:
        s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
        s = s.replace("đ", "d")
    return " ".join(s.split())


def timed_words(segs):
    """Words with a time (uniform interpolation inside each segment)."""
    out = []
    for s in segs:
        ws = norm_text(s["text"]).split()
        d = max(s["end"] - s["start"], 1e-3)
        for i, w in enumerate(ws):
            out.append((s["start"] + d * (i + 0.5) / len(ws), w))
    return out


def window_text(words, t0, t1):
    return " ".join(w for t, w in words if t0 <= t < t1)


def speech_iou(a, b, step=0.5):
    end = max([s["end"] for s in a + b] + [0])
    n = int(end / step) + 1
    def mask(segs):
        m = [False] * n
        for s in segs:
            for i in range(int(s["start"] / step), min(n, int(s["end"] / step) + 1)):
                m[i] = True
        return m
    ma, mb = mask(a), mask(b)
    inter = sum(x and y for x, y in zip(ma, mb))
    union = sum(x or y for x, y in zip(ma, mb))
    return inter / union if union else 0.0


def measures(ref_segs, hyp_segs, duration):
    ref = norm_text(" ".join(s["text"] for s in ref_segs))
    hyp = norm_text(" ".join(s["text"] for s in hyp_segs))
    ref_nt = norm_text(ref, tones=False)
    hyp_nt = norm_text(hyp, tones=False)
    o = jiwer.process_words(ref, hyp)
    out = {
        "ref_words": len(ref.split()), "hyp_words": len(hyp.split()),
        "WER": o.wer, "sub": o.substitutions, "del": o.deletions, "ins": o.insertions,
        "WER_notone": jiwer.wer(ref_nt, hyp_nt),
        "CER": jiwer.cer(ref, hyp),
    }
    # windowed WER: errors counted only inside the same 10 s window -> penalises timing too
    rw, hw = timed_words(ref_segs), timed_words(hyp_segs)
    err = tot = 0
    t = 0.0
    while t < duration + WINDOW:
        r, h = window_text(rw, t, t + WINDOW), window_text(hw, t, t + WINDOW)
        if r or h:
            if r:
                if h:
                    p = jiwer.process_words(r, h)
                    err += p.substitutions + p.deletions + p.insertions
                else:
                    err += len(r.split())
                tot += len(r.split())
            else:
                err += len(h.split())
        t += WINDOW
    out["WER_win10s"] = err / max(tot, 1)
    out["speech_IoU"] = speech_iou(ref_segs, hyp_segs)
    durs = sorted(s["end"] - s["start"] for s in hyp_segs) or [0]
    out["n_segs"] = len(hyp_segs)
    out["seg_mean_s"] = sum(durs) / len(durs)
    out["seg_max_s"] = durs[-1]
    out["words_per_seg"] = len(hyp.split()) / max(len(hyp_segs), 1)
    return out


def fmt_t(t):
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="first N VTT files (sorted by name)")
    ap.add_argument("--random", type=int, default=0, help="instead: N random VTT files with a matching video")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--fp16", action="store_true", help="use on T4/Colab; GTX 16xx gives NaNs in fp16")
    ap.add_argument("--raw", default="raw", help="ASR cache folder inside asr_compare_out (raw_t4 = Colab T4 run)")
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT, "wav"), exist_ok=True)
    videos = [os.path.join(dp, f) for dp, _, fs in os.walk(VIDEO_ROOT) for f in fs if f.endswith(".mp4")]
    all_vtts = sorted(os.listdir(VTT_DIR))
    if args.random:
        import random
        vtts = random.Random(args.seed).sample(all_vtts, len(all_vtts))  # shuffled; take first N that match
        tag = f"random{args.random}_seed{args.seed}"
    else:
        vtts = all_vtts[: args.n]
        tag = f"first{args.n}"
    rpt = os.path.join(OUT, tag if args.raw == "raw" else f"{tag}_{args.raw}")
    os.makedirs(rpt, exist_ok=True)
    want = args.random or args.n
    items = []
    for v in vtts:
        if len(items) == want:
            break
        mp4 = find_video(v, videos)
        if mp4 is None:
            print("NO VIDEO for", v)
            continue
        vdur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
                                    capture_output=True, text=True).stdout.strip())
        cue_end = parse_vtt(os.path.join(VTT_DIR, v))[-1]["end"]
        if not (0.5 * vdur <= cue_end <= vdur + 3):
            print(f"SKIP duration mismatch (video {vdur:.0f}s, last cue {cue_end:.0f}s): {v} -> {mp4}")
            continue
        name = nfc(os.path.splitext(os.path.basename(mp4))[0])
        items.append({"vtt": v, "mp4": mp4, "name": name, "split": os.path.basename(os.path.dirname(mp4)),
                      "wav": extract_wav(mp4, os.path.join(OUT, "wav", name + ".wav")),
                      "ref": parse_vtt(os.path.join(VTT_DIR, v))})
        print(f"{v[:60]:60s} -> {name[:50]}")

    runtime = {}
    for m in args.models:
        todo = [it for it in items if not os.path.exists(os.path.join(OUT, args.raw, m, it["name"] + ".json"))]
        if not todo:
            continue
        print(f"\n== {m}: loading")
        r = Runner(m, args.fp16)
        os.makedirs(os.path.join(OUT, args.raw, m), exist_ok=True)
        for it in todo:
            t0 = time.time()
            segs = r(it["wav"])
            dt = time.time() - t0
            json.dump({"runtime_s": dt, "timestamps": r.timestamps, "segments": segs}, open(os.path.join(OUT, args.raw, m, it["name"] + ".json"), "w", encoding="utf8"),
                      ensure_ascii=False, indent=1)
            print(f"   {dt:6.1f}s  {len(segs):4d} segs  {it['name'][:50]}")
        r.close()

    rows = []
    for k, it in enumerate(items, 1):
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", it["wav"]],
                                   capture_output=True, text=True).stdout.strip())
        hyps = {}
        for m in args.models:
            p = os.path.join(OUT, args.raw, m, it["name"] + ".json")
            if os.path.exists(p):
                d = json.load(open(p, encoding="utf8"))
                hyps[m] = d["segments"]
                row = {"video": it["name"], "split": it["split"], "duration_s": dur, "model": m, "runtime_s": d["runtime_s"]}
                row.update(measures(it["ref"], d["segments"], dur))
                rows.append(row)
        # timeline txt
        cols = ["VTT"] + list(hyps)
        tw = {"VTT": timed_words(it["ref"])}
        for m, s in hyps.items():
            tw[m] = timed_words(s)
        L = [f"Video : {it['name']}  ({it['split']}, {dur:.1f} s)", f"VTT   : {it['vtt']}",
             "Reference = downloaded VTT captions (auto-captions possible, not ground truth).",
             "Text normalised to lowercase without punctuation in part 1; word times inside a segment are interpolated.", ""]
        L.append("=" * 100)
        L.append(f"PART 1 - aligned {WINDOW:.0f}-second windows")
        L.append("=" * 100)
        t = 0.0
        while t < dur:
            L.append(f"\n[{fmt_t(t)} - {fmt_t(min(t + WINDOW, dur))}]")
            for c in cols:
                L.append(f"  {c:14s}| {window_text(tw[c], t, t + WINDOW)}")
            t += WINDOW
        L.append("\n" + "=" * 100)
        L.append("PART 2 - native segments of each source (original text)")
        L.append("=" * 100)
        for c, segs in [("VTT", it["ref"])] + list(hyps.items()):
            durs = [s["end"] - s["start"] for s in segs]
            L.append(f"\n--- {c}: {len(segs)} segments, mean {sum(durs) / max(len(durs), 1):.1f} s, max {max(durs + [0]):.1f} s")
            for s in segs:
                L.append(f"[{fmt_t(s['start'])} --> {fmt_t(s['end'])}] {s['text']}")
        safe = re.sub(r"[^\w]+", "_", it["name"])[:60]
        open(os.path.join(rpt, f"{k}_{safe}.txt"), "w", encoding="utf8").write("\n".join(L) + "\n")

    # metrics
    keys = ["video", "split", "duration_s", "model", "runtime_s", "ref_words", "hyp_words", "WER", "WER_notone", "CER",
            "WER_win10s", "sub", "del", "ins", "speech_IoU", "n_segs", "seg_mean_s", "seg_max_s", "words_per_seg"]
    with open(os.path.join(rpt, "metrics.csv"), "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    lines = [f"{'model':14s} {'WER':>6s} {'noTone':>6s} {'CER':>6s} {'WER10s':>6s} {'S/D/I':>14s} {'spIoU':>6s} "
             f"{'segs':>5s} {'meanSeg':>7s} {'maxSeg':>6s} {'w/seg':>6s} {'RTF':>6s}"]
    for m in args.models:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            continue
        rw = sum(r["ref_words"] for r in rs)
        e = lambda key: sum(r[key] * r["ref_words"] for r in rs) / rw  # word-weighted
        sdi = "/".join(str(sum(r[x] for r in rs)) for x in ("sub", "del", "ins"))
        nseg = sum(r["n_segs"] for r in rs)
        lines.append(f"{m:14s} {e('WER'):6.3f} {e('WER_notone'):6.3f} {e('CER'):6.3f} {e('WER_win10s'):6.3f} {sdi:>14s} "
                     f"{sum(r['speech_IoU'] for r in rs) / len(rs):6.3f} {nseg:5d} "
                     f"{sum(r['seg_mean_s'] * r['n_segs'] for r in rs) / nseg:7.1f} {max(r['seg_max_s'] for r in rs):6.1f} "
                     f"{sum(r['hyp_words'] for r in rs) / nseg:6.1f} "
                     f"{sum(r['runtime_s'] for r in rs) / sum(r['duration_s'] for r in rs):6.3f}")
    ref_segs = sum(len(it["ref"]) for it in items)
    lines.append(f"\nVTT reference: {sum(r['ref_words'] for r in rows if r['model'] == rows[0]['model'])} words, {ref_segs} cues, {len(items)} videos")
    lines.append("WER/CER are word-weighted over videos; WER10s = errors counted within the same 10 s window (text + timing);")
    lines.append("spIoU = speech-region overlap with VTT cues at 0.5 s; RTF = runtime / audio duration on this GPU.")
    txt = "\n".join(lines)
    open(os.path.join(rpt, "metrics.txt"), "w", encoding="utf8").write(txt + "\n")
    print("\n" + txt)


if __name__ == "__main__":
    main()
