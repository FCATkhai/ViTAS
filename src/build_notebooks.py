"""Generates the repair notebooks from the cell sources below.

    python build_notebooks.py

Edit this file (not the .ipynb) if a notebook needs to change, then rebuild.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def nb(cells):
    out = []
    for kind, src in cells:
        src = src.strip("\n") + "\n"
        lines = src.splitlines(keepends=True)
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        out.append(c)
    return {
        "cells": out,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def md(s):
    return ("markdown", s)


def code(s):
    return ("code", s)


COMMON_SETUP = r'''
from google.colab import drive
drive.mount('/content/drive')

import os, sys, json, importlib
ROOT = "/content/drive/MyDrive/LV/vitas_repair"      # uploaded data/vitas_repair folder
CODE_DIR = "/content/drive/MyDrive/LV/repair"        # folder containing vitas_common.py
FEAT_DIR = f"{ROOT}/features"
os.makedirs(FEAT_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)
import vitas_common as vc
importlib.reload(vc)
FPS = 2.0   # 2 = main protocol; 1 or 5 only for the FPS sensitivity study (use the same value in 01, 02 and 03/04)
vc.set_fps(FPS)

segments = vc.load_metadata(f"{ROOT}/metadata.csv")
split = vc.load_split(f"{ROOT}/video_split.csv")
video_path = {v: f"{ROOT}/video/{s}/{v}.mp4" for s, vs in split.items() for v in vs}
print({k: len(v) for k, v in split.items()}, "videos;", sum(len(vc.video_timeline(segments[v])) for v in segments), "frames @", vc.FPS, "FPS")
'''

# ---------------------------------------------------------------------------
ASR_NB = [
    md("""# 01 — ChunkFormer ASR + time-aligned PhoBERT text features (R3)

Backbone-independent, run **once**.

1. ChunkFormer-CTC-large-vie (`khanhld/chunkformer-ctc-large-vie`) transcribes every *full* video → `asr/<video>.json` (resumable). It was chosen over Whisper-small, Whisper-large-v3-turbo (too slow locally, not compared) and wav2vec2-base-vietnamese-250h after a comparison against downloaded YouTube/TikTok captions on 10 random videos (`LV-project/utils/asr_compare.py`): WER 5.6% vs 17.9% (Whisper-small) and 16.1% (wav2vec2). ChunkFormer is decoded with a 0.24 s silence threshold (pieces of 1–3 words with times) and regrouped by `vc.resegment_asr` into segments of at most 8 s (split at the largest pause, always at pauses ≥ 0.6 s; pieces < 1.5 s merged into a neighbour). Its default 0.5 s split gives segments up to ~90 s.
2. For every frame of the `FPS` timeline (`vc.video_timeline`, 2 FPS by default), the text feature is the PhoBERT-base-v2 [CLS] embedding of the ASR segment covering that frame, with ±`CONTEXT` neighbouring ASR segments as context. Frames with no speech get a zero vector.

No ground-truth clip boundary is used anywhere in the text features (the thesis used one embedding per ground-truth clip).

**ASR study (optional):** set `ASR = "whisper-small"` to build the same text features from openai-whisper `small` transcripts (Whisper's own segments, `language="vi"`, fp16 on the T4). Outputs go to `asr_whisper-small/` and `text_phobert_ctx1_2fps_whisper-small.pt`; the ChunkFormer files are not touched. Then run notebook 03 with `MODALITY = "text"` and `TEXT_ASR = "whisper-small"`."""),
    code("""# chunkformer's own requirements pin deepspeed etc.; only these are needed for inference
!pip install -q --no-deps chunkformer
!pip install -q jiwer colorama pydub transformers py_vncorenlp decord
!pip install -q openai-whisper   # only used when ASR = "whisper-small\""""),
    code(COMMON_SETUP),
    code('''
ASR = "chunkformer"         # "chunkformer" (main protocol) | "whisper-small" (ASR study only)
ASR_DIR = f"{ROOT}/asr{vc.asr_tag(ASR)}"
os.makedirs(ASR_DIR, exist_ok=True)
ASR_MODEL = vc.CHUNKFORMER_ID if ASR == "chunkformer" else "openai-whisper/small"
CONTEXT = 1                 # ASR segments on each side used as context
VnCoreNLP_path = "/content/drive/MyDrive/LV/vncorenlp"   # same as the thesis notebooks
TEXT_FEATURE_FILE = vc.text_feature_file(FEAT_DIR, CONTEXT, ASR)   # the ASR step is FPS-independent and is skipped if done
print("ASR:", ASR, "->", ASR_DIR, "|", TEXT_FEATURE_FILE)
'''),
    md("## 1. ASR"),
    code('''
import torch, subprocess, tempfile
from tqdm import tqdm

if ASR == "chunkformer":
    from chunkformer import ChunkFormerModel
    asr_model = ChunkFormerModel.from_pretrained(ASR_MODEL).to("cuda").eval()
else:
    import whisper
    asr_model = whisper.load_model("small", device="cuda")
tmp_wav = os.path.join(tempfile.gettempdir(), "asr.wav")
for v in tqdm(sorted(video_path)):
    out = f"{ASR_DIR}/{v}.json"
    if os.path.exists(out):
        continue
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path[v], "-ac", "1", "-ar", "16000", tmp_wav], check=True)
    if ASR == "chunkformer":
        segs = vc.chunkformer_transcribe(asr_model, tmp_wav)
        meta = {"resegment": {"fine_silence": vc.ASR_FINE_SILENCE, "max_seg": vc.ASR_MAX_SEG,
                              "big_gap": vc.ASR_BIG_GAP, "min_seg": vc.ASR_MIN_SEG}}
    else:   # same settings as the ASR comparison (LV-project/utils/asr_compare.py)
        r = asr_model.transcribe(tmp_wav, language="vi", fp16=True, condition_on_previous_text=False)
        segs = [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()} for s in r["segments"]]
        meta = {}
    json.dump({"video": v, "model": ASR_MODEL, **meta, "segments": segs},
              open(out, "w", encoding="utf8"), ensure_ascii=False, indent=1)
del asr_model; torch.cuda.empty_cache()
print(len(os.listdir(ASR_DIR)), "ASR files")
'''),
    md("## 2. Text features on the frame timeline"),
    code('''
import py_vncorenlp, numpy as np
from transformers import AutoTokenizer, AutoModel

rdrsegmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=VnCoreNLP_path)  # note: changes cwd
tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
text_model = AutoModel.from_pretrained("vinai/phobert-base-v2").to("cuda").eval()

def word_segment(text):
    return " ".join(rdrsegmenter.word_segment(text)) if text else ""

@torch.no_grad()
def encode(texts, bs=32):
    out = torch.zeros(len(texts), 768)
    idx = [i for i, t in enumerate(texts) if t]
    for k in range(0, len(idx), bs):
        b = idx[k:k + bs]
        tok = tokenizer([texts[i] for i in b], return_tensors="pt", truncation=True,
                        padding=True, max_length=256).to("cuda")
        out[b] = text_model(**tok).last_hidden_state[:, 0].float().cpu()
    return out
'''),
    code('''
text_feats, coverage = {}, []
for v in tqdm(sorted(video_path)):
    asr = json.load(open(f"{ASR_DIR}/{v}.json", encoding="utf8"))["segments"]
    times = vc.video_timeline(segments[v])
    ctx = [word_segment(t) for t in vc.asr_context_texts(asr, CONTEXT)]
    emb = encode(ctx) if ctx else torch.zeros(0, 768)
    idx = vc.frame_to_asr_index(asr, times)
    feat = torch.zeros(len(times), 768)
    has = torch.from_numpy(idx >= 0)
    if has.any():
        feat[has] = emb[torch.from_numpy(idx[idx >= 0])]
    text_feats[v] = feat.half()
    coverage.append(float(has.float().mean()))
torch.save(text_feats, TEXT_FEATURE_FILE)
print("saved", TEXT_FEATURE_FILE, "| frames with speech: mean %.1f%%, min %.1f%%" % (100*np.mean(coverage), 100*np.min(coverage)))
'''),
    code('''
# ASR statistics for the paper (dataset section)
n_seg = [len(json.load(open(f"{ASR_DIR}/{v}.json", encoding="utf8"))["segments"]) for v in sorted(video_path)]
print("ASR segments per video: mean %.1f, min %d, max %d" % (np.mean(n_seg), min(n_seg), max(n_seg)))
seg_len = [s["end"] - s["start"] for v in sorted(video_path) for s in json.load(open(f"{ASR_DIR}/{v}.json", encoding="utf8"))["segments"]]
print("ASR segment length: mean %.1f s, median %.1f s, max %.1f s" % (np.mean(seg_len), np.median(seg_len), max(seg_len)))
'''),
]

# ---------------------------------------------------------------------------
VIS_NB = [
    md("""# 02 — Visual features at a fixed frame rate (R2; 2 FPS by default, `FPS` in the setup cell)

Frames are sampled from the **full** video on the shared timeline (`vc.video_timeline`), at the same rate for every action class. The thesis notebooks sampled ground-truth clips at 5 or 1 FPS depending on their label, which leaks the label into the sequence length.

All backbones in `BACKBONES` are extracted in **one pass**: each video is decoded once and the frames go through every model (decoding is most of the cost). Each backbone still gets its own file `features/visual_<BACKBONE>_<fps>fps.pt`, and backbones whose file is already complete are skipped. Resumable."""),
    code("!pip install -q timm decord"),
    code(COMMON_SETUP),
    code('''
BACKBONES = ["ViT", "ConvNeXtV2", "ResNet50", "EfficientNet"]   # any subset
TIMM_NAMES = {"ViT": "vit_base_patch16_224", "ConvNeXtV2": "convnextv2_base",
              "ResNet50": "resnet50", "EfficientNet": "tf_efficientnet_b0"}  # same as the thesis
FEATURE_FILES = {b: f"{FEAT_DIR}/visual_{b}_{vc.fps_str()}fps.pt" for b in BACKBONES}
LOCAL_COPY = True   # copy the videos from Drive to the Colab disk first (reading from Drive is slow)
'''),
    code('''
# Local copy of the videos (features are still saved to Drive), then check every file exists
import shutil
from tqdm import tqdm
if LOCAL_COPY:
    LOCAL_VIDEO = "/content/video"
    n_copied = 0
    for v in tqdm(sorted(video_path), desc="copy"):
        src = video_path[v]
        dst = src.replace(f"{ROOT}/video", LOCAL_VIDEO)
        if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            n_copied += 1
        video_path[v] = dst
    print("copied", n_copied, "videos to", LOCAL_VIDEO)
missing = [p for p in video_path.values() if not os.path.exists(p)]
assert not missing, f"{len(missing)} video files not found, e.g. {missing[:3]}"
print("all", len(video_path), "video files found")
'''),
    code('''
import timm, torch, numpy as np
import torch.nn.functional as F
from decord import VideoReader, cpu
from tqdm import tqdm

device = "cuda"
# resume: load existing feature files, skip backbones that already cover every video
feats = {b: (torch.load(FEATURE_FILES[b]) if os.path.exists(FEATURE_FILES[b]) else {}) for b in BACKBONES}
todo = [b for b in BACKBONES if len(feats[b]) < len(video_path)]
print({b: len(feats[b]) for b in BACKBONES}, "videos done; to extract:", todo)

models = {}
for b in todo:
    m = timm.create_model(TIMM_NAMES[b], pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(m)
    # normalisation statistics of each pretrained checkpoint (the thesis used ImageNet mean/std for every backbone)
    models[b] = (m, torch.tensor(cfg["mean"]).view(1, 3, 1, 1).to(device),
                 torch.tensor(cfg["std"]).view(1, 3, 1, 1).to(device))
    print(b, TIMM_NAMES[b], cfg)

@torch.no_grad()
def encode_frames(frames, backbones):        # uint8 (N,H,W,3) -> {backbone: (N,D)}
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255.0
    H, W = x.shape[-2:]
    s = 256 / min(H, W)
    x = F.interpolate(x, size=(int(round(H * s)), int(round(W * s))), mode="bilinear", align_corners=False)
    h, w = x.shape[-2:]
    x = x[:, :, (h - 224) // 2:(h - 224) // 2 + 224, (w - 224) // 2:(w - 224) // 2 + 224]
    return {b: models[b][0]((x - models[b][1]) / models[b][2]).float().cpu() for b in backbones}

import subprocess, tempfile, hashlib

def open_video(path):
    """decord cannot decode AV1 (8 of the 200 videos): fall back to a temporary H.264 copy
    with the same resolution and frame rate, so frame indices are unchanged."""
    try:
        return VideoReader(path, ctx=cpu(0))
    except Exception as e:
        tmp = os.path.join(tempfile.gettempdir(), hashlib.md5(path.encode()).hexdigest() + "_h264.mp4")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        if not os.path.exists(tmp):
            print(f"decord failed ({str(e)[:60]}...) -> transcoding to H.264:", os.path.basename(path))
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-map", "0:v:0", "-an",
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-vsync", "passthrough", tmp],
                               capture_output=True, text=True)
            if r.returncode != 0:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise RuntimeError(f"ffmpeg failed on {path}:\\n{r.stderr[-1500:]}")
        return VideoReader(tmp, ctx=cpu(0))

def video_features(path, times, backbones, chunk=32):
    """Decode the timeline frames once; return {backbone: (T, D)}."""
    vr = open_video(path)
    fps = vr.get_avg_fps()
    idx = np.clip(np.round(times * fps).astype(int), 0, len(vr) - 1)
    parts = [encode_frames(vr.get_batch(idx[i:i + chunk].tolist()).asnumpy(), backbones)
             for i in range(0, len(idx), chunk)]
    return {b: torch.cat([p[b] for p in parts]) for b in backbones}
'''),
    code('''
def save_all():
    for b in todo:
        torch.save(feats[b], FEATURE_FILES[b] + ".tmp")
        os.replace(FEATURE_FILES[b] + ".tmp", FEATURE_FILES[b])   # never leave a half-written file

n_new = 0
for v in tqdm(sorted(video_path)):
    need = [b for b in todo if v not in feats[b]]
    if not need:
        continue
    out = video_features(video_path[v], vc.video_timeline(segments[v]), need)
    for b in need:
        feats[b][v] = out[b].half()
    n_new += 1
    if n_new % 10 == 0:
        save_all()                                   # checkpoint (resumable)
save_all()
for b in BACKBONES:
    print("saved", FEATURE_FILES[b], len(feats[b]), "videos, dim", next(iter(feats[b].values())).shape[1])
'''),
]

# ---------------------------------------------------------------------------
def train_nb(model_type, title):
    return [
        md(f"""# {title} — 3 seeds, video-level split (R1, R6, R7, R8)

Architecture, loss and optimisation are the same as in the thesis notebooks (AdamW 5e-4, wd 0.01, grad-clip 1.0, ReduceLROnPlateau ×0.5 / patience 3 on val F1@50, early stopping patience 7, max 50 epochs, batch 4).
Model selection uses the validation videos only; the test videos are evaluated once per seed.

Each seed appends two rows to `results/runs.csv`: metrics on all frames (`eval_frames=all`, main) and on annotated frames only (`eval_frames=annotated`, frames in unannotated gaps removed).
Copy `runs.csv` to `TAIMMA/results/runs.csv` and run `aggregate_results.py` there."""),
        code("!pip install -q pytorch-crf" if model_type == "bilstm-crf" else "# no extra packages"),
        code(COMMON_SETUP),
        code(f'''
MODEL_TYPE = "{model_type}"
BACKBONE = "ViT"                 # visual feature file to use
MODALITY = "visual+text"         # "visual+text" | "visual" | "text"  (R4 ablations later)
SEEDS = [0, 1, 2]
LAMBDA_SMOOTH = 0.15             # MS-TCN++ only (value stated in the thesis)
MAX_EPOCHS = 50
CONTEXT = 1
TEXT_ASR = "chunkformer"         # transcripts behind the text features: "chunkformer" (main) | "whisper-small" (ASR study)
RESULTS_CSV = f"{{ROOT}}/results/runs.csv"
PRED_DIR = f"{{ROOT}}/preds"
CKPT_DIR = f"{{ROOT}}/checkpoints"
device = "cuda"
'''),
        code('''
import torch, numpy as np
visual = torch.load(f"{FEAT_DIR}/visual_{BACKBONE}_{vc.fps_str()}fps.pt") if "visual" in MODALITY else None
text = torch.load(vc.text_feature_file(FEAT_DIR, CONTEXT, TEXT_ASR)) if "text" in MODALITY else None
ASR_SUFFIX = vc.asr_tag(TEXT_ASR) if "text" in MODALITY else ""   # keeps Whisper runs apart in preds/checkpoints/runs.csv
TEXT_ENCODER = "phobert-base-v2" + ("" if TEXT_ASR == "chunkformer" else f"+{TEXT_ASR}")
print("text features:", vc.text_feature_file(FEAT_DIR, CONTEXT, TEXT_ASR) if text is not None else "none")
seqs = {s: vc.build_sequences(split[s], segments, visual, text, MODALITY) for s in ("train", "val", "test")}
print("FPS", vc.FPS)   # build_sequences fails if the features were made at another FPS
print({s: len(v) for s, v in seqs.items()}, "| input dim", seqs["train"][0]["x"].shape[1])
print("train frame counts per class:", dict(zip(vc.LABELS, vc.train_frame_counts(seqs["train"]).astype(int).tolist())))
'''),
        code('''
all_metrics = []
for seed in SEEDS:
    tag = f"{MODEL_TYPE}_{BACKBONE}_{MODALITY}{ASR_SUFFIX}{vc.fps_tag()}_s{seed}"
    metrics, info, outputs = vc.train_and_test(
        MODEL_TYPE, seqs["train"], seqs["val"], seqs["test"], seed, device,
        lambda_smooth=LAMBDA_SMOOTH, max_epochs=MAX_EPOCHS, ckpt_path=f"{CKPT_DIR}/{tag}.pt")
    n_videos = tuple(len(seqs[s]) for s in ("train", "val", "test"))
    for frames, m in (("all", metrics), ("annotated", outputs["metrics_annotated_only"])):
        vc.append_result(RESULTS_CSV, vc.make_result_row(
            MODEL_TYPE, BACKBONE, MODALITY, seed, m, info, n_videos, f"{ROOT}/video_split.csv",
            LAMBDA_SMOOTH, MAX_EPOCHS, eval_frames=frames, text_encoder=TEXT_ENCODER))
    os.makedirs(PRED_DIR, exist_ok=True)
    torch.save(outputs, f"{PRED_DIR}/{tag}.pt")      # for confusion matrix / qualitative figures
    all_metrics.append(metrics)
    print(tag, {k: round(float(v), 2) for k, v in metrics.items()})
'''),
        code('''
keys = ["F1@10", "F1@25", "F1@50", "Edit", "MoF", "OSR", "boundary_P", "boundary_R"]
print(f"{MODEL_TYPE} | {BACKBONE} | {MODALITY} | {vc.FPS:g} FPS | test, all frames, mean ± std over seeds {SEEDS}")
for k in keys:
    xs = np.array([float(m[k]) for m in all_metrics])
    print(f"  {k:11s} {xs.mean():6.2f} ± {xs.std(ddof=1):.2f}")
'''),
    ]


# ---------------------------------------------------------------------------
# v2: relabelled inherited videos (data/vitas_v2, build_v2_data.py) + 5-fold cross-validation
# ---------------------------------------------------------------------------
COMMON_SETUP_V2 = r'''
from google.colab import drive
drive.mount('/content/drive')

import os, sys, json, importlib
ROOT = "/content/drive/MyDrive/LV/vitas_v2"          # uploaded data/vitas_v2 folder
CODE_DIR = "/content/drive/MyDrive/LV/repair"        # folder containing vitas_common.py
FEAT_DIR = f"{ROOT}/features"
os.makedirs(FEAT_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)
import vitas_common as vc
importlib.reload(vc)
FPS = 2.0
vc.set_fps(FPS)

N_FOLDS = 5
segments = vc.load_metadata(f"{ROOT}/metadata.csv")
video_path = {v: f"{ROOT}/video/{v}.mp4" for v in segments}   # one flat folder: the split depends on the fold


def fold_split(k):
    """{"train": [...], "val": [...], "test": [...]} for cross-validation fold k."""
    return vc.load_split(f"{ROOT}/splits/cv5_fold{k}.csv")


print(len(segments), "videos;", sum(len(vc.video_timeline(segments[v])) for v in segments), "frames @", vc.FPS, "FPS;",
      "fold sizes:", [{s: len(x) for s, x in fold_split(k).items()} for k in range(N_FOLDS)])
'''

V2_NOTE = """**v2 data** (`data/vitas_v2`): the 130 inherited videos were re-checked against the guideline (Label Studio export of 2026-11-21) and evaluation uses 5-fold cross-validation. Features depend on the annotated span of each video, so they are re-extracted into `vitas_v2/features/`.

To skip transcription, copy the folder `vitas_repair/asr/` (and `asr_whisper-small/` if you need the ASR study) to `vitas_v2/` on Drive before running notebook 01: ASR output covers the *full* video and does not depend on the labels, and finished videos are skipped."""


def to_v2(cells):
    """A v1 feature notebook with the v2 setup cell and a note on the data."""
    out = [md(V2_NOTE)]
    for kind, src in cells:
        out.append((kind, COMMON_SETUP_V2 if src == COMMON_SETUP else src))
    return out


VIDEOMAE_NB = [
    md("""# 05 — Clip-level video features: VideoMAE-B (Kinetics-400), v2 data

Adds a **video encoder** next to the four image backbones of notebook 02 (reviewer request: does the
narration gain survive stronger, motion-aware visual features?). Same architecture as ViT-B/16, but
pretrained on video, so the comparison isolates image vs. video pretraining.

For every step of the shared 2 FPS timeline (`vc.video_timeline`) a 16-frame clip centred on that
step is encoded (frames 4/30 s apart, ~2.1 s, the Kinetics sampling of the checkpoint); the clip
descriptor is the checkpoint's classifier input (mean of patch tokens + `fc_norm`, 768-d). Output:
`features/visual_VideoMAE_2fps.pt` in the same format as notebook 02, so notebook 03 runs it with
`BACKBONE = "VideoMAE"`.

**Before running:** copy `videomae_features.py` (next to `vitas_common.py`) into `CODE_DIR` on Drive.
Use a GPU with tensor cores (L4 or better). Resumable: finished videos are skipped.

transformers 5.x does not load this checkpoint's attention biases (`q_bias`/`v_bias`) and leaves them
at zero; `videomae_features.load_qv_biases` copies them from the checkpoint (the next cell prints how
many layers were fixed: 12 with transformers 5.x, 0 with versions that load them correctly)."""),
    code("!pip install -q decord"),
    code(COMMON_SETUP_V2),
    code('''
FEATURE_FILE = f"{FEAT_DIR}/visual_VideoMAE_{vc.fps_str()}fps.pt"
LOCAL_COPY = True   # copy the videos from Drive to the Colab disk first (reading from Drive is slow)
'''),
    code('''
# Local copy of the videos (features are still saved to Drive), then check every file exists
import shutil
from tqdm import tqdm
if LOCAL_COPY:
    LOCAL_VIDEO = "/content/video"
    n_copied = 0
    for v in tqdm(sorted(video_path), desc="copy"):
        src = video_path[v]
        dst = src.replace(f"{ROOT}/video", LOCAL_VIDEO)
        if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            n_copied += 1
        video_path[v] = dst
    print("copied", n_copied, "videos to", LOCAL_VIDEO)
missing = [p for p in video_path.values() if not os.path.exists(p)]
assert not missing, f"{len(missing)} video files not found, e.g. {missing[:3]}"
print("all", len(video_path), "video files found")
'''),
    code('''
import torch
import videomae_features as vm
importlib.reload(vm)
enc = vm.VideoMAEEncoder("cuda")
print(vm.CHECKPOINT, "| frames per clip", vm.N_FRAMES, "| spacing %.3f s" % vm.SPACING_S,
      "| crop", enc.crop, "| dim", enc.dim, "| attention-bias layers fixed:", enc.n_fixed_biases)
print(torch.cuda.get_device_name(0))
'''),
    code('''
import time
feats = torch.load(FEATURE_FILE) if os.path.exists(FEATURE_FILE) else {}
print(len(feats), "videos done earlier")

def save():
    torch.save(feats, FEATURE_FILE + ".tmp")
    os.replace(FEATURE_FILE + ".tmp", FEATURE_FILE)   # never leave a half-written file

n_new, n_clips, t0 = 0, 0, time.time()
for v in tqdm(sorted(video_path)):
    if v in feats:
        continue
    times = vc.video_timeline(segments[v])
    feats[v] = vm.video_clip_features(vm.open_video(video_path[v]), times, enc)
    assert feats[v].shape == (len(times), enc.dim)
    n_new += 1
    n_clips += len(times)
    if n_new % 10 == 0:
        save()                                         # checkpoint (resumable)
save()
dt = time.time() - t0
print("saved", FEATURE_FILE, len(feats), "videos |", n_clips, "clips in %.0f s (%.1f clips/s)" % (dt, n_clips / max(dt, 1e-9)))
'''),
    code('''
# sanity check: same number of steps as the image features of notebook 02, finite values
ref_file = f"{FEAT_DIR}/visual_ConvNeXtV2_{vc.fps_str()}fps.pt"
if os.path.exists(ref_file):
    ref = torch.load(ref_file)
    bad = [v for v in feats if feats[v].shape[0] != ref[v].shape[0]]
    print("length mismatches vs ConvNeXtV2 features:", len(bad))
print("all finite:", all(torch.isfinite(f.float()).all().item() for f in feats.values()))
'''),
]


def train_nb_cv(model_type, title):
    return [
        md(f"""# {title} — 5-fold cross-validation (v2 data)

{V2_NOTE}

For every fold `k` the test videos are fold `k` (40 videos); a stratified 15% of the other 160 videos (24) is the validation set used for early stopping and model selection, and the remaining 136 videos are the training set (`splits/cv5_fold<k>.csv`). Every video is tested exactly once. One run per fold with a fixed seed.

Architecture, loss and optimisation are unchanged (AdamW 5e-4, wd 0.01, grad-clip 1.0, ReduceLROnPlateau ×0.5 / patience 3 on val F1@50, early stopping patience 7, max 50 epochs, batch 4).

Each fold appends two rows to `results/runs_cv5.csv` (`protocol=v2_cv5`, column `fold`): all frames and annotated frames only. Folds whose prediction file already exists are skipped, so the notebook can be re-run after a disconnect.
Copy `runs_cv5.csv` (and `preds/`) to `TAIMMA/results/` and run `aggregate_results.py --runs runs_cv5.csv --protocol v2_cv5` there."""),
        code("!pip install -q pytorch-crf" if model_type == "bilstm-crf" else "# no extra packages"),
        code(COMMON_SETUP_V2),
        code(f'''
MODEL_TYPE = "{model_type}"
BACKBONE = "ConvNeXtV2"          # visual feature file to use: "ConvNeXtV2" | "ViT" | "ResNet50" | "EfficientNet" | "VideoMAE" (notebook 05)
MODALITY = "visual+text"         # "visual+text" | "visual" | "text"
FOLDS = [0, 1, 2, 3, 4]
SEED = 0                         # one run per fold
LAMBDA_SMOOTH = 0.15             # MS-TCN++ only
MAX_EPOCHS = 50
CONTEXT = 1
TEXT_ASR = "chunkformer"         # "chunkformer" (main) | "whisper-small" (ASR study)
RESULTS_CSV = f"{{ROOT}}/results/runs_cv5.csv"
PRED_DIR = f"{{ROOT}}/preds"
CKPT_DIR = f"{{ROOT}}/checkpoints"
device = "cuda"
'''),
        code('''
import torch, numpy as np
visual = torch.load(f"{FEAT_DIR}/visual_{BACKBONE}_{vc.fps_str()}fps.pt") if "visual" in MODALITY else None
text = torch.load(vc.text_feature_file(FEAT_DIR, CONTEXT, TEXT_ASR)) if "text" in MODALITY else None
ASR_SUFFIX = vc.asr_tag(TEXT_ASR) if "text" in MODALITY else ""
TEXT_ENCODER = "phobert-base-v2" + ("" if TEXT_ASR == "chunkformer" else f"+{TEXT_ASR}")
print("text features:", vc.text_feature_file(FEAT_DIR, CONTEXT, TEXT_ASR) if text is not None else "none")
for name, feats in (("visual", visual), ("text", text)):
    if feats is not None:
        missing = sorted(set(segments) - set(feats))
        assert not missing, f"{name} features missing for {len(missing)} videos, e.g. {missing[:2]}"
'''),
        code('''
os.makedirs(PRED_DIR, exist_ok=True)
fold_metrics, fold_outputs = {}, {}
for k in FOLDS:
    tag = f"{MODEL_TYPE}_{BACKBONE}_{MODALITY}{ASR_SUFFIX}{vc.fps_tag()}_f{k}_s{SEED}"
    pred_file = f"{PRED_DIR}/{tag}.pt"
    if os.path.exists(pred_file):                      # resume after a disconnect
        fold_outputs[k] = torch.load(pred_file, weights_only=False)
        print(tag, "done earlier, skipped")
        continue
    split = fold_split(k)
    seqs = {s: vc.build_sequences(split[s], segments, visual, text, MODALITY) for s in ("train", "val", "test")}
    metrics, info, outputs = vc.train_and_test(
        MODEL_TYPE, seqs["train"], seqs["val"], seqs["test"], SEED, device,
        lambda_smooth=LAMBDA_SMOOTH, max_epochs=MAX_EPOCHS, ckpt_path=f"{CKPT_DIR}/{tag}.pt")
    n_videos = tuple(len(seqs[s]) for s in ("train", "val", "test"))
    for frames, m in (("all", metrics), ("annotated", outputs["metrics_annotated_only"])):
        vc.append_result(RESULTS_CSV, vc.make_result_row(
            MODEL_TYPE, BACKBONE, MODALITY, SEED, m, info, n_videos, f"{ROOT}/splits/cv5_fold{k}.csv",
            LAMBDA_SMOOTH, MAX_EPOCHS, eval_frames=frames, text_encoder=TEXT_ENCODER,
            protocol="v2_cv5", fold=k))
    torch.save(outputs, pred_file)                     # for pooled metrics / figures
    fold_metrics[k], fold_outputs[k] = metrics, outputs
    print(tag, {key: round(float(v), 2) for key, v in metrics.items()})
'''),
        code('''
# summary: mean ± std over folds, and pooled over all 200 test predictions (each video once)
keys = ["F1@10", "F1@25", "F1@50", "Edit", "MoF", "OSR", "boundary_P", "boundary_R"]
per_fold = {k: vc.evaluate_predictions(o["y_true"], o["y_pred"]) for k, o in sorted(fold_outputs.items())}
print(f"{MODEL_TYPE} | {BACKBONE} | {MODALITY}{ASR_SUFFIX} | {vc.FPS:g} FPS | folds {sorted(per_fold)}")
yt = [y for o in fold_outputs.values() for y in o["y_true"]]
yp = [y for o in fold_outputs.values() for y in o["y_pred"]]
pooled = vc.evaluate_predictions(yt, yp)
for key in keys:
    xs = np.array([float(m[key]) for m in per_fold.values()])
    print(f"  {key:11s} {xs.mean():6.2f} ± {xs.std(ddof=1) if len(xs) > 1 else 0:.2f}   pooled ({len(yt)} videos) {float(pooled[key]):6.2f}")
'''),
    ]


def main():
    v2_dir = os.path.join(HERE, "v2")
    os.makedirs(v2_dir, exist_ok=True)
    out_v2 = {
        "01_asr_text_features.ipynb": nb(to_v2(ASR_NB)),
        "02_visual_features.ipynb": nb(to_v2(VIS_NB)),
        "03_train_MSTCNpp_cv5.ipynb": nb(train_nb_cv("mstcn++", "03 — MS-TCN++")),
        "04_train_BiLSTMCRF_cv5.ipynb": nb(train_nb_cv("bilstm-crf", "04 — BiLSTM-CRF")),
        "05_videomae_features.ipynb": nb(VIDEOMAE_NB),
    }
    for name, content in out_v2.items():
        with open(os.path.join(v2_dir, name), "w", encoding="utf8") as f:
            json.dump(content, f, ensure_ascii=False, indent=1)
        print("wrote v2/" + name)
    out = {
        "01_asr_text_features.ipynb": nb(ASR_NB),
        "02_visual_features.ipynb": nb(VIS_NB),
        "03_train_MSTCNpp.ipynb": nb(train_nb("mstcn++", "03 — MS-TCN++")),
        "04_train_BiLSTMCRF.ipynb": nb(train_nb("bilstm-crf", "04 — BiLSTM-CRF")),
    }
    for name, content in out.items():
        with open(os.path.join(HERE, name), "w", encoding="utf8") as f:
            json.dump(content, f, ensure_ascii=False, indent=1)
        print("wrote", name)


if __name__ == "__main__":
    main()
