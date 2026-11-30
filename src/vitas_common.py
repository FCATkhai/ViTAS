"""Shared code for the ViTAS repair protocol (R1-R3, R6-R8).

Protocol differences from the thesis notebooks (see README.md):
  * R1  video-level split (splits/video_split_seed42.csv); one sequence = one full video
  * R2  every frame sampled at a fixed FPS (default 2) from the *full* video,
        not from ground-truth clips, and independent of the label
  * R3  text features are time-aligned ChunkFormer ASR segments, not one PhoBERT
        vector per ground-truth clip
  * class weights are computed from training-set *frame* counts with labels in
    the same order as the label ids (the thesis MS-TCN++ notebooks hard-coded
    clip counts in frequency order, misaligned with the alphabetical label ids)
  * F1@k uses the standard MS-TCN matching (best-IoU GT segment per prediction)

Model architectures, losses and optimisation settings are kept identical to the
thesis notebooks.
"""
import csv
import json
import os
import random
import re
import time
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------
FPS = 2.0  # default protocol rate; change with set_fps() (FPS sensitivity study)


def set_fps(fps):
    """Set the frame rate used by video_timeline / evaluate_predictions / result rows."""
    global FPS
    FPS = float(fps)
    return FPS


def fps_tag(fps=None):
    """'' at the default 2 FPS (keeps the original file/run names), else e.g. '_5fps'."""
    fps = FPS if fps is None else fps
    return "" if float(fps) == 2.0 else f"_{float(fps):g}fps"


def fps_str(fps=None):
    """For feature file names: 2 -> '2', 0.5 -> '0.5'."""
    return f"{float(FPS if fps is None else fps):g}"


# ASR behind the text features. ChunkFormer is the main protocol (no suffix, so existing
# files and runs.csv rows keep their names); Whisper-small is only for the ASR study.
ASR_SUFFIX = {"chunkformer": "", "whisper-small": "_whisper-small"}


def asr_tag(asr):
    return ASR_SUFFIX[asr]


def text_feature_file(feat_dir, context=1, asr="chunkformer", fps=None):
    return f"{feat_dir}/text_phobert_ctx{context}_{fps_str(fps)}fps{asr_tag(asr)}.pt"
# canonical order = typical order of steps in a cooking video
LABELS = ["Giới thiệu", "Sơ chế", "Cắt thái", "Tẩm ướp/Trộn", "Xào/Nấu", "Nêm nếm", "Trình bày"]
LABELS_EN = ["Introduction", "Preparation", "Cutting", "Marinating/Mixing", "Cooking", "Seasoning", "Plating"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)

RESULT_COLUMNS = [
    "run_id", "timestamp", "protocol", "split_file", "model", "backbone", "text_encoder",
    "modality", "seed", "fps", "lambda_smooth", "class_weights", "max_epochs", "best_epoch",
    "n_train_videos", "n_val_videos", "n_test_videos",
    "val_F1@50",
    "F1@10", "F1@25", "F1@50", "Edit", "MoF",
    "avg_gt_segments", "avg_pred_segments", "OSR",
    "boundary_P", "boundary_R", "boundary_tol_s",
    "eval_frames", "notes",
    "fold",   # cross-validation fold (v2_cv5 protocol); empty for the fixed-split repair_v1 runs
]


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------
# annotations, split, timeline, frame labels
# ----------------------------------------------------------------------------
def load_metadata(path):
    """metadata.csv -> {video: [(start, end, label_id), ...] sorted by start}."""
    segs = {}
    with open(path, encoding="utf8") as f:
        for r in csv.DictReader(f):
            v = nfc(r["video"])
            segs.setdefault(v, []).append((float(r["start"]), float(r["end"]), LABEL2ID[nfc(r["label"])]))
    for v in segs:
        segs[v].sort()
    return segs


def load_split(path):
    """video_split csv -> {"train": [videos], "val": [...], "test": [...]}."""
    out = {"train": [], "val": [], "test": []}
    with open(path, encoding="utf8") as f:
        for r in csv.DictReader(f):
            out[r["split"]].append(nfc(r["video"]))
    return out


def video_timeline(segments, fps=None, trim_to_annotated=True, duration=None):
    """Frame timestamps (seconds) of one video.

    Frames are sampled uniformly at `fps`, at bin centres. With
    trim_to_annotated=True the timeline spans [first segment start, last
    segment end]: leading/trailing unannotated footage (at most 70 s per
    video) is dropped. Internal boundaries are never used.
    """
    if trim_to_annotated:
        t0 = min(s[0] for s in segments)
        t1 = max(s[1] for s in segments)
    else:
        assert duration is not None
        t0, t1 = 0.0, float(duration)
    fps = FPS if fps is None else fps
    n = int(np.floor((t1 - t0) * fps))
    return t0 + (np.arange(n) + 0.5) / fps


def frame_labels(segments, times):
    """Label per frame time.

    A frame inside one or more annotated segments gets the label of the
    segment that started last (handles the small annotation overlaps).
    A frame in an unannotated gap gets the label of the nearest segment, so
    the boundary falls at the middle of the gap. Returns (labels, annotated_mask).
    """
    starts = np.array([s[0] for s in segments])
    ends = np.array([s[1] for s in segments])
    labs = np.array([s[2] for s in segments])
    t = times[:, None]
    inside = (t >= starts[None]) & (t < ends[None])
    annotated = inside.any(1)
    # latest-starting containing segment
    start_if_inside = np.where(inside, starts[None], -np.inf)
    idx_in = start_if_inside.argmax(1)
    # nearest segment (distance 0 if inside)
    dist = np.maximum(0, np.maximum(starts[None] - t, t - ends[None]))
    idx_near = dist.argmin(1)
    idx = np.where(annotated, idx_in, idx_near)
    return labs[idx].astype(np.int64), annotated


# ----------------------------------------------------------------------------
# text (R3): time-aligned ASR segments -> per-frame PhoBERT features
# ----------------------------------------------------------------------------
_NOISE = re.compile(r"\[.*?\]|\(.*?\)")


def clean_asr_text(text):
    text = text.replace("\n", " ")
    text = _NOISE.sub("", text)  # [âm nhạc], (music) ...
    return re.sub(r"\s+", " ", text).strip()


def asr_context_texts(asr_segments, context=1):
    """For ASR segment i, the text of segments i-context .. i+context."""
    texts = [clean_asr_text(s["text"]) for s in asr_segments]
    out = []
    for i in range(len(texts)):
        lo, hi = max(0, i - context), min(len(texts), i + context + 1)
        out.append(" ".join(t for t in texts[lo:hi] if t))
    return out


# ChunkFormer ASR (khanhld/chunkformer-ctc-large-vie). Chosen over Whisper-small after a
# comparison against downloaded YouTube/TikTok captions (LV-project/utils/asr_compare.py).
# Its default 0.5 s silence split gives segments up to ~90 s on fast speech, so we decode
# with a short silence threshold (pieces of 1-3 words with times) and regroup them.
CHUNKFORMER_ID = "khanhld/chunkformer-ctc-large-vie"
ASR_FINE_SILENCE = 0.24  # s; ChunkFormer works in 80 ms frames, so this is a 3-frame pause
ASR_MAX_SEG = 8.0        # s; split any segment longer than this at its largest pause
ASR_BIG_GAP = 0.6        # s; always split at a pause at least this long
ASR_MIN_SEG = 1.5        # s; merge shorter segments into the neighbour across the smaller pause


def chunkformer_time(s):
    """ChunkFormer timestamps are 'hh:mm:ss:mmm'."""
    h, m, sec, ms = (int(x) for x in s.strip().split(":"))
    return h * 3600 + m * 60 + sec + ms / 1000


def resegment_asr(pieces, max_seg=ASR_MAX_SEG, big_gap=ASR_BIG_GAP, min_seg=ASR_MIN_SEG):
    """Group short timed ASR pieces into sentence-sized segments (text unchanged).

    1. Recursively split at the largest pause while a group is longer than max_seg
       or that pause is >= big_gap.
    2. Merge each segment shorter than min_seg into the neighbour across the smaller
       pause, if that pause is < big_gap and the result stays <= max_seg.
    """
    pieces = [dict(p) for p in pieces if p["text"].strip()]
    out = []

    def rec(g):
        if len(g) > 1:
            gaps = [g[i + 1]["start"] - g[i]["end"] for i in range(len(g) - 1)]
            i = max(range(len(gaps)), key=gaps.__getitem__)
            if g[-1]["end"] - g[0]["start"] > max_seg or gaps[i] >= big_gap:
                rec(g[: i + 1])
                rec(g[i + 1:])
                return
        out.append({"start": g[0]["start"], "end": g[-1]["end"], "text": " ".join(p["text"].strip() for p in g)})

    if pieces:
        rec(pieces)

    changed = True
    while changed:
        changed = False
        order = sorted(range(len(out)), key=lambda i: out[i]["end"] - out[i]["start"])
        for i in order:
            s = out[i]
            if s["end"] - s["start"] >= min_seg:
                break
            cand = []
            for j in (i - 1, i + 1):
                if 0 <= j < len(out):
                    a, b = (out[j], s) if j < i else (s, out[j])
                    gap = b["start"] - a["end"]
                    if gap < big_gap and b["end"] - a["start"] <= max_seg:
                        cand.append((gap, j))
            if cand:
                _, j = min(cand)
                a, b = (j, i) if j < i else (i, j)
                out[a] = {"start": out[a]["start"], "end": out[b]["end"], "text": out[a]["text"] + " " + out[b]["text"]}
                del out[b]
                changed = True
                break
    return out


def chunkformer_transcribe(model, audio_path, total_batch_duration=600):
    """Full-video ChunkFormer ASR -> [{start, end, text}] sentence-sized segments."""
    r = model.endless_decode(audio_path, chunk_size=64, left_context_size=128, right_context_size=128,
                             total_batch_duration=total_batch_duration, return_timestamps=True,
                             max_silence_duration=ASR_FINE_SILENCE)
    pieces = [{"start": chunkformer_time(p["start"]), "end": chunkformer_time(p["end"]), "text": p["decode"]} for p in r]
    return resegment_asr(pieces)


ASR_PAD = 0.5  # s; frames this close to a segment (short pauses) still get its text


def frame_to_asr_index(asr_segments, times, pad=ASR_PAD):
    """Index of the ASR segment covering each frame time, -1 for silence.

    Frames inside a segment get that segment; frames within `pad` seconds of a
    segment (pauses between ChunkFormer segments, which end tightly on speech)
    get the nearest one, so the text feature does not flicker off mid-sentence.
    """
    idx = np.full(len(times), -1, dtype=np.int64)
    for i, s in enumerate(asr_segments):
        sel = (times >= s["start"]) & (times < s["end"]) & (idx == -1)
        idx[sel] = i
    if pad > 0 and asr_segments:
        st = np.array([s["start"] for s in asr_segments])
        en = np.array([s["end"] for s in asr_segments])
        for k in np.where(idx == -1)[0]:
            d = np.maximum(st - times[k], times[k] - en)  # distance outside each segment
            j = int(np.argmin(d))
            if d[j] <= pad:
                idx[k] = j
    return idx


# ----------------------------------------------------------------------------
# sequences
# ----------------------------------------------------------------------------
def build_sequences(videos, segments, visual=None, text=None, modality="visual+text"):
    """List of dicts {video, x (T,D) float32, y (T,), ann (T,) bool}.

    visual / text: {video: tensor (T, D)} produced by the feature notebooks on
    the same timeline. modality in {"visual+text", "visual", "text"}.
    """
    seqs = []
    for v in videos:
        times = video_timeline(segments[v])
        y, ann = frame_labels(segments[v], times)
        parts = []
        if "visual" in modality:
            parts.append(visual[v].float())
        if "text" in modality:
            parts.append(text[v].float())
        for p in parts:
            assert p.shape[0] == len(times), f"{v}: feature length {p.shape[0]} != timeline {len(times)}"
        x = torch.cat(parts, dim=1)
        seqs.append({"video": v, "x": x, "y": torch.from_numpy(y), "ann": torch.from_numpy(ann)})
    return seqs


def collate_fn(batch):
    from torch.nn.utils.rnn import pad_sequence
    x = pad_sequence([b["x"] for b in batch], batch_first=True)               # (B,T,D)
    y = pad_sequence([b["y"] for b in batch], batch_first=True, padding_value=-1)
    ann = pad_sequence([b["ann"] for b in batch], batch_first=True, padding_value=False)
    lengths = torch.tensor([len(b["y"]) for b in batch])
    mask = torch.arange(x.size(1))[None, :] < lengths[:, None]
    return x, y, mask, ann, [b["video"] for b in batch]


def make_loader(seqs, shuffle, batch_size=4, seed=0):
    from torch.utils.data import DataLoader
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(seqs, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, generator=g)


def train_frame_counts(train_seqs):
    c = np.zeros(NUM_CLASSES)
    for s in train_seqs:
        c += np.bincount(s["y"].numpy(), minlength=NUM_CLASSES)
    return c


# ----------------------------------------------------------------------------
# models (unchanged from the thesis notebooks)
# ----------------------------------------------------------------------------
class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation, in_channels, out_channels):
        super().__init__()
        self.conv_dilated = nn.Conv1d(in_channels, out_channels, 3, padding=dilation, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        out = self.relu(self.conv_dilated(x))
        out = self.dropout(self.conv_1x1(out))
        return x + out


class DualDilatedResidualLayer(nn.Module):
    def __init__(self, dilation_1, dilation_2, channels):
        super().__init__()
        self.conv_d1 = nn.Conv1d(channels, channels, 3, padding=dilation_1, dilation=dilation_1)
        self.conv_d2 = nn.Conv1d(channels, channels, 3, padding=dilation_2, dilation=dilation_2)
        self.conv_fusion = nn.Conv1d(2 * channels, channels, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        out = torch.cat([self.conv_d1(x), self.conv_d2(x)], dim=1)
        out = self.dropout(self.relu(self.conv_fusion(out)))
        return x + out


class PredictionStage(nn.Module):
    def __init__(self, num_layers, num_f_maps, dim, num_classes):
        super().__init__()
        self.conv_in = nn.Conv1d(dim, num_f_maps, 1)
        self.layers = nn.ModuleList([
            DualDilatedResidualLayer(2 ** i, 2 ** (num_layers - 1 - i), num_f_maps) for i in range(num_layers)
        ])
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x):
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class RefinementStage(nn.Module):
    def __init__(self, num_layers, num_f_maps, num_classes):
        super().__init__()
        self.conv_in = nn.Conv1d(num_classes, num_f_maps, 1)
        self.layers = nn.ModuleList([DilatedResidualLayer(2 ** i, num_f_maps, num_f_maps) for i in range(num_layers)])
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x):
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class MSTCN_PP(nn.Module):
    """As in the thesis: one refinement stage whose weights are shared across
    num_refinement_stages applications."""

    def __init__(self, num_refinement_stages=4, num_layers_pred=10, num_layers_refine=10,
                 num_f_maps=128, dim=1536, num_classes=NUM_CLASSES):
        super().__init__()
        self.pred_stage = PredictionStage(num_layers_pred, num_f_maps, dim, num_classes)
        self.refine_stage = RefinementStage(num_layers_refine, num_f_maps, num_classes)
        self.num_refinement_stages = num_refinement_stages

    def forward(self, x):  # x (B, D, T)
        out = self.pred_stage(x)
        outputs = [out]
        for _ in range(self.num_refinement_stages):
            out = self.refine_stage(F.softmax(out, dim=1))
            outputs.append(out)
        return outputs


def mstcn_loss(outputs, y, mask, ce_loss, lambda_smooth=0.15):
    total = 0.0
    mask = mask.float()
    for out in outputs:
        B, C, T = out.shape
        ce = ce_loss(out.permute(0, 2, 1).reshape(-1, C), y.reshape(-1))
        log_prob = F.log_softmax(out, dim=1)
        diff = (log_prob[:, :, 1:] - log_prob[:, :, :-1]) ** 2
        smooth_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(1)
        masked = torch.clamp(diff, min=0, max=16) * smooth_mask
        smooth = masked.sum() / (smooth_mask.sum() + 1e-8)
        total = total + ce + lambda_smooth * smooth
    return total


class BiLSTM_CRF(nn.Module):
    def __init__(self, input_dim=1536, hidden=384, num_labels=NUM_CLASSES, dropout=0.1, class_weights=None):
        super().__init__()
        from torchcrf import CRF
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_labels)
        self.crf = CRF(num_labels, batch_first=True)
        self.register_buffer("class_weights",
                             None if class_weights is None else class_weights.view(1, 1, -1).float())

    def emissions(self, x):
        out, _ = self.lstm(x)
        em = self.fc(self.dropout(out))
        if self.class_weights is not None:
            em = em * self.class_weights
        return em

    def forward(self, x, mask, labels=None):
        em = self.emissions(x)
        if labels is not None:
            return -self.crf(em, labels, mask=mask, reduction="mean")
        return self.crf.decode(em, mask=mask)


def mstcn_class_weights(counts):
    w = 1.0 / np.maximum(counts, 1)  # a class absent from training cannot blow up the loss
    return torch.tensor(w / w.mean(), dtype=torch.float)


def bilstm_class_weights(counts):
    w = counts.sum() / np.maximum(counts, 1)
    w = w / w.mean()
    return torch.tensor(w ** 0.5, dtype=torch.float)


# ----------------------------------------------------------------------------
# metrics (standard MS-TCN definitions, computed per video)
# ----------------------------------------------------------------------------
def to_segments(labels):
    labels = np.asarray(labels)
    if len(labels) == 0:
        return [], [], []
    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(labels)]])
    return labels[starts].tolist(), starts.tolist(), ends.tolist()


def f_score_counts(pred, gt, overlap):
    p_lab, p_s, p_e = to_segments(pred)
    g_lab, g_s, g_e = to_segments(gt)
    g_lab, g_s, g_e = np.array(g_lab), np.array(g_s), np.array(g_e)
    tp = fp = 0
    hits = np.zeros(len(g_lab), dtype=bool)
    for j in range(len(p_lab)):
        inter = np.minimum(p_e[j], g_e) - np.maximum(p_s[j], g_s)
        union = np.maximum(p_e[j], g_e) - np.minimum(p_s[j], g_s)
        iou = (inter / union) * (g_lab == p_lab[j])
        idx = int(iou.argmax())
        if iou[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = True
        else:
            fp += 1
    fn = len(g_lab) - hits.sum()
    return tp, fp, fn


def levenshtein(a, b):
    m, n = len(a), len(b)
    d = np.zeros((m + 1, n + 1))
    d[:, 0] = np.arange(m + 1)
    d[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return d[m, n]


def edit_score(pred, gt):
    p, g = to_segments(pred)[0], to_segments(gt)[0]
    return (1 - levenshtein(p, g) / max(len(p), len(g), 1)) * 100


def boundary_pr(pred, gt, tol):
    """Greedy one-to-one matching of boundaries at most `tol` frames apart (tol may be fractional)."""
    gb = np.flatnonzero(np.asarray(gt)[1:] != np.asarray(gt)[:-1]) + 1
    pb = np.flatnonzero(np.asarray(pred)[1:] != np.asarray(pred)[:-1]) + 1
    if len(gb) == 0 and len(pb) == 0:
        return 1.0, 1.0
    if len(gb) == 0:
        return 0.0, 1.0
    if len(pb) == 0:
        return 1.0, 0.0
    used = np.zeros(len(gb), dtype=bool)
    tp = 0
    for b in pb:
        d = np.abs(gb - b).astype(float)
        d[used] = np.inf
        k = int(d.argmin())
        if d[k] <= tol:
            used[k] = True
            tp += 1
    return tp / len(pb), tp / len(gb)


def evaluate_predictions(y_true, y_pred, fps=None, boundary_tol_s=2.5, masks=None):
    """All metrics in percent (except segment counts / OSR).

    masks: optional list of bool arrays; if given, only those frames are kept
    (e.g. annotated-only evaluation) before computing every metric.
    """
    if masks is not None:
        y_true = [g[m] for g, m in zip(y_true, masks)]
        y_pred = [p[m] for p, m in zip(y_pred, masks)]
    res = {}
    for k in (0.10, 0.25, 0.50):
        tp = fp = fn = 0
        for p, g in zip(y_pred, y_true):
            a, b, c = f_score_counts(p, g, k)
            tp, fp, fn = tp + a, fp + b, fn + c
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        res[f"F1@{int(k * 100)}"] = 100 * 2 * prec * rec / max(prec + rec, 1e-8)
    res["Edit"] = float(np.mean([edit_score(p, g) for p, g in zip(y_pred, y_true)]))
    correct = sum(int((p == g).sum()) for p, g in zip(y_pred, y_true))
    total = sum(len(g) for g in y_true)
    res["MoF"] = 100 * correct / max(total, 1)
    n_gt = [len(to_segments(g)[0]) for g in y_true]
    n_pr = [len(to_segments(p)[0]) for p in y_pred]
    res["avg_gt_segments"] = float(np.mean(n_gt))
    res["avg_pred_segments"] = float(np.mean(n_pr))
    res["OSR"] = sum(n_pr) / max(sum(n_gt), 1)
    fps = FPS if fps is None else fps
    # tolerance in frames (float): a boundary matches if it is at most boundary_tol_s away.
    # Frame offsets are integers, so the effective tolerance is floor(tol_s * fps) / fps:
    # 2.5 s at 2 FPS, 2.4 s at 5 FPS, 2.0 s at 1 FPS (boundary resolution is 1 / fps).
    tol = boundary_tol_s * fps
    pr = [boundary_pr(p, g, tol) for p, g in zip(y_pred, y_true)]
    res["boundary_P"] = 100 * float(np.mean([a for a, _ in pr]))
    res["boundary_R"] = 100 * float(np.mean([b for _, b in pr]))
    res["boundary_tol_s"] = boundary_tol_s
    return res


def confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for g, p in zip(y_true, y_pred):
        np.add.at(cm, (g, p), 1)
    return cm


# ----------------------------------------------------------------------------
# training / inference
# ----------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=7):
        self.patience, self.counter, self.best, self.stop = patience, 0, None, False

    def step(self, score):
        if self.best is None or score > self.best:
            self.best, self.counter = score, 0
            return True
        self.counter += 1
        self.stop = self.counter >= self.patience
        return False


@torch.no_grad()
def predict(model, model_type, loader, device):
    model.eval()
    y_true, y_pred, anns, vids = [], [], [], []
    for x, y, mask, ann, videos in loader:
        x, mask = x.to(device), mask.to(device)
        if model_type == "mstcn++":
            pred = model(x.permute(0, 2, 1))[-1].argmax(1).cpu()
            pred = [pred[i, : int(mask[i].sum())].numpy() for i in range(len(videos))]
        else:
            pred = [np.array(p) for p in model(x, mask.bool())]
        for i in range(len(videos)):
            n = int(mask[i].sum())
            y_true.append(y[i, :n].numpy())
            y_pred.append(pred[i])
            anns.append(ann[i, :n].numpy())
            vids.append(videos[i])
    return y_true, y_pred, anns, vids


def build_model(model_type, dim, train_seqs, device, use_class_weights=True):
    counts = train_frame_counts(train_seqs)
    if model_type == "mstcn++":
        model = MSTCN_PP(dim=dim).to(device)
        w = mstcn_class_weights(counts).to(device) if use_class_weights else None
        ce = nn.CrossEntropyLoss(weight=w, ignore_index=-1, label_smoothing=0.05)
        return model, ce, (w.cpu().tolist() if w is not None else None)
    if model_type == "bilstm-crf":
        w = bilstm_class_weights(counts) if use_class_weights else None
        model = BiLSTM_CRF(input_dim=dim, class_weights=w).to(device)
        return model, None, (w.tolist() if w is not None else None)
    raise ValueError(model_type)


def train_and_test(model_type, train_seqs, val_seqs, test_seqs, seed, device,
                   lambda_smooth=0.15, max_epochs=50, lr=5e-4, weight_decay=0.01,
                   batch_size=4, use_class_weights=True, ckpt_path=None, log=print):
    """Train with val-F1@50 model selection; return (test_metrics, info, test_outputs)."""
    set_seed(seed)
    dim = train_seqs[0]["x"].shape[1]
    model, ce, weights = build_model(model_type, dim, train_seqs, device, use_class_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    stopper = EarlyStopping(patience=7)
    train_loader = make_loader(train_seqs, True, batch_size, seed)
    val_loader = make_loader(val_seqs, False, batch_size)
    test_loader = make_loader(test_seqs, False, batch_size)
    best_state, best_epoch = None, -1

    for epoch in range(max_epochs):
        model.train()
        tot = 0.0
        for x, y, mask, _, _ in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            if model_type == "mstcn++":
                loss = mstcn_loss(model(x.permute(0, 2, 1)), y, mask, ce, lambda_smooth)
            else:
                y_fixed = y.clone()
                y_fixed[y_fixed == -1] = 0
                loss = model(x, mask.bool(), y_fixed)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        yt, yp, _, _ = predict(model, model_type, val_loader, device)
        val = evaluate_predictions(yt, yp)
        sched.step(val["F1@50"])
        improved = stopper.step(val["F1@50"])
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        log(f"[{model_type} seed={seed}] epoch {epoch:2d} loss {tot / len(train_loader):.4f} "
            f"val F1@10/25/50 {val['F1@10']:.2f}/{val['F1@25']:.2f}/{val['F1@50']:.2f} "
            f"MoF {val['MoF']:.2f}{'  *best' if improved else ''}")
        if stopper.stop:
            log(f"early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(best_state, ckpt_path)
    yt, yp, anns, vids = predict(model, model_type, test_loader, device)
    metrics = evaluate_predictions(yt, yp)
    metrics_ann = evaluate_predictions(yt, yp, masks=[a.astype(bool) for a in anns])
    info = {"best_epoch": best_epoch, "val_F1@50": stopper.best, "class_weights": weights}
    outputs = {"videos": vids, "y_true": yt, "y_pred": yp, "annotated": anns,
               "confusion": confusion_matrix(yt, yp), "metrics_annotated_only": metrics_ann}
    return metrics, info, outputs


# ----------------------------------------------------------------------------
# result logging (R8)
# ----------------------------------------------------------------------------
def append_result(csv_path, row):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        out = {}
        for k in RESULT_COLUMNS:
            v = row.get(k, "")
            out[k] = f"{v:.4f}" if isinstance(v, float) else v
        w.writerow(out)


def make_result_row(model_type, backbone, modality, seed, metrics, info, n_videos, split_file,
                    lambda_smooth, max_epochs, eval_frames="all", notes="", text_encoder="phobert-base-v2",
                    protocol="repair_v1", fold=None):
    row = {
        "run_id": f"{model_type}_{backbone}_{modality}"
                  f"{'_' + text_encoder.split('+', 1)[1] if '+' in text_encoder and 'text' in modality else ''}"
                  f"{fps_tag()}{'' if fold is None else f'_f{fold}'}_s{seed}_{eval_frames}",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": protocol,
        "fold": "" if fold is None else fold,
        "split_file": os.path.basename(split_file),
        "model": model_type, "backbone": backbone,
        "text_encoder": text_encoder if "text" in modality else "",
        "modality": modality, "seed": seed, "fps": FPS,
        "lambda_smooth": lambda_smooth if model_type == "mstcn++" else "",
        "class_weights": json.dumps([round(w, 4) for w in info["class_weights"]]) if info["class_weights"] else "none",
        "max_epochs": max_epochs, "best_epoch": info["best_epoch"],
        "n_train_videos": n_videos[0], "n_val_videos": n_videos[1], "n_test_videos": n_videos[2],
        "val_F1@50": float(info["val_F1@50"]),
        "eval_frames": eval_frames, "notes": notes,
    }
    row.update({k: (float(v) if not isinstance(v, str) else v) for k, v in metrics.items()})
    return row
