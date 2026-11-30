"""Clip-level video features with VideoMAE-B (Kinetics-400 fine-tuned), one vector per timeline step.

Used by v2/05_videomae_features.ipynb (copy this file next to vitas_common.py on Drive).

For every timestamp t of the shared timeline (vc.video_timeline, 2 FPS) a clip of 16 frames is
taken, centred on t, with a fixed spacing of 4/30 s (the Kinetics sampling of VideoMAE: 16 frames
at stride 4 of 30 FPS video, ~2.1 s); clip frames before the start or after the end of the video are
clamped. Frames are resized (shorter side to the checkpoint's size) and centre-cropped, as the
checkpoint's image processor does, normalised with its mean/std, and the clip descriptor is the
classifier input of the checkpoint: mean of the patch tokens followed by its fc_norm (768-d).

The clip extends at most ~1 s beyond a timeline step and uses only video frames, so like the image
features it uses no label information beyond the shared timeline.
"""
import numpy as np
import torch  # noqa: F401  (import torch before transformers on Windows)
import torch.nn.functional as F

CHECKPOINT = "MCG-NJU/videomae-base-finetuned-kinetics"
N_FRAMES = 16
SPACING_S = 4 / 30.0


def load_qv_biases(model, checkpoint=CHECKPOINT):
    """The checkpoint stores the attention biases as `q_bias` / `v_bias` (no key bias). Some
    transformers versions (5.x) expect `query.bias` / `value.bias`, report them as missing, and leave
    them at zero. Copy them from the checkpoint file; key biases stay zero as in the original model.
    Returns the number of layers whose biases were copied (0 if the loader already did it)."""
    from huggingface_hub import hf_hub_download
    try:
        from safetensors.torch import load_file
        sd = load_file(hf_hub_download(checkpoint, "model.safetensors"))
    except Exception:  # noqa: BLE001  (older checkpoints ship pytorch_model.bin only)
        sd = torch.load(hf_hub_download(checkpoint, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    n = 0
    for i, layer in enumerate(model.videomae.encoder.layer):
        att = layer.attention.attention
        q, v = sd.get(f"videomae.encoder.layer.{i}.attention.attention.q_bias"), \
            sd.get(f"videomae.encoder.layer.{i}.attention.attention.v_bias")
        if q is None or getattr(att, "query", None) is None or att.query.bias is None:
            continue
        with torch.no_grad():
            q, v = q.to(att.query.bias), v.to(att.value.bias)    # same device and dtype as the model
            if not torch.equal(att.query.bias, q):
                att.query.bias.copy_(q)
                att.value.bias.copy_(v)
                if att.key.bias is not None:
                    att.key.bias.zero_()
                n += 1
    return n


class VideoMAEEncoder:
    def __init__(self, device="cuda", checkpoint=CHECKPOINT, fp16=True):
        from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
        proc = VideoMAEImageProcessor.from_pretrained(checkpoint)
        self.short = int(proc.size.get("shortest_edge", 224))
        self.crop = int(proc.crop_size["height"])
        self.mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
        try:   # fused attention (much faster for 1,568 tokens); same results up to numerical precision
            m = VideoMAEForVideoClassification.from_pretrained(checkpoint, attn_implementation="sdpa")
        except (ValueError, TypeError):
            m = VideoMAEForVideoClassification.from_pretrained(checkpoint)
        assert m.config.num_frames == N_FRAMES and m.config.use_mean_pooling, "unexpected checkpoint config"
        self.n_fixed_biases = load_qv_biases(m, checkpoint)
        self.dtype = torch.float16 if (fp16 and device != "cpu") else torch.float32
        self.backbone = m.videomae.to(device, self.dtype).eval()
        self.fc_norm = m.fc_norm.to(device, self.dtype).eval()
        self.device = device
        self.dim = m.config.hidden_size

    @torch.no_grad()
    def preprocess(self, frames):
        """uint8 (N,H,W,3) numpy -> uint8 (N,3,crop,crop) tensor on CPU (resize + centre crop)."""
        x = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float()
        H, W = x.shape[-2:]
        s = self.short / min(H, W)
        x = F.interpolate(x, size=(max(self.crop, int(round(H * s))), max(self.crop, int(round(W * s)))),
                          mode="bilinear", align_corners=False)
        h, w = x.shape[-2:]
        top, left = (h - self.crop) // 2, (w - self.crop) // 2
        x = x[:, :, top:top + self.crop, left:left + self.crop]
        return x.round().clamp(0, 255).to(torch.uint8).cpu()

    @torch.no_grad()
    def encode_clips(self, clips):
        """uint8 (B,16,3,crop,crop) -> float (B,768)."""
        x = clips.to(self.device).float() / 255.0
        B, T = x.shape[:2]
        x = ((x.view(B * T, *x.shape[2:]) - self.mean) / self.std).view(B, T, *x.shape[2:])
        h = self.backbone(pixel_values=x.to(self.dtype)).last_hidden_state   # (B, tokens, 768)
        return self.fc_norm(h.mean(1)).float().cpu()


def open_video(path):
    """decord VideoReader; decord cannot decode AV1 (8 of the 200 videos), so fall back to a
    temporary H.264 copy with the same resolution and frame rate (frame indices unchanged).
    Same logic as notebook 02."""
    import hashlib
    import os
    import subprocess
    import tempfile
    from decord import VideoReader, cpu
    try:
        return VideoReader(path, ctx=cpu(0))
    except Exception as e:  # noqa: BLE001
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        tmp = os.path.join(tempfile.gettempdir(), hashlib.md5(path.encode()).hexdigest() + "_h264.mp4")
        if not os.path.exists(tmp):
            print(f"decord failed ({str(e)[:60]}...) -> transcoding to H.264:", os.path.basename(path))
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-map", "0:v:0", "-an",
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-vsync", "passthrough", tmp],
                               capture_output=True, text=True)
            if r.returncode != 0:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise RuntimeError(f"ffmpeg failed on {path}:\n{r.stderr[-1500:]}")
        return VideoReader(tmp, ctx=cpu(0))


def clip_frame_indices(times, video_fps, n_video_frames):
    """(T, 16) frame indices: 16 frames centred on each time, SPACING_S apart, clamped to the video."""
    offs = (np.arange(N_FRAMES) - (N_FRAMES - 1) / 2) * SPACING_S
    idx = np.round((np.asarray(times)[:, None] + offs[None, :]) * video_fps).astype(int)
    return np.clip(idx, 0, n_video_frames - 1)


def video_clip_features(vr, times, enc, decode_chunk=64, batch=8):
    """vr: decord VideoReader; times: timeline (s). Returns float16 tensor (T, 768)."""
    idx = clip_frame_indices(times, vr.get_avg_fps(), len(vr))
    uniq = np.unique(idx)
    crops = torch.empty((len(uniq), 3, enc.crop, enc.crop), dtype=torch.uint8)
    for i in range(0, len(uniq), decode_chunk):          # decode + crop in chunks (full frames are large)
        crops[i:i + decode_chunk] = enc.preprocess(vr.get_batch(uniq[i:i + decode_chunk].tolist()).asnumpy())
    pos = np.searchsorted(uniq, idx)                      # (T, 16) rows of `crops`
    out = [enc.encode_clips(crops[torch.from_numpy(pos[i:i + batch])]) for i in range(0, len(pos), batch)]
    return torch.cat(out).half()
