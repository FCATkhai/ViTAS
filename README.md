# ViTAS: A Multimodal Framework for Temporal Action Segmentation in Vietnamese Cooking Videos

Code and annotations for the paper *ViTAS: A Multimodal Framework for Temporal Action
Segmentation in Vietnamese Cooking Videos* (TAIMMA 2027).

ViTAS has **200 Vietnamese cooking videos (10.6 h)** from YouTube and TikTok, annotated with
**1,834 segments** in **seven recipe-independent step classes**, and a fixed **five-fold
video-level cross-validation** protocol.

| Repository | Contents |
|---|---|
| **GitHub** (this repo) | annotations, video list with URLs, folds, annotation guideline, code |
| **Hugging Face** [FCATkhai/ViTAS](https://huggingface.co/datasets/FCATkhai/ViTAS) | the same metadata plus ChunkFormer ASR transcripts, the hand-checked ASR reference, and frozen features at 2 FPS for five encoders and PhoBERT |

The videos themselves are **not redistributed**: they belong to their creators. `tools/download_videos.py`
fetches them from the public URLs; 197 of the 200 URLs were available when the dataset was released.

## Classes

| id | label | ASCII | English |
|---|---|---|---|
| 0 | Giới thiệu | Gioi_Thieu | Introduction |
| 1 | Sơ chế | So_Che | Preparation |
| 2 | Cắt thái | Cat_Thai | Cutting |
| 3 | Tẩm ướp/Trộn | Tam_Uop/Tron | Marinating/Mixing |
| 4 | Xào/Nấu | Xao/Nau | Cooking |
| 5 | Nêm nếm | Nem | Seasoning |
| 6 | Trình bày | Trinh_Bay | Plating |

See `guideline/annotation_guideline.md` for the definitions and priority rules.

## Data files (`data/`)

| File | One row per | Columns |
|---|---|---|
| `metadata.csv` | segment | `video, segment, start, end` (seconds), `label` (Vietnamese), `label_ascii`, `label_en`, `label_id` |
| `videos.csv` | video | `video` id, `url`, `platform`, `url_available`, `source` (`inherited` from the earlier study / `new`), `fold`, `duration_s`, `width`, `height`, `codec`, `n_segments`, `annotated_start_s`, `annotated_end_s`, `n_frames_2fps` |
| `labels.csv` | class | id and the three label forms |
| `splits/cv5_folds.csv` | video | the fold (0–4) of each video |
| `splits/cv5_fold<k>.csv` | video | round *k*: `split` is `test` for fold *k* (40 videos), `val` (24) or `train` (136) |
| `video_split.csv` | video | the earlier fixed split, used only by the feature notebooks to list the videos |

Times refer to the annotated copy of each video; `duration_s` lets you check that a downloaded
copy matches. Some adjacent segments overlap by a fraction of a second; they are kept as annotated.

**Evaluation protocol.** For round *k*, train on `train`, select the model on `val`, and test on
fold *k*; report the mean over the five rounds. Each sequence spans the annotated part of the
video, from `annotated_start_s` to `annotated_end_s`, sampled at 2 FPS at bin centres
(`t0 + (i + 0.5) / 2`); frames in unlabelled gaps take the nearest segment's label
(`src/vitas_common.py`: `video_timeline`, `frame_labels`). Metrics: F1@{10,25,50}, Edit, frame
accuracy (MoF), as in MS-TCN.

## Code

| Folder | Contents |
|---|---|
| `src/vitas_common.py` | data loading, timeline, ASR re-segmentation and alignment, MS-TCN++ and BiLSTM-CRF, training, metrics |
| `src/videomae_features.py` | VideoMAE-B clip features (includes a fix for transformers 5.x leaving the attention `q_bias`/`v_bias` unloaded) |
| `src/build_notebooks.py` | generates the Colab notebooks in `notebooks/` |
| `notebooks/` | 01 ASR + PhoBERT text features, 02 image features, 03/04 MS-TCN++ / BiLSTM-CRF five-fold training, 05 VideoMAE features |
| `asr/` | the ASR comparison (`asr_compare.py`) and the scoring against the hand-checked reference (`asr_gold.py`) |
| `analysis/` | scripts that produce the paper's tables and figures; `runs_cv5.csv` holds every run reported in the paper |
| `tools/download_videos.py` | downloads and checks the videos |

### Reproducing

1. `python tools/download_videos.py --out videos` (needs `yt-dlp` and `ffmpeg`).
2. Copy `data/` and `videos/` (as `data/video/`) to Google Drive as `MyDrive/LV/vitas_v2`, and `src/*.py`
   to `MyDrive/LV/repair`, then run the notebooks in order on a GPU runtime. The notebooks write
   features, predictions and `runs_cv5.csv` to Drive.
   To skip steps 1–2 and the feature notebooks, use the features from Hugging Face.
3. `python analysis/aggregate_results.py` rebuilds the result tables from `runs_cv5.csv`. The
   boundary columns of the sampling-rate table come from `analysis/fps_boundaries.csv`, which
   `analysis/fps_boundaries.py` recomputes from the saved test predictions (`analysis/preds/`)
   with a 2.0 s tolerance, a whole number of frames at 1, 2 and 5 FPS.
4. `python analysis/narration_cues.py --transcripts <hf>/transcripts/chunkformer` counts how often
   each step overlaps a transcript segment containing "nêm" (Sect. 6.4).

Main dependencies: Python 3.10+, PyTorch, timm, transformers, decord, py_vncorenlp, ChunkFormer.

## Licence

- Annotations, splits, guideline, transcripts and features: **CC BY-NC 4.0** (`LICENSE-DATA`).
- Code: **MIT** (`LICENSE`).
- The videos are owned by their creators and are not covered by either licence. If you are a
  creator and want your video removed from the list, contact npkhai2004@gmail.com.

## Citation

```bibtex
@inproceedings{nguyen2027vitas,
  title     = {{ViTAS}: A Multimodal Framework for Temporal Action Segmentation in Vietnamese Cooking Videos},
  author    = {Nguyen, Phuoc-Khai and Huynh, Gia-Khuong and Tran-Nguyen, Minh-Thu},
  booktitle = {TAIMMA 2027},
  year      = {2027},
  note      = {Under review}
}
```

130 of the videos and their first annotations come from an earlier study (Thai Hoa La, 2025);
all labels were revised for ViTAS.
