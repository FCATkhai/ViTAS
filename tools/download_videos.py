"""Download the ViTAS videos from their public URLs and check them against data/videos.csv.

    pip install yt-dlp          # ffmpeg/ffprobe must be on PATH
    python tools/download_videos.py --out videos

Each video is saved as videos/<id>.mp4 (e.g. videos/vitas_001.mp4), the file name used by
data/video_split.csv and data/splits/*.csv. The videos are NOT redistributed by ViTAS: they
belong to their creators and you are responsible for complying with the platforms' terms of
service and the copyright law that applies to you.

After downloading, the script compares each file's duration with the annotated copy. A
difference of more than --tol seconds means the platform now serves a different edit and the
annotation times may no longer line up; such videos are listed in videos/check.csv.
AV1 files (which some decoders cannot read) are transcoded to H.264 at the same frame rate,
as was done for the annotated copies.
"""
import argparse
import csv
import json
import os
import subprocess


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=codec_name,r_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    return j["streams"][0]["codec_name"], float(j["format"]["duration"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(os.path.dirname(__file__), "..", "data", "videos.csv"))
    ap.add_argument("--out", default="videos")
    ap.add_argument("--tol", type=float, default=1.0, help="allowed duration difference (s)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = list(csv.DictReader(open(args.csv, encoding="utf8")))
    report = []
    for r in rows:
        vid, path = r["video"], os.path.join(args.out, r["video"] + ".mp4")
        if r["url_available"] != "yes":
            report.append([vid, "no_url", "", r["duration_s"]])
            continue
        if not os.path.exists(path):
            res = subprocess.run(["yt-dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4",
                                  "-o", path, r["url"]])
            if res.returncode != 0 or not os.path.exists(path):
                report.append([vid, "download_failed", "", r["duration_s"]])
                continue
        codec, dur = probe(path)
        if codec == "av1":
            tmp = path + ".h264.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-c:v", "libx264", "-crf", "18",
                            "-fps_mode", "passthrough", "-c:a", "copy", tmp], check=True)
            os.replace(tmp, path)
        ok = abs(dur - float(r["duration_s"])) <= args.tol
        report.append([vid, "ok" if ok else "duration_mismatch", f"{dur:.3f}", r["duration_s"]])

    with open(os.path.join(args.out, "check.csv"), "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "status", "downloaded_duration_s", "annotated_duration_s"])
        w.writerows(report)
    n_ok = sum(x[1] == "ok" for x in report)
    print(f"{n_ok}/{len(rows)} videos ok; see {os.path.join(args.out, 'check.csv')}")


if __name__ == "__main__":
    main()
