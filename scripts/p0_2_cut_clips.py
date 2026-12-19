# scripts/p0_2_cut_clips.py
# clip_candidates.csv 에서 use=O 인 구간만 잘라 data/raw_videos/<class>/<file>.mp4 로 저장
# - 모든 클립 30fps 로 통일 (원본: 25 / 29.97 / 30 / 59.94 등 섞여 있음)
# - mirror=1 (거울모드 영상) 은 좌우반전
# - 소리 제거
# 실행: python scripts/p0_2_cut_clips.py   (ffmpeg: imageio-ffmpeg 패키지 것을 사용, 없으면 시스템 ffmpeg)
import os, csv, subprocess, shutil


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "clip_candidates.csv")
SRC = os.path.join(ROOT, "data", "raw_videos", "_full")
DST = os.path.join(ROOT, "data", "raw_videos")
FPS = 30

rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
for r in rows:
    if r["use(O/X)"] != "O":
        continue
    cls = r["file"].rsplit("_", 1)[0]
    os.makedirs(os.path.join(DST, cls), exist_ok=True)
    a, b = float(r["start_s"]), float(r["end_s"])
    vf = f"fps={FPS}" + (",hflip" if r["mirror"] == "1" else "")
    out = os.path.join(DST, cls, r["file"] + ".mp4")
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{a}", "-i",
                    os.path.join(SRC, r["file"] + ".mp4"), "-t", f"{b - a:.2f}",
                    "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", out],
                   check=True)
    print(cls, r["file"], f"{a}-{b}s", "flip" if r["mirror"] == "1" else "")
