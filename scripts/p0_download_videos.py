# scripts/p0_download_videos.py
# clip_candidates.csv 의 유튜브 후보 영상을 data/raw_videos/_full/<video_id>.mp4 로 받는다.
# - 같은 영상이 두 클래스에 있으면(알다/모르다 같이 나오는 영상) 한 번만 받음
# - 이미 받은 건 건너뜀 → 중간에 끊겨도 다시 실행하면 이어서 받음
# - 결과는 data/download_log.csv 에 기록 (보고서 '데이터 수집 과정' 근거)
#
# 실행: python scripts/p0_download_videos.py

import os
import csv
import datetime
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
CSV_NAME = sys.argv[1] if len(sys.argv) > 1 else "clip_candidates.csv"  # 추가 후보: python scripts/p0_download_videos.py clip_candidates_add.csv
CSV_PATH = os.path.join(ROOT, "data", CSV_NAME)
OUT_DIR = os.path.join(ROOT, "data", "raw_videos", "_full")
LOG_PATH = os.path.join(ROOT, "data", CSV_NAME.replace("clip_candidates", "download_log"))
os.makedirs(OUT_DIR, exist_ok=True)


def download_ytdlp(url, out_path):
    # conda 환경(Python 3.9)과 상관없이 도는 yt-dlp 단독 실행 파일 사용
    # (pip 최신 yt-dlp는 Python 3.10+ 필요 → 3.9에선 옛 버전이 깔려 403 에러)
    import subprocess
    tools = os.path.join(ROOT, "tools")
    cmd = [os.path.join(tools, "yt-dlp_macos"),
           "--js-runtimes", "deno:" + os.path.join(tools, "deno"),
           "-f", "bv*[height<=720][vcodec^=avc1]/b[height<=720][ext=mp4]/b[ext=mp4]/b",
           "-o", out_path, "--no-warnings", "-q", url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "unknown")


def download_pytubefix(url, out_path):
    from pytubefix import YouTube
    yt = YouTube(url)
    st = yt.streams.filter(progressive=True, file_extension="mp4").get_highest_resolution()
    st.download(output_path=os.path.dirname(out_path), filename=os.path.basename(out_path))


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, _ = cap.read()
    cap.release()
    return dict(fps=round(fps, 2), n_frames=n, width=w, height=h,
                duration_s=round(n / fps, 2) if fps else 0, readable=ok)


def main():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # video_id 기준으로 묶기 (한 영상 → 여러 클래스 가능)
    videos = {}
    for r in rows:
        v = videos.setdefault(r["video_id"], {"url": r["url"], "classes": [],
                                              "channel": r["channel(수행자)"]})
        v["classes"].append(r["class"])

    log = []
    for i, (vid, v) in enumerate(videos.items(), 1):
        out_path = os.path.join(OUT_DIR, f"{vid}.mp4")
        status, method, err = "", "", ""
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            status, method = "exists", "-"
        else:
            for name, fn in [("yt-dlp", download_ytdlp), ("pytubefix", download_pytubefix)]:
                try:
                    fn(v["url"], out_path)
                    status, method, err = "ok", name, ""
                    break
                except Exception as e:
                    status, err = "fail", f"{name}: {str(e)[:150]}"
        info = video_info(out_path) if status in ("ok", "exists") else {}
        print(f"[{i}/{len(videos)}] {vid} {'/'.join(v['classes'])} → {status} {method} "
              f"{info.get('fps', '')}fps {info.get('width', '')}x{info.get('height', '')} {err}", flush=True)
        log.append({"video_id": vid, "classes": "/".join(v["classes"]), "channel": v["channel"],
                    "status": status, "method": method, "error": err,
                    **{k: info.get(k, "") for k in ["fps", "width", "height", "n_frames", "duration_s", "readable"]},
                    "checked_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")})

    with open(LOG_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)

    ok = sum(1 for l in log if l["status"] in ("ok", "exists"))
    print(f"\n완료: {ok}/{len(log)}개 영상 확보 → {LOG_PATH}")


if __name__ == "__main__":
    main()
