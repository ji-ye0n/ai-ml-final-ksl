# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
try:
    from pytubefix import YouTube  # 원본 다운로드 함수용 (기말에선 p0_download_videos.py 사용)
except ImportError:
    YouTube = None
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    """
    [기말 수정] 유튜브 URL 대신 잘라 둔 클립 폴더를 읽음
      입력: data/raw_videos/<class>/*.mp4   (p0_2_cut_clips.py 결과, 30fps)
      출력: data/raw_keypoints/<class>/<file>.npz  (제공 코드 원본과 같은 형식)
    테스트 영상: python scripts/p1_create_raw_keypoints.py test
      입력: data/test_videos/*.mp4 → 출력: data/test_keypoints/*.npz
    Pose 미검출 프레임은 원본처럼 저장하지 않고, 검출률을 data/p1_detect_log.csv 에 기록
    """
    import csv, glob
    test_mode = len(sys.argv) > 1 and sys.argv[1] == "test"
    if test_mode:
        jobs = [(p, RAW_TEST_DIR) for p in sorted(glob.glob(os.path.join(ROOT, "data", "test_videos", "*.mp4")))]
    else:
        jobs = []
        for cls in sorted(os.listdir(RAW_VIDEO_DIR)):
            cdir = os.path.join(RAW_VIDEO_DIR, cls)
            if cls.startswith("_") or not os.path.isdir(cdir):
                continue
            for p in sorted(glob.glob(os.path.join(cdir, "*.mp4"))):
                jobs.append((p, os.path.join(RAW_KEYPOINT_DIR, cls)))

    log = []
    for i, (video_path, out_dir) in enumerate(jobs, 1):
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(video_path))[0]
        total = int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_COUNT))
        extract_3d_keypoints(video_path, out_dir, name)
        data = np.load(os.path.join(out_dir, f"{name}.npz"), allow_pickle=True)["data"]
        detected = len(np.unique(data[:, 0])) if len(data) else 0
        rate = detected / total if total else 0
        print(f"[{i}/{len(jobs)}] {name}: {detected}/{total} 프레임 검출 ({rate:.0%})", flush=True)
        log.append({"file": name, "class": os.path.basename(out_dir), "total_frames": total,
                    "detected_frames": detected, "detect_rate": round(rate, 3)})

    log_path = os.path.join(ROOT, "data", "p1_detect_log_test.csv" if test_mode else "p1_detect_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader(); w.writerows(log)
    print(f"\n완료: {len(log)}개 → {log_path}")

if __name__ == "__main__":
    main()
