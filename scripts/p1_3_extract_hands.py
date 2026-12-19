# scripts/p1_3_extract_hands.py
# [실험 1: Hands 추가] 손 키포인트만 따로 추출 (Pose 는 p1 결과를 그대로 재사용 → 바꾼 것이 '손 정보 추가' 하나뿐이게)
#   입력: data/raw_videos/<class>/*.mp4  (p1 과 같은 클립)
#   출력: data/raw_hands/<class>/<file>.npz
#         frames  (T,)        프레임 번호 (p1 의 frame 열과 맞춰서 합칠 때 사용)
#         hands   (T,2,21,3)  손 world 좌표 (손 중심 기준, m 단위) → 손 '모양' 정보
#         present (T,2)       손 검출 여부 (미검출은 0 으로 채움)
#   슬롯: 0 = MediaPipe 'Right' 라벨, 1 = 'Left' 라벨 (라벨 기준을 모든 영상에 똑같이 적용)
# 테스트 영상: python scripts/p1_3_extract_hands.py test  (data/test_videos → data/test_hands)
import os, sys, csv, glob
import cv2
import numpy as np
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"

hands_model = mp.solutions.hands.Hands(
    static_image_mode=False, max_num_hands=2, model_complexity=1,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)
SLOT = {"Right": 0, "Left": 1}


def extract(video_path):
    cap = cv2.VideoCapture(video_path)
    hands, present = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = hands_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        h = np.zeros((2, 21, 3), np.float32)
        p = np.zeros(2, np.float32)
        if res.multi_hand_world_landmarks:
            for lms, hd in zip(res.multi_hand_world_landmarks, res.multi_handedness):
                s = SLOT[hd.classification[0].label]
                if p[s]:            # 같은 라벨이 두 번 나오면 점수 높은 첫 번째만
                    continue
                h[s] = [[lm.x, -lm.y, lm.z] for lm in lms.landmark]   # y 뒤집기: p1 과 같은 방향
                p[s] = 1
        hands.append(h); present.append(p)
    cap.release()
    return np.arange(len(hands)), np.array(hands), np.array(present)


def main():
    if TEST:
        jobs = [(v, os.path.join(ROOT, "data", "test_hands")) for v in
                sorted(glob.glob(os.path.join(ROOT, "data", "test_videos", "*.mp4")))]
    else:
        jobs = [(v, os.path.join(ROOT, "data", "raw_hands", os.path.basename(os.path.dirname(v))))
                for v in sorted(glob.glob(os.path.join(ROOT, "data", "raw_videos", "*", "*.mp4")))
                if not os.path.basename(os.path.dirname(v)).startswith("_")]
    log = []
    for i, (v, out_dir) in enumerate(jobs, 1):
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(v))[0]
        frames, hands, present = extract(v)
        np.savez(os.path.join(out_dir, f"{name}.npz"), frames=frames, hands=hands, present=present)
        r = present.mean(0)
        any_hand = (present.sum(1) > 0).mean()
        print(f"[{i}/{len(jobs)}] {name}: 손 하나 이상 {any_hand:.0%} | Right라벨 {r[0]:.0%} Left라벨 {r[1]:.0%}", flush=True)
        log.append({"file": name, "class": os.path.basename(out_dir), "frames": len(frames),
                    "any_hand_rate": round(any_hand, 3), "slot0_right_rate": round(r[0], 3),
                    "slot1_left_rate": round(r[1], 3)})
    path = os.path.join(ROOT, "data", "p1_3_hands_log_test.csv" if TEST else "p1_3_hands_log.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader(); w.writerows(log)
    print(f"\n완료: {len(log)}개 → {path}")


if __name__ == "__main__":
    main()
