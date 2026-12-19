# scripts/p4_0_split_sequences.py
# 이어서 찍은 테스트 영상(한 영상에 여러 단어)을 단어별 클립으로 자동 분할 → p4_predict.py 입력으로
#   입력: data/test_sequences/<사람>/<영상>.mov  +  같은 이름의 .txt (단어 순서, 한 줄에 하나)
#         폴더 이름에 mirror 가 있으면 좌우반전 (셀카가 반전 저장된 경우)
#   방법(사람 눈이 아니라 규칙으로 자름):
#     1) 30fps 변환(+반전) → Pose(p1 과 같은 함수) 로 프레임별 '손목 높이' = 두 손목 중 높은 쪽 y (골반 기준, m)
#     2) 대기 높이 = 하위 10% 값. 대기 높이 + 0.10 m 보다 높으면 '수어 중'
#     3) 0.27초 미만 끊김은 이어 붙이고 0.3초 미만 조각은 버림
#     4) 구간 수가 단어 수보다 많으면 간격이 가장 짧은 두 구간부터 합침 / 적으면 멈추고 알림
#     5) 각 구간 앞뒤로 0.5초 여유를 붙여 자름 (앞뒤 대기 자세는 p4 에서 학습 때와 같은 규칙으로 다시 정리)
#   출력: data/test_videos/<사람(mirror 뺀 이름)>/<단어>_<번호>.mp4 (이미 30fps·반전 완료)
#         data/test_sequences/split_log.csv, data/test_sequences/<사람>/<영상>_split.png
# 실행: python scripts/p4_0_split_sequences.py
import sys, csv, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p4_predict import ffmpeg_exe, FPS, EXTS

SEQ_DIR = ROOT / "data" / "test_sequences"
OUT_DIR = ROOT / "data" / "test_videos"
ACTIVE_TH = 0.10   # m
MERGE_GAP = 8      # 프레임 (0.27s)
MIN_RUN = 9        # 프레임 (0.3s)
PAD = 15           # 프레임 (0.5s)


def wrist_height(npz_path, T):
    raw = np.load(npz_path, allow_pickle=True)["data"]
    h = np.full(T, np.nan)
    for fr in np.unique(raw[:, 0].astype(int)):
        rows = raw[raw[:, 0] == fr]; y = {int(r[1]): float(r[3]) for r in rows}
        if fr < T: h[fr] = max(y[15], y[16])
    # 미검출 프레임은 앞뒤 값으로 채우고 5프레임 중앙값으로 부드럽게
    idx = np.arange(T); ok = ~np.isnan(h)
    h = np.interp(idx, idx[ok], h[ok])
    pad = np.pad(h, 2, mode="edge")
    return np.array([np.median(pad[i:i + 5]) for i in range(T)])


def segments(h, n_words):
    rest = np.percentile(h, 10)
    act = h > rest + ACTIVE_TH
    runs, s = [], None
    for i, a in enumerate(np.append(act, False)):
        if a and s is None: s = i
        if not a and s is not None: runs.append([s, i]); s = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < MERGE_GAP: merged[-1][1] = r[1]
        else: merged.append(r)
    runs = [r for r in merged if r[1] - r[0] >= MIN_RUN]
    while len(runs) > n_words:
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        i = int(np.argmin(gaps)); runs[i] = [runs[i][0], runs[i + 1][1]]; del runs[i + 1]
    return runs, rest


def main():
    from p1_create_raw_keypoints import extract_3d_keypoints
    import cv2
    log_path = SEQ_DIR / "split_log.csv"
    logs = list(csv.DictReader(open(log_path, encoding="utf-8-sig"))) if log_path.exists() else []
    done = {r["sequence"] for r in logs}
    for src in sorted(p for p in SEQ_DIR.glob("*/*") if p.suffix in EXTS):
        person = src.parent.name; mirror = "mirror" in person.lower()
        if f"{person}/{src.name}" in done:
            print(f"  (이미 분할함) {person}/{src.name}"); continue
        out_person = person.replace("_mirror", "").replace("mirror", "") or person
        words = [w.strip() for w in open(src.with_suffix(".txt"), encoding="utf-8").read().split() if w.strip()]
        work = SEQ_DIR / "_work" / person; work.mkdir(parents=True, exist_ok=True)
        conv = work / f"{src.stem}.mp4"
        if not conv.exists():
            vf = f"fps={FPS}" + (",hflip" if mirror else "")
            subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-an",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(conv)], check=True)
        T = int(cv2.VideoCapture(str(conv)).get(cv2.CAP_PROP_FRAME_COUNT))
        if not (work / f"{src.stem}.npz").exists():
            extract_3d_keypoints(str(conv), str(work), src.stem)
        h = wrist_height(work / f"{src.stem}.npz", T)
        runs, rest = segments(h, len(words))
        if len(runs) != len(words):
            print(f"  ! {person}/{src.name}: 수어 구간 {len(runs)}개를 찾았는데 단어는 {len(words)}개 → 건너뜀 (단어 사이에 손을 더 확실히 내려야 함)")
            continue
        (OUT_DIR / out_person).mkdir(parents=True, exist_ok=True)
        for k, ((a, b), w) in enumerate(zip(runs, words)):
            lo = max(0, a - PAD) if k == 0 else max(a - PAD, (runs[k - 1][1] + a) // 2)
            hi = min(T, b + PAD) if k == len(runs) - 1 else min(b + PAD, (b + runs[k + 1][0]) // 2)
            n = 1
            while list((OUT_DIR / out_person).glob(f"{w}_{n}.*")): n += 1
            dst = OUT_DIR / out_person / f"{w}_{n}.mp4"
            subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(conv),
                            "-vf", f"trim=start_frame={lo}:end_frame={hi},setpts=PTS-STARTPTS", "-an",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(dst)], check=True)
            logs.append({"sequence": f"{person}/{src.name}", "word": w, "clip": f"{out_person}/{dst.name}",
                         "sign_start_s": round(a / FPS, 2), "sign_end_s": round(b / FPS, 2),
                         "clip_start_s": round(lo / FPS, 2), "clip_end_s": round(hi / FPS, 2)})
            print(f"  {person}/{src.name} → {dst.name}: 수어 {a / FPS:.2f}~{b / FPS:.2f}s (자른 범위 {lo / FPS:.2f}~{hi / FPS:.2f}s)")
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t = np.arange(T) / FPS
        plt.figure(figsize=(9, 2.6)); plt.plot(t, h); plt.axhline(rest + ACTIVE_TH, ls="--", c="gray")
        for (a, b), w in zip(runs, words):
            plt.axvspan(a / FPS, b / FPS, alpha=.2); plt.text((a + b) / 2 / FPS, h.max(), w, ha="center", va="top", fontsize=8)
        plt.xlabel("time (s)"); plt.ylabel("wrist y (m)"); plt.title(f"{person}/{src.name}")
        plt.tight_layout(); plt.savefig(SEQ_DIR / person / f"{src.stem}_split.png"); plt.close("all")
    if logs:
        with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(logs[0].keys())); wr.writeheader(); wr.writerows(logs)
    print(f"\n분할 완료: 클립 {len(logs)}개 → {OUT_DIR}")


if __name__ == "__main__":
    main()
