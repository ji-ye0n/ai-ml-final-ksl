# scripts/p4_predict.py  [기말: 제공된 p4 를 테스트 평가용으로 다시 작성, 원본은 data/output/original_scripts/p4_predict.py]
# 직접 촬영한 테스트 클립을 학습과 같은 전처리로 처리하고 최종 모델로 예측 (규칙: results/test_protocol.md)
#   입력: data/test_videos/<사람>/<클래스>_<번호>.mp4|mov   (셀카가 좌우반전 저장됐으면 폴더 이름에 mirror: 예 jiyeon_mirror)   (클래스: slow/again/goodwork/know/dontknow 또는 천천히/다시/수고하다/알다/모르다)
#   1) 30fps H.264 변환           → data/test_clips/<사람>/<이름>.mp4
#   2) Pose (p1 과 같은 함수)       → data/test_keypoints/<사람>/<이름>.npz
#      Hands (p1_3 과 같은 함수)    → data/test_hands/<사람>/<이름>.npz
#   3) 앞뒤 대기 자세 제거 (p0_3 과 같은 규칙)
#   4) 30프레임 창, stride 15 → 조각별 예측 → 영상 단위 다수결 (동점이면 확신도 합)
#   출력: results/test/predictions_windows.csv, predictions_videos.csv, summary.json, confusion_matrix_*.png
# 실행: python scripts/p4_predict.py
import os, sys, json, csv, glob, subprocess, shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
IN_DIR = ROOT / "data" / "test_videos"
CLIP_DIR = ROOT / "data" / "test_clips"
KP_DIR = ROOT / "data" / "test_keypoints"
HD_DIR = ROOT / "data" / "test_hands"
OUT = ROOT / "results" / "test"
MODEL = ROOT / "checkpoints" / "final_mlp.pth"
CONFIG = ROOT / "checkpoints" / "final_config.json"
SEQ, STRIDE, FPS = 30, 15, 30
KO = {"천천히": "slow", "다시": "again", "수고하다": "goodwork", "알다": "know", "모르다": "dontknow"}
EXTS = (".mp4", ".mov", ".m4v", ".MP4", ".MOV", ".M4V")


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


def label_of(path):
    head = Path(path).stem.split("_")[0]
    return KO.get(head, head)


def to_30fps(src, dst, mirror=False):
    """mirror=True: 좌우반전 저장된 셀카 영상 → 반전해서 실제 방향으로 (학습 때 거울모드 영상과 같은 처리)"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        vf = f"fps={FPS}" + (",hflip" if mirror else "")
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-vf", vf,
                        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(dst)],
                       check=True)


def extract(clip, person, name):
    """Pose·Hands 를 학습 때와 같은 함수로 추출 (이미 있으면 재사용)"""
    kp = KP_DIR / person / f"{name}.npz"; hd = HD_DIR / person / f"{name}.npz"
    if not kp.exists():
        from p1_create_raw_keypoints import extract_3d_keypoints
        kp.parent.mkdir(parents=True, exist_ok=True)
        extract_3d_keypoints(str(clip), str(kp.parent), name)
    if not hd.exists():
        from p1_3_extract_hands import extract as hands_extract
        hd.parent.mkdir(parents=True, exist_ok=True)
        fr, h, p = hands_extract(str(clip))
        np.savez(hd, frames=fr, hands=h, present=p)
    return kp, hd


def build_motion(kp, hd):
    """(T,225) + 사용한 프레임 번호 + 정리 정보"""
    from p0_3_check_segments import features_from_arrays, trim_frames
    raw = np.load(kp, allow_pickle=True)["data"]
    h = np.load(hd); hands, present = h["hands"], h["present"]
    T = len(hands)
    op, ht = features_from_arrays(hands, present, raw, T)
    k0, k1, tf, tb, flag, _, _ = trim_frames(op, ht)
    lo, hi = (int(round(k0 * FPS)), int(round(k1 * FPS))) if flag else (0, T)
    pose_frames = np.unique(raw[:, 0].astype(int))
    frames = [f for f in pose_frames if lo <= f < hi]
    if len(frames) < 1:
        frames = list(pose_frames)
    feats = []
    for f in frames:
        rows = raw[raw[:, 0] == f]
        rows = rows[np.argsort(rows[:, 1])]
        feats.append(np.concatenate([rows[:, 2:5].astype(np.float32).reshape(99), hands[f].reshape(126)]))
    motion = np.array(feats, np.float32)
    info = {"total_frames": T, "pose_frames": int(len(pose_frames)), "trimmed": int(flag),
            "keep_start_s": round(lo / FPS, 2), "keep_end_s": round(hi / FPS, 2), "used_frames": len(frames)}
    if len(motion) < SEQ:                       # 30프레임 미만이면 마지막 프레임 반복
        info["padded"] = SEQ - len(motion)
        motion = np.concatenate([motion, np.repeat(motion[-1:], SEQ - len(motion), 0)])
        frames = list(frames) + [frames[-1]] * info["padded"]
    return motion, frames, info


def windows(motion):
    return [(s, motion[s:s + SEQ]) for s in range(0, len(motion) - SEQ + 1, STRIDE)]


def vote(preds, confs):
    c = Counter(preds); top = max(c.values()); cand = [k for k, v in c.items() if v == top]
    if len(cand) == 1:
        return cand[0]
    s = {k: sum(cf for p, cf in zip(preds, confs) if p == k) for k in cand}
    return max(s, key=s.get)


def main():
    import torch
    from p3_train_mlp import ActionMLP
    cfg = json.load(open(CONFIG, encoding="utf-8"))
    names = [k for k, v in sorted(cfg["labels"].items(), key=lambda kv: kv[1])]
    model = ActionMLP(input_size=cfg["seq_length"] * cfg["input_dim"], num_classes=len(names))
    model.load_state_dict(torch.load(MODEL, map_location="cpu")); model.eval()

    vids = sorted(p for p in IN_DIR.glob("*/*") if p.suffix in EXTS)
    if not vids:
        raise SystemExit(f"테스트 영상이 없음: {IN_DIR}/<사람>/<클래스>_<번호>.mp4")
    OUT.mkdir(parents=True, exist_ok=True)
    wrows, vrows = [], []
    for i, src in enumerate(vids, 1):
        person, name, true = src.parent.name, src.stem, label_of(src)
        if true not in names:
            print(f"  ! 건너뜀 (파일 이름의 클래스를 모름): {src.name}"); continue
        clip = CLIP_DIR / person / f"{name}.mp4"
        to_30fps(src, clip, mirror="mirror" in person.lower())   # 폴더 이름에 mirror 가 있으면 좌우반전
        kp, hd = extract(clip, person, name)
        motion, frames, info = build_motion(kp, hd)
        ws = windows(motion)
        with torch.no_grad():
            prob = torch.softmax(model(torch.tensor(np.stack([w for _, w in ws]))), 1).numpy()
        preds = [names[k] for k in prob.argmax(1)]; confs = prob.max(1).tolist()
        final = vote(preds, confs)
        for (s, _), p, cf, pr in zip(ws, preds, confs, prob):
            wrows.append({"person": person, "video": name, "true": true, "window_start_frame": int(frames[s]),
                          "window_end_frame": int(frames[s + SEQ - 1]), "pred": p, "confidence": round(cf, 3),
                          **{f"p_{n}": round(float(x), 3) for n, x in zip(names, pr)}})
        vrows.append({"person": person, "video": name, "true": true, "pred": final, "correct": int(final == true),
                      "n_windows": len(ws), "window_preds": " ".join(preds),
                      "mean_conf_of_pred": round(float(np.mean([c for p, c in zip(preds, confs) if p == final])), 3), **info})
        print(f"[{i}/{len(vids)}] {person}/{name}: 정답 {true} → 예측 {final} {'O' if final == true else 'X'} "
              f"(조각 {len(ws)}: {' '.join(preds)})", flush=True)

    for fn, rows in [("predictions_windows.csv", wrows), ("predictions_videos.csv", vrows)]:
        with open(OUT / fn, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list({k: 0 for r in rows for k in r}.keys())); w.writeheader(); w.writerows(rows)

    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    summary = {"rules": "results/test_protocol.md", "model": str(MODEL.relative_to(ROOT)), "persons": {}}
    groups = defaultdict(list)
    for r in vrows:
        groups[r["person"]].append(r); groups["ALL"].append(r)
    for g, rows in groups.items():
        yt = [names.index(r["true"]) for r in rows]; yp = [names.index(r["pred"]) for r in rows]
        cm = confusion_matrix(yt, yp, labels=list(range(len(names))))
        wr = [x for x in wrows if g == "ALL" or x["person"] == g]
        summary["persons"][g] = {"videos": len(rows), "video_correct": int(sum(r["correct"] for r in rows)),
                                 "video_acc": round(float(np.mean([r["correct"] for r in rows])), 4),
                                 "windows": len(wr), "window_correct": int(sum(x["pred"] == x["true"] for x in wr)),
                                 "confusion_matrix": cm.tolist()}
        ConfusionMatrixDisplay(cm, display_labels=names).plot()
        plt.title(f"test ({g}): video-level"); plt.savefig(OUT / f"confusion_matrix_{g}.png", bbox_inches="tight"); plt.close("all")
    summary["class_order"] = names
    json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n================ 테스트 결과 ================")
    for g, s in summary["persons"].items():
        print(f"{g}: 영상 {s['video_correct']}/{s['videos']} ({s['video_acc']:.3f}) | 조각 {s['window_correct']}/{s['windows']}")
    print("→", OUT)


if __name__ == "__main__":
    main()
