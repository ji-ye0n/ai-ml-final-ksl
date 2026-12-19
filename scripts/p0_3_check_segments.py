# scripts/p0_3_check_segments.py
# [데이터 정제] 잘라 둔 클립의 앞뒤에 준비·마무리 동작(손 펴기, 손 올리기/내리기)이 섞였는지 점검
# 발견 계기: 실험1 실패 분석에서 goodwork_05 의 5조각 중 앞뒤 3조각이 '알다'로 틀림
#           → 클립 0~0.6s, 2.0~3.0s 는 손이 펴진 준비/마무리, 실제 수고하다(주먹)는 0.8~1.8s 뿐
# 방법: 프레임마다 (1) 손 펼침 = 손가락 끝-손목 평균 거리(두 손 중 큰 값)  (2) 손목 높이 = 두 손목 중 높은 쪽 y (pose world)
#       클립 가운데 50% 의 중앙값을 기준으로, 앞/뒤 끝에서부터 기준과 크게 다른 프레임이 연속되면 '경계 의심'
# 출력: data/segment_check.csv  (원본 영상 기준 제안 구간 포함), data/output/segment_check/<file>.png
import os, csv, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 30
OPEN_TH = 0.03     # 손 펼침 차이 (m)
HEIGHT_TH = 0.10   # 손목 높이 차이 (m)
MIN_LEN = 1.2      # 제안 구간 최소 길이 (s)

def features_from_arrays(hands, present, pose_data, T=None):
    """hands (T,2,21,3), present (T,2), pose_data = p1 npz 의 data (frame,landmark,x,y,z,vis)
    → openness (T,), height (T,)   [p4 테스트에서도 같은 규칙을 쓰려고 함수로 분리]"""
    T = len(hands) if T is None else T
    op = np.linalg.norm(hands[:, :, [8, 12, 16, 20]] - hands[:, :, [0]], axis=-1).mean(-1)
    op = np.where(present > 0, op, np.nan)
    openness = np.nanmax(np.where(np.isnan(op), -1, op), axis=1); openness[openness < 0] = np.nan
    height = np.full(T, np.nan)
    for fr in np.unique(pose_data[:, 0].astype(int)):
        rows = pose_data[pose_data[:, 0] == fr]
        y = {int(r[1]): r[3] for r in rows}
        if fr < T: height[fr] = max(y[15], y[16])
    return openness, height


def trim_frames(op, ht, fps=FPS):
    """앞/뒤 대기 자세 프레임 수 계산 → (keep_start_s, keep_end_s, trim_front_s, trim_back_s, flag)
    flag=0 이면 자르지 않음 (keep = 전체)"""
    T = len(op)
    mid = slice(T // 4, T - T // 4)
    ref_op, ref_ht = np.nanmedian(op[mid]), np.nanmedian(ht[mid])
    bad = (np.nan_to_num(np.abs(op - ref_op), nan=1) > OPEN_TH) | (np.nan_to_num(ref_ht - ht, nan=1) > HEIGHT_TH)
    f, b = edge_run(bad)
    f = min(f, T // 3); b = min(b, T // 3)
    keep0, keep1 = f / fps, (T - b) / fps
    if keep1 - keep0 < MIN_LEN:
        m = (keep0 + keep1) / 2; keep0, keep1 = max(0, m - MIN_LEN / 2), min(T / fps, m + MIN_LEN / 2)
    flag = (f / fps >= 0.3) or (b / fps >= 0.3)
    return keep0, keep1, f / fps, b / fps, flag, ref_op, ref_ht


def edge_run(bad):
    """앞에서/뒤에서 연속으로 bad 인 프레임 수 (중간에 1프레임 끊김은 허용)"""
    def run(b):
        n = 0; gap = 0
        for x in b:
            if x: n += 1 + gap; gap = 0
            elif gap == 0 and n > 0: gap = 1
            else: break
        return n
    return run(bad), run(bad[::-1])


def features(cls, name):
    """학습 클립용: 파일을 읽어 features_from_arrays 로"""
    d = np.load(os.path.join(ROOT, "data", "raw_hands", cls, name + ".npz"))
    raw = np.load(os.path.join(ROOT, "data", "raw_keypoints", cls, name + ".npz"), allow_pickle=True)["data"]
    return features_from_arrays(d["hands"], d["present"], raw)


def _features_old(cls, name):
    d = np.load(os.path.join(ROOT, "data", "raw_hands", cls, name + ".npz"))
    h, p = d["hands"], d["present"]
    op = np.linalg.norm(h[:, :, [8, 12, 16, 20]] - h[:, :, [0]], axis=-1).mean(-1)
    op = np.where(p > 0, op, np.nan)
    openness = np.nanmax(np.where(np.isnan(op), -1, op), axis=1); openness[openness < 0] = np.nan
    raw = np.load(os.path.join(ROOT, "data", "raw_keypoints", cls, name + ".npz"), allow_pickle=True)["data"]
    T = len(h); height = np.full(T, np.nan)
    for fr in np.unique(raw[:, 0].astype(int)):
        rows = raw[raw[:, 0] == fr]
        y = {int(r[1]): r[3] for r in rows}
        if fr < T: height[fr] = max(y[15], y[16])
    return openness, height


def main():
    clips = {r["file"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "clip_candidates.csv"), encoding="utf-8-sig")) if r["use(O/X)"] == "O"}
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "raw_hands", "*", "*.npz"))):
        cls = os.path.basename(os.path.dirname(path)); name = os.path.basename(path)[:-4]
        if name not in clips: continue
        op, ht = features(cls, name); T = len(op)
        mid = slice(T // 4, T - T // 4)
        ref_op, ref_ht = np.nanmedian(op[mid]), np.nanmedian(ht[mid])
        bad = (np.nan_to_num(np.abs(op - ref_op), nan=1) > OPEN_TH) | (np.nan_to_num(ref_ht - ht, nan=1) > HEIGHT_TH)
        f, b = edge_run(bad)
        f = min(f, T // 3); b = min(b, T // 3)   # 한쪽에서 최대 1/3 까지만 자름
        s0 = float(clips[name]["start_s"]); keep0, keep1 = f / FPS, (T - b) / FPS
        if keep1 - keep0 < MIN_LEN:              # 너무 짧아지면 가운데 기준으로 1.2s 확보
            m = (keep0 + keep1) / 2; keep0, keep1 = max(0, m - MIN_LEN / 2), min(T / FPS, m + MIN_LEN / 2)
        flag = (f / FPS >= 0.3) or (b / FPS >= 0.3)
        rows.append({"file": name, "class": cls, "clip_len_s": round(T / FPS, 2),
                     "cur_start": s0, "cur_end": float(clips[name]["end_s"]),
                     "trim_front_s": round(f / FPS, 2), "trim_back_s": round(b / FPS, 2),
                     "prop_start": round(s0 + keep0, 2), "prop_end": round(s0 + keep1, 2), "flag": int(flag)})
        if flag:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            t = np.arange(T) / FPS
            fig, ax = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True)
            ax[0].plot(t, op); ax[0].axhline(ref_op, ls="--", c="gray"); ax[0].set_ylabel("hand open (m)")
            ax[1].plot(t, ht); ax[1].axhline(ref_ht, ls="--", c="gray"); ax[1].set_ylabel("wrist y (m)")
            for a in ax:
                a.axvspan(0, keep0, color="red", alpha=.15); a.axvspan(keep1, T / FPS, color="red", alpha=.15)
            ax[1].set_xlabel("clip time (s)  red = suggested trim"); fig.suptitle(f"{name} ({cls})")
            fig.tight_layout(); fig.savefig(os.path.join(ROOT, "data", "output", "segment_check", f"{name}.png")); plt.close(fig)

    with open(os.path.join(ROOT, "data", "segment_check.csv"), "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    fl = [r for r in rows if r["flag"]]
    print(f"점검 {len(rows)}개, 경계 의심 {len(fl)}개")
    for r in fl:
        print(f"{r['file']:13s} 현재 {r['cur_start']:.2f}-{r['cur_end']:.2f}  앞 -{r['trim_front_s']:.2f}s 뒤 -{r['trim_back_s']:.2f}s → 제안 {r['prop_start']:.2f}-{r['prop_end']:.2f}")


if __name__ == "__main__":
    main()
