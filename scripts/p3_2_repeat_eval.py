# scripts/p3_2_repeat_eval.py
# [평가 방법] 검증 수행자를 바꿔 가며 K번 학습·평가 → 평균 ± 표준편차
# 이유: 검증이 31조각(1조각=3.2%)뿐이라 단일 분할 점수는 어떤 사람이 검증에 들어가느냐에 크게 흔들림
#       (베이스라인 단일 분할: epoch 별 val acc 0.58~0.77)
# 방법: 수행자 단위 K-fold (모든 수행자가 정확히 한 번 val). 클래스별 val 영상 수가 fold 마다 비슷하게 배정
#       모델 초기화 seed(42)·하이퍼파라미터는 p3 그대로
# 실행: python scripts/p3_2_repeat_eval.py          (기본 K=5, 결과 태그 baseline)
#       python scripts/p3_2_repeat_eval.py 5 exp1_hands pose_hands   (실험 1)
import sys, csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import build_dataset

K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
TAG = sys.argv[2] if len(sys.argv) > 2 else "baseline"
FEATURES = sys.argv[3] if len(sys.argv) > 3 else "pose"      # pose | pose_hands
TRAIN_STRIDE = int(sys.argv[4]) if len(sys.argv) > 4 else 15  # 실험2: 5 (학습만)
CLASS_WEIGHT = len(sys.argv) > 5 and sys.argv[5] == "cw"         # 실험3: 클래스 가중치
MODEL = sys.argv[6] if len(sys.argv) > 6 else "mlp"              # 실험4: gru
OUT = ROOT / "results" / f"repeat_{TAG}"
DATA = ROOT / "data" / "dataset_repeat" / TAG


def make_folds(k):
    """수행자 단위 K-fold: 모든 수행자가 정확히 한 번 val 에 들어가고,
    fold 마다 클래스별 val 영상 수가 비슷하도록 (영상 많은 수행자부터) 가장 덜 찬 fold 에 배정."""
    from collections import defaultdict
    from p2_create_dataset import load_signers
    signers = load_signers()
    vids = defaultdict(lambda: defaultdict(int))        # signer -> class -> 영상 수
    for f, sg in signers.items():
        vids[sg][f.rsplit("_", 1)[0]] += 1
    folds = [defaultdict(int) for _ in range(k)]         # fold -> class -> 영상 수
    members = [[] for _ in range(k)]
    for sg in sorted(vids, key=lambda g: (-sum(vids[g].values()), g)):
        cost = [max(folds[i][c] + n for c, n in vids[sg].items()) * 100 + sum(folds[i].values()) for i in range(k)]
        i = int(np.argmin(cost))
        members[i].append(sg)
        for c, n in vids[sg].items():
            folds[i][c] += n
    return members


def pick_splits(k):
    out = []
    for i, vs in enumerate(make_folds(k)):
        info = build_dataset(output_dir=DATA / f"fold{i + 1}", val_signers=vs, features=FEATURES, train_stride=TRAIN_STRIDE)
        out.append((i + 1, info))
    return out


def main():
    from p3_train_mlp import main as train
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cm_sum, names = [], None, None
    for i, (seed, info) in enumerate(pick_splits(K), 1):
        print(f"\n===== [{i}/{K}] fold={seed} val 수행자: {info['val_signers']} =====", flush=True)
        r = train(data_dir=DATA / f"fold{seed}", result_dir=OUT / f"fold{seed}",
                  model_path=OUT / f"fold{seed}" / "best_mlp.pth", class_weight=CLASS_WEIGHT, model_type=MODEL)
        names = r["class_names"]
        cm_sum = r["cm"] if cm_sum is None else cm_sum + r["cm"]
        rows.append({"run": i, "fold": seed, "val_signers": " / ".join(info["val_signers"]),
                     "n_train": r["n_train"], "n_val": r["n_val"],
                     "best_val_acc": round(r["best_val_acc"], 4), "best_epoch": r["best_epoch"],
                     "last_val_acc": round(r["last_val_acc"], 4)})

    # 모든 fold 의 조각별 예측을 합쳐 영상별 정확도 정리 (실패 분석용)
    allp = []
    for r in rows:
        with open(OUT / f"fold{r['fold']}" / "val_predictions.csv", encoding="utf-8-sig") as f:
            for x in csv.DictReader(f):
                x["fold"] = r["fold"]; allp.append(x)
    with open(OUT / "val_predictions_all.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(allp[0].keys())); w.writeheader(); w.writerows(allp)
    from p2_create_dataset import load_signers
    sg = load_signers(); per = {}
    for x in allp:
        d = per.setdefault(x["file"], {"file": x["file"], "fold": x["fold"], "signer": sg.get(x["file"], ""),
                                       "true": x["true"], "n": 0, "correct": 0, "wrong_as": []})
        d["n"] += 1; d["correct"] += int(x["correct"])
        if x["correct"] == "0": d["wrong_as"].append(x["pred"])
    with open(OUT / "per_video.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["file", "fold", "signer", "true", "n_windows", "n_correct", "acc", "wrong_as"])
        for d in sorted(per.values(), key=lambda d: (d["correct"] / d["n"], d["file"])):
            w.writerow([d["file"], d["fold"], d["signer"], d["true"], d["n"], d["correct"],
                        round(d["correct"] / d["n"], 3), " ".join(d["wrong_as"])])

    one = [d for d in per.values() if d["n"] == 1]; many = [d for d in per.values() if d["n"] > 1]
    acc_by_len = {"1window_clips": [sum(d["correct"] for d in one), sum(d["n"] for d in one)],
                  "multiwindow_clips": [sum(d["correct"] for d in many), sum(d["n"] for d in many)]}

    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    best = np.array([r["best_val_acc"] for r in rows]); last = np.array([r["last_val_acc"] for r in rows])
    recall = cm_sum.diagonal() / cm_sum.sum(1)
    summ = {"K": K, "tag": TAG, "features": FEATURES, "train_stride": TRAIN_STRIDE, "class_weight": CLASS_WEIGHT, "model": MODEL, "input_shape": [int(x) for x in np.load(DATA / "fold1" / "X_train.npy").shape[1:]], "best_val_acc_mean": round(best.mean(), 4), "best_val_acc_std": round(best.std(ddof=1), 4),
            "last_val_acc_mean": round(last.mean(), 4), "last_val_acc_std": round(last.std(ddof=1), 4),
            "val_windows_correct_by_clip_length": acc_by_len,
            "per_class_recall_summed_cm": {n: round(float(v), 4) for n, v in zip(names, recall)}}
    json.dump(summ, open(OUT / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    np.savetxt(OUT / "confusion_matrix_sum.csv", cm_sum, fmt="%d", delimiter=",", header=",".join(names))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(cm_sum, display_labels=names).plot()
    plt.title(f"{TAG}: sum of {K} validation splits")
    plt.savefig(OUT / "confusion_matrix_sum.png", bbox_inches="tight"); plt.close("all")

    print("\n================ 요약 ================")
    for r in rows:
        print(f"run{r['run']} fold{r['fold']}: best {r['best_val_acc']:.3f} (ep{r['best_epoch']}) | last {r['last_val_acc']:.3f} | val {r['n_val']}조각")
    print(f"best_val_acc  평균 {best.mean():.3f} ± {best.std(ddof=1):.3f}")
    print(f"last_val_acc  평균 {last.mean():.3f} ± {last.std(ddof=1):.3f}")
    print("클래스별 재현율(5번 합친 혼동 행렬):", summ["per_class_recall_summed_cm"])
    print("조각 1개 클립 / 여러 개 클립 맞힌 조각:", acc_by_len)
    print("합친 혼동 행렬 (행=정답, 열=예측):", names); print(cm_sum)
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
