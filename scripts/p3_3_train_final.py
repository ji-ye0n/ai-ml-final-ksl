# scripts/p3_3_train_final.py
# 최종 모델: 실험 3 설정으로 50클립 전부 학습 (검증 분리 없음) → checkpoints/final_mlp.pth
#   입력 Pose+Hands(225), 30프레임 창, 학습 stride 5, 클래스 가중치, MLP·하이퍼파라미터는 p3 와 동일
#   검증이 없으므로 30 epoch 고정 후 마지막 가중치 저장 (근거: results/test_protocol.md)
# 실행: python scripts/p3_3_train_final.py
import sys, json, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import load_raw_keypoints, add_hands, create_sequences, INPUT_DIR
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE

TRAIN_STRIDE = 5
OUT_MODEL = ROOT / "checkpoints" / "final_mlp.pth"
OUT_INFO = ROOT / "checkpoints" / "final_config.json"


def main():
    torch.manual_seed(42)
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    X, y, files = [], [], []
    for d in class_dirs:
        for path in sorted(d.glob("*.npz")):
            motion = add_hands(path, load_raw_keypoints(path))
            seqs = create_sequences(motion, stride=TRAIN_STRIDE)
            X.extend(seqs); y.extend([labels[d.name]] * len(seqs)); files.append(path.stem)
    X = np.asarray(X, np.float32); y = np.asarray(y, np.int64)
    names = [k for k, v in sorted(labels.items(), key=lambda kv: kv[1])]
    counts = np.bincount(y, minlength=len(names))
    print("클립", len(files), "| 조각", X.shape, "| 클래스별 조각", dict(zip(names, counts.tolist())))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=BATCH_SIZE, shuffle=True)
    model = ActionMLP(input_size=X.shape[1] * X.shape[2], num_classes=len(names)).to(device)
    weights = torch.tensor(len(y) / (len(names) * counts), dtype=torch.float32).to(device)
    print("Class weights:", {n: round(float(w), 3) for n, w in zip(names, weights)})
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    log = []
    for epoch in range(EPOCHS):
        model.train(); tl = 0.0; tc = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(); out = model(xb); loss = criterion(out, yb)
            loss.backward(); optimizer.step()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item()
        log.append([epoch + 1, tl / len(y), tc / len(y)])
        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss: {tl / len(y):.4f} | Train Acc: {tc / len(y):.3f}")

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT_MODEL)
    json.dump({"labels": labels, "features": "pose_hands", "input_dim": int(X.shape[2]), "seq_length": int(X.shape[1]),
               "train_stride": TRAIN_STRIDE, "class_weight": True, "epochs": EPOCHS, "n_clips": len(files),
               "n_windows": int(len(y)), "train_files": files},
              open(OUT_INFO, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "final_train_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "train_loss", "train_acc"]); w.writerows(log)
    print("저장:", OUT_MODEL, OUT_INFO)


if __name__ == "__main__":
    main()
