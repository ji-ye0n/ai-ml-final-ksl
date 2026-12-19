
from pathlib import Path

import json
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# [실험4] GRU: 30프레임을 순서대로 읽어 마지막 은닉 상태로 분류 (MLP는 30프레임을 한 줄로 펴서 순서 정보가 없음)
#         입력·데이터·학습 설정(batch 16, 30 epoch, Adam 1e-3, stride 5, 클래스 가중치)은 실험3과 동일, 모델만 교체
class ActionGRU(nn.Module):
    def __init__(self, input_dim=225, num_classes=5, hidden=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        _, h = self.gru(x)          # h: (1, B, hidden) = 30번째 프레임까지 읽은 뒤의 상태
        return self.fc(h[-1])


def main(data_dir=DATA_DIR, result_dir=RESULT_DIR, model_path=MODEL_DIR / "best_mlp.pth", class_weight=False, model_type="mlp"):
    """반복 평가(p3_2)에서 fold 별 폴더를 넘겨 씀. 기본값은 원래 경로 그대로."""
    data_dir, result_dir, model_path = Path(data_dir), Path(result_dir), Path(model_path)
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    # [기말 수정] 클래스 수를 labels.json 에서 읽음 (5클래스)
    with open(data_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, v in sorted(labels.items(), key=lambda kv: kv[1])]
    # 입력 크기를 데이터에서 읽음 (베이스라인 30*99 그대로, Hands 실험은 30*225)
    if model_type == "gru":
        model = ActionGRU(input_dim=X_train.shape[2], num_classes=len(labels)).to(device)
    else:
        model = ActionMLP(input_size=X_train.shape[1] * X_train.shape[2], num_classes=len(labels)).to(device)
    print("Model:", model_type, "| params:", sum(p.numel() for p in model.parameters()))
    print("Classes:", class_names, "| train", X_train.shape, "| val", X_val.shape)
    history = []

    # [실험3] class_weight=True 면 학습 조각 수에 반비례하는 가중치 (sklearn 'balanced' 와 같은 식: N / (K * n_c))
    #         조각은 버리지 않고, 적은 클래스를 틀렸을 때 손실을 더 크게. 평가(검증)는 가중치 없이 동일
    weights = None
    if class_weight:
        counts = np.bincount(y_train, minlength=len(labels))
        weights = torch.tensor(len(y_train) / (len(labels) * counts), dtype=torch.float32).to(device)
        print("Class weights:", {n: round(float(w), 3) for n, w in zip(class_names, weights)})
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc])

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                model_path
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")

    # [기말 추가] 학습 기록 + best 모델의 검증 혼동 행렬 저장 (보고서 템플릿 코드 사용)
    with open(result_dir / "train_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(history)

    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(X_val, dtype=torch.float32).to(device)), 1).cpu().numpy()
    y_pred = prob.argmax(1)
    files_val = np.load(data_dir / "files_val.npy") if (data_dir / "files_val.npy").exists() else np.array([""] * len(y_val))
    with open(result_dir / "val_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["window", "file", "true", "pred", "correct", "confidence"])
        for i in range(len(y_val)):
            w.writerow([i, files_val[i], class_names[y_val[i]], class_names[y_pred[i]],
                        int(y_val[i] == y_pred[i]), round(float(prob[i].max()), 3)])
    cm = confusion_matrix(y_val, y_pred, labels=list(range(len(class_names))))
    np.savetxt(result_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(class_names))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot()
    plt.savefig(result_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close("all")
    print("Confusion matrix (rows=true, cols=pred):", class_names)
    print(cm)

    return {"best_val_acc": best_val_acc, "best_epoch": best_epoch,
            "last_val_acc": history[-1][4], "last_train_acc": history[-1][2],
            "n_train": len(y_train), "n_val": len(y_val),
            "cm": cm, "class_names": class_names}


if __name__ == "__main__":
    main()
