
from pathlib import Path
import json
import pandas as pd
import numpy as np
import csv
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

HANDS_DIR = ROOT / "data" / "raw_hands"


def add_hands(pose_path, motion, hands_dir=HANDS_DIR):
    """[실험 1] Pose (T,33,3) 옆에 양손 world 좌표 (T,2*21*3) 를 붙여 (T,225).
    Pose 는 검출된 프레임만 저장돼 있으므로 같은 프레임 번호의 손을 가져와 맞춘다.
    손 미검출 프레임은 0."""
    data = np.load(pose_path, allow_pickle=True)["data"]
    frames = np.unique(data[:, 0].astype(int))             # pose 가 있는 프레임 번호 (오름차순 = groupby 순서)
    h = np.load(Path(hands_dir) / pose_path.parent.name / f"{pose_path.stem}.npz")
    hands = h["hands"][frames].reshape(len(frames), -1)    # (T,126)
    return np.concatenate([motion.reshape(len(motion), 99), hands], axis=1)


def create_sequences(motion, stride=STRIDE):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim == 3 and motion.shape[1:] == (33, 3):
        motion = motion.reshape(len(motion), 99)          # 원본과 동일 (T,99)
    elif motion.ndim != 2:                                 # [기말] (T,D) 피처도 허용 (예: Pose+Hands 225)
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, stride):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, -1))

    return sequences


# [기말 수정] 수행자(사람) 단위 분할
# 같은 사람이 train/val 양쪽에 있으면 모델이 동작이 아니라 사람(체형·습관)을 외워
# 검증 정확도가 부풀 수 있음 → 같은 수행자의 영상은 전부 한쪽에만 넣는다.
# 수행자 = clip_candidates.csv 의 채널. 단, SignWiki 는 출연자가 여러 명이라 영상을 보고 사람별로 나눔.
CLIP_CSV = ROOT / "data" / "clip_candidates.csv"
SIGNER_OVERRIDE = {
    "slow_02": "SignWiki_bookshelf", "again_11": "SignWiki_bookshelf",
    "again_03": "SignWiki_blinds",
    "dontknow_08": "SignWiki_green",
}
VAL_PER_CLASS = 2   # 클래스당 영상 10개 × VAL_RATIO 0.2


def load_signers():
    signers = {}
    with open(CLIP_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["use(O/X)"] == "O":
                signers[r["file"]] = SIGNER_OVERRIDE.get(
                    r["file"], r["channel(수행자)"].replace("(거울모드)", "").strip())
    return signers


def split_by_signer(paths_by_class, signers, rng):
    """수행자를 섞은 뒤 하나씩 val 에 넣되, 어떤 클래스도 val 영상이 VAL_PER_CLASS+1 을 넘지 않게.
    모든 클래스가 VAL_PER_CLASS 개를 채우면 멈춘다."""
    videos_of = defaultdict(list)          # signer -> [(class, path)]
    for cls, paths in paths_by_class.items():
        for p in paths:
            videos_of[signers[p.stem]].append((cls, p))
    order = sorted(videos_of)
    rng.shuffle(order)

    val_count = {cls: 0 for cls in paths_by_class}
    val_signers = set()
    for sg in order:
        add = defaultdict(int)
        for cls, _ in videos_of[sg]:
            add[cls] += 1
        if any(val_count[c] >= VAL_PER_CLASS for c in add):
            continue
        if any(val_count[c] + n > VAL_PER_CLASS + 1 for c, n in add.items()):
            continue
        val_signers.add(sg)
        for c, n in add.items():
            val_count[c] += n
        if all(v >= VAL_PER_CLASS for v in val_count.values()):
            break

    split = {}
    for cls, paths in paths_by_class.items():
        tr = [p for p in paths if signers[p.stem] not in val_signers]
        va = [p for p in paths if signers[p.stem] in val_signers]
        if not tr or not va:
            raise ValueError(f"{cls}: train/val 중 비어 있는 쪽이 있음")
        split[cls] = (tr, va)
    return split, sorted(val_signers)


def build_dataset(seed=SEED, output_dir=OUTPUT_DIR, val_signers=None, features="pose", train_stride=STRIDE):
    """train_stride: 학습 데이터만 이 간격으로 자름 (실험2: 5). 검증은 항상 STRIDE(15) → 평가 기준 동일
    features: "pose"(베이스라인, 99) 또는 "pose_hands"(실험1, 225)
    seed: 수행자 분할 순서. val_signers: 지정하면 그 수행자들을 val 로. output_dir: 저장 폴더 (반복 평가 p3_2 에서 fold 별로 바꿔 씀)"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    f_train, f_val = [], []      # [기말] 각 조각의 원본 클립 이름 (틀린 조각 분석용)

    paths_by_class = {
        d.name: sorted(list(d.glob("*.npz")) + list(d.glob("*.npy")))
        for d in class_dirs
    }
    signers = load_signers()
    if val_signers is None:
        split_map, val_signers = split_by_signer(paths_by_class, signers, rng)
    else:  # 반복 평가(p3_2)에서 val 수행자를 직접 지정
        val_signers = sorted(val_signers)
        split_map = {c: ([p for p in ps if signers[p.stem] not in val_signers],
                         [p for p in ps if signers[p.stem] in val_signers]) for c, ps in paths_by_class.items()}
    print("Val 수행자:", val_signers)
    split_info = {"val_signers": val_signers, "classes": {}}

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        train_paths, val_paths = split_map[class_dir.name]
        split_info["classes"][class_dir.name] = {
            "train": [p.stem for p in train_paths], "val": [p.stem for p in val_paths]}

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                if features == "pose_hands":
                    motion = add_hands(path, motion)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                sequences = create_sequences(motion, stride=train_stride if split == "train" else STRIDE)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                    f_train.extend([path.stem] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))
                    f_val.extend([path.stem] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "files_train.npy", np.array(f_train))
    np.save(output_dir / "files_val.npy", np.array(f_val))

    with open(output_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)

    return split_info


if __name__ == "__main__":
    build_dataset()
