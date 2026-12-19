# 한국수어 단어 5개 인식 (MediaPipe 키포인트 + MLP)

AI & Machine Learning (2026-2) 기말 프로젝트 · 권지연 (20242179)

화상수업에서 쓰는 한국수어 단어 5개를 MediaPipe Pose + Hands 3D 키포인트로 분류한다.

| 라벨 | 영문 (파일 이름) |
|---|---|
| 천천히 | slow |
| 다시 | again |
| 수고하다 | goodwork |
| 알다 | know |
| 모르다 | dontknow |

## 1. 설치

- Python: **3.9** (3.9.25, conda 환경 `ai_ml`에서 실행 확인)
- ffmpeg: `imageio-ffmpeg` 패키지에 들어 있는 것을 사용하므로 따로 설치하지 않아도 된다
- 영상 내려받기(p0_download_videos)만 `tools/`에 yt-dlp와 deno 실행 파일이 필요하다 (레포에는 없음, 키포인트가 있으므로 재현에는 필요 없음)

```bash
conda create -n ai_ml python=3.9
conda activate ai_ml
pip install -r requirements.txt
```

## 2. 레포 구성

```
scripts/                  p0 ~ p4 전체 코드
data/raw_keypoints/       Pose 키포인트 npz (50클립, 앞뒤 대기 자세 제거 후 = v2)
data/raw_hands/           Hands 키포인트 npz (50클립, v2)
data/keypoints_v1/        대기 자세 제거 전(v1) 키포인트 (베이스라인 v1 결과 재현용)
data/clip_candidates.csv  학습 영상 출처(채널·URL)·구간·라벨 (use=O 인 50개 사용)
data/dataset/             단일 분할 데이터셋 예시 (X/y .npy, labels.json = 라벨 번호, split.json = 학습·검증 영상)
data/test_keypoints/      테스트 영상 Pose 키포인트
data/test_hands/          테스트 영상 Hands 키포인트
checkpoints/              final_mlp.pth (최종 모델), final_config.json
results/                  실험별 결과 (summary.json, 혼동 행렬), test/ (테스트 결과), test_protocol.md
```

원본 영상, 테스트 영상, 데모 영상은 올리지 않았다 (키포인트만 포함).

## 3. 재실행 순서

레포에 키포인트가 들어 있으므로 **p2부터 바로 실행**된다. p3_2는 안에서 p2(데이터셋 만들기)를 먼저 실행한다.

수업 흐름의 `p1_2_post_processing`(발 기준 높이 보정, Unity용 CSV 내보내기)은 쓰지 않는다. 수어는 상반신 동작이라 발(땅) 기준 보정이 필요 없어서, p2가 `data/raw_keypoints`의 MediaPipe world 좌표를 바로 읽는다.

```
(영상이 있을 때만) p0_download_videos → p0_2_cut_clips → p1_create_raw_keypoints → p1_3_extract_hands
→ p2_create_dataset → p3_train_mlp / p3_2_repeat_eval → p3_3_train_final → p4_predict → p4_2_make_demo
```

### 학습 명령

교수님 베이스라인 흐름 (단일 분할):

```bash
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
```

수행자 단위 5-fold 비교 (`인자: K 태그 입력 학습stride [cw] [gru]`):

```bash
python scripts/p3_2_repeat_eval.py 5 baseline_v2 pose 15                 # 베이스라인 (Pose만)
python scripts/p3_2_repeat_eval.py 5 exp1_hands_v2 pose_hands 15         # 실험 1: + 양손
python scripts/p3_2_repeat_eval.py 5 exp2_stride5_v2 pose_hands 5        # 실험 2: 학습 stride 5
python scripts/p3_2_repeat_eval.py 5 exp3_cw_v2 pose_hands 5 cw          # 실험 3: 클래스 가중치 (최종 설정)
python scripts/p3_2_repeat_eval.py 5 exp4_gru_v2 pose_hands 5 cw gru     # 실험 4: GRU (평가 이후 추가)
```

결과는 `results/repeat_<태그>/`에 저장된다 (summary.json, confusion_matrix_sum.png, per_video.csv).

베이스라인 v1(대기 자세 제거 전) 결과를 재현하려면 `data/keypoints_v1/`의 `raw_keypoints`, `raw_hands`로 `data/` 안의 같은 이름 폴더를 바꾼 뒤 `python scripts/p3_2_repeat_eval.py 5 baseline pose`를 실행한다.

최종 모델 (실험 3 설정, 50클립 전부, 30 epoch 마지막 가중치):

```bash
python scripts/p3_3_train_final.py      # → checkpoints/final_mlp.pth
```

### 데모 실행

1. 테스트 영상을 넣는다. 두 가지 방법 중 하나를 쓴다.
   - 단어 하나씩: `data/test_videos/<사람>/<클래스>_<번호>.mp4` (예: `data/test_videos/me/다시_1.mp4`, 클래스는 한글·영문 모두 가능)
   - 여러 단어를 이어서 찍은 영상: `data/test_sequences/<사람>/<영상>.mp4` + 같은 이름의 `.txt`(단어 순서를 한 줄에 하나씩) → `python scripts/p4_0_split_sequences.py`가 단어별로 잘라 `data/test_videos/`에 넣는다.
   - 셀카처럼 좌우가 반전돼 저장된 영상은 폴더 이름에 `_mirror`를 붙인다 (예: `me_mirror/`).
2. 예측과 데모 영상 만들기:

```bash
python scripts/p4_predict.py        # → results/test/ (영상별 예측, 사람별 정확도, 혼동 행렬)
python scripts/p4_2_make_demo.py    # → results/demo/demo.mp4 (예측 라벨·확신도 표시)
```

## 4. 결과 요약

수행자 27명 단위 5-fold 검증 (윈도우 단위 정확도, 최고 epoch 평균 ± 표준편차)

| 단계 | 바꾼 것 | 정확도 |
|---|---|---|
| 베이스라인 (v1) | 교수님 MLP, Pose 99차원 | 0.705 ± 0.084 |
| 실험 1 (v1) | + 양손 21점 (225차원) | 0.858 ± 0.096 |
| 데이터 정제 (v2) | 앞뒤 대기 자세 제거 (베이스라인 0.780) | 0.874 ± 0.111 |
| 실험 2 | 학습 stride 15 → 5 | 0.896 ± 0.097 |
| **실험 3 (최종)** | 클래스 가중치 | **0.904 ± 0.101** |
| 실험 4 (평가 이후) | MLP → GRU | 0.921 ± 0.033 (마지막 epoch 0.827) |

- '다시' 재현율: 0.20 (베이스라인) → 0.81 (최종)
- 최종 설정 검증 영상 다수결: 45/50
- **테스트** (학습에 없는 3명이 직접 촬영, 25클립): 영상 다수결 **24/25 (96%)**, 윈도우 38/41
- 실험 4(GRU)는 진단한 짧은 클립 문제(18/22)를 줄이지 못했고 마지막 epoch 성능이 낮아, 최종 모델은 실험 3(MLP)로 유지했다.

## 5. 데이터 출처

학습 영상은 유튜브 공개 영상과 국립국어원 한국수어사전(CC BY-NC-ND)에서 수집했다. 영상별 출처는 `data/clip_candidates.csv`에 있다.
