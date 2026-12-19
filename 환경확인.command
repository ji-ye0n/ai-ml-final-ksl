#!/bin/zsh -i
# 더블클릭하면 ai_ml 환경에서 환경 버전 확인
cd "$(dirname "$0")"
for p in ~/miniconda3 ~/anaconda3 ~/miniforge3 /opt/homebrew/Caskroom/miniconda/base /opt/anaconda3 /opt/miniconda3; do
  [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break
done
conda activate ai_ml || { echo "❌ conda ai_ml 활성화 실패 - 이 창 내용 캡처해서 보내줘"; read; exit 1; }
echo "✅ 환경: $(which python)"
python -c "import torch, sklearn; print('torch', torch.__version__, '/ sklearn', sklearn.__version__)" || { echo "❌ torch 또는 scikit-learn 없음 - 이 창 캡처해서 보내줘"; read; exit 1; }
{ python --version; python -c "
import importlib.metadata as m
for p in ['torch','numpy','mediapipe','opencv-python','opencv-contrib-python','scikit-learn','matplotlib','pandas','pillow','imageio-ffmpeg','tqdm','pytubefix','protobuf']:
    try: print(p+'=='+m.version(p))
    except Exception: print(p+' (없음)')
"; which ffmpeg; } 2>&1 | tee results/env_versions.txt
echo ""
echo "끝! 이 창 닫아도 돼."
read
