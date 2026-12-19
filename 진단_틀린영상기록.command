#!/bin/zsh -i
# 더블클릭하면 ai_ml 환경에서 영상 다운로드 실행
cd "$(dirname "$0")"
for p in ~/miniconda3 ~/anaconda3 ~/miniforge3 /opt/homebrew/Caskroom/miniconda/base /opt/anaconda3 /opt/miniconda3; do
  [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break
done
conda activate ai_ml || { echo "❌ conda ai_ml 활성화 실패 - 이 창 내용 캡처해서 보내줘"; read; exit 1; }
echo "✅ 환경: $(which python)"
python -c "import torch, sklearn; print('torch', torch.__version__, '/ sklearn', sklearn.__version__)" || { echo "❌ torch 또는 scikit-learn 없음 - 이 창 캡처해서 보내줘"; read; exit 1; }
mkdir -p results
{ python scripts/p3_2_repeat_eval.py 5 baseline pose && python scripts/p3_2_repeat_eval.py 5 exp1_hands pose_hands; } 2>&1 | grep --line-buffered -v -E "^W0|^I0|absl|inference_feedback" | tee results/repeat_diag_output.txt
echo ""
echo "끝! 이 창 닫아도 돼. (결과는 results/repeat_diag_output.txt 에 저장됨)"
read
