#!/bin/zsh -i
# 더블클릭하면 ai_ml 환경에서 영상 다운로드 실행
cd "$(dirname "$0")"
for p in ~/miniconda3 ~/anaconda3 ~/miniforge3 /opt/homebrew/Caskroom/miniconda/base /opt/anaconda3 /opt/miniconda3; do
  [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break
done
conda activate ai_ml || { echo "❌ conda ai_ml 활성화 실패 - 이 창 내용 캡처해서 보내줘"; read; exit 1; }
echo "✅ 환경: $(which python)"
# 국립국어원 한국수어사전 '느리다/천천하다' (origin_no=9928, CC BY-NC-ND)
[ -f data/raw_videos/_full/slow_19.mp4 ] || curl -sSL -o data/raw_videos/_full/slow_19.mp4 "https://sldict.korean.go.kr/multimedia/multimedia_files/convert/20191029/632479/MOV000257966_700X466.mp4" && echo "✅ 한국수어사전 영상 받음"
python scripts/p0_download_videos.py clip_candidates_add.csv 2>&1 | tee data/download_output_add.txt
echo ""
echo "끝! 이 창 닫아도 돼. (결과는 data/download_output.txt 에 저장됨)"
read
