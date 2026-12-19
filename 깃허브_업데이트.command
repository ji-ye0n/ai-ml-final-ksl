#!/bin/zsh -i
# 더블클릭하면 바뀐 파일을 커밋하고 GitHub에 올리기
cd "$(dirname "$0")"
git add -A
if git diff --cached --name-only | grep -iE '\.(mp4|mov|avi)$'; then echo "❌ 영상이 섞여 있어. 캡처해서 보내줘"; read; exit 1; fi
echo "올릴 변경:"; git diff --cached --stat | tail -15
git commit -q -m "Update README, add dataset/labels" && echo "✅ 커밋 완료" || echo "(새로 커밋할 변경 없음)"
git push -u origin main && echo "✅ GitHub 업로드 완료" || echo "❌ 업로드 실패 - 캡처해서 보내줘"
echo "끝! 이 창 닫아도 돼."
read
