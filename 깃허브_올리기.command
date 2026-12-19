#!/bin/zsh -i
# 더블클릭하면 git 커밋 → GitHub에 private 레포 ai-ml-final-ksl 만들고 올리기
cd "$(dirname "$0")"
REPO=ai-ml-final-ksl
echo "📁 $(pwd)"

command -v git >/dev/null || { echo "❌ git이 없어. 뜨는 설치 창에서 '설치' 누르고, 끝나면 이 파일 다시 더블클릭해줘"; xcode-select --install; read; exit 1; }

# 1. 커밋
if [ ! -d .git ]; then git init -q -b main; fi
git config user.name >/dev/null || git config user.name "ji-ye0n"
git config user.email >/dev/null || git config user.email "ji-ye0n@users.noreply.github.com"
git add -A
echo "🔎 영상 파일이 들어갔는지 확인..."
if git diff --cached --name-only | grep -iE '\.(mp4|mov|avi)$'; then echo "❌ 영상이 섞여 있어. 이 창 캡처해서 보내줘"; read; exit 1; fi
echo "   영상 없음 ✅  (올릴 파일 $(git diff --cached --name-only | wc -l | tr -d ' ')개)"
git commit -q -m "Final project: Korean sign language 5-word recognition" && echo "✅ 커밋 완료" || echo "(새로 커밋할 변경 없음)"

# 2. GitHub CLI(gh) 준비
if ! command -v gh >/dev/null; then
  if command -v brew >/dev/null; then echo "📦 gh 설치 중 (1~2분)..."; brew install gh || { echo "❌ gh 설치 실패 - 캡처해서 보내줘"; read; exit 1; }
  else echo "❌ brew도 gh도 없어. 이 창 캡처해서 보내줘 (VS Code 방법으로 바꾸자)"; read; exit 1; fi
fi
if ! gh auth status >/dev/null 2>&1; then
  echo ""
  echo "🔑 GitHub 로그인: 아래에 나오는 8자리 코드를 복사 → Enter → 브라우저에서 붙여넣고 허용"
  gh auth login --hostname github.com --git-protocol https --web || { echo "❌ 로그인 실패 - 캡처해서 보내줘"; read; exit 1; }
fi
gh auth setup-git >/dev/null 2>&1

# 3. 레포 만들고 올리기
if git remote get-url origin >/dev/null 2>&1; then
  git push -u origin main
else
  gh repo create "$REPO" --private --source=. --remote=origin --push --description "Korean sign language 5-word recognition (MediaPipe keypoints + MLP)"
fi
echo ""
echo "🌐 레포 주소: $(gh repo view --json url -q .url 2>/dev/null)"
echo "끝! 이 창 닫아도 돼."
read
