# scripts/p4_2_make_demo.py
# 데모 영상: 테스트 클립을 이어 붙이고 프레임마다 예측 라벨·확신도 표시 (p4_predict.py 실행 후)
#   - 위: 정답 / 아래: 그 순간 조각의 예측 + 확신도 (맞으면 초록, 틀리면 빨강)
#   - 조각에 포함되지 않은 앞뒤 대기 구간은 "-" 로 표시
#   - 클립 끝 0.7초: 영상 단위 판정(다수결) 표시
#   - 시작 3초: 클래스 이름 자막 (가이드: 처음에 클래스 이름 자막 정도 OK, 모델 설명은 넣지 않음)
# 출력: results/demo/demo.mp4
# 실행: python scripts/p4_2_make_demo.py
import csv, subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
import sys; sys.path.insert(0, str(ROOT / "scripts"))
from p4_predict import CLIP_DIR, OUT as TEST_OUT, ffmpeg_exe, FPS

KOR = {"slow": "천천히", "again": "다시", "goodwork": "수고하다", "know": "알다", "dontknow": "모르다"}
OUT = ROOT / "results" / "demo"
FONTS = ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
         "/Library/Fonts/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]


def font(size):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size), True
    return ImageFont.load_default(), False


def name(c, kor_ok):
    return f"{KOR.get(c, c)} ({c})" if kor_ok else c


def fit(frame, W, H):
    h, w = frame.shape[:2]; s = min(W / w, H / h)
    r = cv2.resize(frame, (int(w * s), int(h * s)))
    canvas = np.zeros((H, W, 3), np.uint8)
    y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return canvas


def bar(img, y, h, text, color, f):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, y, img.width, y + h], fill=(0, 0, 0, 170))
    d.text((20, y + h // 2), text, fill=color, font=f, anchor="lm")


def main():
    wins = defaultdict(list)
    for r in csv.DictReader(open(TEST_OUT / "predictions_windows.csv", encoding="utf-8-sig")):
        wins[(r["person"], r["video"])].append(r)
    vids = list(csv.DictReader(open(TEST_OUT / "predictions_videos.csv", encoding="utf-8-sig")))
    if not vids:
        raise SystemExit("p4_predict.py 를 먼저 실행")
    sizes = [cv2.VideoCapture(str(CLIP_DIR / v["person"] / f"{v['video']}.mp4")) for v in vids]
    portrait = sum(c.get(4) > c.get(3) for c in sizes) >= len(sizes) / 2
    W, H = (720, 1280) if portrait else (1280, 720)
    f_big, kor_ok = font(44); f_mid, _ = font(34)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_demo_raw.avi"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))

    title = Image.new("RGB", (W, H), (20, 20, 20)); d = ImageDraw.Draw(title)
    words = [name(c, kor_ok) for c in ["slow", "again", "goodwork", "know", "dontknow"]]
    d.text((W // 2, H // 2 - 160), "수어 단어 인식" if kor_ok else "Sign word recognition", fill="white", font=f_big, anchor="mm")
    for i, t in enumerate(words):
        d.text((W // 2, H // 2 - 60 + i * 55), t, fill=(220, 220, 220), font=f_mid, anchor="mm")
    for _ in range(FPS * 3):
        vw.write(cv2.cvtColor(np.array(title), cv2.COLOR_RGB2BGR))

    for v in vids:
        ws = sorted(wins[(v["person"], v["video"])], key=lambda r: int(r["window_start_frame"]))
        cap = cv2.VideoCapture(str(CLIP_DIR / v["person"] / f"{v['video']}.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); t = 0
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok: break
            frames.append(fr)
        hold = int(FPS * 0.7)
        for t in range(len(frames) + hold):
            fr = frames[min(t, len(frames) - 1)]
            img = Image.fromarray(cv2.cvtColor(fit(fr, W, H), cv2.COLOR_BGR2RGB))
            bar(img, 0, 80, f"{v['person']}  |  정답: {name(v['true'], kor_ok)}" if kor_ok else f"{v['person']} | true: {v['true']}", (255, 255, 255), f_mid)
            if t < len(frames):
                cur = [r for r in ws if int(r["window_start_frame"]) <= t <= int(r["window_end_frame"])]
                if cur:
                    r = cur[-1]; ok_ = r["pred"] == v["true"]
                    txt = f"예측: {name(r['pred'], kor_ok)}  {float(r['confidence']) * 100:.0f}%" if kor_ok else f"pred: {r['pred']} {float(r['confidence']) * 100:.0f}%"
                    bar(img, H - 100, 100, txt, (80, 230, 80) if ok_ else (255, 80, 80), f_big)
                else:
                    bar(img, H - 100, 100, "예측: -" if kor_ok else "pred: -", (180, 180, 180), f_big)
            else:
                ok_ = v["pred"] == v["true"]
                txt = (f"영상 판정: {name(v['pred'], kor_ok)}  {'맞음' if ok_ else '틀림'}" if kor_ok
                       else f"clip: {v['pred']} {'OK' if ok_ else 'WRONG'}")
                bar(img, H - 100, 100, txt, (80, 230, 80) if ok_ else (255, 80, 80), f_big)
            vw.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        print(f"  {v['person']}/{v['video']} ({len(frames)}프레임)", flush=True)
    vw.release()
    out = OUT / "demo.mp4"
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-preset", "veryfast", "-crf", "20", str(out)], check=True)
    try: tmp.unlink()
    except OSError: pass
    print("→", out, "(한글 폰트 사용)" if kor_ok else "(한글 폰트 없음: 영어 라벨)")


if __name__ == "__main__":
    main()
