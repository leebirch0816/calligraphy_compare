
from pathlib import Path
import math
import json

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

CANVAS_SIZE = 512
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

st.set_page_config(page_title="名家單字比對工具", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
.main-title {font-size: 2.2rem; font-weight: 800; margin-bottom: .2rem;}
.subtle {color: #667085; font-size: 1rem;}
.score-card {
  border: 1px solid #EAECF0;
  border-radius: 18px;
  padding: 18px 18px;
  background: #FFFFFF;
  box-shadow: 0 1px 2px rgba(16,24,40,.04);
}
.big-score {font-size: 2.2rem; font-weight: 800;}
.small-label {font-size: .9rem; color: #667085;}
.badge {
  display:inline-block; padding: 4px 10px; border-radius: 999px;
  background:#EEF4FF; color:#3538CD; font-size:.85rem; font-weight:600;
}
</style>
""", unsafe_allow_html=True)


def discover_dataset(data_dir: Path):
    dataset = {}
    if not data_dir.exists():
        return dataset
    for char_dir in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        char = char_dir.name
        masters = []
        for master_dir in sorted([p for p in char_dir.iterdir() if p.is_dir()]):
            files = sorted([p for p in master_dir.iterdir() if p.suffix.lower() in ALLOWED_EXTS])
            if files:
                masters.append({"master": master_dir.name, "samples": files})
        if masters:
            dataset[char] = masters
    return dataset


def read_uploaded_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("無法讀取圖片，請上傳 PNG / JPG / JPEG。")
    return img


def read_local_image(path):
    """
    Unicode-safe image reader.

    On Windows, cv2.imread() can fail when the file path contains
    Chinese/Japanese characters, such as:
    data/之/歐陽詢/01_九成宮醴泉銘.jpg

    np.fromfile() + cv2.imdecode() handles these paths more reliably.
    """
    path = Path(path)
    if not path.exists():
        raise ValueError(f"資料庫圖片不存在：{path}")

    try:
        file_bytes = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception:
        img = None

    if img is None:
        raise ValueError(f"無法讀取資料庫圖片：{path}")
    return img


def preprocess_to_mask(img_bgr, canvas_size=CANVAS_SIZE, padding=58):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Robust for paper / rubbing / photo background.
    mask = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 9
    )

    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Keep meaningful components and remove tiny specks.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean = np.zeros_like(mask)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 8:
            clean[labels == i] = 255
    mask = clean

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("沒有偵測到清楚的筆畫。請重新拍攝或提高對比。")

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    crop = mask[y1:y2 + 1, x1:x2 + 1]

    h, w = crop.shape
    target = canvas_size - padding * 2
    scale = target / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    x = (canvas_size - new_w) // 2
    y = (canvas_size - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized

    _, canvas = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)
    return canvas


def bbox(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (xs.min(), ys.min(), xs.max(), ys.max())


def center_of_mass(mask):
    m = cv2.moments(mask)
    if m["m00"] == 0:
        return (CANVAS_SIZE / 2, CANVAS_SIZE / 2)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"])


def density(mask):
    x1, y1, x2, y2 = bbox(mask)
    area = max(1, (x2 - x1 + 1) * (y2 - y1 + 1))
    return np.count_nonzero(mask) / area


def aspect_ratio(mask):
    x1, y1, x2, y2 = bbox(mask)
    return (x2 - x1 + 1) / max(1, (y2 - y1 + 1))


def iou_score(ref, user):
    rb = ref > 0
    ub = user > 0
    inter = np.logical_and(rb, ub).sum()
    union = np.logical_or(rb, ub).sum()
    return inter / union if union else 0.0


def chamfer_similarity(ref, user):
    rb = (ref > 0).astype(np.uint8)
    ub = (user > 0).astype(np.uint8)
    if not (rb > 0).any() or not (ub > 0).any():
        return 0.0
    dist_to_ref = cv2.distanceTransform(1 - rb, cv2.DIST_L2, 5)
    dist_to_user = cv2.distanceTransform(1 - ub, cv2.DIST_L2, 5)
    avg_dist = (dist_to_ref[ub > 0].mean() + dist_to_user[rb > 0].mean()) / 2.0
    return float(np.clip(math.exp(-avg_dist / 18.0), 0, 1))


def structure_score(ref, user):
    ref_aspect, user_aspect = aspect_ratio(ref), aspect_ratio(user)
    ref_density, user_density = density(ref), density(user)
    ref_center, user_center = center_of_mass(ref), center_of_mass(user)

    aspect_gap = abs(ref_aspect - user_aspect)
    density_gap = abs(ref_density - user_density)
    center_gap = (abs(ref_center[0] - user_center[0]) + abs(ref_center[1] - user_center[1])) / (CANVAS_SIZE * 2)

    aspect_s = max(0.0, 1 - aspect_gap / 0.6)
    density_s = max(0.0, 1 - density_gap / 0.25)
    center_s = max(0.0, 1 - center_gap / 0.18)

    return 100 * (0.4 * aspect_s + 0.3 * density_s + 0.3 * center_s)


def compare(ref_mask, user_mask):
    iou = iou_score(ref_mask, user_mask)
    chamfer = chamfer_similarity(ref_mask, user_mask)
    struct = structure_score(ref_mask, user_mask)

    # The score is "single-character structural similarity", not artistic quality.
    total = 100 * (0.30 * iou + 0.45 * chamfer) + 0.25 * struct
    return {
        "total_score": float(np.clip(total, 0, 100)),
        "iou": float(iou),
        "chamfer": float(chamfer),
        "structure_score": float(np.clip(struct, 0, 100)),
        "ref_aspect": aspect_ratio(ref_mask),
        "user_aspect": aspect_ratio(user_mask),
        "ref_density": density(ref_mask),
        "user_density": density(user_mask),
        "ref_center": center_of_mass(ref_mask),
        "user_center": center_of_mass(user_mask),
    }


def make_overlay(ref, user):
    img = np.ones((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8) * 255
    rb = ref > 0
    ub = user > 0
    img[rb & ~ub] = (60, 120, 255)   # reference only
    img[ub & ~rb] = (255, 85, 85)    # user only
    img[rb & ub] = (25, 25, 25)      # overlap
    return img


def make_heatmap(ref, user):
    img = np.ones((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8) * 255
    rb = ref > 0
    ub = user > 0
    diff = np.logical_xor(rb, ub).astype(np.uint8) * 255
    diff = cv2.dilate(diff, np.ones((3, 3), np.uint8), iterations=1)
    img[rb] = (185, 185, 185)
    img[diff > 0] = (255, 50, 50)
    return img


def mask_to_rgb(mask):
    img = np.ones((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8) * 255
    img[mask > 0] = (20, 20, 20)
    return img


def grid_difference(ref, user, rows=3, cols=3):
    diff = np.logical_xor(ref > 0, user > 0)
    h, w = diff.shape
    scores = []
    for r in range(rows):
        for c in range(cols):
            y1, y2 = int(r * h / rows), int((r + 1) * h / rows)
            x1, x2 = int(c * w / cols), int((c + 1) * w / cols)
            scores.append(((r, c), diff[y1:y2, x1:x2].mean()))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:2]


def region_name(r, c):
    vertical = ["上方", "中段", "下方"][r]
    horizontal = ["左側", "中央", "右側"][c]
    if c == 1:
        return vertical
    if r == 1:
        return horizontal
    return vertical + horizontal


def generate_tips(ref_mask, user_mask, result):
    tips = []

    aspect_diff = result["user_aspect"] - result["ref_aspect"]
    if aspect_diff > 0.08:
        tips.append("你的字比範本更寬，左右可以再收一點。")
    elif aspect_diff < -0.08:
        tips.append("你的字比範本更窄，左右可以再放開一些。")

    density_diff = result["user_density"] - result["ref_density"]
    if density_diff > 0.05:
        tips.append("你的筆畫比範本更厚或更擠，留白可以再清楚一些。")
    elif density_diff < -0.05:
        tips.append("你的筆畫比範本更細或更散，行筆可以再穩一點。")

    dx = (result["user_center"][0] - result["ref_center"][0]) / CANVAS_SIZE
    dy = (result["user_center"][1] - result["ref_center"][1]) / CANVAS_SIZE
    if dx > 0.04:
        tips.append("整體重心偏右，可以把主要筆畫稍微往左收。")
    elif dx < -0.04:
        tips.append("整體重心偏左，右側結構可以再打開一些。")
    if dy > 0.04:
        tips.append("整體重心偏下，上半部可以更有支撐感。")
    elif dy < -0.04:
        tips.append("整體重心偏上，下半部可以再放開一點。")

    regions = "、".join(region_name(r, c) for (r, c), _ in grid_difference(ref_mask, user_mask))
    tips.append(f"差異最明顯的區域在「{regions}」，建議先針對這些區域反覆臨摹。")

    if result["total_score"] >= 82:
        tips.append("整體很接近這位名家的字形；下一步可以看起筆、收筆與轉折的細節。")
    elif result["total_score"] >= 68:
        tips.append("整體結構有接近，但局部比例還可以再調整。")
    else:
        tips.append("目前和範本還有明顯差距，建議先用格線或描紅固定結構。")

    out = []
    for t in tips:
        if t not in out:
            out.append(t)
    return out[:6]


def count_samples(dataset, char):
    return sum(len(e["samples"]) for e in dataset.get(char, []))


dataset = discover_dataset(DATA_DIR)

st.markdown('<div class="main-title">名家單字比對工具</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">選字後上傳自己寫的單字，系統會與名家同字範本比對，顯示相似度、差異圖與臨摹建議。</div>', unsafe_allow_html=True)

tab_compare, tab_database, tab_sources = st.tabs(["比對", "資料庫", "來源"])

with tab_compare:
    if not dataset:
        st.error("目前沒有資料。請在 data/<字>/<名家>/ 放入單字圖片。")
    else:
        left, right = st.columns([0.25, 0.75])
        with left:
            st.subheader("設定")
            selected_char = st.selectbox("選擇字", list(dataset.keys()))
            st.markdown(f'<span class="badge">{len(dataset[selected_char])} 位名家 · {count_samples(dataset, selected_char)} 張樣本</span>', unsafe_allow_html=True)
            st.caption("請上傳自己寫的單字圖片。")
            uploaded = st.file_uploader("上傳你寫的字", type=["png", "jpg", "jpeg"])

            st.markdown("**拍照建議**")
            st.write("白底黑字、一張圖只放一個字、盡量正面拍攝。")

        with right:
            if uploaded is None:
                st.info("請先上傳你寫的單字圖片。若只是測試，也可以手動上傳 sample_uploads 裡的範例圖片。")
            else:
                try:
                    user_img = read_uploaded_image(uploaded)
                    user_mask = preprocess_to_mask(user_img)

                    results = []
                    for item in dataset[selected_char]:
                        master_best = None
                        for sample_path in item["samples"]:
                            ref_img = read_local_image(sample_path)
                            ref_mask = preprocess_to_mask(ref_img)
                            result = compare(ref_mask, user_mask)
                            result.update({
                                "master": item["master"],
                                "sample_path": str(sample_path),
                                "sample_name": sample_path.name,
                                "ref_img": ref_img,
                                "ref_mask": ref_mask,
                            })
                            if master_best is None or result["total_score"] > master_best["total_score"]:
                                master_best = result
                        if master_best:
                            results.append(master_best)

                    results.sort(key=lambda x: x["total_score"], reverse=True)
                    best = results[0]

                    st.subheader(f"比對結果：你寫的「{selected_char}」最接近 {best['master']}")

                    c1, c2, c3 = st.columns(3)
                    c1.markdown(f'<div class="score-card"><div class="small-label">最像的名家</div><div class="big-score">{best["master"]}</div></div>', unsafe_allow_html=True)
                    c2.markdown(f'<div class="score-card"><div class="small-label">總體相似度</div><div class="big-score">{best["total_score"]:.1f}</div></div>', unsafe_allow_html=True)
                    c3.markdown(f'<div class="score-card"><div class="small-label">最佳樣本</div><div class="big-score">{best["sample_name"]}</div></div>', unsafe_allow_html=True)
                    st.progress(int(round(best["total_score"])))

                    table = pd.DataFrame([
                        {
                            "排名": i + 1,
                            "名家": r["master"],
                            "相似度": round(r["total_score"], 1),
                            "IoU": round(r["iou"], 3),
                            "形狀距離": round(r["chamfer"], 3),
                            "結構分": round(r["structure_score"], 1),
                            "採用樣本": r["sample_name"],
                        }
                        for i, r in enumerate(results)
                    ])
                    st.dataframe(table, hide_index=True)

                    img1, img2, img3, img4 = st.columns(4)
                    img1.image(Image.fromarray(cv2.cvtColor(best["ref_img"], cv2.COLOR_BGR2RGB)), caption=f"名家範本：{best['master']}", use_column_width=True)
                    img2.image(Image.fromarray(cv2.cvtColor(user_img, cv2.COLOR_BGR2RGB)), caption="你上傳的字", use_column_width=True)
                    img3.image(Image.fromarray(make_overlay(best["ref_mask"], user_mask)), caption="疊合比較：深色=重疊", use_column_width=True)
                    img4.image(Image.fromarray(make_heatmap(best["ref_mask"], user_mask)), caption="差異熱區：紅色=差異", use_column_width=True)

                    st.subheader("改善建議")
                    for i, tip in enumerate(generate_tips(best["ref_mask"], user_mask, best), 1):
                        st.write(f"{i}. {tip}")

                    with st.expander("處理後輪廓與詳細數值"):
                        p1, p2 = st.columns(2)
                        p1.image(Image.fromarray(mask_to_rgb(best["ref_mask"])), caption="名家範本輪廓", use_column_width=True)
                        p2.image(Image.fromarray(mask_to_rgb(user_mask)), caption="你的字輪廓", use_column_width=True)
                        st.json({
                            "char": selected_char,
                            "best_master": best["master"],
                            "total_score": best["total_score"],
                            "iou": best["iou"],
                            "chamfer": best["chamfer"],
                            "structure_score": best["structure_score"],
                            "ref_center": best["ref_center"],
                            "user_center": best["user_center"],
                            "ref_aspect": best["ref_aspect"],
                            "user_aspect": best["user_aspect"],
                            "ref_density": best["ref_density"],
                            "user_density": best["user_density"],
                        })
                except Exception as e:
                    st.error(f"分析失敗：{e}")

with tab_database:
    st.subheader("目前資料庫")
    if not dataset:
        st.warning("沒有資料。")
    else:
        rows = []
        for char, masters in dataset.items():
            for item in masters:
                rows.append({
                    "字": char,
                    "名家": item["master"],
                    "樣本數": len(item["samples"]),
                    "檔名": ", ".join(p.name for p in item["samples"]),
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("### 擴充方式")
        st.code(
"""data/
  天/
    王羲之/
      01_蘭亭序.jpg
    柳公權/
      01_玄秘塔碑.jpg
  風/
    王羲之/
      01_蘭亭序.jpg
    歐陽詢/
      01_九成宮醴泉銘.jpg
""", language="text")
        st.write("新增字或名家時，只要照這個資料夾格式放入單字圖片，重新啟動 App 後會自動讀取。")

with tab_sources:
    st.subheader("內建範本來源")
    manifest = DATA_DIR / "source_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        st.json(data)
    st.caption("結果可作為臨帖時的結構參考。")
