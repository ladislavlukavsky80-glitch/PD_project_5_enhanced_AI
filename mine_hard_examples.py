from pathlib import Path
import json
import pandas as pd
import cv2
import numpy as np
import re

from preprocess import suppress_grid_and_boost_marks  # 2. stupeň

PAGES_DIR   = Path("preprocessed_pages")
RESULTS_DIR = Path("results")
TMPL_DIR    = Path("templates")
ROIS_JSON   = Path("config/rois.json")
OUT_DS      = Path("cell_dataset/hard_X")
OUT_ATLAS   = Path("atlas/atlas_hard_X.png")

PATCH_SIZE  = (64, 64)
GRID_RE     = re.compile(r"^grid(?P<g>\d+)_r(?P<r>\d+)_c(?P<c>\d+)$")

def load_rois_index():
    rois = json.loads(ROIS_JSON.read_text(encoding="utf-8"))["rois"]
    idx = {}
    for r in rois:
        m = GRID_RE.match(r["name"])
        if not m:
            continue
        g = int(m.group("g")); rr = int(m.group("r")); cc = int(m.group("c"))
        idx.setdefault(g, {}).setdefault(rr, {})[cc] = r["bbox"]
    return idx

def crop(img, bbox):
    x,y,w,h = bbox
    H,W = img.shape[:2]
    x = max(0, min(W-1, x)); y = max(0, min(H-1, y))
    w = max(1, min(W-x, w)); h = max(1, min(H-y, h))
    return img[y:y+h, x:x+w].copy()

def make_montage(imgs, tiles=(6,4)):
    if not imgs: return None
    R,C = tiles
    imgs = imgs[:R*C]
    h,w = PATCH_SIZE
    canvas = np.full((R*h, C*w, 3), 255, np.uint8)
    for i,img in enumerate(imgs):
        r = i//C; c = i% C
        canvas[r*h:(r+1)*h, c*w:(c+1)*w] = img
    return canvas

def main():
    OUT_DS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RESULTS_DIR / "comparison_detailed.csv", encoding="utf-8-sig")
    # hard X = GT "X" a pred prázdno
    hard = df[(df["gt"] == "X") & ((df["pred"].isna()) | (df["pred"] == ""))].copy()

    # potřebujeme z názvu stránky (např. IPDdiaries_scan_p01_pp) PNG, table_id->grid, hour index->row
    # v comparison_detailed.csv máme: page, table_id, hour, col
    rois_idx = load_rois_index()

    patches = []
    for _, r in hard.iterrows():
        page = str(r["page"])           # např. IPDdiaries_scan_p01_pp
        tid  = int(r["table_id"])       # 1..5 → grid
        col  = r["col"]                 # "c1".."c4"
        row_hour = int(r["hour"])       # 5..24 (v ROIs máme index 1..20; pořadí řádků je 24..5 nebo 5..24 podle GT)

        png = PAGES_DIR / f"{page}.png"
        if not png.exists():
            continue
        bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # spočti pořadí řádku 1..20 podle GT JSONu:
        gt_json = TMPL_DIR / f"{page}.json"
        if not gt_json.exists():
            continue
        gt = json.loads(gt_json.read_text(encoding="utf-8"))
        tab = next((t for t in gt.get("tables", []) if int(t.get("table_id",0)) == tid), None)
        if not tab:
            continue
        rows = tab.get("rows", [])
        # najdi index r_idx tak, aby rows[r_idx]["hour"] == row_hour
        r_idx = None
        for i_row, rr in enumerate(rows):
            if int(rr.get("hour", -999)) == row_hour:
                r_idx = i_row + 1       # 1-based
                break
        if r_idx is None:
            continue

        c_idx = int(col[1])             # "c1"->1 .. "c4"->4
        bbox = rois_idx.get(tid, {}).get(r_idx, {}).get(c_idx, None)
        if not bbox:
            continue

        patch = crop(rgb, bbox)
        patch = suppress_grid_and_boost_marks(patch)          # 2. stupeň
        patch = cv2.resize(patch, PATCH_SIZE, interpolation=cv2.INTER_AREA)

        cv2.imwrite(str(OUT_DS / f"{page}_g{tid}_r{r_idx}_c{c_idx}.png"),
                    cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
        patches.append(patch)

    # montáž „hard_X“
    m = make_montage(patches, tiles=(6,4))
    if m is not None:
        cv2.imwrite(str(OUT_ATLAS), cv2.cvtColor(m, cv2.COLOR_RGB2BGR))

    print(f"Hard-X patches: {len(patches)} uloženo do {OUT_DS}")
    if m is not None:
        print(f"Atlas hard: {OUT_ATLAS}")

if __name__ == "__main__":
    main()
