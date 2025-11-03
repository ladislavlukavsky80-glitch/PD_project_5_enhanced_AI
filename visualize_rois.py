# visualize_rois.py
# Vykreslí ROI z config/rois.json na všechny PNG ve složce preprocessed_pages/
# a uloží je do ROIs_visualization/. Nevyžaduje interakci.

import json
import re
from pathlib import Path
import cv2

# --- cesty v projektu ---
CONFIG_JSON = Path("config/rois.json")
PAGES_DIR   = Path("preprocessed_pages")
OUT_DIR     = Path("ROIs_visualization")

# --- vzhled ---
COLOR_CELL   = (255, 0, 0)   # BGR modrá pro buňky
COLOR_GRID   = (255, 80, 0)  # BGR světlejší modrá pro obrys celé mřížky
COLOR_DATE   = (0, 0, 255)   # BGR červená pro datumy
THICK_CELL   = 1
THICK_GRID   = 2
THICK_DATE   = 2
DRAW_LABELS  = False         # přidat názvy ROI do obrázku (může být rušivé)

GRID_NAME_RE = re.compile(r"^grid(?P<g>\d+)_r(?P<r>\d+)_c(?P<c>\d+)$")

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_rois(cfg_path: Path):
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config nenalezen: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    rois = cfg.get("rois", [])
    if not rois:
        raise RuntimeError("V config/rois.json nejsou žádné ROI (pole 'rois' je prázdné).")
    return rois

def group_grid_outlines(rois):
    """Z rois vyrobí obrysy jednotlivých gridů (min/max přes jejich buňky)."""
    by_grid = {}
    for r in rois:
        name = r.get("name", "")
        m = GRID_NAME_RE.match(name)
        if not m:
            continue
        g = int(m.group("g"))
        x, y, w, h = r["bbox"]
        by_grid.setdefault(g, {"xs": [], "ys": [], "xe": [], "ye": []})
        by_grid[g]["xs"].append(x)
        by_grid[g]["ys"].append(y)
        by_grid[g]["xe"].append(x + w)
        by_grid[g]["ye"].append(y + h)
    outlines = []
    for g, acc in by_grid.items():
        x0 = min(acc["xs"]); y0 = min(acc["ys"])
        x1 = max(acc["xe"]); y1 = max(acc["ye"])
        outlines.append((g, (x0, y0, x1 - x0, y1 - y0)))
    outlines.sort(key=lambda t: t[0])
    return outlines

def draw_bbox(img, bbox, color, thick=1, label=None):
    x, y, w, h = bbox
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thick)
    if DRAW_LABELS and label:
        cv2.putText(img, label, (x + 3, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

def main():
    rois = load_rois(CONFIG_JSON)
    ensure_dir(OUT_DIR)

    # předpočítej obrysy 5 gridů (jen pro přehlednější vizualizaci)
    grid_outlines = group_grid_outlines(rois)

    page_files = sorted(PAGES_DIR.glob("*.png"))
    if not page_files:
        print(f"⚠️  Ve složce {PAGES_DIR} nejsou PNG soubory.")
        return

    n_ok = 0
    for p in page_files:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"⚠️  Nelze načíst: {p.name}")
            continue

        # 1) nejdřív obrysy gridů (silnější čára)
        for g, bbox in grid_outlines:
            draw_bbox(img, bbox, COLOR_GRID, THICK_GRID, label=f"grid{g}")

        # 2) jednotlivé ROI
        for r in rois:
            name = r["name"]
            typ  = r.get("type", "checkbox")
            x, y, w, h = r["bbox"]
            if typ == "date" or name.startswith("date"):
                draw_bbox(img, (x, y, w, h), COLOR_DATE, THICK_DATE, label=name)
            else:
                draw_bbox(img, (x, y, w, h), COLOR_CELL, THICK_CELL, label=name)

        out_path = OUT_DIR / f"{p.stem}_rois.png"
        cv2.imwrite(str(out_path), img)
        n_ok += 1

    print(f"🖼️ Hotovo: {n_ok} vizualizací uloženo do: {OUT_DIR}")

if __name__ == "__main__":
    main()
