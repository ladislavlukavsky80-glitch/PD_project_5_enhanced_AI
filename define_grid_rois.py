# define_grid_rois.py
# Interaktivní maker: 5× grid (4x20 buněk) + 5× box s datem.
# Ovládání: myší táhni obdélník, ENTER = potvrdit, SPACE = zrušit/zkusit znovu, ESC = ukončit bez uložení.
# Uloží: config/rois.json  + vizualizace všech ROIs pro každý obrázek v preprocessed_pages/ -> ROIs_visualization/

import cv2
import json
from pathlib import Path

# --- cesty v projektu ---
TEMPLATE_IMG = Path("preprocessed_pages/IPDdiaries_scan_p01_pp.png")
PAGES_DIR = Path("preprocessed_pages")
OUT_JSON = Path("config/rois.json")
VIZ_DIR = Path("ROIs_visualization")

# --- konstanty pro naše formuláře ---
N_GRIDS = 5
GRID_ROWS = 20
GRID_COLS = 4
N_DATES = 5

WINDOW_NAME = "ROI maker (ENTER = potvrdit, SPACE = zrušit, ESC = konec bez uložení)"

# ---------- interaktivní výběr obdélníku (vlastní selectROI s našimi klávesami) ----------
class RoiSelector:
    def __init__(self, img_rgb, max_w=1000, max_h=700):
        self.img = img_rgb
        h, w = img_rgb.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        self.scale = scale
        self.disp = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))
        self.clone = self.disp.copy()
        self.drawing = False
        self.pt0 = None
        self.rect = None  # (x, y, w, h)
        self.zoom_step = 0.1  # krok pro +/- klávesy

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.pt0 = (x, y)
            self.rect = None
            self.disp = self.clone.copy()
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.disp = self.clone.copy()
            x0, y0 = self.pt0
            cv2.rectangle(self.disp, (x0, y0), (x, y), (0, 255, 0), 2)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x0, y0 = self.pt0
            x1, y1 = x, y
            x_min, y_min = min(x0, x1), min(y0, y1)
            x_max, y_max = max(x0, x1), max(y0, y1)
            w = max(0, x_max - x_min)
            h = max(0, y_max - y_min)
            if w > 0 and h > 0:
                self.rect = (x_min, y_min, w, h)
                self.disp = self.clone.copy()
                cv2.rectangle(self.disp, (x_min, y_min), (x_min+w, y_min+h), (0, 255, 0), 2)

    def _put_help(self, line1, line2=""):
        """Žádný text ani overlay — nechává celý obraz volný."""
        pass


    def select(self, headline="", sub=""):
        self.clone = self.disp.copy()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, self._mouse)
        self.rect = None
        while True:
            self._put_help(headline, sub + "  (+/- = zoom, ENTER=potvrdit, SPACE=zrušit, ESC=konec)")
            cv2.imshow(WINDOW_NAME, self.disp)
            key = cv2.waitKey(20) & 0xFF

            # --- nové: zoom ---
            if key in (43, ord('=')):  # '+'
                self._zoom(1 + self.zoom_step)
            elif key == 45:  # '-'
                self._zoom(1 - self.zoom_step)

            if key == 27:
                cv2.destroyWindow(WINDOW_NAME)
                return None, "abort"
            if key == 32:
                self.disp = self.clone.copy()
                self.rect = None
            if key == 13:
                if self.rect is not None:
                    x, y, w, h = self.rect
                    inv = 1.0 / self.scale
                    xs = int(round(x * inv)); ys = int(round(y * inv))
                    ws = int(round(w * inv)); hs = int(round(h * inv))
                    cv2.destroyWindow(WINDOW_NAME)
                    return (xs, ys, ws, hs), "ok"

    def _zoom(self, factor):
        """Jednoduchý zoom (bez změny měřítka výsledku, jen pro přehled)."""
        self.scale *= factor
        self.scale = max(0.3, min(1.0, self.scale))
        h, w = self.img.shape[:2]
        self.disp = cv2.resize(self.img, (int(w*self.scale), int(h*self.scale)))
        self.clone = self.disp.copy()

# ---------- pomocné  ----------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def draw_rect(img, bbox, color, thickness=1):
    x, y, w, h = bbox
    cv2.rectangle(img, (x, y), (x+w, y+h), color, thickness)

def split_grid_bbox(bbox, rows, cols):
    x, y, w, h = bbox
    cell_w = w / cols
    cell_h = h / rows
    out = []
    for r in range(rows):
        for c in range(cols):
            x0 = int(round(x + c*cell_w))
            y0 = int(round(y + r*cell_h))
            x1 = int(round(x + (c+1)*cell_w))
            y1 = int(round(y + (r+1)*cell_h))
            out.append((x0, y0, x1-x0, y1-y0))
    return out

# ---------- hlavní logika ----------
def main():
    # 1) načti šablonu
    if not TEMPLATE_IMG.exists():
        print(f"❌ Nenalezen šablonový obrázek: {TEMPLATE_IMG}")
        return
    img_bgr = cv2.imread(str(TEMPLATE_IMG), cv2.IMREAD_COLOR)
    if img_bgr is None:
        print("❌ Nelze načíst šablonu.")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 2) interaktivní výběr: 5× grid (4x20), potom 5× date box
    selector = RoiSelector(img_rgb)
    selections = {"grids": [], "dates": []}

    # --- gridy ---
    for i in range(N_GRIDS):
        bbox, status = selector.select(
            headline=f"Vyber obdélník celé mřížky #{i+1} (4×20 buněk)",
            sub="Zachyť celou tabulku. ENTER=potvrdit, SPACE=zrušit, ESC=konec bez uložení."
        )
        if status == "abort":
            print("Ukončeno uživatelem, nic se neukládá.")
            return
        selections["grids"].append(bbox)

    # --- datumová pole ---
    for i in range(N_DATES):
        bbox, status = selector.select(
            headline=f"Vyber pole s datem #{i+1}",
            sub="Táhni přes rámeček data. ENTER=potvrdit, SPACE=zrušit, ESC=konec bez uložení."
        )
        if status == "abort":
            print("Ukončeno uživatelem, nic se neukládá.")
            return
        selections["dates"].append(bbox)

    # 3) vytvoř JSON dle zvyku (plochý seznam rois)
    rois = []
    # grid cells
    for gi, grid_bbox in enumerate(selections["grids"], start=1):
        cells = split_grid_bbox(grid_bbox, GRID_ROWS, GRID_COLS)
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                idx = r*GRID_COLS + c
                x, y, w, h = cells[idx]
                name = f"grid{gi}_r{r+1:02d}_c{c+1:02d}"
                rois.append({"name": name, "type": "checkbox", "bbox": [x, y, w, h]})
    # date boxes
    for di, bbox in enumerate(selections["dates"], start=1):
        x, y, w, h = bbox
        rois.append({"name": f"date{di}", "type": "date", "bbox": [x, y, w, h]})

    cfg = {
        "template_image": str(TEMPLATE_IMG),
        "info": {
            "grids": N_GRIDS,
            "grid_rows": GRID_ROWS,
            "grid_cols": GRID_COLS,
            "dates": N_DATES
        },
        "rois": rois
    }

    # 4) ulož JSON
    ensure_dir(OUT_JSON.parent)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"✅ Uloženo: {OUT_JSON}  (celkem {len(rois)} ROI)")

    # 5) vizualizace pro všechny stránky v preprocessed_pages
    ensure_dir(VIZ_DIR)
    page_files = sorted(PAGES_DIR.glob("*.png"))
    if not page_files:
        print(f"⚠️  Ve složce {PAGES_DIR} nejsou PNG stránky — vizualizace se nevytvořila.")
        return

    # připrav overlay barev: gridy = modrá, datumy = červená
    for p in page_files:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        # grids (tenké modré rámečky)
        for gi, grid_bbox in enumerate(selections["grids"], start=1):
            draw_rect(im, grid_bbox, (255, 0, 0), 2)  # větší bbox gridu
            cells = split_grid_bbox(grid_bbox, GRID_ROWS, GRID_COLS)
            for bb in cells:
                draw_rect(im, bb, (255, 0, 0), 1)
        # dates (červené)
        for bbox in selections["dates"]:
            draw_rect(im, bbox, (0, 0, 255), 2)

        out_path = VIZ_DIR / f"{p.stem}_rois.png"
        cv2.imwrite(str(out_path), im)
    print(f"🖼️ Vizualizace uloženy do: {VIZ_DIR}")

if __name__ == "__main__":
    main()
