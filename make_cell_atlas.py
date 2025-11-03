# make_cell_atlas.py
# Vytáhne buněčné výřezy (X/S/empty) z preprocessed_pages + config/rois.json
# a z gold JSONů v templates/*.json, udělá malé montáže "atlas_*.png".
# NOVĚ: volitelně aplikuje 2. stupeň preprocesu (potlačení mřížky + zvýraznění křížků).

from pathlib import Path
import json, random, re, argparse
import cv2
import numpy as np
import math
import shutil

# --- 2. stupeň preprocesu (náš nový filtr) ---
from preprocess import suppress_grid_and_boost_marks

PAGES_DIR   = Path("preprocessed_pages")   # 1. stupeň (zarovnání, gamma atd.)
ROIS_JSON   = Path("config/rois.json")
TMPL_DIR    = Path("templates")
OUT_DS      = Path("cell_dataset")
OUT_ATLAS   = Path("atlas")

# kolik příkladů do montáže (vezme se min z dostupných)
N_PER_CLASS = 88          # bylo 24
PATCH_SIZE  = (64, 64)

# --- přidej tyhle helpery (pod crop/auto_tiles/make_montage) ---
def best_exact_tiles(n: int):
    """
    Najdi R×C tak, aby R*C==n a poslední řada byla plná.
    Volíme co 'nejčtvercovější': R = největší dělitel <= sqrt(n), C = n//R.
    """
    r = int(math.sqrt(n))
    while r > 0 and (n % r) != 0:
        r -= 1
    if r == 0:  # fallback, nemělo by nastat
        return (1, n)
    return (r, n // r)

def save_atlas_batches(name: str, imgs: list, total: int, per_image: int, out_dir: Path, upscale=2.5):
    """
    Uloží několik atlasů: atlas_<name>_1.png, atlas_<name>_2.png, ...
    - vezme až 'total' obrázků (zčátku listu)
    - rozdělí do dávek po 'per_image'
    - každou dávku vyskládá do přesné mřížky (plné řady/ sloupce)
    """
    if not imgs:
        return 0
    imgs = imgs[:total]
    num = math.ceil(len(imgs) / per_image)
    for i in range(num):
        chunk = imgs[i*per_image : (i+1)*per_image]
        if not chunk:
            break
        R, C = best_exact_tiles(len(chunk))
        # poskládej přesně R×C (bez prázdných polí)
        h, w = PATCH_SIZE
        canvas = np.full((R*h, C*w, 3), 255, np.uint8)
        for k, im in enumerate(chunk):
            rr, cc = divmod(k, C)
            canvas[rr*h:(rr+1)*h, cc*w:(cc+1)*w] = im
        if upscale != 1.0:
            new_w = int(canvas.shape[1] * upscale)
            new_h = int(canvas.shape[0] * upscale)
            canvas = cv2.resize(canvas, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        out_path = out_dir / f"atlas_{name}_{i+1}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return num

def auto_tiles(n, prefer_cols=8):
    import math
    C = min(prefer_cols, max(1, int(math.ceil(math.sqrt(n)))))
    R = int(math.ceil(n / C))
    return R, C

def make_montage(imgs, tiles=None):
    if not imgs: return None
    if tiles is None:
        tiles = auto_tiles(len(imgs))
    R, C = tiles
    imgs = imgs[:R*C]
    h, w = PATCH_SIZE
    canvas = np.full((R*h, C*w, 3), 255, np.uint8)
    for i, im in enumerate(imgs):
        r, c = i // C, i % C
        canvas[r*h:(r+1)*h, c*w:(c+1)*w] = im
    return canvas

GRID_RE = re.compile(r"^grid(?P<g>\d+)_r(?P<r>\d+)_c(?P<c>\d+)$")

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_rois():
    data = json.loads(ROIS_JSON.read_text(encoding="utf-8"))
    rois = data["rois"]  # [{name, type, bbox=[x,y,w,h]}]
    # index: grid -> row(1..20) -> col(1..4) -> bbox
    idx = {}
    for r in rois:
        m = GRID_RE.match(r["name"])
        if not m:             # datumy přeskoč
            continue
        g = int(m.group("g")); rr = int(m.group("r")); cc = int(m.group("c"))
        idx.setdefault(g, {}).setdefault(rr, {})[cc] = r["bbox"]
    return idx

def load_gold_for_png(stem: str):
    j = TMPL_DIR / f"{stem}.json"
    if not j.exists():
        return None
    data = json.loads(j.read_text(encoding="utf-8"))
    # očekáváme {"tables":[{"table_id":i,"rows":[{hour,c1..c4}...]}]}
    gold = {}
    for t in data.get("tables", []):
        g = int(t.get("table_id", 0))
        rows = t.get("rows", [])
        gold[g] = rows  # list 20 dictů c1..c4
    return gold

def crop(img, bbox):
    x,y,w,h = bbox
    H,W = img.shape[:2]
    x = max(0, min(W-1, x)); y = max(0, min(H-1, y))
    w = max(1, min(W-x, w)); h = max(1, min(H-y, h))
    return img[y:y+h, x:x+w].copy()



def build_atlas(use_stage2: bool = True,
                # Kolik kusů celkem a kolik na 1 mozaiku (můžeš upravit podle potřeby)
                x_total=88, x_per_image=22,
                s_total=48, s_per_image=24,
                e_total=48, e_per_image=24):
    ensure_dir(OUT_DS / "X"); ensure_dir(OUT_DS / "S"); ensure_dir(OUT_DS / "empty")
    ensure_dir(OUT_ATLAS)

    roi_idx = load_rois()
    xs, ss, empties = [], [], []

    # --- sběr patchů (beze změny) ---
    for png in sorted(PAGES_DIR.glob("*.png")):
        stem = png.stem
        gold = load_gold_for_png(stem)
        if not gold:
            continue
        bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        for g in range(1,6):
            rows = gold.get(g, [])
            if len(rows) != 20 or g not in roi_idx:
                continue
            for r in range(1,21):
                row = rows[r-1]
                for c in range(1,5):
                    bbox = roi_idx[g][r][c]
                    patch = crop(rgb, bbox)
                    if use_stage2:
                        patch = suppress_grid_and_boost_marks(patch)
                    patch = cv2.resize(patch, PATCH_SIZE, interpolation=cv2.INTER_AREA)

                    val = str(row.get(f"c{c}", "")).upper()
                    if val == "X":   xs.append(patch)
                    elif val == "S": ss.append(patch)
                    else:            empties.append(patch)

    random.shuffle(xs); random.shuffle(ss); random.shuffle(empties)

    # Ulož pár samostatných vzorků do datasetu (ne montáže)
    for i, im in enumerate(xs[:x_total]):   cv2.imwrite(str(OUT_DS/"X"/f"x_{i:03d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    for i, im in enumerate(ss[:s_total]):   cv2.imwrite(str(OUT_DS/"S"/f"s_{i:03d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    for i, im in enumerate(empties[:e_total]): cv2.imwrite(str(OUT_DS/"empty"/f"e_{i:03d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))

    # Přimíchej „hard X“ na začátek (pokud existují)
    hard_dir = Path("cell_dataset/hard_X")
    if hard_dir.exists():
        hard_x = []
        for p in sorted(hard_dir.glob("*.png")):
            im = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            hard_x.append(cv2.resize(im, PATCH_SIZE, cv2.INTER_AREA))
        xs = hard_x + xs

    # --- VÍCE MOZAIK: atlas_X_1.png, atlas_X_2.png, ... ---
    n_x = save_atlas_batches("X", xs, x_total, x_per_image, OUT_ATLAS)
    n_s = save_atlas_batches("S", ss, s_total, s_per_image, OUT_ATLAS)
    n_e = save_atlas_batches("empty", empties, e_total, e_per_image, OUT_ATLAS)

    print(f"counts → X:{len(xs)}   S:{len(ss)}   empty:{len(empties)}")
    print(f"atlases → X:{n_x}   S:{n_s}   empty:{n_e}")

    tag = "2nd_stage" if use_stage2 else "orig"
    print(f"✅ Atlas hotov v ./atlas/ a vzorky v ./cell_dataset/  (source={tag})")

OUT_DS_CONV = Path("cell_dataset_for_convolution")  # nový dataset pro konvoluci

def _crop_inner_safe(img: np.ndarray, margin_px: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = int(max(0, min(margin_px, (min(h, w) - 1) // 2)))
    if m <= 0:
        return img
    return img[m:h - m, m:w - m].copy()

def _crop_inner_asym(img: np.ndarray, top: int, right: int, bottom: int, left: int) -> np.ndarray:
    """
    Asymetricky ořízne obrázek přesně o daný počet pixelů z každé strany.
    Ořez neomezujeme na h//2 apod.; pouze hlídáme, aby nezmizel celý obsah.
    """
    h, w = img.shape[:2]

    # vypočti nové hranice a ohlídej minimální velikost
    x0 = max(0, left)
    y0 = max(0, top)
    x1 = max(x0 + 2, w - right)   # aspoň 2 pixely zůstanou
    y1 = max(y0 + 2, h - bottom)

    # ochrana proti záporné výšce/šířce
    if x1 <= x0 or y1 <= y0:
        return img.copy()

    return img[y0:y1, x0:x1].copy()

def _center_pad_to_size(img: np.ndarray, out_size: tuple[int, int], fill=255) -> np.ndarray:
    H, W = out_size
    canvas = np.full((H, W, 3), fill, np.uint8)
    h, w = img.shape[:2]
    # pokud je obrázek větší než plátno, zmenšíme s udržením poměru
    if h > H or w > W:
        scale = min(H / h, W / w)
        img = cv2.resize(img, (max(1, int(w*scale)), max(1, int(h*scale))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    y0 = (H - h) // 2; x0 = (W - w) // 2
    canvas[y0:y0+h, x0:x0+w] = img
    return canvas

def atlas_for_convolution(
    margin_px: int = 8,
    patch_size: tuple[int, int] = PATCH_SIZE,
    use_stage2: bool = True,
    limit_per_class: int | None = None,
    pad_instead_of_resize: bool = True,
    debug: bool = False,
    clean_out: bool = False,
    # Nové výchozí ořezy:
    crop_top: int = 8, crop_right: int = 12, crop_bottom: int = 8, crop_left: int = 12,
):

    if clean_out and OUT_DS_CONV.exists():
        shutil.rmtree(OUT_DS_CONV)
    ensure_dir(OUT_DS_CONV / "X"); ensure_dir(OUT_DS_CONV / "S"); ensure_dir(OUT_DS_CONV / "empty")
    if debug:
        ensure_dir(Path("debug_conv"))

    """
    Vyrobí nový dataset pouze z preprocesoru2 (potlačení mřížky + zvýraznění křížků),
    a uloží ho do ./cell_dataset_for_convolution/{X,S,empty}.
    Každý výřez je navíc 'inner-cropnut' o margin_px ze všech stran, aby se odstranily
    případné zbytky mřížky u okrajů. Nakonec je změněn rozměr na patch_size.
    """
    ensure_dir(OUT_DS_CONV / "X")
    ensure_dir(OUT_DS_CONV / "S")
    ensure_dir(OUT_DS_CONV / "empty")

    roi_idx = load_rois()  # grid→row→col→bbox
    saved = {"X": 0, "S": 0, "empty": 0}

    for png in sorted(PAGES_DIR.glob("*.png")):
        stem = png.stem
        gold = load_gold_for_png(stem)
        if not gold:
            continue

        bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        for g in range(1, 6):
            rows = gold.get(g, [])
            if len(rows) != 20 or g not in roi_idx:
                continue

            for r in range(1, 21):
                row = rows[r - 1]
                for c in range(1, 5):
                    # stopky pro volitelný limit
                    if limit_per_class is not None and all(
                        saved[k] >= limit_per_class for k in saved
                    ):
                        break

                    bbox = roi_idx[g][r][c]
                    patch = crop(rgb, bbox)
                    if use_stage2:
                        patch = suppress_grid_and_boost_marks(patch)
                    before = patch.copy()

                    patch = _crop_inner_asym(patch, crop_top, crop_right, crop_bottom, crop_left)

                    if pad_instead_of_resize:
                        patch = _center_pad_to_size(patch, patch_size)  # bez změny měřítka
                    else:
                        patch = cv2.resize(patch, patch_size, interpolation=cv2.INTER_AREA)

                    if debug and saved["X"] + saved["S"] + saved["empty"] < 30:
                        vis_before = cv2.resize(before, patch_size, cv2.INTER_AREA)
                        vis_after = patch.copy()
                        cv2.rectangle(vis_after,
                                      (1, 1), (vis_after.shape[1] - 2, vis_after.shape[0] - 2),
                                      (0, 0, 255), 1)
                        side = np.hstack([vis_before, vis_after])
                        dbg_p = Path("debug_conv") / f"{stem}_g{g}_r{r}_c{c}.png"
                        cv2.imwrite(str(dbg_p), cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
                    label = str(row.get(f"c{c}", "")).upper()
                    if label == "X":
                        sub = "X"
                    elif label == "S":
                        sub = "S"
                    else:
                        sub = "empty"

                    # uložení
                    idx = saved[sub]
                    out_p = OUT_DS_CONV / sub / f"{stem}_g{g}_r{r}_c{c}_{idx:04d}.png"
                    cv2.imwrite(str(out_p), cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
                    saved[sub] += 1

    print(
        f"✅ Dataset pro konvoluci hotový v {OUT_DS_CONV} "
        f"(margin={margin_px}px, stage2={'yes' if use_stage2 else 'no'})"
    )
    print(f"Počty: X={saved['X']}  S={saved['S']}  empty={saved['empty']}")
    return saved

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stage2", action="store_true",
                    help="nevytvářet atlas z 2. stupně (původní preprocessed_pages)")
    ap.add_argument("--make-conv", action="store_true",
                    help="vytvoř cell_dataset_for_convolution (jen z preprocesoru2)")
    ap.add_argument("--conv-margin", type=int, default=8,
                    help="(legacy) symetrický ořez – ignorováno, pokud použiješ crop-*")
    ap.add_argument("--pad-instead-of-resize", action="store_true",
                    help="po ořezu neškálovat, ale vycentrovat do 64×64 s bílým okrajem")
    ap.add_argument("--debug-conv", action="store_true",
                    help="uložit páry před/po do ./debug_conv")
    ap.add_argument("--clean-out", action="store_true",
                    help="před během smazat cell_dataset_for_convolution")

    # asymetrické ořezy (default LR=10, TB=8)
    ap.add_argument("--crop-top", type=int, default=8)
    ap.add_argument("--crop-right", type=int, default=10)
    ap.add_argument("--crop-bottom", type=int, default=8)
    ap.add_argument("--crop-left", type=int, default=10)

    args = ap.parse_args()

    if args.make_conv:
        atlas_for_convolution(
            use_stage2=True,
            pad_instead_of_resize=args.pad_instead_of_resize,
            debug=args.debug_conv,
            clean_out=args.clean_out,
            crop_top=args.crop_top, crop_right=args.crop_right,
            crop_bottom=args.crop_bottom, crop_left=args.crop_left,
        )
    else:
        build_atlas(use_stage2=(not args.no_stage2))


if __name__ == "__main__":
    main()



