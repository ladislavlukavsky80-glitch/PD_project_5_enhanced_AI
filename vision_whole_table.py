# vision_whole_table.py
# Kompletně přepracovaná verze – bez "model view (B)", s odděleným prompt.py.
# Vstup:  preprocessed_pages/*.png
# Výstup: results/<page>.json + results/<page>.csv

import os, json, base64
from pathlib import Path
from datetime import datetime, timedelta
from openai import OpenAI

import cv2
import numpy as np
import pandas as pd
from preprocess import suppress_grid_and_boost_marks
import regex as re



from prompt import system_prompt, instructions_single, tool_schema_emit_table  # ← tvůj prompt.py

# ============== Util ==============

GRID_RE = re.compile(r"^grid(?P<g>\d+)_r(?P<r>\d+)_c(?P<c>\d+)$")

def _read_template_json_for_page(stem: str, templates_dir="templates"):
    """
    Vrátí JSON z templates/<stem>.json (pokud existuje),
    jinak první *_pp.json v templates/ (fallback).
    """
    tdir = Path(templates_dir)
    exact = tdir / f"{stem}.json"
    if exact.exists():
        return json.loads(exact.read_text(encoding="utf-8"))
    # fallback: první *_pp.json
    cand = sorted(tdir.glob("*_pp.json"))
    if not cand:
        return None
    return json.loads(cand[0].read_text(encoding="utf-8"))

def align_payload_to_template(payload: dict, page_stem: str, templates_dir="templates"):
    """
    Vrátí payload s přesně stejným tvarem jako templates/<page_stem>.json:
    - 5 tabulek se stejnými table_id a pořadím,
    - 20 řádků na tabulku v pořadí 24..5,
    - doplněné chybějící 'c1..c4' prázdným řetězcem,
    - date: vezme z Vision, když je validní YYYY-MM-DD, jinak z template.
    """
    tmpl = _read_template_json_for_page(page_stem, templates_dir)
    if not tmpl:
        return payload  # nemáme k čemu zarovnat, nech původní

    # indexuj naše výsledky: tab_id -> hour -> (c1..c4)
    ours = {}
    for t in payload.get("tables", []):
        tab_id = int(t.get("table_id", 0))
        rows = t.get("rows", [])
        hrmap = {}
        for r in rows:
            hr = r.get("hour")
            if isinstance(hr, int):
                hrmap[hr] = {
                    "c1": str(r.get("c1","")),
                    "c2": str(r.get("c2","")),
                    "c3": str(r.get("c3","")),
                    "c4": str(r.get("c4","")),
                }
        # uložíme i date (pro pozdější volbu)
        ours[tab_id] = {"rows": hrmap, "date": str(t.get("date",""))}

    # slož nový seznam tabulek přesně podle šablony
    out_tabs = []
    tmpl_tabs = sorted(tmpl.get("tables", []), key=lambda x: int(x.get("table_id", 0)))
    for T in tmpl_tabs:
        tab_id = int(T.get("table_id", 0))
        tmpl_rows = T.get("rows", [])
        # fallback pořadí hodin (kdyby v šabloně chyběly): 24..5
        tmpl_hours = [r.get("hour") for r in tmpl_rows] if tmpl_rows else list(range(24,4,-1))

        # vyber naše hodnoty podle hodin; co chybí, doplň ""
        my = ours.get(tab_id, {"rows": {}, "date": ""})
        new_rows = []
        for h in tmpl_hours:
            v = my["rows"].get(h, {"c1":"", "c2":"", "c3":"", "c4":""})
            new_rows.append({"hour": int(h), "c1": v["c1"], "c2": v["c2"], "c3": v["c3"], "c4": v["c4"]})

        # zvol date: pokud naše je validní YYYY-MM-DD, použij ji; jinak šablonové
        my_date = str(my.get("date","")).strip()
        try:
            if my_date:
                datetime.strptime(my_date, "%Y-%m-%d")
                date_out = my_date
            else:
                raise ValueError()
        except Exception:
            date_out = str(T.get("date",""))

        out_tabs.append({"table_id": tab_id, "rows": new_rows, "date": date_out})

    return {"tables": out_tabs}



def load_rois_from_json(rois_json="config/rois.json"):
    data = json.loads(Path(rois_json).read_text(encoding="utf-8"))
    idx = {}
    for r in data["rois"]:
        m = GRID_RE.match(r["name"])
        if not m:  # přeskoč ne-grid položky (datum atp.)
            continue
        g = int(m.group("g")); rr = int(m.group("r")); cc = int(m.group("c"))
        idx.setdefault(g, {}).setdefault(rr, {})[cc] = r["bbox"]
    return idx

def crop_bbox(img_rgb, bbox):
    x, y, w, h = bbox
    H, W = img_rgb.shape[:2]
    x = max(0, min(W-1, x)); y = max(0, min(H-1, y))
    w = max(1, min(W-x, w)); h = max(1, min(H-y, h))
    return img_rgb[y:y+h, x:x+w].copy()

def crop_inner_asym(img, top, right, bottom, left):
    # přesně jako v atlasu – ořež z každé strany pevný počet px
    h, w = img.shape[:2]
    x0 = max(0, left); y0 = max(0, top)
    x1 = max(x0 + 2, w - right)
    y1 = max(y0 + 2, h - bottom)
    if x1 <= x0 or y1 <= y0:
        return img.copy()
    return img[y0:y1, x0:x1].copy()


def b64_from_file(path: Path) -> str:
    data = path.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('utf-8')}"

def b64_from_rgb(img_rgb) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encode failed")
    return f"data:image/png;base64,{base64.b64encode(buf).decode('utf-8')}"

def safe_load_tool_arguments(args_raw):
    if isinstance(args_raw, dict):
        return args_raw
    s = str(args_raw).strip()
    if s.startswith("```"):
        s = s.strip("`").split("\n", 1)[-1]
    # 1) direct
    try:
        return json.loads(s)
    except Exception:
        pass
    # 2) trim after last }
    last = s.rfind("}")
    if last != -1:
        try:
            return json.loads(s[:last+1])
        except Exception:
            pass
    # 3) lenient unicode clean
    s2 = s.encode("utf-8", "ignore").decode("utf-8", "ignore")
    last = s2.rfind("}")
    if last != -1:
        s2 = s2[:last+1]
    return json.loads(s2)

# ============== Atlas ==============

def build_atlas_msgs(atlas_dir: Path = Path("atlas")) -> list:
    msgs = []
    if not atlas_dir.exists():
        return msgs
    for cls in ("X", "S", "empty"):
        # původní jeden soubor necháme, ale přidáme i více souborů s indexy
        files = sorted(atlas_dir.glob(f"atlas_{cls}*.png"))  # atlas_X.png, atlas_X_1.png, atlas_X_2.png...
        for p in files:
            msgs.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Examples of '{cls}' cells (mosaic)."},
                    {"type": "image_url", "image_url": {"url": b64_from_file(p)}},
                ],
            })
    # volitelně i hard-X mozaika
    hard = atlas_dir / "atlas_hard_X.png"
    if hard.exists():
        msgs.append({
            "role": "user",
            "content": [
                {"type": "text", "text": "Challenging/weak 'X' examples (hard cases)."},
                {"type": "image_url", "image_url": {"url": b64_from_file(hard)}},
            ],
        })
    return msgs

# ============== Šablony / Skeleton hodin ==============

def _infer_20_hours(seq):
    # normalizace na přesně 20 hodnot z intervalu 5..24
    hrs = [int(x) for x in seq if (isinstance(x, (int, float)) or str(x).isdigit())]
    if not hrs:
        return list(range(24, 4, -1))
    if len(hrs) > 20:
        return hrs[:20]
    if len(hrs) < 20:
        up = len(hrs) >= 2 and hrs[1] > hrs[0]
        cur = hrs[-1]
        while len(hrs) < 20:
            cur = cur + 1 if up else cur - 1
            cur = min(24, max(5, cur))
            if hrs and cur == hrs[-1]:
                break
            hrs.append(cur)
    return hrs[:20]

def skeleton_hours_from_template(template_hint="templates"):
    """
    Získá 5×20hodinový skeleton z prvního *_pp.json v templates/.
    Pokud nic nenajde, vrátí 5× (24..5).
    """
    hint = Path(template_hint)
    tmpl_dir = hint if hint.is_dir() else Path("templates")
    js = sorted(tmpl_dir.glob("*_pp.json"))
    if not js:
        return [list(range(24,4,-1)) for _ in range(5)]
    data = json.loads(js[0].read_text(encoding="utf-8"))
    tabs = sorted(data.get("tables", []), key=lambda t: t.get("table_id", 0))
    hours = []
    for t in tabs[:5]:
        seq = [r.get("hour") for r in t.get("rows", [])]
        hours.append(_infer_20_hours(seq))
    while len(hours) < 5:
        hours.append(list(range(24,4,-1)))
    return hours[:5]

# ============== Řez stránky na proužky ==============

def split_into_strips(img_path: Path, n=5, side_pad=0):
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    w = W // n
    strips = []
    for i in range(n):
        x0 = max(0, i*w - side_pad)
        x1 = W if i == n-1 else min(W, (i+1)*w + side_pad)
        strips.append((rgb[:, x0:x1].copy(), x0, x1))
    return strips

# ============== Detekce hran sloupců (reálná mříž) ==============

def _project_grad_x(strip_rgb):
    g = cv2.cvtColor(strip_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5,5), 0)
    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    prof = np.abs(sx).sum(axis=0).astype(np.float32)
    prof = cv2.GaussianBlur(prof.reshape(1,-1), (1, 51), 0).ravel()
    prof -= prof.min()
    denom = prof.max() - prof.min() + 1e-6
    return prof / denom

def _pick_peaks(prof, num=5, min_dist_frac=0.12, thr_frac=0.35):
    w = len(prof)
    min_dist = max(6, int(min_dist_frac * w))
    thr = thr_frac * float(prof.max())
    cand = []
    for i in range(2, w-2):
        v = prof[i]
        if v < thr:
            continue
        if v > prof[i-1] and v >= prof[i+1] and v > prof[i-2] and v >= prof[i+2]:
            cand.append((v, i))
    cand.sort(reverse=True)
    peaks = []
    for v, i in cand:
        if all(abs(i - p) >= min_dist for p in peaks):
            peaks.append(i)
        if len(peaks) == num: break
    return sorted(peaks)

def edges_from_image(strip_rgb):
    """
    Vrátí 6 x-hran (0..w) pro 5 sloupců [x0=0, x1..x4, x5=w].
    """
    h, w = strip_rgb.shape[:2]
    peaks = _pick_peaks(_project_grad_x(strip_rgb), num=5, min_dist_frac=0.12, thr_frac=0.35)
    if len(peaks) < 5:
        # fallback – rovnoměrně
        peaks = [int(round((k+1)*w/6.0)) for k in range(5)]
    elif len(peaks) > 5:
        peaks = sorted(peaks)[:5]
    edges = [0] + [int(x) for x in peaks] + [w]
    edges = [max(0, min(w, e)) for e in edges]
    edges = sorted(list(dict.fromkeys(edges)))
    while len(edges) < 6:
        edges = [int(round(k * w/5.0)) for k in range(6)]
    edges[0] = 0
    edges[-1] = w
    return edges

def make_precise_grid_guide(strip_rgb, hours_list,
                            band_alpha=0.18, h_margin_frac=0.01,
                            line_color=(60,160,255), vline_color=(60,200,120),
                            txt_color=(40,200,80)):
    h, w = strip_rgb.shape[:2]
    guide = strip_rgb.copy()
    top = int(round(h_margin_frac * h))
    bottom = h - top
    row_edges = [ int(round(top + r*(bottom-top)/20.0)) for r in range(21) ]
    centers = [ (row_edges[r] + row_edges[r+1])//2 for r in range(20) ]
    col_edges = edges_from_image(strip_rgb)

    band = guide.copy()
    for r in range(20):
        if r % 2 == 1:
            y0, y1 = row_edges[r], row_edges[r+1]
            cv2.rectangle(band, (0, y0), (w-1, y1-1), (0,0,0), -1)
    guide = cv2.addWeighted(guide, 1.0, band, band_alpha, 0.0)

    for y in row_edges:
        cv2.line(guide, (0, y), (w-1, y), line_color, 1, cv2.LINE_AA)
    for x in col_edges[1:-1]:
        cv2.line(guide, (x, 0), (x, h-1), vline_color, 1, cv2.LINE_AA)

    x_left, x_time_right = col_edges[0], col_edges[1]
    x_text = x_left + int(0.07 * (x_time_right - x_left))
    for r, hour in enumerate(hours_list):
        y = centers[r] + 6
        cv2.putText(guide, str(hour), (x_text, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_color, 1, cv2.LINE_AA)
    return guide

# ============== Zarovnání, opravy ==============

def align_rows_to_skeleton(pred_rows, target_hours):
    by_hour = {}
    for r in pred_rows:
        h = r.get("hour")
        if isinstance(h, int):
            by_hour[h] = [r.get("c1",""), r.get("c2",""), r.get("c3",""), r.get("c4","")]
    out = []
    for h in target_hours:
        if h in by_hour:
            c1,c2,c3,c4 = by_hour[h]
        else:
            c1=c2=c3=c4 = ""
        out.append({"hour": h, "c1": c1, "c2": c2, "c3": c3, "c4": c4})
    return out

def _row_edges(h, top_frac=0.01):
    top = int(round(top_frac * h))
    bot = h - top
    return [int(round(top + r*(bot-top)/20.0)) for r in range(21)]

def energy_maps(strip_rgb, col_edges=None):
    """
    Vrátí dvojici (Ediag, Eax) tvaru (20,4)...
    """
    h, w = strip_rgb.shape[:2]
    if col_edges is None:
        col_edges = edges_from_image(strip_rgb)
    r_edges = _row_edges(h, top_frac=0.01)

    gray = cv2.cvtColor(strip_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    Gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    Gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    # Diagonální směry
    c45, s45  = np.cos(np.deg2rad(45)),  np.sin(np.deg2rad(45))
    c135,s135 = np.cos(np.deg2rad(135)), np.sin(np.deg2rad(135))
    R45  = np.abs(c45*Gx + s45*Gy)
    R135 = np.abs(c135*Gx + s135*Gy)
    Rdiag = np.maximum(R45, R135)

    Rax = np.abs(Gx) + np.abs(Gy)  # „ne-diagonální“ indikátor (mřížka, rovné tahy)

    Ediag = np.zeros((20,4), dtype=np.float32)
    Eax   = np.zeros((20,4), dtype=np.float32)

    for r in range(20):
        y0, y1 = r_edges[r], r_edges[r+1]
        for j in range(4):  # c1..c4 -> edges[1]..edges[5]
            x0, x1 = col_edges[j+1], col_edges[j+2]

            # vnitřní inset
            w_in = x1 - x0
            h_in = y1 - y0
            ix = max(1, int(0.08 * w_in))  # 8 % šířky
            iy = max(1, int(0.05 * h_in))  # 5 % výšky
            xx0 = x0 + ix; xx1 = x1 - ix
            yy0 = y0 + iy; yy1 = y1 - iy

            if yy1 > yy0 and xx1 > xx0:
                Ediag[r, j] = float(Rdiag[yy0:yy1, xx0:xx1].sum())
                Eax[r, j]   = float(Rax  [yy0:yy1, xx0:xx1].sum())

    # normalizace po řádcích (aby prahy byly relativní k řádku)
    def _row_norm(M):
        S = M.sum(axis=1, keepdims=True) + 1e-6
        return M / S

    if col_edges is None:
        col_edges = edges_from_image(strip_rgb)
    return _row_norm(Ediag), _row_norm(Eax)

def refine_with_energy(strip_rgb, rows,
                       low=0.12, high=0.55,
                       alpha=0.8,   # pro degradaci: Ediag < low nebo Ediag < alpha*Eax
                       beta=1.25,    # pro povýšení: Ediag > beta*Eax
                       margin=0.08   # pro povýšení: Ediag o margin > druhé nejvyšší v řádku
                       ):
    """
    Konzervativní hybrid:
      - Degraduj X/S -> "" pokud (Ediag < low) NEBO (Ediag < alpha*Eax).
      - Povýš "" -> X pokud (Ediag > high) A současně (Ediag > beta*Eax)
        A současně je buňka jasný vítěz v řádku (o 'margin' nad 2. nejlepší).
      - 'S' necháváme jen pokud není slabá (stejné podmínky jako pro X).
    Pozn.: Ediag, Eax jsou po řádcích normalizovány do ~[0,1].
    """
    Ediag, Eax = energy_maps(strip_rgb)   # (20,4), (20,4)
    out = []
    for r_idx, r in enumerate(rows):
        # pořadí sloupců podle Ediag (pro určení jasného vítěze v řádku)
        row_vals = Ediag[r_idx, :]
        order = np.argsort(row_vals)[::-1]  # desc
        top1 = row_vals[order[0]]
        top2 = row_vals[order[1]] if len(order) > 1 else 0.0

        newr = {"hour": r["hour"], "c1": r["c1"], "c2": r["c2"], "c3": r["c3"], "c4": r["c4"]}
        for j, k in enumerate(("c1","c2","c3","c4")):
            v  = str(r.get(k, "")).upper()
            ed = float(Ediag[r_idx, j])
            ea = float(Eax  [r_idx, j])

            # degradace X/S -> ""
            if v in ("X","S"):
                if (ed < low) or (ed < alpha * max(ea, 1e-9)):
                    newr[k] = ""
                    continue

            # povýšení "" -> X (velmi opatrně)
            if v == "":
                if (ed > high) and (ed > beta * max(ea, 1e-9)) and (ed >= top2 + margin):
                    newr[k] = "X"
                    continue

            # S ponech: jen když není slabá (už ošetřeno výše); jinak nech hodnotu
            newr[k] = v if v in ("","X","S","?") else ""
        out.append(newr)
    return out



def _marks_from_rows(rows):
    M = np.zeros((len(rows), 4), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, k in enumerate(("c1","c2","c3","c4")):
            v = str(r.get(k,"")).upper()
            M[i, j] = 1.0 if v in ("X","S") else 0.0
    return M

def estimate_column_shift(strip_rgb, rows_from_vision, min_improve=0.10, min_gain_abs=2.0):
    """
    Vrátí k ∈ {-2,-1,0,+1,+2} podle shody diagonální energie (Ediag) vs. M (značky).
    """
    Ediag, _ = energy_maps(strip_rgb)      # <-- změna: použij novou funkci
    E = Ediag                              # alias pro čitelnost dál
    M = _marks_from_rows(rows_from_vision)
    if M.sum() < 3:
        return 0

    def score(shift):
        s = 0.0
        for j in range(4):
            jj = j + shift
            if 0 <= jj < 4:
                s += float((M[:, j] * E[:, jj]).sum())
        return s

    s0 = score(0)
    best_k, best_s = 0, s0
    for k in (-2, -1, 1, 2):
        sk = score(k)
        if sk > best_s:
            best_k, best_s = k, sk
    if best_k != 0 and (best_s >= s0 * (1.0 + min_improve)) and ((best_s - s0) >= min_gain_abs):
        return best_k
    return 0

def apply_column_shift(rows, k):
    if k == 0: return rows
    out = []
    for r in rows:
        vals = [("" if r.get(k)=="?" else r.get(k,"")) for k in ("c1","c2","c3","c4")]
        new = ["","","",""]
        for j, v in enumerate(vals):
            jj = j + k
            if 0 <= jj < 4:
                new[jj] = v
        out.append({"hour": r.get("hour"),
                    "c1": new[0], "c2": new[1], "c3": new[2], "c4": new[3]})
    return out

def fill_uncertain_cells(rows):
    if not rows: return rows
    cols = ("c1","c2","c3","c4")
    n = len(rows)
    for k in cols:
        for i in range(1, n-1):
            if rows[i].get(k) == "?":
                left, right = rows[i-1].get(k,""), rows[i+1].get(k,"")
                if left == "X" and right == "X": rows[i][k] = "X"
                if left == "S" and right == "S": rows[i][k] = "S"
    for r in rows:
        for k in cols:
            if r.get(k) == "?":
                r[k] = ""
    return rows

# ============== Datumová logika ==============

def normalize_date_guess(date_str, fallback=None):
    if not date_str:
        return fallback
    s = date_str.strip()
    if '@' not in s:
        try:
            datetime.strptime(s, "%Y-%m-%d")
            return s
        except Exception:
            pass
        try:
            md = datetime.strptime(s, "%m-%d")
            if isinstance(fallback, datetime):
                return f"{fallback.year}-{md.strftime('%m-%d')}"
        except Exception:
            pass
    return fallback

def fix_dates_sequence(tables):
    first_valid = None
    for t in tables:
        d = t.get("date","")
        if d and '@' not in d:
            try:
                first_valid = datetime.strptime(d, "%Y-%m-%d")
                break
            except Exception:
                pass
    if first_valid is None:
        return tables
    cur = first_valid; started = False
    for t in tables:
        d = t.get("date","")
        if not started and d and '@' not in d:
            try:
                cur = datetime.strptime(d, "%Y-%m-%d")
            except Exception:
                try:
                    md = datetime.strptime(d, "%m-%d")
                    t["date"] = f"{cur.year}-{md.strftime('%m-%d')}"
                except Exception:
                    pass
            started = True
        else:
            if started:
                cur = cur + timedelta(days=1)
            t["date"] = normalize_date_guess(d, cur.strftime("%Y-%m-%d"))
            started = True
    return tables

def adaptive_refine_with_energy(strip_rgb, rows,
                                p_low=0.25,
                                p_high=0.78,   # ↓ bylo 0.70
                                alpha=1.05,    # ↓ bylo 0.95 – povolí i slabší diag. vůči axiální
                                margin=0.1,   # ↓ bylo 0.06
                                abs_min=0.26,  # ↓ bylo 0.26 – pustí slabší tahy
                                beta=1.4,     # ↓ bylo 1.35 – méně přísné porovnání diag > ax
                                col_edges=None):
    Ediag, Eax = energy_maps(strip_rgb, col_edges=col_edges)
    out = []
    for r_idx, r in enumerate(rows):
        row_d = Ediag[r_idx, :]
        row_a = Eax[r_idx, :]

        low  = float(np.quantile(row_d, p_low))
        high = float(np.quantile(row_d, p_high))
        mean = float(row_d.mean())

        order = np.argsort(row_d)[::-1]
        top1 = float(row_d[order[0]])
        top2 = float(row_d[order[1]]) if len(order) > 1 else 0.0

        newr = {"hour": r["hour"], "c1": r["c1"], "c2": r["c2"], "c3": r["c3"], "c4": r["c4"]}
        promoted_this_row = 0

        for j, k in enumerate(("c1","c2","c3","c4")):
            v  = str(r.get(k, "")).upper()
            ed = float(row_d[j]); ea = float(row_a[j])

            # degradace X/S -> ""
            if v in ("X","S"):
                if (ed < low) or (ed < alpha * max(ea, 1e-9)):
                    newr[k] = ""
                    continue

            # povýšení "" -> X (opatrně, max 1x na řádek)
            if v == "" and promoted_this_row == 0:
                cond = (
                    (ed >= high) and
                    (ed >= mean + 0.10) and            # nad průměr řádku
                    (ed >= top2 + margin) and          # jasný vítěz
                    (ed >= abs_min) and                # minimální absolutní síla
                    (ed >= beta * max(ea, 1e-9))       # diagonála > axiální
                )
                if cond:
                    newr[k] = "X"
                    promoted_this_row = 1
                    continue

            newr[k] = v if v in ("","X","S","?") else ""
        out.append(newr)
    return out




# ============== Vision – jeden obrázek ==============

def load_template_pairs(templates_dir: Path, max_examples=3):
    items = []
    for p in sorted(Path(templates_dir).glob("*_pp.png")):
        j = p.with_suffix(".json")
        if not j.exists():
            continue
        try:
            jr = json.loads(j.read_text(encoding="utf-8"))
            orig = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            items.append({"orig_rgb": orig, "json": jr})
        except Exception:
            pass
        if len(items) >= max_examples:
            break
    return items

def fewshot_for_strip(examples, strip_index, side_pad=0, rows_limit=12):
    out = []
    for ex in examples:
        H, W = ex["orig_rgb"].shape[:2]
        w = W // 5; i = strip_index - 1
        x0 = max(0, i*w - side_pad); x1 = W if i == 4 else min(W, (i+1)*w + side_pad)
        A = ex["orig_rgb"][:, x0:x1]
        tab = next((t for t in ex["json"]["tables"] if t.get("table_id")==strip_index), None)
        if not tab:
            continue
        rows = tab["rows"][:rows_limit]
        fs = {"date": tab.get("date",""), "rows": rows}
        out.append({
            "b64A": b64_from_rgb(A),
            "json_str": json.dumps(fs, separators=(",",":"))
        })
    return out

def crop_cell_from_strip(strip_rgb, row_idx, col_idx, col_edges=None):
    """
    Vrátí RGB výřez jedné buňky (row_idx 0..19, col_idx 0..3) ze strip_rgb.
    Okraje řádků počítáme stejně jako v energy_maps (top_frac=0.01) + malý inset.
    """
    h, w = strip_rgb.shape[:2]
    if col_edges is None:
        col_edges = edges_from_image(strip_rgb)
    r_edges = _row_edges(h, top_frac=0.01)
    y0, y1 = r_edges[row_idx], r_edges[row_idx+1]
    x0, x1 = col_edges[col_idx+1], col_edges[col_idx+2]
    # vnitřní inset (stejný jako v energy_maps)
    ix = max(1, int(0.08*(x1-x0))); iy = max(1, int(0.05*(y1-y0)))
    xx0, xx1 = x0+ix, x1-ix
    yy0, yy1 = y0+iy, y1-iy
    if yy1<=yy0 or xx1<=xx0: return None
    return strip_rgb[yy0:yy1, xx0:xx1].copy()

def vision_check_single_cell(client, cell_rgb_b64):
    # jen X vs empty – S nezvažuj!
    sys = "Classify a single cell strictly as 'X' (cross) or 'empty'. Return only 'X' or 'empty'."
    messages = [
        {"role":"system","content":sys},
        {"role":"user","content":[
            {"type":"text","text":"Decide: X or empty (no prose)."},
            {"type":"image_url","image_url":{"url":cell_rgb_b64}},
        ]},
    ]
    resp = client.chat.completions.create(model="gpt-4o", temperature=0, max_tokens=5, messages=messages)
    txt = (resp.choices[0].message.content or "").strip().upper()
    return "X" if "X" in txt else ""

def run_vision_on_image(img_path: Path, template_img: Path, template_csv: Path):
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # načti stránku a rozřež
    strips = split_into_strips(img_path, n=5, side_pad=0)
    hours_5 = skeleton_hours_from_template("templates")
    atlas_msgs = build_atlas_msgs(Path("atlas"))

    if not atlas_msgs:
        print(
            "[WARN] Atlas mosaics not found (atlas_X.png / atlas_S.png / atlas_empty.png). Vision runs without prototypes.")
    else:
        print(f"[Vision] Atlas loaded: {len(atlas_msgs)} prototype message(s).")

    tables = []
    tmpl_examples = load_template_pairs(Path("templates"), max_examples=3)
    for i, (strip_rgb, _x0, _x1) in enumerate(strips, start=1):
        # 1) Připrav obrazy
        strip_big_orig = cv2.resize(strip_rgb, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        strip_big_proc = suppress_grid_and_boost_marks(strip_big_orig)  # A = processed
        guide_big = make_precise_grid_guide(strip_big_orig, hours_5[i - 1])  # C = overlay z orig
        col_edges = edges_from_image(strip_big_orig)  # hrany z orig

        b64A = b64_from_rgb(strip_big_proc)
        b64C = b64_from_rgb(guide_big)

        # 2) few-shot ukázky pro daný proužek
        fs_msgs = []
        for fs in fewshot_for_strip(tmpl_examples, i, rows_limit=12):
            fs_msgs += [
                {"role": "user", "content": [
                    {"type": "text",
                     "text": "Example of the SAME grid layout (Image A) and the expected JSON (partial)."},
                    {"type": "image_url", "image_url": {"url": fs["b64A"]}},
                ]},
                {"role": "assistant", "content": fs["json_str"]},
            ]

        # 3) Vision volání
        messages = [
            {"role": "system", "content": system_prompt()},
            *fs_msgs,
            *atlas_msgs,
            {"role": "user", "content": [
                {"type": "text", "text": instructions_single()},
                {"type": "image_url", "image_url": {"url": b64A}},
                {"type": "image_url", "image_url": {"url": b64C}},
            ]},
        ]
        resp = client.chat.completions.create(
            model="gpt-4o",
            temperature=0,
            max_tokens=700,
            tools=tool_schema_emit_table(),
            tool_choice={"type": "function", "function": {"name": "emit_table"}},
            messages=messages,
        )
        tcalls = getattr(resp.choices[0].message, "tool_calls", None) or []
        if not tcalls:
            raise RuntimeError("Model did not call the function for a strip.")
        payload = safe_load_tool_arguments(tcalls[0].function.arguments)

        # 4) Post-processing výstupu
        rows = align_rows_to_skeleton(payload.get("rows", []), hours_5[i - 1])

        try:
            # posun sloupců hodnotíme na processed obrazu (diagonální energie)
            kshift = estimate_column_shift(strip_big_proc, rows)
            if kshift != 0:
                rows = apply_column_shift(rows, kshift)
        except Exception:
            pass

        rows = fill_uncertain_cells(rows)
        rows = adaptive_refine_with_energy(strip_big_proc, rows, col_edges=col_edges)
        rows = thin_isolated_marks(rows, strip_big_proc, ed_thresh=0.22, col_edges=col_edges)
        rows = demote_weak_S(rows, strip_big_proc, col_edges=col_edges,
                             ax_min=0.36, xdiag_max=0.30, area_min=0.008)

        # ---- Re-check jen pro podezřelé prázdné buňky (FN kandidáti) ----
        Ediag, _ = energy_maps(strip_big_proc, col_edges=col_edges)
        # vyber top kandidáty mezi prázdnými: vysoké Ediag a Vision dal ""
        cand = []
        for r_idx, r in enumerate(rows):
            for j, key in enumerate(("c1", "c2", "c3", "c4")):
                if r[key] == "" and Ediag[r_idx, j] >= np.quantile(Ediag[r_idx, :], 0.80):
                    cand.append((Ediag[r_idx, j], r_idx, j))
        # omezíme počet, aby to bylo levné
        cand.sort(reverse=True)
        cand = cand[:8]  # max 8 buněk na proužek

        for _, r_idx, j in cand:
            cell = crop_cell_from_strip(strip_big_proc, r_idx, j, col_edges=col_edges)
            if cell is None: continue

            # rychlý spektrální i Hough filtr – jasné křížky rovnou potvrď
            if x_score_fft(cell) >= 0.28 and is_x_hough(cell):
                rows[r_idx][("c1", "c2", "c3", "c4")[j]] = "X"
                continue  # Vision už netřeba

            # jinak zkus mini-Vision (jen X/empty)
            b64_cell = b64_from_rgb(cell)
            cls = vision_check_single_cell(client, b64_cell)
            if cls == "X":
                rows[r_idx][("c1", "c2", "c3", "c4")[j]] = "X"

        tables.append({"table_id": i, "rows": rows, "date": payload.get("date", "")})

    res = {"tables": fix_dates_sequence(tables)}
    res = align_payload_to_template(res, page_stem=Path(img_path).stem, templates_dir="templates")
    return res

def thin_isolated_marks(rows, strip_rgb, ed_thresh=0.20, col_edges=None):
    Ediag, _ = energy_maps(strip_rgb, col_edges=col_edges)
    out = []
    for i, r in enumerate(rows):
        newr = {"hour": r["hour"], "c1": r["c1"], "c2": r["c2"], "c3": r["c3"], "c4": r["c4"]}
        for j, k in enumerate(("c1","c2","c3","c4")):
            v = str(r.get(k, "")).upper()
            if v in ("X","S"):
                up   = (i>0   and str(rows[i-1].get(k,"")).upper() in ("X","S"))
                down = (i<19 and str(rows[i+1].get(k,"")).upper() in ("X","S"))
                if not (up or down) and float(Ediag[i, j]) < ed_thresh:
                    newr[k] = ""  # osamělý slabý zásah → pryč
        out.append(newr)
    return out

def demote_weak_S(rows, strip_rgb, col_edges=None, ax_min=0.30, xdiag_max=0.35, area_min=0.006):
    """
    Sníží 'S' na prázdno, když:
      - axiální energie (|Gx|+|Gy|) je nízká (pod ax_min z [0..1] po řádkové normalizaci),
      - NEBO je výrazná diagonální energie (xdiag_max) – tj. spíš křížek/šum,
      - NEBO je plocha inkoustu v buňce příliš malá (< area_min).
    """
    Ediag, Eax = energy_maps(strip_rgb, col_edges=col_edges)
    out = []
    for i, r in enumerate(rows):
        newr = {"hour": r["hour"], "c1": r["c1"], "c2": r["c2"], "c3": r["c3"], "c4": r["c4"]}
        for j, k in enumerate(("c1","c2","c3","c4")):
            if str(r.get(k,"")).upper() == "S":
                ed = float(Ediag[i, j]); ea = float(Eax[i, j])
                # hrubý odhad "plochy" inkoustu
                cell = crop_cell_from_strip(strip_rgb, i, j, col_edges=col_edges)
                if cell is None:
                    newr[k] = ""
                    continue
                g = cv2.cvtColor(cell, cv2.COLOR_RGB2GRAY)
                thr = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
                ink_ratio = (thr > 0).mean()
                if (ea < ax_min) or (ed > xdiag_max) or (ink_ratio < area_min):
                    newr[k] = ""   # slabé/šikmé/mini -> není to dobré "S"
        out.append(newr)
    return out

# ============== Export CSV/JSON ==============

def tables_to_csv_like_template(tables: list, out_csv: Path):
    labels = ["Datum", "Mimovolní pohyby", "Dobrá hybnost",
              "Ne zcela dobrá hybnost", "Třesová ztuhlost, zpomalenost"]
    data_rows = []
    max_len = max(len(t["rows"]) for t in tables)
    for r in range(max_len + 2):  # +2: date + header
        row = []
        for t in tables:
            if r < len(t["rows"]):
                rr = t["rows"][r]
                row += [str(rr["hour"]), rr["c1"], rr["c2"], rr["c3"], rr["c4"]]
            elif r == max_len:
                row += [t.get("date",""), "", "", "", ""]
            else:
                row += labels
        data_rows.append(row)

    cols = []
    for i in range(5):
        cols += [f"24{'' if i==0 else f'.{i}'}"] + [f"Unnamed: {i*5 + j}" for j in range(1,5)]

    df = pd.DataFrame(data_rows, columns=cols[:len(data_rows[0])])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, sep=";", index=False, encoding="cp1250")

def x_score_fft(cell_rgb, angle_tol_deg=18, dc_exclude=0.10):
    """
    Vrátí skóre ∈ [0,1] – poměr energie v diagonálních klínech (±45°)
    vůči celkové energii ve spektru (bez okolí DC).
    """
    g = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (64,64), interpolation=cv2.INTER_AREA)
    # Hann okno (menší leakage)
    win = np.outer(np.hanning(64), np.hanning(64)).astype(np.float32)
    F  = np.fft.fftshift(np.fft.fft2(g * win))
    M  = np.abs(F).astype(np.float32)
    H, W = M.shape
    cy, cx = H//2, W//2

    # úhlová mapa
    yy, xx = np.indices(M.shape)
    ang = (np.rad2deg(np.arctan2(yy-cy, xx-cx)) + 360.0) % 180.0  # 0..180
    rad = np.hypot(xx-cx, yy-cy) / (max(H,W)/2.0)

    # masky pro ±45° klíny a vyloučení nízkých kmitočtů (dc_exclude)
    tol = float(angle_tol_deg)
    m1 = (np.abs(ang - 45.0)  <= tol)
    m2 = (np.abs(ang - 135.0) <= tol)
    hi = (rad >= dc_exclude)

    diag_mask = (m1 | m2) & hi
    all_mask  = hi

    diag_E = float(M[diag_mask].sum())
    all_E  = float(M[all_mask].sum()) + 1e-6
    return max(0.0, min(1.0, diag_E / all_E))

def is_x_hough(cell_rgb, min_len_frac=0.45, angle_tol_deg=20, center_tol_frac=0.18):
    g = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (3,3), 0)
    e = cv2.Canny(g, 40, 110)
    H, W = e.shape
    lines = cv2.HoughLinesP(e, 1, np.deg2rad(1), threshold=10,
                            minLineLength=int(min(H,W)*min_len_frac),
                            maxLineGap=3)
    if lines is None or len(lines) < 2: return False
    cx, cy = W/2.0, H/2.0
    def ang(x1,y1,x2,y2):
        a = np.rad2deg(np.arctan2(y2-y1, x2-x1)) % 180.0
        return 180-a if a>90 else a
    def mid(x1,y1,x2,y2): return ((x1+x2)/2.0, (y1+y2)/2.0)
    cand = []
    for l in lines[:,0,:]:
        x1,y1,x2,y2 = map(float,l)
        a = ang(x1,y1,x2,y2)
        if min(abs(a-45),abs(a-135)) <= angle_tol_deg:
            mx,my = mid(x1,y1,x2,y2)
            if abs(mx-cx) <= center_tol_frac*W and abs(my-cy) <= center_tol_frac*H:
                cand.append((a,(x1,y1,x2,y2)))
    if len(cand) < 2: return False
    # aspoň dva diagonálně odlišné směry
    cand.sort(key=lambda t:t[0])
    return any(abs(cand[i][0]-cand[j][0])>=(90-angle_tol_deg) for i in range(len(cand)) for j in range(i+1,len(cand)))

# ============== Batch runner ==============

def process_folder(
        in_dir="preprocessed_pages",
        template_img="templates/IPDdiaries_scan_p01_pp.png",
        template_csv="templates/IPDdiaries_scan_p01_pp.json",
        out_dir="results"
):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    template_img = Path(template_img)
    template_csv = Path(template_csv)

    out_dir.mkdir(parents=True, exist_ok=True)
    pngs = sorted(in_dir.glob("*.png"))

    print(f"[Vision] INPUT DIR : {in_dir.resolve()}")
    print(f"[Vision] OUTPUT DIR: {out_dir.resolve()}")
    print(f"[Vision] Found {len(pngs)} PNG file(s).")

    if not pngs:
        raise FileNotFoundError(f"No PNG files found in: {in_dir.resolve()}")

    for p in pngs:
        print(f"[Vision] {p.name} ...")
        payload = run_vision_on_image(p, template_img, template_csv)
        # JSON
        (out_dir / (p.stem + ".json")).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # CSV
        tables_to_csv_like_template(payload["tables"], out_dir / (p.stem + ".csv"))
        print(f"  -> saved: {p.stem}.json, {p.stem}.csv")

# --- přidej k importům nahoře ---
from prompt_for_dates import system_prompt as sys_date, instructions_single as instr_date, tool_schema_emit_date
# konvoluce
import glob

# ============== NEW: načtení konvoluční banky šablon ==============
def _to_gray_f32(img_rgb):
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.normalize(g.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    return g

def _to_edges_f32(img_rgb):
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (3,3), 0)
    e = cv2.Canny(g, 40, 110).astype(np.float32) / 255.0
    return e

def load_conv_bank(ds_dir="cell_dataset_for_convolution", max_per_class=None, target_size=(64,64)):
    ds = Path(ds_dir)
    bank, names, bank_edges = {}, {}, {}
    for cls in ("X","S","empty"):
        files = sorted(glob.glob(str(ds/cls/"*.png")))
        if max_per_class: files = files[:max_per_class]
        tmp, nms, tmpE = [], [], []
        for p in files:
            im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, target_size, interpolation=cv2.INTER_AREA)
            tmp.append(_to_gray_f32(im))
            tmpE.append(_to_edges_f32(im))
            nms.append(p)
        bank[cls] = tmp
        bank_edges[cls] = tmpE
        names[cls] = nms

    return bank, names, bank_edges

def zncc_score(template, patch):
    # cv2.matchTemplate s TM_CCOEFF_NORMED je ZNCC
    t = (template*255).astype(np.uint8)
    p = (patch*255).astype(np.uint8)
    res = cv2.matchTemplate(p, t, cv2.TM_CCOEFF_NORMED)
    return float(res.max())  # patch a template stejné velikosti → 1 hodnota

def conv_match_scores(cell_rgb, bank, bank_edges=None, pad_match=True, w_edges=0.65):
    # připrav vstup pro oba kanály (intenzita + hrany)
    if pad_match:
        inp = _center_pad_to_size(cell_rgb, (64,64))
    else:
        inp = cv2.resize(cell_rgb, (64,64), cv2.INTER_AREA)
    g   = _to_gray_f32(inp)
    e   = _to_edges_f32(inp)

    scores, best_idx = {}, {}
    for k in ("X","S","empty"):
        best, best_i = -1.0, -1
        for i, t in enumerate(bank[k]):
            sI = zncc_score(t, g)
            if bank_edges is not None:
                sE = zncc_score(bank_edges[k][i], e)
                s  = (1.0 - w_edges) * sI + w_edges * sE
            else:
                s  = sI
            if s > best:
                best, best_i = s, i
        scores[k] = max(0.0, best)
        best_idx[k] = best_i
    return scores, best_idx




def conv_classify_cell(cell_rgb, bank, thresh_x=0.40, thresh_s=0.44, margin=0.03, pad_match=True):
    scores, _ = conv_match_scores(cell_rgb, bank, pad_match=pad_match)
    best = max(scores, key=scores.get)
    second = sorted(scores.values(), reverse=True)[1] if len(scores)>1 else 0.0
    if best == "X" and scores["X"] >= thresh_x and (scores["X"] - second) >= margin:
        return "X", scores
    if best == "S" and scores["S"] >= thresh_s and (scores["S"] - second) >= margin:
        return "S", scores
    return "", scores

# ============== NEW: datum přes mini-Vision ==============
def get_date_via_vision(client, strip_big_orig):
    # vezmeme spodní čtvrtinu proužku + vodič s gridem (pomáhá kontextu)
    H, W = strip_big_orig.shape[:2]
    roi = strip_big_orig[int(H*0.72):, :].copy()
    b64A = b64_from_rgb(roi)
    guide = make_precise_grid_guide(strip_big_orig, list(range(24,4,-1)))
    b64C = b64_from_rgb(guide)

    messages = [
        {"role": "system", "content": sys_date()},
        {"role": "user", "content": [
            {"type":"text","text": instr_date()},
            {"type":"image_url","image_url":{"url": b64A}},
            {"type":"image_url","image_url":{"url": b64C}},
        ]},
    ]
    resp = client.chat.completions.create(
        model="gpt-4o",
        temperature=0,
        max_tokens=100,
        tools=tool_schema_emit_date(),
        tool_choice={"type": "function", "function": {"name": "emit_date"}},
        messages=messages,
    )
    tcalls = getattr(resp.choices[0].message, "tool_calls", None) or []
    if not tcalls:
        return ""
    payload = safe_load_tool_arguments(tcalls[0].function.arguments)
    return str(payload.get("date",""))

# ============== NEW: konvoluční hybrid – buňky konvolucí, datum Vision ==============
def run_conv_hybrid_on_image(img_path: Path, template_img: Path, template_csv: Path,
                             bank=None, crop_lr=10, crop_tb=8):
    """
    1) stránku rozřež na 5 proužků
    2) pro každý proužek: přesné hrany sloupců, vnitřní ROI pro 20x4 buňky
       – z ROI ještě "ořízni" asymetricky (L/R=10 px, T/B=8 px relativně k výšce/šířce cell-bandu),
       – klasifikuj konvolucí proti bankám X/S/empty,
       – datum vytáhni přes mini-Vision.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    strips = split_into_strips(img_path, n=5, side_pad=0)
    hours_5 = skeleton_hours_from_template("templates")

    if bank is None:
        bank, _ = load_conv_bank("cell_dataset_for_convolution", max_per_class=None, target_size=(64, 64))

    tables = []
    for i, (strip_rgb, _x0, _x1) in enumerate(strips, start=1):
        # obrazy
        strip_big_orig = cv2.resize(strip_rgb, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        strip_big_proc = suppress_grid_and_boost_marks(strip_big_orig)
        col_edges = edges_from_image(strip_big_orig)

        rows = []
        r_edges = _row_edges(strip_big_proc.shape[0], top_frac=0.01)

        for r in range(20):
            y0, y1 = r_edges[r], r_edges[r+1]
            row = {"hour": hours_5[i-1][r]}
            for j, key in enumerate(("c1","c2","c3","c4")):
                x0, x1 = col_edges[j+1], col_edges[j+2]
                # vnitřní inset (stejný jako energy_maps) + asym ořez
                ix = max(1, int(0.08 * (x1-x0)))
                iy = max(1, int(0.05 * (y1-y0)))
                xx0, xx1 = x0+ix, x1-ix
                yy0, yy1 = y0+iy, y1-iy
                if yy1<=yy0 or xx1<=xx0:
                    row[key] = ""
                    continue
                cell = strip_big_proc[yy0:yy1, xx0:xx1].copy()

                # asym ořez v *pixelech relativních k buňce*:
                h, w = cell.shape[:2]
                l = min(crop_lr, max(0, w//2 - 1))
                rgt = min(crop_lr, max(0, w//2 - 1))
                top = min(crop_tb, max(0, h//2 - 1))
                bot = min(crop_tb, max(0, h//2 - 1))
                cell = cell[top:h-bot, l:w-rgt].copy() if (h- top - bot) > 2 and (w- l - rgt) > 2 else cell

                pred, _ = conv_classify_cell(cell, bank)

                #if g == 1 and r == 1 and c == 1:
                #    _, s = conv_classify_cell(cell, bank)
                #    print(f"[debug] r1c1 scores: X={s['X']:.3f} S={s['S']:.3f} E={s['empty']:.3f}")
                row[key] = pred
            rows.append(row)

        # datum přes mini-Vision
        date_str = get_date_via_vision(client, strip_big_orig)

        tables.append({"table_id": i, "rows": rows, "date": date_str})

    result = {"tables": fix_dates_sequence(tables)}
    return result

def run_conv_hybrid_on_image_rois(img_path: Path, rois_idx: dict,
                                  bank=None, crop_left=12, crop_right=12,
                                  crop_top=8, crop_bottom=8,
                                  names=None, dump_conv=False, save_top_matches=False, out_dir=Path("results"),
                                  bank_edges=None):
    """
    Buňky (20x4) bereme přesně z rois.json → crop ROI -> stage2 -> asym crop -> ZNCC.
    Datum vytáhneme mini-Visionem ze stejného proužku (stripu).
    """
    page_scores = []  # sem budeme sbírat řádky pro CSV
    tables_scores = []
    dbg_dir = Path(out_dir) / "conv_debug" / img_path.stem
    if save_top_matches:
        dbg_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # načti stránku (RGB)
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(img_path)
    page_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # proužky jen kvůli datu (a zachování workflow)
    strips = split_into_strips(img_path, n=5, side_pad=0)
    hours_5 = skeleton_hours_from_template("templates")

    if bank is None:
        bank = load_conv_bank("cell_dataset_for_convolution",
                              max_per_class=None, target_size=(64,64))

    tables = []
    tables_scores = []  # ← jen jednou

    for g in range(1, 6):
        rows_out = []
        score_rows = []  # budeme přidávat po jednom řádku se strukt. {"hour", "c1..c4"}

        strip_rgb, _, _ = strips[g - 1]
        strip_big_orig = cv2.resize(strip_rgb, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        date_str = get_date_via_vision(client, strip_big_orig)

        for r in range(1, 21):
            row = {"hour": hours_5[g - 1][r - 1]}
            row_scores = {"hour": hours_5[g - 1][r - 1], "c1": None, "c2": None, "c3": None, "c4": None}

            for c in range(1, 5):
                bbox = rois_idx.get(g, {}).get(r, {}).get(c)
                if not bbox:
                    row[f"c{c}"] = ""
                    row_scores[f"c{c}"] = {"score_X": 0.0, "score_S": 0.0}
                    continue

                cell = crop_bbox(page_rgb, bbox)
                cell = suppress_grid_and_boost_marks(cell)
                cell = crop_inner_asym(cell, crop_top, crop_right, crop_bottom, crop_left)

                # skóre (intenzita + hrany)
                scores, best_idx = conv_match_scores(
                    cell, bank, bank_edges=bank_edges, pad_match=True, w_edges=0.80
                )
                row_scores[f"c{c}"] = {
                    "score_X": float(round(scores["X"], 3)),
                    "score_S": float(round(scores["S"], 3)),
                }

                # rozhodnutí (kontrast vůči empty)
                ALPHA, THRESH, MARG = 0.80, 0.01, 0.02
                sx = scores["X"] - ALPHA * scores["empty"]
                ss = scores["S"] - ALPHA * scores["empty"]

                pred = ""
                if sx > THRESH and (sx - ss) >= MARG:
                    pred = "X"
                elif ss > THRESH and (ss - sx) >= MARG:
                    pred = "S"
                row[f"c{c}"] = pred

            # dokončený řádek → ulož do obou struktur
            rows_out.append(row)
            score_rows.append(row_scores)

        tables.append({"table_id": g, "rows": rows_out, "date": date_str})
        tables_scores.append({"table_id": g, "rows": score_rows})

    # ↓↓↓ Tohle MUSÍ být uvnitř funkce (s odsazením)!
    res = {"tables": tables}
    aligned = align_payload_to_template(res, page_stem=Path(img_path).stem, templates_dir="templates")
    aligned["conv_scores"] = tables_scores  # připojit skóre zpět

    if dump_conv and page_scores:
        import pandas as pd
        df = pd.DataFrame(page_scores)
        (Path(out_dir) / f"conv_scores_{img_path.stem}.csv").write_text(
            df.to_csv(index=False), encoding="utf-8"
        )

    return aligned


def _center_pad_to_size(img_rgb, size=(64, 64), fill=255):
    """
    Vycentruje obrázek na plátno size (H,W). Pokud je větší než plátno,
    nejdřív ho zmenší s poměrem stran tak, aby se vešel.
    """
    H, W = size
    h, w = img_rgb.shape[:2]

    # 1) Pokud je cokoli větší než plátno, zmenši s poměrem stran
    if h > H or w > W:
        scale = min(H / float(h), W / float(w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img_rgb.shape[:2]

    # 2) Vycentrování do plátna
    canvas = np.full((H, W, 3), fill, np.uint8)
    y0 = max(0, (H - h) // 2)
    x0 = max(0, (W - w) // 2)

    # 3) Bezpečné vložení (kdyby náhodou hrany přesahovaly za +/−1 px)
    yy = min(h, H - y0)
    xx = min(w, W - x0)
    canvas[y0:y0 + yy, x0:x0 + xx] = img_rgb[:yy, :xx]
    return canvas

# ============== NEW: batch runner pro konvoluční hybrid ==============
def process_folder_conv(
        in_dir="preprocessed_pages",
        template_img="templates/IPDdiaries_scan_p01_pp.png",
        template_csv="templates/IPDdiaries_scan_p01_pp.json",
        out_dir="results",
        crop_left=12, crop_right=12, crop_top=8, crop_bottom=8,
        dump_conv=False, save_top_matches=False
):
    in_dir = Path(in_dir); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pngs = sorted(Path(in_dir).glob("*.png"))

    rois_idx = load_rois_from_json("config/rois.json")
    bank, names, bank_edges = load_conv_bank("cell_dataset_for_convolution",
                                             max_per_class=None, target_size=(64, 64))

    print(f"[ConvHybrid-ROIs] INPUT DIR : {in_dir.resolve()}")
    print(f"[ConvHybrid-ROIs] OUTPUT DIR: {out_dir.resolve()}")
    print(f"[ConvHybrid-ROIs] Found {len(pngs)} PNG file(s).")

    for p in pngs:
        print(f"[ConvHybrid-ROIs] {p.name} ...")
        payload = run_conv_hybrid_on_image_rois(
            p, rois_idx, bank=bank,
            crop_left=crop_left, crop_right=crop_right,
            crop_top=crop_top, crop_bottom=crop_bottom,
            names=names,
            dump_conv=dump_conv,
            save_top_matches=save_top_matches,
            out_dir=out_dir,
            bank_edges=bank_edges,
        )
        (out_dir / (p.stem + ".json")).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tables_to_csv_like_template(payload["tables"], out_dir / (p.stem + ".csv"))
        print(f"  -> saved: {p.stem}.json, {p.stem}.csv")



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in",  dest="in_dir",  default="preprocessed_pages")
    ap.add_argument("--out", dest="out_dir", default="results")
    ap.add_argument("--tmpl-img", dest="template_img",
                    default="templates/IPDdiaries_scan_p01_pp.png")
    ap.add_argument("--tmpl-csv", dest="template_csv",
                    default="templates/IPDdiaries_scan_p01_pp.json")
    ap.add_argument("--mode", choices=["vision", "conv"], default="conv",
                    help="vision = vše přes Vision; conv = datum Vision, buňky konvolucí")


    ap.add_argument("--crop-left",   type=int, default=12)
    ap.add_argument("--crop-right",  type=int, default=12)
    ap.add_argument("--crop-top",    type=int, default=8)
    ap.add_argument("--crop-bottom", type=int, default=8)
    ap.add_argument("--dump-conv", action="store_true",
                    help="Ukládej CSV se skóry konvoluce pro každou stránku")
    ap.add_argument("--save-top-matches", action="store_true",
                    help="Ukládej debug PNG (buňka vs. nejlepší šablona vedle sebe)")

    args = ap.parse_args()

    if args.mode == "conv":
        process_folder_conv(in_dir=args.in_dir,
                            template_img=args.template_img,
                            template_csv=args.template_csv,
                            out_dir=args.out_dir,
                            crop_left=args.crop_left, crop_right=args.crop_right,
                            crop_top=args.crop_top,   crop_bottom=args.crop_bottom,
                            dump_conv=args.dump_conv,
                            save_top_matches=args.save_top_matches)
    else:
        process_folder(in_dir=args.in_dir,
                       template_img=args.template_img,
                       template_csv=args.template_csv,
                       out_dir=args.out_dir)