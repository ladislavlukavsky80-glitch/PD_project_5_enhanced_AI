# cnn_hybrid.py
import os, json
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from openai import OpenAI
from datetime import datetime, timedelta

DEBUG_SUPPRESS_GRID = False
DEBUG_DUMP_LIMIT = 12        # kolik buněk uložit na disk pro kontrolu

# ==== reuse z tvého kódu ====
from preprocess import suppress_grid_and_boost_marks
from vision_whole_table import (
    load_rois_from_json, split_into_strips, skeleton_hours_from_template,
    edges_from_image, _row_edges, crop_bbox, crop_inner_asym,
    align_payload_to_template, fix_dates_sequence, b64_from_rgb, make_precise_grid_guide
)  # :contentReference[oaicite:2]{index=2}

from prompt_for_dates import (
    system_prompt as sys_date, instructions_single as instr_date, tool_schema_emit_date
)  # :contentReference[oaicite:3]{index=3}

# ==== Keras ====
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ------------------------------
# 1) Model: definice + načtení
# ------------------------------
def build_cnn(input_shape=(64, 64, 1), n_classes=3):
    """Lehká, ale robustní CNN pro X/S/empty."""
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    return model

CLASS_ORDER = ["empty", "X", "S"]  # indexy výstupu

def load_cnn(weights_path="models/cell_cnn.weights.h5"):
    model = build_cnn()
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    model.load_weights(weights_path)
    model._weights_path = weights_path
    return model

# ------------------------------
# 2) Preprocess jedné buňky
# ------------------------------
def _prep_cell_for_cnn(cell_rgb, size=64):
    """Z buněk uděláme 64×64 šedé snímky s kontrastem a vycentrováním."""
    g = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2GRAY)

    # lokální kontrast – jemně, aby nevybouchly tenké čáry
    g = cv2.equalizeHist(g)

    # centrování na čtvercové plátno (stejná logika jako v ZNCC hybridu)
    H, W = g.shape
    canvas = np.full((size, size), 255, np.uint8)
    # pokud je větší, zmenši se zachováním poměru
    if H > size or W > size:
        s = min(size/float(H), size/float(W))
        g = cv2.resize(g, (max(1, int(W*s)), max(1, int(H*s))), interpolation=cv2.INTER_AREA)
        H, W = g.shape

    y0 = (size - H) // 2
    x0 = (size - W) // 2
    canvas[y0:y0+H, x0:x0+W] = g

    # normalizace 0..1 a přidání kanálu
    arr = canvas.astype("float32") / 255.0
    return arr[..., None]

def ink_ratio(cell_rgb, thr=200):
    """
    Hrubý odhad inkoustu: podíl pixelů v šedé < thr.
    Thr ~190–210 u tvých snímků funguje dobře.
    """
    g = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2GRAY)
    return float((g < thr).mean())



# ------------------------------
# 3) Klasifikace buňky CNN
# ------------------------------
def decide_mark_first(p, t_mark=0.58, margin_xs=0.12, prefer="X"):
    pe, px, ps = float(p[0]), float(p[1]), float(p[2])
    p_mark = px + ps
    if p_mark < t_mark:
        return ""                 # prázdná
    if abs(px - ps) >= margin_xs: # dostatečný rozdíl
        return "X" if px > ps else "S"
    return prefer




def cnn_predict_cell(model, cell_rgb):
    x = _prep_cell_for_cnn(cell_rgb)[None, ...]
    p = model.predict(x, verbose=0)[0]
    return p

# ------------------------------
# 4) Datum přes mini-Vision
# ------------------------------
def _get_date_via_vision(client, strip_big_orig):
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
    args = tcalls[0].function.arguments
    try:
        js = json.loads(args) if isinstance(args, str) else dict(args)
    except Exception:
        return ""
    return str(js.get("date",""))

# ------------------------------
# 5) Pipeline pro jednu stránku
# ------------------------------
def run_cnn_hybrid_on_image_rois(
    img_path: Path,
    rois_idx: dict,
    model=None,
    crop_left=12, crop_right=12, crop_top=8, crop_bottom=8
):
    """
    Buňky 20×4 bereme přesně z rois.json, předzpracujeme jako v konvolučním hybridu,
    a klasifikujeme CNN. Datum vytáhneme mini-Visionem (stejná logika).
    """
    if model is None:
        model = load_cnn("models/cell_cnn.weights.h5")

    # stránka + proužky (kvůli datům)
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(img_path)
    page_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    strips = split_into_strips(img_path, n=5, side_pad=0)
    hours_5 = skeleton_hours_from_template("templates")

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    tables, tables_scores = [], []
    for g in range(1, 6):
        pmarks = []  # sem si budeme sbírat p_X+p_S pro celý proužek
        pprob = []  # stejně velká struktura na uložení p pro každou buňku
        strip_rgb, _, _ = strips[g - 1]
        strip_big_orig = cv2.resize(strip_rgb, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        date_str = _get_date_via_vision(client, strip_big_orig)


        for r in range(1, 21):
            row = {"hour": hours_5[g-1][r-1]}
            sc_row = {"hour": hours_5[g-1][r-1], "c1": None, "c2": None, "c3": None, "c4": None}

            for c in range(1, 5):
                bbox = rois_idx.get(g, {}).get(r, {}).get(c)
                if not bbox:
                    p = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # jistě "empty"
                    pmarks.append(0.0)
                    pprob.append((r, c, p))
                    continue

                cell_raw = crop_bbox(page_rgb, bbox)
                cell_sg = suppress_grid_and_boost_marks(cell_raw) if DEBUG_SUPPRESS_GRID else cell_raw
                cell = crop_inner_asym(cell_sg, crop_top, crop_right, crop_bottom, crop_left)

                p = cnn_predict_cell(model, cell)
                pmarks.append(float(p[1] + p[2]))
                pprob.append((r, c, p))
                """
                # 0) hrubý „ink check“ ještě před sítí – zabije falešná X u téměř bílých políček
                r_ink = ink_ratio(cell, thr=200)  # zkus 200, případně 195/205
                if r_ink < 0.010:  # 1% „tmavých“ pixelů ~ velmi prázdné
                    row[f"c{c}"] = ""
                    sc_row[f"c{c}"] = {"p_empty": 1.0, "p_X": 0.0, "p_S": 0.0}
                    continue
                """
                # --- SANITY DUMP ---
                debug_dir = Path("debug_crops");
                debug_dir.mkdir(exist_ok=True)
                idx_flat = (g - 1) * 20 * 4 + (r - 1) * 4 + (c - 1)
                if idx_flat < DEBUG_DUMP_LIMIT:
                    g0 = cv2.cvtColor(cell_raw, cv2.COLOR_RGB2GRAY)
                    g1 = cv2.cvtColor(cell_sg, cv2.COLOR_RGB2GRAY)
                    print(
                        f"[DBG] g={g} r={r} c={c}  raw mean/std: {g0.mean():.1f}/{g0.std():.1f} | afterSG: {g1.mean():.1f}/{g1.std():.1f}")
                    cv2.imwrite(str(debug_dir / f"p{g}_r{r}_c{c}_raw.png"), cv2.cvtColor(cell_raw, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(debug_dir / f"p{g}_r{r}_c{c}_afterSG.png"),
                                cv2.cvtColor(cell_sg, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(debug_dir / f"p{g}_r{r}_c{c}_final.png"), cv2.cvtColor(cell, cv2.COLOR_RGB2BGR))


                    print("[DBG] p_empty/X/S:", tuple(float(f"{x:.3f}") for x in p))

        pmarks_arr = np.array(pmarks, dtype=np.float32)

        pmarks_arr = np.array(pmarks, dtype=np.float32)
        t_mark_dyn = float(np.clip(np.quantile(pmarks_arr, 0.85), 0.56, 0.62))
        print(f"[DBG] g={g} t_mark_dyn={t_mark_dyn:.3f}  min/med/max p_mark="
        f"{pmarks_arr.min():.3f}/{np.median(pmarks_arr):.3f}/{pmarks_arr.max():.3f}")

        # zapsání výsledků až po prahu:
        k = 0
        row_out, row_scores = [], []
        for r in range(1, 21):
            row = {"hour": hours_5[g - 1][r - 1]}
            sc = {"hour": hours_5[g - 1][r - 1], "c1": None, "c2": None, "c3": None, "c4": None}
            for c in range(1, 5):
                _, _, p = pprob[k];
                k += 1
                pred = decide_mark_first(p, t_mark=t_mark_dyn, margin_xs=0.12, prefer="X")
                row[f"c{c}"] = pred
                sc[f"c{c}"] = {"p_empty": float(round(p[0], 3)),
                               "p_X": float(round(p[1], 3)),
                               "p_S": float(round(p[2], 3))}
            row_out.append(row);
            row_scores.append(sc)

        marked = sum(
            v in ("X", "S")
            for row in row_out
            for v in (row["c1"], row["c2"], row["c3"], row["c4"])
            )
        print(f"[DBG] g={g} marked_cells={marked}/80")

        tables.append({"table_id": g, "rows": row_out, "date": date_str})
        tables_scores.append({"table_id": g, "rows": row_scores})







    res = {"tables": tables}
    aligned = align_payload_to_template(res, page_stem=Path(img_path).stem, templates_dir="templates")
    aligned["model"] = Path(getattr(model, "_weights_path", "models/cell_cnn.weights.h5")).name

    aligned["cnn_scores"] = tables_scores
    aligned["cnn_thresholds"] = {"t_mark": "adaptive(0.56..0.62,q=0.85)", "margin_xs": 0.12, "prefer": "X"}

    #aligned["model"] = "cell_cnn.h5"
    return aligned

# ------------------------------
# 6) Batch runner (CLI)
# ------------------------------
def process_folder_cnn(
    in_dir="preprocessed_pages_2",
    out_dir="final_results",
    weights="models/cell_cnn.weights.h5",
    crop_left=12, crop_right=12, crop_top=8, crop_bottom=8
):
    in_dir = Path(in_dir); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pngs = sorted(in_dir.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNGs in {in_dir.resolve()}")

    rois_idx = load_rois_from_json("config/rois.json")
    model = load_cnn(weights)

    for p in pngs:
        print(f"[CNN-Hybrid] {p.name} ...")
        payload = run_cnn_hybrid_on_image_rois(
            p, rois_idx, model=model,
            crop_left=crop_left, crop_right=crop_right, crop_top=crop_top, crop_bottom=crop_bottom
        )
        (out_dir / f"{p.stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # CSV výstup ve *stejném* formátu jako dříve
        tables_to_csv_like_template(payload["tables"], out_dir / f"{p.stem}.csv")

        print(f"  -> saved: {p.stem}.json, {p.stem}.csv")

# reuse z vision_whole_table
from vision_whole_table import tables_to_csv_like_template  # :contentReference[oaicite:4]{index=4}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="preprocessed_pages_2")
    ap.add_argument("--out", dest="out_dir", default="final_results")
    ap.add_argument("--weights", default="models/cell_cnn.weights.h5")
    ap.add_argument("--crop-left", type=int, default=12)
    ap.add_argument("--crop-right", type=int, default=12)
    ap.add_argument("--crop-top", type=int, default=8)
    ap.add_argument("--crop-bottom", type=int, default=8)
    args = ap.parse_args()

    process_folder_cnn(
        in_dir=args.in_dir, out_dir=args.out_dir, weights=args.weights,
        crop_left=args.crop_left, crop_right=args.crop_right,
        crop_top=args.crop_top, crop_bottom=args.crop_bottom
    )
