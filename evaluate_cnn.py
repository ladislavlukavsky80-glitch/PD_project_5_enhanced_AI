# evaluate_cnn.py
# Hodnocení pouze pro CNN výstupy (JSON z cnn_hybridu).
# Porovnává GT *_pp.json (v templates/) s predikcemi v --pred (typicky *_pp2.json).

import argparse
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd

# --- TŘÍDY A ZOBRAZENÍ ---
CLASSES = ["", "X", "S"]          # "" = prázdná buňka
DISPLAY = {"": "∅", "X": "X", "S": "S"}  # přátelštější popisky v tabulkách


# ---------- I/O ----------
def load_gt(pp_json: Path):
    """Načte GT *_pp.json do dict[(table_id,row,ci)]->label."""
    data = json.loads(pp_json.read_text(encoding="utf-8"))
    cells = {}
    for t in data.get("tables", []):
        g = int(t.get("table_id", 0))
        for r_idx, row in enumerate(t.get("rows", []), start=1):
            for c in range(1, 5):
                lab = str(row.get(f"c{c}", "") or "")
                cells[(g, r_idx, f"c{c}")] = lab
    return cells


def load_pred(pp_json: Path):
    """Načte predikovaný JSON (cnn_hybrid *_pp2.json) do stejné mapy."""
    return load_gt(pp_json)  # formát je shodný


def find_pred_for(gt: Path, pred_dir: Path) -> Path | None:
    """Spáruje GT *_pp.json s pred *_pp2.json (nebo shodným názvem)."""
    direct = pred_dir / gt.name
    if direct.exists():
        return direct
    if gt.stem.endswith("_pp"):
        pp2 = pred_dir / f"{gt.stem}2.json"
        if pp2.exists():
            return pp2
    core = re.sub(r"_pp$", "", gt.stem)
    cands = sorted(pred_dir.glob(f"{core}_pp*.json"))
    return cands[0] if cands else None


# ---------- VÝPOČET ----------
def compare_pages(gt_cells: dict, pr_cells: dict, page_name: str):
    """Vrátí (summary, detailed, confusion_counter, errors_by_col, fn_by_col)."""
    detailed = []
    cm = Counter()   # confusion: (gt, pred) -> count
    by_col = Counter()
    fn_by_col = Counter()
    totals = matches = 0

    keys = sorted(gt_cells.keys())
    for key in keys:
        gt = gt_cells[key]
        pr = pr_cells.get(key, "")
        g, r, ci = key
        ok = int(gt == pr)
        totals += 1
        matches += ok
        cm[(gt, pr)] += 1
        if ok == 0:
            by_col[ci] += 1
            if gt in ("X", "S"):
                fn_by_col[(gt, ci)] += 1

        detailed.append({
            "page": page_name,
            "table": g,
            "row": r,
            "col": ci,
            "gt": gt,
            "pred": pr,
            "correct": ok
        })

    summary = {
        "page": page_name,
        "cells_total": totals,
        "cells_match": matches,
        "accuracy": matches / totals if totals else 0.0
    }
    return summary, detailed, cm, by_col, fn_by_col


# ---------- NOVÁ „HEZKÁ“ KONFUZNÍ TABULKA ----------
def aggregate_confusion(counters: list[Counter]) -> pd.DataFrame:
    """
    Sloučí víc confusion-matic do jedné pandas tabulky (počty).
    Výstup: DataFrame s řádkem 'gt' a sloupci (∅, X, S) v pevném pořadí.
    """
    all_pairs = Counter()
    for cm in counters:
        all_pairs.update(cm)

    rows = []
    for g in CLASSES:
        row = {"gt": DISPLAY[g]}
        for p in CLASSES:
            row[DISPLAY[p]] = all_pairs.get((g, p), 0)
        rows.append(row)
    return pd.DataFrame(rows)


def pretty_confusions(df_cm_counts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Z počítané matici vrátí dvě tabulky:
      1) COUNTS se součty řádků/sloupců (sloupec/řádek 'Total'),
      2) ROW-NORMALIZED PERCENTAGES (součet řádku = 100 %).
    """
    df = df_cm_counts.set_index("gt").copy()

    # Počty + totals
    df_counts = df.copy()
    df_counts["Total"] = df_counts.sum(axis=1)
    totals_col = df_counts.sum(axis=0)
    df_counts.loc["Total"] = totals_col

    # Řádková procenta
    row_sums = df.sum(axis=1).replace(0, 1)  # ochrana proti dělení nulou
    df_rowpct = (df.div(row_sums, axis=0) * 100.0).round(1)
    df_rowpct["Total"] = 100.0
    # poslední řádek u procent nedává smysl -> pomlčky
    df_rowpct.loc["Total"] = ["-"] * df_rowpct.shape[1]

    return df_counts, df_rowpct


def prfs_from_cm(df_cm_counts: pd.DataFrame) -> pd.DataFrame:
    """Precision/Recall/F1 pro X a S (binárně proti zbytku)."""
    df = df_cm_counts.set_index("gt")
    metrics = []
    for cls in ("X", "S"):
        tp = df.loc[DISPLAY[cls], DISPLAY[cls]]
        fp = df[DISPLAY[cls]].sum() - tp
        fn = df.loc[DISPLAY[cls]].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        metrics.append({"class": cls, "precision": prec, "recall": rec, "f1": f1,
                        "tp": int(tp), "fp": int(fp), "fn": int(fn)})
    return pd.DataFrame(metrics)


# ---------- EVALUACE JEDNÉ SLOŽKY ----------
def evaluate_dir(templates_dir: Path, pred_dir: Path, k: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    gts = sorted(templates_dir.glob("*_pp.json"))[:k]
    if not gts:
        raise FileNotFoundError(f"Žádné *_pp.json v {templates_dir.resolve()}")

    summaries, detailed = [], []
    cms, bycol_list, fnbycol_list = [], [], []

    for gt in gts:
        pred = find_pred_for(gt, pred_dir)
        if not pred:
            print(f"[WARN] Nenalezen pred pro {gt.name} ve {pred_dir.name} – přeskočeno.")
            continue
        gt_cells = load_gt(gt)
        pr_cells = load_pred(pred)
        s, d, cm, byc, fnc = compare_pages(gt_cells, pr_cells, gt.stem)
        summaries.append(s)
        detailed.extend(d)
        cms.append(cm)
        bycol_list.append(byc)
        fnbycol_list.append(fnc)

    if not summaries:
        print(f"[WARN] Nic k vyhodnocení v {pred_dir.name}.")
        return

    df_sum = pd.DataFrame(summaries)
    df_det = pd.DataFrame(detailed)

    # Konfuzní matice (počty) + pěkné zobrazení
    df_cm = aggregate_confusion(cms)
    df_counts, df_rowpct = pretty_confusions(df_cm)
    df_prfs = prfs_from_cm(df_cm)

    # Chyby podle sloupců
    by_col = defaultdict(int)
    for c in bycol_list:
        for k, v in c.items():
            by_col[k] += v
    df_bycol = pd.DataFrame([{"col": k, "errors": v} for k, v in sorted(by_col.items())])

    # FN X/S podle sloupců
    fn_by_col = defaultdict(int)
    for c in fnbycol_list:
        for k, v in c.items():
            fn_by_col[k] += v
    df_fn_bycol = pd.DataFrame(
        [{"class": k[0], "col": k[1], "false_neg": v} for k, v in sorted(fn_by_col.items())]
    )

    # Uložení CSV
    tag = pred_dir.name
    df_sum.to_csv(out_dir / f"cnn_summary__{tag}.csv", index=False, encoding="utf-8-sig")
    df_det.to_csv(out_dir / f"cnn_detailed__{tag}.csv", index=False, encoding="utf-8-sig")
    df_counts.to_csv(out_dir / f"cnn_confusion_counts__{tag}.csv", encoding="utf-8-sig")
    df_rowpct.to_csv(out_dir / f"cnn_confusion_rowpct__{tag}.csv", encoding="utf-8-sig")
    df_prfs.to_csv(out_dir / f"cnn_prfs__{tag}.csv", index=False, encoding="utf-8-sig")
    df_bycol.to_csv(out_dir / f"cnn_errors_by_column__{tag}.csv", index=False, encoding="utf-8-sig")
    df_fn_bycol.to_csv(out_dir / f"cnn_fn_by_column__{tag}.csv", index=False, encoding="utf-8-sig")

    # Konzole
    overall_acc = df_sum["cells_match"].sum() / df_sum["cells_total"].sum()
    print(f"\n=== CNN EVALUATION: {tag} ===")
    print(f"pages: {len(df_sum)}")
    print(f"accuracy_total: {overall_acc:.4f}")
    print("\nPer-page accuracy:")
    print(df_sum[["page", "accuracy"]])

    print("\nConfusion matrix — COUNTS (rows=GT, cols=Pred):")
    print(df_counts.to_string())

    print("\nConfusion matrix — ROW NORMALIZED [%] (rows sum to 100):")
    print(df_rowpct.to_string())

    print("\nPrecision/Recall/F1 (X,S):")
    print(df_prfs)

    print("\nUloženo do:", out_dir.resolve())


# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="templates", help="složka s GT *_pp.json")
    ap.add_argument("--pred", required=True, help="složka s CNN predikcemi (*.json, typicky *_pp2.json)")
    ap.add_argument("--k", type=int, default=999, help="kolik GT stránek vyhodnotit (výchozí vše)")
    ap.add_argument("--out", default="metrics_cnn", help="složka pro CSV reporty")
    args = ap.parse_args()

    evaluate_dir(Path(args.templates), Path(args.pred), args.k, Path(args.out))


if __name__ == "__main__":
    main()
