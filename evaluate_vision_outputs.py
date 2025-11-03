# evaluate_vision_outputs.py
# Porovnání prvních K ground-truth *_pp.json v templates/ proti výsledkům v results/.
# Vytvoří results/comparison_summary.csv a results/comparison_detailed.csv

import json
from pathlib import Path
import argparse
import pandas as pd

# ----- utility -----

SYMS = ("", "X", "S", "?")

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def rows_by_hour(rows):
    """Vytvoř mapu hour->dict(c1..c4). GT má vždy 20 unikátních hodin."""
    out = {}
    for r in rows:
        h = r.get("hour")
        if isinstance(h, int):
            out[h] = {
                "c1": str(r.get("c1","")).upper(),
                "c2": str(r.get("c2","")).upper(),
                "c3": str(r.get("c3","")).upper(),
                "c4": str(r.get("c4","")).upper(),
            }
    return out

def compare_table(gt_tab: dict, pr_tab: dict, page_name: str):
    """
    Vrátí (summary_rows, detail_rows) pro jednu tabulku (table_id stejné).
    detail_rows: jeden řádek na buňku (20x4).
    summary_rows: agregace pro stránku/tabulku.
    """
    gt_rows = gt_tab.get("rows", [])
    pr_rows = pr_tab.get("rows", [])
    gt_map = rows_by_hour(gt_rows)
    pr_map = rows_by_hour(pr_rows)

    # seznam hodin z GT je referenční pořadí
    gt_hours = [r.get("hour") for r in gt_rows if isinstance(r.get("hour"), int)]

    # metriky
    total_cells = 0
    matches = 0
    fp = 0         # model = X/S, GT = ""
    fn = 0         # GT = X/S, model = ""
    swap_xs = 0    # GT=X, pred=S nebo GT=S, pred=X
    q_used = 0     # model dal '?'
    hour_miss = 0  # řádky kde vůbec nenašel danou hodinu

    detail = []

    for h in gt_hours:
        gt_row = gt_map.get(h, {})
        pr_row = pr_map.get(h, None)
        if pr_row is None:
            hour_miss += 1
            # zalogujeme čtyři buňky jako chybějící
            for k in ("c1","c2","c3","c4"):
                detail.append({
                    "page": page_name,
                    "table_id": gt_tab.get("table_id"),
                    "hour": h,
                    "col": k,
                    "gt": gt_row.get(k,""),
                    "pred": None,
                    "match": False,
                    "type": "hour_missing"
                })
            continue

        for k in ("c1","c2","c3","c4"):
            g = gt_row.get(k, "")
            p = pr_row.get(k, "")
            total_cells += 1

            # normalizace
            g = (g if g in SYMS else "")
            p = (p if p in SYMS else "")

            m = (g == p)
            if m:
                matches += 1
                dtype = "match"
            else:
                # chyba – kategorizuj
                if (g in ("X","S")) and (p in ("", "?")):
                    fn += 1
                    dtype = "false_negative"
                elif (g == "") and (p in ("X","S")):
                    fp += 1
                    dtype = "false_positive"
                elif (g in ("X","S")) and (p in ("X","S")) and g != p:
                    swap_xs += 1
                    dtype = "swap_XS"
                elif p == "?":
                    q_used += 1
                    dtype = "uncertain"
                else:
                    dtype = "mismatch_other"

            detail.append({
                "page": page_name,
                "table_id": gt_tab.get("table_id"),
                "hour": h,
                "col": k,
                "gt": g,
                "pred": p,
                "match": m,
                "type": dtype
            })

    # datum – jen info (nepočítáme do přesnosti buněk)
    date_gt = gt_tab.get("date","")
    date_pr = pr_tab.get("date","")
    date_ok = (str(date_gt).strip() == str(date_pr).strip())

    summary = {
        "page": page_name,
        "table_id": gt_tab.get("table_id"),
        "cells_total": total_cells,
        "cells_match": matches,
        "accuracy": (matches / total_cells) if total_cells else 0.0,
        "false_pos": fp,
        "false_neg": fn,
        "swap_XS": swap_xs,
        "pred_q_used": q_used,
        "hour_rows_missing": hour_miss,
        "date_gt": date_gt,
        "date_pred": date_pr,
        "date_match": date_ok,
    }
    return summary, detail

def compare_page(gt_path: Path, pr_path: Path):
    """Porovná jednu stránku (5 tabulek). Vrátí list summary a detail."""
    gt = load_json(gt_path)
    pr = load_json(pr_path)

    # namapuj tabulky podle table_id
    def map_tabs(d):
        tabs = {}
        for t in d.get("tables", []):
            tid = t.get("table_id")
            if tid is not None:
                tabs[int(tid)] = t
        return tabs

    gmap = map_tabs(gt)
    pmap = map_tabs(pr)

    page_name = gt_path.stem  # např. IPDdiaries_scan_p01_pp
    summaries, details = [], []

    for tid in (1,2,3,4,5):
        gt_tab = gmap.get(tid, {"table_id": tid, "rows": [], "date": ""})
        pr_tab = pmap.get(tid, {"table_id": tid, "rows": [], "date": ""})
        s, d = compare_table(gt_tab, pr_tab, page_name)
        summaries.append(s)
        details.extend(d)

    return summaries, details

# ----- main -----

def main(templates_dir="templates", results_dir="results", k=3, out_dir="results"):
    templates_dir = Path(templates_dir)
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # vezmi první K *_pp.json v templates
    gts = sorted(templates_dir.glob("*_pp.json"))[:k]
    if not gts:
        raise FileNotFoundError(f"Žádné *_pp.json v {templates_dir.resolve()}")

    all_sum = []
    all_det = []

    for gt in gts:
        # očekáváme shodný název i v results/
        pred = results_dir / gt.name
        if not pred.exists():
            print(f"[WARN] Nenalezen výstup: {pred.name} – přeskočeno.")
            continue
        s, d = compare_page(gt, pred)
        all_sum.extend(s)
        all_det.extend(d)

    if not all_sum:
        raise RuntimeError("Není co reportovat – nenalezené nebo prázdné páry GT vs. results.")

    df_sum = pd.DataFrame(all_sum)
    df_det = pd.DataFrame(all_det)

    import numpy as np

    # Helpery: prázdno bereme jako "" nebo NaN
    is_empty_pred = (df_det["pred"].isna()) | (df_det["pred"] == "")
    is_empty_gt = (df_det["gt"] == "")

    # FN rozpad: GT = X/S, pred = prázdno
    fn_x = int(((df_det["gt"] == "X") & is_empty_pred).sum())
    fn_s = int(((df_det["gt"] == "S") & is_empty_pred).sum())

    # FP rozpad: GT = prázdno, pred = X/S
    fp_x = int((is_empty_gt & (df_det["pred"] == "X")).sum())
    fp_s = int((is_empty_gt & (df_det["pred"] == "S")).sum())

    # Swap X↔S (jen pro kontrolu – už počítáš, ale ať je to konzistentní)
    swap_xs = int(((df_det["gt"] == "X") & (df_det["pred"] == "S")).sum()
                  + ((df_det["gt"] == "S") & (df_det["pred"] == "X")).sum())

    # Rozpad FN/FP podle sloupce (c1..c4)
    by_col = (df_det
              .pivot_table(index="col", columns="type", values="match", aggfunc="size", fill_value=0)
              .reindex(index=["c1", "c2", "c3", "c4"], fill_value=0))

    # Rozpad FN podle symbolu a sloupce
    fn_by_col = (df_det[((df_det["gt"].isin(["X", "S"])) & is_empty_pred)]
                 .pivot_table(index="col", columns="gt", values="match", aggfunc="size", fill_value=0)
                 .reindex(index=["c1", "c2", "c3", "c4"], columns=["X", "S"], fill_value=0))

    # Přidej do konzole:
    print("\nBreakdown (symbols):")
    print(f"  FN X->empty: {fn_x}")
    print(f"  FN S->empty: {fn_s}")
    print(f"  FP empty->X: {fp_x}")
    print(f"  FP empty->S: {fp_s}")
    print(f"  X<->S swaps: {swap_xs}")

    print("\nFN by column & symbol (rows):")
    print(fn_by_col)

    print("\nErrors by column (all types):")
    print(by_col)

    # Ulož i do CSV
    by_col.to_csv(out_dir / "comparison_by_column.csv", encoding="utf-8-sig")
    fn_by_col.to_csv(out_dir / "comparison_fn_by_column.csv", encoding="utf-8-sig")



    # agregovaný přehled přes všechny tabulky/stránky
    agg = {
        "cells_total": int(df_sum["cells_total"].sum()),
        "cells_match": int(df_sum["cells_match"].sum()),
        "accuracy": float(df_sum["cells_match"].sum() / max(1, df_sum["cells_total"].sum())),
        "false_pos": int(df_sum["false_pos"].sum()),
        "false_neg": int(df_sum["false_neg"].sum()),
        "swap_XS": int(df_sum["swap_XS"].sum()),
        "pred_q_used": int(df_sum["pred_q_used"].sum()),
        "hour_rows_missing": int(df_sum["hour_rows_missing"].sum()),
        "pages_compared": int(len(df_sum["page"].unique())),
    }

    # ulož CSV
    df_sum.to_csv(out_dir / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    df_det.to_csv(out_dir / "comparison_detailed.csv", index=False, encoding="utf-8-sig")

    # vytiskni souhrn
    print("\n=== OVERALL ===")
    for k, v in agg.items():
        print(f"{k}: {v}")

    print("\nPer-page accuracy:")
    print(df_sum.groupby("page")["accuracy"].mean().round(4))

    print(f"\nUloženo:\n - {out_dir / 'comparison_summary.csv'}\n - {out_dir / 'comparison_detailed.csv'}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="templates", help="cesta k GT *_pp.json")
    ap.add_argument("--results",   default="results",   help="cesta k predikcím *.json")
    ap.add_argument("--k", type=int, default=3, help="kolik prvních GT souborů porovnat")
    ap.add_argument("--out", default="results", help="kam uložit CSV reporty")
    args = ap.parse_args()
    main(args.templates, args.results, args.k, args.out)
