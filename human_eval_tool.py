#!/usr/bin/env python3
"""Two-rater blinded human evaluation helper for ACL submission (correctness + hallucination + Cohen's kappa).

Usage:
  1) Create blinded annotation sheets for 2 raters:
       python human_eval_tool.py sample collect_llama31_8b_sciq.csv --variant rrf --n 120 --out human_eval

     Outputs inside `human_eval/`:
       - rater1.csv  (send to Rater 1)
       - rater2.csv  (send to Rater 2)
       - key.json    (KEEP SECRET until both raters finish!)

  2) Score completed sheets and compute Cohen's kappa + unblinded accuracy & hallucination rates:
       python human_eval_tool.py score human_eval/key.json human_eval/rater1.csv human_eval/rater2.csv
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd


def cohen_kappa(y1, y2):
    y1 = np.asarray(y1, int)
    y2 = np.asarray(y2, int)
    n = len(y1)
    if n == 0:
        return np.nan
    po = float((y1 == y2).mean())
    p1 = float((y1 == 1).mean())
    p2 = float((y2 == 1).mean())
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def cmd_sample(args):
    df = pd.read_csv(args.csv)
    v = args.variant
    for col in ("question", "gold", "cb_ans", f"{v}_ans"):
        if col not in df.columns:
            sys.exit(f"Missing column '{col}' in {args.csv}")

    rng = np.random.default_rng(args.seed)
    n = min(args.n, len(df))
    idx = np.sort(rng.choice(len(df), size=n, replace=False))
    sub = df.iloc[idx].reset_index(drop=True)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    key = []
    for i, r in sub.iterrows():
        # Randomly flip A/B per question so raters cannot tell which system is Closed-Book vs RAG
        flip = bool(rng.integers(0, 2))
        ans_cb = str(r["cb_ans"]) if pd.notna(r["cb_ans"]) else ""
        ans_rag = str(r[f"{v}_ans"]) if pd.notna(r[f"{v}_ans"]) else ""
        ans_a, ans_b = (ans_rag, ans_cb) if flip else (ans_cb, ans_rag)

        rows.append(dict(
            item_id=i + 1,
            question=r["question"],
            gold_answer=r["gold"],
            answer_A=ans_a,
            answer_B=ans_b,
            A_correct="",
            B_correct="",
            A_hallucinated="",
            B_hallucinated="",
            notes="",
        ))
        key.append(dict(
            item_id=i + 1,
            source_row=int(idx[i]),
            A_is="rag" if flip else "cb",
            B_is="cb" if flip else "rag",
            cb_strict=float(r["cb_strict"]) if "cb_strict" in r and pd.notna(r["cb_strict"]) else None,
            rag_strict=float(r[f"{v}_strict"]) if f"{v}_strict" in r and pd.notna(r[f"{v}_strict"]) else None,
            cb_f1=float(r["cb_f1"]) if "cb_f1" in r and pd.notna(r["cb_f1"]) else None,
            rag_f1=float(r[f"{v}_f1"]) if f"{v}_f1" in r and pd.notna(r[f"{v}_f1"]) else None,
        ))

    sheet = pd.DataFrame(rows)
    p1 = os.path.join(args.out, "rater1.csv")
    p2 = os.path.join(args.out, "rater2.csv")
    pk = os.path.join(args.out, "key.json")
    sheet.to_csv(p1, index=False)
    sheet.to_csv(p2, index=False)
    with open(pk, "w", encoding="utf-8") as fp:
        json.dump(dict(source_csv=os.path.abspath(args.csv), variant=v, n=n, seed=args.seed, items=key), fp, indent=2)

    print(f"Created blinded human-eval pack ({n} items, variant='{v}'):")
    print(f"  - {p1}  (send to Rater 1)")
    print(f"  - {p2}  (send to Rater 2)")
    print(f"  - {pk}  (keep secret until scoring)")
    print("\nAnnotation rubric to give raters:")
    print("  - A_correct / B_correct      : 1 if scientifically equivalent to gold_answer, else 0")
    print("  - A_hallucinated / B_halluc. : 1 if answer states a fabricated/contradictory science claim, else 0")


def _clean_bin(series, colname, rater):
    vals = pd.to_numeric(series, errors="coerce")
    if vals.isna().any():
        bad = vals[vals.isna()].index.tolist()[:5]
        sys.exit(f"{rater} has missing/non-numeric values in '{colname}' at rows {bad}")
    arr = vals.astype(int).to_numpy()
    if not set(np.unique(arr)).issubset({0, 1}):
        sys.exit(f"{rater} has values outside {{0, 1}} in '{colname}'")
    return arr


def cmd_score(args):
    meta = json.load(open(args.key, encoding="utf-8"))
    items = meta["items"]
    r1 = pd.read_csv(args.rater1).sort_values("item_id").reset_index(drop=True)
    r2 = pd.read_csv(args.rater2).sort_values("item_id").reset_index(drop=True)
    if len(r1) != len(items) or len(r2) != len(items):
        sys.exit(f"Row count mismatch: key={len(items)}, rater1={len(r1)}, rater2={len(r2)}")

    a_c1 = _clean_bin(r1["A_correct"], "A_correct", "rater1")
    b_c1 = _clean_bin(r1["B_correct"], "B_correct", "rater1")
    a_c2 = _clean_bin(r2["A_correct"], "A_correct", "rater2")
    b_c2 = _clean_bin(r2["B_correct"], "B_correct", "rater2")

    a_h1 = _clean_bin(r1["A_hallucinated"], "A_hallucinated", "rater1")
    b_h1 = _clean_bin(r1["B_hallucinated"], "B_hallucinated", "rater1")
    a_h2 = _clean_bin(r2["A_hallucinated"], "A_hallucinated", "rater2")
    b_h2 = _clean_bin(r2["B_hallucinated"], "B_hallucinated", "rater2")

    # Unblind into closed-book (cb) and RAG (rag)
    cb_c1, cb_c2, rg_c1, rg_c2 = [], [], [], []
    cb_h1, cb_h2, rg_h1, rg_h2 = [], [], [], []
    auto_cb, auto_rg = [], []
    for i, it in enumerate(items):
        if it["A_is"] == "cb":
            cb_c1.append(a_c1[i]); cb_c2.append(a_c2[i])
            rg_c1.append(b_c1[i]); rg_c2.append(b_c2[i])
            cb_h1.append(a_h1[i]); cb_h2.append(a_h2[i])
            rg_h1.append(b_h1[i]); rg_h2.append(b_h2[i])
        else:
            rg_c1.append(a_c1[i]); rg_c2.append(a_c2[i])
            cb_c1.append(b_c1[i]); cb_c2.append(b_c2[i])
            rg_h1.append(a_h1[i]); rg_h2.append(a_h2[i])
            cb_h1.append(b_h1[i]); cb_h2.append(b_h2[i])
        if it.get("cb_strict") is not None and it.get("rag_strict") is not None:
            auto_cb.append(int(it["cb_strict"] >= 0.5))
            auto_rg.append(int(it["rag_strict"] >= 0.5))

    all_c1 = np.array(cb_c1 + rg_c1)
    all_c2 = np.array(cb_c2 + rg_c2)
    all_h1 = np.array(cb_h1 + rg_h1)
    all_h2 = np.array(cb_h2 + rg_h2)

    cb_c_both = (np.array(cb_c1) & np.array(cb_c2))
    rg_c_both = (np.array(rg_c1) & np.array(rg_c2))
    cb_c_mean = 0.5 * (np.mean(cb_c1) + np.mean(cb_c2))
    rg_c_mean = 0.5 * (np.mean(rg_c1) + np.mean(rg_c2))

    cb_h_mean = 0.5 * (np.mean(cb_h1) + np.mean(cb_h2))
    rg_h_mean = 0.5 * (np.mean(rg_h1) + np.mean(rg_h2))

    print("=" * 64)
    print(f"Human Evaluation Report (N = {len(items)} questions, variant = {meta['variant']})")
    print("=" * 64)
    print(f"Inter-annotator agreement (pooled across {len(all_c1)} answers):")
    print(f"  Correctness   : agreement = {(all_c1 == all_c2).mean()*100:5.1f}%  |  Cohen's kappa = {cohen_kappa(all_c1, all_c2):.3f}")
    print(f"  Hallucination : agreement = {(all_h1 == all_h2).mean()*100:5.1f}%  |  Cohen's kappa = {cohen_kappa(all_h1, all_h2):.3f}")
    print()
    print("Unblinded Human Accuracy (mean of both raters | unanimous-both-1):")
    print(f"  Closed-book   : {cb_c_mean*100:5.1f}%  (unanimous: {cb_c_both.mean()*100:5.1f}%)")
    print(f"  RAG ({meta['variant']:<6})  : {rg_c_mean*100:5.1f}%  (unanimous: {rg_c_both.mean()*100:5.1f}%)")
    print(f"  Delta (RAG-CB): {(rg_c_mean - cb_c_mean)*100:+5.1f} pts")
    print()
    print("Unblinded Human Hallucination Rate (mean of both raters):")
    print(f"  Closed-book   : {cb_h_mean*100:5.1f}%")
    print(f"  RAG ({meta['variant']:<6})  : {rg_h_mean*100:5.1f}%")
    print(f"  Delta (RAG-CB): {(rg_h_mean - cb_h_mean)*100:+5.1f} pts")
    if auto_cb:
        # Compare strict EM against unanimous human correctness (or rater1/rater2 average)
        hum_all = ((all_c1 + all_c2) >= 2).astype(int)
        aut_all = np.array(auto_cb + auto_rg)
        print()
        print("Automatic strict EM vs Unanimous Human Correctness:")
        print(f"  Agreement = {(aut_all == hum_all).mean()*100:5.1f}%  |  Cohen's kappa = {cohen_kappa(aut_all, hum_all):.3f}")
        print(f"  False negatives of strict EM (human=1, EM=0): {((hum_all == 1) & (aut_all == 0)).mean()*100:5.1f}%")
        print(f"  False positives of strict EM (human=0, EM=1): {((hum_all == 0) & (aut_all == 1)).mean()*100:5.1f}%")


def main():
    ap = argparse.ArgumentParser(description="Two-rater blinded human evaluation helper.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("sample", help="Create blinded rater1.csv, rater2.csv, and key.json")
    sp.add_argument("csv", help="Path to collect_<run>_sciq.csv")
    sp.add_argument("--variant", default="rrf", help="RAG variant column prefix (default: rrf)")
    sp.add_argument("--n", type=int, default=120, help="Number of questions to sample (default: 120)")
    sp.add_argument("--seed", type=int, default=42, help="Random seed")
    sp.add_argument("--out", default="human_eval", help="Output folder")
    sp.set_defaults(func=cmd_sample)

    sc = sub.add_parser("score", help="Unblind and compute Cohen's kappa + metrics")
    sc.add_argument("key", help="Path to key.json")
    sc.add_argument("rater1", help="Path to completed rater1.csv")
    sc.add_argument("rater2", help="Path to completed rater2.csv")
    sc.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
