#!/usr/bin/env python3
"""Analysis for: "Can Retriever Confidence Decide When to Retrieve? A Controlled Study of RAG for Fine-Tuned Small Models".

Input : a folder with files written by the study notebooks (collect_<run>_<dataset>.csv, manifest_<run>.json)
Run   : python analyze_study.py <folder> [--out <folder>] [--variants dense rerank rrf]
Output: STUDY_SUMMARY.md, tables_*.csv, and fig_*.png

Definitions
  correct(cond)  SciQ: strict exact match (0/1)  |  multiple choice: 1 if highest mean log-likelihood option is right
  helps          correct(RAG) - correct(closed-book)  in {-1, 0, +1}
  gate score     oriented so HIGHER = "retrieve"; AUROC > 0.5 = signal points the right way
  gate accuracy  accuracy of "use RAG if gate fires else closed-book"; fitted on one random half, scored on the other (30 splits)
  p_val          two-sided paired bootstrap p-value for H0: mean(RAG - closed-book) == 0
"""
import sys, os, re, glob, json, argparse, zlib
import numpy as np
import pandas as pd
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    plt = None
    HAS_MPL = False
    print("WARNING: matplotlib not installed — tables and STUDY_SUMMARY.md will be written, figures skipped.")

ap = argparse.ArgumentParser(description="Analyze RAG & gating study outputs.")
ap.add_argument("folder", help="Folder containing collect_<run>_<dataset>.csv files")
ap.add_argument("--out", default=None, help="Output folder (default: same as input folder)")
ap.add_argument("--variants", nargs="+", default=["dense", "rerank", "rrf"],
                help="Retrieval variants to analyze (default: dense rerank rrf)")
ap.add_argument("--splits", type=int, default=30, help="Random 50/50 held-out splits for gate evaluation")
ap.add_argument("--boot", type=int, default=10000, help="Bootstrap resamples for CIs and p-values")
ap.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
A = ap.parse_args()

OUT = A.out or A.folder
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(A.seed)

def sub_rng(tag):
    """Order-invariant per-item RNG so adding/removing CSVs never alters other runs."""
    return np.random.default_rng((A.seed * 1000003 + zlib.crc32(tag.encode("utf-8"))) & 0xFFFFFFFF)

RETRIEVER = [
    "dense_top_sim", "dense_margin",
    "bm25_top", "bm25_share", "dense_bm25_overlap3",
    "rerank_top", "rerank_margin",
    "rrf_top", "rrf_margin",
]
# Model-uncertainty signals, oriented so HIGHER = less confident = "retrieve"
UNC_SCIQ = {
    "cb_mean_lp": -1,
    "cb_min_lp": -1,
    "cb_first_lp": -1,
    "cb_first_ent": 1,
    "cb_agree": -1,
    "cb_ndistinct": 1,
}
UNC_MC = {
    "cb_margin": -1,
    "cb_ent": 1,
    "cb_pmax": -1,
}

# ---------------------------------------------------------------------------------------------- loading
runs = {}
for f in sorted(glob.glob(os.path.join(A.folder, "collect_*_*.csv"))):
    m = re.match(r"collect_(.+)_(sciq|arc_easy|arc_challenge|obqa)\.csv$", os.path.basename(f))
    if m:
        runs[(m.group(1), m.group(2))] = pd.read_csv(f)
if not runs:
    sys.exit("No collect_<run>_<dataset>.csv files found in " + A.folder)

def split_run(r):
    m = re.match(r"(.+?)(?:__s(\d+))?$", r)
    return m.group(1), m.group(2)

print("Loaded:", {f"{r}/{d}": len(x) for (r, d), x in runs.items()})

def corr(df, cond):
    for c in (f"{cond}_strict", f"{cond}_correct"):
        if c in df.columns:
            return df[c].to_numpy(float)
    return None

def f1_col(df, cond):
    c = f"{cond}_f1"
    return df[c].to_numpy(float) if c in df.columns else None

def auc(score, y):
    s = pd.Series(score)
    ok = s.notna().to_numpy()
    s = s[ok]
    y = np.asarray(y)[ok]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 < 5 or n0 < 5:
        return np.nan
    r = s.rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

def boot_mean_ci_p(diff, B=None, r_local=None):
    """Bootstrap mean, 95% CI, and two-sided paired p-value for diff = RAG - CB."""
    x = np.asarray(diff, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, np.nan
    B = B or A.boot
    g = r_local if r_local is not None else rng
    idx = g.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    est = float(x.mean())
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    # Two-sided paired bootstrap p-value via centered null distribution
    centered = x - est
    null_means = centered[idx].mean(axis=1)
    p_val = float((np.abs(null_means) >= abs(est) - 1e-12).mean())
    return est, lo, hi, p_val

def boot_auc_ci(score, y, B=300, r_local=None):
    score = np.asarray(score, float)
    y = np.asarray(y)
    n = len(y)
    g = r_local if r_local is not None else rng
    v = []
    for _ in range(B):
        i = g.integers(0, n, n)
        a = auc(score[i], y[i])
        if not np.isnan(a):
            v.append(a)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 20 else (np.nan, np.nan)

def fmt_p(p):
    if p is None or (isinstance(p, (float, np.floating)) and np.isnan(p)):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"

def md(df, fmt="{:.3f}"):
    if df is None or len(df) == 0:
        return "_(none)_"
    L = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for col, v in zip(df.columns, r.values):
            if col.endswith("p_val"):
                cells.append(fmt_p(v))
            elif isinstance(v, (float, np.floating)):
                cells.append("—" if np.isnan(v) else fmt.format(v))
            else:
                cells.append(str(v))
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)

# ---------------------------------------------------------------------------------------------- ridge logistic regression (Newton)
def fit_logit(X, y, lam=1.0, it=30):
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    R = lam * np.eye(Z.shape[1])
    R[0, 0] = 0.0
    for _ in range(it):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + R @ w
        H = (Z * (p * (1.0 - p))[:, None]).T @ Z + R + 1e-6 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return mu, sd, w

def predict_logit(model, X):
    mu, sd, w = model
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))

def impute_nan_cols(X_full, tr_idx):
    """Impute NaN with train median; if an entire column is NaN on train, fall back to 0.0."""
    sub = X_full[tr_idx]
    all_nan = np.all(np.isnan(sub), axis=0)
    med = np.zeros(sub.shape[1], dtype=float)
    if (~all_nan).any():
        med[~all_nan] = np.nanmedian(sub[:, ~all_nan], axis=0)
    return np.where(np.isnan(X_full), med, X_full)

# ---------------------------------------------------------------------------------------------- main tables (T1-T4)
T1, T2, T3, T4 = [], [], [], []

def signals_for(df, ds, v):
    sig = {c: 1 for c in RETRIEVER if c in df.columns}
    sig.update({c: s for c, s in (UNC_MC if ds != "sciq" else UNC_SCIQ).items() if c in df.columns})
    if f"cb_in_top_{v}" in df.columns:
        sig[f"cb_in_top_{v}"] = 1
    return sig

for (run, ds), df in runs.items():
    cb = corr(df, "cb")
    cb_f1 = f1_col(df, "cb")
    n = len(df)
    metric = "strict EM" if ds == "sciq" else "accuracy"

    for v in A.variants:
        rg = corr(df, v)
        if cb is None or rg is None:
            continue
        d, lo, hi, p_val = boot_mean_ci_p(rg - cb, r_local=sub_rng(f"boot_em|{run}|{ds}|{v}"))

        # Token F1 (SciQ)
        rg_f1 = f1_col(df, v)
        if cb_f1 is not None and rg_f1 is not None:
            df1, f1_lo, f1_hi, f1_p = boot_mean_ci_p(rg_f1 - cb_f1, r_local=sub_rng(f"boot_f1|{run}|{ds}|{v}"))
            cb_f1_m, rg_f1_m = float(np.nanmean(cb_f1) * 100), float(np.nanmean(rg_f1) * 100)
            df1, f1_lo, f1_hi = df1 * 100, f1_lo * 100, f1_hi * 100
        else:
            cb_f1_m = rg_f1_m = df1 = f1_lo = f1_hi = f1_p = np.nan

        T1.append(dict(
            run=run, dataset=ds, n=n, metric=metric, variant=v,
            closed_book=float(np.nanmean(cb) * 100),
            rag=float(np.nanmean(rg) * 100),
            delta=d * 100, ci_lo=lo * 100, ci_hi=hi * 100, p_val=p_val,
            cb_f1=cb_f1_m, rag_f1=rg_f1_m, delta_f1=df1, f1_ci_lo=f1_lo, f1_ci_hi=f1_hi, f1_p_val=f1_p,
            best_of=float(np.nanmean(np.maximum(cb, rg)) * 100),
            chance=(float(np.mean(1.0 / df["n_options"]) * 100) if "n_options" in df.columns else np.nan),
        ))

        hit = df[f"{v}_gold_in_passages"].astype(bool).to_numpy() if f"{v}_gold_in_passages" in df.columns else None
        if hit is not None and hit.any() and (~hit).any():
            T2.append(dict(
                run=run, dataset=ds, variant=v,
                hit_rate=float(hit.mean() * 100),
                rag_when_hit=float(rg[hit].mean() * 100),
                cb_when_hit=float(cb[hit].mean() * 100),
                rag_when_miss=float(rg[~hit].mean() * 100),
                cb_when_miss=float(cb[~hit].mean() * 100),
                gain_hit=float((rg[hit] - cb[hit]).mean() * 100),
                gain_miss=float((rg[~hit] - cb[~hit]).mean() * 100),
            ))

        helps = rg - cb
        nt = helps != 0
        sig = signals_for(df, ds, v)
        for s, o in sig.items():
            x = o * df[s].astype(float).to_numpy()
            a = auc(x[nt], (helps[nt] > 0).astype(int))
            b = auc(x, (cb == 0).astype(int))
            lo_, hi_ = boot_auc_ci(x[nt], (helps[nt] > 0).astype(int), r_local=sub_rng(f"auc|{run}|{ds}|{v}|{s}")) if nt.sum() > 30 else (np.nan, np.nan)
            T3.append(dict(
                run=run, dataset=ds, variant=v, signal=s,
                kind=("retriever" if s in RETRIEVER else "support" if s.startswith("cb_in_top") else "model-uncertainty"),
                auroc_retrieval_helps=a, ci_lo=lo_, ci_hi=hi_,
                auroc_closed_book_wrong=b, n_nontied=int(nt.sum()),
            ))

        # ---- gates on held-out 50/50 splits
        cols = list(sig)
        if not cols:
            continue
        X = np.c_[[sig[c] * df[c].astype(float).to_numpy() for c in cols]].T
        kinds = {c: ("retr" if c in RETRIEVER else "sup" if c.startswith("cb_in_top") else "unc") for c in cols}
        gate_names = [
            "closed_book", "always_rag", "oracle",
            "best_single_signal", "learned_retriever_only", "learned_uncertainty_only", "learned_all",
        ]
        acc = {k: [] for k in gate_names}
        route = {k: [] for k in gate_names}

        r_gate = sub_rng(f"gate|{run}|{ds}|{v}")
        for _ in range(A.splits):
            perm = r_gate.permutation(n)
            tr, te = perm[: n // 2], perm[n // 2:]
            Xm = impute_nan_cols(X, tr)

            acc["closed_book"].append(float(cb[te].mean())); route["closed_book"].append(0.0)
            acc["always_rag"].append(float(rg[te].mean()));  route["always_rag"].append(1.0)
            acc["oracle"].append(float(np.maximum(cb[te], rg[te]).mean()))
            route["oracle"].append(float((rg[te] > cb[te]).mean()))

            # Threshold search includes -inf (always RAG) and +inf (never RAG)
            best = (-1.0, 0, -np.inf)
            for j in range(len(cols)):
                qs = np.unique(np.quantile(Xm[tr, j], np.linspace(0.05, 0.95, 19)))
                for t in np.concatenate(([-np.inf], qs, [np.inf])):
                    fire = Xm[tr, j] >= t
                    a_ = float(np.where(fire, rg[tr], cb[tr]).mean())
                    if a_ > best[0]:
                        best = (a_, j, float(t))
            fire_te = Xm[te, best[1]] >= best[2]
            acc["best_single_signal"].append(float(np.where(fire_te, rg[te], cb[te]).mean()))
            route["best_single_signal"].append(float(fire_te.mean()))

            ntr = tr[helps[tr] != 0]
            for name, sel in [
                ("learned_retriever_only", [j for j, c in enumerate(cols) if kinds[c] == "retr"]),
                ("learned_uncertainty_only", [j for j, c in enumerate(cols) if kinds[c] == "unc"]),
                ("learned_all", list(range(len(cols)))),
            ]:
                if len(sel) == 0 or len(ntr) < 20:
                    acc[name].append(np.nan)
                    route[name].append(np.nan)
                    continue
                mdl = fit_logit(Xm[ntr][:, sel], (helps[ntr] > 0).astype(float))
                p = predict_logit(mdl, Xm[te][:, sel])
                fire_l = p >= 0.5
                acc[name].append(float(np.where(fire_l, rg[te], cb[te]).mean()))
                route[name].append(float(fire_l.mean()))

        base = max(np.mean(acc["closed_book"]), np.mean(acc["always_rag"]))
        head = np.mean(acc["oracle"]) - base
        for k in gate_names:
            v_ = acc[k]
            r_ = route[k]
            m_ = float(np.nanmean(v_)) if len(v_) and not np.all(np.isnan(v_)) else np.nan
            rm_ = float(np.nanmean(r_)) if len(r_) and not np.all(np.isnan(r_)) else np.nan
            T4.append(dict(
                run=run, dataset=ds, variant=v, gate=k,
                accuracy=m_ * 100,
                rag_route_pct=rm_ * 100,
                vs_best_fixed=(m_ - base) * 100,
                headroom_captured=((m_ - base) / head * 100 if head > 1e-9 and k not in ("closed_book", "always_rag", "oracle") else np.nan),
            ))

t1, t2, t3, t4 = [pd.DataFrame(x) for x in (T1, T2, T3, T4)]
for name, t in [
    ("tables_main", t1),
    ("tables_retrieval_decomposition", t2),
    ("tables_gating_signals", t3),
    ("tables_gates", t4),
]:
    t.to_csv(os.path.join(OUT, name + ".csv"), index=False)

# ---------------------------------------------------------------------------------------------- seeds (T6)
T6 = []
if len(t1):
    t1["base"] = t1.run.map(lambda r: split_run(r)[0])
    t1["seed"] = t1.run.map(lambda r: split_run(r)[1])
    for (bse, ds, v), g in t1.groupby(["base", "dataset", "variant"]):
        if g.seed.notna().sum() >= 2:
            T6.append(dict(
                run=bse, dataset=ds, variant=v, n_seeds=len(g),
                closed_book_mean=g.closed_book.mean(), closed_book_sd=g.closed_book.std(ddof=1),
                rag_mean=g.rag.mean(), rag_sd=g.rag.std(ddof=1),
                delta_mean=g.delta.mean(), delta_sd=g.delta.std(ddof=1),
                delta_min=g.delta.min(), delta_max=g.delta.max(),
                delta_f1_mean=g.delta_f1.mean() if g.delta_f1.notna().any() else np.nan,
                delta_f1_sd=g.delta_f1.std(ddof=1) if g.delta_f1.notna().sum() >= 2 else np.nan,
                seeds_where_rag_better=int((g.delta > 0).sum()),
            ))
t6 = pd.DataFrame(T6)
t6.to_csv(os.path.join(OUT, "tables_seed_range.csv"), index=False)

# ---------------------------------------------------------------------------------------------- bottleneck (T7)
T7 = []
for (run, ds), df in runs.items():
    cb = corr(df, "cb")
    gold = corr(df, "gold")
    gold_pct = float(np.nanmean(gold) * 100) if (gold is not None and not np.all(np.isnan(gold))) else np.nan
    for v in A.variants:
        rg = corr(df, v)
        hit = df[f"{v}_gold_in_passages"].astype(bool).to_numpy() if f"{v}_gold_in_passages" in df.columns else None
        if cb is None or rg is None or hit is None or not hit.any() or hit.all():
            continue
        gh = float((rg[hit] - cb[hit]).mean() * 100)
        gm = float((rg[~hit] - cb[~hit]).mean() * 100)
        h = float(hit.mean())
        if gh > 0 and gm < 0:
            h_star = 100.0 * (-gm) / (gh - gm)
        elif gh > 0 and gm >= 0:
            h_star = 0.0
        else:
            h_star = np.nan
        T7.append(dict(
            run=run, dataset=ds, variant=v,
            closed_book=float(cb.mean() * 100),
            rag=float(rg.mean() * 100),
            best_of_routing=float(np.maximum(cb, rg).mean() * 100),
            gold_context=gold_pct,
            hit_rate=h * 100,
            h_star_breakeven=h_star,
            rag_when_hit=float(rg[hit].mean() * 100),
            rag_when_miss=float(rg[~hit].mean() * 100),
            gain_when_hit=gh,
            gain_when_miss=gm,
            total_gain_check=h * gh + (1.0 - h) * gm,
        ))
t7 = pd.DataFrame(T7)
t7.to_csv(os.path.join(OUT, "tables_bottleneck.csv"), index=False)

# ---------------------------------------------------------------------------------------------- bug-reversal study (T5)
# FIX: uses main_v (A.variants[-1], e.g. 'rrf') consistently with all other figures!
main_v = A.variants[-1]
REC = ["legacy", "eot_only", "prompt_only", "fixed"]
T5 = []
for (run, ds), df in runs.items():
    m = re.match(r"(.+?)_(legacy|eot_only|prompt_only|fixed)(?:__s(\d+))?$", run)
    if ds != "sciq" or not m:
        continue
    cb = corr(df, "cb")
    rg = corr(df, main_v)
    if cb is None or rg is None:
        continue
    d, lo, hi, p_val = boot_mean_ci_p(rg - cb, r_local=sub_rng(f"boot_em|{run}|{ds}|{main_v}"))
    dsoft = float((df[f"{main_v}_soft"] - df["cb_soft"]).mean() * 100) if f"{main_v}_soft" in df.columns else np.nan
    cb_f1 = f1_col(df, "cb")
    rg_f1 = f1_col(df, main_v)
    df1 = float(np.nanmean(rg_f1 - cb_f1) * 100) if (cb_f1 is not None and rg_f1 is not None) else np.nan
    T5.append(dict(
        model=m.group(1), recipe=m.group(2), seed=m.group(3) or "42", variant=main_v,
        cb_strict_em=float(cb.mean() * 100),
        rag_strict_em=float(rg.mean() * 100),
        delta_strict=d * 100, ci_lo=lo * 100, ci_hi=hi * 100, p_val=p_val,
        delta_f1=df1,
        delta_soft_em=dsoft,
        cb_avg_words=float(df["cb_ans"].astype(str).str.split().str.len().mean()) if "cb_ans" in df.columns else np.nan,
    ))
t5 = pd.DataFrame(T5)
if len(t5):
    t5["order"] = t5["recipe"].map({r: i for i, r in enumerate(REC)})
    t5 = t5.sort_values(["model", "order", "seed"]).drop(columns="order")
    t5.to_csv(os.path.join(OUT, "tables_bug_reversal.csv"), index=False)
    t5m = t5.groupby(["model", "recipe"], sort=False).agg(
        n_seeds=("delta_strict", "size"),
        cb_strict_em=("cb_strict_em", "mean"),
        rag_strict_em=("rag_strict_em", "mean"),
        delta_strict=("delta_strict", "mean"),
        delta_sd=("delta_strict", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
        ci_lo=("ci_lo", "mean"),
        ci_hi=("ci_hi", "mean"),
        delta_f1=("delta_f1", "mean"),
        delta_soft_em=("delta_soft_em", "mean"),
        cb_avg_words=("cb_avg_words", "mean"),
    ).reset_index()
else:
    t5m = t5

# ---------------------------------------------------------------------------------------------- derailment & post-RAG arbitration (T8)
T8 = []
for (run, ds), df in runs.items():
    cb = corr(df, "cb")
    rg = corr(df, main_v)
    if cb is None or rg is None:
        continue
    hit = df[f"{main_v}_gold_in_passages"].astype(bool).to_numpy() if f"{main_v}_gold_in_passages" in df.columns else None
    cb_conf_col = "cb_mean_lp" if ds == "sciq" else "cb_pmax"
    rg_conf_col = f"{main_v}_mean_lp" if ds == "sciq" else f"{main_v}_pmax"
    cb_conf = df[cb_conf_col].astype(float).to_numpy() if cb_conf_col in df.columns else None
    rg_conf = df[rg_conf_col].astype(float).to_numpy() if rg_conf_col in df.columns else None

    n_cb_miss = int(((cb == 1) & (~hit)).sum()) if hit is not None else 0
    derailed = (cb == 1) & (~hit) & (rg == 0) if hit is not None else np.zeros(len(cb), dtype=bool)
    derail_rate = (float(derailed.sum()) / n_cb_miss * 100.0) if n_cb_miss > 0 else np.nan
    overconf_rate = (
        float((rg_conf[derailed] > cb_conf[derailed]).mean() * 100.0)
        if (derailed.sum() > 0 and cb_conf is not None and rg_conf is not None)
        else np.nan
    )
    copied_top1 = (
        float(df.loc[derailed, f"{main_v}_ans_in_top"].astype(bool).mean() * 100.0)
        if (derailed.sum() > 0 and f"{main_v}_ans_in_top" in df.columns)
        else np.nan
    )

    # Pre-RAG vs Post-RAG held-out comparison (30 splits)
    pre_sig = signals_for(df, ds, main_v)
    post_extra = (
        {f"{main_v}_mean_lp": 1, f"{main_v}_first_ent": -1, f"{main_v}_ans_in_top": 1}
        if ds == "sciq"
        else {f"{main_v}_margin": 1, f"{main_v}_ent": -1, f"{main_v}_pmax": 1}
    )
    post_sig = dict(pre_sig)
    for k_, s_ in post_extra.items():
        if k_ in df.columns:
            post_sig[k_] = s_
    pre_cols = list(pre_sig)
    post_cols = list(post_sig)
    X_pre = np.c_[[pre_sig[c] * df[c].astype(float).to_numpy() for c in pre_cols]].T
    X_post = np.c_[[post_sig[c] * df[c].astype(float).to_numpy() for c in post_cols]].T
    if cb_conf is not None and rg_conf is not None:
        X_post = np.c_[X_post, rg_conf - cb_conf]

    n = len(df)
    helps = rg - cb
    asym_diff = (
        (df[f"{main_v}_mean_lp"].astype(float) - df["cb_mean_lp"].astype(float)).to_numpy()
        if (ds == "sciq" and f"{main_v}_mean_lp" in df.columns and "cb_mean_lp" in df.columns)
        else (df[f"{main_v}_margin"].astype(float) - df["cb_margin"].astype(float)).to_numpy()
        if (f"{main_v}_margin" in df.columns and "cb_margin" in df.columns)
        else None
    )
    b_cb, b_rg, b_or, b_pre, b_pick, b_post, b_asym, b_taus, b_der_asym = [], [], [], [], [], [], [], [], []
    r_arb = sub_rng(f"gate|{run}|{ds}|{main_v}")
    for _ in range(A.splits):
        perm = r_arb.permutation(n)
        tr, te = perm[: n // 2], perm[n // 2:]
        X_pre_m = impute_nan_cols(X_pre, tr)
        X_post_m = impute_nan_cols(X_post, tr)
        b_cb.append(float(cb[te].mean()))
        b_rg.append(float(rg[te].mean()))
        b_or.append(float(np.maximum(cb[te], rg[te]).mean()))
        if cb_conf is not None and rg_conf is not None:
            b_pick.append(float(np.where(rg_conf[te] > cb_conf[te], rg[te], cb[te]).mean()))
        else:
            b_pick.append(np.nan)
        if asym_diff is not None and not np.all(np.isnan(asym_diff[tr])):
            dm = np.where(np.isnan(asym_diff), float(np.nanmedian(asym_diff[tr])), asym_diff)
            grid = np.concatenate(([-np.inf], np.unique(np.quantile(dm[tr], np.linspace(0.05, 0.95, 37))), [np.inf]))
            best_t = (-1.0, 0.0)
            for t_ in grid:
                a_ = float(np.where(dm[tr] >= t_, rg[tr], cb[tr]).mean())
                if a_ > best_t[0]:
                    best_t = (a_, float(t_))
            fire_a = dm[te] >= best_t[1]
            b_asym.append(float(np.where(fire_a, rg[te], cb[te]).mean()))
            b_taus.append(best_t[1])
            if hit is not None:
                cb_m_te = (cb[te] == 1) & (~hit[te])
                if cb_m_te.sum() > 0:
                    b_der_asym.append(float((cb_m_te & fire_a & (rg[te] == 0)).sum() / cb_m_te.sum() * 100.0))
        else:
            b_asym.append(np.nan)
        ntr = tr[helps[tr] != 0]
        if len(ntr) >= 20:
            m_pre = fit_logit(X_pre_m[ntr], (helps[ntr] > 0).astype(float))
            b_pre.append(float(np.where(predict_logit(m_pre, X_pre_m[te]) >= 0.5, rg[te], cb[te]).mean()))
            m_post = fit_logit(X_post_m[ntr], (helps[ntr] > 0).astype(float))
            b_post.append(float(np.where(predict_logit(m_post, X_post_m[te]) >= 0.5, rg[te], cb[te]).mean()))
        else:
            b_pre.append(np.nan); b_post.append(np.nan)

    base = max(float(np.mean(b_cb)), float(np.mean(b_rg)))
    orac = float(np.mean(b_or))
    head = orac - base
    pre_m = float(np.nanmean(b_pre))
    pick_m = float(np.nanmean(b_pick))
    post_m = float(np.nanmean(b_post))
    asym_m = float(np.nanmean(b_asym)) if b_asym and not np.all(np.isnan(b_asym)) else np.nan
    der_asym_m = float(np.nanmean(b_der_asym)) if b_der_asym else np.nan
    tau_med = float(np.median(b_taus)) if b_taus else np.nan
    T8.append(dict(
        run=run, dataset=ds, variant=main_v,
        n_cb_right_miss=n_cb_miss,
        derail_rate_pct=derail_rate,
        derail_after_asym_pct=der_asym_m,
        rag_more_confident_on_derail_pct=overconf_rate,
        copied_top1_on_derail_pct=copied_top1,
        best_fixed_acc=base * 100,
        pre_rag_learned_acc=pre_m * 100,
        post_rag_pick_conf_acc=pick_m * 100,
        post_rag_asym_acc=asym_m * 100,
        post_rag_learned_acc=post_m * 100,
        oracle_acc=orac * 100,
        pre_headroom_pct=((pre_m - base) / head * 100 if head > 1e-9 else np.nan),
        asym_headroom_pct=((asym_m - base) / head * 100 if (head > 1e-9 and not np.isnan(asym_m)) else np.nan),
        post_headroom_pct=((post_m - base) / head * 100 if head > 1e-9 else np.nan),
        tau_median=tau_med,
    ))
t8 = pd.DataFrame(T8)
t8.to_csv(os.path.join(OUT, "tables_derailment_and_arbitration.csv"), index=False)

# ---------------------------------------------------------------------------------------------- figures (300 DPI)
if HAS_MPL and len(t1):
    d = t1[t1.variant == main_v].reset_index(drop=True)
    if len(d):
        fig, ax = plt.subplots(figsize=(7.8, max(2.6, 0.36 * len(d) + 1.6)))
        for i, r in d.iterrows():
            col = "#009E73" if r.ci_lo > 0 else "#D55E00" if r.ci_hi < 0 else "#7f7f7f"
            ax.errorbar(r.delta, i, xerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]],
                        fmt="o", color=col, ecolor="black", capsize=3)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([f"{a} / {b}" for a, b in zip(d.run, d.dataset)], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(f"RAG ({main_v}) - closed-book, points (95% CI)")
        ax.set_title("Does retrieval help? (green = helps, red = hurts, grey = unclear)", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_rag_vs_closed_book.png"), dpi=300)
        plt.close(fig)

if HAS_MPL and len(t3):
    d = t3[t3.variant == main_v].pivot_table(index="signal", columns=["run", "dataset"], values="auroc_retrieval_helps")
    if d.shape[1] and d.shape[0]:
        fig, ax = plt.subplots(figsize=(max(5.5, 1.0 + 0.9 * d.shape[1]), max(3.5, 0.32 * len(d) + 1.6)))
        im = ax.imshow(d.values, cmap="RdBu_r", vmin=0.3, vmax=0.7, aspect="auto")
        ax.set_xticks(range(d.shape[1]))
        ax.set_xticklabels([f"{a}\n{b}" for a, b in d.columns], fontsize=6.5, rotation=35, ha="right")
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels(d.index, fontsize=7.5)
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                if not np.isnan(d.values[i, j]):
                    ax.text(j, i, f"{d.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
        fig.colorbar(im, ax=ax, fraction=0.03)
        ax.set_title(f"AUROC of each signal for 'retrieval helps' ({main_v}; 0.5 = chance)", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_signal_auroc.png"), dpi=300)
        plt.close(fig)

if HAS_MPL and len(t4):
    d = t4[(t4.variant == main_v) & t4.gate.isin(["best_single_signal", "learned_retriever_only", "learned_uncertainty_only", "learned_all"])]
    p = d.pivot_table(index=["run", "dataset"], columns="gate", values="headroom_captured")
    if len(p):
        fig, ax = plt.subplots(figsize=(8.2, max(2.8, 0.36 * len(p) + 1.8)))
        w = 0.2
        cols_p = ["best_single_signal", "learned_retriever_only", "learned_uncertainty_only", "learned_all"]
        colors = ["#999999", "#E69F00", "#0072B2", "#009E73"]
        for k, c in enumerate(cols_p):
            if c in p:
                ax.barh(np.arange(len(p)) + (k - 1.5) * w, p[c].fillna(0), height=w, color=colors[k], label=c.replace("_", " "))
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(p)))
        ax.set_yticklabels([f"{a} / {b}" for a, b in p.index], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlabel("% of oracle-routing headroom captured (held-out)")
        ax.legend(fontsize=7.5, frameon=False)
        ax.set_title(f"Can a gate capture oracle-routing headroom? ({main_v})", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_gate_headroom.png"), dpi=300)
        plt.close(fig)

if HAS_MPL and len(t5):
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    models = list(t5m.model.unique())
    w = 0.75 / max(1, len(models))
    for k, mname in enumerate(models):
        d = t5m[t5m.model == mname].set_index("recipe").reindex(REC)
        err = np.where(d.delta_sd.notna(), d.delta_sd, 0.5 * (d.ci_hi - d.ci_lo))
        ax.bar(np.arange(4) + k * w, d.delta_strict.fillna(0), w, yerr=np.nan_to_num(err), capsize=3, label=mname)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(4) + w * (len(models) - 1) / 2)
    ax.set_xticklabels(["legacy\n(both bugs)", "+ EOT\ntrained", "+ prompts\nmatched", "fixed\n(both)"], fontsize=8)
    ax.set_ylabel(f"RAG ({main_v}) - closed-book, strict EM (pts)")
    ax.set_title("Pipeline bugs can reverse the RAG conclusion", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_bug_reversal.png"), dpi=300)
    plt.close(fig)

if HAS_MPL and len(t7):
    d = t7[t7.variant == main_v].reset_index(drop=True)
    if len(d):
        lab = [f"{a} / {b}" for a, b in zip(d.run, d.dataset)]
        fig, ax = plt.subplots(1, 2, figsize=(11.2, max(3.0, 0.38 * len(d) + 1.9)))
        y = np.arange(len(d))
        for k, (col, name, colr) in enumerate([
            ("closed_book", "closed-book", "#999999"),
            ("rag", f"RAG ({main_v})", "#0072B2"),
            ("best_of_routing", "oracle routing", "#E69F00"),
            ("gold_context", "gold passage (SciQ)", "#009E73"),
        ]):
            ax[0].barh(y + (k - 1.5) * 0.2, d[col].fillna(0), 0.2, color=colr, label=name)
        ax[0].set_yticks(y)
        ax[0].set_yticklabels(lab, fontsize=7.5)
        ax[0].invert_yaxis()
        ax[0].set_xlabel("accuracy / strict EM (%)")
        ax[0].legend(fontsize=7, frameon=False)
        ax[0].set_title("(a) Reader vs retrieval: gap to gold passage", fontsize=9.5)

        ax[1].barh(y - 0.18, d.gain_when_hit, 0.36, color="#009E73", label="retrieval hit")
        ax[1].barh(y + 0.18, d.gain_when_miss, 0.36, color="#D55E00", label="retrieval miss")
        ax[1].axvline(0, color="black", lw=0.8)
        ax[1].set_yticks(y)
        ax[1].set_yticklabels([])
        ax[1].invert_yaxis()
        ax[1].set_xlabel("RAG - closed-book (points)")
        ax[1].legend(fontsize=7.5, frameon=False)
        ax[1].set_title("(b) RAG helps on hit and hurts on miss", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_bottleneck.png"), dpi=300)
        plt.close(fig)

# ---------------------------------------------------------------------------------------------- Markdown summary
t1_cols = ["run", "dataset", "n", "metric", "variant", "closed_book", "rag", "delta", "ci_lo", "ci_hi", "p_val", "chance"]
t1_f1 = t1[t1["dataset"] == "sciq"][["run", "n", "variant", "cb_f1", "rag_f1", "delta_f1", "f1_ci_lo", "f1_ci_hi", "f1_p_val"]] if len(t1) else pd.DataFrame()

L = [
    "# Study summary",
    "",
    f"Runs analysed: {sorted({r for r, _ in runs})}; datasets: {sorted({d for _, d in runs})}. "
    f"Retrieval variants: {A.variants} (main figure variant: `{main_v}`). "
    f"Gates fitted on one random half and scored on the other ({A.splits} splits); CIs and p-values via {A.boot} paired bootstrap resamples.",
    "",
    "## 1a. Does retrieval help? (Primary metric: Strict EM on SciQ / Accuracy on MC; 95% CI & two-sided paired bootstrap p-value)",
    md(t1[t1_cols] if len(t1) else t1, "{:.1f}"),
    "",
    "## 1b. SciQ Token F1 (RAG - closed-book, points, 95% CI & p-value)",
    md(t1_f1, "{:.1f}"),
    "",
    "## 2. Retrieval hit vs miss decomposition (answer string inside top-3 retrieved passages)",
    md(t2, "{:.1f}"),
    "",
    "## 3. Which signal predicts when retrieval helps? (AUROC on non-tied questions; 0.5 = chance; higher = retrieve)",
    md(
        t3.sort_values(["dataset", "run", "variant", "auroc_retrieval_helps"], ascending=[True, True, True, False])[
            ["run", "dataset", "variant", "signal", "kind", "auroc_retrieval_helps", "ci_lo", "ci_hi", "auroc_closed_book_wrong", "n_nontied"]
        ] if len(t3) else t3,
        "{:.3f}",
    ),
    "",
    "## 4. Held-out gates (accuracy %, % routed to RAG, gain vs best fixed policy, % oracle headroom captured)",
    md(t4, "{:.1f}"),
    "",
    "## 5. Reader vs retrieval bottleneck (total gain = hit_rate * gain_when_hit + (1 - hit_rate) * gain_when_miss)",
    md(t7, "{:.1f}"),
    "",
]
if len(t6):
    L += ["## 6. Seed stability (runs named `<run>__s<seed>`)", md(t6, "{:.1f}"), ""]
if len(t5):
    L += [
        f"## 7. Pipeline-bug reversal study (SciQ, variant `{main_v}`)",
        md(t5m, "{:.1f}"),
        "",
        "Per seed:",
        md(t5, "{:.1f}"),
        "",
    ]
if len(t8):
    L += [
        f"## 8. Confident context derailment & pre-RAG vs. post-RAG arbitration (variant `{main_v}`)",
        md(t8, "{:.1f}"),
        "",
    ]

L += [
    "## How to read this for the ACL paper",
    "- **Compare `dense` vs `rerank` vs `rrf`** in Table 1a/1b to check whether reranking or BM25+RRF adds real gains.",
    "- **Compare `learned_retriever_only` vs `learned_uncertainty_only` vs `learned_all`** in Table 4 (`vs_best_fixed` & `headroom_captured`): that directly answers the title question.",
    "- **Check `rag_route_pct`** in Table 4 to see if the gate collapses to always-RAG (~80–100%) or never-RAG (~0%).",
    "- **Table 5** decomposes the bottleneck: `gold_context - rag` is the retrieval gap, and `best_of_routing - max(closed_book, rag)` is the routing headroom.",
]

summary_path = os.path.join(OUT, "STUDY_SUMMARY.md")
with open(summary_path, "w", encoding="utf-8") as fp:
    fp.write("\n".join(L) + "\n")

figs = sorted(f for f in os.listdir(OUT) if f.startswith("fig_") and f.endswith(".png"))
print(f"Written: {summary_path} | tables: tables_*.csv | figures: {figs}")
