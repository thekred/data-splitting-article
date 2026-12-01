# -*- coding: utf-8 -*-
"""
make_tables.py — post-processing of bgl_final_v2.py and lmdg_final_v2.py results.
Does not train anything: reads precomputed CSVs and builds tables and figures for the paper.

Input (from --in_dir):
    bgl_results_v2.csv, bgl_folds_v2.csv            (bgl_final_v2.py)
    rnd_W*.csv, time_W*.csv, host_W*.csv            (lmdg_final_v2.py)

Output (to --out_dir):
    T_*.csv          numerical tables
    tables.md        all tables in a single Markdown file
    fig_*.png        figures (300 DPI)

Usage:
    python make_tables.py --in_dir . --out_dir tables_out_en
    python make_tables.py --lang ru          # Russian labels if needed
"""
import argparse
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser(description="Tables and figures from v2 results")
ap.add_argument("--in_dir", default=".")
ap.add_argument("--out_dir", default="tables_out")
ap.add_argument("--margin", type=float, default=0.05, help="practical significance threshold ΔROC-AUC")
ap.add_argument("--min_anom_bgl", type=int, default=30, help="min anomalous windows in BGL test block")
ap.add_argument("--min_anom_time", type=int, default=15, help="min anomalous windows per LMDG day")
ap.add_argument("--n_boot", type=int, default=2000, help="bootstrap iterations for CIs")
ap.add_argument("--n_boot_h3", type=int, default=5000, help="bootstrap iterations for H3 comparison")
ap.add_argument("--lang", choices=["ru", "en"], default="en")
ap.add_argument("--no_figs", action="store_true")
a = ap.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
MARGIN = a.margin
RU = a.lang == "ru"
MODELS = ["PCA", "AE", "IF", "OOV_only"]
COL = {"PCA": "#1f77b4", "AE": "#d62728", "IF": "#9467bd", "OOV_only": "#2ca02c"}
MD = []


def T(ru, en):
    return ru if RU else en


# ------------------------------------------------------------------ utilities
def need(path):
    p = os.path.join(a.in_dir, path)
    if not os.path.exists(p):
        sys.exit(f"File not found: {p}\nSpecify the results directory via --in_dir")
    return p


def boot_iid(x, n_boot=2000, seed=42):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_block(x, block_len=2, n_boot=2000, seed=42):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(seed)
    n_blk = (n + block_len - 1) // block_len
    means = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.randint(0, max(1, n - block_len + 1), size=n_blk)
        means[b] = np.concatenate([x[s:s + block_len] for s in st])[:n].mean()
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def equiv_status(lo, hi, margin=MARGIN):
    if np.isnan(lo) or np.isnan(hi):
        return T("недостаточно данных", "insufficient data")
    if lo >= margin:
        return T(f"деградация ≥ {margin:.2f} (ДИ выше порога)", f"degradation ≥ {margin:.2f} (CI above threshold)")
    if lo >= -margin and hi <= margin:
        return T(f"эквивалентность (ДИ внутри ±{margin:.2f})", f"equivalence (CI within ±{margin:.2f})")
    return T(f"ДИ пересекает границу {margin:.2f}", f"CI crosses the {margin:.2f} boundary")


def sp(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mk = ~(np.isnan(x) | np.isnan(y))
    if mk.sum() < 3 or np.std(x[mk]) == 0 or np.std(y[mk]) == 0:
        return np.nan, np.nan, int(mk.sum())
    r, p = spearmanr(x[mk], y[mk])
    return float(r), float(p), int(mk.sum())


def wil(x):
    try:
        return float(wilcoxon(x)[1])
    except Exception:
        return np.nan


def fmt_cell(v, col):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if col.startswith("p_") or col.endswith("_p") or col == "p":
            return f"{v:.2e}" if v < 1e-3 else f"{v:.3f}"
        if any(k in col for k in ("PR", "prev", "lift")):
            return f"{v:.5f}" if "lift" not in col else f"{v:.1f}"
        return f"{v:.3f}"
    return str(v)


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt_cell(r[c], c) for c in cols) + " |")
    return "\n".join(out)


def save(df, name, title, note=""):
    path = os.path.join(a.out_dir, f"{name}.csv")
    df.to_csv(path, index=False, float_format="%.6g", encoding="utf-8-sig")
    MD.append(f"\n## {title}\n")
    if note:
        MD.append(f"_{note}_\n")
    MD.append(md_table(df) + "\n")
    print(f"  {name}.csv  ({len(df)} rows)")


def pm(g, col, nd=3):
    m, s = g[col].mean(), g[col].std()
    if np.isnan(m):
        return "—"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if not np.isnan(s) else f"{m:.{nd}f}"


# ================================================================== BGL
print("BGL...")
bgl = pd.read_csv(need("bgl_results_v2.csv"))
folds = pd.read_csv(need("bgl_folds_v2.csv"))
WS_B = sorted(bgl["W"].unique())
RND_SCHEMES = ["S1a_overlap_clean", "S1b_random", "S5_blocked"]
METRICS_B = ["ROC", "PRAUC", "Precision", "Recall", "F1", "FPR"]


def c_of(s):
    return None if s == "T_last20" else int(s.split("_")[1]) / 100.0


def order_key(s):
    return 999 if s == "T_last20" else int(s.split("_")[1])


def block_label(s):
    if s == "T_last20":
        return T("80–100% (обуч. 0–70%)", "80–100% (train 0–70%)")
    c = c_of(s)
    return f"{int(round((c + 0.05) * 100))}–{int(round((c + 0.15) * 100))}%"


def chrono_schemes(w):
    f = folds[(folds["W"] == w) & (folds["group"] == "chrono") & (folds["test_anom"] >= a.min_anom_bgl)]
    return sorted(f["scheme"].unique(), key=order_key)


main = bgl[bgl["ablation"] == "with_OOV"]

# --- T1: BGL random schemes
rows = []
for w in WS_B:
    for m in MODELS:
        for s in RND_SCHEMES:
            g = main[(main.W == w) & (main.model == m) & (main.scheme == s)]
            if g.empty:
                continue
            r = dict(W=w, model=m, scheme=s)
            for k in METRICS_B:
                r[k] = g[k].mean()
                r[k + "_std"] = g[k].std()
            r["shuf_ROC"] = g["shuf_ROC"].mean() if s == "S1b_random" else np.nan
            rows.append(r)
t_bgl_rnd = pd.DataFrame(rows)
save(t_bgl_rnd, "T_bgl_random_schemes",
     T("BGL: случайные схемы разделения (среднее по seeds, with_OOV)", "BGL: random splitting schemes (mean over seeds, with_OOV)"),
     T("Столбцы *_std — стандартное отклонение по seeds. shuf_ROC — контроль на перемешанных метках.",
       "*_std columns: SD over seeds. shuf_ROC: shuffled-label control."))

# --- T2: BGL chronological blocks
rows, rows_wide = [], []
for w in WS_B:
    for s in chrono_schemes(w):
        fo = folds[(folds.W == w) & (folds.scheme == s)].iloc[0]
        wide = dict(W=w, block_test=block_label(s), scheme=s, L4=fo["L4"], test_prev=fo["test_prev"], test_anom=int(fo["test_anom"]))
        for m in MODELS:
            g = main[(main.W == w) & (main.scheme == s) & (main.model == m)]
            rows.append(dict(W=w, block_test=block_label(s), scheme=s, model=m, **{k: g[k].mean() for k in METRICS_B},
                             ROC_std=g["ROC"].std()))
            wide[f"ROC_{m}"] = g["ROC"].mean()
        rows_wide.append(wide)
t_bgl_blk_all = pd.DataFrame(rows)
t_bgl_blk = pd.DataFrame(rows_wide)
save(t_bgl_blk, "T_bgl_blocks_ROC",
     T("BGL: хронологические блоки (ROC-AUC по моделям, with_OOV)", "BGL: chronological blocks (ROC-AUC by model, with_OOV)"),
     T("block_test — реальный тестовый отрезок: для схемы T_c это [c+5%; c+15%). "
       "В блоке с пустой валидацией по норме порог не определён, поэтому F1/FPR для него — NaN.",
       "block_test is the true test range: for scheme T_c it is [c+5%; c+15%). Blocks with an empty normal validation set have no threshold (F1/FPR = NaN)."))
save(t_bgl_blk_all, "T_bgl_blocks_all_metrics", T("BGL: хронологические блоки, все метрики", "BGL: chronological blocks, all metrics"))

# --- T3: decomposition & statistics
rows, h4_rows = [], []
for w in WS_B:
    blocks = chrono_schemes(w)
    for m in MODELS:
        d = main[(main.W == w) & (main.model == m)]
        s1a = d[d.scheme == "S1a_overlap_clean"]["ROC"].mean()
        s1b = d[d.scheme == "S1b_random"]["ROC"].mean()
        s5 = d[d.scheme == "S5_blocked"]["ROC"].mean()
        ch_blk = d[d.scheme.isin(blocks)].groupby("scheme")["ROC"].mean().reindex(blocks)
        drops = (s1b - ch_blk).values
        m_i, lo_i, hi_i = boot_iid(drops, a.n_boot)
        m_b, lo_b, hi_b = boot_block(drops, 2, a.n_boot)
        nonov = [b for b in blocks if b != "T_last20" and int(b.split("_")[1]) % 10 == 0]
        drop_nonov = float(np.mean([s1b - ch_blk[b] for b in nonov])) if nonov else np.nan
        rho, p, n = sp(folds[(folds.W == w) & (folds.scheme.isin(blocks))].set_index("scheme").loc[blocks, "L4"].values, ch_blk.values)
        rows.append(dict(W=w, model=m, S1a=s1a, S1b=s1b, S5=s5, Chrono=ch_blk.mean(),
                         d_overlap=s1a - s1b, d_proximity=s1b - s5, d_shift=s5 - ch_blk.mean(),
                         drop_total=m_i, CI_iid_lo=lo_i, CI_iid_hi=hi_i, CI_blk_lo=lo_b, CI_blk_hi=hi_b,
                         p_wilcoxon=wil(drops), n_blocks=len(blocks),
                         drop_nonoverlap_blocks=drop_nonov, n_nonoverlap=len(nonov),
                         status=equiv_status(lo_b, hi_b)))
        h4_rows.append(dict(setting=f"BGL, W={w}", model=m,
                            what=T("Spearman(L4, ROC) по блокам", "Spearman(L4, ROC) across blocks"),
                            rho=rho, p=p, n=n))
t_bgl_dec = pd.DataFrame(rows)
save(t_bgl_dec, "T_bgl_decomposition",
     T("BGL: разложение эффекта разделения и статистика", "BGL: decomposition of the splitting effect and statistics"),
     T("d_overlap = S1a−S1b, d_proximity = S1b−S5, d_shift = S5−Chrono. drop_total = S1b − среднее по блокам. "
       "Блоки упорядочены хронологически (T_last20 — последним); в bgl_final_v2.py он шёл первым, поэтому ДИ (и i.i.d., и блочные) могут "
       "незначительно отличаться от bgl_verdict_v2.txt. Соседние блоки перекрываются на 50% тестового отрезка, "
       "поэтому drop_nonoverlap_blocks (только c = 0.30, 0.40, …) приведён отдельно.",
       "Blocks are ordered chronologically (T_last20 last); bgl_final_v2.py put T_last20 first, so CIs (iid and block) may differ slightly "
       "from bgl_verdict_v2.txt. Adjacent test blocks overlap by 50%; drop_nonoverlap_blocks uses c = 0.30, 0.40, … only."))

# --- T4: BGL ablation
rows = []
for w in WS_B:
    blocks = chrono_schemes(w)
    for abl in ("with_OOV", "no_OOV"):
        d = bgl[(bgl.W == w) & (bgl.ablation == abl)]
        for m in ("PCA", "AE", "IF"):
            dm = d[d.model == m]
            rnd_roc = dm[dm.scheme == "S1b_random"]["ROC"].mean()
            ch = dm[dm.scheme.isin(blocks)]
            rows.append(dict(W=w, ablation=abl, model=m, ROC_rnd=rnd_roc, ROC_chrono=ch["ROC"].mean(),
                             ROC_drop=rnd_roc - ch["ROC"].mean(), PRAUC_chrono=ch["PRAUC"].mean(),
                             F1_chrono=ch["F1"].mean(), FPR_chrono=ch["FPR"].mean()))
    d = main[(main.W == w) & (main.model == "OOV_only")]
    rnd_roc = d[d.scheme == "S1b_random"]["ROC"].mean()
    ch = d[d.scheme.isin(blocks)]
    rows.append(dict(W=w, ablation="OOV_only", model="OOV_only", ROC_rnd=rnd_roc, ROC_chrono=ch["ROC"].mean(),
                     ROC_drop=rnd_roc - ch["ROC"].mean(), PRAUC_chrono=ch["PRAUC"].mean(),
                     F1_chrono=ch["F1"].mean(), FPR_chrono=ch["FPR"].mean()))
t_bgl_abl = pd.DataFrame(rows)
save(t_bgl_abl, "T_bgl_ablation", T("BGL: абляция OOV-компоненты (S1b против хронологии)", "BGL: OOV ablation (S1b vs chronological)"))

# --- T4b: OOV ablation by block
rows, summ = [], []
for w in WS_B:
    blocks = chrono_schemes(w)
    L4s = folds[folds.W == w].set_index("scheme")["L4"].reindex(blocks)
    for m in ("PCA", "AE"):
        d = bgl[(bgl.W == w) & (bgl.model == m) & (bgl.scheme.isin(blocks))]
        pv = d.pivot_table(index="scheme", columns="ablation", values="ROC", aggfunc="mean").reindex(blocks)
        delta = pv["with_OOV"] - pv["no_OOV"]
        for s_ in blocks:
            dl = delta[s_]
            eff = (T("OOV помогает", "OOV helps") if dl > MARGIN else (T("OOV вредит", "OOV hurts") if dl < -MARGIN else T("нейтрально", "neutral")))
            rows.append(dict(W=w, model=m, block_test=block_label(s_), scheme=s_, L4=L4s[s_], ROC_with_OOV=pv.loc[s_, "with_OOV"],
                             ROC_no_OOV=pv.loc[s_, "no_OOV"], delta=dl, effect=eff))
        rho, p, n = sp(L4s.values, delta.abs().values)
        h4_rows.append(dict(setting=f"BGL, W={w}", model=m,
                            what=T("Spearman(L4, |ROC с OOV − ROC без OOV|) по блокам",
                                   "Spearman(L4, |ROC with OOV − ROC without OOV|) across blocks"),
                            rho=rho, p=p, n=n))
        summ.append(dict(W=w, model=m, n_blocks=len(blocks), delta_mean=delta.mean(), delta_abs_mean=delta.abs().mean(),
                         n_OOV_hurts=int((delta < -MARGIN).sum()), n_OOV_helps=int((delta > MARGIN).sum()),
                         n_neutral=int((delta.abs() <= MARGIN).sum()), rho_L4_absdelta=rho, p=p))
t_abl_blk = pd.DataFrame(rows)
save(t_abl_blk, "T_bgl_ablation_blocks",
     T("BGL: влияние OOV-координаты по хронологическим блокам", "BGL: effect of the OOV coordinate by chronological block"),
     T("delta = ROC(with_OOV) − ROC(no_OOV). Среднее по блокам близко к нулю, но по отдельным блокам эффект достигает ±0.5 и меняет знак: "
       "OOV-координата помогает там, где новые шаблоны — это аномалии, и вредит там, где новые шаблоны появляются в нормальной активности.",
       "delta = ROC(with_OOV) − ROC(no_OOV). The mean over blocks is near zero, but per block the effect reaches ±0.5 and changes sign: "
       "the OOV coordinate helps where new templates are anomalies and hurts where new templates appear in normal activity."))
save(pd.DataFrame(summ), "T_bgl_ablation_summary", T("BGL: абляция OOV — сводка по блокам", "BGL: OOV ablation — summary over blocks"),
     T("Блоки перекрываются на 50%, n = 10, поэтому p-значения ориентировочные.", "Blocks overlap by 50%, n = 10, so p-values are indicative only."))

# ================================================================== LMDG
print("LMDG...")


def load_w(prefix):
    out = {}
    for p in sorted(glob.glob(os.path.join(a.in_dir, f"{prefix}_W*.csv"))):
        out[int(re.search(r"_W(\d+)\.csv$", p).group(1))] = pd.read_csv(p)
    if not out:
        sys.exit(f"Files {prefix}_W*.csv not found in {a.in_dir}")
    return out


RND, TIME, HOST = load_w("rnd"), load_w("time"), load_w("host")
WS_L = sorted(RND)
METRICS_L = ["ROC", "PR_AUC", "Precision", "Recall", "F1", "FPR"]

# --- T5: LMDG random split
rows = []
for w in WS_L:
    r = RND[w]
    for abl in ("with_OOV", "no_OOV"):
        for m in MODELS:
            g = r[(r.ablation == abl) & (r.model == m)]
            if g.empty:
                continue
            row = dict(W=w, ablation=abl, model=m, prev=g["prev"].mean())
            for k in METRICS_L:
                row[k] = g[k].mean()
                row[k + "_std"] = g[k].std()
            row["PR_lift"] = row["PR_AUC"] / row["prev"]
            row["shuf_ROC"] = g["shuf_ROC"].mean()
            rows.append(row)
t_l_rnd = pd.DataFrame(rows)
save(t_l_rnd, "T_lmdg_random",
     T("LMDG: случайное стратифицированное разбиение 70/10/20", "LMDG: stratified random split 70/10/20"),
     T("PR_lift = PR-AUC / доля аномальных окон (во сколько раз лучше случайного классификатора). "
       "Для OOV_only порог (95-й процентиль почти нулевых оценок) вырожден, поэтому FPR/Precision/F1 для него сравнивать нельзя.",
       "PR_lift = PR-AUC / anomaly prevalence. For OOV_only the 95th-percentile threshold of mostly-zero scores is degenerate; do not compare its FPR/Precision/F1."))

# --- T6: attack days
rows = []
for w in WS_L:
    t = TIME[w]
    t = t[(t.ablation == "with_OOV")]
    base = t[(t.model == "AE")].set_index("day")
    days = sorted(base[base.n_anom >= a.min_anom_time].index)
    for d_ in days:
        row = dict(W=w, day=d_, n_anom=int(base.loc[d_, "n_anom"]), L4=base.loc[d_, "L4"])
        for m in MODELS:
            x = t[(t.model == m) & (t.day == d_)].iloc[0]
            row[f"ROC_{m}"] = x["ROC"]
            row[f"PR_{m}"] = x["PR_AUC"]
            row[f"F1_{m}"] = x["F1"]
            row[f"FPR_{m}"] = x["FPR"]
        rows.append(row)
t_l_days = pd.DataFrame(rows)
save(t_l_days, "T_lmdg_attack_days",
     T(f"LMDG: дни атак с ≥ {a.min_anom_time} аномальных окон (with_OOV)", f"LMDG: attack days with ≥ {a.min_anom_time} anomalous windows (with_OOV)"))

# --- T7: temporal shift & thresholds
rows, h4_time = [], []
for w in WS_L:
    t, r = TIME[w], RND[w]
    for abl in ("with_OOV", "no_OOV"):
        for m in MODELS:
            sub = t[(t.ablation == abl) & (t.model == m)].sort_values("day")
            if sub.empty:
                continue
            u = sub.dropna(subset=["ROC"])
            rnd_roc = r[(r.ablation == abl) & (r.model == m)]["ROC"].mean()
            drops = (rnd_roc - u["ROC"]).values
            m_i, lo_i, hi_i = boot_iid(drops, a.n_boot)
            _, lo_b, hi_b = boot_block(drops, 3, a.n_boot)
            last = sub["day"].max()
            nl = sub[sub.day != last]
            row = dict(W=w, ablation=abl, model=m, n_days=len(u), ROC_rnd=rnd_roc, ROC_time=u["ROC"].mean(), drop=m_i,
                       CI_iid_lo=lo_i, CI_iid_hi=hi_i, CI_blk_lo=lo_b, CI_blk_hi=hi_b, p_wilcoxon=wil(drops),
                       share_days_drop_ge_margin=float((drops >= MARGIN).mean()),
                       status=equiv_status(lo_b, hi_b),
                       PR_time=u["PR_AUC"].mean(), F1_time_static=u["F1"].mean(),
                       FPR_static_noLast=nl["FPR"].mean(), FPR_static_all=sub["FPR"].mean(),
                       share_days_FPR_gt10=float((sub["FPR"] > 0.10).mean()),
                       FPR_adapt3d_noLast=nl["FPR_adapt3d"].mean(), FPR_adaptL4_noLast=nl["FPR_adaptL4"].mean(),
                       F1_adapt3d=u["F1_adapt3d"].mean(), F1_adaptL4=u["F1_adaptL4"].mean())
            rows.append(row)
            if abl == "with_OOV":
                s_nl = nl.reset_index(drop=True)
                first = sub.iloc[:20]
                dif = s_nl[["L4", "FPR"]].diff().dropna()
                for lab, (x, y) in {
                    T("все 101 день", "all 101 days"): (sub["L4"], sub["FPR"]),
                    T("без последнего дня", "without last day"): (s_nl["L4"], s_nl["FPR"]),
                    T("первые 20 дней", "first 20 days"): (first["L4"], first["FPR"]),
                    T("приращения (diff), без последнего дня", "first differences, without last day"): (dif["L4"], dif["FPR"]),
                }.items():
                    rho, p, n = sp(x, y)
                    h4_time.append(dict(setting=f"LMDG time, W={w}", model=m, what=f"Spearman(L4, FPR): {lab}", rho=rho, p=p, n=n))
t_l_time = pd.DataFrame(rows)
save(t_l_time, "T_lmdg_time_stats",
     T("LMDG: временной сдвиг ROC-AUC, статичный и адаптивные пороги", "LMDG: temporal ROC-AUC shift, static vs adaptive thresholds"),
     T("drop = ROC(random) − ROC(по дням атак); отрицательное значение — во времени качество не хуже. "
       "Блочный ДИ (блоки по 3 дня) учитывает зависимость соседних суток, i.i.d. ДИ — нет. "
       "Адаптивные пороги реализованы в lmdg_final_v2.py; порог L4 > 0.10 подобран по тем же данным и буфер включает текущие сутки.",
       "drop = ROC(random) − ROC(attack days); negative means no loss over time. Block CI (3-day blocks) accounts for day-to-day dependence. "
       "Adaptive thresholds are as in lmdg_final_v2.py; the L4 > 0.10 trigger was chosen on the same data and the buffer includes the current day."))

# --- T8: cross-host transfer per host
rows = []
for w in WS_L:
    h = HOST[w]
    for abl in ("with_OOV", "no_OOV"):
        for (host, m), g in h[h.ablation == abl].groupby(["host", "model"]):
            rows.append(dict(W=w, ablation=abl, host=host, model=m, n_seeds=len(g),
                             n_anom_test=int(g["n_anom"].iloc[0]), L4_out=g["L4_out"].mean(),
                             ROC_in=g["ROC_in"].mean(), ROC_out=g["ROC_out"].mean(),
                             ROC_drop=g["ROC_drop"].mean(), ROC_drop_std=g["ROC_drop"].std(),
                             share_seeds_drop_ge_margin=float((g["ROC_drop"] >= MARGIN).mean()),
                             PR_in=g["PR_in"].mean(), PR_out=g["PR_out"].mean(),
                             F1_in=g["F1_in"].mean(), F1_out=g["F1_out"].mean(),
                             FPR_in=g["FPR_in"].mean(), FPR_out=g["FPR_out"].mean()))
t_l_host = pd.DataFrame(rows)
save(t_l_host, "T_lmdg_host_transfer",
     T("LMDG: межхостовой перенос по хостам (среднее и std по seeds)", "LMDG: cross-host transfer per host (mean and SD over seeds)"),
     T("share_seeds_drop_ge_margin — доля seeds, где падение ROC-AUC ≥ порога; ROC_drop_std — разброс по seeds (не по хостам).",
       "share_seeds_drop_ge_margin: share of seeds with ROC drop ≥ margin; ROC_drop_std: SD over seeds (not over hosts)."))

# --- T9: cross-host summary
rows = []
for w in WS_L:
    for abl in ("with_OOV", "no_OOV"):
        for m in MODELS:
            g = t_l_host[(t_l_host.W == w) & (t_l_host.ablation == abl) & (t_l_host.model == m)]
            if g.empty:
                continue
            mean, lo, hi = boot_iid(g["ROC_drop"].values, a.n_boot)
            rho, p, n = sp(g["L4_out"].values, g["ROC_drop"].values)
            rows.append(dict(W=w, ablation=abl, model=m, n_hosts=len(g), drop_mean=mean, CI_lo=lo, CI_hi=hi,
                             status=equiv_status(lo, hi),
                             n_hosts_drop_ge_margin=int((g["ROC_drop"] >= MARGIN).sum()),
                             drop_min=g["ROC_drop"].min(), drop_max=g["ROC_drop"].max(),
                             FPR_in=g["FPR_in"].mean(), FPR_out=g["FPR_out"].mean(),
                             rho_L4_drop=rho, p_L4_drop=p))
            if abl == "with_OOV":
                h4_time.append(dict(setting=f"LMDG hosts, W={w}", model=m,
                                    what=T("Spearman(L4_out, ROC_drop) по хостам", "Spearman(L4_out, ROC_drop) across hosts"),
                                    rho=rho, p=p, n=n))
t_l_hsum = pd.DataFrame(rows)
save(t_l_hsum, "T_lmdg_host_summary",
     T("LMDG: межхостовой перенос — сводка (бутстрэп по хостам)", "LMDG: cross-host transfer — summary (bootstrap over hosts)"),
     T("При n_hosts ≤ 3 интервал совпадает с размахом значений и носит описательный характер. "
       "Среднее скрывает бимодальность: см. n_hosts_drop_ge_margin, drop_min, drop_max.",
       "With n_hosts ≤ 3 the interval equals the range of values and is descriptive only. The mean hides bimodality: see n_hosts_drop_ge_margin, drop_min, drop_max."))

# --- T10: H3 — transfer vs time
rows = []
rng = np.random.RandomState(7)
for w in WS_L:
    for m in MODELS:
        hh = t_l_host[(t_l_host.W == w) & (t_l_host.ablation == "with_OOV") & (t_l_host.model == m)]["ROC_drop"].values
        sub = TIME[w][(TIME[w].ablation == "with_OOV") & (TIME[w].model == m)].dropna(subset=["ROC"])
        rnd_roc = RND[w][(RND[w].ablation == "with_OOV") & (RND[w].model == m)]["ROC"].mean()
        td = (rnd_roc - sub["ROC"]).values
        if len(hh) == 0 or len(td) == 0:
            continue
        diffs = np.array([rng.choice(hh, len(hh)).mean() - rng.choice(td, len(td)).mean() for _ in range(a.n_boot_h3)])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append(dict(W=w, model=m, n_hosts=len(hh), n_days=len(td), drop_host=hh.mean(), drop_time=td.mean(),
                         diff=hh.mean() - td.mean(), CI_lo=float(lo), CI_hi=float(hi),
                         p_mannwhitney=float(mannwhitneyu(hh, td, alternative="greater")[1]),
                         status=T("перенос > время (ДИ > 0)", "transfer > time (CI > 0)") if lo > 0
                         else (T("время > перенос (ДИ < 0)", "time > transfer (CI < 0)") if hi < 0
                               else T("различие не доказано", "difference not shown"))))
t_h3 = pd.DataFrame(rows)
save(t_h3, "T_H3_transfer_vs_time",
     T("H3: падение ROC-AUC при переносе между хостами против временного", "H3: ROC-AUC drop under cross-host transfer vs temporal"),
     T("diff = среднее падение при переносе − среднее падение во времени; ДИ — бутстрэп независимо по хостам и по дням. "
       "Два эффекта измерены на разных тестовых популяциях, а временной горизонт — не более 10 дней после обучения; "
       "при W = 50 хостов три, поэтому критерий Манна–Уитни не может дать p < 0.006.",
       "diff = mean transfer drop − mean temporal drop; CI by independent bootstrap over hosts and days. The two effects are measured on "
       "different test populations and the temporal horizon is ≤ 10 days after training; with 3 hosts (W = 50) the Mann–Whitney p cannot go below 0.006."))

# --- T11: L4 correlations (H4)
t_h4 = pd.DataFrame(h4_rows + h4_time)
save(t_h4, "T_H4_L4_correlations", T("H4: корреляции доли новых токенов L4", "H4: correlations of the unseen-token share L4"),
     T("Критерий гипотезы: ρ ≥ 0.5. Корреляции по хостам (n = 6 и n = 3) и по блокам BGL (n = 10) статистически малонадёжны.",
       "Hypothesis criterion: ρ ≥ 0.5. Correlations over hosts (n = 6, 3) and BGL blocks (n = 10) are statistically weak."))

# --- T12: automatic hypothesis check
rows = []
for _, r in t_bgl_dec[t_bgl_dec.model.isin(["PCA", "AE"])].iterrows():
    rows.append(dict(hypothesis="H1 (BGL)", setting=f"W={int(r.W)}, {r.model}", estimate=r.drop_total,
                     CI=f"[{r.CI_blk_lo:.3f}; {r.CI_blk_hi:.3f}] (block)", verdict=r.status))
for _, r in t_l_time[(t_l_time.ablation == "with_OOV") & t_l_time.model.isin(["PCA", "AE"])].iterrows():
    rows.append(dict(hypothesis="H1 (LMDG)", setting=f"W={int(r.W)}, {r.model}", estimate=r["drop"],
                     CI=f"[{r.CI_blk_lo:.3f}; {r.CI_blk_hi:.3f}] (block)", verdict=r.status))
for _, r in t_l_hsum[(t_l_hsum.ablation == "with_OOV") & t_l_hsum.model.isin(["PCA", "AE"])].iterrows():
    rows.append(dict(hypothesis="H2 (LMDG)", setting=f"W={int(r.W)}, {r.model}, {int(r.n_hosts_drop_ge_margin)}/{int(r.n_hosts)} " + T("хостов с падением ≥ порога", "hosts with drop ≥ margin"),
                     estimate=r.drop_mean, CI=f"[{r.CI_lo:.3f}; {r.CI_hi:.3f}] (hosts)", verdict=r.status))
for _, r in t_h3[t_h3.model.isin(["PCA", "AE"])].iterrows():
    rows.append(dict(hypothesis="H3", setting=f"W={int(r.W)}, {r.model}", estimate=r["diff"],
                     CI=f"[{r.CI_lo:.3f}; {r.CI_hi:.3f}]", verdict=r.status))
for _, r in t_h4[(t_h4.setting.str.startswith("LMDG time")) & t_h4.what.str.contains(T("все 101", "all 101")) & t_h4.model.isin(["PCA", "AE"])].iterrows():
    rows.append(dict(hypothesis="H4 (FPR)", setting=f"{r.setting}, {r.model}", estimate=r.rho, CI=f"p={r.p:.2g}, n={int(r.n)}",
                     verdict=T("ρ ≥ 0.5 выполнено", "ρ ≥ 0.5 met") if r.rho >= 0.5 else T("ρ < 0.5 — критерий не выполнен", "ρ < 0.5 — criterion not met")))
t_hyp = pd.DataFrame(rows)
save(t_hyp, "T_hypotheses_check", T("Автоматическая проверка гипотез по критериям из статьи", "Automatic hypothesis check against the paper's criteria"),
     T("Вердикт формальный: по границе интервала относительно порога. Содержательные оговорки (малое число хостов, зависимость блоков) — в примечаниях к таблицам.",
       "Formal verdict by CI position relative to the threshold. Substantive caveats are in the table notes."))

with open(os.path.join(a.out_dir, "tables.md"), "w", encoding="utf-8") as f:
    f.write("# " + T("Таблицы для статьи (сгенерировано make_tables.py)", "Tables for the paper (generated by make_tables.py)") + "\n")
    f.write("\n".join(MD))
print(f"Markdown: {os.path.join(a.out_dir, 'tables.md')}")

# ================================================================== Figures (300 DPI)
if a.no_figs:
    sys.exit(0)
print("Figures...")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
LBL = {"PCA": "PCA", "AE": T("Автоэнкодер", "Autoencoder"), "IF": "Isolation Forest", "OOV_only": "OOV-only"}


def add_panel_labels(axes):
    for idx, ax in enumerate(np.asarray(axes).flat):
        title = ax.get_title()
        if title:
            ax.set_title(f"({chr(97 + idx)}) {title}", fontsize=10, fontweight="bold")


# --- Fig. 1: BGL by chronological blocks
fig, axes = plt.subplots(1, len(WS_B), figsize=(7.6 * len(WS_B), 4.8), squeeze=False)
for j, w in enumerate(WS_B):
    ax = axes[0, j]
    d = t_bgl_blk[t_bgl_blk.W == w].reset_index(drop=True)
    x = np.arange(len(d))
    ax2 = ax.twinx()
    ax2.bar(x, d["L4"], color="#999999", alpha=0.25, width=0.6)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel(T("доля новых шаблонов L4 (серые столбцы)", "unseen-template share L4 (grey bars)"), fontsize=8)
    for m in MODELS:
        ax.plot(x, d[f"ROC_{m}"], marker="o", ms=4, lw=1.5, color=COL[m], ls="--" if m in ("IF", "OOV_only") else "-", label=LBL[m])
    for m in ("PCA", "AE"):
        v = t_bgl_dec[(t_bgl_dec.W == w) & (t_bgl_dec.model == m)]["S1b"].iloc[0]
        ax.axhline(v, color=COL[m], lw=0.8, ls=":", alpha=0.7)
    ax.axhline(0.5, color="black", lw=0.6, ls=":")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(d["block_test"], rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(T(f"BGL, W = {w}: ROC-AUC по хронологическим блокам (тестовый отрезок)",
                   f"BGL, W = {w}: ROC-AUC by chronological block (test range)"), fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)
hs, ls_ = axes[0, 0].get_legend_handles_labels()
fig.legend(hs, ls_, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.045))
fig.text(0.5, 0.005, T("Пунктир по краю: уровень S1b (случайное разбиение) для PCA и автоэнкодера",
                        "Dotted horizontal lines: S1b (random split) level for PCA and autoencoder"), ha="center", fontsize=8)
add_panel_labels(axes)
plt.tight_layout(rect=(0, 0.09, 1, 1))
plt.savefig(os.path.join(a.out_dir, "fig_bgl_blocks.png"), dpi=300)
plt.close(fig)

# --- Fig. 2: LMDG temporal
fig, axes = plt.subplots(2, len(WS_L), figsize=(7.6 * len(WS_L), 8.4), squeeze=False)
for j, w in enumerate(WS_L):
    t = TIME[w][TIME[w].ablation == "with_OOV"].copy()
    t["date"] = pd.to_datetime(t["day"])
    ax = axes[0, j]
    for m, ls, lab in (("AE", "-", T("АЭ, статичный порог", "AE, static")), ("AE", "-.", T("АЭ, адапт. по L4", "AE, L4-adaptive")),
                       ("PCA", "--", T("PCA, статичный порог", "PCA, static"))):
        s = t[t.model == m].sort_values("date")
        y = s["FPR_adaptL4"] if "L4" in lab else s["FPR"]
        ax.plot(s["date"], np.clip(y, 1e-4, None), ls=ls, lw=1.3, color=COL[m] if "L4" not in lab else "#2ca02c", label=lab)
    ax.axhline(0.05, color="gray", ls=":", lw=1, label=T("номинал 5%", "nominal 5%"))
    ax.set_yscale("log")
    ax.set_ylabel(T("суточный FPR (лог. шкала)", "daily FPR (log scale)"))
    ax.set_title(T(f"LMDG, W = {w}: дрейф FPR", f"LMDG, W = {w}: FPR drift"), fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    ax.tick_params(axis="x", labelrotation=20)
    if j == 0:
        ax.legend(fontsize=8, loc="upper left")
    ax = axes[1, j]
    d = t_l_days[t_l_days.W == w].reset_index(drop=True)
    x = np.arange(len(d))
    wb = 0.2
    for k, m in enumerate(MODELS):
        ax.bar(x + (k - 1.5) * wb, d[f"ROC_{m}"], wb, color=COL[m], label=LBL[m])
    ax.set_xticks(x)
    ax.set_xticklabels([s[5:] for s in d["day"]], rotation=30)
    lo = max(0.0, float(np.nanmin(d[[f"ROC_{m}" for m in MODELS]].values)) - 0.05)
    ax.set_ylim(lo, 1.02)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(T(f"ROC-AUC в дни атак (W = {w})", f"ROC-AUC on attack days (W = {w})"), fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    if j == 0:
        ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
add_panel_labels(axes)
plt.tight_layout()
plt.savefig(os.path.join(a.out_dir, "fig_lmdg_temporal.png"), dpi=300)
plt.close(fig)

# --- Fig. 3: cross-host transfer (in-host vs cross-host)
fig, axes = plt.subplots(1, len(WS_L), figsize=(8.4 * len(WS_L), 5.4), squeeze=False)
for j, w in enumerate(WS_L):
    ax = axes[0, j]
    g = t_l_host[(t_l_host.W == w) & (t_l_host.ablation == "with_OOV")]
    hosts = sorted(g.host.unique())
    x = np.arange(len(hosts))
    wb = 0.2
    for k, m in enumerate(MODELS):
        s = g[g.model == m].set_index("host").reindex(hosts)
        xs = x + (k - 1.5) * wb
        ax.scatter(xs, s["ROC_in"], marker="o", s=40, color=COL[m])
        ax.scatter(xs, s["ROC_out"], marker="v", s=55, facecolors="none", edgecolors=COL[m], lw=1.5)
        for xi, a_, b_ in zip(xs, s["ROC_in"], s["ROC_out"]):
            ax.plot([xi, xi], [a_, b_], color=COL[m], alpha=0.45, lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(hosts, rotation=20, ha="right", fontsize=8)
    lo = max(0.0, float(np.nanmin(g[["ROC_in", "ROC_out"]].values)) - 0.05)
    ax.set_ylim(lo, 1.03)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(T(f"Перенос между хостами: на своём хосте и на других (W = {w})", f"Cross-host transfer: in-host vs cross-host (W = {w})"),
                 fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)
handles = [plt.Line2D([], [], marker="s", ls="", color=COL[m], label=LBL[m]) for m in MODELS]
handles += [plt.Line2D([], [], marker="o", ls="", color="k", label=T("обучение на том же хосте", "trained on the same host")),
            plt.Line2D([], [], marker="v", ls="", mfc="none", color="k", label=T("обучение на других хостах", "trained on other hosts"))]
fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8)
add_panel_labels(axes)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(os.path.join(a.out_dir, "fig_lmdg_host.png"), dpi=300)
plt.close(fig)

# --- Fig. 4: L4_out vs ROC drop & FPR asymmetry
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
ax = axes[0]
for m in ("PCA", "AE"):
    for w, mk in zip(WS_L, ("o", "s")):
        g = t_l_host[(t_l_host.W == w) & (t_l_host.ablation == "with_OOV") & (t_l_host.model == m)]
        ax.scatter(g["L4_out"], g["ROC_drop"], marker=mk, s=60, color=COL[m], label=f"{LBL[m]}, W={w}")
        if m == "PCA" and w == WS_L[0]:
            offs = [(6, 4), (6, -10), (-26, 8), (-26, -12), (6, 12), (6, -18)]
            for k_, (_, r) in enumerate(g.sort_values("host").iterrows()):
                nm = re.sub(r"^LMT-?", "", r.host).replace("-DC01", "")
                ax.annotate(nm, (r.L4_out, r.ROC_drop), fontsize=7, xytext=offs[k_ % len(offs)], textcoords="offset points")
ax.axhline(MARGIN, color="gray", ls=":", lw=1)
ax.set_xlabel(T("доля неизвестных токенов L4_out", "unseen-token share L4_out"))
ax.set_ylabel(T("падение ROC-AUC при переносе", "ROC-AUC drop under transfer"))
ax.set_title(T("Падение ROC-AUC и L4_out (по хостам)", "ROC-AUC drop vs L4_out (per host)"), fontsize=10, fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
ax = axes[1]
w = WS_L[0]
g = t_l_host[(t_l_host.W == w) & (t_l_host.ablation == "with_OOV")]
hosts = sorted(g.host.unique())
x = np.arange(len(hosts))
for k, m in enumerate(("PCA", "AE")):
    s = g[g.model == m].set_index("host").reindex(hosts)
    ax.bar(x + (k - 0.5) * 0.35, s["FPR_out"], 0.35, color=COL[m], label=f"{LBL[m]}: FPR_out")
ax.axhline(0.05, color="gray", ls=":", lw=1.2, label=T("номинал 5% (FPR_in)", "nominal 5% (FPR_in)"))
ax.set_xticks(x)
ax.set_xticklabels(hosts, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("FPR_out")
ax.set_title(T(f"FPR при переносе на другие хосты (W = {w})", f"FPR under cross-host transfer (W = {w})"), fontsize=10, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8)
add_panel_labels(axes)
plt.tight_layout()
plt.savefig(os.path.join(a.out_dir, "fig_host_L4_fpr.png"), dpi=300)
plt.close(fig)

# --- Fig. 5: OOV coordinate effect by BGL block
fig, axes = plt.subplots(1, len(WS_B), figsize=(7.6 * len(WS_B), 4.8), squeeze=False)
for j, w in enumerate(WS_B):
    ax = axes[0, j]
    d = t_abl_blk[t_abl_blk.W == w]
    pca = d[d.model == "PCA"].reset_index(drop=True)
    ae = d[d.model == "AE"].reset_index(drop=True)
    x = np.arange(len(pca))
    ax.bar(x - 0.2, pca["delta"], 0.4, color=COL["PCA"], label="PCA")
    ax.bar(x + 0.2, ae["delta"], 0.4, color=COL["AE"], label=LBL["AE"])
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(MARGIN, color="gray", ls=":", lw=0.8)
    ax.axhline(-MARGIN, color="gray", ls=":", lw=0.8)
    ax.set_ylabel(T("ROC-AUC с OOV − ROC-AUC без OOV", "ROC-AUC with OOV − without OOV"))
    ax.set_xticks(x)
    ax.set_xticklabels(pca["block_test"], rotation=35, ha="right", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x, pca["L4"], color="#555555", marker="D", ms=4, lw=1.2, label=T("L4 (правая ось)", "L4 (right axis)"))
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("L4")
    ax.set_title(T(f"BGL, W = {w}: эффект OOV-координаты по блокам", f"BGL, W = {w}: effect of the OOV coordinate by block"),
                 fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    if j == 0:
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
add_panel_labels(axes)
plt.tight_layout()
plt.savefig(os.path.join(a.out_dir, "fig_bgl_ablation_blocks.png"), dpi=300)
plt.close(fig)

print("Done:", os.path.abspath(a.out_dir))
