# -*- coding: utf-8 -*-
"""
ИТОГОВЫЙ ЭКСПЕРИМЕНТ НА LMDG (v2: по замечаниям рецензента).
Запуск: python lmdg_final_v2.py --seeds 5 --min_anom_time 15 --min_anom_host 5 --out lmdg_v2_out
"""
import warnings
warnings.filterwarnings("ignore")

import os
import sys
import glob
import time
import argparse
import datetime
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, average_precision_score

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

ap = argparse.ArgumentParser(description="Финальный эксперимент LMDG v2")
ap.add_argument("--data", default="lmdg_data", help="Папка с *.csv.gz после lmdg_convert.py")
ap.add_argument("--ws", default="20,50", help="Размеры окон через запятую")
ap.add_argument("--k", type=int, default=300, help="Размер словаря топ-K токенов")
ap.add_argument("--seeds", type=int, default=5, help="Число случайных прогонов (seed)")
ap.add_argument("--min_anom_time", type=int, default=15, help="Мин. аномальных окон в дне для оценки ROC-AUC")
ap.add_argument("--min_anom_host", type=int, default=5, help="Мин. аномальных окон в тесте хоста")
ap.add_argument("--n_boot", type=int, default=2000, help="Число бутстрэп-итераций для 95%% ДИ")
ap.add_argument("--out", default="lmdg_v2_out", help="Папка для сохранения результатов")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
K = a.k
WS = [int(x) for x in a.ws.split(",")]
MODELS = ["PCA", "AE", "IF", "OOV_only"]
T0 = time.time()

files = sorted(glob.glob(os.path.join(a.data, "*.csv.gz")))
if not files:
    sys.exit(f"В папке {a.data} нет *.csv.gz. Сначала запустите lmdg_convert.py")

# ---------------- 1. Загрузка данных ----------------
tok2id = {}
H = []
for hi, p in enumerate(files):
    d = pd.read_csv(
        p,
        usecols=["rid", "t", "tok", "y"],
        dtype={"tok": "category", "y": "int8", "rid": "int64", "t": "int64"},
    ).sort_values("rid")
    cat = d.tok.astype("category")
    mp = np.array([tok2id.setdefault(c, len(tok2id)) for c in cat.cat.categories], dtype=np.int32)
    H.append(
        dict(
            name=os.path.basename(p).replace(".csv.gz", ""),
            tid=mp[cat.cat.codes.values],
            t=d.t.values,
            y=d.y.values.astype(np.int8),
        )
    )
    dt_min = datetime.datetime.fromtimestamp(int(d.t.min()), datetime.timezone.utc)
    dt_max = datetime.datetime.fromtimestamp(int(d.t.max()), datetime.timezone.utc)
    print(
        f"Хост {H[-1]['name']}: событий {len(d)}, меток {int(df_y := H[-1]['y'].sum())}, "
        f"период {dt_min:%Y-%m-%d} .. {dt_max:%Y-%m-%d}"
    )

NT = len(tok2id)
print("Уникальных токенов:", NT)

# ---------------- 2. Общие функции ----------------
def feats(ids, lk, use_oov=True):
    n = len(ids)
    dim = K + 1 if use_oov else K
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32)
    mapped = lk[ids]
    row_offsets = (np.arange(n, dtype=np.int64) * (K + 1))[:, None]
    flat = (mapped + row_offsets).ravel()
    counts = np.bincount(flat, minlength=n * (K + 1)).reshape(n, K + 1)
    X = counts.astype(np.float32) if use_oov else counts[:, :K].astype(np.float32)
    return np.log1p(X)

def vocab(ids):
    c = np.bincount(ids.ravel(), minlength=NT)
    top = np.argsort(-c)[:K]
    top = top[c[top] > 0]
    lk = np.full(NT, K, dtype=np.int64)
    lk[top] = np.arange(len(top))
    return lk

def make_scorer(model, Xtr, seed, lk=None):
    if model == "OOV_only":
        return lambda ids_raw: (lk[ids_raw] == K).mean(axis=1)
    if model == "PCA":
        n_comp = min(30, Xtr.shape[1] - 1, max(1, Xtr.shape[0] - 1))
        m = PCA(n_components=n_comp, svd_solver="full").fit(Xtr)
        return lambda X: ((X - m.inverse_transform(m.transform(X))) ** 2).mean(axis=1)
    if model == "IF":
        m = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1).fit(Xtr)
        return lambda X: -m.score_samples(X)
    m = MLPRegressor(
        hidden_layer_sizes=(64, 16, 64),
        max_iter=30,
        batch_size=256,
        random_state=seed,
        learning_rate_init=1e-3,
    ).fit(Xtr, Xtr)
    return lambda X: ((X - m.predict(X)) ** 2).mean(axis=1)

def score_all(sc, ids, lk, use_oov=True, is_raw=False, chunk=100000):
    if len(ids) == 0:
        return np.array([])
    if is_raw:
        return np.concatenate([sc(ids[i:i + chunk]) for i in range(0, len(ids), chunk)])
    return np.concatenate([sc(feats(ids[i:i + chunk], lk, use_oov=use_oov)) for i in range(0, len(ids), chunk)])

def fit_with_val(model, ids, y, idx, seed, use_oov=True, cap=60000, val_frac=0.1):
    norm_idx = idx[y[idx] == 0]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(norm_idx)
    n_val = max(1, int(val_frac * len(perm)))
    va_norm = perm[:n_val]
    tr_norm = perm[n_val:]
    if len(tr_norm) > cap:
        tr_norm = rng.choice(tr_norm, cap, replace=False)
    lk = vocab(ids[tr_norm])
    is_raw = (model == "OOV_only")
    Xtr = None if is_raw else feats(ids[tr_norm], lk, use_oov=use_oov)
    sc = make_scorer(model, Xtr, seed, lk=lk)
    sv = score_all(sc, ids[va_norm], lk, use_oov=use_oov, is_raw=is_raw)
    thr = float(np.quantile(sv, 0.95)) if len(sv) else np.nan
    return sc, lk, thr

def stratified_split_70_10_20(idx, y_sub, seed):
    rng = np.random.RandomState(seed)
    tr_list, va_list, te_list = [], [], []
    for cls in (0, 1):
        cls_idx = idx[y_sub == cls]
        p = rng.permutation(cls_idx)
        n = len(p)
        a_ = int(0.7 * n)
        b_ = int(0.8 * n)
        tr_list.append(p[:a_])
        va_list.append(p[a_:b_])
        te_list.append(p[b_:])
    return np.concatenate(tr_list), np.concatenate(va_list), np.concatenate(te_list)

def cls_at_thr(s, yy, thr):
    if np.isnan(thr) or len(yy) == 0:
        return np.nan, np.nan, np.nan, np.nan
    pred = s > thr
    fpr_v = float(pred[yy == 0].mean()) if (yy == 0).any() else np.nan
    if (yy == 1).sum() == 0:
        return fpr_v, np.nan, np.nan, np.nan
    tp = int((pred & (yy == 1)).sum())
    fp = int((pred & (yy == 0)).sum())
    fn = int((~pred & (yy == 1)).sum())
    prec_v = tp / max(tp + fp, 1)
    rec_v = tp / max(tp + fn, 1)
    f1_v = 2 * prec_v * rec_v / max(prec_v + rec_v, 1e-12)
    return fpr_v, float(prec_v), float(rec_v), float(f1_v)

def calc_metrics(s, yy, thr, min_anom):
    nan_ = int(yy.sum())
    prev_ = float(yy.mean()) if len(yy) else np.nan
    has_both = 0 < nan_ < len(yy)
    roc_v = float(roc_auc_score(yy, s)) if (has_both and nan_ >= min_anom) else np.nan
    pr_v = float(average_precision_score(yy, s)) if (has_both and nan_ >= min_anom) else np.nan
    fpr_v, prec_v, rec_v, f1_v = cls_at_thr(s, yy, thr)
    if nan_ < min_anom:
        prec_v, rec_v, f1_v = np.nan, np.nan, np.nan
    return dict(
        ROC=roc_v, PR_AUC=pr_v, Precision=prec_v, Recall=rec_v,
        F1=f1_v, FPR=fpr_v, prev=prev_, n_anom=nan_
    )

def boot_ci_iid(diffs, n_boot=2000, seed=42):
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    if len(diffs) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def boot_ci_block(diffs, block_len=3, n_boot=2000, seed=42):
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)
    if n == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(seed)
    n_blk = (n + block_len - 1) // block_len
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.randint(0, max(1, n - block_len + 1), size=n_blk)
        samp = np.concatenate([diffs[s:s + block_len] for s in starts])[:n]
        means[b] = samp.mean()
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def equiv_status(ci_low, ci_high, margin=0.05):
    if np.isnan(ci_low) or np.isnan(ci_high):
        return "недостаточно данных"
    if ci_low >= margin:
        return f"деградация >= {margin:.2f} (95% ДИ выше порога)"
    if ci_low >= -margin and ci_high <= margin:
        return f"эквивалентность H0 (95% ДИ внутри ±{margin:.2f})"
    return f"перекрывает границу ±{margin:.2f}"

def safe_spearman(x, y_arr):
    x = np.asarray(x, dtype=float)
    y_arr = np.asarray(y_arr, dtype=float)
    mk = ~(np.isnan(x) | np.isnan(y_arr))
    if mk.sum() < 3 or np.std(x[mk]) == 0 or np.std(y_arr[mk]) == 0:
        return np.nan, np.nan
    r, p = spearmanr(x[mk], y_arr[mk])
    return float(r), float(p)

_i = np.random.RandomState(0).randint(0, NT, size=(3000, 20)).astype(np.int32)
_lk = vocab(_i)
_X = feats(_i, _lk)
det_ok = float(np.abs(make_scorer("AE", _X, 0)(_X[:200]) - make_scorer("AE", _X, 0)(_X[:200])).max()) < 1e-6
print("Детерминизм автоэнкодера:", "OK" if det_ok else "FAIL")

# ---------------- 3. Основной конвейер по размерам окон ----------------
def run_W(W):
    I, Y, T, Hh = [], [], [], []
    for hi, h in enumerate(H):
        n = len(h["tid"])
        st = np.arange(0, n - W + 1, W)
        ix = st[:, None] + np.arange(W)
        I.append(h["tid"][ix])
        Y.append(h["y"][ix].max(axis=1))
        T.append(h["t"][ix[:, -1]])
        Hh.append(np.full(len(st), hi))
    ids, y, t, hh = np.vstack(I), np.concatenate(Y), np.concatenate(T), np.concatenate(Hh)
    day = t // 86400
    n = len(y)
    print(f"\n[{time.time()-T0:5.0f}s] W={W}: окон {n}, аномальных окон {int(y.sum())}", flush=True)
    out = dict(W=W, n=n, nanom=int(y.sum()))

    # --- A. Случайное стратифицированное разделение (с абляцией with_OOV / no_OOV) ---
    rnd_rows = []
    for use_oov in (True, False):
        abl_tag = "with_OOV" if use_oov else "no_OOV"
        for seed in range(a.seeds):
            tr, va, te = stratified_split_70_10_20(np.arange(n), y, seed)
            for m in MODELS:
                if m == "OOV_only" and not use_oov:
                    continue
                is_raw = (m == "OOV_only")
                sc, lk, thr = fit_with_val(m, ids, y, np.concatenate([tr, va]), seed, use_oov=use_oov)
                s = score_all(sc, ids[te], lk, use_oov=use_oov, is_raw=is_raw)
                met = calc_metrics(s, y[te], thr, min_anom=1)
                met["shuf_ROC"] = float(roc_auc_score(np.random.RandomState(9 + seed).permutation(y[te]), s))
                rnd_rows.append(dict(ablation=abl_tag, model=m, seed=seed, **met))
    out["rnd_df"] = pd.DataFrame(rnd_rows)

    # --- B. ВРЕМЯ: обучение до первой атаки, тест по дням + адаптивный порог ---
    att = np.unique(day[y == 1])
    out["time"] = None
    if len(att):
        A0 = att[0]
        pre = np.where(day < A0)[0]
        pre = pre[np.argsort(t[pre])]
        ntr = int(0.9 * len(pre))
        tr, va = pre[:ntr], pre[ntr + 2:]
        post = np.where(day >= A0)[0]
        unique_days = np.unique(day[post])

        time_rows = []
        for use_oov in (True, False):
            abl_tag = "with_OOV" if use_oov else "no_OOV"
            for m in MODELS:
                if m == "OOV_only" and not use_oov:
                    continue
                is_raw = (m == "OOV_only")
                # Усредняем score по seeds для устойчивости на всём периоде
                norm_tr = tr[y[tr] == 0]
                if len(norm_tr) > 60000:
                    norm_tr = np.random.RandomState(0).choice(norm_tr, 60000, replace=False)
                lk = vocab(ids[norm_tr])
                Xtr = None if is_raw else feats(ids[norm_tr], lk, use_oov=use_oov)

                s_post_seeds, thr_seeds = [], []
                n_run = 1 if is_raw else a.seeds
                for seed in range(n_run):
                    sc = make_scorer(m, Xtr, seed, lk=lk)
                    sv = score_all(sc, ids[va[y[va] == 0]], lk, use_oov=use_oov, is_raw=is_raw)
                    thr_seeds.append(float(np.quantile(sv, 0.95)))
                    s_post_seeds.append(score_all(sc, ids[post], lk, use_oov=use_oov, is_raw=is_raw))

                s_all = np.mean(s_post_seeds, axis=0)
                thr_static = float(np.mean(thr_seeds))

                # Сохраняем суточные буферы оценок для каузальной адаптивной калибровки (без меток!)
                day_scores_hist = []
                for d_idx, d in enumerate(unique_days):
                    mk = day[post] == d
                    yy = y[post][mk]
                    ss = s_all[mk]
                    unseen = float(np.mean(lk[ids[post][mk].ravel()] == K))

                    # Адаптивный порог 1: скользящий 95-й процентиль по 3 предыдущим дням (каузально, без меток)
                    if len(day_scores_hist) >= 1:
                        buf = np.concatenate(day_scores_hist[-3:])
                        thr_adapt_3d = float(np.quantile(buf, 0.95))
                    else:
                        thr_adapt_3d = thr_static

                    # Адаптивный порог 2: по триггеру L4 > 0.10 (перекалибровка на неразмеченном буфере последних 2 дней + текущем потоке)
                    if unseen > 0.10:
                        buf_trig = np.concatenate(day_scores_hist[-2:] + [ss]) if len(day_scores_hist) >= 1 else ss
                        thr_adapt_l4 = float(np.quantile(buf_trig, 0.95))
                    else:
                        thr_adapt_l4 = thr_static

                    day_scores_hist.append(ss)

                    met = calc_metrics(ss, yy, thr_static, a.min_anom_time)
                    fpr_ad3, prec_ad3, rec_ad3, f1_ad3 = cls_at_thr(ss, yy, thr_adapt_3d)
                    fpr_adl4, prec_adl4, rec_adl4, f1_adl4 = cls_at_thr(ss, yy, thr_adapt_l4)
                    if int(yy.sum()) < a.min_anom_time:
                        f1_ad3, f1_adl4 = np.nan, np.nan

                    day_str = str(datetime.datetime.fromtimestamp(int(d) * 86400, datetime.timezone.utc).date())
                    time_rows.append(
                        dict(
                            day=day_str, ablation=abl_tag, model=m, n_win=int(mk.sum()),
                            L4=unseen, FPR_adapt3d=fpr_ad3, F1_adapt3d=f1_ad3,
                            FPR_adaptL4=fpr_adl4, F1_adaptL4=f1_adl4, **met
                        )
                    )
        out["time"] = pd.DataFrame(time_rows)
        out["n_pre"] = len(pre)
        out["A0"] = str(datetime.datetime.fromtimestamp(int(A0) * 86400, datetime.timezone.utc).date())

    # --- C. ХОСТ: обучение на том же хосте vs на других хостах (с абляцией with_OOV / no_OOV) ---
    hrows = []
    host_inv = []
    for hi, h in enumerate(H):
        idx = np.where(hh == hi)[0]
        nan_host = int(y[idx].sum())
        host_inv.append(dict(host=h["name"], n_win=len(idx), n_anom=nan_host))
        if nan_host < max(a.min_anom_host, int(np.ceil(a.min_anom_host / 0.2))):
            continue
        oth = np.where(hh != hi)[0]
        for use_oov in (True, False):
            abl_tag = "with_OOV" if use_oov else "no_OOV"
            for seed in range(a.seeds):
                trs_in, vas_in, te = stratified_split_70_10_20(idx, y[idx], seed)
                if int(y[te].sum()) < a.min_anom_host:
                    continue
                for m in MODELS:
                    if m == "OOV_only" and not use_oov:
                        continue
                    is_raw = (m == "OOV_only")
                    s1, k1, thr1 = fit_with_val(m, ids, y, np.concatenate([trs_in, vas_in]), seed, use_oov=use_oov)
                    s2, k2, thr2 = fit_with_val(m, ids, y, oth, seed, use_oov=use_oov)
                    sc_in = score_all(s1, ids[te], k1, use_oov=use_oov, is_raw=is_raw)
                    sc_out = score_all(s2, ids[te], k2, use_oov=use_oov, is_raw=is_raw)
                    m_in = calc_metrics(sc_in, y[te], thr1, a.min_anom_host)
                    m_out = calc_metrics(sc_out, y[te], thr2, a.min_anom_host)
                    l4_in = float(np.mean(k1[ids[te].ravel()] == K))
                    l4_out = float(np.mean(k2[ids[te].ravel()] == K))
                    hrows.append(
                        dict(
                            host=h["name"], ablation=abl_tag, model=m, seed=seed,
                            n_test_win=len(te), n_anom=int(y[te].sum()), prev=m_in["prev"],
                            ROC_in=m_in["ROC"], ROC_out=m_out["ROC"], ROC_drop=m_in["ROC"] - m_out["ROC"],
                            PR_in=m_in["PR_AUC"], PR_out=m_out["PR_AUC"],
                            Prec_in=m_in["Precision"], Prec_out=m_out["Precision"],
                            Rec_in=m_in["Recall"], Rec_out=m_out["Recall"],
                            F1_in=m_in["F1"], F1_out=m_out["F1"],
                            FPR_in=m_in["FPR"], FPR_out=m_out["FPR"],
                            L4_in=l4_in, L4_out=l4_out,
                        )
                    )
    out["host"] = pd.DataFrame(hrows)
    out["host_inv"] = pd.DataFrame(host_inv)
    print(f"[{time.time()-T0:5.0f}s] W={W} готово", flush=True)
    return out

R = {W: run_W(W) for W in WS}

# ---------------- 4. Формирование итогового отчёта ----------------
O = []
for W in WS:
    r = R[W]
    O.append(f"\n{'#' * 24} LMDG ОКНО W={W} {'#' * 24}")
    O.append(f"Окон всего {r['n']}, аномальных {r['nanom']} (доля {r['nanom']/r['n']:.5f})")

    rnd_main = r["rnd_df"][r["rnd_df"]["ablation"] == "with_OOV"]
    O.append("\n--- 1. Случайное разделение 70/10/20 (with_OOV, среднее по 5 seeds) ---")
    O.append(rnd_main.groupby("model")[["ROC", "PR_AUC", "Precision", "Recall", "F1", "FPR", "shuf_ROC"]].mean().round(3).to_string())

    # ВРЕМЯ + АДАПТИВНЫЙ ПОРОГ
    tt = r["time"]
    tt_main = tt[tt["ablation"] == "with_OOV"]
    O.append(f"\n--- 2. Хронологический тест по дням (обучение до {r['A0']}, {r['n_pre']} окон) ---")
    att_tab = tt_main[tt_main["n_anom"] >= a.min_anom_time].pivot_table(
        index="day", columns="model", values=["ROC", "PR_AUC", "F1", "FPR"]
    ).round(3)
    O.append(att_tab.to_string())

    last_day = tt_main["day"].max()
    O.append("\n--- 3. Статистика временного сдвига (i.i.d. и блочный бутстрэп, Уилкоксон) и адаптивный порог ---")
    for m in MODELS:
        sub = tt_main[tt_main["model"] == m].copy()
        u = sub.dropna(subset=["ROC"])
        rnd_roc = rnd_main[rnd_main["model"] == m]["ROC"].mean()
        drops = (rnd_roc - u["ROC"]).values
        d_m, d_lo, d_hi = boot_ci_iid(drops, n_boot=a.n_boot, seed=42)
        _, b_lo, b_hi = boot_ci_block(drops, block_len=3, n_boot=a.n_boot, seed=42)
        try:
            _, p_wil = wilcoxon(drops)
        except Exception:
            p_wil = np.nan

        fpr_all = sub["FPR"].dropna()
        fpr_nl = sub[sub["day"] != last_day]["FPR"].dropna()
        fpr_ad3_nl = sub[sub["day"] != last_day]["FPR_adapt3d"].dropna()
        fpr_adl4_nl = sub[sub["day"] != last_day]["FPR_adaptL4"].dropna()
        rho_fpr, p_fpr = safe_spearman(sub["L4"], sub["FPR"])
        O.append(
            f"{m:8s} (ВРЕМЯ): дней={len(u)}, падение ROC={d_m:+.3f} | 95% ДИ i.i.d.=[{d_lo:+.3f}, {d_hi:+.3f}], "
            f"блочный=[{b_lo:+.3f}, {b_hi:+.3f}] ({equiv_status(b_lo, b_hi)}), Wilcoxon p={p_wil:.4f}"
        )
        O.append(
            f"         (ПОРОГ): Static FPR (без фин. дня)={fpr_nl.mean()*100:.2f}% (всплесков >10%: {(fpr_all>0.10).mean()*100:.1f}%) | "
            f"Adaptive_3d FPR={fpr_ad3_nl.mean()*100:.2f}% | Adaptive_L4 FPR={fpr_adl4_nl.mean()*100:.2f}% | "
            f"F1_static={u['F1'].mean():.3f}, F1_ad3={u['F1_adapt3d'].mean():.3f}, F1_adL4={u['F1_adaptL4'].mean():.3f} | "
            f"Spearman(L4, FPR)={rho_fpr:+.3f} (p={p_fpr:.2e})"
        )

    # ХОСТ
    hh_ = r["host"]
    hh_main = hh_[hh_["ablation"] == "with_OOV"]
    O.append("\n--- 4. Межхостовой перенос (with_OOV, все метрики) ---")
    g_h = hh_main.groupby(["host", "model"])[
        ["ROC_in", "ROC_out", "ROC_drop", "PR_in", "PR_out", "F1_in", "F1_out", "FPR_in", "FPR_out", "L4_out"]
    ].mean().round(3)
    O.append(g_h.to_string())

    O.append("\n--- 5. Сводка 95% ДИ межхостового падения ROC-AUC ---")
    for m in MODELS:
        per_h = hh_main[hh_main["model"] == m].groupby("host")[["ROC_in", "ROC_out", "ROC_drop", "FPR_in", "FPR_out", "L4_out"]].mean()
        hm, hlo, hhi = boot_ci_iid(per_h["ROC_drop"].values, n_boot=a.n_boot, seed=42)
        rh, ph = safe_spearman(per_h["L4_out"], per_h["ROC_drop"])
        O.append(
            f"{m:8s} (ХОСТ): хостов={len(per_h)}, среднее падение={hm:+.3f} (95% ДИ=[{hlo:+.3f}, {hhi:+.3f}], "
            f"{equiv_status(hlo, hhi)}), FPR: {per_h['FPR_in'].mean()*100:.2f}% -> {per_h['FPR_out'].mean()*100:.2f}%, "
            f"Spearman(L4_out, ROC_drop)={rh:+.3f} (p={ph:.2e})"
        )

    # АБЛЯЦИЯ
    O.append("\n--- 6. Абляционное исследование: with_OOV vs no_OOV (межхостовой перенос и время) ---")
    abl_rows = []
    for abl in ("with_OOV", "no_OOV"):
        sub_h = hh_[hh_["ablation"] == abl]
        sub_t = tt[tt["ablation"] == abl]
        for m in ("PCA", "AE", "IF"):
            mh = sub_h[sub_h["model"] == m][["ROC_in", "ROC_out", "ROC_drop", "PR_out", "F1_out", "FPR_out"]].mean()
            mt = sub_t[(sub_t["model"] == m) & (sub_t["n_anom"] >= a.min_anom_time)][["ROC", "PR_AUC", "F1"]].mean()
            abl_rows.append(dict(
                ablation=abl, model=m,
                Host_ROC_in=mh["ROC_in"], Host_ROC_out=mh["ROC_out"], Host_drop=mh["ROC_drop"],
                Host_F1_out=mh["F1_out"], Host_FPR_out=mh["FPR_out"],
                Time_ROC=mt["ROC"], Time_PRAUC=mt["PR_AUC"], Time_F1=mt["F1"]
            ))
    O.append(pd.DataFrame(abl_rows).round(3).to_string(index=False))

    # Сохранение CSV
    r["rnd_df"].to_csv(os.path.join(a.out, f"rnd_W{W}.csv"), index=False)
    r["time"].to_csv(os.path.join(a.out, f"time_W{W}.csv"), index=False)
    r["host"].to_csv(os.path.join(a.out, f"host_W{W}.csv"), index=False)

txt = "\n".join(O)
print(txt)
with open(os.path.join(a.out, "final_verdict_v2.txt"), "w", encoding="utf-8") as f:
    f.write(txt)

# ---------------- 5. Генерация обновлённых графиков ----------------
if HAS_MPL:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    # График 1: Сравнение Static vs Adaptive FPR и L4 (W=20 и W=50)
    fig, axes = plt.subplots(2, len(WS), figsize=(7.5 * len(WS), 8.2))
    if len(WS) == 1:
        axes = axes[:, None]
    for col_idx, W in enumerate(WS):
        tt = R[W]["time"]
        tt = tt[tt["ablation"] == "with_OOV"].copy()
        tt["date"] = pd.to_datetime(tt["day"])
        ae_df = tt[tt["model"] == "AE"].sort_values("date")
        pca_df = tt[tt["model"] == "PCA"].sort_values("date")
        if_df = tt[tt["model"] == "IF"].sort_values("date")

        ax_top = axes[0, col_idx]
        ax_top.plot(ae_df["date"], ae_df["FPR"], color="#d62728", lw=1.4, label="AE (статич. порог)")
        ax_top.plot(ae_df["date"], ae_df["FPR_adaptL4"], color="#2ca02c", lw=1.3, ls="-.", label="AE (адапт. по L4)")
        ax_top.plot(pca_df["date"], pca_df["FPR"], color="#1f77b4", lw=1.1, ls="--", alpha=0.8, label="PCA (статич.)")
        ax_top.axhline(0.05, color="gray", ls=":", lw=1.1, label="Номинал 5%")
        ax_top.set_title(f"LMDG, W={W}: дрейф FPR и адаптивная калибровка", fontsize=10.5, fontweight="bold")
        ax_top.set_ylabel("FPR")
        ax_top.grid(True, alpha=0.3)
        ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax_top.xaxis.set_major_locator(mdates.DayLocator(interval=14))
        if col_idx == 0:
            ax_top.legend(loc="upper left", fontsize=8)

        ax_bot = axes[1, col_idx]
        ae_att = ae_df.dropna(subset=["ROC"])
        pca_att = pca_df.dropna(subset=["ROC"])
        if_att = if_df.dropna(subset=["ROC"])
        x = np.arange(len(ae_att))
        wb = 0.26
        ax_bot.bar(x - wb, pca_att["ROC"], wb, color="#1f77b4", label="PCA")
        ax_bot.bar(x, ae_att["ROC"], wb, color="#d62728", label="AE")
        ax_bot.bar(x + wb, if_att["ROC"], wb, color="#9467bd", label="IF")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([d[5:] for d in ae_att["day"]], rotation=30)
        ax_bot.set_ylim(0.55, 1.02)
        ax_bot.set_ylabel("ROC-AUC")
        ax_bot.set_title(f"ROC-AUC в дни атак (W={W})", fontsize=10.5, fontweight="bold")
        ax_bot.grid(True, axis="y", alpha=0.3)
        if col_idx == 0:
            ax_bot.legend(loc="lower left", fontsize=8, ncol=3)

    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "lmdg_temporal_v2.png"), dpi=200)
    plt.close(fig)

    # График 2: Межхостовой перенос PCA, AE, IF (W=20 и W=50)
    fig, axes = plt.subplots(1, len(WS), figsize=(8.8 * len(WS), 5.2))
    if len(WS) == 1:
        axes = [axes]
    for idx_w, W in enumerate(WS):
        ax = axes[idx_w]
        hh_ = R[W]["host"]
        hh_ = hh_[hh_["ablation"] == "with_OOV"]
        hosts = sorted(hh_["host"].unique())
        x = np.arange(len(hosts))
        wb = 0.25
        for mi, (m, col) in enumerate([("PCA", "#1f77b4"), ("AE", "#d62728"), ("IF", "#9467bd")]):
            sub = hh_[hh_["model"] == m].groupby("host")[["ROC_in", "ROC_out"]].mean().reindex(hosts)
            ax.scatter(x + (mi - 1) * wb, sub["ROC_in"], marker="o", s=55, color=col, label=f"{m}: in-host" if idx_w == 0 else "")
            ax.scatter(x + (mi - 1) * wb, sub["ROC_out"], marker="v", s=65, facecolors="none", edgecolors=col, lw=1.6, label=f"{m}: cross-host" if idx_w == 0 else "")
            for hi_i in range(len(hosts)):
                ax.plot([x[hi_i] + (mi - 1) * wb] * 2, [sub["ROC_out"].iloc[hi_i], sub["ROC_in"].iloc[hi_i]], color=col, alpha=0.5, lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(hosts, rotation=20, ha="right")
        ax.set_ylim(0.50, 1.03)
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"Межхостовой перенос: in-host vs cross-host (W={W})", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if idx_w == 0:
            ax.legend(loc="lower left", fontsize=8, ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "lmdg_host_v2.png"), dpi=200)
    plt.close(fig)

    print(f"Графики сохранены в папку: {a.out}")