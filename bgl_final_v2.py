# -*- coding: utf-8 -*-
"""
КОНТРОЛЬНЫЙ ЭКСПЕРИМЕНТ НА BGL (v2: по замечаниям рецензента).
Запуск: python bgl_final_v2.py --seeds 5 --out bgl_v2_out
"""
import warnings
warnings.filterwarnings("ignore")

import os
import re
import time
import zipfile
import argparse
import urllib.request
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

URL = "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
ap = argparse.ArgumentParser()
ap.add_argument("--lines", type=int, default=1000000)
ap.add_argument("--ws", default="20,50")
ap.add_argument("--k", type=int, default=300)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--min_anom", type=int, default=30)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--file", default="")
ap.add_argument("--out", default="bgl_v2_out")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
K = a.k
WS = [int(x) for x in a.ws.split(",")]
MODELS = ["PCA", "AE", "IF", "OOV_only"]
T0 = time.time()

# ---------------- 1. Загрузка BGL ----------------
def find_log(root):
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(".log") and "bgl" in f.lower():
                return os.path.join(d, f)

path = a.file or find_log("data")
if not path:
    os.makedirs("data", exist_ok=True)
    print("Скачиваю BGL...")
    urllib.request.urlretrieve(URL, "data/BGL.zip")
    with zipfile.ZipFile("data/BGL.zip") as z:
        z.extractall("data")
    path = find_log("data")
assert path, "BGL.log не найден"

num = re.compile(r"0x[0-9a-fA-F]+|\d+")
tmap, lab, tid = {}, [], []
with open(path, "r", errors="ignore") as f:
    for i, line in enumerate(f):
        if i >= a.lines:
            break
        p = line.split(None, 9)
        if len(p) < 10:
            continue
        lab.append(0 if p[0] == "-" else 1)
        tid.append(tmap.setdefault(num.sub("<*>", p[9].strip()), len(tmap)))

lab = np.array(lab, dtype=np.int8)
tid = np.array(tid, dtype=np.int32)
N = len(lab)
print(f"Событий: {N}; шаблонов: {len(tmap)}; доля аномальных событий: {lab.mean():.4f}")

# ---------------- 2. Вспомогательные функции ----------------
def feats(ids, lk, use_oov=True):
    n = len(ids)
    dim = K + 1 if use_oov else K
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32)
    X_full = np.zeros((n, K + 1), dtype=np.float32)
    r = np.arange(n)
    for j in range(ids.shape[1]):
        np.add.at(X_full, (r, lk[ids[:, j]]), 1)
    X = X_full if use_oov else X_full[:, :K]
    return np.log1p(X)

def vocab(ids):
    c = np.bincount(ids.ravel(), minlength=len(tmap))
    top = np.argsort(-c)[:K]
    top = top[c[top] > 0]
    lk = np.full(len(tmap), K, dtype=np.int64)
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

def eval_all_metrics(s, y, thr):
    n_anom = int(y.sum())
    prev = float(y.mean()) if len(y) else np.nan
    has_both = 0 < n_anom < len(y)
    roc_v = float(roc_auc_score(y, s)) if has_both else np.nan
    pr_v = float(average_precision_score(y, s)) if has_both else np.nan
    if np.isnan(thr):
        return dict(
            ROC=roc_v, PRAUC=pr_v, Precision=np.nan, Recall=np.nan,
            F1=np.nan, FPR=np.nan, prev=prev, nan=n_anom
        )
    pred = s > thr
    fpr_v = float(pred[y == 0].mean()) if (y == 0).any() else np.nan
    if n_anom > 0:
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        prec_v = tp / max(tp + fp, 1)
        rec_v = tp / max(tp + fn, 1)
        f1_v = 2 * prec_v * rec_v / max(prec_v + rec_v, 1e-12)
    else:
        prec_v, rec_v, f1_v = np.nan, np.nan, np.nan
    return dict(
        ROC=roc_v, PRAUC=pr_v, Precision=float(prec_v), Recall=float(rec_v),
        F1=float(f1_v), FPR=fpr_v, prev=prev, nan=n_anom
    )

def safe_spearman(x, y_arr):
    x = np.asarray(x, dtype=float)
    y_arr = np.asarray(y_arr, dtype=float)
    mk = ~(np.isnan(x) | np.isnan(y_arr))
    if mk.sum() < 3 or np.std(x[mk]) == 0 or np.std(y_arr[mk]) == 0:
        return np.nan, np.nan
    r, p = spearmanr(x[mk], y_arr[mk])
    return float(r), float(p)

def boot_ci_iid(arr, n_boot=2000, seed=42):
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def boot_ci_block(arr, block_len=2, n_boot=2000, seed=42):
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(seed)
    n_blk = (n + block_len - 1) // block_len
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.randint(0, max(1, n - block_len + 1), size=n_blk)
        samp = np.concatenate([arr[s:s + block_len] for s in starts])[:n]
        means[b] = samp.mean()
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def split_random_idx(n, seed):
    p = np.random.RandomState(seed).permutation(n)
    a_, b_ = int(0.7 * n), int(0.8 * n)
    return p[:a_], p[a_:b_], p[b_:]

def split_block_idx(n, seed, B=50, guard=1):
    nb = (n + B - 1) // B
    bp = np.random.RandomState(seed).permutation(nb)
    a_, b_ = int(0.7 * nb), int(0.8 * nb)
    def expand(b_ids):
        out = []
        for blk in b_ids:
            s = blk * B + guard
            e = min((blk + 1) * B - guard, n)
            if e > s:
                out.append(np.arange(s, e))
        return np.concatenate(out) if out else np.array([], dtype=int)
    return expand(bp[:a_]), expand(bp[a_:b_]), expand(bp[b_:])

def make_overlap_train_from_base(tr_base, n0, W):
    """Строит окна с перекрытием (шаг W//4) строго внутри непрерывных обучающих отрезков без утечки в val/test."""
    is_tr = np.zeros(n0, dtype=bool)
    is_tr[tr_base] = True
    stride = max(1, W // 4)
    win_list, y_list = [], []
    i = 0
    while i < n0:
        if not is_tr[i]:
            i += 1
            continue
        j = i
        while j < n0 and is_tr[j]:
            j += 1
        ev_s, ev_e = i * W, j * W
        if ev_e - ev_s >= W:
            st = np.arange(ev_s, ev_e - W + 1, stride)
            ix = st[:, None] + np.arange(W)
            win_list.append(tid[ix])
            y_list.append(lab[ix].max(axis=1))
        i = j
    return np.vstack(win_list), np.concatenate(y_list)

# Проверка детерминизма AE
_i = tid[:60000].reshape(-1, 20)[:3000]
_X = feats(_i, vocab(_i))
det_ok = float(np.abs(make_scorer("AE", _X, 0)(_X[:200]) - make_scorer("AE", _X, 0)(_X[:200])).max()) < 1e-6
print("Детерминизм автоэнкодера:", "OK" if det_ok else "FAIL")

# ---------------- 3. Эксперимент по размерам окон ----------------
def run_W(W):
    st0 = np.arange(0, N - W + 1, W)
    ix0 = st0[:, None] + np.arange(W)
    ids0, y0 = tid[ix0], lab[ix0].max(axis=1)
    n0 = len(y0)

    chrono_specs = [("T_last20", 0.70, 0.10, 0.20)]
    for c in np.arange(0.30, 0.851, 0.05):
        chrono_specs.append((f"T_{int(round(c * 100)):02d}", float(c), 0.05, 0.10))

    # Единый равный бюджет нормальных окон в train для всех схем
    norm_counts = [int((y0[:int(0.7 * n0)] == 0).sum())]
    for _, c, v, t_len in chrono_specs:
        a_ = int(c * n0)
        b_ = int((c + v) * n0)
        e_ = min(n0, int((c + v + t_len) * n0))
        if y0[b_:e_].sum() >= a.min_anom:
            norm_counts.append(int((y0[:max(1, a_ - 2)] == 0).sum()))
    equal_train_cap = min(norm_counts)
    print(f"\n[{time.time()-T0:5.0f}s] W={W}: базовых окон={n0}, равный лимит train (норма)={equal_train_cap}", flush=True)

    rows, leak = [], []

    def eval_split(sname, grp, ids_tr, y_tr, ids_va, y_va, ids_te, y_te, seed, use_oov=True):
        lk = vocab(ids_tr)
        tr_norm = ids_tr[y_tr == 0]
        va_norm = ids_va[y_va == 0]
        rng = np.random.RandomState(seed)
        if len(tr_norm) > equal_train_cap:
            tr_norm = tr_norm[rng.choice(len(tr_norm), equal_train_cap, replace=False)]

        if seed == 0 and use_oov:
            leak.append(dict(
                W=W, scheme=sname, group=grp,
                L4=float(np.mean(lk[ids_te.ravel()] == K)),
                test_anom=int(y_te.sum()), test_prev=float(y_te.mean()),
                train_norm_used=len(tr_norm)
            ))

        Xtr = feats(tr_norm, lk, use_oov=use_oov)
        Xva = feats(va_norm, lk, use_oov=use_oov)
        Xte = feats(ids_te, lk, use_oov=use_oov)

        for mo in MODELS:
            if mo == "OOV_only" and not use_oov:
                continue
            sc = make_scorer(mo, Xtr, seed, lk=lk)
            if len(va_norm) > 0:
                sv = sc(va_norm) if mo == "OOV_only" else sc(Xva)
                thr = float(np.quantile(sv, 0.95))
            else:
                thr = np.nan
            st = sc(ids_te) if mo == "OOV_only" else sc(Xte)
            m = eval_all_metrics(st, y_te, thr)
            if sname == "S1b_random" and use_oov:
                m["shuf_ROC"] = float(roc_auc_score(np.random.RandomState(9 + seed).permutation(y_te), st))
            rows.append(dict(
                W=W, scheme=sname, group=grp, ablation=("with_OOV" if use_oov else "no_OOV"),
                model=mo, seed=seed, **m
            ))

    # Случайные схемы (S1a без утечки в test, S1b, S5 с буфером)
    for seed in range(a.seeds):
        tr, va, te = split_random_idx(n0, seed)
        eval_split("S1b_random", "random", ids0[tr], y0[tr], ids0[va], y0[va], ids0[te], y0[te], seed, use_oov=True)
        eval_split("S1b_random", "random", ids0[tr], y0[tr], ids0[va], y0[va], ids0[te], y0[te], seed, use_oov=False)
        ids_ov, y_ov = make_overlap_train_from_base(tr, n0, W)
        eval_split("S1a_overlap_clean", "random", ids_ov, y_ov, ids0[va], y0[va], ids0[te], y0[te], seed, use_oov=True)
        tr_b, va_b, te_b = split_block_idx(n0, seed, B=50, guard=1)
        eval_split("S5_blocked", "random", ids0[tr_b], y0[tr_b], ids0[va_b], y0[va_b], ids0[te_b], y0[te_b], seed, use_oov=True)

    # Хронологические срезы (только представительные блоки с >= min_anom аномалиями)
    for sname, c, v, t_len in chrono_specs:
        a_ = int(c * n0)
        b_ = int((c + v) * n0)
        e_ = min(n0, int((c + v + t_len) * n0))
        tr_c = np.arange(0, max(1, a_ - 2))
        va_c = np.arange(a_, max(a_ + 1, b_ - 2))
        te_c = np.arange(b_, e_)
        if y0[te_c].sum() < a.min_anom:
            continue
        for seed in range(a.seeds):
            eval_split(sname, "chrono", ids0[tr_c], y0[tr_c], ids0[va_c], y0[va_c], ids0[te_c], y0[te_c], seed, use_oov=True)
            eval_split(sname, "chrono", ids0[tr_c], y0[tr_c], ids0[va_c], y0[va_c], ids0[te_c], y0[te_c], seed, use_oov=False)

    print(f"[{time.time()-T0:5.0f}s] W={W} готово", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(leak), equal_train_cap

R = {W: run_W(W) for W in WS}
df_all = pd.concat([R[W][0] for W in WS], ignore_index=True)
lk_all = pd.concat([R[W][1] for W in WS], ignore_index=True)
df_all.to_csv(os.path.join(a.out, "bgl_results_v2.csv"), index=False)
lk_all.to_csv(os.path.join(a.out, "bgl_folds_v2.csv"), index=False)

# ---------------- 4. Итоговый отчёт ----------------
O = []
for W in WS:
    d, l, cap = R[W]
    O.append(f"\n{'#' * 22} BGL ОКНО W={W} (equal_train_cap={cap}) {'#' * 22}")
    d_main = d[d["ablation"] == "with_OOV"]

    O.append("--- 1. Проверки корректности и случайные схемы (with_OOV, среднее по 5 seeds) ---")
    rnd_tab = d_main[d_main["group"] == "random"].groupby(["model", "scheme"])[
        ["ROC", "PRAUC", "Precision", "Recall", "F1", "FPR", "shuf_ROC"]
    ].mean().round(3)
    O.append(rnd_tab.to_string())

    folds = l[l["group"] == "chrono"].set_index("scheme")
    valid_schemes = folds[folds["test_anom"] >= a.min_anom].index.tolist()
    O.append(f"\n--- 2. Хронологические блоки (n={len(valid_schemes)}, test_anom >= {a.min_anom}) ---")
    ch_piv = d_main[(d_main["group"] == "chrono") & (d_main["scheme"].isin(valid_schemes))].pivot_table(
        index="scheme", columns="model", values=["ROC", "PRAUC", "F1", "FPR"]
    ).round(3)
    O.append(ch_piv.to_string())

    O.append("\n--- 3. Разложение эффекта, 95% ДИ (i.i.d. и блочный) и критерий Уилкоксона ---")
    for mo in MODELS:
        s1a = d_main[(d_main["model"] == mo) & (d_main["scheme"] == "S1a_overlap_clean")]["ROC"].mean()
        s1b = d_main[(d_main["model"] == mo) & (d_main["scheme"] == "S1b_random")]["ROC"].mean()
        s5 = d_main[(d_main["model"] == mo) & (d_main["scheme"] == "S5_blocked")]["ROC"].mean()
        ch_by_blk = d_main[(d_main["model"] == mo) & (d_main["scheme"].isin(valid_schemes))].groupby("scheme")["ROC"].mean().reindex(valid_schemes)
        drops = (s1b - ch_by_blk).values
        m_iid, lo_iid, hi_iid = boot_ci_iid(drops, n_boot=a.n_boot, seed=42)
        m_blk, lo_blk, hi_blk = boot_ci_block(drops, block_len=2, n_boot=a.n_boot, seed=42)
        try:
            _, p_wil = wilcoxon(drops)
        except Exception:
            p_wil = np.nan
        rho_l4, p_l4 = safe_spearman(folds.loc[valid_schemes, "L4"].values, ch_by_blk.values)
        O.append(
            f"{mo:8s}: S1a={s1a:.3f}, S1b={s1b:.3f}, S5={s5:.3f}, Chrono={ch_by_blk.mean():.3f} | "
            f"Overlap(S1a-S1b)={s1a-s1b:+.3f}, Prox(S1b-S5)={s1b-s5:+.3f}, Shift(S5-Ch)={s5-ch_by_blk.mean():+.3f}"
        )
        O.append(
            f"          Падение (S1b-Ch)={m_iid:+.3f} | 95% ДИ i.i.d.=[{lo_iid:+.3f}, {hi_iid:+.3f}], "
            f"блочный=[{lo_blk:+.3f}, {hi_blk:+.3f}], Wilcoxon p={p_wil:.4f}, Spearman(L4, ROC)={rho_l4:+.3f} (p={p_l4:.3f})"
        )

    O.append("\n--- 4. Абляционное исследование: with_OOV vs no_OOV (S1b vs Chrono) ---")
    abl_rows = []
    for abl in ("with_OOV", "no_OOV"):
        sub_a = d[d["ablation"] == abl]
        for mo in ("PCA", "AE", "IF"):
            r_rnd = sub_a[(sub_a["model"] == mo) & (sub_a["scheme"] == "S1b_random")][["ROC", "PRAUC", "F1", "FPR"]].mean()
            r_ch = sub_a[(sub_a["model"] == mo) & (sub_a["scheme"].isin(valid_schemes))][["ROC", "PRAUC", "F1", "FPR"]].mean()
            abl_rows.append(dict(
                ablation=abl, model=mo,
                ROC_rnd=r_rnd["ROC"], ROC_ch=r_ch["ROC"], ROC_drop=r_rnd["ROC"] - r_ch["ROC"],
                PRAUC_ch=r_ch["PRAUC"], F1_ch=r_ch["F1"], FPR_ch=r_ch["FPR"]
            ))
    O.append(pd.DataFrame(abl_rows).round(3).to_string(index=False))

txt = "\n".join(O)
print(txt)
with open(os.path.join(a.out, "bgl_verdict_v2.txt"), "w", encoding="utf-8") as f:
    f.write(txt)