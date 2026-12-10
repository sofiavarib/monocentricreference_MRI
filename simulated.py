import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
 
def domain_params(d):
    if d == 0:
        return 1.0, 0.0, 0.5, (0.95, 1.05)
 
    r = d/30
    scale = 1.0 + 0.6 * r
    bias = 3.0 * r
    noise_std = 0.5 + 3.5 * r
    alpha_range = (1.15 - 0.35 * r, 1.35 + 0.45 * r)
    return scale, bias, noise_std, alpha_range
 
 
def gen_domain(rng, n_samples, n_points, y, d):
    scale, bias, noise_std, (a_low, a_high) = domain_params(d)
 
    # Original signal order; class 1 shifts the second half of the signal
    x = rng.beta(2.2, 2.4, size=(n_samples, n_points)).astype(np.float32) * 30.0
    x[y == 1, n_points // 2 :] += 2.2
 
    alphas = rng.uniform(a_low, a_high, size=(n_samples, 1)).astype(np.float32)
    x = np.power(x + 1.0, alphas) * np.float32(scale) + np.float32(bias)
    if noise_std > 0.0:
        x = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)
    return np.clip(x, 0.0, None)
 
 
def paired_wilcoxon(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diffs = a - b
    mean_diff = float(np.mean(diffs))
    if np.allclose(diffs, 0.0):
        return mean_diff, np.nan, np.nan
    stat, p_val = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return mean_diff, float(stat), float(p_val)
 
 
def run_extrapolation(
    seed,
    n_domains=30,
    train_max=15,        # train on domains 0..train_max, test on train_max+1..n_domains-1
    n_samples=200,       # samples per distorted domain
    n_ref=600,           # samples in the reference domain 0 (larger, like the monocentric dataset)
    n_points=1000,
    point_stride=5,
    train_frac=0.7,
):
    rng = np.random.default_rng(seed)
    percentiles = np.array([5.0, 25.0, 50.0, 75.0, 95.0], dtype=np.float32)
 
    # ---- data: every domain is split into train / test
    dom = {}
    for d in range(n_domains):
        n = n_ref if d == 0 else n_samples
        y_d = rng.choice([0, 1], size=n)
        X_d = gen_domain(rng, n, n_points, y_d, d)
        idx = rng.permutation(n)
        k = int(n * train_frac)
        dom[d] = dict(X_tr=X_d[idx[:k]], y_tr=y_d[idx[:k]],
                      X_te=X_d[idx[k:]], y_te=y_d[idx[k:]], X=X_d, y=y_d)
 
    train_doms = list(range(0, train_max + 1))
    test_doms = list(range(train_max + 1, n_domains))
 
    X_tr = np.concatenate([dom[d]["X_tr"] for d in train_doms])
    y_tr = np.concatenate([dom[d]["y_tr"] for d in train_doms])
    # Seen test set: held-out split of every training domain
    X_se = np.concatenate([dom[d]["X_te"] for d in train_doms])
    y_se = np.concatenate([dom[d]["y_te"] for d in train_doms])
 
    # ---- normalizations (all parameters estimated on training data only)
    def sub(X_arr):
        return np.asarray(X_arr, dtype=np.float32)[:, ::point_stride]
 
    def nyul_map(X_arr, ref_landmarks):
        # Piecewise-linear mapping of each signal's percentiles onto the standard landmarks,
        # with linear extrapolation outside the extreme landmarks (as in Nyul's method)
        X_arr = np.asarray(X_arr, dtype=np.float32)
        src_lms = np.percentile(X_arr, percentiles, axis=1).T
        Xs = sub(X_arr)
        out = np.empty_like(Xs, dtype=np.float32)
        ref = ref_landmarks
        for i in range(X_arr.shape[0]):
            s, v = src_lms[i], Xs[i]
            o = np.interp(v, s, ref)
            lo, hi = v < s[0], v > s[-1]
            o[lo] = ref[0] + (v[lo] - s[0]) * (ref[1] - ref[0]) / (s[1] - s[0] + 1e-8)
            o[hi] = ref[-1] + (v[hi] - s[-1]) * (ref[-1] - ref[-2]) / (s[-1] - s[-2] + 1e-8)
            out[i] = o
        return out
 
    def local_minmax(X_arr):
        Xs = sub(X_arr)
        mn = Xs.min(axis=1, keepdims=True)
        mx = Xs.max(axis=1, keepdims=True)
        return (Xs - mn) / (mx - mn + 1e-8)
 
    def local_zscore(X_arr):
        Xs = sub(X_arr)
        mu = Xs.mean(axis=1, keepdims=True)
        sd = Xs.std(axis=1, keepdims=True)
        return np.clip((Xs - mu) / (sd + 1e-8), -3.0, 3.0)
 
    lm_clean = np.percentile(dom[0]["X_tr"], percentiles, axis=1).mean(axis=1)   # reference domain only
    lm_pooled = np.percentile(X_tr, percentiles, axis=1).mean(axis=1)            # all training domains
    g_min, g_max = float(X_tr.min()), float(X_tr.max())
    g_mean, g_std = float(X_tr.mean()), float(X_tr.std())
 
    methods = {
        "No Normalization": sub,
        "Nyul Clean": lambda X: nyul_map(X, lm_clean),
        "Nyul Pooled": lambda X: nyul_map(X, lm_pooled),
        "Global MinMax": lambda X: np.clip((sub(X) - g_min) / (g_max - g_min + 1e-8), 0.0, 1.0),
        "Global Z-score": lambda X: np.clip((sub(X) - g_mean) / (g_std + 1e-8), -3.0, 3.0),
    }
 
    # ---- train once per method, evaluate on seen split and on each unseen domain
    rows = []
    for name, norm in methods.items():
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=5000, tol=1e-3, random_state=42),
        )
        clf.fit(norm(X_tr), y_tr)
 
        Xs_norm = norm(X_se)
        rows.append({
            "Seed": seed, "Method": name, "Domain": "seen",
            "BalAcc": balanced_accuracy_score(y_se, clf.predict(Xs_norm)),
            "AUC": roc_auc_score(y_se, clf.predict_proba(Xs_norm)[:, 1]),
        })
        for d in test_doms:
            Xu_norm = norm(dom[d]["X"])
            rows.append({
                "Seed": seed, "Method": name, "Domain": d,
                "BalAcc": balanced_accuracy_score(dom[d]["y"], clf.predict(Xu_norm)),
                "AUC": roc_auc_score(dom[d]["y"], clf.predict_proba(Xu_norm)[:, 1]),
            })
    return rows
 
 
def main(seeds=range(10), n_domains=30, train_max=15):
    t0 = time.perf_counter()
    rows = []
    for seed in seeds:
        rows += run_extrapolation(seed, n_domains=n_domains, train_max=train_max)
    df = pd.DataFrame(rows)
    df.to_csv("simulation_extrapolation_by_domain.csv", index=False)
 
    # One value per seed and method: seen metrics, and unseen metrics averaged over unseen domains
    seen = df[df["Domain"] == "seen"].set_index(["Seed", "Method"])[["BalAcc", "AUC"]]
    unseen = df[df["Domain"] != "seen"].groupby(["Seed", "Method"])[["BalAcc", "AUC"]].mean()
    per_seed = seen.add_prefix("Seen ").join(unseen.add_prefix("Unseen ")).reset_index()
    metrics = ["Seen BalAcc", "Seen AUC", "Unseen BalAcc", "Unseen AUC"]
 
    n_seeds = per_seed["Seed"].nunique()
    print(f"=== Train on domains 0..{train_max}, test on {train_max + 1}..{n_domains - 1} "
          f"(mean ± std over {n_seeds} seeds) ===")
    mean = per_seed.groupby("Method")[metrics].mean()
    std = per_seed.groupby("Method")[metrics].std()
    print((mean.round(4).astype(str) + " ± " + std.round(4).astype(str)).to_string())
 
    clean_df = per_seed[per_seed["Method"] == "Nyul Clean"].sort_values("Seed")
    wilcoxon_rows = []
    for baseline in [
        "No Normalization", "Nyul Pooled",
        "Global MinMax", "Global Z-score"
    ]:
        base_df = per_seed[per_seed["Method"] == baseline].sort_values("Seed")
        for metric in metrics:
            diff, stat, p_val = paired_wilcoxon(clean_df[metric].values, base_df[metric].values)
            wilcoxon_rows.append(
                {
                    "Comparison": f"Nyul Clean vs {baseline}",
                    "Metric": metric,
                    "Mean Diff (Clean - Base)": round(diff, 4),
                    "W Stat": np.nan if np.isnan(stat) else round(stat, 4),
                    "p-value (2-sided)": np.nan if np.isnan(p_val) else round(p_val, 4),
                }
            )
 
    print(f"\n=== Paired Wilcoxon Signed-Rank Tests (n = {n_seeds} seeds) ===")
    print(pd.DataFrame(wilcoxon_rows).to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.2f}s.")
 
 
if __name__ == "__main__":
    main()