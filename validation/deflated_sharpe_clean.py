"""Deflated Sharpe on the LEAK-FREE walk-forward trials.

Uses _walk_forward_clean_trials.jsonl + _walk_forward_clean_results.csv.
Same DSR formula as _deflated_sharpe.py but on clean iso data.
"""
import json, math, csv, statistics
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
GAMMA = 0.5772156649

def phi_inv(p):
    if p <= 0 or p >= 1:
        if p <= 0: return float('-inf')
        return float('inf')
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    elif p <= 1 - p_low:
        q = p - 0.5; r = q*q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)

def phi_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def compute_dsr(sr, n_obs, M, var_sr, skew, kurt):
    sqrt_var = math.sqrt(var_sr) if var_sr > 0 else 0
    sr_0 = sqrt_var * ((1 - GAMMA) * phi_inv(1 - 1/M) + GAMMA * phi_inv(1 - 1/(M * math.e)))
    num = (sr - sr_0) * math.sqrt(n_obs - 1)
    denom_inner = 1 - skew * sr + ((kurt - 1) / 4) * sr**2
    if denom_inner <= 0: denom_inner = 1e-9
    denom = math.sqrt(denom_inner)
    dsr = num / denom
    return dsr, phi_cdf(dsr), sr_0

def main():
    trials_path = ROOT / "data" / "_walk_forward_clean_trials.jsonl"
    trials = []
    with open(trials_path) as fh:
        for line in fh:
            trials.append(json.loads(line))
    print(f"loaded {len(trials):,} clean trials")

    by_window = defaultdict(list)
    for t in trials:
        by_window[t["window"]].append(t.get("train_sharpe", 0))

    print("\n=== Clean trial-Sharpe distribution per window ===")
    print(f"  {'window':>7}{'n_trials':>10}{'mean':>8}{'std':>8}{'min':>8}{'max':>8}")
    for win in sorted(by_window):
        sh = by_window[win]
        print(f"  {win:>7}{len(sh):>10}{statistics.mean(sh):>+8.2f}{statistics.stdev(sh) if len(sh)>1 else 0:>+8.2f}{min(sh):>+8.2f}{max(sh):>+8.2f}")

    # Use Cut I daily moments as proxy (same trade tape distribution)
    skew, kurt = -0.613, 4.717

    print("\n=== Clean Deflated Sharpe per window ===")
    results_csv = ROOT / "data" / "_walk_forward_clean_results.csv"
    with open(results_csv) as fh:
        wf = list(csv.DictReader(fh))
    print(f"  {'window':>7}{'test SR':>10}{'n_test':>8}{'M':>8}{'Var(SR)':>10}{'SR_0':>8}{'DSR':>8}{'p-val':>9}")
    for r in wf:
        win = int(r["window"])
        test_sharpe = float(r["test_sharpe"])
        n_test = int(r["test_n"])
        win_sharpes = by_window[win]
        if not win_sharpes or n_test < 5: continue
        var_sr = statistics.variance(win_sharpes) if len(win_sharpes) > 1 else 0
        M = len(win_sharpes)
        dsr, p_val, sr_0 = compute_dsr(test_sharpe, n_test, M, var_sr, skew, kurt)
        print(f"  {win:>7}{test_sharpe:>+10.2f}{n_test:>8}{M:>8}{var_sr:>+10.2f}{sr_0:>+8.2f}{dsr:>+8.2f}{p_val:>9.4f}")

    # Pooled
    print("\n=== Pooled DSR (clean) ===")
    test_sharpes = []; test_ns = []
    for r in wf:
        s = float(r["test_sharpe"]); n = int(r["test_n"])
        if n < 5: continue
        test_sharpes.append(s); test_ns.append(n)
    if test_sharpes:
        weights = [math.sqrt(n) for n in test_ns]
        wsum = sum(weights)
        pooled_sharpe = sum(s*w for s, w in zip(test_sharpes, weights)) / wsum
        pooled_n = sum(test_ns)
        M_eff = 2160
        all_train = [s for w in by_window.values() for s in w if s != 0]
        var_all = statistics.variance(all_train) if len(all_train) > 1 else 0
        dsr_pool, p_pool, sr_0_pool = compute_dsr(pooled_sharpe, pooled_n, M_eff, var_all, skew, kurt)
        print(f"  pooled test Sharpe: {pooled_sharpe:+.2f} (n_pool={pooled_n}, {len(test_sharpes)} windows)")
        print(f"  M = {M_eff}    Var(SR_train) = {var_all:.2f}")
        print(f"  SR_0 (expected max under null) = {sr_0_pool:+.2f}")
        print(f"  DSR = {dsr_pool:+.3f}    p-value = {p_pool:.4f}")
        if dsr_pool > 1.645:
            print(f"  VERDICT: edge survives multiple-testing at p < 0.05  (CLEAN ISO)")
        elif dsr_pool > 0:
            print(f"  VERDICT: edge plausible but not significant at p < 0.05  (CLEAN ISO)")
        else:
            print(f"  VERDICT: clean Sharpe within best-of-{M_eff} null range")

        # Comparison with leaky
        print()
        print("=== Leaky vs Clean comparison ===")
        print(f"  Leaky pooled Sharpe: +35.45   DSR +1.675   p=0.953")
        print(f"  Clean pooled Sharpe: {pooled_sharpe:+.2f}   DSR {dsr_pool:+.3f}   p={p_pool:.4f}")

if __name__ == "__main__":
    main()
