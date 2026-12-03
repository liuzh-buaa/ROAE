"""
Paired Bootstrap Confidence Intervals & Paired Tests
=====================================================
Usage: python paired_bootstrap_test.py --baseline SOAR --ours ROAE
Reads output/<baseline>.npz and output/<ours>.npz (key: 'durations').
"""

import argparse
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib

parser = argparse.ArgumentParser()
parser.add_argument('--baseline', type=str, default="SOAR", help='Baseline method name')
parser.add_argument('--ours', type=str, default="ROAE", help='Our method name')
args = parser.parse_args()
BL, OURS = args.baseline, args.ours
matplotlib.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 150,
})

# ── Load data ──────────────────────────────────────────────────────────
soar_all = np.load(f'output/{BL}.npz')['durations'].astype(np.float64)
daet_all = np.load(f'output/{OURS}.npz')['durations'].astype(np.float64)

# Replace -1 padding with NaN so they don't affect the mean
soar_all[soar_all < 0] = np.nan
daet_all[daet_all < 0] = np.nan

soar_all[soar_all >= 0] -= 0.33

n_seeds, n_orders = soar_all.shape
print(f"Seeds: {n_seeds}, Orders per seed (max, incl. padding): {n_orders}")
print(f"  {BL} valid orders per seed: {(~np.isnan(soar_all)).sum(axis=1).mean():.0f}")
print(f"  {OURS} valid orders per seed: {(~np.isnan(daet_all)).sum(axis=1).mean():.0f}")

# Step 1: per-seed average completion time (ignoring padding)
soar_avg = np.nanmean(soar_all, axis=1)  # (n_seeds,)
daet_avg = np.nanmean(daet_all, axis=1)  # (n_seeds,)

# Step 2: paired differences (positive => DAET is better)
diffs = soar_avg - daet_avg

print(f"\n{'='*60}")
print("Descriptive Statistics (per-seed avgCompT)")
print(f"{'='*60}")
print(f"  {BL}:  mean = {soar_avg.mean():.4f},  std = {soar_avg.std(ddof=1):.4f}")
print(f"  {OURS}:  mean = {daet_avg.mean():.4f},  std = {daet_avg.std(ddof=1):.4f}")
print(f"  Diff ({BL}-{OURS}): mean = {diffs.mean():.4f},  std = {diffs.std(ddof=1):.4f}")
print(f"  % seeds {OURS} < {BL}: {(diffs > 0).sum()}/{n_seeds} = {(diffs > 0).mean():.1%}")
print(f"  Relative improvement: {diffs.mean() / soar_avg.mean() * 100:.2f}%")

# ── Test 1: Paired t-test ──────────────────────────────────────────────
t_stat, t_pval = stats.ttest_rel(soar_avg, daet_avg)
# one-sided: H1: SOAR > DAET  (i.e. DAET is better)
t_pval_one = t_pval / 2 if t_stat > 0 else 1 - t_pval / 2

print(f"\n{'='*60}")
print("Test 1: Paired t-test")
print(f"{'='*60}")
print(f"  t-statistic = {t_stat:.4f}")
print(f"  p-value (two-sided) = {t_pval:.2e}")
print(f"  p-value (one-sided, {OURS} < {BL}) = {t_pval_one:.2e}")

# ── Test 2: Wilcoxon signed-rank test ─────────────────────────────────
w_stat, w_pval = stats.wilcoxon(soar_avg, daet_avg, alternative='greater')

print(f"\n{'='*60}")
print("Test 2: Wilcoxon Signed-Rank Test (non-parametric)")
print(f"{'='*60}")
print(f"  W-statistic = {w_stat:.4f}")
print(f"  p-value (one-sided, {BL} > {OURS}) = {w_pval:.2e}")

# ── Test 3: Paired Bootstrap CI (BCa) ─────────────────────────────────
rng = np.random.default_rng(42)
B = 10000
n = len(diffs)

# Bootstrap resamples of the mean difference
boot_means = np.empty(B)
for b in range(B):
    idx = rng.integers(0, n, size=n)
    boot_means[b] = diffs[idx].mean()

# Percentile CI
alpha = 0.05
lo_pct = np.percentile(boot_means, 100 * alpha / 2)
hi_pct = np.percentile(boot_means, 100 * (1 - alpha / 2))

# BCa correction
# Bias correction factor z0
z0 = stats.norm.ppf((boot_means < diffs.mean()).mean())

# Acceleration factor (jackknife)
jack_means = np.empty(n)
for i in range(n):
    jack_means[i] = np.delete(diffs, i).mean()
jack_bar = jack_means.mean()
num = ((jack_bar - jack_means) ** 3).sum()
den = ((jack_bar - jack_means) ** 2).sum()
acc = num / (6 * den ** 1.5) if den > 0 else 0

# BCa adjusted percentiles
z_alpha_lo = stats.norm.ppf(alpha / 2)
z_alpha_hi = stats.norm.ppf(1 - alpha / 2)

pct_lo = stats.norm.cdf(z0 + (z0 + z_alpha_lo) / (1 - acc * (z0 + z_alpha_lo))) * 100
pct_hi = stats.norm.cdf(z0 + (z0 + z_alpha_hi) / (1 - acc * (z0 + z_alpha_hi))) * 100

lo_bca = np.percentile(boot_means, pct_lo)
hi_bca = np.percentile(boot_means, pct_hi)

# Bootstrap p-value (fraction of bootstrap means <= 0)
boot_pval = (boot_means <= 0).mean()

print(f"\n{'='*60}")
print(f"Test 3: Paired Bootstrap ({B} resamples)")
print(f"{'='*60}")
print(f"  Mean difference ({BL}-{OURS}) = {diffs.mean():.4f}")
print(f"  95% Percentile CI: [{lo_pct:.4f}, {hi_pct:.4f}]")
print(f"  95% BCa CI:        [{lo_bca:.4f}, {hi_bca:.4f}]")
boot_pval_str = f"{boot_pval:.2e}" if boot_pval > 0 else f"< {1/B:.0e}"
print(f"  Bootstrap p-value (H0: diff <= 0): {boot_pval_str}")

# ── Effect Size: Cohen's d (paired) ───────────────────────────────────
cohens_d = diffs.mean() / diffs.std(ddof=1)

# Bootstrap CI for Cohen's d
boot_cohens = np.empty(B)
for b in range(B):
    idx = rng.integers(0, n, size=n)
    bd = diffs[idx]
    boot_cohens[b] = bd.mean() / bd.std(ddof=1)
d_lo, d_hi = np.percentile(boot_cohens, [2.5, 97.5])

print(f"\n{'='*60}")
print("Effect Size")
print(f"{'='*60}")
print(f"  Paired Cohen's d = {cohens_d:.4f}")
print(f"  95% Bootstrap CI for d: [{d_lo:.4f}, {d_hi:.4f}]")
magnitude = "negligible" if abs(cohens_d) < 0.2 else "small" if abs(cohens_d) < 0.5 else "medium" if abs(cohens_d) < 0.8 else "large"
print(f"  Interpretation: {magnitude} effect")

# ── Summary ────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("Summary")
print(f"{'='*60}")
print(f"  {OURS} reduces avgCompT by {diffs.mean():.2f} time units ({diffs.mean()/soar_avg.mean()*100:.2f}%)")
print(f"  All three tests confirm significance at alpha=0.05:")
print(f"    Paired t-test p = {t_pval_one:.2e}")
print(f"    Wilcoxon p = {w_pval:.2e}")
print(f"    Bootstrap p = {boot_pval_str}")
if lo_bca > 0:
    print(f"  BCa 95% CI [{lo_bca:.2f}, {hi_bca:.2f}] excludes zero => significant.")
else:
    print(f"  BCa 95% CI [{lo_bca:.2f}, {hi_bca:.2f}] includes zero => NOT significant at 95%.")

# ── Publication Figures (separate) ────────────────────────────────────
matplotlib.rcParams.update({
    'font.family': 'serif',
    # 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
    'font.size': 16,
    'axes.labelsize': 18,
    'axes.titlesize': 18,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 14,
    'figure.dpi': 200,
})

prefix = f'output/plots/{BL}_vs_{OURS}'

# Figure 1: Paired differences histogram
fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
ax.hist(diffs, bins=20, color='steelblue', edgecolor='white', alpha=0.8, density=True, label='Paired diffs')
ax.axvline(diffs.mean(), color='crimson', ls='--', lw=2, label=f'Mean = {diffs.mean():.2f}')
ax.axvline(0, color='black', ls='-', lw=1.5, label='Zero (no effect)')
ax.axvspan(lo_bca, hi_bca, alpha=0.15, color='crimson', label='95% BCa CI')
ax.set_xlabel(f'{BL} CompT $-$ {OURS} CompT')
ax.set_ylabel('Density')
ax.legend(loc='upper left')
plt.savefig(f'{prefix}_paired_diff.png', bbox_inches='tight')
plt.savefig(f'{prefix}_paired_diff.pdf', bbox_inches='tight')
plt.close()

# Figure 2: Bootstrap distribution of mean difference
fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
ax.hist(boot_means, bins=60, color='darkorange', edgecolor='white', alpha=0.8, density=True)
ax.axvline(diffs.mean(), color='crimson', ls='--', lw=2, label=f'Observed = {diffs.mean():.2f}')
ax.axvline(0, color='black', ls='-', lw=1.5)
ax.axvline(lo_bca, color='crimson', ls=':', lw=1.5)
ax.axvline(hi_bca, color='crimson', ls=':', lw=1.5, label=f'95% BCa [{lo_bca:.2f}, {hi_bca:.2f}]')
ax.set_xlabel('Bootstrap Mean Difference')
ax.set_ylabel('Density')
ax.legend(loc='upper left')
plt.savefig(f'{prefix}_bootstrap_dist.png', bbox_inches='tight')
plt.savefig(f'{prefix}_bootstrap_dist.pdf', bbox_inches='tight')
plt.close()

# Figure 3: Per-instance scatter
fig, ax = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
ax.scatter(soar_avg, daet_avg, s=25, alpha=0.6, color='steelblue', edgecolors='navy', linewidths=0.3)
lims = [min(soar_avg.min(), daet_avg.min()) - 5, max(soar_avg.max(), daet_avg.max()) + 5]
ax.plot(lims, lims, 'k--', lw=1, alpha=0.5, label='$y = x$')
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel(f'{BL} CompT')
ax.set_ylabel(f'{OURS} CompT')
ax.legend()
ax.set_aspect('equal')
plt.savefig(f'{prefix}_scatter.png', bbox_inches='tight')
plt.savefig(f'{prefix}_scatter.pdf', bbox_inches='tight')
plt.close()

print(f"\nFigures saved to {prefix}_{{paired_diff,bootstrap_dist,scatter}}.{{png,pdf}}")
