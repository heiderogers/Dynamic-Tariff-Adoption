"""
Bass Diffusion Model — Pipeline 3b (revised, revision plan step 4)

Year by year Bass model with a time varying pool of potential adopters:

    new adopters(t) = (p + q * F(t-1) / N(t)) * (N(t) - F(t-1))
    F(t)            = F(t-1) + new adopters(t)
    N(t)            = min(M(t), I(t))

F(t): households on a dynamic tariff at the end of year t
M(t): households for whom switching pays. After the VAT correction S* is positive
      for all four archetypes, so M(t) = all households (42M, constant).
I(t): households with a smart meter (all installed intelligente Messsysteme), two paths:
      central: corrected end-2025 stock plus the pace observed in H1 2026 (+1.5M a year)
      floor:   mandatory rollout only (90% of mandatory cases by end-2032, section 45 MsbG),
               other installs held at their 30 June 2026 level
Start: F(2025) = 2% of households (ACER dataset, Germany, market based dynamic price),
       F(2024) = 1% (ACER 2025 report). Both are whole percent approximations.
p, q:  nine literature scenarios (3 p x 3 q) plus one calibrated p per q, chosen so that the
       model reproduces the 2024 to 2025 increase (0.42M to 0.84M).

Key sources:
  ACER dataset "Retail energy markets dashboard 2025" (dataitems/1279): DE 2025 dynamic price 2%
  ACER/CEER 2025 retail monitoring report, Figure 6 data (dataitems/992): DE 2024 dynamic price 1%
  BNetzA press release 21.09.2026 and data https://www.bundesnetzagentur.de/1033662:
      3,172,579 smart meters of 54,135,202 metering points at 30.06.2026; +765,000 in H1 2026;
      mandatory cases 1,259,270 of 4,831,178 (30.06.2026), 1,095,715 of 4,709,487 (end-2025);
      corrected end-2025 stock 2,406,454 (CHECK against BNetzA table before citing)
  Section 45 MsbG: 90% of mandatory cases by end-2032
  Verma et al. (2025), Becker et al. (2009) via Massiani and Gohs (2015), Turk and Trkman (2012): p and q ranges

Outputs:
  data_simulation/bass_adoption.csv
  data_simulation/plot_adoption_3panels.png
  data_simulation/plot_wedge_3panels.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os

os.makedirs('data_simulation', exist_ok=True)

# ============================================================
# TIME AXIS AND MARKET M(t)
# ============================================================
YEARS = list(range(2025, 2036))
IDX = {y: i for i, y in enumerate(YEARS)}

HOUSEHOLDS = 42_000_000                      # all German households (as in the paper)
M_T = np.full(len(YEARS), HOUSEHOLDS, dtype=float)

# ============================================================
# SMART METER PATHS I(t)
# ============================================================
I_2025 = 2_406_454            # BNetzA corrected end-2025 stock, all smart meters
PACE = 1_500_000              # 765,000 in H1 2026 x 2 (our extrapolation, not a BNetzA figure)
I_CENTRAL = np.array([I_2025 + PACE * (y - 2025) for y in YEARS], dtype=float)

MAND_2025 = 1_095_715                         # mandatory cases with smart meter, end-2025
MAND_BASE = 4_831_178                         # mandatory cases, 30.06.2026
MAND_TARGET = 0.90 * MAND_BASE                # 90% by end-2032 (section 45 MsbG)
MAND_TARGET_YEAR = 2032
NON_MANDATORY = 3_172_579 - 1_259_270         # other smart meters at 30.06.2026

def make_floor_path():
    path = []
    for y in YEARS:
        if y == 2025:
            path.append(I_2025)
            continue
        step = min(y - 2025, MAND_TARGET_YEAR - 2025) / (MAND_TARGET_YEAR - 2025)
        mandatory = MAND_2025 + (MAND_TARGET - MAND_2025) * step
        path.append(mandatory + NON_MANDATORY)
    return np.array(path, dtype=float)

I_FLOOR = make_floor_path()
I_PATHS = {'central': I_CENTRAL, 'floor': I_FLOOR}

# ============================================================
# STARTING STOCK (ACER, whole percent) AND SCENARIOS
# ============================================================
F_2024 = 0.010 * HOUSEHOLDS                   # 1% in 2024
F_2025 = {'low': 0.015 * HOUSEHOLDS,          # 2% rounds from 1.5% to 2.5%
          'central': 0.020 * HOUSEHOLDS,
          'high': 0.025 * HOUSEHOLDS}

P_SCENARIOS = {'low': 0.003, 'central': 0.010, 'high': 0.025}
Q_SCENARIOS = {'low': 0.15, 'central': 0.30, 'high': 0.50}

# ============================================================
# MODEL
# ============================================================
def run_bass(p, q, f0, i_path, m_path=M_T):
    """Year by year Bass model with pool N(t) = min(M(t), I(t))."""
    n_path = np.minimum(m_path, i_path)
    f = np.zeros(len(YEARS))
    f[0] = f0
    for i in range(1, len(YEARS)):
        n = n_path[i]
        prev = min(f[i - 1], n)
        new = (p + q * prev / n) * (n - prev)
        f[i] = min(prev + new, n)
    return f

def calibrate_p(q, f_prev, f_now, n_now):
    """p that reproduces the step from f_prev to f_now in the year-by-year equation."""
    return (f_now - f_prev) / (n_now - f_prev) - q * f_prev / n_now

N_2025 = min(M_T[0], I_2025)

# ============================================================
# CALIBRATION OF p
# ============================================================
print("=== CALIBRATION OF p (reproduces 2024 -> 2025: "
      f"{F_2024/1e6:.2f}M -> {F_2025['central']/1e6:.2f}M, pool 2025 = {N_2025/1e6:.2f}M) ===")
p_cal = {}
for q_label, q in Q_SCENARIOS.items():
    p_cal[q_label] = calibrate_p(q, F_2024, F_2025['central'], N_2025)
    print(f"  q = {q:.2f}: calibrated p = {p_cal[q_label]:.3f}")

q_c = Q_SCENARIOS['central']
p_min = max(0.0, calibrate_p(q_c, 0.015 * HOUSEHOLDS, 0.015 * HOUSEHOLDS, N_2025))
p_max = calibrate_p(q_c, 0.005 * HOUSEHOLDS, 0.025 * HOUSEHOLDS, N_2025)
print(f"  Rounding range at q = {q_c:.2f}: p between {p_min:.2f} and {p_max:.2f} "
      "(1% and 2% are whole percent approximations)")

# ============================================================
# RUN ALL SCENARIOS
# ============================================================
rows = []
for path_label, i_path in I_PATHS.items():
    for start_label, f0 in F_2025.items():
        for q_label, q in Q_SCENARIOS.items():
            p_list = [(lbl, p) for lbl, p in P_SCENARIOS.items()]
            if start_label == 'central':
                p_list.append(('calibrated', p_cal[q_label]))
            for p_label, p in p_list:
                con = run_bass(p, q, f0, i_path)
                if p_label == 'calibrated':
                    unc = np.full(len(YEARS), np.nan)
                else:
                    unc = run_bass(p, q, f0, np.full(len(YEARS), 1e12))   # N = M: no smart meter limit
                n_path = np.minimum(M_T, i_path)
                for i, year in enumerate(YEARS):
                    rows.append({
                        'path': path_label, 'start': start_label,
                        'q_scenario': q_label, 'p_scenario': p_label,
                        'p': p, 'q': q, 'year': year,
                        'M_t': M_T[i], 'I_t': i_path[i], 'N_t': n_path[i],
                        'adoption': con[i],
                        'share_of_pool': con[i] / n_path[i],
                        'adoption_unconstrained': unc[i],
                    })

df = pd.DataFrame(rows)
df.to_csv('data_simulation/bass_adoption.csv', index=False)
print(f"\nSaved: data_simulation/bass_adoption.csv ({len(df)} rows)")

def get(path, start, q_label, p_label):
    s = df[(df['path'] == path) & (df['start'] == start) &
           (df['q_scenario'] == q_label) & (df['p_scenario'] == p_label)]
    return s.sort_values('year')

# ============================================================
# PRINT: I(t) PATHS
# ============================================================
print("\n=== SMART METER PATHS I(t), millions ===")
print(f"{'Year':<8}{'central':>10}{'floor':>10}")
for i, y in enumerate(YEARS):
    print(f"{y:<8}{I_CENTRAL[i]/1e6:>10.2f}{I_FLOOR[i]/1e6:>10.2f}")

# ============================================================
# PRINT: ADOPTION TABLE (Table 9), central path, start 2%
# ============================================================
def print_table(path, start, title):
    print(f"\n=== {title} ===")
    print(f"{'q':<10}{'p':<12}{'2030':>14}{'2032':>14}{'2035':>14}")
    print("-" * 64)
    for q_label in Q_SCENARIOS:
        for p_label in ['low', 'central', 'high', 'calibrated']:
            if start != 'central' and p_label == 'calibrated':
                continue
            s = get(path, start, q_label, p_label).set_index('year')
            cells = "".join(f"{s.loc[y, 'adoption']/1e6:>7.2f}M ({s.loc[y, 'share_of_pool']*100:>3.0f}%)"
                            for y in (2030, 2032, 2035))
            print(f"{q_label:<10}{p_label:<12}{cells}")
        print()

print_table('central', 'central', "ADOPTION, millions (share of smart meter pool): central path, start 0.84M (Table 9)")

# ============================================================
# PRINT: SENSITIVITY (central q, central p)
# ============================================================
print("\n=== SENSITIVITY, 2035 adoption in millions (q = 0.30) ===")
print(f"{'path':<10}{'start':<10}{'p low':>10}{'p central':>11}{'p high':>10}{'calibrated':>12}")
for path in ['central', 'floor']:
    for start in ['low', 'central', 'high']:
        vals = []
        for p_label in ['low', 'central', 'high', 'calibrated']:
            if start != 'central' and p_label == 'calibrated':
                vals.append(f"{'':>12}")
                continue
            a = get(path, start, 'central', p_label).set_index('year').loc[2035, 'adoption'] / 1e6
            w = 12 if p_label == 'calibrated' else (11 if p_label == 'central' else 10)
            vals.append(f"{a:>{w}.2f}")
        print(f"{path:<10}{start:<10}" + "".join(vals))

# ============================================================
# PRINT: INFRASTRUCTURE WEDGE (q = 0.30, literature p)
# ============================================================
print("\n=== INFRASTRUCTURE WEDGE, central path, q = 0.30, millions: limited by smart meters vs unlimited (N = M) ===")
print(f"{'p':<10}{'2030 lim':>10}{'2030 unl':>10}{'2035 lim':>10}{'2035 unl':>10}{'wedge 2035':>12}")
for p_label in ['low', 'central', 'high']:
    s = get('central', 'central', 'central', p_label).set_index('year')
    lim30, unl30 = s.loc[2030, 'adoption'] / 1e6, s.loc[2030, 'adoption_unconstrained'] / 1e6
    lim35, unl35 = s.loc[2035, 'adoption'] / 1e6, s.loc[2035, 'adoption_unconstrained'] / 1e6
    print(f"{p_label:<10}{lim30:>10.2f}{unl30:>10.2f}{lim35:>10.2f}{unl35:>10.2f}{unl35 - lim35:>12.2f}")

# ============================================================
# FIGURE 7: adoption, 3 panels (one per q), central path
# ============================================================
colors = {'low': '#888780', 'central': '#1D9E75', 'high': '#D85A30', 'calibrated': '#7B3FA0'}
labels = {'low': 'Low p (0.003)', 'central': 'Central p (0.010)', 'high': 'High p (0.025)',
          'calibrated': 'Calibrated p'}

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
for k, (q_label, q) in enumerate(Q_SCENARIOS.items()):
    ax = axes[k]
    ax.plot(YEARS, I_CENTRAL / 1e6, color='#378ADD', linestyle='--', linewidth=1.5,
            label='I(t) central: smart meters', alpha=0.8)
    for p_label in ['low', 'central', 'high', 'calibrated']:
        s = get('central', 'central', q_label, p_label)
        ax.plot(s['year'], s['adoption'] / 1e6, color=colors[p_label], linewidth=2, label=labels[p_label])
    ax.set_title(f"Imitation q = {q:.2f}  (calibrated p = {p_cal[q_label]:.2f})", fontsize=11, fontweight='bold')
    ax.set_xlabel('Year', fontsize=10)
    ax.set_xlim(2025, 2035)
    ax.set_ylim(0, 18)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.0f}M'))
    ax.grid(True, alpha=0.2)
    if k == 0:
        ax.set_ylabel('Households on a dynamic tariff (millions)', fontsize=10)
        ax.legend(fontsize=8, loc='upper left')
fig.suptitle('Dynamic tariff adoption, 2025 to 2035: year by year Bass model, start 0.84M (2%)\n'
             'Pool = smart meter households (blue), market M(t) = all households (42M, off scale)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('data_simulation/plot_adoption_3panels.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: data_simulation/plot_adoption_3panels.png")

# ============================================================
# FIGURE 8: infrastructure wedge, 3 panels, literature p only
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
for k, (q_label, q) in enumerate(Q_SCENARIOS.items()):
    ax = axes[k]
    for p_label in ['low', 'central', 'high']:
        s = get('central', 'central', q_label, p_label)
        ax.plot(s['year'], s['adoption'] / 1e6, color=colors[p_label], linewidth=2, label=labels[p_label])
        ax.plot(s['year'], s['adoption_unconstrained'] / 1e6, color=colors[p_label],
                linewidth=1, linestyle='--', alpha=0.5)
        ax.fill_between(s['year'], s['adoption'] / 1e6, s['adoption_unconstrained'] / 1e6,
                        color=colors[p_label], alpha=0.10)
    ax.set_title(f"Imitation q = {q:.2f}", fontsize=11, fontweight='bold')
    ax.set_xlabel('Year', fontsize=10)
    ax.set_xlim(2025, 2035)
    ax.set_ylim(0, 45)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.0f}M'))
    ax.grid(True, alpha=0.2)
    if k == 0:
        ax.set_ylabel('Households on a dynamic tariff (millions)', fontsize=10)
        ax.legend(fontsize=8, loc='upper left')
fig.suptitle('Infrastructure wedge: limited by smart meters (solid) vs no smart meter limit (dashed)\n'
             'Shaded area = adoption foregone because of the smart meter rollout (central path)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('data_simulation/plot_wedge_3panels.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: data_simulation/plot_wedge_3panels.png")

print("\nDone.")