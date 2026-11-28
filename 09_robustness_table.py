"""
Robustness table — 2025 savings S* (EUR per year) under alternative assumptions.
Reads saved model results only; the model itself is not rerun here.

Inputs
  data_simulation/breakeven.csv                          main run (EV charge in 1 hour, T4 rescaled)
  data_simulation/robustness/ev3h_breakeven.csv          rerun with EV_CHARGE_HOURS = 3 in 05_simulation.py (then 05 and 06)
  data_simulation/robustness/t4_berlin_breakeven.csv     rerun with T4_RESCALE = False in 04_simulation_inputs.py (then 04, 05, 06)

Rows
  Main case                  savings against T1 (BDEW average flat price)
  Against T1b                savings against the BNetzA modelled new customer price (column s_star_t1b)
  Flat price, household size flat bill lowered by the gap in Eurostat's 'energy and supply' price between
                             band DD (5,000 to 15,000 kWh) and band DC (2,500 to 5,000 kWh), incl. VAT, x kWh.
                             Households B, C, D only. Eurostat nrg_pc_204_c, accessed 28 Nov 2026.
  EV 3 hours                 EV charge spread over the 3 cheapest hours
  Octopus, aWATTar           other providers
  2024                       2024 prices
  Berlin schedule            T4 with Stromnetz Berlin Module 3 rates as published (unscaled)
  Combined                   T1b + household size (+ EV 3 hours where automated)

Output
  data_simulation/table_robustness_2025.csv
"""

import pandas as pd

ANNUAL_KWH = {'A': 3500, 'B': 7500, 'C': 6000, 'D': 10000}
ARCH = ['A', 'B', 'C', 'D']

# Eurostat nrg_pc_204_c, Germany, 'energy and supply', EUR per kWh excluding VAT
ES_DC = {2024: 0.1654, 2025: 0.1481}   # band DC, 2,500 to 4,999 kWh
ES_DD = {2024: 0.1640, 2025: 0.1430}   # band DD, 5,000 to 14,999 kWh
VAT = 1.19
GAP_CT = {y: (ES_DC[y] - ES_DD[y]) * 100 * VAT for y in ES_DC}   # ct/kWh incl. VAT

main = pd.read_csv('data_simulation/breakeven.csv')
ev3h = pd.read_csv('data_simulation/robustness/ev3h_breakeven.csv')
berlin = pd.read_csv('data_simulation/robustness/t4_berlin_breakeven.csv')

def get(df, tariff, scenario, year=2025, col='s_star'):
    x = df[(df['tariff'] == tariff) & (df['scenario'] == scenario) & (df['year'] == year)]
    return x.set_index('archetype')[col]

def size_adj(year):
    """Euro per year to subtract from savings of A..D (zero for A)."""
    return {a: (0.0 if a == 'A' else GAP_CT[year] / 100 * ANNUAL_KWH[a]) for a in ARCH}

def row(label, series, minus=None):
    vals = {}
    for a in ARCH:
        if a not in series.index:
            vals[a] = None
            continue
        v = series[a]
        if minus:
            v = v - minus[a]
        vals[a] = round(float(v))
    return {'Row': label, **vals}

adj25 = size_adj(2025)
rows = []

def panel(title, tariff, scenario, with_providers, with_berlin, with_2024):
    t = tariff
    rows.append({'Row': f'--- {title} ---', 'A': '', 'B': '', 'C': '', 'D': ''})
    base = get(main, t, scenario)
    base_t1b = get(main, t, scenario, col='s_star_t1b')
    rows.append(row('Main case (against T1)', base))
    rows.append(row('Against T1b', base_t1b))
    rows.append(row('Flat price adjusted for household size', base, adj25))
    if scenario == 'automated':
        rows.append(row('EV charged over 3 hours', get(ev3h, t, scenario)))
    if with_providers:
        rows.append(row('Octopus instead of Tibber', get(main, 'T3_OCT', scenario)))
        rows.append(row('aWATTar instead of Tibber', get(main, 'T3_AWA', scenario)))
    if with_2024:
        rows.append(row('2024 prices', get(main, t, scenario, year=2024)))
    if with_berlin:
        rows.append(row('Berlin schedule as published (unscaled)', get(berlin, t, scenario)))
    if scenario == 'automated':
        comb = get(ev3h, t, scenario, col='s_star_t1b')
        rows.append(row('Combined: T1b + household size + EV 3 hours', comb, adj25))
    else:
        rows.append(row('Combined: T1b + household size', base_t1b, adj25))

panel('T3 (Tibber), with automation', 'T3_TIB', 'automated', True, False, True)
panel('T3 (Tibber), without shifting', 'T3_TIB', 'passive', False, False, False)
panel('T4, with automation', 'T4', 'automated', False, True, False)

table = pd.DataFrame(rows)
table.to_csv('data_simulation/table_robustness_2025.csv', index=False)

print("=== ROBUSTNESS TABLE: 2025 savings S*, EUR per year ===")
print(f"Household size adjustment (ct/kWh incl. VAT): 2025 = {GAP_CT[2025]:.3f}; "
      f"EUR per year B, C, D = {adj25['B']:.0f}, {adj25['C']:.0f}, {adj25['D']:.0f}\n")
print(table.to_string(index=False))
print("\nSaved: data_simulation/table_robustness_2025.csv")
