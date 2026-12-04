#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 2026

Per-station delta table, Vs30 of every station, and the fit-metric tables for the supplement.

Residual:  delta = ln(obs) - ln(syn)              > 0 : the simulation underpredicts the observation
Metrics (each model 'm' = SRV 1D, SRV SM, EugSpe 1D, EugSpe SM against the USGS CVM 'c'):
    Delta|delta| = |delta_m| - |delta_c|           < 0 : the model is closer to the observation than the CVM
    Delta delta  =  delta_m  -  delta_c            < 0 : the model predicts stronger shaking than the CVM
    quad         : UL / UR / LL / LR from the signs of (Delta|delta|, Delta delta); LR = x >= 0 and y < 0 = stronger but farther

Were Delta delta and Delta|delta| saved? No: Figures 5-7 (and the Supplement_F5/F6/F7 scripts) compute them on the fly from the
flatfiles '<model>_res_ff.csv', so this script writes them out for every event, model, intensity measure and station.

Outputs in <out_dir> (all csv, plus one workbook with every table as a sheet):
    delta_ff.csv                 long table, one row per event x model x intensity measure x station:
                                 delta_model, delta_cvm, abs_delta_diff (Delta|delta|), delta_diff (Delta delta), quad, vs30, vs30_class
    station_vs30.csv             one row per station: lon, lat, Vs30 (nearest grid point), class, in/out valley, key-station flag
    fit_metrics.csv              per event x model x intensity measure (valley stations): N, median/mean/std of delta, amplitude
                                 ratio exp(median delta), fraction of stations within a factor of 2 (|delta| < ln 2), median
                                 Delta delta, median Delta|delta|, fraction of stations where the model is closer than the CVM
                                 (CVM rows: the same delta statistics of the CVM itself)
    vs30_split_stats.csv         the same statistics, split into Vs30 < vs30_split and >= vs30_split (+ Mann-Whitney p of delta)
    key_station_deltas.csv       delta of the model and the CVM at the key stations, for the intensity measures quoted in the text
    Supplement_FitMetrics.xlsx   all of the above

Inputs: <resrat_dir>/<event>/<model>_res_ff.csv (columns st_name, st_lon, st_lat, location, <im>_<model>_res, <im>_steph_res)
        and the Vs30 grid (columns lon, lat, Vs30; the file used for the OpenQuake maps, vs30_dom.xygt; use the same grid as Figure 2f).
Needs: pandas, numpy, scipy, openpyxl. Run the whole script (python Supplement_DeltaTables.py).
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
resrat_dir = f'{main_dir}/revisions/residual_ratio_analysis'        # <resrat_dir>/<event>/<model>_res_ff.csv
vs30_file = f'{main_dir}/vs30/vs30_dom.xygt'                        # lon lat vs30 (whitespace separated, as read in baf_openquake.py)
out_dir = f'{main_dir}/revisions/delta_tables'
xlsx_name = 'Supplement_FitMetrics.xlsx'

## ------------------------------------------------------------ what to use
events = [('salem', 'Salem'), ('scottsmills', 'Scotts Mills'), ('springfield', 'Springfield')]
models = ['srv_1d', 'srv_sm', 'eugspe_1d', 'eugspe_sm']           # compared against the CVM ('steph' columns in the same flatfile)
model_labels = {'srv_1d': 'SRV 1D', 'srv_sm': 'SRV SM', 'eugspe_1d': 'EugSpe 1D', 'eugspe_sm': 'EugSpe SM', 'steph': 'USGS CVM'}
cvm = 'steph'
ims = 'auto'                         # 'auto' = every intensity measure of the flatfile (FAS by frequency, then PGV), or a list ['pgv', 'f3_fas']
group_col = 'location'               # column with the valley / mountain flag
group_valley = 'in_valley'
stats_group = 'in_valley'            # stations used in the statistics tables ('in_valley', 'out_valley', or None for all)
factor_within = 2.0                  # a station fits 'within a factor of' this: |delta| < ln(factor_within)

## ------------------------------------------------------------ Vs30
vs30_split = 600.0                   # m/s, the minimum Vs of the models: classes Vs30 < vs30_split and >= vs30_split
vs30_max_dist_km = 3.0               # warn if the nearest Vs30 grid point is farther than this from the station
key_stations = ['MONO', 'ALVY', 'WLOO', 'SAIL', 'COBRA', 'EYES', 'NOMA']      # the stations discussed in the text (Figures 10-12)
key_ims = ['pgv', 'f3_fas', 'f5_fas', 'f6_fas', 'f7_fas']          # intensity measures in key_station_deltas.csv (the values quoted in the text)
key_model = 'srv_1d'                 # the model whose delta is quoted in the text
min_n_test = 3                       # Mann-Whitney test only if both Vs30 classes have at least this many stations


# %%
##### READ THE FLATFILES AND BUILD THE DELTA TABLE

Path(out_dir).mkdir(parents=True, exist_ok=True)

rows = []
for i_folder, i_title in events:
    for i_model in models:
        i_df = pd.read_csv(f'{resrat_dir}/{i_folder}/{i_model}_res_ff.csv')
        if ims == 'auto':
            i_ims = [c[:-len(f'_{i_model}_res')] for c in i_df.columns if c.endswith(f'_{i_model}_res')]
            i_ims = [i for i in i_ims if f'{i}_{cvm}_res' in i_df.columns]
            i_fas = sorted([i for i in i_ims if re.match(r'f\d+_fas$', i)], key=lambda i: int(re.match(r'f(\d+)_', i).group(1)))
            i_ims = i_fas + [i for i in i_ims if i not in i_fas]
        else:
            i_ims = ims
        for j_im in i_ims:
            j_d = pd.DataFrame({'event': i_title, 'model': i_model, 'im': j_im, 'st_name': i_df['st_name'], 'st_lon': i_df['st_lon'],
                                'st_lat': i_df['st_lat'], 'location': i_df[group_col],
                                'delta_model': i_df[f'{j_im}_{i_model}_res'], 'delta_cvm': i_df[f'{j_im}_{cvm}_res']})
            rows.append(j_d)
ff = pd.concat(rows, ignore_index=True).dropna(subset=['delta_model', 'delta_cvm'])
ff['abs_delta_diff'] = ff['delta_model'].abs() - ff['delta_cvm'].abs()          # Delta|delta|  < 0 : model closer to 0
ff['delta_diff'] = ff['delta_model'] - ff['delta_cvm']                          # Delta delta   < 0 : model stronger
ff['quad'] = np.where(ff['delta_diff'] >= 0, 'U', 'L') + np.where(ff['abs_delta_diff'] >= 0, 'R', 'L')   # first letter y, second x
print(f'{len(ff)} rows, {ff["st_name"].nunique()} stations, intensity measures: {list(pd.unique(ff["im"]))}')


# %%
##### Vs30 OF EVERY STATION (nearest grid point)

grid = np.genfromtxt(vs30_file)
st = ff.drop_duplicates('st_name')[['st_name', 'st_lon', 'st_lat', 'location']].reset_index(drop=True)
lat0 = np.deg2rad(st['st_lat'].mean())
tree = cKDTree(np.c_[grid[:, 0] * np.cos(lat0) * 111.19, grid[:, 1] * 111.19])        # local km
i_dist, i_idx = tree.query(np.c_[st['st_lon'].values * np.cos(lat0) * 111.19, st['st_lat'].values * 111.19])
st['vs30'] = grid[i_idx, 2]
st['dist_to_grid_km'] = i_dist
st['vs30_class'] = np.where(st['vs30'] < vs30_split, f'<{vs30_split:g}', f'>={vs30_split:g}')
st['key_station'] = st['st_name'].isin(key_stations)
if (st['dist_to_grid_km'] > vs30_max_dist_km).any():
    print('WARNING: stations farther than', vs30_max_dist_km, 'km from the Vs30 grid:', list(st.loc[st['dist_to_grid_km'] > vs30_max_dist_km, 'st_name']))
st.to_csv(f'{out_dir}/station_vs30.csv', index=False)

ff = ff.merge(st[['st_name', 'vs30', 'vs30_class']], on='st_name', how='left')
ff.to_csv(f'{out_dir}/delta_ff.csv', index=False)

print('\nVs30 at the key stations (m/s):')
print(st[st['key_station']][['st_name', 'st_lon', 'st_lat', 'vs30', 'vs30_class', 'location']].to_string(index=False))
i_v = st[st['location'] == group_valley]
print(f'\nvalley stations: {len(i_v)}, Vs30 < {vs30_split:g}: {int((i_v["vs30"] < vs30_split).sum())}, >= {vs30_split:g}: {int((i_v["vs30"] >= vs30_split).sum())}')


# %%
##### FIT METRICS (per event x model x intensity measure) AND THE Vs30 SPLIT

ff_s = ff if stats_group is None else ff[ff['location'] == stats_group]
ln_f = np.log(factor_within)

def_cols = ['N', 'median_delta', 'amp_ratio_median', 'mean_delta', 'std_delta', 'frac_within_factor',
            'median_delta_diff', 'median_abs_delta_diff', 'frac_model_closer']

fit_rows = []
split_rows = []
for i_ev in [e[1] for e in events]:
    for i_im in pd.unique(ff_s['im']):
        ## the CVM itself (identical in every model's file: use the first model)
        i_c = ff_s[(ff_s['event'] == i_ev) & (ff_s['im'] == i_im) & (ff_s['model'] == models[0])]
        for j_label, j_sub in [('all', None)] + [(c, c) for c in sorted(ff_s['vs30_class'].dropna().unique())]:
            j_c = i_c if j_sub is None else i_c[i_c['vs30_class'] == j_sub]
            if len(j_c) == 0:
                continue
            j_dc = j_c['delta_cvm'].values
            j_row = {'event': i_ev, 'model': cvm, 'model_label': model_labels[cvm], 'im': i_im, 'vs30_class': j_label, 'N': len(j_dc),
                     'median_delta': np.median(j_dc), 'amp_ratio_median': np.exp(np.median(j_dc)), 'mean_delta': j_dc.mean(),
                     'std_delta': j_dc.std(ddof=1) if len(j_dc) > 1 else np.nan, 'frac_within_factor': np.mean(np.abs(j_dc) < ln_f),
                     'median_delta_diff': np.nan, 'median_abs_delta_diff': np.nan, 'frac_model_closer': np.nan}
            (fit_rows if j_label == 'all' else split_rows).append(j_row)
        for j_mod in models:
            j_m = ff_s[(ff_s['event'] == i_ev) & (ff_s['im'] == i_im) & (ff_s['model'] == j_mod)]
            for k_label, k_sub in [('all', None)] + [(c, c) for c in sorted(ff_s['vs30_class'].dropna().unique())]:
                k_d = j_m if k_sub is None else j_m[j_m['vs30_class'] == k_sub]
                if len(k_d) == 0:
                    continue
                k_dm = k_d['delta_model'].values
                k_row = {'event': i_ev, 'model': j_mod, 'model_label': model_labels[j_mod], 'im': i_im, 'vs30_class': k_label, 'N': len(k_dm),
                         'median_delta': np.median(k_dm), 'amp_ratio_median': np.exp(np.median(k_dm)), 'mean_delta': k_dm.mean(),
                         'std_delta': k_dm.std(ddof=1) if len(k_dm) > 1 else np.nan, 'frac_within_factor': np.mean(np.abs(k_dm) < ln_f),
                         'median_delta_diff': np.median(k_d['delta_diff']), 'median_abs_delta_diff': np.median(k_d['abs_delta_diff']),
                         'frac_model_closer': np.mean(k_d['abs_delta_diff'] < 0)}
                (fit_rows if k_label == 'all' else split_rows).append(k_row)

fit = pd.DataFrame(fit_rows).drop(columns='vs30_class')
split = pd.DataFrame(split_rows)

## Mann-Whitney p value (delta, low vs high Vs30) for every event x model x intensity measure, added to the split table
p_rows = []
for i_ev in pd.unique(ff_s['event']):
    for i_mod in models:
        for i_im in pd.unique(ff_s['im']):
            i_m = ff_s[(ff_s['event'] == i_ev) & (ff_s['im'] == i_im) & (ff_s['model'] == i_mod)]
            i_lo = i_m.loc[i_m['vs30'] < vs30_split, 'delta_model'].values
            i_hi = i_m.loc[i_m['vs30'] >= vs30_split, 'delta_model'].values
            i_p = mannwhitneyu(i_lo, i_hi).pvalue if (len(i_lo) >= min_n_test and len(i_hi) >= min_n_test) else np.nan
            p_rows.append({'event': i_ev, 'model': i_mod, 'im': i_im, 'mannwhitney_p_delta_low_vs_high': i_p})
split = split.merge(pd.DataFrame(p_rows), on=['event', 'model', 'im'], how='left')

order_im = list(pd.unique(ff['im']))
for i_t in (fit, split):
    i_t['im'] = pd.Categorical(i_t['im'], categories=order_im, ordered=True)
fit = fit.sort_values(['event', 'im', 'model']).reset_index(drop=True)
split = split.sort_values(['event', 'im', 'model', 'vs30_class']).reset_index(drop=True)
fit.to_csv(f'{out_dir}/fit_metrics.csv', index=False)
split.to_csv(f'{out_dir}/vs30_split_stats.csv', index=False)

## quick look: PGV, SRV 1D vs CVM, low vs high Vs30
i_show = split[(split['im'] == 'pgv') & (split['model'].isin([key_model, cvm]))]
print('\nPGV, valley stations, by Vs30 class:')
print(i_show[['event', 'model_label', 'vs30_class', 'N', 'median_delta', 'amp_ratio_median', 'median_delta_diff', 'frac_model_closer']].round(2).to_string(index=False))


# %%
##### KEY STATION TABLE (the numbers quoted in the text, Figures 10-12)

k_rows = []
for i_st in key_stations:
    for i_ev in [e[1] for e in events]:
        i_d = ff[(ff['st_name'] == i_st) & (ff['event'] == i_ev) & (ff['model'] == key_model)]
        if len(i_d) == 0:
            continue
        i_r = {'station': i_st, 'event': i_ev, 'vs30': float(i_d['vs30'].iloc[0]), 'vs30_class': i_d['vs30_class'].iloc[0],
               'location': i_d['location'].iloc[0]}
        for j_im in key_ims:
            j_d = i_d[i_d['im'] == j_im]
            if len(j_d):
                i_r[f'{j_im}_delta_{key_model}'] = float(j_d['delta_model'].iloc[0])
                i_r[f'{j_im}_delta_cvm'] = float(j_d['delta_cvm'].iloc[0])
                i_r[f'{j_im}_quad'] = j_d['quad'].iloc[0]
        k_rows.append(i_r)
key_tab = pd.DataFrame(k_rows)
key_tab.to_csv(f'{out_dir}/key_station_deltas.csv', index=False)
print('\nkey stations:')
print(key_tab.round(2).to_string(index=False))


# %%
##### WORKBOOK

with pd.ExcelWriter(f'{out_dir}/{xlsx_name}') as writer:
    fit.to_excel(writer, sheet_name='fit_metrics', index=False)
    split.to_excel(writer, sheet_name='vs30_split_stats', index=False)
    key_tab.to_excel(writer, sheet_name='key_station_deltas', index=False)
    st.to_excel(writer, sheet_name='station_vs30', index=False)
    pd.DataFrame({'column': ['delta', 'amp_ratio_median', 'median_delta_diff', 'median_abs_delta_diff', 'frac_model_closer', 'frac_within_factor',
                             'quad'],
                  'meaning': ['ln(obs) - ln(syn); > 0 underprediction', 'exp(median delta) = observed / simulated, median over stations',
                              'median of delta_model - delta_cvm; < 0 : model stronger than the CVM',
                              'median of |delta_model| - |delta_cvm|; < 0 : model closer to the observation',
                              'fraction of stations with |delta_model| < |delta_cvm|', f'fraction of stations with |delta| < ln({factor_within:g})',
                              'U/L = delta_diff >= 0 / < 0, R/L = abs_delta_diff >= 0 / < 0; LR = stronger but farther']}).to_excel(
        writer, sheet_name='readme', index=False)
print(f'\nsaved the tables and {xlsx_name} in {out_dir}')
