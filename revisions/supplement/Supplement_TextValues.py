#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 2026

The numbers to put in the manuscript text instead of 'good / better / best fit', from the tables of Supplement_DeltaTables.py:
    fit_metrics.csv          group level: event x model x intensity measure (valley stations)           (required)
    delta_ff.csv             station level, with quadrants and Vs30 (for the quadrant fractions)         (optional)
    key_station_deltas.csv   the stations of Figures 10-12 (station sentences)                            (optional)
    station_vs30.csv         Vs30 of every station (check of the Vs30 values quoted in the Discussion)    (optional)
Writes <out_dir>/text_values.csv: one row per place in the manuscript (line numbers of v4_..._2026_10_19 with all changes accepted, from
the LibreOffice PDF render; check one or two against Word and edit the `lines` dictionary if they are shifted), the quantity that replaces
the subjective wording, and an editable sentence. delta = ln(obs) - ln(syn): exp(delta) = obs / syn, delta > 0 = underprediction.
Needs: pandas, numpy, scipy. Run the whole script (python Supplement_TextValues.py).
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# %%
##### PARAMETERS

main_dir = '/Users/vjs/willamettevalley/wv_project'
tab_dir = f'{main_dir}/revisions/delta_tables'
out_dir = tab_dir
model = 'srv_1d'                 # the preferred model
cvm = 'steph'
all_models = ['eugspe_1d', 'eugspe_sm', 'srv_1d', 'srv_sm']
events = ['Salem', 'Scotts Mills', 'Springfield']
fas_ims = ['f2_fas', 'f3_fas', 'f4_fas', 'f5_fas', 'f6_fas', 'f7_fas', 'f8_fas', 'f9_fas']
hz = {i: int(i[1]) * 0.1 for i in fas_ims}
show_ims = ['pgv', 'f3_fas', 'f5_fas', 'f7_fas', 'f9_fas']          # intensity measures written out in the sentences
n_text = {'Salem': 66, 'Scotts Mills': 18, 'Springfield': None}      # valley stations quoted in the text (l.351, l.356), checked against the tables

## line numbers in the manuscript (v4 2026_10_19, changes accepted)
lines = {'salem_better': 'Results l.353-355', 'freq_trend': 'Results l.355-357 and l.390-391', 'regional': 'Results l.387-396',
         'reduced_median': 'Results l.415-418', 'lower_left': 'Results l.426-429', 'lower_right': 'Results l.441-446',
         'overall': 'Results l.611-614', 'disc_improves': 'Discussion l.622-623', 'vs30_disc': 'Discussion l.672-674'}
station_lines = {'MONO': 'Results l.543-551 and Discussion l.648-650', 'ALVY': 'Results l.555-562', 'WLOO': 'Results l.571-581',
                 'SAIL': 'Results l.582-586', 'COBRA': 'Results l.600-603', 'EYES': 'Results l.603-606', 'NOMA': 'Results l.607-609'}
vs30_text = {'COBRA': 300, 'MONO': 300, 'SAIL': 300, 'NOMA': 300, 'ALVY': 387, 'EYES': 350, 'WLOO': 422}      # as quoted in the Discussion


# %%
##### READ

ff = pd.read_csv(f'{tab_dir}/fit_metrics.csv')
g = ff.set_index(['event', 'model', 'im'])
rows = []

def fac(x):
    return f'{np.exp(x):.1f}x'


# %%
##### GROUP LEVEL: model vs CVM (l.353-355, 415-418, 611-614, 622-623)

for i_ev in events:
    i_n = int(g.loc[(i_ev, model, 'pgv'), 'N'])
    if n_text.get(i_ev) is not None and n_text[i_ev] != i_n:
        rows.append(dict(where='Results l.351 / l.356', event=i_ev, im='-', N=i_n,
                         sentence=f'CHECK: the text says {n_text[i_ev]} valley stations for {i_ev}, the table has {i_n}'))
    i_d = pd.DataFrame({im: {'srv': g.loc[(i_ev, model, im), 'median_delta'], 'cvm': g.loc[(i_ev, cvm, im), 'median_delta'],
                             'closer': g.loc[(i_ev, model, im), 'frac_model_closer'],
                             'mdd': g.loc[(i_ev, model, im), 'median_delta_diff'], 'mad': g.loc[(i_ev, model, im), 'median_abs_delta_diff'],
                             'w_srv': g.loc[(i_ev, model, im), 'frac_within_factor'], 'w_cvm': g.loc[(i_ev, cvm, im), 'frac_within_factor']}
                        for im in fas_ims + ['pgv']}).T
    i_d['reduction'] = i_d['cvm'] - i_d['srv']                       # ln units of median bias removed by the basin model
    i_f = i_d.loc[fas_ims]
    for j_im in show_ims:
        j = i_d.loc[j_im]
        rows.append(dict(where=f'{lines["overall"]}; {lines["disc_improves"]}', event=i_ev, im=j_im, N=i_n,
                         sentence=(f'{i_ev}, {j_im}: median residual {j.srv:.2f} (obs/syn {fac(j.srv)}) for SRV 1D vs {j.cvm:.2f} ({fac(j.cvm)}) for the USGS CVM, '
                                   f'a median ln-bias {j.cvm / j.srv:.1f}x smaller (the bias factor obs/syn is {np.exp(j.reduction):.2f}x smaller); SRV 1D closer to the '
                                   f'observation at {100 * j.closer:.0f}% of the {i_n} valley stations; {100 * j.w_srv:.0f}% (SRV 1D) vs {100 * j.w_cvm:.0f}% (CVM) of '
                                   f'stations within a factor of 2')))
    rows.append(dict(where=lines['salem_better'], event=i_ev, im='all FAS bins', N=i_n,
                     sentence=(f'{i_ev}: the median residual of SRV 1D is lower than the CVM by {i_f["reduction"].mean():.2f} ln units on average over the FAS bins '
                               f'(range {i_f["reduction"].min():.2f} to {i_f["reduction"].max():.2f}), PGV {i_d.loc["pgv", "reduction"]:.2f}; '
                               f'SRV 1D closer than the CVM in {int((i_d["closer"] > 0.5).sum())} of {len(i_d)} intensity measures')))
    rows.append(dict(where=lines['reduced_median'], event=i_ev, im='all', N=i_n,
                     sentence=(f'{i_ev}: median over stations of the differences delta_SRV - delta_CVM (stronger shaking if negative) is {i_d["mdd"].min():.2f} to '
                               f'{i_d["mdd"].max():.2f} ln units, and of |delta_SRV| - |delta_CVM| (closer if negative) {i_d["mad"].min():.2f} to {i_d["mad"].max():.2f}; '
                               f'both negative in {int(((i_d["mdd"] < 0) & (i_d["mad"] < 0)).sum())} of {len(i_d)} intensity measures')))
    i_sp = pd.Series({im: max(g.loc[(i_ev, m, im), 'median_delta'] for m in all_models) - min(g.loc[(i_ev, m, im), 'median_delta'] for m in all_models)
                      for im in fas_ims + ['pgv']})
    rows.append(dict(where=lines['salem_better'], event=i_ev, im='all', N=i_n,
                     sentence=f'{i_ev}: the median residuals of the four basin models differ by at most {i_sp.max():.2f} ln units ({i_sp.mean():.2f} on average)'))
    i_rho, i_p = spearmanr([hz[i] for i in fas_ims], i_f['srv'].values)
    rows.append(dict(where=lines['freq_trend'], event=i_ev, im='f2-f9', N=i_n,
                     sentence=(f'{i_ev}: SRV 1D median residual {i_f.loc["f2_fas", "srv"]:.2f} at {hz["f2_fas"]:.1f} Hz, {i_f.loc["f5_fas", "srv"]:.2f} at {hz["f5_fas"]:.1f} Hz, '
                               f'{i_f.loc["f9_fas", "srv"]:.2f} at {hz["f9_fas"]:.1f} Hz (Spearman rho = {i_rho:.2f}, p = {i_p:.2f}; positive = residual grows with frequency)')))
    i_m = np.mean([g.loc[(i_ev, model, im), 'median_delta'] for im in fas_ims + ['pgv']])
    i_c = np.mean([g.loc[(i_ev, cvm, im), 'median_delta'] for im in fas_ims + ['pgv']])
    rows.append(dict(where=lines['regional'], event=i_ev, im='mean over all IMs', N=i_n,
                     sentence=f'{i_ev}: mean over intensity measures of the median residual {i_m:.2f} (SRV 1D, {fac(i_m)}) vs {i_c:.2f} (CVM, {fac(i_c)})'))


# %%
##### QUADRANTS (l.426-429, 441-446): needs delta_ff.csv

if os.path.exists(f'{tab_dir}/delta_ff.csv'):
    dd = pd.read_csv(f'{tab_dir}/delta_ff.csv')
    dd = dd[(dd['model'] == model) & (dd['location'] == 'in_valley')]
    names = {'LL': 'lower left (closer, stronger)', 'UL': 'upper left (closer, weaker)', 'LR': 'lower right (farther, stronger)', 'UR': 'upper right (farther, weaker)'}
    for i_ev in events:
        for j_im in show_ims:
            j = dd[(dd['event'] == i_ev) & (dd['im'] == j_im)]
            j_q = j['quad'].value_counts()
            rows.append(dict(where=f'{lines["lower_left"]}; {lines["lower_right"]}', event=i_ev, im=j_im, N=len(j),
                             sentence=f'{i_ev}, {j_im}: ' + ', '.join(f'{names[q]} {100 * j_q.get(q, 0) / len(j):.0f}% ({j_q.get(q, 0)})' for q in ['LL', 'LR', 'UL', 'UR'])))
else:
    print('delta_ff.csv not found: quadrant sentences skipped')


# %%
##### STATION LEVEL: needs key_station_deltas.csv; Vs30 check: needs station_vs30.csv

if os.path.exists(f'{tab_dir}/key_station_deltas.csv'):
    kk = pd.read_csv(f'{tab_dir}/key_station_deltas.csv')
    for _, i_r in kk.iterrows():
        for j_c in [c for c in kk.columns if c.endswith(f'_delta_{model}')]:
            j_im = j_c.replace(f'_delta_{model}', '')
            j_s, j_v = i_r[j_c], i_r.get(f'{j_im}_delta_cvm', np.nan)
            if pd.notna(j_s):
                rows.append(dict(where=station_lines.get(i_r['station'], 'Results'), event=i_r['event'], im=j_im, N=1,
                                 sentence=(f'{i_r["station"]} ({i_r["event"]}, Vs30 {i_r["vs30"]:.0f} m/s) {j_im}: delta = {j_s:+.2f} (obs/syn {fac(j_s)}) SRV 1D vs '
                                           + (f'{j_v:+.2f} ({fac(j_v)}) USGS CVM' if pd.notna(j_v) else 'n/a'))))
else:
    print('key_station_deltas.csv not found: station sentences skipped')
if os.path.exists(f'{tab_dir}/station_vs30.csv'):
    sv = pd.read_csv(f'{tab_dir}/station_vs30.csv').set_index('st_name')
    for i_st, i_v in vs30_text.items():
        if i_st in sv.index:
            rows.append(dict(where=lines['vs30_disc'], event='-', im='Vs30', N=1,
                             sentence=f'{i_st}: Vs30 in the table {sv.loc[i_st, "vs30"]:.0f} m/s, quoted in the text {i_v} m/s' + ('' if abs(sv.loc[i_st, "vs30"] - i_v) < 30 else '   <-- CHECK')))


# %%
##### WRITE

out = pd.DataFrame(rows)
out.to_csv(f'{out_dir}/text_values.csv', index=False)
pd.set_option('display.max_colwidth', 400, 'display.width', 250)
print(out[['where', 'sentence']].to_string(index=False))
print(f'\nsaved {out_dir}/text_values.csv')
