#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 2026

Supplement figure: the residual delta = ln(obs) - ln(syn) of the valley stations against the Vs30 of the station, coloured by model
(default SRV 1D and the USGS CVM), one figure per intensity measure, all three earthquakes in one panel (marker = earthquake).
The vertical line is the minimum Vs of the models (600 m/s); for each model the median delta of the stations with Vs30 below and above
it is drawn as a horizontal bar over the stations of each class, with its value written at the bar. delta > 0 = underprediction.
The key stations of the text (MONO, ALVY, WLOO, SAIL, COBRA, EYES, NOMA) are labelled.

Inputs: delta_ff.csv from Supplement_DeltaTables.py (it carries the Vs30 of every station).
Output: <out_dir>/<script_name>_<intensity measure>.png/.pdf
Needs: pandas, numpy, matplotlib. Run the whole script (python Supplement_Vs30Residuals.py).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
delta_file = f'{main_dir}/revisions/delta_tables/delta_ff.csv'
out_dir = f'{main_dir}/figures/revisions/supplement/Vs30Residuals'
script_name = 'Supplement_Vs30Residuals'

## ------------------------------------------------------------ what to plot
ims_plot = ['pgv', 'f3_fas', 'f5_fas', 'f7_fas', 'f9_fas']          # one figure each
fas_hz_per_index = 0.1
models_plot = ['srv_1d', 'steph']                                     # 'steph' = the USGS CVM
model_labels = {'srv_1d': 'SRV 1D', 'srv_sm': 'SRV SM', 'eugspe_1d': 'EugSpe 1D', 'eugspe_sm': 'EugSpe SM', 'steph': 'USGS CVM'}
model_colors = {'srv_1d': '#55A868', 'srv_sm': '#55A868', 'eugspe_1d': '#4C72B0', 'eugspe_sm': '#4C72B0', 'steph': '#C44E52'}
events_plot = [('Salem', 'o'), ('Scotts Mills', 's'), ('Springfield', '^')]       # (event name in delta_ff.csv, marker)
group = 'in_valley'                  # stations to plot ('location' column)
vs30_split = 600.0
key_stations = ['MONO', 'ALVY', 'WLOO', 'SAIL', 'COBRA', 'EYES', 'NOMA']
label_model = 'srv_1d'               # key stations are labelled on the points of this model
label_event = 'Salem'                # event whose points carry the key-station labels (None = every event: crowded)
x_jitter = 0.012                     # horizontal offset between the models (fraction in log10 Vs30) so the points do not overlap
log_x = True

## ------------------------------------------------------------ figure
fig_size = (11, 7.5)
dpi = 300
ms = 55
alpha = 0.75
fs_label = 17
fs_ticks = 14
fs_legend = 13
fs_text = 13
split_color = 'black'
zero_color = 'magenta'


# %%
##### READ

Path(out_dir).mkdir(parents=True, exist_ok=True)
d = pd.read_csv(delta_file)
d = d[d['location'] == group]
ref = d[d['model'] == label_model]                    # the CVM delta is the same in every model's rows: take it from here


# %%
##### FIGURES

for i_im in ims_plot:
    fig, ax = plt.subplots(figsize=fig_size)
    i_n = 0
    i_txt = []
    for j_k, j_mod in enumerate(models_plot):
        j_src = ref if j_mod == 'steph' else d[d['model'] == j_mod]
        j_col = 'delta_cvm' if j_mod == 'steph' else 'delta_model'
        j_off = (j_k - (len(models_plot) - 1) / 2) * x_jitter
        j_all = j_src[j_src['im'] == i_im]
        for k_ev, k_mk in events_plot:
            k_d = j_all[j_all['event'] == k_ev]
            ax.scatter(k_d['vs30'] * 10 ** j_off, k_d[j_col], s=ms, marker=k_mk, color=model_colors[j_mod], alpha=alpha, edgecolor='k',
                       lw=0.5, zorder=3)
        ## median of each Vs30 class: a bar over the range of the stations of the class, value written at its end
        j_x0, j_x1 = j_all['vs30'].min() * 0.97, j_all['vs30'].max() * 1.03
        for k_cls in ('low', 'high'):
            k_m = j_all[j_all['vs30'] < vs30_split] if k_cls == 'low' else j_all[j_all['vs30'] >= vs30_split]
            if len(k_m) == 0:
                continue
            k_med = k_m[j_col].median()
            k_a, k_b = (j_x0, vs30_split) if k_cls == 'low' else (vs30_split, j_x1)
            ax.plot([k_a, k_b], [k_med, k_med], color=model_colors[j_mod], lw=3, zorder=4)
            i_txt.append((j_mod, f'{model_labels[j_mod]}  Vs30 {"<" if k_cls == "low" else ">="}{vs30_split:g}:  median {k_med:+.2f}  (N={len(k_m)})'))
        i_n = max(i_n, j_all['st_name'].nunique())
    ## key station labels
    i_lab = ref[(ref['im'] == i_im) & (ref['st_name'].isin(key_stations))]
    if label_event is not None:
        i_lab = i_lab[i_lab['event'] == label_event]
    for _, j_r in i_lab.iterrows():
        ax.annotate(j_r['st_name'], (j_r['vs30'], j_r['delta_model'] if label_model != 'steph' else j_r['delta_cvm']), xytext=(4, 6),
                    textcoords='offset points', fontsize=fs_text - 2, zorder=6)
    ## medians of the Vs30 classes, written under the legends
    for i_t, (i_mod, i_s) in enumerate(i_txt):
        ax.text(0.99, 0.30 - 0.05 * i_t, i_s, transform=ax.transAxes, ha='right', va='top', color=model_colors[i_mod], fontsize=fs_text,
                fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5), zorder=7)
    ax.axvline(vs30_split, color=split_color, ls=':', lw=2, zorder=2)
    ax.axhline(0, color=zero_color, ls='--', lw=2, zorder=2)
    if log_x:
        ax.set_xscale('log')
        ax.set_xticks([200, 300, 400, 500, 600, 800, 1000])
        ax.set_xticklabels(['200', '300', '400', '500', '600', '800', '1000'])
        ax.minorticks_off()
        ax.set_xlim(d['vs30'].min() * 0.93, d['vs30'].max() * 1.07)
    ax.set_xlabel('Vs30 (m/s)', fontsize=fs_label)
    ax.set_ylabel('Residual  ln(Observed) - ln(Predicted)', fontsize=fs_label)
    i_title = 'PGV' if i_im == 'pgv' else f'FAS f={int(i_im[1:].split("_")[0]) * fas_hz_per_index:g} Hz'
    ax.set_title(f'{i_title}, valley stations', fontsize=fs_label)
    ax.tick_params(labelsize=fs_ticks)
    ax.grid(color='#DDDDDD', lw=1, zorder=0)
    ax.set_axisbelow(True)
    for i_s in ('top', 'right'):
        ax.spines[i_s].set_visible(False)
    ## legends: models (colour) and earthquakes (marker)
    i_h1 = [Line2D([], [], marker='o', ls='', color=model_colors[m], markeredgecolor='k', ms=10, label=model_labels[m]) for m in models_plot]
    i_h2 = [Line2D([], [], marker=mk, ls='', color='lightgrey', markeredgecolor='k', ms=10, label=ev) for ev, mk in events_plot]
    i_l1 = ax.legend(handles=i_h1, loc='upper left', fontsize=fs_legend, title='Model', title_fontsize=fs_legend, frameon=False)
    ax.add_artist(i_l1)
    ax.legend(handles=i_h2, loc='upper right', fontsize=fs_legend, title='Earthquake', title_fontsize=fs_legend, frameon=False)
    ax.text(0.01, 0.01, f'Vs30 = {vs30_split:g} m/s: minimum Vs of the models.  Bars: median of each Vs30 class.', transform=ax.transAxes,
            fontsize=fs_text - 2, va='bottom')
    fig.tight_layout()
    fig.savefig(f'{out_dir}/{script_name}_{i_im}.png', dpi=dpi)
    fig.savefig(f'{out_dir}/{script_name}_{i_im}.pdf')
    plt.close(fig)
    print(f'saved {out_dir}/{script_name}_{i_im}.png')
