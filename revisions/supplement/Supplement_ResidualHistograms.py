#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 2026

Distributions of the residuals and of the comparative metrics of the SRV 1D model against the USGS CVM, one panel per intensity measure
(columns) and earthquake (rows), valley stations. Histograms are in fraction of stations (the earthquakes have 66, 48 and 13 stations).

    resid           delta = ln(obs) - ln(syn) of SRV 1D (green) and of the USGS CVM (red). Dashed magenta = 0 (no bias); grey band = within a
                    factor of 2 (|delta| < ln 2). Text: median delta (obs/syn factor) and % of stations within the band, per model.
    abs_delta_diff  |delta_SRV| - |delta_CVM|. < 0 (shaded) : SRV 1D closer to the observation than the CVM. Text: median, % of stations < 0.
    delta_diff      delta_SRV - delta_CVM. < 0 (shaded) : SRV 1D predicts stronger shaking than the CVM. Text: median, % of stations < 0.

Inputs: delta_ff.csv from Supplement_DeltaTables.py. Output: <out_dir>/<script_name>_<metric>.png/.pdf
Needs: pandas, numpy, matplotlib. Run the whole script (python Supplement_ResidualHistograms.py).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
delta_file = f'{main_dir}/revisions/delta_tables/delta_ff.csv'
out_dir = f'{main_dir}/figures/revisions/supplement/ResidualHistograms'
script_name = 'Supplement_ResidualHistograms'

## ------------------------------------------------------------ what to plot
model = 'srv_1d'
model_label = 'SRV 1D'
metrics = ['resid', 'abs_delta_diff', 'delta_diff']                # one figure each
events_plot = ['Salem', 'Scotts Mills', 'Springfield']             # rows (event names in delta_ff.csv)
ims_plot = ['f3_fas', 'f5_fas', 'f7_fas', 'f9_fas', 'pgv']         # columns; any of f2_fas ... f9_fas, pgv
fas_hz_per_index = 0.1
group = 'in_valley'
factor_within = 2.0                                                # grey band in the residual figure: |delta| < ln(factor_within)
n_bins = 36
pct_range = (1, 99)                                                # x range of the metric figures: these percentiles of all plotted values
resid_xlim = (-3, 4)                                               # x range of the residual figure; stations outside are counted in the panel, not plotted
headroom = 1.6                                                     # y axis top = tallest bar x headroom, so the text sits above the bars
c_model, c_cvm = '#55A868', '#C44E52'
c_zero = 'magenta'
shade_alpha = 0.12

## ------------------------------------------------------------ figure
panel_w, panel_h = 3.6, 2.9                                        # inches per panel
fs_title, fs_label, fs_tick, fs_text = 17, 15, 12, 11
dpi = 300
xlabels = {'resid': 'Residual', 'abs_delta_diff': 'Δ|δ|  (< 0: SRV closer)', 'delta_diff': 'Δδ  (< 0: SRV stronger)'}


# %%
##### READ

Path(out_dir).mkdir(parents=True, exist_ok=True)
d = pd.read_csv(delta_file)
d = d[d['model'] == model]
## stations per event and location label (check that only the valley stations are kept)
print(d[d['im'] == d['im'].iloc[0]].groupby(['event', 'location'])['st_name'].nunique().unstack(fill_value=0))
d = d[d['location'] == group]


# %%
##### FIGURES

for i_met in metrics:
    ## values to plot for every panel: list of (array, colour, label)
    i_all = []
    for j_ev in events_plot:
        for j_im in ims_plot:
            j = d[(d['event'] == j_ev) & (d['im'] == j_im)]
            if i_met == 'resid':
                i_all += [j['delta_model'].values, j['delta_cvm'].values]
            else:
                i_all += [j['abs_delta_diff' if i_met == 'abs_delta_diff' else 'delta_diff'].values]
    i_v = np.concatenate(i_all)
    if i_met == 'resid':
        i_lo, i_hi = resid_xlim
    else:
        i_lo, i_hi = np.percentile(i_v, pct_range)
        i_lo, i_hi = min(i_lo, 0) - 0.1, max(i_hi, 0) + 0.1
    i_bins = np.linspace(i_lo, i_hi, n_bins + 1)
    ## tallest bar of the figure (fraction of stations), for the common y limit
    i_ymax = 0
    for i_a in i_all:
        i_ymax = max(i_ymax, np.histogram(i_a, bins=i_bins)[0].max() / len(i_a))

    fig, axs = plt.subplots(len(events_plot), len(ims_plot), figsize=(panel_w * len(ims_plot), panel_h * len(events_plot)), sharex=True, sharey=True,
                            squeeze=False)
    for j_r, j_ev in enumerate(events_plot):
        for j_c, j_im in enumerate(ims_plot):
            ax = axs[j_r, j_c]
            j = d[(d['event'] == j_ev) & (d['im'] == j_im)]
            n = len(j)
            if n == 0:
                ax.axis('off')
                continue
            if i_met == 'resid':
                ax.axvspan(-np.log(factor_within), np.log(factor_within), color='grey', alpha=shade_alpha, lw=0)
                for k_v, k_c, k_y in [(j['delta_model'].values, c_model, 0.97), (j['delta_cvm'].values, c_cvm, 0.84)]:
                    ax.hist(k_v, bins=i_bins, weights=np.ones(n) / n, histtype='stepfilled', color=k_c, alpha=0.35, lw=0)
                    ax.hist(k_v, bins=i_bins, weights=np.ones(n) / n, histtype='step', color=k_c, lw=1.6)
                    ax.axvline(np.median(k_v), color=k_c, lw=2.2)
                    ax.text(0.97, k_y, f'{np.median(k_v):+.2f} ({np.exp(np.median(k_v)):.1f}x), {100 * np.mean(np.abs(k_v) < np.log(factor_within)):.0f}%',
                            transform=ax.transAxes, ha='right', va='top', color=k_c, fontsize=fs_text, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1), zorder=8)
            else:
                k_v = j['abs_delta_diff' if i_met == 'abs_delta_diff' else 'delta_diff'].values
                ax.axvspan(i_lo, 0, color=c_model, alpha=shade_alpha, lw=0)
                ax.hist(k_v, bins=i_bins, weights=np.ones(n) / n, histtype='stepfilled', color=c_model, alpha=0.35, lw=0)
                ax.hist(k_v, bins=i_bins, weights=np.ones(n) / n, histtype='step', color=c_model, lw=1.6)
                ax.axvline(np.median(k_v), color='k', lw=2.2)
                ax.text(0.97, 0.97, f'median {np.median(k_v):+.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=fs_text, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1), zorder=8)
                ax.text(0.97, 0.84, f'{100 * np.mean(k_v < 0):.0f}% < 0', transform=ax.transAxes, ha='right', va='top', fontsize=fs_text, color=c_model,
                        fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1), zorder=8)
            ax.axvline(0, color=c_zero, ls='--', lw=1.8, zorder=5)
            ax.set_xlim(i_lo, i_hi)
            ax.set_ylim(0, i_ymax * headroom)
            ## stations outside the x range (not drawn; medians and percentages use all of them)
            if i_met == 'resid':
                k_bad = j[(j['delta_model'].lt(i_lo) | j['delta_model'].gt(i_hi) | j['delta_cvm'].lt(i_lo) | j['delta_cvm'].gt(i_hi))]
            else:
                k_bad = j[(j[i_met] < i_lo) | (j[i_met] > i_hi)]
            k_out = len(k_bad)                                       # stations with a value outside the range (in either model for resid)
            for _, k_r in k_bad.iterrows():
                print(f'off-scale  {i_met:15s} {j_ev:13s} {j_im:7s} {k_r["st_name"]:8s} srv {k_r["delta_model"]:+7.2f}  cvm {k_r["delta_cvm"]:+7.2f}')
            if k_out > 0:
                ax.text(0.03, 0.81, f'{k_out} off-scale', transform=ax.transAxes, ha='left', va='top', fontsize=fs_text - 1, color='dimgrey')
            ax.tick_params(labelsize=fs_tick)
            ax.text(0.03, 0.97, f'N = {n}', transform=ax.transAxes, ha='left', va='top', fontsize=fs_text, color='red', fontweight='bold')
            for k_s in ('top', 'right'):
                ax.spines[k_s].set_visible(False)
            if j_r == 0:
                ax.set_title('PGV' if j_im == 'pgv' else f'f = {int(j_im[1:].split("_")[0]) * fas_hz_per_index:g} Hz', fontsize=fs_title)
            if j_c == 0:
                ax.set_ylabel(f'{j_ev}\nfraction of stations', fontsize=fs_label)
            if j_r == len(events_plot) - 1:
                ax.set_xlabel(xlabels[i_met], fontsize=fs_label - 2)
    if i_met == 'resid':
        i_h = [Patch(facecolor=c_model, alpha=0.5, label=f'{model_label}'), Patch(facecolor=c_cvm, alpha=0.5, label='USGS CVM'),
               Patch(facecolor='grey', alpha=0.25, label=f'within a factor of {factor_within:g}')]
        i_t = 'Text: median residual (obs/syn factor), % of stations within the grey band (all stations). Vertical lines: medians. Off-scale stations are not drawn.'
    else:
        i_h = [Patch(facecolor=c_model, alpha=0.25, label=f'{model_label} closer / stronger than the CVM')]
        i_t = 'Black line: median.'
    fig.legend(handles=i_h, loc='upper center', ncol=len(i_h), fontsize=fs_label - 2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.005, i_t, ha='center', fontsize=fs_text)
    fig.tight_layout()
    fig.savefig(f'{out_dir}/{script_name}_{i_met}.png', dpi=dpi, bbox_inches='tight')
    fig.savefig(f'{out_dir}/{script_name}_{i_met}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'saved {out_dir}/{script_name}_{i_met}.png')
