#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 2026

Figure 3: distribution of the residuals ln(observed) - ln(predicted) of all the models (EugSpe 1D, EugSpe SM, SRV 1D, SRV SM and
the USGS CVM) at the valley stations, for each intensity measure (FAS at the frequencies of the flatfiles, and PGV), for the three
earthquakes. Stacked boxplots: a) Salem, b) Scotts Mills, c) Springfield, and the model legend in the fourth panel.

Replaces the last cell of make_boxplots.py (all_eq_stack_boxplots.jpg). Differences:
    - the intensity measures are read from the flatfiles, so the new FAS bins (f8_fas = 0.8 Hz, f9_fas = 0.9 Hz) are included
    - white background (light grid lines)
    - the SM models are hatched, the 1D models are plain
    - the two EugSpe models have the same colour, the two SRV models have the same colour, the USGS CVM another one
    - made with matplotlib only (no seaborn); the boxes are the same: box = quartiles, line = median, whiskers = 1.5 x the
      interquartile range, no outliers

Inputs: <resrat_dir>/<event>/melt_val_ff.csv, written by residuals_analysis_flatfile.py (columns: st_name, st_lon, st_lat, model,
res_im, res_val; valley stations only). Needs: pandas, numpy, matplotlib. Run the whole script (python Figure3.py).
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
resrat_dir = f'{main_dir}/revisions/residual_ratio_analysis'            # <resrat_dir>/<event>/melt_val_ff.csv
out_dir = f'{main_dir}/figures/revisions/Figure3'
out_name = 'Figure3'

## ------------------------------------------------------------ what to plot
## (folder in resrat_dir, title, panel letter)
events_plot = [('salem', 'Salem', 'a)'),
               ('scottsmills', 'Scotts Mills', 'b)'),
               ('springfield', 'Springfield', 'c)')]
ims = 'auto'                     # 'auto' = every intensity measure in the melted flatfiles (FAS by frequency, then PGV), or a list
                                 # such as ['f2_fas_res', 'f3_fas_res', 'pgv_res']
fas_hz_per_index = 0.1           # label of fN_fas_res = N * this (Hz): f2_fas_res -> 'f=0.2Hz'
models = ['eugspe_1d', 'eugspe_sm', 'srv_1d', 'srv_sm', 'steph']        # order of the boxes (values of the 'model' column)
model_labels = ['EugSpe 1D', 'EugSpe SM', 'SRV 1D', 'SRV SM', 'USGS CVM']
model_colors = ['#EBAF5C', '#AE5F42', '#4D4D89', '#70B7E2', '#5B2844']  # EugSpe blue, SRV green, USGS CVM red (same colour for 1D and SM)
model_hatch = [None, '///', None, '///', None]                          # SM models hatched
hatch_lw = 1.0
hatch_color = 'black'            # colour of the hatch lines
box_edge_color = 'black'
box_edge_lw = 1.2
box_alpha = 0.85                 # transparency of the fill
box_width = 0.16                 # width of one box (in units of the spacing between intensity measures = 1)
box_gap = 0.02                   # space between the boxes of a group
whis = 1.5                       # whiskers: this x the interquartile range (the seaborn default)
median_color = 'black'
median_lw = 2.0
ref_line_color = '#014D4E'
ref_line_lw = 2
ref_line_style = '--'
show_n = True                    # write 'N = number of valley stations' in red in each panel
n_color = 'black'
n_pos = (0.03, 0.97)             # position in axes fractions (the text is aligned top left)
ylim_headroom = 0.12             # extra room above the boxes (fraction of the range) for N and the panel letter

## ------------------------------------------------------------ figure
fig_width_in = 30
fig_height_in = 19
panel_gap_h = 0.45               # space between the panels (matplotlib hspace / wspace)
panel_gap_w = 0.20
background = 'white'
grid_color = '#DDDDDD'
grid_lw = 1.0
fs_title = 30
fs_ticks = 26
fs_xtick = 22
fs_label = 28
fs_n = 30
fs_letter = 43
fs_legend = 28
fs_legend_title = 32
xlabel = 'Intensity Measure'
ylabel = 'Residual (Observed - Predicted)'
legend_title = 'Model'
dpi = 300


# %%
##### READ THE DATA

Path(out_dir).mkdir(parents=True, exist_ok=True)
melt = {}
for i_folder, i_title, i_letter in events_plot:
    melt[i_folder] = pd.read_csv(f'{resrat_dir}/{i_folder}/melt_val_ff.csv')

## Intensity measures: FAS sorted by frequency, then PGV
if ims == 'auto':
    i_all = pd.unique(np.concatenate([d['res_im'].values for d in melt.values()]))
    i_fas = sorted([i for i in i_all if re.match(r'f\d+_fas_res$', i)], key=lambda i: int(re.match(r'f(\d+)_', i).group(1)))
    ims = i_fas + [i for i in i_all if i not in i_fas]
print(f'{len(ims)} intensity measures: {ims}')
im_labels = []
for i_im in ims:
    i_m = re.match(r'f(\d+)_fas_res$', i_im)
    im_labels.append(f'f={int(i_m.group(1)) * fas_hz_per_index:g}\nHz' if i_m else i_im.replace('_res', '').upper())


# %%
##### THE FIGURE

plt.rcParams['hatch.linewidth'] = hatch_lw
fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(fig_width_in, fig_height_in), facecolor=background)
fig.subplots_adjust(hspace=panel_gap_h, wspace=panel_gap_w)
axs = axs.flatten()
n_mod = len(models)
group_w = n_mod * box_width + (n_mod - 1) * box_gap

for i_p, (i_folder, i_title, i_letter) in enumerate(events_plot):
    ax = axs[i_p]
    i_d = melt[i_folder]
    ax.set_facecolor(background)
    ax.grid(axis='y', color=grid_color, lw=grid_lw, zorder=0)
    ax.set_axisbelow(True)
    i_lo, i_hi = np.inf, -np.inf
    for i_k, i_im in enumerate(ims):
        for i_j, i_mod in enumerate(models):
            i_vals = i_d.loc[(i_d['res_im'] == i_im) & (i_d['model'] == i_mod), 'res_val'].dropna().values
            if len(i_vals) == 0:
                continue
            i_pos = i_k - group_w / 2 + box_width / 2 + i_j * (box_width + box_gap)
            i_bp = ax.boxplot([i_vals], positions=[i_pos], widths=box_width, whis=whis, showfliers=False, patch_artist=True,
                              manage_ticks=False, medianprops=dict(color=median_color, lw=median_lw),
                              whiskerprops=dict(color=box_edge_color, lw=box_edge_lw), capprops=dict(color=box_edge_color, lw=box_edge_lw),
                              boxprops=dict(edgecolor=box_edge_color, lw=box_edge_lw))
            i_box = i_bp['boxes'][0]
            i_box.set_facecolor(model_colors[i_j])
            i_box.set_alpha(box_alpha)
            i_box.set_zorder(2)
            if model_hatch[i_j]:
                i_box.set_hatch(model_hatch[i_j])
                i_box.set_edgecolor(hatch_color)          # hatch lines take the edge colour
            ## the box outline stays in box_edge_color: a second, unfilled box on top of the hatched one
            i_x0, i_x1 = i_pos - box_width / 2, i_pos + box_width / 2
            i_q1, i_q3 = np.percentile(i_vals, [25, 75])
            ax.plot([i_x0, i_x1, i_x1, i_x0, i_x0], [i_q1, i_q1, i_q3, i_q3, i_q1], color=box_edge_color, lw=box_edge_lw, zorder=3)
            i_lw = i_bp['whiskers'][0].get_ydata()[1]
            i_hw = i_bp['whiskers'][1].get_ydata()[1]
            i_lo, i_hi = min(i_lo, i_lw), max(i_hi, i_hw)
    ax.axhline(0, color=ref_line_color, lw=ref_line_lw, ls=ref_line_style, zorder=4)
    i_lo, i_hi = min(i_lo, 0), max(i_hi, 0)
    i_pad = 0.04 * (i_hi - i_lo)
    ax.set_ylim(i_lo - i_pad, i_hi + i_pad + ylim_headroom * (i_hi - i_lo))
    ax.set_xlim(-0.6, len(ims) - 0.4)
    ax.set_xticks(range(len(ims)))
    ax.set_xticklabels(im_labels, fontsize=fs_xtick)
    ax.tick_params(axis='y', labelsize=fs_ticks)
    ax.set_xlabel(xlabel, fontsize=fs_label)
    ax.set_ylabel(ylabel, fontsize=fs_label)
    ax.set_title(i_title, fontsize=fs_title)
    for i_s in ('top', 'right'):
        ax.spines[i_s].set_visible(False)
    ax.text(-0.02, 1.02, i_letter, transform=ax.transAxes, ha='right', va='bottom', fontsize=fs_letter, fontweight='bold')
    if show_n:
        i_n = int(i_d['st_name'].nunique()) if 'st_name' in i_d.columns else int(
            ((i_d['res_im'] == ims[0]) & (i_d['model'] == models[0])).sum())
        ax.text(n_pos[0], n_pos[1], f'N = {i_n}', transform=ax.transAxes, ha='left', va='top', color=n_color, fontsize=fs_n,
                fontweight='bold')

## legend in the fourth panel
axs[3].axis('off')
i_handles = [Patch(facecolor=i_c, edgecolor=hatch_color if i_h else box_edge_color, hatch=i_h, alpha=box_alpha, lw=box_edge_lw, label=i_l)
             for i_c, i_h, i_l in zip(model_colors, model_hatch, model_labels)]
axs[3].legend(handles=i_handles, title=legend_title, loc='center', fontsize=fs_legend, title_fontsize=fs_legend_title,
              frameon=True, facecolor='white', edgecolor='#CCCCCC', labelspacing=0.8, handlelength=2.2, handleheight=1.4)

fig.savefig(f'{out_dir}/{out_name}.png', dpi=dpi, bbox_inches='tight')
fig.savefig(f'{out_dir}/{out_name}.pdf', dpi=dpi, bbox_inches='tight')
print(f'saved {out_dir}/{out_name}.png and .pdf')
