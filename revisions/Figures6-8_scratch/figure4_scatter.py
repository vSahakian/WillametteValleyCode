#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 2026

Figure 4, third version: one scatter plot per earthquake that puts the two quantities of figure4_deltaAbs.py and
figure4_deltaSign.py against each other, one point per station.

    x = |delta_s| - |delta_c|           < 0 : SRV closer to the observation than the CVM
    y =  delta_s  -  delta_c            < 0 : SRV simulation STRONGER than the CVM  (y = ln(syn_CVM / syn_SRV))

    delta_s = ln(obs) - ln(syn_SRV model)       delta_c = ln(obs) - ln(syn_USGS CVM)

The four quadrants
    lower left   x < 0, y < 0 : SRV closer to the data AND stronger.   (necessarily the CVM under-predicted)
    upper left   x < 0, y > 0 : SRV closer to the data AND weaker.     (necessarily the CVM over-predicted)
    lower right  x > 0, y < 0 : SRV farther from the data, stronger.   (SRV over-predicts more than the CVM)
    upper right  x > 0, y > 0 : SRV farther from the data, weaker.     (SRV under-predicts more than the CVM)

Not every point of the plane can be reached: |a - b| >= | |a| - |b| | always, so every station lies in
|y| >= |x|, i.e. in the top and bottom wedges between the two diagonals (the grey zone left and right is empty).

Inputs: the same flatfiles as figure4_deltaAbs.py ('<model>_res_ff.csv' of each event).
Needs: pandas, numpy, matplotlib (no PyGMT). Run the cells top to bottom.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
out_dir = f'{main_dir}/figures/revisions/Figure4'
out_name = 'Figure4_scatter'
resrat_dir = f'{main_dir}/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv

## ------------------------------------------------------------ what to plot
events_plot = [('salem', 'Salem'),
               ('scottsmills', 'Scotts Mills'),
               ('springfield', 'Springfield')]

model = 'srv_1d'                 # prefix of the flatfile and of its columns: eugspe_1d, eugspe_sm, srv_1d, srv_sm
cvm_tag = 'steph'                # how the USGS CVM is called in the flatfile columns
im = 'pgv'                       # f2_fas ... f7_fas or pgv

## ------------------------------------------------------------ symbols
groups = ['in_valley', 'out_valley']                  # values of the 'location' column
group_labels = ['Valley stations', 'Mountain stations']
group_markers = ['D', 'o']                            # diamonds for the valley, circles for the mountains
group_colors = ['#762A83', '#1B7837']                 # purple, green
marker_size = 70
marker_alpha = 0.8
marker_edge_color = 'black'
marker_edge_lw = 0.7

## ------------------------------------------------------------ axes
lim = 1.5                     # +/- limit of both axes: 'auto' (from the data, shared by the panels) or a number
lim_step = 0.5
show_unreachable = True          # grey wedges where no station can fall (see above)
unreachable_color = '#E6E6E6'
diag_color = 'gray'              # the lines |y| = |x| that bound the reachable region
diag_lw = 1.0
diag_style = '--'
zero_color = 'black'
zero_lw = 1.0
show_quadrant_text = True        # n and % of the valley (V) and mountain (M) stations in each quadrant
quadrant_text_size = 12
x_label = r'$|\delta_{SRV}| - |\delta_{CVM}|$'
y_label = r'$\delta_{SRV} - \delta_{CVM} = \ln(syn_{CVM}/syn_{SRV})$'

## Arrows along the axes: what each direction means (axes fractions; the label coordinates place the main labels)
x_left_text = r'$\delta_{SRV}$ closer to 0'
x_right_text = r'$\delta_{CVM}$ closer to 0'
y_down_text = 'SRV stronger'
y_up_text = 'CVM stronger'
arrow_color = '#333333'
arrow_lw = 1.6
fs_arrow = 14
x_arrow_y = -0.155               # below the tick labels
y_arrow_x = -0.185               # left of the tick labels
x_label_y = -0.245               # position of the main labels
y_label_x = -0.285

## ------------------------------------------------------------ figure
fig_width_in = 15.0
panel_h_in = 7.0
fs_title = 24
fs_panel_letter = 28
fs_ticks = 15
fs_label = 15
fs_legend = 14
panel_letters = ('a)', 'b)', 'c)')
dpi = 300


def add_direction_arrows(ax, first_col):
    """Arrows + text below the x axis (all panels) and left of the y axis (first panel only)."""
    i_kw = dict(xycoords='axes fraction', textcoords='axes fraction', annotation_clip=False,
                arrowprops=dict(arrowstyle='-|>', color=arrow_color, lw=arrow_lw, shrinkA=0, shrinkB=0))
    for i_x0, i_x1, i_text in ((0.47, 0.03, x_left_text), (0.53, 0.97, x_right_text)):
        ax.annotate('', xy=(i_x1, x_arrow_y), xytext=(i_x0, x_arrow_y), **i_kw)
        ax.text((i_x0 + i_x1) / 2, x_arrow_y - 0.02, i_text, transform=ax.transAxes, ha='center', va='top',
                fontsize=fs_arrow, color=arrow_color, clip_on=False)
    ax.xaxis.set_label_coords(0.5, x_label_y)
    if first_col:
        for i_y0, i_y1, i_text in ((0.47, 0.03, y_down_text), (0.53, 0.97, y_up_text)):
            ax.annotate('', xy=(y_arrow_x, i_y1), xytext=(y_arrow_x, i_y0), **i_kw)
            ax.text(y_arrow_x - 0.02, (i_y0 + i_y1) / 2, i_text, transform=ax.transAxes, rotation=90, ha='right',
                    va='center', fontsize=fs_arrow, color=arrow_color, clip_on=False)
        ax.yaxis.set_label_coords(y_label_x, 0.5)


# %%
##### READ THE DATA

col_model = f'{im}_{model}_res'
col_cvm = f'{im}_{cvm_tag}_res'
data = {}
for i_folder, i_title in events_plot:
    i_file = f'{resrat_dir}/{i_folder}/{model}_res_ff.csv'
    i_df = pd.read_csv(i_file)
    for i_col in (col_model, col_cvm, 'location'):
        if i_col not in i_df.columns:
            raise KeyError(f"column '{i_col}' not in {i_file}; columns that contain '{im}': "
                           f"{[c for c in i_df.columns if im in c]}")
    i_df = i_df[['location', col_model, col_cvm]].copy()
    i_df['x'] = np.abs(i_df[col_model]) - np.abs(i_df[col_cvm])          # |delta_s| - |delta_c|
    i_df['y'] = i_df[col_model] - i_df[col_cvm]                           # delta_s - delta_c
    i_ok = np.isfinite(i_df['x'].values) & np.isfinite(i_df['y'].values)
    if (~i_ok).any():
        print(f'{i_title}: {(~i_ok).sum()} stations with a non finite value dropped')
    data[i_folder] = i_df[i_ok].reset_index(drop=True)

i_max = max(max(np.abs(d['x']).max(), np.abs(d['y']).max()) for d in data.values())
L = float(np.ceil(i_max * 1.05 / lim_step) * lim_step) if lim == 'auto' else float(lim)
i_out = int(sum(((np.abs(d['x']) > L) | (np.abs(d['y']) > L)).sum() for d in data.values()))
if i_out:
    print(f'WARNING: {i_out} stations fall outside the +/- {L} axes (increase lim)')
print(f'axes: +/- {L}')

## Fractions of the stations in each quadrant (printed; also drawn if show_quadrant_text)
quad_names = {'lower left': (-1, -1), 'upper left': (-1, 1), 'lower right': (1, -1), 'upper right': (1, 1)}
print('\nstations per quadrant (n of group, in %):')
for i_folder, i_title in events_plot:
    i_df = data[i_folder]
    for i_group, i_lab in zip(groups, group_labels):
        i_sub = i_df[i_df['location'] == i_group]
        i_txt = ', '.join(f"{q} {int(((np.sign(i_sub['x']) == sx) & (np.sign(i_sub['y']) == sy)).sum())}"
                          for q, (sx, sy) in quad_names.items())
        print(f'  {i_title:13s} {i_lab:17s} N={len(i_sub):3d}: {i_txt}')


# %%
##### THE FIGURE

Path(out_dir).mkdir(parents=True, exist_ok=True)
n_col = len(events_plot)
fig, axs = plt.subplots(1, n_col, figsize=(fig_width_in, panel_h_in), sharex=True, sharey=True)
axs = np.atleast_1d(axs)

## where the n / % text goes in each quadrant: (axes x, axes y, ha, va, sign x, sign y)
quad_pos = {'lower left': (0.03, 0.03, 'left', 'bottom'), 'upper left': (0.03, 0.97, 'left', 'top'),
            'lower right': (0.97, 0.03, 'right', 'bottom'), 'upper right': (0.97, 0.97, 'right', 'top')}

for i_c, ((i_folder, i_title), ij_ax) in enumerate(zip(events_plot, axs)):
    i_df = data[i_folder]
    if show_unreachable:
        ij_ax.fill([0, L, L], [0, L, -L], color=unreachable_color, lw=0, zorder=0)        # right wedge
        ij_ax.fill([0, -L, -L], [0, L, -L], color=unreachable_color, lw=0, zorder=0)      # left wedge
    ij_ax.plot([-L, L], [-L, L], color=diag_color, lw=diag_lw, ls=diag_style, zorder=1)
    ij_ax.plot([-L, L], [L, -L], color=diag_color, lw=diag_lw, ls=diag_style, zorder=1)
    ij_ax.axhline(0, color=zero_color, lw=zero_lw, zorder=1)
    ij_ax.axvline(0, color=zero_color, lw=zero_lw, zorder=1)
    for i_group, i_lab, i_mk, i_col in zip(groups, group_labels, group_markers, group_colors):
        i_sub = i_df[i_df['location'] == i_group]
        ij_ax.scatter(i_sub['x'], i_sub['y'], marker=i_mk, s=marker_size, color=i_col, alpha=marker_alpha,
                      edgecolor=marker_edge_color, linewidth=marker_edge_lw, zorder=3,
                      label=f'{i_lab} (N = {len(i_sub)})')
    if show_quadrant_text:
        for i_q, (i_sx, i_sy) in quad_names.items():
            i_lines = []
            for i_group, i_letter in zip(groups, ('V', 'M')):
                i_sub = i_df[i_df['location'] == i_group]
                i_n = int(((np.sign(i_sub['x']) == i_sx) & (np.sign(i_sub['y']) == i_sy)).sum())
                i_lines.append(f'{i_letter}: {i_n} ({100 * i_n / max(len(i_sub), 1):.0f}%)')
            i_x, i_y, i_ha, i_va = quad_pos[i_q]
            ij_ax.text(i_x, i_y, '\n'.join(i_lines), transform=ij_ax.transAxes, ha=i_ha, va=i_va,
                       fontsize=quadrant_text_size, zorder=4)
    ij_ax.set_xlim(-L, L)
    ij_ax.set_ylim(-L, L)
    ij_ax.set_aspect('equal')
    ij_ax.set_title(i_title, fontsize=fs_title, pad=10)
    ij_ax.text(0.0, 1.02, panel_letters[i_c], transform=ij_ax.transAxes, fontsize=fs_panel_letter,
               fontweight='bold', ha='left', va='bottom')
    ij_ax.tick_params(labelsize=fs_ticks)
    ij_ax.set_xlabel(x_label, fontsize=fs_label)
    if i_c == 0:
        ij_ax.set_ylabel(y_label, fontsize=fs_label)
    add_direction_arrows(ij_ax, i_c == 0)

## One legend for the three panels (N of each event is in the printout above and in the quadrant text)
i_handles = [plt.Line2D([], [], marker=i_mk, ls='', ms=np.sqrt(marker_size), color=i_col, alpha=marker_alpha,
                        markeredgecolor=marker_edge_color, markeredgewidth=marker_edge_lw, label=i_lab)
             for i_lab, i_mk, i_col in zip(group_labels, group_markers, group_colors)]
fig.legend(handles=i_handles, loc='lower center', ncol=len(groups), fontsize=fs_legend, frameon=False,
           bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.115, right=0.99, top=0.87, bottom=0.30, wspace=0.12)
fig.savefig(f'{out_dir}/{out_name}.png', dpi=dpi)
fig.savefig(f'{out_dir}/{out_name}.pdf', dpi=dpi)
print(f'\nsaved {out_dir}/{out_name}.png and .pdf')
