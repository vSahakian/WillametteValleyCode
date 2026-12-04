#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 2026

SUPPLEMENT version of Figure 7 (Figure7.py): the same figure, one per intensity measure (quadrant maps, one figure per intensity measure).
The figures are saved as <script_name>_<intensity measure> (e.g. Supplement_F7DeltaLRmaps_pgv.png) in <main_dir>/figures/revisions/supplement/F7DeltaLRmaps/,
and the intensity measure is written at the top right of each figure. Everything else is as in Figure7.py.
---------------------------------------------------------------------------------------------------

Figure 7: where in the valley are the stations of each quadrant of the residual-difference plane of Figure 6?

    x = |delta_s| - |delta_c|           < 0 : SRV closer to the observation than the CVM
    y =  delta_s  -  delta_c            < 0 : SRV simulation STRONGER than the CVM  (y = ln(syn_CVM / syn_SRV))

    lower left   x < 0, y < 0 : SRV closer to the data and stronger     (the CVM under-predicted)
    lower right  x > 0, y < 0 : SRV farther from the data, stronger     (SRV over-predicts more than the CVM)
    upper left   x < 0, y > 0 : SRV closer to the data and weaker       (the CVM over-predicted)
    upper right  x > 0, y > 0 : SRV farther from the data, weaker       (SRV under-predicts more than the CVM)

Two layouts (map_mode):
    'quadrant_panels'    : rows = earthquakes, columns = the four quadrants. Each map shows ONLY the stations of that
                           quadrant (valley = diamonds, mountain = circles, the same symbols and colours as the scatter plot);
                           all the other stations of the earthquake are small grey dots, for context.
    'one_map_per_event'  : one map per earthquake, every station drawn, colour = quadrant, symbol = valley (diamond) /
                           mountain (circle).

Inputs: the same flatfiles as Figure 6 (with 'st_lon' and 'st_lat'), the event catalog and the valley outline.
Needs: pandas, numpy, pygmt, shapely, matplotlib. Run the whole script (python Supplement_F7DeltaLRmaps.py).
"""

import re
import numpy as np
import pandas as pd
import pygmt
import matplotlib.pyplot as plt
from pathlib import Path
from shapely.geometry.polygon import Polygon


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
fig_dir = f'{main_dir}/figures/revisions'
out_dir = f'{fig_dir}/supplement/F7DeltaLRmaps'          # all the figures of this script are saved here
script_name = 'Supplement_F7DeltaLRmaps'                 # the files are called <script_name>_<intensity measure>
panel_dir = f'{out_dir}/panels'                                              # the single maps are kept here
#resrat_dir = f'{main_dir}/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv
resrat_dir = f'{main_dir}/revisions/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv

events_file = f'{main_dir}/observed_data/event_catalog_valevents.csv'        # 0 Scotts Mills, 1 Salem, 2 Springfield
poly_outer_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_outer.csv'
poly_inner1_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner1.csv'
poly_inner2_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner2.csv'

## ------------------------------------------------------------ what to plot
## (folder in resrat_dir, title, index in the event catalog)
events_plot = [('salem', 'Salem', 1),
               ('scottsmills', 'Scotts Mills', 0),
               ('springfield', 'Springfield', 2)]
model = 'srv_1d'
cvm_tag = 'steph'
ims = 'auto'                     # 'auto' = every intensity measure with the residuals of the model and of the CVM in the flatfile,
                                 # or a list such as ['pgv', 'f2_fas', 'f3_fas']
show_im_label = True            # write the intensity measure at the top right of the figure
fas_hz_per_index = 0.1           # label of fN_fas = N * this (Hz): f2_fas -> 'FAS 0.2 Hz'

map_mode = 'quadrant_panels'          # 'quadrant_panels' or 'one_map_per_event'
quad_order = ['lower left', 'lower right', 'upper left', 'upper right']       # order of the columns
quad_titles = {'lower left': 'Lower left\nSRV closer, stronger', 'lower right': 'Lower right\nSRV farther, stronger',
               'upper left': 'Upper left\nSRV closer, weaker', 'upper right': 'Upper right\nSRV farther, weaker'}

make_maps = True
make_combined = True
dpi_maps = 300
dpi_combined = 300

## ------------------------------------------------------------ symbols
groups = ['in_valley', 'out_valley']                  # values of the 'location' column
group_labels = ['Valley stations', 'Mountain stations']
group_symbols = ['d', 'c']                            # GMT symbols: d diamond, c circle (t triangle, s square)
group_colors = ['#762A83', '#1B7837']                 # used in 'quadrant_panels' (same as the scatter plot)
quad_colors = {'lower left': '#0072B2', 'lower right': '#E69F00',      # used in 'one_map_per_event'
               'upper left': '#009E73', 'upper right': '#CC79A7'}
symbol_size = '0.32c'
symbol_transparency = 15         # %
symbol_pen = '0.6p,black'
context_color = '#999999'         # the stations that are not in the quadrant of the panel ('quadrant_panels')
context_size = '0.1c'
context_transparency = 35

## ------------------------------------------------------------ map
region = [-124.19, -121.51, 43.4, 46.1]
map_width_cm = 6
dem_cmap = 'grey'
dem_shading = True
dem_transparency = 35            # % of white mixed in (a bit lighter than Figure 4, the symbols are small)
water_color = 'whitesmoke'
basin_outline = '1p,black'
star_color = 'yellow'
star_size = '0.55c'
star_pen_width = '0.8p'
star_pen_color = 'black'
scale_pos = 'jBR+o0.35c/0.9c+w50'     # 50 km scale bar (the offset keeps its label off the frame). None = no scale bar
fs_scale = 14

## ------------------------------------------------------------ combined figure
fig_width_in = 14.5
col_gap_in = 0.10
row_gap_in = 0.95                # room for the counts under each map (two lines)
left_in = 0.75                   # room for the earthquake names (quadrant_panels)
top_in = 1.15                    # room for the titles
bottom_in = 0.85                 # room for the legend
fs_title = 19
fs_row_label = 28
fs_count = 16
fs_legend = 18
fs_im_label = 22


def gmt_color(c):
    """'#RRGGBB' -> 'r/g/b' (what GMT pens and fills take); anything else is passed through."""
    if isinstance(c, str) and c.startswith('#') and len(c) == 7:
        return '/'.join(str(int(c[k:k + 2], 16)) for k in (1, 3, 5))
    return c


def im_label(i_im):
    """'pgv' -> 'PGV'; 'f2_fas' -> 'FAS 0.2 Hz'."""
    i_m = re.match(r'f(\d+)_fas$', i_im)
    return f'FAS {int(i_m.group(1)) * fas_hz_per_index:g} Hz' if i_m else i_im.upper()


quad_sign = {'lower left': (-1, -1), 'upper left': (-1, 1), 'lower right': (1, -1), 'upper right': (1, 1)}


# %%
##### READ THE DATA

events = pd.read_csv(events_file)

i_outer = pd.read_csv(poly_outer_file)
i_in1 = pd.read_csv(poly_inner1_file)
i_in2 = pd.read_csv(poly_inner2_file)
full_poly = Polygon(np.c_[i_outer['wv_poly_lons'], i_outer['wv_poly_lats']],
                    [np.c_[i_in1['inner1_lon'], i_in1['inner1_lat']],
                     np.c_[i_in2['inner2_lon'], i_in2['inner2_lat']]])
xpn_m, ypn_m = full_poly.exterior.xy
xph1_m, yph1_m = full_poly.interiors[0].xy
xph2_m, yph2_m = full_poly.interiors[1].xy

## Intensity measures to plot
if ims == 'auto':
    i_cols = list(pd.read_csv(f'{resrat_dir}/{events_plot[0][0]}/{model}_res_ff.csv', nrows=1).columns)
    ims = [c[:-len(f'_{model}_res')] for c in i_cols
           if c.endswith(f'_{model}_res') and f"{c[:-len(f'_{model}_res')]}_{cvm_tag}_res" in i_cols]
print(f'{len(ims)} intensity measures: {ims}')


## ------------------------------------------------------------ one figure per intensity measure
for i_im in ims:
    im = i_im
    out_name = f'{script_name}_{im}'
    print(f'\n===== {im} =====')
    col_model = f'{im}_{model}_res'
    col_cvm = f'{im}_{cvm_tag}_res'
    data = {}
    for i_folder, i_title, i_idx in events_plot:
        i_file = f'{resrat_dir}/{i_folder}/{model}_res_ff.csv'
        i_df = pd.read_csv(i_file)
        for i_col in (col_model, col_cvm, 'st_lon', 'st_lat', 'location'):
            if i_col not in i_df.columns:
                raise KeyError(f"column '{i_col}' not in {i_file}; columns that contain '{im}': "
                               f"{[c for c in i_df.columns if im in c]}")
        i_df = i_df[['st_lon', 'st_lat', 'location', col_model, col_cvm]].copy()
        i_df['x'] = np.abs(i_df[col_model]) - np.abs(i_df[col_cvm])          # |delta_s| - |delta_c|
        i_df['y'] = i_df[col_model] - i_df[col_cvm]                           # delta_s - delta_c
        i_df = i_df[np.isfinite(i_df['x']) & np.isfinite(i_df['y'])].reset_index(drop=True)
        ## quadrant of every station ('' if it is exactly on an axis)
        i_df['quad'] = ''
        for i_q, (i_sx, i_sy) in quad_sign.items():
            i_df.loc[(np.sign(i_df['x']) == i_sx) & (np.sign(i_df['y']) == i_sy), 'quad'] = i_q
        data[i_folder] = i_df
        print(f"{i_title}: {len(i_df)} stations; quadrants: "
              + ', '.join(f"{q} {int((i_df['quad'] == q).sum())}" for q in quad_order))

    ## The panels: (event, quadrant or None)
    if map_mode == 'quadrant_panels':
        panels = [(e, q) for e in events_plot for q in quad_order]
        n_rows, n_cols = len(events_plot), len(quad_order)
    elif map_mode == 'one_map_per_event':
        panels = [(e, None) for e in events_plot]
        n_rows, n_cols = 1, len(events_plot)
    else:
        raise ValueError("map_mode must be 'quadrant_panels' or 'one_map_per_event'")


    # %%
    ##### MAPS (PyGMT): one PNG per panel

    def panel_file(folder, quad):
        return f"{panel_dir}/{out_name}_{map_mode}_{folder}{'_' + quad.replace(' ', '') if quad else ''}.png"


    if make_maps:
        Path(panel_dir).mkdir(parents=True, exist_ok=True)
        for (i_folder, i_title, i_idx), i_quad in panels:
            i_df = data[i_folder]
            fig = pygmt.Figure()
            fig.basemap(region=region, projection=f'M0/0/{map_width_cm}c', frame=['wsne', 'xf0.5', 'yf0.5'])   # frame, no annotations
            fig.grdimage('@earth_relief_03s', cmap=dem_cmap, shading=dem_shading, transparency=dem_transparency)
            for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
                fig.plot(x=i_x, y=i_y, pen=basin_outline)
            fig.coast(water=water_color)

            ## context: every station, small and grey (only when one quadrant is shown)
            if i_quad:
                fig.plot(x=i_df['st_lon'], y=i_df['st_lat'], style=f'c{context_size}', fill=gmt_color(context_color),
                         transparency=context_transparency)

            ## stations of the quadrant(s) of this panel: shape = valley / mountain
            for i_group, i_sym, i_gcol in zip(groups, group_symbols, group_colors):
                for i_q in ([i_quad] if i_quad else quad_order):
                    i_sub = i_df[(i_df['location'] == i_group) & (i_df['quad'] == i_q)]
                    if len(i_sub) == 0:
                        continue
                    i_fill = i_gcol if i_quad else quad_colors[i_q]
                    fig.plot(x=i_sub['st_lon'], y=i_sub['st_lat'], style=f'{i_sym}{symbol_size}', fill=gmt_color(i_fill),
                             pen=symbol_pen, transparency=symbol_transparency)

            ## earthquake
            fig.plot(x=events['longitude'][i_idx], y=events['latitude'][i_idx], style=f'a{star_size}',
                     fill=gmt_color(star_color), pen=f'{star_pen_width},{gmt_color(star_pen_color)}')
            if scale_pos:
                with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_scale}p', FONT_LABEL=f'{fs_scale}p'):
                    fig.basemap(map_scale=scale_pos)
            fig.savefig(panel_file(i_folder, i_quad), dpi=dpi_maps)
        print(f'saved {len(panels)} maps')


    # %%
    ##### COMBINED FIGURE

    if make_combined:
        i_imgs = [plt.imread(panel_file(e[0], q)) for e, q in panels]
        cell_w = (fig_width_in - (left_in if map_mode == 'quadrant_panels' else 0) - (n_cols - 1) * col_gap_in) / n_cols
        cell_h = cell_w * i_imgs[0].shape[0] / i_imgs[0].shape[1]
        fig_h_in = top_in + n_rows * cell_h + (n_rows - 1) * row_gap_in + row_gap_in * 0.8 + bottom_in
        x0 = left_in if map_mode == 'quadrant_panels' else 0.0

        cfig = plt.figure(figsize=(fig_width_in, fig_h_in))
        for i_k, (((i_folder, i_title, i_idx), i_quad), i_im) in enumerate(zip(panels, i_imgs)):
            i_r, i_c = divmod(i_k, n_cols)
            i_left = x0 + i_c * (cell_w + col_gap_in)
            i_bottom = fig_h_in - top_in - (i_r + 1) * cell_h - i_r * row_gap_in
            ij_ax = cfig.add_axes([i_left / fig_width_in, i_bottom / fig_h_in, cell_w / fig_width_in, cell_h / fig_h_in])
            ij_ax.imshow(i_im)
            ij_ax.axis('off')
            i_df = data[i_folder]
            ## column titles (top row) and row labels (first column)
            if i_r == 0:
                cfig.text((i_left + cell_w / 2) / fig_width_in, 1 - 0.08 / fig_h_in,
                          quad_titles[i_quad] if i_quad else i_title, ha='center', va='top', fontsize=fs_title)
            if i_quad and i_c == 0:
                cfig.text(0.08 / fig_width_in, (i_bottom + cell_h / 2) / fig_h_in, i_title, rotation=90, ha='left',
                          va='center', fontsize=fs_row_label)
            ## counts under the map
            if i_quad:
                i_txt = '\n'.join(f"{i_lab.split()[0]}: {int(((i_df['location'] == i_g) & (i_df['quad'] == i_quad)).sum())}"
                                  f" / {int((i_df['location'] == i_g).sum())}" for i_g, i_lab in zip(groups, group_labels))
            else:
                i_txt = '\n'.join(f"{i_lab.split()[0]}: {int((i_df['location'] == i_g).sum())}" for i_g, i_lab in zip(groups, group_labels))
            cfig.text((i_left + cell_w / 2) / fig_width_in, (i_bottom - 0.04) / fig_h_in, i_txt, ha='center', va='top',
                      fontsize=fs_count, linespacing=1.15)

        ## legend
        if map_mode == 'quadrant_panels':
            i_handles = [plt.Line2D([], [], marker={'d': 'D', 'c': 'o'}[i_s], ls='', ms=9, color=i_c, markeredgecolor='black',
                                    label=i_l) for i_l, i_s, i_c in zip(group_labels, group_symbols, group_colors)]
            i_handles.append(plt.Line2D([], [], marker='o', ls='', ms=4, color=context_color, label='other stations of the earthquake'))
        else:
            i_handles = [plt.Line2D([], [], marker='s', ls='', ms=10, color=quad_colors[q], markeredgecolor='black',
                                    label=quad_titles[q].replace('\n', ': ')) for q in quad_order]
            i_handles += [plt.Line2D([], [], marker={'d': 'D', 'c': 'o'}[i_s], ls='', ms=9, color='white',
                                     markeredgecolor='black', label=i_l) for i_l, i_s in zip(group_labels, group_symbols)]
        i_handles.append(plt.Line2D([], [], marker='*', ls='', ms=14, color=star_color, markeredgecolor=star_pen_color,
                                    label='epicenter'))
        cfig.legend(handles=i_handles, loc='lower center', ncol=len(i_handles) if map_mode == 'quadrant_panels' else 4,
                    fontsize=fs_legend, frameon=False, bbox_to_anchor=(0.5, 0.0))
        if show_im_label:
            cfig.text(0.99, 0.995, im_label(im), ha='right', va='top', fontsize=fs_im_label)
        cfig.savefig(f'{out_dir}/{out_name}.png', dpi=dpi_combined)
        cfig.savefig(f'{out_dir}/{out_name}.pdf', dpi=dpi_combined)
        print(f'saved {out_dir}/{out_name}.png and .pdf')

    plt.close('all')
