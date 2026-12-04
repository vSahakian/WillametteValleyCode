#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 2026

Figure 4, depth map: where are the stations of a chosen quadrant of the scatter plot (default: lower right = SRV
stronger but FARTHER from the observation) relative to the basin of the model, and how deep is the basin under them?

    x = |delta_s| - |delta_c|           < 0 : SRV closer to the observation than the CVM
    y =  delta_s  -  delta_c            < 0 : SRV simulation STRONGER than the CVM  (y = ln(syn_CVM / syn_SRV))

One zoomed map per earthquake: DEM, the contours of the basin depth of the ifile (contour_levels, km), the basin outline,
the stations of quad_show coloured by the basin depth at the station (valley = diamond, mountain = circle), all the other
stations as small grey dots, and the epicenter. A table of the shown stations (and their depth) is printed and saved.

Basin depth = the depth in the ifile (lon, lat, depth in m; depth to the top of the Siletz River Volcanics for the SRV
model), at a station = inverse-distance mean of its ifile_k nearest ifile points; 0 farther than ifile_max_dist_km.

Inputs: the flatfiles of figure4_scatter.py (with 'st_lon' and 'st_lat'), the event catalog, the valley outline and the
ifile. Needs: pandas, numpy, pygmt, shapely, matplotlib, xarray. Run the cells top to bottom.
"""

import numpy as np
import pandas as pd
import pygmt
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import to_hex
from pathlib import Path
from shapely.geometry.polygon import Polygon


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
out_dir = f'{main_dir}/figures/revisions/Figure4'
out_name = 'Figure4_quadrant_depth_map'
resrat_dir = f'{main_dir}/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv
events_file = f'{main_dir}/observed_data/event_catalog_valevents.csv'        # 0 Scotts Mills, 1 Salem, 2 Springfield
poly_outer_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_outer.csv'
poly_inner1_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner1.csv'
poly_inner2_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner2.csv'
ifile_basin = f'{main_dir}/ifiles/ifile_latlon_srv.txt'                      # lon lat depth(m)

## ------------------------------------------------------------ what to plot
## (folder in resrat_dir, title, index in the event catalog, map region [w, e, s, n])
events_plot = [('salem', 'Salem', 1, [-123.75, -122.25, 44.4, 45.7]),
               ('scottsmills', 'Scotts Mills', 0, [-123.75, -122.25, 44.4, 45.7]),
               ('springfield', 'Springfield', 2, [-123.75, -122.25, 43.6, 44.8])]
model = 'srv_1d'
cvm_tag = 'steph'
im = 'pgv'

quad_show = ['lower right']       # any of 'lower left', 'lower right', 'upper left', 'upper right'
show_valley = True
show_mountain = True              # False = only the valley stations of the quadrant

## ------------------------------------------------------------ basin depth at the stations
ifile_k = 4
ifile_max_dist_km = 3.0
grid_step = 0.01                  # deg, bin size of the ifile for the contours (the ifile has millions of points)
contour_levels = [0.5, 1, 2, 3, 4]    # km
contour_pen = '0.5p,black'
contour_annot = 1                 # label the contours? 1 = yes, 0 = no

## ------------------------------------------------------------ symbols
group_symbols = {'in_valley': 'd', 'out_valley': 'c'}        # GMT symbols: d diamond, c circle
symbol_size = '0.34c'
symbol_pen = '0.7p,black'
symbol_transparency = 0
depth_cmap = 'YlOrRd'             # matplotlib colormap name
depth_vmin = 0.0
depth_vmax = 'auto'               # km, 'auto' = max of the shown stations rounded up to 0.5
context_color = '#999999'
context_size = '0.1c'
context_transparency = 30
label_depth = False               # write the depth (km) next to every shown station
label_fs = '6p'

## ------------------------------------------------------------ map
map_width_cm = 9
dem_cmap = 'grey'
dem_shading = True
dem_transparency = 40
water_color = 'whitesmoke'
basin_outline = '1p,black'
star_color = 'yellow'
star_size = '0.6c'
star_pen_width = '0.8p'
star_pen_color = 'black'
scale_pos = 'jBR+o0.2c/0.25c+w50'
fs_scale = 10
dpi_maps = 300

## ------------------------------------------------------------ combined figure
fig_width_in = 13.6
col_gap_in = 0.15
top_in = 0.80
bottom_in = 0.55
fs_title = 16
fs_legend = 12
cbar_label = 'Basin depth at the station (km)'


def gmt_color(c):
    """'#RRGGBB' -> 'r/g/b' (what GMT pens and fills take); anything else is passed through."""
    if isinstance(c, str) and c.startswith('#') and len(c) == 7:
        return '/'.join(str(int(c[k:k + 2], 16)) for k in (1, 3, 5))
    return c


quad_sign = {'lower left': (-1, -1), 'upper left': (-1, 1), 'lower right': (1, -1), 'upper right': (1, 1)}


# %%
##### READ THE DATA, DEPTH AT THE STATIONS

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

i_if = pd.read_csv(ifile_basin, sep=r'\s+', skiprows=1, header=None, usecols=[0, 1, 2]).values
print(f'ifile: {len(i_if)} points, depth {i_if[:, 2].min():.0f} - {i_if[:, 2].max():.0f} m')

col_model = f'{im}_{model}_res'
col_cvm = f'{im}_{cvm_tag}_res'
data = {}
for i_folder, i_title, i_idx, i_reg in events_plot:
    i_file = f'{resrat_dir}/{i_folder}/{model}_res_ff.csv'
    i_df = pd.read_csv(i_file)
    for i_col in (col_model, col_cvm, 'st_lon', 'st_lat', 'location'):
        if i_col not in i_df.columns:
            raise KeyError(f"column '{i_col}' not in {i_file}; columns that contain '{im}': "
                           f"{[c for c in i_df.columns if im in c]}")
    i_df = i_df[['st_lon', 'st_lat', 'location', col_model, col_cvm]].copy()
    i_df['x'] = np.abs(i_df[col_model]) - np.abs(i_df[col_cvm])
    i_df['y'] = i_df[col_model] - i_df[col_cvm]
    i_df = i_df[np.isfinite(i_df['x']) & np.isfinite(i_df['y'])].reset_index(drop=True)
    i_df['quad'] = ''
    for i_q, (i_sx, i_sy) in quad_sign.items():
        i_df.loc[(np.sign(i_df['x']) == i_sx) & (np.sign(i_df['y']) == i_sy), 'quad'] = i_q
    ## basin depth of the ifile at every station (km)
    i_lat0 = float(i_df['st_lat'].mean())
    i_kx = np.cos(np.radians(i_lat0)) * 111.195
    i_zst = np.zeros(len(i_df))
    for i_k, (i_lo, i_la) in enumerate(zip(i_df['st_lon'].values, i_df['st_lat'].values)):
        ## only the ifile points close to the station (box of +/- 0.2 deg) are searched
        i_sel = (np.abs(i_if[:, 0] - i_lo) < 0.2) & (np.abs(i_if[:, 1] - i_la) < 0.2)
        i_p = i_if[i_sel]
        if len(i_p) <= ifile_k:
            continue
        i_d2 = ((i_p[:, 0] - i_lo) * i_kx) ** 2 + ((i_p[:, 1] - i_la) * 111.195) ** 2
        i_nn = np.argpartition(i_d2, ifile_k)[:ifile_k]
        if np.sqrt(i_d2[i_nn].min()) > ifile_max_dist_km:
            continue
        i_w = 1.0 / (i_d2[i_nn] + 1e-6)
        i_zst[i_k] = np.sum(i_w * i_p[i_nn, 2]) / np.sum(i_w) / 1000.0
    i_df['depth_km'] = i_zst
    data[i_folder] = i_df
    print(f"{i_title}: {len(i_df)} stations; quadrants: " + ', '.join(f"{q} {int((i_df['quad'] == q).sum())}" for q in quad_sign))

## the stations that are shown, with their depth
i_shown = []
for i_folder, i_title, i_idx, i_reg in events_plot:
    i_df = data[i_folder]
    i_m = i_df['quad'].isin(quad_show)
    if not show_valley:
        i_m &= i_df['location'] != 'in_valley'
    if not show_mountain:
        i_m &= i_df['location'] != 'out_valley'
    i_sub = i_df[i_m].copy()
    i_sub.insert(0, 'event', i_title)
    i_shown.append(i_sub)
    print(f"{i_title}: {len(i_sub)} stations in {quad_show}; median depth {i_sub['depth_km'].median():.2f} km; "
          f"{int((i_sub['depth_km'] > 0).sum())} with depth > 0")
i_shown = pd.concat(i_shown)
Path(out_dir).mkdir(parents=True, exist_ok=True)
i_shown[['event', 'st_lon', 'st_lat', 'location', 'quad', 'x', 'y', 'depth_km']].sort_values(['event', 'depth_km']).to_csv(
    f'{out_dir}/{out_name}_stations.csv', index=False)
print(f'saved the station table: {out_dir}/{out_name}_stations.csv')

vmax_d = float(np.ceil(i_shown['depth_km'].max() * 2) / 2) if depth_vmax == 'auto' else float(depth_vmax)
vmax_d = max(vmax_d, 0.5)
cm_d = colormaps[depth_cmap]
print(f'colour scale of the depth: {depth_vmin} - {vmax_d} km')


# %%
##### MAPS (PyGMT): one PNG per earthquake

for i_folder, i_title, i_idx, i_reg in events_plot:
    i_df = data[i_folder]
    ## ifile depth binned on a regular grid (km) for the contours
    i_lon_e = np.arange(i_reg[0], i_reg[1] + grid_step, grid_step)
    i_lat_e = np.arange(i_reg[2], i_reg[3] + grid_step, grid_step)
    i_m = (i_if[:, 0] >= i_reg[0]) & (i_if[:, 0] <= i_reg[1]) & (i_if[:, 1] >= i_reg[2]) & (i_if[:, 1] <= i_reg[3])
    i_sum, _, _ = np.histogram2d(i_if[i_m, 1], i_if[i_m, 0], bins=[i_lat_e, i_lon_e], weights=i_if[i_m, 2])
    i_cnt, _, _ = np.histogram2d(i_if[i_m, 1], i_if[i_m, 0], bins=[i_lat_e, i_lon_e])
    i_grid = np.where(i_cnt > 0, i_sum / np.maximum(i_cnt, 1), 0.0) / 1000.0
    i_da = xr.DataArray(i_grid, coords={'lat': 0.5 * (i_lat_e[1:] + i_lat_e[:-1]), 'lon': 0.5 * (i_lon_e[1:] + i_lon_e[:-1])},
                        dims=('lat', 'lon'))

    fig = pygmt.Figure()
    fig.basemap(region=i_reg, projection=f'M0/0/{map_width_cm}c', frame=['WSne', 'xaf', 'yaf'])
    fig.grdimage('@earth_relief_03s', cmap=dem_cmap, shading=dem_shading, transparency=dem_transparency)
    fig.coast(water=water_color)
    fig.grdcontour(grid=i_da, levels=contour_levels, pen=contour_pen, annotation=(contour_levels if contour_annot else None))
    for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
        fig.plot(x=i_x, y=i_y, pen=basin_outline)

    ## context: all the stations, small and grey
    fig.plot(x=i_df['st_lon'], y=i_df['st_lat'], style=f'c{context_size}', fill=gmt_color(context_color),
             transparency=context_transparency)
    ## the shown stations, one by one (fill = depth colour)
    i_sub = i_shown[i_shown['event'] == i_title]
    for i_lo, i_la, i_g, i_z in zip(i_sub['st_lon'], i_sub['st_lat'], i_sub['location'], i_sub['depth_km']):
        i_c = to_hex(cm_d(np.clip((i_z - depth_vmin) / (vmax_d - depth_vmin), 0, 1)))
        fig.plot(x=[i_lo], y=[i_la], style=f'{group_symbols[i_g]}{symbol_size}', fill=gmt_color(i_c), pen=symbol_pen,
                 transparency=symbol_transparency)
        if label_depth:
            fig.text(x=i_lo, y=i_la, text=f'{i_z:.1f}', font=label_fs, justify='LM', offset='0.22c/0c')

    fig.plot(x=events['longitude'][i_idx], y=events['latitude'][i_idx], style=f'a{star_size}',
             fill=gmt_color(star_color), pen=f'{star_pen_width},{gmt_color(star_pen_color)}')
    if scale_pos:
        with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_scale}p', FONT_LABEL=f'{fs_scale}p'):
            fig.basemap(map_scale=scale_pos)
    fig.savefig(f'{out_dir}/{out_name}_{i_folder}.png', dpi=dpi_maps)
print('saved the maps')


# %%
##### COMBINED FIGURE

i_imgs = [plt.imread(f'{out_dir}/{out_name}_{e[0]}.png') for e in events_plot]
n_cols = len(events_plot)
cell_w = (fig_width_in - 1.5 - (n_cols - 1) * col_gap_in) / n_cols            # 0.9 in on the right for the colour bar
cell_h = max(cell_w * i_im.shape[0] / i_im.shape[1] for i_im in i_imgs)
fig_h_in = top_in + cell_h + bottom_in

cfig = plt.figure(figsize=(fig_width_in, fig_h_in))
for i_k, (e, i_im) in enumerate(zip(events_plot, i_imgs)):
    i_left = i_k * (cell_w + col_gap_in)
    ij_ax = cfig.add_axes([i_left / fig_width_in, bottom_in / fig_h_in, cell_w / fig_width_in, cell_h / fig_h_in])
    ij_ax.imshow(i_im)
    ij_ax.axis('off')
    cfig.text((i_left + cell_w / 2) / fig_width_in, 1 - 0.08 / fig_h_in, e[1], ha='center', va='top', fontsize=fs_title)
    cfig.text((i_left + cell_w / 2) / fig_width_in, 1 - 0.40 / fig_h_in, f"stations in: {', '.join(quad_show)}", ha='center',
              va='top', fontsize=10, color='0.4')
i_cax = cfig.add_axes([(fig_width_in - 1.15) / fig_width_in, (bottom_in + 0.15 * cell_h) / fig_h_in, 0.18 / fig_width_in, 0.7 * cell_h / fig_h_in])
i_cb = cfig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(depth_vmin, vmax_d), cmap=cm_d), cax=i_cax)
i_cb.set_label(cbar_label, fontsize=fs_legend)
i_handles = [plt.Line2D([], [], marker='D', ls='', ms=9, color='white', markeredgecolor='black', label='Valley stations'),
             plt.Line2D([], [], marker='o', ls='', ms=9, color='white', markeredgecolor='black', label='Mountain stations'),
             plt.Line2D([], [], marker='o', ls='', ms=4, color=context_color, label='other stations of the earthquake'),
             plt.Line2D([], [], marker='*', ls='', ms=14, color=star_color, markeredgecolor=star_pen_color, label='epicenter'),
             plt.Line2D([], [], color='black', lw=0.8, label='basin depth contours (km)')]
cfig.legend(handles=i_handles, loc='lower center', ncol=len(i_handles), fontsize=fs_legend, frameon=False,
            bbox_to_anchor=(0.46, 0.0))
cfig.savefig(f'{out_dir}/{out_name}.png', dpi=300)
cfig.savefig(f'{out_dir}/{out_name}.pdf', dpi=300)
print(f'saved {out_dir}/{out_name}.png and .pdf')
