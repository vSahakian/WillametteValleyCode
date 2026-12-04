#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 2026

SUPPLEMENT version of Figure 6 (Figure6.py): the same figure, one per intensity measure (residual-difference density plots coloured by basin depth with the lower-right zoom maps, one figure per intensity measure).
The figures are saved as <script_name>_<intensity measure> (e.g. Supplement_F6DeltaScatters_pgv.png) in <main_dir>/figures/revisions/supplement/F6DeltaScatters/,
and the intensity measure is written at the top right of each figure. Everything else is as in Figure6.py.
---------------------------------------------------------------------------------------------------

Figure 6: the residual differences of the SRV model and the USGS CVM in the plane

    x = |delta_s| - |delta_c|           < 0 : SRV closer to the observation than the CVM
    y =  delta_s  -  delta_c            < 0 : SRV simulation stronger than the CVM  (y = ln(syn_CVM / syn_SRV))

with the stations coloured by the basin depth of the model, and where the stations of the lower right quadrant are.

    a-c  (top row)    density of the valley (filled purple) and mountain (green lines) stations; the stations are
                      diamonds (valley) and circles (mountain), filled with the basin depth, edge = group colour
         (below)      basin depth of the stations in each of the four quadrants (one dot per station, bar = median)
    d-f  (map row)    zoom on the stations of quad_show (default: lower right = SRV stronger but farther from the
                      observation), coloured by the same basin depth, over the DEM and the contours of the basin depth

Basin depth = depth in the ifile (lon, lat, depth in m; the depth of the top of the Siletz River Volcanics for the SRV
model), at a station = inverse-distance mean of its ifile_k nearest ifile points; 0 farther than ifile_max_dist_km.

Inputs: the flatfiles '<model>_res_ff.csv' of each event (columns 'st_lon', 'st_lat', 'location', and the residuals of the
model and of the CVM for each intensity measure), the ifile, the valley outline, the event catalog.
Needs: pandas, numpy, pygmt, xarray, shapely, matplotlib. Run the whole script (python Supplement_F6DeltaScatters.py).
"""

import re
import numpy as np
import pandas as pd
import pygmt
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from pathlib import Path
from shapely.geometry.polygon import Polygon


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
fig_dir = f'{main_dir}/figures/revisions'
out_dir = f'{fig_dir}/supplement/F6DeltaScatters'          # all the figures of this script are saved here
script_name = 'Supplement_F6DeltaScatters'                 # the files are called <script_name>_<intensity measure>
panel_dir = f'{out_dir}/panels'                                              # the single maps and colour tables are kept here
#resrat_dir = f'{main_dir}/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv
resrat_dir = f'{main_dir}/revisions/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv

events_file = f'{main_dir}/observed_data/event_catalog_valevents.csv'        # 0 Scotts Mills, 1 Salem, 2 Springfield
poly_outer_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_outer.csv'
poly_inner1_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner1.csv'
poly_inner2_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner2.csv'
ifile_basin = f'{main_dir}/ifiles/ifile_latlon_srv.txt'                      # lon lat depth(m); for the EugSpe models: ifile_latlon_eugspe.txt

## ------------------------------------------------------------ what to plot
## (folder in resrat_dir, title, index in the event catalog, region of the zoom map [w, e, s, n])
events_plot = [('salem', 'Salem', 1, [-123.75, -122.25, 44.4, 45.7]),
               ('scottsmills', 'Scotts Mills', 0, [-123.75, -122.25, 44.4, 45.7]),
               ('springfield', 'Springfield', 2, [-123.75, -122.25, 43.6, 44.8])]
model = 'srv_1d'
cvm_tag = 'steph'
ims = 'auto'                     # 'auto' = every intensity measure with the residuals of the model and of the CVM in the flatfile,
                                 # or a list such as ['pgv', 'f2_fas', 'f3_fas']
show_im_label = True            # write the intensity measure at the top right of the figure
fas_hz_per_index = 0.1           # label of fN_fas = N * this (Hz): f2_fas -> 'FAS 0.2 Hz'

groups = ['in_valley', 'out_valley']                  # values of the 'location' column
group_labels = ['Valley stations', 'Mountain stations']
group_colors = ['#762A83', '#1B7837']                 # purple, green
group_cmaps = ['Purples', 'Greens']                   # colour of the filled / line contours
point_markers = ['D', 'o']                            # matplotlib markers of the top row
group_symbols = ['d', 'c']                            # GMT symbols of the maps: d diamond, c circle

quad_show = ['lower right']      # quadrant(s) shown in the maps: 'lower left', 'lower right', 'upper left', 'upper right'
show_mountain_on_map = True      # False = only the valley stations of the quadrant

make_maps = True
make_combined = True
dpi_maps = 300
dpi = 300

## ------------------------------------------------------------ basin depth at the stations
ifile_k = 4                      # the depth at a station is the inverse-distance mean of its k nearest ifile points
ifile_max_dist_km = 3.0          # farther than this from every ifile point = no basin there (depth 0)
depth_cmap = 'YlOrRd'            # colormap of the stations (matplotlib name or .cpt; avoid purple/green: those are the groups)
depth_reverse = False
depth_vmin = 0.0                 # km
depth_vmax = 'auto'              # 'auto' = 98th percentile of the valley stations, rounded up to 0.5 km, or a number (km)
depth_label = 'Basin depth at the station (km)'
point_edge_lw = 1.4              # edge of the stations in the top row = colour of the group
strip_jitter = 0.08
strip_alpha = 0.7
strip_size = 28

## ------------------------------------------------------------ density
kde_bw = 'scott'                 # 'scott' (automatic) or a number = factor times the data spread (larger = smoother)
kde_grid = 200                   # grid points per axis
kde_levels = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]     # contour levels, as fractions of the maximum density of each group
mask_unreachable = True          # draw the density only where |y| >= |x|
fill_group = 0                   # which group is drawn filled (0 = the first = valley); the other one as lines
fill_alpha = 0.75
line_lw = 2.0
point_size = 60
point_alpha = 0.9

## ------------------------------------------------------------ axes of the top row
lim = 1.6                        # +/- limit of both axes, or 'auto'
lim_step = 0.5
unreachable_color = '#E6E6E6'
diag_color = 'gray'
fs_quad_text = 16
fs_quad_ticks = 15               # quadrant names under the strip plots
x_label = r'$|\delta_{SRV}| - |\delta_{CVM}|$'
y_label = r'$\delta_{SRV} - \delta_{CVM} = \ln(syn_{CVM}/syn_{SRV})$'
x_left_text = r'$\delta_{SRV}$ closer to 0'
x_right_text = r'$\delta_{CVM}$ closer to 0'
y_down_text = 'SRV stronger'
y_up_text = 'CVM stronger'
arrow_color = '#333333'
arrow_lw = 1.6
fs_arrow = 17
x_arrow_y = -0.17                # axes fractions: below the tick labels
y_arrow_x = -0.20                # left of the tick labels
x_label_y = -0.285               # position of the main labels
y_label_x = -0.33

quad_order = ['lower left', 'lower right', 'upper left', 'upper right']
quad_labels = {'lower left': 'SRV\ncloser,\nstronger', 'lower right': 'SRV\nfarther,\nstronger',
               'upper left': 'SRV\ncloser,\nweaker', 'upper right': 'SRV\nfarther,\nweaker'}

## ------------------------------------------------------------ maps (d-f)
dem_cmap = 'grey'
dem_shading = True
dem_transparency = 60            # % of white mixed in (Figure 4: 0-25; the zoom maps used 40)
water_color = 'whitesmoke'
basin_outline = '0.6p,#00696B'      # valley outline: same colour as the contours, thinner than before (was 1p,black)
contour_levels = [0.5, 1, 2, 3, 4]    # km
contour_pen = '0.5p,#00696B'     # thin, dark teal (so it does not clash with the black symbol outlines)
contour_annot = 1                # label the contours? 1 = yes, 0 = no
contour_grid_step = 0.01         # deg, bin size of the ifile for the contours
map_width_cm = 9
map_frame_thresh = 0.2           # fraction of dark pixels that marks a column / row of the map frame (finds the frame in the png)
symbol_size = '0.4c'
symbol_pen = '0.7p,black'
symbol_transparency = 0
context_color = '#999999'        # the stations that are not shown
context_size = '0.1c'
context_transparency = 30
star_color = 'yellow'
star_size = '0.6c'
star_pen_width = '0.8p'
star_pen_color = 'black'
scale_pos = 'jBR+o0.35c/0.8c+w25'          # scale bar (25 km)
fs_map_ticks = 19
fs_scale = 19
label_depth = False              # write the depth (km) next to every shown station
label_fs = '6p'

## ------------------------------------------------------------ figure (inches)
fig_width_in = 19.5
left_in = 2.4                    # room for the y labels and arrows
right_in = 2.0                   # room for the colour bar
col_gap_in = 0.45
top_in = 0.85
strip_h_in = 3.0
gap1_in = 2.15                   # between the density panels and the strip plots (arrows, x labels, counts)
gap2_in = 1.55                   # between the strip plots and the maps (quadrant names, panel letters)
bottom_in = 0.7                  # room for the legend, right under the lowest map label
legend_y_in = 0.15               # bottom of the legend above the lower edge of the figure (raise to move it up)
cbar_w_in = 0.22
cbar_x_in = 0.35
cbar_h_frac = 0.75               # as a fraction of the height of the density panels
fs_title = 28
fs_panel_letter = 32
fs_ticks = 20
fs_label = 22
fs_legend = 18
fs_cbar_ticks = 20
fs_im_label = 22
panel_letters = ('a)', 'b)', 'c)', 'd)', 'e)', 'f)')
bar_alpha = 0.9

quad_names = {'lower left': (-1, -1), 'upper left': (-1, 1), 'lower right': (1, -1), 'upper right': (1, 1)}


def gmt_color(c):
    """'#RRGGBB' -> 'r/g/b' (what GMT pens and fills take); anything else is passed through."""
    if isinstance(c, str) and c.startswith('#') and len(c) == 7:
        return '/'.join(str(int(c[k:k + 2], 16)) for k in (1, 3, 5))
    return c


def load_cmap(spec):
    """Matplotlib colormap from a matplotlib name or from a GMT .cpt file with RGB lines 'z0 r/g/b z1 r/g/b'."""
    if not (isinstance(spec, str) and spec.lower().endswith('.cpt')):
        return plt.get_cmap(spec)
    i_seg = []
    for i_line in open(spec):
        i_s = i_line.strip()
        if not i_s or i_s[0] in '#BFN':
            continue
        i_f = i_s.replace('/', ' ').split()
        if len(i_f) < 8:
            raise ValueError(f'{spec}: only RGB .cpt files with lines "z0 r/g/b z1 r/g/b" are read here; '
                             'use a matplotlib colormap name instead')
        i_seg.append([float(i_v) for i_v in i_f[:8]])
    i_seg = np.array(i_seg)
    i_z0, i_z1 = i_seg[0, 0], i_seg[-1, 4]
    i_pos = list((i_seg[:, 0] - i_z0) / (i_z1 - i_z0)) + [1.0]
    i_col = [tuple(i_seg[k, 1:4] / 255) for k in range(len(i_seg))] + [tuple(i_seg[-1, 5:8] / 255)]
    return LinearSegmentedColormap.from_list('cpt', list(zip(i_pos, i_col)))


def write_cpt(cmap, vmin, vmax, path, n=256):
    """GMT colour table of a matplotlib colormap, over vmin ... vmax (so the maps and the colour bars match)."""
    i_z = np.linspace(vmin, vmax, n + 1)
    with open(path, 'w') as i_f:
        for i_k in range(n):
            i_c0 = '/'.join(str(int(round(v * 255))) for v in cmap(i_k / n)[:3])
            i_c1 = '/'.join(str(int(round(v * 255))) for v in cmap((i_k + 1) / n)[:3])
            i_f.write(f'{i_z[i_k]:.8g} {i_c0} {i_z[i_k + 1]:.8g} {i_c1}\n')
        i_f.write('B ' + '/'.join(str(int(round(v * 255))) for v in cmap(0.0)[:3]) + '\n')
        i_f.write('F ' + '/'.join(str(int(round(v * 255))) for v in cmap(1.0)[:3]) + '\n')
        i_f.write('N 128/128/128\n')


def im_label(i_im):
    """'pgv' -> 'PGV'; 'f2_fas' -> 'FAS 0.2 Hz'."""
    i_m = re.match(r'f(\d+)_fas$', i_im)
    return f'FAS {int(i_m.group(1)) * fas_hz_per_index:g} Hz' if i_m else i_im.upper()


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


def kde_2d(px, py, gx, gy, bw='scott'):
    """Gaussian kernel density of the points (px, py) on the grid (gx, gy); same estimator as scipy's gaussian_kde."""
    i_n = len(px)
    i_pts = np.vstack([px, py])
    i_factor = i_n ** (-1.0 / 6.0) if bw == 'scott' else float(bw)       # Scott's rule for 2 dimensions
    i_cov = np.cov(i_pts) * i_factor ** 2
    i_inv = np.linalg.inv(i_cov)
    i_norm = 1.0 / (2 * np.pi * np.sqrt(np.linalg.det(i_cov)) * i_n)
    i_gx, i_gy = np.meshgrid(gx, gy)
    i_dx = i_gx.ravel()[:, None] - px[None, :]
    i_dy = i_gy.ravel()[:, None] - py[None, :]
    i_q = i_inv[0, 0] * i_dx ** 2 + 2 * i_inv[0, 1] * i_dx * i_dy + i_inv[1, 1] * i_dy ** 2
    return (np.exp(-0.5 * i_q).sum(axis=1) * i_norm).reshape(i_gx.shape)


# %%
##### READ THE DATA THAT DOES NOT DEPEND ON THE INTENSITY MEASURE: stations, basin depth at the stations, contours

events = pd.read_csv(events_file)
Path(panel_dir).mkdir(parents=True, exist_ok=True)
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

raw = {}                         # all the stations of each event with their basin depth (km)
contour_da = {}                  # basin depth (km) of the ifile on a regular grid, for the contours of the maps
for i_folder, i_title, i_idx, i_reg in events_plot:
    i_df = pd.read_csv(f'{resrat_dir}/{i_folder}/{model}_res_ff.csv')
    i_kx = np.cos(np.radians(float(i_df['st_lat'].mean()))) * 111.195          # km per degree of longitude (latitude: 111.195)
    i_zst = np.zeros(len(i_df))
    for i_k, (i_lo, i_la) in enumerate(zip(i_df['st_lon'].values, i_df['st_lat'].values)):
        i_sel = (np.abs(i_if[:, 0] - i_lo) < 0.2) & (np.abs(i_if[:, 1] - i_la) < 0.2)       # only the ifile points close by
        i_p = i_if[i_sel]
        if len(i_p) <= ifile_k:
            continue
        i_d2 = ((i_p[:, 0] - i_lo) * i_kx) ** 2 + ((i_p[:, 1] - i_la) * 111.195) ** 2
        i_nn = np.argpartition(i_d2, ifile_k)[:ifile_k]
        if np.sqrt(i_d2[i_nn].min()) > ifile_max_dist_km:
            continue
        i_w = 1.0 / (i_d2[i_nn] + 1e-6)
        i_zst[i_k] = np.sum(i_w * i_p[i_nn, 2]) / np.sum(i_w) / 1000.0          # m -> km
    i_df['depth_km'] = i_zst
    raw[i_folder] = i_df
    i_lon_e = np.arange(i_reg[0], i_reg[1] + contour_grid_step, contour_grid_step)
    i_lat_e = np.arange(i_reg[2], i_reg[3] + contour_grid_step, contour_grid_step)
    i_in = (i_if[:, 0] >= i_reg[0]) & (i_if[:, 0] <= i_reg[1]) & (i_if[:, 1] >= i_reg[2]) & (i_if[:, 1] <= i_reg[3])
    i_sum, _, _ = np.histogram2d(i_if[i_in, 1], i_if[i_in, 0], bins=[i_lat_e, i_lon_e], weights=i_if[i_in, 2])
    i_cnt, _, _ = np.histogram2d(i_if[i_in, 1], i_if[i_in, 0], bins=[i_lat_e, i_lon_e])
    contour_da[i_folder] = xr.DataArray(i_sum / np.maximum(i_cnt, 1) / 1000.0,
                                        coords={'lat': 0.5 * (i_lat_e[1:] + i_lat_e[:-1]), 'lon': 0.5 * (i_lon_e[1:] + i_lon_e[:-1])},
                                        dims=('lat', 'lon'))
    i_v = i_df.loc[i_df['location'] == groups[0], 'depth_km']
    print(f"{i_title}: basin depth at the valley stations: median {i_v.median():.2f} km, range {i_v.min():.2f} - {i_v.max():.2f}; "
          f"{int((i_df['depth_km'] > 0).sum())} of {len(i_df)} stations have a depth > 0")
del i_if

i_vv = np.concatenate([d.loc[d['location'] == groups[0], 'depth_km'].values for d in raw.values()])
vmax_z = float(np.ceil(np.nanpercentile(i_vv, 98) / 0.5) * 0.5) if depth_vmax == 'auto' else float(depth_vmax)
vmax_z = max(vmax_z, depth_vmin + 0.5)
z_top = float(max(d['depth_km'].max() for d in raw.values())) * 1.08
depth_cm = load_cmap(depth_cmap)
if depth_reverse:
    depth_cm = depth_cm.reversed()
depth_cpt = f'{panel_dir}/_depth.cpt'
write_cpt(depth_cm, depth_vmin, vmax_z, depth_cpt)
print(f'colour scale of the depth: {depth_vmin} - {vmax_z} km')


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
    # %%
    ##### RESIDUAL DIFFERENCES OF THE INTENSITY MEASURE, AND THE QUADRANT OF EVERY STATION

    col_model = f'{im}_{model}_res'
    col_cvm = f'{im}_{cvm_tag}_res'
    data = {}
    for i_folder, i_title, i_idx, i_reg in events_plot:
        i_df = raw[i_folder]
        for i_col in (col_model, col_cvm, 'location', 'st_lon', 'st_lat'):
            if i_col not in i_df.columns:
                raise KeyError(f"column '{i_col}' not in the flatfile of {i_folder}; columns that contain '{im}': "
                               f"{[c for c in i_df.columns if im in c]}")
        i_df = i_df[['st_lon', 'st_lat', 'location', 'depth_km', col_model, col_cvm]].copy()
        i_df['x'] = np.abs(i_df[col_model]) - np.abs(i_df[col_cvm])
        i_df['y'] = i_df[col_model] - i_df[col_cvm]
        i_df = i_df[np.isfinite(i_df['x'].values) & np.isfinite(i_df['y'].values)].reset_index(drop=True)
        i_df['quad'] = ''
        for i_q, (i_sx, i_sy) in quad_names.items():
            i_df.loc[(np.sign(i_df['x']) == i_sx) & (np.sign(i_df['y']) == i_sy), 'quad'] = i_q
        data[i_folder] = i_df
        print(f"{i_title} ({im}): {len(i_df)} stations; quadrants: " + ', '.join(f"{q} {int((i_df['quad'] == q).sum())}" for q in quad_names))

    i_max = max(max(np.abs(d['x']).max(), np.abs(d['y']).max()) for d in data.values())
    L = float(np.ceil(i_max * 1.05 / lim_step) * lim_step) if lim == 'auto' else float(lim)
    i_out = int(sum(((np.abs(d['x']) > L) | (np.abs(d['y']) > L)).sum() for d in data.values()))
    if i_out:
        print(f'WARNING: {i_out} stations fall outside the +/- {L} axes (increase lim)')
    grid = np.linspace(-L, L, kde_grid)


    # %%
    ##### MAPS (PyGMT) OF THE STATIONS OF quad_show: one per event

    i_shown = []
    for i_folder, i_title, i_idx, i_reg in events_plot:
        i_df = data[i_folder]
        i_m = i_df['quad'].isin(quad_show)
        if not show_mountain_on_map:
            i_m &= i_df['location'] != groups[1]
        i_sub = i_df[i_m].copy()
        i_sub.insert(0, 'event', i_title)
        i_shown.append(i_sub)
        print(f"{i_title}: {len(i_sub)} stations in {quad_show}; median basin depth {i_sub['depth_km'].median():.2f} km; "
              f"{int((i_sub['depth_km'] > 0).sum())} with depth > 0")
    i_shown = pd.concat(i_shown)
    i_shown[['event', 'st_lon', 'st_lat', 'location', 'quad', 'x', 'y', 'depth_km']].sort_values(['event', 'depth_km']).to_csv(
        f'{panel_dir}/{out_name}_stations.csv', index=False)

    if make_maps:
        i_gmt_font = {'FONT_ANNOT_PRIMARY': f'{fs_map_ticks}p', 'FONT_ANNOT_SECONDARY': f'{fs_map_ticks}p',
                      'FONT_LABEL': f'{fs_map_ticks}p'}
        for i_folder, i_title, i_idx, i_reg in events_plot:
            i_df = data[i_folder]
            i_sub = i_shown[i_shown['event'] == i_title]
            ## latitude labels: left of the first map; right of the last map if its latitudes differ; none otherwise (no overlap)
            i_c = [e[0] for e in events_plot].index(i_folder)
            i_side = 'WSne' if i_c == 0 else ('wSnE' if (i_c == len(events_plot) - 1 and i_reg[2:] != events_plot[0][3][2:]) else 'wSne')
            fig = pygmt.Figure()
            with pygmt.config(**i_gmt_font):
                fig.basemap(region=i_reg, projection=f'M0/0/{map_width_cm}c', frame=[i_side, 'xa0.5f0.25', 'ya0.5f0.25'])
                fig.grdimage('@earth_relief_03s', cmap=dem_cmap, shading=dem_shading, transparency=dem_transparency)
                fig.coast(water=water_color)
                fig.grdcontour(grid=contour_da[i_folder], levels=contour_levels, pen=contour_pen,
                               annotation=(contour_levels if contour_annot else None))
                for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
                    fig.plot(x=i_x, y=i_y, pen=basin_outline)
                ## context: all the stations, small and grey
                fig.plot(x=i_df['st_lon'], y=i_df['st_lat'], style=f'c{context_size}', fill=gmt_color(context_color),
                         transparency=context_transparency)
                ## the shown stations: shape = group, fill = basin depth
                for i_group, i_sym in zip(groups, group_symbols):
                    i_g = i_sub[i_sub['location'] == i_group]
                    if len(i_g) == 0:
                        continue
                    fig.plot(x=i_g['st_lon'], y=i_g['st_lat'], style=f'{i_sym}{symbol_size}', fill=i_g['depth_km'], cmap=depth_cpt,
                             pen=symbol_pen, transparency=symbol_transparency)
                    if label_depth:
                        fig.text(x=i_g['st_lon'], y=i_g['st_lat'], text=[f'{i_z:.1f}' for i_z in i_g['depth_km']], font=label_fs,
                                 justify='LM', offset='0.22c/0c')
                fig.plot(x=events['longitude'][i_idx], y=events['latitude'][i_idx], style=f'a{star_size}',
                         fill=gmt_color(star_color), pen=f'{star_pen_width},{gmt_color(star_pen_color)}')
            if scale_pos:
                with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_scale}p', FONT_LABEL=f'{fs_scale}p'):
                    fig.basemap(map_scale=scale_pos)
            fig.savefig(f'{panel_dir}/{out_name}_map_{i_folder}.png', dpi=dpi_maps)
        print('saved the maps')


    # %%
    ##### THE FIGURE

    n_col = len(events_plot)
    w_in = (fig_width_in - left_in - right_in - (n_col - 1) * col_gap_in) / n_col        # width of a panel
    kde_h_in = w_in                                                                         # square: equal axes
    map_frames = []                  # frame of each map in the png: x0, x1, y0, y1 (pixels, from the top left)
    if make_maps:
        i_imgs = [plt.imread(f'{panel_dir}/{out_name}_map_{e[0]}.png') for e in events_plot]
        for i_im in i_imgs:
            i_dark = (i_im[:, :, :3].mean(axis=2) < 0.3)
            i_cols = np.where(i_dark.mean(axis=0) > map_frame_thresh)[0]
            i_rows = np.where(i_dark.mean(axis=1) > map_frame_thresh)[0]
            map_frames.append((i_cols.min(), i_cols.max(), i_rows.min(), i_rows.max()))
        ## each map is scaled so that its FRAME is as wide as the density panel above it
        map_scale_in = [w_in / (f[1] - f[0]) for f in map_frames]                           # inches per pixel
        map_h_in = max((f[3] - f[2]) * k for f, k in zip(map_frames, map_scale_in))        # height of the frame
        map_lab_h_in = max((i_im.shape[0] - f[3]) * k for i_im, f, k in zip(i_imgs, map_frames, map_scale_in))   # tick labels below
    else:
        i_imgs, map_h_in, map_lab_h_in = None, 0.0, 0.0
    fig_h_in = top_in + kde_h_in + gap1_in + strip_h_in + gap2_in + map_h_in + map_lab_h_in + bottom_in
    y_kde = fig_h_in - top_in - kde_h_in
    y_strip = y_kde - gap1_in - strip_h_in
    y_map = y_strip - gap2_in - map_h_in

    fig = plt.figure(figsize=(fig_width_in, fig_h_in))
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)               # overlay in inches: letters, captions
    ov.set_xlim(0, fig_width_in)
    ov.set_ylim(0, fig_h_in)
    ov.axis('off')
    ov.patch.set_alpha(0)

    for i_c, (i_folder, i_title, i_idx, i_reg) in enumerate(events_plot):
        i_left = left_in + i_c * (w_in + col_gap_in)
        ij_k = fig.add_axes([i_left / fig_width_in, y_kde / fig_h_in, w_in / fig_width_in, kde_h_in / fig_h_in])
        ij_b = fig.add_axes([i_left / fig_width_in, y_strip / fig_h_in, w_in / fig_width_in, strip_h_in / fig_h_in])
        i_df = data[i_folder]

        ## ---------------- density and stations (a-c)
        ij_k.fill([0, L, L], [0, L, -L], color=unreachable_color, lw=0, zorder=0)
        ij_k.fill([0, -L, -L], [0, L, -L], color=unreachable_color, lw=0, zorder=0)
        ij_k.plot([-L, L], [-L, L], color=diag_color, lw=1, ls='--', zorder=1)
        ij_k.plot([-L, L], [L, -L], color=diag_color, lw=1, ls='--', zorder=1)
        ij_k.axhline(0, color='black', lw=1, zorder=1)
        ij_k.axvline(0, color='black', lw=1, zorder=1)
        i_gx, i_gy = np.meshgrid(grid, grid)
        for i_g, (i_group, i_cmap, i_col, i_mk) in enumerate(zip(groups, group_cmaps, group_colors, point_markers)):
            i_sub = i_df[i_df['location'] == i_group]
            if len(i_sub) >= 3 and np.linalg.matrix_rank(np.cov(np.vstack([i_sub['x'], i_sub['y']]))) == 2:
                i_dens = kde_2d(i_sub['x'].values, i_sub['y'].values, grid, grid, kde_bw)
                if mask_unreachable:
                    i_dens = np.where(np.abs(i_gy) >= np.abs(i_gx), i_dens, np.nan)
                i_lev = np.array(kde_levels) * np.nanmax(i_dens)
                if i_g == fill_group:
                    ij_k.contourf(i_gx, i_gy, i_dens, levels=np.r_[i_lev, np.nanmax(i_dens) * 1.001], cmap=i_cmap,
                                  alpha=fill_alpha, zorder=2)
                    ij_k.contour(i_gx, i_gy, i_dens, levels=i_lev, colors=i_col, linewidths=0.6, zorder=2)
                else:
                    ij_k.contour(i_gx, i_gy, i_dens, levels=i_lev, colors=i_col, linewidths=line_lw, zorder=3)
            ij_k.scatter(i_sub['x'], i_sub['y'], marker=i_mk, s=point_size, c=i_sub['depth_km'], cmap=depth_cm,
                         vmin=depth_vmin, vmax=vmax_z, alpha=point_alpha, edgecolor=i_col, linewidth=point_edge_lw, zorder=4)
        ij_k.set_xlim(-L, L)
        ij_k.set_ylim(-L, L)
        ij_k.set_aspect('equal')
        ov.text(i_left + w_in / 2, y_kde + kde_h_in + 0.1, i_title, ha='center', va='bottom', fontsize=fs_title)
        ov.text(i_left, y_kde + kde_h_in + 0.1, panel_letters[i_c], ha='left', va='bottom', fontsize=fs_panel_letter, fontweight='bold')
        ij_k.tick_params(labelsize=fs_ticks)
        ij_k.set_xlabel(x_label, fontsize=fs_label)
        if i_c == 0:
            ij_k.set_ylabel(y_label, fontsize=fs_label)
        else:
            ij_k.set_yticklabels([])
        add_direction_arrows(ij_k, i_c == 0)

        ## ---------------- basin depth of the stations of each quadrant (below the density)
        i_xpos = np.arange(len(quad_order))
        i_rng = np.random.default_rng(0)
        for i_g, (i_group, i_lab, i_col) in enumerate(zip(groups, group_labels, group_colors)):
            i_off = (i_g - 0.5) * 0.36
            for i_p, i_q in zip(i_xpos, quad_order):
                i_zz = i_df.loc[(i_df['location'] == i_group) & (i_df['quad'] == i_q), 'depth_km'].values
                if len(i_zz) == 0:
                    continue
                ij_b.scatter(i_p + i_off + (i_rng.random(len(i_zz)) - 0.5) * 2 * strip_jitter, i_zz, s=strip_size, color=i_col,
                             alpha=strip_alpha, edgecolor='black', linewidth=0.4, zorder=3)
                ij_b.plot([i_p + i_off - 0.14, i_p + i_off + 0.14], [np.median(i_zz)] * 2, color='black', lw=2.5, zorder=4)
                ij_b.text(i_p + i_off, 1.01, str(len(i_zz)), transform=ij_b.get_xaxis_transform(), ha='center', va='bottom',
                          fontsize=fs_quad_text)
        ij_b.set_ylim(0, z_top)
        ij_b.set_xlim(-0.6, len(quad_order) - 0.4)
        ij_b.set_xticks(i_xpos)
        ij_b.set_xticklabels([quad_labels[i_q] for i_q in quad_order], fontsize=fs_quad_ticks)
        ij_b.tick_params(axis='y', labelsize=fs_ticks)
        ij_b.set_axisbelow(True)
        ij_b.grid(axis='y', color='#DDDDDD', lw=1)
        for i_s in ('top', 'right'):
            ij_b.spines[i_s].set_visible(False)
        if i_c == 0:
            ij_b.set_ylabel(depth_label, fontsize=fs_label)
        else:
            ij_b.set_yticklabels([])

        ## ---------------- zoom map (d-f)
        if make_maps:
            i_f, i_k, i_im = map_frames[i_c], map_scale_in[i_c], i_imgs[i_c]
            i_top = y_map + map_h_in                                      # top of the frame (all the maps are aligned at the top)
            ij_m = fig.add_axes([(i_left - i_f[0] * i_k) / fig_width_in, (i_top - i_f[2] * i_k - i_im.shape[0] * i_k) / fig_h_in,
                                 i_im.shape[1] * i_k / fig_width_in, i_im.shape[0] * i_k / fig_h_in])
            ## white = transparent, so that the white margin of one map (tick labels) never covers its neighbour
            ij_m.imshow(np.dstack([i_im[:, :, :3], np.where((i_im[:, :, :3] >= 0.999).all(axis=2), 0.0, 1.0)]), aspect='auto')
            ij_m.axis('off')
            ov.text(i_left, y_map + map_h_in + 0.05, panel_letters[n_col + i_c], ha='left', va='bottom', fontsize=fs_panel_letter,
                    fontweight='bold')
            ov.text(i_left + w_in, y_map + map_h_in + 0.12, f"stations in: {', '.join(quad_show)}", ha='right', va='bottom',
                    fontsize=fs_label, color='0.35')

    ## colour bar of the basin depth (next to the density panels), legend at the bottom
    i_cax = fig.add_axes([(fig_width_in - right_in + cbar_x_in) / fig_width_in, (y_kde + kde_h_in * (1 - cbar_h_frac) / 2) / fig_h_in,
                          cbar_w_in / fig_width_in, kde_h_in * cbar_h_frac / fig_h_in])
    i_cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(depth_vmin, vmax_z), cmap=depth_cm), cax=i_cax)
    i_cb.set_label(depth_label, fontsize=fs_label)
    i_cb.ax.tick_params(labelsize=fs_cbar_ticks)
    i_handles = [plt.Rectangle((0, 0), 1, 1, facecolor=i_col, edgecolor='black', alpha=bar_alpha, label=i_lab)
                 for i_lab, i_col in zip(group_labels, group_colors)]
    if make_maps:
        i_handles += [plt.Line2D([], [], marker='*', ls='', ms=14, color=star_color, markeredgecolor=star_pen_color, label='epicenter'),
                      plt.Line2D([], [], color=contour_pen.split(',')[-1], lw=1.2, label='basin depth contours (km)'),
                      plt.Line2D([], [], marker='o', ls='', ms=4, color=context_color, label='other stations')]
    fig.legend(handles=i_handles, loc='lower center', ncol=len(i_handles), fontsize=fs_legend, frameon=False,
               bbox_to_anchor=(0.5, legend_y_in / fig_h_in), borderaxespad=0)
    if show_im_label:
        ov.text(fig_width_in - 0.1, fig_h_in - 0.1, im_label(im), ha='right', va='top', fontsize=fs_im_label)
    fig.savefig(f'{out_dir}/{out_name}.png', dpi=dpi)
    fig.savefig(f'{out_dir}/{out_name}.pdf', dpi=dpi)
    print(f'saved {out_dir}/{out_name}.png and .pdf')

    plt.close('all')
