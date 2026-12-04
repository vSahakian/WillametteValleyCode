#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 2026

SUPPLEMENT version of Figure 5 (Figure5.py): the same figure, one per intensity measure (maps of the residual differences with violin plots, one figure per intensity measure).
The figures are saved as <script_name>_<intensity measure> (e.g. Supplement_DeltaMaps_pgv.png) in <main_dir>/figures/supplement/DeltaMaps/,
and the intensity measure is written at the top right of each figure. Everything else is as in Figure5.py.
---------------------------------------------------------------------------------------------------

Figure 5: maps of the residual differences between the SRV model and the USGS CVM at the stations of the three
earthquakes, and the valley / mountain violin plots below each map.

    delta_s = ln(obs) - ln(syn_SRV)       delta_c = ln(obs) - ln(syn_CVM)

    a-c (top)     delta_abs  = |delta_s| - |delta_c|     < 0 : SRV closer to the observation, > 0 : CVM closer
    d-f (bottom)  delta_sign =  delta_s  -  delta_c      < 0 : SRV simulation stronger (= ln(syn_CVM/syn_SRV)), > 0 : CVM stronger

One colour bar per row on the right (a-c, d-f) with arrows that say what the negative / positive direction means, the same
arrows on the y axis of every violin plot, and one basin depth colour bar at the bottom. Every colour scale is a parameter
(one colormap per row), and so are the depth colour bar (colormap, range, ticks, size, position), the DEM lightness, the
stations, the star and the violins.

Replaces figure4_deltaAbs.py and figure4_deltaSign.py.

Colormaps: any matplotlib name ('RdBu_r', 'PuOr_r', 'coolwarm', 'viridis', ...) or the path of a GMT .cpt file with RGB
lines ('z0 r/g/b z1 r/g/b'). The maps (PyGMT) and the colour bars (matplotlib) are made from the same colours.

Inputs: the flatfiles '<model>_res_ff.csv' of each event (columns 'st_lon', 'st_lat', 'location' = in_valley / out_valley,
and the residuals of the model and of the USGS CVM for each intensity measure), the ifile, the valley outline, the event
catalog. Needs: pandas, numpy, pygmt, xarray, shapely, matplotlib. Run the whole script (python Supplement_DeltaMaps.py).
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
out_dir = f'{fig_dir}/supplement/F5DeltaMaps'          # all the figures of this script are saved here
script_name = 'Supplement_F5DeltaMaps'                 # the files are called <script_name>_<intensity measure>
panel_dir = f'{out_dir}/panels'                                              # the single maps and colour tables are kept here

events_file = f'{main_dir}/observed_data/event_catalog_valevents.csv'        # 0 Scotts Mills, 1 Salem, 2 Springfield
poly_outer_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_outer.csv'
poly_inner1_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner1.csv'
poly_inner2_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner2.csv'
#resrat_dir = f'{main_dir}/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv
resrat_dir = f'{main_dir}/revisions/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv

ifile_basin = f'{main_dir}/ifiles/ifile_latlon_srv.txt'                      # basin depth of the model (lon, lat, depth in m)
basin_cpt_file = f'{main_dir}/figures/ims_maps/Olive-3D_1.cpt'              # his basin depth colour table (used if basin_cmap = None)

## ------------------------------------------------------------ what to plot
## Order of the columns of the figure: (folder in resrat_dir, title, index in the event catalog)
events_plot = [('salem', 'Salem', 1),
               ('scottsmills', 'Scotts Mills', 0),
               ('springfield', 'Springfield', 2)]
model = 'srv_1d'                 # prefix of the flatfile and of its columns: eugspe_1d, eugspe_sm, srv_1d, srv_sm
cvm_tag = 'steph'                # how the USGS CVM is called in the flatfile columns
ims = 'auto'                     # 'auto' = every intensity measure with the residuals of the model and of the CVM in the flatfile,
                                 # or a list such as ['pgv', 'f2_fas', 'f3_fas']
show_im_label = True             # write the intensity measure at the top right of the figure
fas_hz_per_index = 0.1           # label of fN_fas = N * this (Hz): f2_fas -> 'FAS 0.2 Hz'

make_maps = True
make_combined = True             # needs the maps saved
dpi_maps = 300
dpi_combined = 300

## ------------------------------------------------------------ the two metrics (row 1: delta_abs, row 2: delta_sign)
metric_names = ['delta_abs', 'delta_sign']
metric_cmap = ['PiYG_r', 'PuOr_r']      # one colormap per row (matplotlib name or .cpt file). RdBu_r: blue = low, red = high
metric_lim = ['auto', 'auto']           # symmetric colour limit: 'auto' = 98th percentile of |value| (all events), or a number
metric_lim_step = [0.25, 0.25]          # 'auto' is rounded up to a multiple of this
metric_label = [r'$|\delta_{SRV}| - |\delta_{CVM}|$', r'$\delta_{SRV} - \delta_{CVM}$']      # colour bar and violin y label
metric_neg_text = ['SRV closer', 'SRV stronger']        # what the negative direction means (arrow label)
metric_pos_text = ['CVM closer', 'CVM stronger']        # what the positive direction means
ref_value = 0.0                                          # where the dashed reference line of the violins is drawn


def quantity(i_metric, res_model, res_cvm):
    """res_* = ln(obs) - ln(syn) at each station."""
    if i_metric == 0:
        return np.abs(res_model) - np.abs(res_cvm)       # < 0: SRV closer to the observation
    return res_model - res_cvm                           # < 0: SRV stronger = ln(syn_CVM / syn_SRV)


## ------------------------------------------------------------ stations on the maps
station_symbol = 't'             # GMT symbol: t triangle, c circle, d diamond, s square
station_size = '0.65c'
station_transparency = 15        # %
station_pen = '0.5p,black'
station_sort = True              # plot the stations with the largest |value| last, so they stay visible

## ------------------------------------------------------------ basin depth (colours on the maps and its colour bar)
basin_cmap = None                # None = his colour table (basin_cpt_file); or a matplotlib name / .cpt file
basin_reverse = False
basin_series = (0, 5000)         # m, range of the colours and of the colour bar
basin_grid_step = 0.005          # deg, the ifile is averaged on this grid for the map (0.005 deg = about 0.5 km)
basin_transparency = 20          # %
basin_outline = '1p,black'
depth_label = 'Basin depth (m)'
depth_tick_step = 1000           # m, ticks of the colour bar
depth_cbar_rect_in = None        # [x, y, width, height] in inches from the bottom left of the figure; None = centered at the
                                 # bottom, 6 x 0.22 in. Width > height = horizontal, width < height = vertical.

## ------------------------------------------------------------ DEM (background topography)
dem_cmap = 'grey'
dem_shading = True               # True = GMT default shading. A string like '+a-45+nt0.8+m0' = weaker hillshade
dem_transparency = 55            # % of white mixed in. 0 = the original, 100 = no DEM. (Figure 4 used 0-25)
water_color = 'whitesmoke'

## ------------------------------------------------------------ earthquake star
star_color = 'yellow'
star_size = '1.2c'
star_pen_width = '1p'
star_pen_color = 'black'

## ------------------------------------------------------------ map extent, fonts, extras (sizes are for the 10 cm map)
region = [-124.19, -121.51, 43.4, 46.1]
map_width_cm = 10
fs_map_ticks = 20
rose_pos = 'jTL+o0.3c+w1.4c+f1+l'        # north arrow, inside the map. None = no arrow
scale_pos = 'jBR+o0.4c/0.5c+w50'         # scale bar (50 km), inside the map. None = no scale bar
fs_rose = 10
fs_scale = 18

## ------------------------------------------------------------ violin plots
violin_groups = ['in_valley', 'out_valley']                  # values of the 'location' column
violin_labels = ['Valley\nStations', 'Mountain\nStations']
violin_colors = ['#4C72B0', '#DD8452']                       # fill (his seaborn colours)
violin_alpha = 0.85
violin_edge_color = 'black'
violin_edge_lw = 1.0
violin_width = 0.85                                          # 1 = neighbouring violins touch
violin_bw = None                                             # kernel width: None = automatic, or a number (larger = smoother)
violin_inner = 'box'                                         # 'box' (median + quartiles + range), 'median', or None
violin_inner_color = 'black'
violin_points = True                                         # the individual stations, on top
violin_point_size = 14
violin_point_alpha = 0.6
violin_point_color = 'black'
violin_point_jitter = 0.08
violin_show_n = True                                         # N stations below each label
violin_ylim_symmetric = True                                 # same +/- range in the three panels of a row (0 in the middle)
violin_ylim = [None, None]                                   # per row: None = from the data, or (low, high)
ref_line_color = 'magenta'
ref_line_lw = 2
ref_line_style = '--'
violin_xlabel = 'Stations Location'

## ------------------------------------------------------------ arrows (colour bars and violin y axes)
arrow_color = '#333333'
arrow_lw = 1.6
fs_arrow = 15                    # colour bar arrow labels
fs_arrow_violin = 12             # violin arrow labels

## ------------------------------------------------------------ combined figure (inches)
fig_width_in = 16.0
col_gap_in = 0.25
right_in = 2.5                   # room on the right for the metric colour bars (colour bar, ticks, label, arrows)
top_in = 0.85                    # room for the titles
map_violin_gap_in = 0.12
block_gap_in = 0.55              # between the violin x label of a row and the panel letters of the next row
violin_h_in = 3.0                # height of the violin axes
violin_bottom_in = 1.25          # room below them (labels, x label)
violin_left_first_in = 1.8       # room left of the violin axes of the first column (ticks, arrows, label)
violin_left_other_in = 1.35      # ... of the other columns (ticks, arrows)
violin_right_in = 0.2
violin_arrow_offset_in = 0.78    # distance from the violin axis to its arrows
violin_text_offset_in = 0.98     # ... to the arrow labels
violin_label_offset_in = 1.45    # ... to the y label (first column only)
cbar_w_in = 0.22
cbar_x_in = 0.2                  # colour bar position from the left edge of the right margin
cbar_h_frac = 0.8                # colour bar height as a fraction of the map height
cbar_arrow_x_in = 1.75           # arrows of the colour bars: from the left edge of the right margin
cbar_text_gap_in = 0.12
bottom_in = 1.35                 # room under the last row for the depth colour bar
fs_title = 26
fs_panel_letter = 30
panel_letters = ('a)', 'b)', 'c)', 'd)', 'e)', 'f)')
fs_violin_ticks = 15
fs_violin_label = 18
fs_cbar_ticks = 16
fs_cbar_label = 20
fs_im_label = 22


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


def draw_violins(ax, vals_by_group):
    """Valley and mountain violins on ax (matplotlib only, no seaborn needed)."""
    for i_g, (i_vals, i_color) in enumerate(zip(vals_by_group, violin_colors)):
        i_pos = i_g + 1
        if len(i_vals) >= 2 and np.ptp(i_vals) > 0:
            i_vp = ax.violinplot([i_vals], positions=[i_pos], widths=violin_width, showextrema=False,
                                 bw_method=violin_bw)
            for i_body in i_vp['bodies']:
                i_body.set_facecolor(i_color)
                i_body.set_edgecolor(violin_edge_color)
                i_body.set_linewidth(violin_edge_lw)
                i_body.set_alpha(violin_alpha)
        if len(i_vals) >= 1 and violin_inner:
            i_q1, i_med, i_q3 = np.percentile(i_vals, [25, 50, 75])
            if violin_inner == 'box':
                ax.vlines(i_pos, i_vals.min(), i_vals.max(), color=violin_inner_color, lw=1.0, zorder=3)
                ax.vlines(i_pos, i_q1, i_q3, color=violin_inner_color, lw=6, zorder=3)
            ax.plot([i_pos], [i_med], 'o', color='white', ms=5, zorder=4)
        if len(i_vals) >= 1 and violin_points:
            i_jit = (np.random.default_rng(0).random(len(i_vals)) - 0.5) * 2 * violin_point_jitter
            ax.scatter(i_pos + i_jit, i_vals, s=violin_point_size, color=violin_point_color,
                       alpha=violin_point_alpha, lw=0, zorder=5)


def add_arrows_vertical(ax, x_arrow, x_text, y_mid, y_half, neg_text, pos_text, fs, ha, va_rot=90):
    """Two arrows along a vertical axis (data coordinates of ax): down = negative direction, up = positive direction."""
    i_kw = dict(annotation_clip=False, arrowprops=dict(arrowstyle='-|>', color=arrow_color, lw=arrow_lw,
                                                       shrinkA=0, shrinkB=0))
    for i_s, i_text in ((-1, neg_text), (1, pos_text)):
        i_y0, i_y1 = y_mid + i_s * 0.06 * y_half, y_mid + i_s * 0.94 * y_half
        ax.annotate('', xy=(x_arrow, i_y1), xytext=(x_arrow, i_y0), **i_kw)
        ax.text(x_text, (i_y0 + i_y1) / 2, i_text, rotation=va_rot, ha=ha, va='center', fontsize=fs,
                color=arrow_color, clip_on=False)


# %%
##### READ THE DATA THAT DOES NOT DEPEND ON THE INTENSITY MEASURE

events = pd.read_csv(events_file)
Path(panel_dir).mkdir(parents=True, exist_ok=True)

## Valley outline: outer polygon with two holes
i_outer = pd.read_csv(poly_outer_file)
i_in1 = pd.read_csv(poly_inner1_file)
i_in2 = pd.read_csv(poly_inner2_file)
full_poly = Polygon(np.c_[i_outer['wv_poly_lons'], i_outer['wv_poly_lats']],
                    [np.c_[i_in1['inner1_lon'], i_in1['inner1_lat']],
                     np.c_[i_in2['inner2_lon'], i_in2['inner2_lat']]])
xpn_m, ypn_m = full_poly.exterior.xy
xph1_m, yph1_m = full_poly.interiors[0].xy
xph2_m, yph2_m = full_poly.interiors[1].xy

## Basin depth of the ifile, averaged on a regular grid (m; NaN = no basin) and its colours
i_if = pd.read_csv(ifile_basin, sep=r'\s+', skiprows=1, header=None, usecols=[0, 1, 2]).values
i_lon_e = np.arange(region[0], region[1] + basin_grid_step, basin_grid_step)
i_lat_e = np.arange(region[2], region[3] + basin_grid_step, basin_grid_step)
i_in = (i_if[:, 0] >= region[0]) & (i_if[:, 0] <= region[1]) & (i_if[:, 1] >= region[2]) & (i_if[:, 1] <= region[3])
i_sum, _, _ = np.histogram2d(i_if[i_in, 1], i_if[i_in, 0], bins=[i_lat_e, i_lon_e], weights=i_if[i_in, 2])
i_cnt, _, _ = np.histogram2d(i_if[i_in, 1], i_if[i_in, 0], bins=[i_lat_e, i_lon_e])
i_mean = i_sum / np.maximum(i_cnt, 1)
i_mean[(i_cnt == 0) | (i_mean <= 0)] = np.nan
basin_da = xr.DataArray(i_mean, coords={'lat': 0.5 * (i_lat_e[1:] + i_lat_e[:-1]), 'lon': 0.5 * (i_lon_e[1:] + i_lon_e[:-1])},
                        dims=('lat', 'lon'))
del i_if
basin_cm = load_cmap(basin_cmap if basin_cmap else basin_cpt_file)
if basin_reverse:
    basin_cm = basin_cm.reversed()
basin_cpt_path = f'{panel_dir}/_basin_depth.cpt'
write_cpt(basin_cm, basin_series[0], basin_series[1], basin_cpt_path)
metric_cm = [load_cmap(i_c) for i_c in metric_cmap]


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
    ##### RESIDUAL DIFFERENCES OF THE INTENSITY MEASURE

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
        for i_m, i_name in enumerate(metric_names):
            i_df[i_name] = quantity(i_m, i_df[col_model].values, i_df[col_cvm].values)
        i_ok = np.all(np.isfinite(i_df[metric_names].values), axis=1)
        if (~i_ok).any():
            print(f'{i_title}: {(~i_ok).sum()} stations with a non finite value dropped')
        data[i_folder] = i_df[i_ok].reset_index(drop=True)
        print(f"{i_title} ({im}): {len(data[i_folder])} stations, "
              f"{(data[i_folder]['location'] == violin_groups[0]).sum()} in the valley; medians "
              + ', '.join(f"{n} {data[i_folder][n].median():.3f}" for n in metric_names))

    ## Colour limits (symmetric) and violin ranges, shared by the three events of a row
    lims, ylims = [], []
    for i_m, i_name in enumerate(metric_names):
        i_all = np.concatenate([d[i_name].values for d in data.values()])
        if metric_lim[i_m] == 'auto':
            lims.append(float(np.ceil(np.percentile(np.abs(i_all), 98) / metric_lim_step[i_m]) * metric_lim_step[i_m]))
        else:
            lims.append(float(metric_lim[i_m]))
        if violin_ylim[i_m] is not None:
            ylims.append(tuple(violin_ylim[i_m]))
        else:
            i_pad = 0.05 * (i_all.max() - i_all.min())
            i_lo, i_hi = min(i_all.min(), ref_value) - i_pad, max(i_all.max(), ref_value) + i_pad
            if violin_ylim_symmetric:
                i_hi = max(abs(i_lo - ref_value), abs(i_hi - ref_value))
                i_lo, i_hi = ref_value - i_hi, ref_value + i_hi
            ylims.append((i_lo, i_hi))
        print(f'{i_name}: colour scale +/- {lims[-1]}')


    # %%
    ##### MAPS (PyGMT): one per event and metric

    if make_maps:
        i_gmt_font = {'FONT_ANNOT_PRIMARY': f'{fs_map_ticks}p', 'FONT_ANNOT_SECONDARY': f'{fs_map_ticks}p',
                      'FONT_LABEL': f'{fs_map_ticks}p', 'FORMAT_GEO_MAP': 'ddd'}
        for i_m, i_name in enumerate(metric_names):
            i_cpt = f'{panel_dir}/_{out_name}_{i_name}.cpt'
            write_cpt(metric_cm[i_m], -lims[i_m], lims[i_m], i_cpt)
            for i_folder, i_title, i_idx in events_plot:
                i_df = data[i_folder]
                if station_sort:
                    i_df = i_df.iloc[np.argsort(np.abs(i_df[i_name].values))]
                fig = pygmt.Figure()
                with pygmt.config(**i_gmt_font):
                    fig.basemap(region=region, projection=f'M0/0/{map_width_cm}c', frame=['WSne', 'xa1f0.25', 'ya1f0.25'])
                    fig.grdimage('@earth_relief_03s', cmap=dem_cmap, shading=dem_shading, transparency=dem_transparency)
                    for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
                        fig.plot(x=i_x, y=i_y, pen=basin_outline)
                    fig.grdimage(grid=basin_da, cmap=basin_cpt_path, nan_transparent=True, transparency=basin_transparency)
                    fig.coast(water=water_color)
                    fig.plot(x=i_df['st_lon'], y=i_df['st_lat'], style=f'{station_symbol}{station_size}', fill=i_df[i_name],
                             pen=station_pen, cmap=i_cpt, transparency=station_transparency)
                    fig.plot(x=events['longitude'][i_idx], y=events['latitude'][i_idx], style=f'a{star_size}',
                             fill=gmt_color(star_color), pen=f'{star_pen_width},{gmt_color(star_pen_color)}')
                with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_scale}p', FONT_ANNOT_SECONDARY=f'{fs_scale}p', FONT_LABEL=f'{fs_scale}p'):
                    if scale_pos:
                        fig.basemap(map_scale=scale_pos)
                with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_rose}p', FONT_ANNOT_SECONDARY=f'{fs_rose}p', FONT_LABEL=f'{fs_rose}p',
                                  FONT_TITLE=f'{fs_rose}p'):
                    if rose_pos:
                        fig.basemap(rose=rose_pos)
                fig.savefig(f'{panel_dir}/{out_name}_map_{i_name}_{i_folder}.png', dpi=dpi_maps)
        print(f'saved {len(metric_names) * len(events_plot)} maps in {panel_dir}')


    # %%
    ##### COMBINED FIGURE: rows = metrics, columns = events; map on top, violins below, colour bars on the right

    if make_combined:
        n_col, n_row = len(events_plot), len(metric_names)
        i_imgs = {(i_m, i_f): plt.imread(f'{panel_dir}/{out_name}_map_{i_n}_{i_f}.png')
                  for i_m, i_n in enumerate(metric_names) for i_f, _, _ in events_plot}
        col_w_in = (fig_width_in - right_in - (n_col - 1) * col_gap_in) / n_col
        i_im0 = i_imgs[(0, events_plot[0][0])]
        map_h_in = col_w_in * i_im0.shape[0] / i_im0.shape[1]
        block_h_in = map_h_in + map_violin_gap_in + violin_h_in + violin_bottom_in + block_gap_in
        fig_h_in = top_in + n_row * block_h_in + bottom_in

        cfig = plt.figure(figsize=(fig_width_in, fig_h_in))
        ov = cfig.add_axes([0, 0, 1, 1], zorder=10)          # overlay in inches: letters, titles, arrows
        ov.set_xlim(0, fig_width_in)
        ov.set_ylim(0, fig_h_in)
        ov.axis('off')
        ov.patch.set_alpha(0)

        for i_m, i_name in enumerate(metric_names):
            i_top = fig_h_in - top_in - i_m * block_h_in
            i_map_bot = i_top - map_h_in
            i_v_bot = i_map_bot - map_violin_gap_in - violin_h_in
            for i_c, (i_folder, i_title, i_idx) in enumerate(events_plot):
                i_left = i_c * (col_w_in + col_gap_in)
                ## map
                ij_map = cfig.add_axes([i_left / fig_width_in, i_map_bot / fig_h_in, col_w_in / fig_width_in, map_h_in / fig_h_in])
                ij_map.imshow(i_imgs[(i_m, i_folder)])
                ij_map.axis('off')
                ov.text(i_left, i_top + 0.02, panel_letters[i_m * n_col + i_c], ha='left', va='bottom', fontsize=fs_panel_letter,
                        fontweight='bold')
                if i_m == 0:
                    ov.text(i_left + col_w_in / 2, i_top + 0.02, i_title, ha='center', va='bottom', fontsize=fs_title)
                ## violins
                i_vl = violin_left_first_in if i_c == 0 else violin_left_other_in
                i_vw = col_w_in - i_vl - violin_right_in
                ij_v = cfig.add_axes([(i_left + i_vl) / fig_width_in, i_v_bot / fig_h_in, i_vw / fig_width_in, violin_h_in / fig_h_in])
                i_d = data[i_folder]
                draw_violins(ij_v, [i_d.loc[i_d['location'] == i_g, i_name].values for i_g in violin_groups])
                ij_v.axhline(ref_value, color=ref_line_color, lw=ref_line_lw, ls=ref_line_style, zorder=2)
                ij_v.set_xlim(0.4, len(violin_groups) + 0.6)
                ij_v.set_ylim(ylims[i_m])
                i_labels = []
                for i_g, i_lab in zip(violin_groups, violin_labels):
                    i_n = int((i_d['location'] == i_g).sum())
                    i_labels.append(f'{i_lab}\n(N = {i_n})' if violin_show_n else i_lab)
                ij_v.set_xticks(range(1, len(violin_groups) + 1))
                ij_v.set_xticklabels(i_labels, fontsize=fs_violin_ticks)
                ij_v.tick_params(axis='y', labelsize=fs_violin_ticks)
                ij_v.set_xlabel(violin_xlabel, fontsize=fs_violin_label)
                ij_v.set_facecolor('#EAEAF2')                       # same light background as his seaborn plots
                ij_v.grid(axis='y', color='white', lw=1.2)
                ij_v.set_axisbelow(True)
                for i_s in ij_v.spines.values():
                    i_s.set_visible(False)
                ## y label (first column) and the arrows (every violin panel), in inches from the axis
                i_x0 = i_left + i_vl
                i_ymid = i_v_bot + violin_h_in * (ref_value - ylims[i_m][0]) / (ylims[i_m][1] - ylims[i_m][0])
                i_half = 0.47 * violin_h_in
                add_arrows_vertical(ov, i_x0 - violin_arrow_offset_in, i_x0 - violin_text_offset_in, i_ymid, i_half,
                                    metric_neg_text[i_m], metric_pos_text[i_m], fs_arrow_violin, 'right')
                if i_c == 0:
                    ov.text(i_x0 - violin_label_offset_in, i_v_bot + violin_h_in / 2, metric_label[i_m], rotation=90,
                            ha='right', va='center', fontsize=fs_violin_label)
            ## colour bar of the metric, right of the maps, with the arrows
            i_cb_h = cbar_h_frac * map_h_in
            i_cb_bot = i_map_bot + (map_h_in - i_cb_h) / 2
            i_x_r = fig_width_in - right_in
            i_cax = cfig.add_axes([(i_x_r + cbar_x_in) / fig_width_in, i_cb_bot / fig_h_in, cbar_w_in / fig_width_in, i_cb_h / fig_h_in])
            i_cb = cfig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-lims[i_m], lims[i_m]), cmap=metric_cm[i_m]), cax=i_cax)
            i_cb.set_label(metric_label[i_m], fontsize=fs_cbar_label)
            i_cb.ax.tick_params(labelsize=fs_cbar_ticks)
            add_arrows_vertical(ov, i_x_r + cbar_arrow_x_in, i_x_r + cbar_arrow_x_in + cbar_text_gap_in + 0.1,
                                i_cb_bot + i_cb_h / 2, i_cb_h / 2, metric_neg_text[i_m], metric_pos_text[i_m], fs_arrow, 'left')

        ## basin depth colour bar
        if depth_cbar_rect_in is None:
            i_w_d, i_h_d = 6.0, 0.22
            i_rect = [(fig_width_in - right_in) / 2 - i_w_d / 2, 0.9, i_w_d, i_h_d]
        else:
            i_rect = list(depth_cbar_rect_in)
        i_hor = i_rect[2] >= i_rect[3]
        i_dax = cfig.add_axes([i_rect[0] / fig_width_in, i_rect[1] / fig_h_in, i_rect[2] / fig_width_in, i_rect[3] / fig_h_in])
        i_dcb = cfig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*basin_series), cmap=basin_cm), cax=i_dax,
                              orientation='horizontal' if i_hor else 'vertical')
        i_dcb.set_ticks(np.arange(basin_series[0], basin_series[1] + 1, depth_tick_step))
        i_dcb.set_label(depth_label, fontsize=fs_cbar_label)
        i_dcb.ax.tick_params(labelsize=fs_cbar_ticks)

        if show_im_label:
            ov.text(fig_width_in - 0.1, fig_h_in - 0.1, im_label(im), ha='right', va='top', fontsize=fs_im_label)
        cfig.savefig(f'{out_dir}/{out_name}.png', dpi=dpi_combined)
        cfig.savefig(f'{out_dir}/{out_name}.pdf', dpi=dpi_combined)
        print(f'saved {out_dir}/{out_name}.png and .pdf')

    plt.close('all')
