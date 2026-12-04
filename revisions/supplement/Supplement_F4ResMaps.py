#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 2026

SUPPLEMENT version of Figure 4 (Figure4.py): the same figure for the other four models, one figure per model:
    SRV SM, EugSpe 1D, EugSpe SM and the USGS CVM.
Maps of the residuals ln(observed) - ln(predicted) at the stations of the three earthquakes (rows = events) for the FAS bins
and PGV (columns = intensity measures), on top of the basin depth of the model. The figures are saved as
<out_base>/<model>/Supplement_F4ResMaps_<model>.png (and .pdf); the single maps are kept in <out_base>/<model>/panels.

Everything else (colours, sizes, layout, DEM, labels) is as in Figure4.py, so change the parameters in both.
    - the basin depth of the EugSpe models is the EugSpe ifile, of the SRV models the SRV ifile
    - the USGS CVM has no basin depth of this kind: its maps have the valley outline only, and no depth colour bar
      (put 'srv' instead of None for it in 'models' to draw the SRV basin depth anyway)

Inputs: <resrat_dir>/<event>/<model>_res_ff.csv (model = srv_sm, eugspe_1d, eugspe_sm, steph), the ifiles, the valley outline,
the event catalog. Needs: pandas, numpy, pygmt (+ GMT), xarray, shapely, matplotlib. Run the whole script.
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
out_base = f'{main_dir}/figures/revisions/supplement/F4ResMaps'            # one sub folder per model
script_name = 'Supplement_F4ResMaps'                                          # the files are called <script_name>_<model>

events_file = f'{main_dir}/observed_data/event_catalog_valevents.csv'        # 0 Scotts Mills, 1 Salem, 2 Springfield
poly_outer_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_outer.csv'
poly_inner1_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner1.csv'
poly_inner2_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner2.csv'
resrat_dir = f'{main_dir}/revisions/residual_ratio_analysis'                 # flatfiles with the new FAS bins
ifile_srv = f'{main_dir}/ifiles/ifile_latlon_srv.txt'                        # basin depth of the SRV models (lon, lat, depth in m)
ifile_eugspe = f'{main_dir}/ifiles/ifile_latlon_eugspe.txt'                  # basin depth of the EugSpe models
basin_cpt_file = f'{main_dir}/figures/ims_maps/Olive-3D_1.cpt'              # his basin depth colour table (used if basin_cmap = None)

## ------------------------------------------------------------ what to plot
## Rows of the figure: (folder in resrat_dir, title, index in the event catalog)
events_plot = [('salem', 'Salem', 1),
               ('scottsmills', 'Scotts Mills', 0),
               ('springfield', 'Springfield', 2)]
## Models, one figure each: (prefix of the flatfile and of its columns, title of the figure, basin depth: 'srv', 'eugspe' or None = no shading)
models = [('srv_sm', 'SRV SM', 'srv'),
          ('eugspe_1d', 'EugSpe 1D', 'eugspe'),
          ('eugspe_sm', 'EugSpe SM', 'eugspe'),
          ('steph', 'USGS CVM', None)]
## Columns of the figure: intensity measures of the flatfile (fN_fas = N * fas_hz_per_index Hz, or pgv)
ims = ['f3_fas', 'f5_fas', 'f7_fas', 'f9_fas', 'pgv']
fas_hz_per_index = 0.1
station_group = 'in_valley'      # value of the 'location' column to plot; None = all the stations
res_lim = 2.0                    # the residual colour scale is -res_lim ... +res_lim (as in his figure)
res_ticks = [-2, -1, 0, 1, 2]
res_label = 'Residuals (Observed - Predicted)'

## ------------------------------------------------------------ colours
res_cmap = 'RdBu_r'                 # Crameri vik: GMT built-in name (needs GMT >= 6.1; cork, roma, ... also work). Or a matplotlib name, or a .cpt file
res_cmap_reverse = False         # True flips it (vik: dark blue = low, dark red = high)
basin_cmap = None                # None = his colour table (basin_cpt_file); or a matplotlib name / .cpt file
basin_reverse = False
basin_series = (0, 5000)         # m
depth_tick_step = 1000
depth_label = 'Depth (m)'
basin_grid_step = 0.005          # deg, the ifile is averaged on this grid for the map
basin_transparency = 20          # %
basin_outline = '1p,black'
water_color = 'whitesmoke'

## ------------------------------------------------------------ DEM (background topography)
dem_cmap = 'grey'
dem_shading = True               # True = GMT default shading. A string like '+a-45+nt0.8+m0' = weaker hillshade
dem_transparency = 60            # % of white mixed in: 0 = his DEM, 100 = no DEM. Raise it to make the topography fainter

## ------------------------------------------------------------ stations, star
station_symbol = 't'
station_size = '0.65c'
station_transparency = 15        # %
station_pen = '0.5p,black'
station_sort = True              # plot the stations with the largest |residual| last, so they stay visible
star_color = 'yellow'
star_size = '1.2c'
star_pen = '1p,black'

## ------------------------------------------------------------ labelled stations (first column only): name -> (dlon, dlat) of the text
## relative to the station; a line joins the station and the text. Stations that are not in the flatfile are skipped.
label_stations = {'B028': (0.30, -0.10),
                  'ALVY': (0.30, -0.12)}
label_ha = {'B028': 'LM', 'ALVY': 'LM'}          # GMT justify of the text
label_line_pen = '0.8p,black'
label_columns = [0]              # columns of the figure that get the labels

## ------------------------------------------------------------ map extent, fonts, extras (sizes are for the 10 cm map)
region = [-123.65, -122.2, 43.8, 46.1]
map_width_cm = 10
frame_ticks = ['xa0.8f0.2', 'ya1f0.25']     # lon every 0.8 deg, lat every 1 deg (annotations), minor ticks
lat_labels_first_col_only = True   # latitude labels only on the left-most column
lon_labels_last_row_only = True    # longitude labels only under the bottom row
geo_format = 'ddd.x'             # tick label format: 'ddd.x' = -123.2, 'ddd.xx' = -123.20, 'ddd' = -123
fs_map_ticks = 38                # map tick labels (lon / lat)
fs_scale = 26
fs_label_station = 26
rose_pos = 'jTL+o0.3c+w1.4c+f1+l'
scale_pos = 'jBR+o0.4c/1.3c+w50'       # the second offset lifts the scale bar off the bottom edge
fs_rose = 10
dpi_maps = 300

## ------------------------------------------------------------ combined figure (inches)
fig_width_in = 14.0
left_in = 1.3                    # room on the left for the rotated event names and the latitude labels
right_in = 1.5                   # room for the residual colour bar
col_gap_in = 0.08
row_gap_in = 0.5                 # between rows (room for the letters)
top_in = 0.95                    # room above the first row (model title, letters / column titles)
row_title_x_in = 0.3             # x of the rotated event names (centre of the text), from the left edge of the figure
bottom_in = 1.5                  # room for the longitude labels and the basin depth colour bar
cbar_w_in = 0.25
cbar_x_in = 0.25                 # from the right edge of the last map
cbar_h_frac = 0.35               # fraction of the total figure height
depth_cbar_w_in = 5.0
depth_cbar_h_in = 0.25
depth_cbar_y_in = 0.55           # from the bottom of the figure
fs_model_title = 30              # model name at the top of the figure
fs_title = 22                    # column titles
fs_row_title = 32                # Salem / Scotts Mills / Springfield
fs_panel_letter = 22
fs_cbar_ticks = 22
fs_cbar_label = 24
panel_letters = 'abcdefghijklmnopqrstuvwxyz'


def gmt_color(c):
    """'#RRGGBB' -> 'r/g/b' (what GMT takes)."""
    if isinstance(c, str) and c.startswith('#') and len(c) == 7:
        return '/'.join(str(int(c[k:k + 2], 16)) for k in (1, 3, 5))
    return c


def load_cmap(spec):
    """Matplotlib colormap from a matplotlib name or from a GMT .cpt file with RGB lines 'z0 r/g/b z1 r/g/b'."""
    if not (isinstance(spec, str) and spec.lower().endswith('.cpt')):
        return plt.get_cmap(spec)
    def i_rgb(i_c):
        """'r/g/b', 'r g b' parts or '#RRGGBB' -> (r, g, b) in 0-255."""
        if i_c.startswith('#') and len(i_c) == 7:
            return [int(i_c[k:k + 2], 16) for k in (1, 3, 5)]
        i_p = i_c.split('/')
        if len(i_p) == 3:
            return [float(i_v) for i_v in i_p]
        raise ValueError(f'{spec}: colour {i_c!r} is not r/g/b or #RRGGBB (only these are read here)')
    i_seg = []
    for i_line in open(spec):
        i_s = i_line.strip()
        if not i_s or i_s[0] in '#BFN':
            continue
        i_f = i_s.split()
        if 4 <= len(i_f) <= 5:                               # z0 colour0 z1 colour1 [L/U/B label flag] (r/g/b or #RRGGBB)
            i_seg.append([float(i_f[0])] + i_rgb(i_f[1]) + [float(i_f[2])] + i_rgb(i_f[3]))
        elif len(i_f) >= 8:                                  # z0 r g b z1 r g b
            i_seg.append([float(i_v) for i_v in i_f[:8]])
        else:
            raise ValueError(f'{spec}: cannot read the line {i_s!r}')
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


def im_title(i_im):
    """'f3_fas' -> 'f = 0.3Hz'; 'pgv' -> 'PGV'."""
    i_m = re.match(r'f(\d+)_fas$', i_im)
    return f'f = {int(i_m.group(1)) * fas_hz_per_index:g}Hz' if i_m else i_im.upper()


# %%
##### READ THE DATA

events = pd.read_csv(events_file)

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

## Basin depth of the ifiles, averaged on a regular grid (m; NaN = no basin)
i_lon_e = np.arange(region[0], region[1] + basin_grid_step, basin_grid_step)
i_lat_e = np.arange(region[2], region[3] + basin_grid_step, basin_grid_step)
basin_das = {None: None}
for i_key, i_file in (('srv', ifile_srv), ('eugspe', ifile_eugspe)):
    i_if = pd.read_csv(i_file, sep=r'\s+', skiprows=1, header=None, usecols=[0, 1, 2]).values
    i_in = (i_if[:, 0] >= region[0]) & (i_if[:, 0] <= region[1]) & (i_if[:, 1] >= region[2]) & (i_if[:, 1] <= region[3])
    i_sum, _, _ = np.histogram2d(i_if[i_in, 1], i_if[i_in, 0], bins=[i_lat_e, i_lon_e], weights=i_if[i_in, 2])
    i_cnt, _, _ = np.histogram2d(i_if[i_in, 1], i_if[i_in, 0], bins=[i_lat_e, i_lon_e])
    i_mean = i_sum / np.maximum(i_cnt, 1)
    i_mean[(i_cnt == 0) | (i_mean <= 0)] = np.nan
    basin_das[i_key] = xr.DataArray(i_mean, coords={'lat': 0.5 * (i_lat_e[1:] + i_lat_e[:-1]), 'lon': 0.5 * (i_lon_e[1:] + i_lon_e[:-1])},
                                    dims=('lat', 'lon'))
    del i_if
basin_cm = load_cmap(basin_cmap if basin_cmap else basin_cpt_file)
if basin_reverse:
    basin_cm = basin_cm.reversed()
Path(out_base).mkdir(parents=True, exist_ok=True)
basin_cpt_path = f'{out_base}/_basin_depth.cpt'
write_cpt(basin_cm, basin_series[0], basin_series[1], basin_cpt_path)

## Residual colour table
if res_cmap in plt.colormaps() or res_cmap.lower().endswith('.cpt'):
    res_cm = load_cmap(res_cmap)
else:
    i_gmt_cpt = f'{out_base}/_{res_cmap}_gmt.cpt'                     # GMT built-in table (cork, vik, roma, ...)
    pygmt.makecpt(cmap=res_cmap, series=[-res_lim, res_lim], output=i_gmt_cpt)
    res_cm = load_cmap(i_gmt_cpt)
if res_cmap_reverse:
    res_cm = res_cm.reversed()
res_cpt_path = f'{out_base}/_res.cpt'
write_cpt(res_cm, -res_lim, res_lim, res_cpt_path)

## ------------------------------------------------------------ one figure per model
for i_model, i_mtitle, i_basin in models:
    model = i_model
    basin_da = basin_das[i_basin]
    out_dir = f'{out_base}/{model}'
    panel_dir = f'{out_dir}/panels'
    out_name = f'{script_name}_{model}'
    Path(panel_dir).mkdir(parents=True, exist_ok=True)
    print(f'\n===== {i_mtitle} =====')

    ## Residuals of every event and intensity measure
    data = {}
    for i_folder, i_title, i_idx in events_plot:
        i_file = f'{resrat_dir}/{i_folder}/{model}_res_ff.csv'
        i_df = pd.read_csv(i_file)
        if station_group is not None:
            i_df = i_df[i_df['location'] == station_group]
        for i_im in ims:
            i_col = f'{i_im}_{model}_res'
            if i_col not in i_df.columns:
                raise KeyError(f"column '{i_col}' not in {i_file}; columns that contain '{i_im}': "
                               f"{[c for c in i_df.columns if i_im in c]}")
        data[i_folder] = i_df.reset_index(drop=True)
        print(f'{i_title}: {len(i_df)} stations')


    # %%
    ##### MAPS (PyGMT): one per event and intensity measure

    i_gmt_font = {'FONT_ANNOT_PRIMARY': f'{fs_map_ticks}p', 'FONT_ANNOT_SECONDARY': f'{fs_map_ticks}p',
                  'FONT_LABEL': f'{fs_map_ticks}p', 'FORMAT_GEO_MAP': geo_format}
    for i_r, (i_folder, i_title, i_idx) in enumerate(events_plot):
        for i_c, i_im in enumerate(ims):
            i_df = data[i_folder]
            i_vals = i_df[f'{i_im}_{model}_res'].values
            i_ok = np.isfinite(i_vals)
            i_d = i_df[i_ok]
            i_v = i_vals[i_ok]
            if station_sort:
                i_o = np.argsort(np.abs(i_v))
                i_d, i_v = i_d.iloc[i_o], i_v[i_o]
            fig = pygmt.Figure()
            with pygmt.config(**i_gmt_font):
                i_w = 'W' if (i_c == 0 or not lat_labels_first_col_only) else 'w'
                i_so = 'S' if (i_r == len(events_plot) - 1 or not lon_labels_last_row_only) else 's'
                fig.basemap(region=region, projection=f'M0/0/{map_width_cm}c', frame=[f'{i_w}{i_so}ne'] + frame_ticks)
                fig.grdimage('@earth_relief_03s', cmap=dem_cmap, shading=dem_shading, transparency=dem_transparency)
                for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
                    fig.plot(x=i_x, y=i_y, pen=basin_outline)
                if basin_da is not None:
                    fig.grdimage(grid=basin_da, cmap=basin_cpt_path, nan_transparent=True, transparency=basin_transparency)
                fig.coast(water=water_color)
                fig.plot(x=i_d['st_lon'], y=i_d['st_lat'], style=f'{station_symbol}{station_size}', fill=i_v,
                         pen=station_pen, cmap=res_cpt_path, transparency=station_transparency)
                fig.plot(x=events['longitude'][i_idx], y=events['latitude'][i_idx], style=f'a{star_size}',
                         fill=gmt_color(star_color), pen=star_pen)
                if i_c in label_columns and 'st_name' in i_df.columns:
                    for i_nm, (i_dx, i_dy) in label_stations.items():
                        i_s = i_df[i_df['st_name'] == i_nm]
                        if len(i_s) == 0:
                            continue
                        i_lon, i_lat = float(i_s['st_lon'].iloc[0]), float(i_s['st_lat'].iloc[0])
                        fig.plot(x=[i_lon, i_lon + i_dx], y=[i_lat, i_lat + i_dy], pen=label_line_pen)
                        with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_label_station}p'):
                            fig.text(x=i_lon + i_dx, y=i_lat + i_dy, text=i_nm, justify=label_ha[i_nm],
                                     font=f'{fs_label_station}p,Helvetica-Bold,black', offset='0.1c/0c')
            with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_scale}p', FONT_ANNOT_SECONDARY=f'{fs_scale}p', FONT_LABEL=f'{fs_scale}p'):
                if scale_pos:
                    fig.basemap(map_scale=scale_pos)
            with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_rose}p', FONT_ANNOT_SECONDARY=f'{fs_rose}p', FONT_LABEL=f'{fs_rose}p',
                              FONT_TITLE=f'{fs_rose}p'):
                if rose_pos:
                    fig.basemap(rose=rose_pos)
            fig.savefig(f'{panel_dir}/{out_name}_map_{i_folder}_{i_im}.png', dpi=dpi_maps)
    print(f'saved {len(events_plot) * len(ims)} maps in {panel_dir}')


    # %%
    ##### COMBINED FIGURE: rows = events, columns = intensity measures

    n_row, n_col = len(events_plot), len(ims)
    assert n_row >= 2 and n_col >= 2, 'the layout takes the size of the map from the panels without axis labels (needs >= 2 rows and columns)'
    ## The PNGs differ in size: the first column has the latitude labels on its left, the last row the longitude labels under it.
    ## The map is at the top right of every PNG, so each PNG is placed with its top right corner at the top right corner of its map cell.
    i_ref = plt.imread(f'{panel_dir}/{out_name}_map_{events_plot[0][0]}_{ims[-1]}.png')     # no labels: just the map
    col_w_in = (fig_width_in - left_in - right_in - (n_col - 1) * col_gap_in) / n_col
    in_per_px = col_w_in / i_ref.shape[1]
    map_h_in = i_ref.shape[0] * in_per_px
    fig_h_in = top_in + n_row * map_h_in + (n_row - 1) * row_gap_in + bottom_in

    cfig = plt.figure(figsize=(fig_width_in, fig_h_in), facecolor='white')
    ov = cfig.add_axes([0, 0, 1, 1], zorder=10)              # overlay in inches: letters, titles
    ov.set_xlim(0, fig_width_in)
    ov.set_ylim(0, fig_h_in)
    ov.axis('off')
    ov.patch.set_alpha(0)

    for i_r, (i_folder, i_title, i_idx) in enumerate(events_plot):
        i_top = fig_h_in - top_in - i_r * (map_h_in + row_gap_in)
        for i_c, i_im in enumerate(ims):
            i_left = left_in + i_c * (col_w_in + col_gap_in)
            i_png = plt.imread(f'{panel_dir}/{out_name}_map_{i_folder}_{i_im}.png')
            i_w_in, i_h_in = i_png.shape[1] * in_per_px, i_png.shape[0] * in_per_px
            ax = cfig.add_axes([(i_left + col_w_in - i_w_in) / fig_width_in, (i_top - i_h_in) / fig_h_in, i_w_in / fig_width_in, i_h_in / fig_h_in])
            ax.imshow(i_png)
            ax.axis('off')
            ov.text(i_left, i_top + 0.02, f'{panel_letters[i_r * n_col + i_c]})', ha='left', va='bottom',
                    fontsize=fs_panel_letter, fontweight='bold')
            if i_r == 0:
                ov.text(i_left + col_w_in / 2 + 0.15, i_top + 0.02, im_title(i_im), ha='center', va='bottom', fontsize=fs_title)
        ov.text(row_title_x_in, i_top - map_h_in / 2, i_title, rotation=90, ha='center', va='center', fontsize=fs_row_title)

    ## residual colour bar (right of the last column, vertically centred)
    i_cb_h = cbar_h_frac * fig_h_in
    i_cb_x = fig_width_in - right_in + cbar_x_in - col_gap_in
    i_cb_bot = (fig_h_in - top_in - bottom_in) / 2 + bottom_in - i_cb_h / 2
    cax = cfig.add_axes([i_cb_x / fig_width_in, i_cb_bot / fig_h_in, cbar_w_in / fig_width_in, i_cb_h / fig_h_in])
    cb = cfig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-res_lim, res_lim), cmap=res_cm), cax=cax)
    cb.set_ticks(res_ticks)
    cb.set_label(res_label, fontsize=fs_cbar_label)
    cb.ax.tick_params(labelsize=fs_cbar_ticks)

    ## basin depth colour bar (bottom, centred)
    if basin_da is not None:
      dax = cfig.add_axes([((fig_width_in - right_in + left_in) / 2 - depth_cbar_w_in / 2) / fig_width_in,
                           depth_cbar_y_in / fig_h_in, depth_cbar_w_in / fig_width_in, depth_cbar_h_in / fig_h_in])
      dcb = cfig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*basin_series), cmap=basin_cm), cax=dax, orientation='horizontal')
      dcb.set_ticks(np.arange(basin_series[0], basin_series[1] + 1, depth_tick_step))
      dcb.set_label(depth_label, fontsize=fs_cbar_label)
      dcb.ax.tick_params(labelsize=fs_cbar_ticks)

    ov.text(left_in + (fig_width_in - left_in - right_in) / 2, fig_h_in - 0.05, i_mtitle, ha='center', va='top', fontsize=fs_model_title)
    cfig.savefig(f'{out_dir}/{out_name}.png', dpi=300, bbox_inches='tight')
    cfig.savefig(f'{out_dir}/{out_name}.pdf', dpi=300, bbox_inches='tight')
    print(f'saved {out_dir}/{out_name}.png and .pdf')
