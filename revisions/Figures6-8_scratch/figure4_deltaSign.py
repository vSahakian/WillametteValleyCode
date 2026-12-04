#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 2026

Remake of Figure 4 (maps of the residual ratio at the stations of the three earthquakes, and the
valley / mountain box and whisker plots below them), with the residual ratio replaced by

    delta_sign = delta_s - delta_c = ln(syn_CVM / syn_SRV)           (this script: figure4_deltaSign.py)

    delta_s = ln(obs) - ln(syn_SRV model)       delta_c = ln(obs) - ln(syn_USGS CVM)

    > 0 : the SRV simulation is LOWER than the CVM simulation at the station (syn_SRV < syn_CVM)
    = 0 : the two simulations agree
    < 0 : the SRV simulation is HIGHER than the CVM simulation

The observation cancels (ln obs is in both residuals), so this shows only HOW MUCH and in which direction the
two models differ at each station, not which one is right. Read it together with the signed residual maps and
with figure4_deltaAbs.py (which one is closer to the data). No ratio: nothing blows up near 0.

Replaces
    plot_im_maps.py      (the three maps, 'plot_res_ratio' branch)
    make_boxplots.py     (make_ratios_boxplot: the valley / mountain plots)
and the by-hand combination of the maps and boxplots of the three events.

What changed compared with his scripts (everything is a parameter in the first cell):
    - the quantity plotted (see above)
    - violin plots instead of box and whisker plots; colours, transparency, outline, inner box and the
      individual stations on top are parameters
    - colormaps of the basin depth and of the stations are parameters, so are the symbol size / transparency
    - the DEM is slightly lighter (dem_transparency)
    - star colour / size / outline are parameters
    - one colour scale for all three earthquakes (station_lim = 'auto'), so the panels can be compared
    - the layout of the combined figure is built here, not by hand

Inputs are the flatfiles written by residuals_analysis_flatfile.py, '<model>_res_ff.csv' of each event (the full
station inventory: columns 'st_lon', 'st_lat', 'location' = in_valley / out_valley, and the residuals of the
model and of the USGS CVM ('steph') for each intensity measure).

Needs: pandas, numpy, pygmt, shapely, matplotlib. Run the cells top to bottom.
Output goes to <main_dir>/figures/revisions/Figure4/.
"""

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
out_dir = f'{main_dir}/figures/revisions/Figure4'
out_name = 'Figure4_deltaSign'

events_file = f'{main_dir}/observed_data/event_catalog_valevents.csv'        # 0 Scotts Mills, 1 Salem, 2 Springfield
poly_outer_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_outer.csv'
poly_inner1_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner1.csv'
poly_inner2_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner2.csv'
resrat_dir = f'{main_dir}/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv
basin_cpt_file = f'{main_dir}/figures/ims_maps/Olive-3D_1.cpt'              # his basin depth colour table (used if basin_cmap = None)

## ------------------------------------------------------------ what to plot
## Order of the columns of the figure: (folder in resrat_dir, title, index in the event catalog)
events_plot = [('salem', 'Salem', 1),
               ('scottsmills', 'Scotts Mills', 0),
               ('springfield', 'Springfield', 2)]

model = 'srv_1d'                 # prefix of the flatfile and of its columns: eugspe_1d, eugspe_sm, srv_1d, srv_sm
ifile_basin = f'{main_dir}/ifiles/ifile_latlon_srv.txt'     # basin depth of that model (the eugspe one for the eugspe models)
cvm_tag = 'steph'                # how the USGS CVM is called in the flatfile columns
im = 'pgv'                    # intensity measure: f2_fas ... f7_fas (2 ... 7 Hz) or pgv

make_maps = True
make_combined = True             # needs the three maps saved
dpi_maps = 300
dpi_combined = 300

## ------------------------------------------------------------ the quantity (this is the part that differs between the two scripts)
def quantity(res_model, res_cvm):
    """res_* = ln(obs) - ln(syn) at each station. = ln(syn_cvm / syn_model); > 0: model simulation lower than CVM."""
    return res_model - res_cvm


cbar_label = '@~d@~@-SRV@- - @~d@~@-CVM@-'          # GMT text: @~d@~ = Greek delta, @-x@- = subscript
violin_ylabel = r'$\delta_{SRV} - \delta_{CVM}$'    # matplotlib text
ref_value = 0.0                                          # where the dashed reference line is drawn

## ------------------------------------------------------------ colour of the stations on the maps
## Colours can be a GMT colour table name ('vik', 'roma', 'polar', ...), or the path of a .cpt file.
## The scale is symmetric: station_lim = 'auto' takes the 98th percentile of |value| over the three events
## (rounded up to station_lim_step); a number sets +/- that value.
station_cmap = 'bam'
station_reverse = False          # vik: dark blue = negative (SRV simulation higher), dark red/brown = positive (SRV lower)
station_lim = 'auto'
station_lim_step = 0.25
station_symbol = 't'             # GMT symbol: t triangle, c circle, d diamond, s square
station_size = '0.65c'
station_transparency = 15        # %
station_pen = '0.5p,black'
station_sort = True              # plot the stations with the largest |value| last, so they stay visible

## ------------------------------------------------------------ basin depth on the maps
basin_cmap = None                # None = his colour table (basin_cpt_file); or a GMT name such as 'abyss', 'lajolla'
basin_reverse = False
basin_series = (0, 5000)         # m
basin_dot_size = '0.01c'
basin_transparency = 20          # %
basin_outline = '1p,black'

## ------------------------------------------------------------ DEM (background topography)
dem_cmap = 'grey'
dem_shading = True               # True = GMT default shading. A string like '+a-45+nt0.8+m0' = weaker hillshade
dem_transparency = 25            # % of white mixed in. 0 = his version, 100 = no DEM. (slightly lighter than before)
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
fs_cbar = 20
fs_cbar_label = 18
cbar_depth = 'JMB+w8c/1.1c'              # depth colorbar: below the map
cbar_quant = 'JMR+o0.5c/0c+w12c/0.8c'    # station colorbar: right of the map
depth_label = 'Depth (m)'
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
violin_share_y = True                                        # same y range in the three panels
violin_ylim = None                                           # None = from the data, or (low, high)
ref_line_color = 'magenta'
ref_line_lw = 2
ref_line_style = '--'
violin_xlabel = 'Stations Location'

## ------------------------------------------------------------ combined figure
fig_width_in = 15.0
col_gap_in = 0.35
row_gap_in = 0.10                # between the map (with its depth colorbar) and the violin plot
violin_h_in = 2.9                # height of the violin axes
violin_left_in = 1.05            # room left of the violin axes (tick labels, y label)
violin_right_in = 0.25
violin_bottom_in = 1.55          # room below them (labels, x label)
fs_title = 26
fs_panel_letter = 30
panel_letters = ('a)', 'b)', 'c)')
fs_violin_ticks = 15
fs_violin_label = 18
fs_violin_n = 13


def gmt_color(c):
    """'#RRGGBB' -> 'r/g/b' (what GMT pens and fills take); anything else is passed through."""
    if isinstance(c, str) and c.startswith('#') and len(c) == 7:
        return '/'.join(str(int(c[k:k + 2], 16)) for k in (1, 3, 5))
    return c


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

## Basin depth: ifile grid points with depth > 0
i_if = np.genfromtxt(ifile_basin, skip_header=1)
i_pos = i_if[:, 2] > 0
basin_lons, basin_lats, basin_depths = i_if[i_pos, 0], i_if[i_pos, 1], i_if[i_pos, 2]

## Residuals of the model and of the CVM, and the quantity, for every station of every event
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
    i_df['value'] = quantity(i_df[col_model].values, i_df[col_cvm].values)
    i_ok = np.isfinite(i_df['value'].values)
    if (~i_ok).any():
        print(f'{i_title}: {(~i_ok).sum()} stations with a non finite value dropped')
    data[i_folder] = i_df[i_ok].reset_index(drop=True)
    print(f"{i_title}: {len(data[i_folder])} stations, "
          f"{(data[i_folder]['location'] == violin_groups[0]).sum()} in the valley; "
          f"median {data[i_folder]['value'].median():.3f}")

## Colour limit of the stations, shared by the three maps
i_all = np.concatenate([d['value'].values for d in data.values()])
if station_lim == 'auto':
    lim = float(np.ceil(np.percentile(np.abs(i_all), 98) / station_lim_step) * station_lim_step)
else:
    lim = float(station_lim)
print(f'colour scale: +/- {lim}')


# %%
##### MAPS (PyGMT): one per event

if make_maps:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    i_gmt_font = {'FONT_ANNOT_PRIMARY': f'{fs_map_ticks}p', 'FONT_ANNOT_SECONDARY': f'{fs_cbar}p',
                  'FONT_LABEL': f'{fs_cbar_label}p', 'FONT_TITLE': f'{fs_cbar}p', 'FORMAT_GEO_MAP': 'ddd'}

    for i_folder, i_title, i_idx in events_plot:
        i_df = data[i_folder]
        if station_sort:
            i_df = i_df.iloc[np.argsort(np.abs(i_df['value'].values))]
        fig = pygmt.Figure()
        with pygmt.config(**i_gmt_font):
            fig.basemap(region=region, projection=f'M0/0/{map_width_cm}c', frame=['WSne', 'xa1f0.25', 'ya1f0.25'])
            fig.grdimage('@earth_relief_03s', cmap=dem_cmap, shading=dem_shading, transparency=dem_transparency)

            ## Valley outline and basin depth
            for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
                fig.plot(x=i_x, y=i_y, pen=basin_outline)
            pygmt.makecpt(cmap=basin_cmap if basin_cmap else basin_cpt_file, reverse=basin_reverse,
                          series=list(basin_series))
            fig.plot(x=basin_lons, y=basin_lats, style=f'c{basin_dot_size}', fill=basin_depths, cmap=True,
                     transparency=basin_transparency)
            fig.coast(water=water_color)
            fig.colorbar(position=cbar_depth, frame=f'af+l{depth_label}')

            ## Stations: coloured by the quantity
            pygmt.makecpt(cmap=station_cmap, reverse=station_reverse, series=[-lim, lim])
            fig.plot(x=i_df['st_lon'], y=i_df['st_lat'], style=f'{station_symbol}{station_size}', fill=i_df['value'],
                     pen=station_pen, cmap=True, transparency=station_transparency)
            fig.colorbar(position=cbar_quant, frame=f'af+l{cbar_label}')

            ## Earthquake: star, on top of the stations
            fig.plot(x=events['longitude'][i_idx], y=events['latitude'][i_idx], style=f'a{star_size}',
                     fill=gmt_color(star_color), pen=f'{star_pen_width},{gmt_color(star_pen_color)}')

        with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_scale}p', FONT_ANNOT_SECONDARY=f'{fs_scale}p',
                          FONT_LABEL=f'{fs_scale}p'):
            if scale_pos:
                fig.basemap(map_scale=scale_pos)
        with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_rose}p', FONT_ANNOT_SECONDARY=f'{fs_rose}p',
                          FONT_LABEL=f'{fs_rose}p', FONT_TITLE=f'{fs_rose}p'):
            if rose_pos:
                fig.basemap(rose=rose_pos)

        fig.savefig(f'{out_dir}/{out_name}_map_{i_folder}.png', dpi=dpi_maps)
        print('saved map of', i_title)


# %%
##### COMBINED FIGURE: title + map on top, violin plot below, for the three events

def draw_violins(ax, df):
    """Valley and mountain violins of df['value'] on ax (matplotlib only, no seaborn needed)."""
    for i_g, (i_group, i_color) in enumerate(zip(violin_groups, violin_colors)):
        i_vals = df.loc[df['location'] == i_group, 'value'].values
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


if make_combined:
    i_imgs = [plt.imread(f'{out_dir}/{out_name}_map_{i_f}.png') for i_f, _, _ in events_plot]
    n_col = len(events_plot)
    col_w_in = (fig_width_in - (n_col - 1) * col_gap_in) / n_col
    map_h_in = col_w_in * i_imgs[0].shape[0] / i_imgs[0].shape[1]
    top_in = fs_title / 72 * 1.9
    fig_h_in = top_in + map_h_in + row_gap_in + violin_h_in + violin_bottom_in

    ## y range shared by the three violin plots
    if violin_ylim is not None:
        i_ylim = violin_ylim
    else:
        i_pad = 0.05 * (i_all.max() - i_all.min())
        i_ylim = (min(i_all.min(), ref_value) - i_pad, max(i_all.max(), ref_value) + i_pad)

    cfig = plt.figure(figsize=(fig_width_in, fig_h_in))
    for i_c, ((i_folder, i_title, i_idx), i_im) in enumerate(zip(events_plot, i_imgs)):
        i_left = i_c * (col_w_in + col_gap_in)
        ## map
        ij_map = cfig.add_axes([i_left / fig_width_in, (fig_h_in - top_in - map_h_in) / fig_h_in,
                                col_w_in / fig_width_in, map_h_in / fig_h_in])
        ij_map.imshow(i_im)
        ij_map.axis('off')
        ## title and panel letter
        cfig.text((i_left + col_w_in / 2) / fig_width_in, 1.0, i_title, ha='center', va='top', fontsize=fs_title)
        cfig.text(i_left / fig_width_in, 1.0, panel_letters[i_c], ha='left', va='top', fontsize=fs_panel_letter,
                  fontweight='bold')
        ## violin plot
        ij_v = cfig.add_axes([(i_left + violin_left_in) / fig_width_in, violin_bottom_in / fig_h_in,
                              (col_w_in - violin_left_in - violin_right_in) / fig_width_in, violin_h_in / fig_h_in])
        draw_violins(ij_v, data[i_folder])
        ij_v.axhline(ref_value, color=ref_line_color, lw=ref_line_lw, ls=ref_line_style, zorder=2)
        ij_v.set_xlim(0.4, len(violin_groups) + 0.6)
        if violin_share_y or violin_ylim is not None:
            ij_v.set_ylim(i_ylim)
        i_labels = []
        for i_group, i_lab in zip(violin_groups, violin_labels):
            i_n = int((data[i_folder]['location'] == i_group).sum())
            i_labels.append(f'{i_lab}\n(N = {i_n})' if violin_show_n else i_lab)
        ij_v.set_xticks(range(1, len(violin_groups) + 1))
        ij_v.set_xticklabels(i_labels, fontsize=fs_violin_ticks)
        ij_v.tick_params(axis='y', labelsize=fs_violin_ticks)
        ij_v.set_xlabel(violin_xlabel, fontsize=fs_violin_label)
        ij_v.set_ylabel(violin_ylabel, fontsize=fs_violin_label)
        ij_v.set_facecolor('#EAEAF2')                       # same light background as his seaborn plots
        ij_v.grid(axis='y', color='white', lw=1.2)
        ij_v.set_axisbelow(True)
        for i_s in ij_v.spines.values():
            i_s.set_visible(False)
    cfig.savefig(f'{out_dir}/{out_name}.png', dpi=dpi_combined)
    cfig.savefig(f'{out_dir}/{out_name}.pdf', dpi=dpi_combined)
    print(f'saved {out_dir}/{out_name}.png and .pdf')
