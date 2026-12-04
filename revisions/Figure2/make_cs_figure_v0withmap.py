#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 2026

Remake of Figure 3: W-E Vs cross sections (A, B, C) for 4 models + a locator map.

Replaces the old two step workflow:
    plot_model_crosssection.py  (one JPG per slice, per model)
    final_fig_subplots.py       (pastes the 12 JPGs together by pixel position)
This script reads the SW4 image files directly and draws every panel itself, with ONE
shared colour scale, so changing the colour scale is just a variable at the top.

Where the data come from:
The slices are NOT cut from the .rfile. They are SW4 'image' outputs (the image command
in the SW4 input file). File names look like
    <prefix>.cycle=0000.x=237000.s.sw4img
        cycle=0000 -> model snapshot at t=0
        x=237000   -> the plane x = 237000 m
        .s.        -> the Vs image
In the rfile header az = 0 and the origin is (lon, lat) = (-124.19, 43.4), so SW4 x points
NORTH and y points EAST. A plane of constant x is therefore a W-E slice.

To run: set the parameters in the first cell, then run the cells top to bottom.
Needs numpy, matplotlib, and pySW4 (pySW4 is only needed if use_demo = False).
Optional: pyproj (exact slice lines on the map), cmcrameri (the 'batlow' colormap).
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import Polygon as MplPolygon
from glob import glob
from pathlib import Path
import re
import sys


##### PARAMETERS and paths

## Switches:
# True = use made up slices (tests the layout, needs no SW4 files and no pySW4)
use_demo = False
# True = also make a figure that draws slice A once in every colour option
make_cmap_preview = False

## Colour option for the figure. Choices:
# 'gist_earth_orig' : his original (linear 0-3000), only for comparison
# 'batlow_log'      : Crameri batlow, log scale (needs cmcrameri, else falls back to cividis)
# 'viridis_log'     : viridis, log scale
# 'ylgnbu_log'      : YlGnBu reversed, log scale (sediment dark, rock pale)
# 'discrete_vs'     : viridis in 6 flat bins (180/360/760/1500/2500 m/s)
# 'rdylbu_log'      : RdYlBu, log scale (slow = red)
# cmap_choice = 'batlow_log'
cmap_choice = 'viridis_log'

## Vs limits (m/s) for the log and discrete scales
# vs_min = 150.0
vs_min = 600.0
vs_max = 3500.0

## Main directory
main_dir = '/Users/vjs/willamettevalley/wv_project'

## Directory with the SW4 image files, one sub folder per model
ims_root = f'{main_dir}/synthetic_data/sw4_ims_for_cs'

## File name pattern that picks only the x plane, Vs, cycle 0 images (same as his script)
img_glob = '*=0000.x*.s.*'

## Model title -> folder in ims_root
# !! Only 'SRV SM' is confirmed (it is in his script). The other three are GUESSES built
# !! from that name. Look in ims_root and edit them.
ims_dirs = {'EugSpe 1D': 'ims4cs_salem_eugspe_1d',   # guessed
            'SRV 1D': 'ims4cs_salem_srv_1d',         # guessed
            'EugSpe SM': 'ims4cs_salem_eugspe_sm',   # guessed
            'SRV SM': 'ims4cs_salem_srv_sm'}         # confirmed

## Figure layout: blocks (top to bottom), each a list of columns (left to right)
layout = [['EugSpe 1D', 'SRV 1D'],
          ['EugSpe SM', 'SRV SM']]

## Which slices are A, B, C:
# His convention: sorted list of files in the folder, [4] = A (north), [2] = B, [0] = C (south)
slice_index = {'A': 4, 'B': 2, 'C': 0}
# Safer: pin them by x position in METERS (read the values from the names of the JPGs in
# figures/models_cs/srv_1d/, entries [4], [2], [0]). None = use slice_index above.
# e.g. slice_x_m = {'A': 237000, 'B': 192000, 'C': 113000}
slice_x_m = None

## Axes:
# Longitude of the model west and east edges (hard coded in his script). The horizontal
# axis is labelled in longitude by interpolating linearly between them.
lon_min = -124.19
lon_max = -121.3924
lon_ticks = [-124.0, -123.5, -123.0, -122.5, -122.0, -121.5]
depth_max_m = 6000
scale_km = 50

## SW4 / rfile geometry (copied from make_rfile_basin_model_1d.py)
proj4_string = '+proj=tmerc +datum=NAD83 +units=m +lon_0=-124.19 +lat_0=43.4 +no_defs'
lon0 = -124.19
lat0 = 43.4

## Locator map:
poly_dir = f'{main_dir}/wv_poly_outlines'    # basin_depth_poly_{outer,inner1,inner2}.csv
map_xlim = (-124.55, -121.05)
map_ylim = (43.8, 46.1)
cities = {'Portland': (-122.68, 45.52),      # (lon, lat), just for orientation
          'Salem': (-123.04, 44.94),
          'Eugene': (-123.09, 44.05)}

## Output:
main_fig_dir = f'{main_dir}/figures/final_subplots/grouped_model_cs'
out_name = 'all_models_cs_v2'
fig_dpi = 300

## Figure dimensions (inches):
figure_dims = (10, 7.6)

## Colours:
slice_line_color = '#034754'     # A-A', B-B', C-C' labels and map lines


# %%
##### COLOUR OPTIONS
## Each option bundles the colormap, the NORMALIZATION (how Vs maps onto the colormap) and the
## colour bar ticks. The normalization matters more than the colormap: his linear 0-3000
## scale spent most of the colours on rock and squeezed the sediment (200-1000 m/s) into one
## dark band. A log scale gives the low velocities much more of the range.

log_ticks = [200, 400, 800, 1500, 3000]

## batlow needs the cmcrameri package, fall back to cividis if it is not installed
try:
    import cmcrameri.cm as cmc
    batlow_cmap = cmc.batlow
    batlow_title = 'batlow, log'
except Exception:
    batlow_cmap = plt.get_cmap('cividis')
    batlow_title = 'cividis, log (cmcrameri not installed: pip install cmcrameri)'

discrete_bounds = [0, 180, 360, 760, 1500, 2500, 3500]
discrete_cmap = plt.get_cmap('viridis', len(discrete_bounds) - 1)   # viridis sampled at 6 colours

color_options = {
    'gist_earth_orig': dict(cmap=plt.get_cmap('gist_earth'),
                            norm=mcolors.Normalize(0, 3000, clip=True),   # clip: out of range values get the end colours
                            ticks=[0, 1000, 2000, 3000],
                            title='gist_earth, linear (original)'),
    'batlow_log': dict(cmap=batlow_cmap,
                       norm=mcolors.LogNorm(vs_min, vs_max, clip=True),
                       ticks=log_ticks, title=batlow_title),
    'viridis_log': dict(cmap=plt.get_cmap('viridis'),
                        norm=mcolors.LogNorm(vs_min, vs_max, clip=True),
                        ticks=log_ticks, title='viridis, log'),
    'ylgnbu_log': dict(cmap=plt.get_cmap('YlGnBu_r'),          # _r = reversed
                       norm=mcolors.LogNorm(vs_min, vs_max, clip=True),
                       ticks=log_ticks, title='YlGnBu_r, log'),
    'discrete_vs': dict(cmap=discrete_cmap,
                        norm=mcolors.BoundaryNorm(discrete_bounds, discrete_cmap.N, clip=True),
                        ticks=discrete_bounds, title='viridis, discrete Vs bins'),
    'rdylbu_log': dict(cmap=plt.get_cmap('RdYlBu'),
                       norm=mcolors.LogNorm(vs_min, vs_max, clip=True),
                       ticks=log_ticks, title='RdYlBu, log (slow = red)')}

if cmap_choice not in color_options:
    sys.exit(f'cmap_choice {cmap_choice!r} not recognised, choose from {list(color_options.keys())}')

## The option used for the main figure:
opt = color_options[cmap_choice]
print('colour option:', opt['title'])


# %%
##### READ THE SLICES

if not use_demo:
    import pySW4 as sw4

## Rough slice positions (m), estimated from where the lines sit in his Figure 1. Only used
## for the demo data.
demo_x = {'A': 237000.0, 'B': 192000.0, 'C': 113000.0}

## slices[model][letter] = dict with the data, extent, x position and file path
slices = {}

for i_row in layout:
    for i_model in i_row:

        ## ------------------------------------------------------------ demo data
        if use_demo:
            ## Made up Vs slices with a basin in the middle. Geometry is invented, this only
            ## tests the layout and lets you compare colour options.
            slices[i_model] = {}
            for j_letter, j_x in demo_x.items():
                y_demo = np.linspace(0, 216000, 217)               # W-E distance, 0..216 km
                z_demo = np.linspace(0, depth_max_m, 61)           # depth 0..6 km
                yy_demo, zz_demo = np.meshgrid(y_demo, z_demo)     # 2-D grids, shape (nz, ny)

                ## Gaussian shaped basins, different for A, B, C
                bump = lambda c, w, a: a * np.exp(-((y_demo - c) / w) ** 2)
                demo_scale = 1.3 if (j_letter == 'C' and 'SRV' in i_model) else 1.0
                basin_depth = {'A': bump(105e3, 24e3, 4000),
                               'B': bump(105e3, 26e3, 1700) + bump(140e3, 6e3, 500),
                               'C': bump(100e3, 11e3, 2200) + bump(145e3, 8e3, 900)}[j_letter] * demo_scale
                basin_depth[y_demo < 40e3] = 0                     # no basin in the far west

                vs_rock = 900 + 0.42 * zz_demo                     # Vs increases with depth
                if '1D' in i_model:
                    vs_sed = 250 + 0.45 * zz_demo                  # 1D = gradient in the sediment
                else:
                    vs_sed = np.full_like(zz_demo, 350.0)          # SM = uniform sediment
                demo_data = np.where(zz_demo < basin_depth[None, :], vs_sed, vs_rock)

                slices[i_model][j_letter] = dict(data=demo_data,
                                                 extent=[0, 216000, 0, depth_max_m],
                                                 x_m=j_x, path='(synthetic)')
            continue

        ## ------------------------------------------------------------ real data
        i_folder = f'{ims_root}/{ims_dirs[i_model]}'

        ## Sorted as plain strings = alphabetical, which is what he did. NOT always numeric
        ## order ('x=100000' sorts before 'x=20000'), so check the table printed below.
        i_files = sorted(glob(f'{i_folder}/{img_glob}'))

        if len(i_files) == 0:
            ## Most likely the folder name in ims_dirs is a wrong guess
            i_have = sorted([p.name for p in Path(ims_root).glob('*')]) if Path(ims_root).exists() else []
            sys.exit(f'\nNo files matching {img_glob} in\n  {i_folder}\nFolders found in {ims_root}:\n  '
                     + '\n  '.join(i_have if i_have else ['(none - check ims_root)'])
                     + '\nEdit ims_dirs in the parameters cell.')

        ## x position (m) of every file, pulled from the name. Only look after 'cycle=' so an
        ## 'x=' inside the run prefix cannot be picked up by mistake.
        i_xs = [float(re.search(r'x=([0-9]+(?:\.[0-9]+)?)', Path(f).name.split('cycle=')[-1]).group(1))
                for f in i_files]

        ## Choose A, B, C: by x position, or by his index convention
        i_chosen = {}
        if slice_x_m:
            for j_letter, j_xwant in slice_x_m.items():
                j_best = int(np.argmin([abs(x - j_xwant) for x in i_xs]))
                if abs(i_xs[j_best] - j_xwant) > 1:       # more than 1 m away: slice does not exist
                    sys.exit(f'{i_model}: no slice at x={j_xwant} (closest is {i_xs[j_best]}). Available: {i_xs}')
                i_chosen[j_letter] = j_best
        else:
            i_chosen = dict(slice_index)
            if max(i_chosen.values()) >= len(i_files):
                sys.exit(f'{i_model}: only {len(i_files)} slices found but slice_index asks for {i_chosen}')

        ## Print a table so you can check the choice against his figure
        print(f'\n{i_model}: {len(i_files)} slices in {Path(i_folder).name}')
        for j_idx, (j_file, j_x) in enumerate(zip(i_files, i_xs)):
            j_tag = ''.join([k for k, v in i_chosen.items() if v == j_idx])
            print(f'  [{j_idx}] x = {j_x:10.0f} m   {Path(j_file).name}   {j_tag}')

        ## Read the three chosen files. Same calls as his script: read_image, then patch 0
        ## (the top, finest block; the figure stops at 6 km so patch 0 just has to reach that deep).
        ## layer.extent = [y_min, y_max, z_min, z_max] in meters (y = east, z = depth down)
        slices[i_model] = {}
        for j_letter, j_idx in i_chosen.items():
            j_image = sw4.read_image(i_files[j_idx])
            j_layer = j_image.patches[0]
            slices[i_model][j_letter] = dict(data=np.asarray(j_layer.data),
                                             extent=list(j_layer.extent),
                                             x_m=i_xs[j_idx], path=i_files[j_idx])

## Sanity check: A, B, C should be at the same x in every model, otherwise the panels in a
## row are not comparable. Warn only.
for i_letter in 'ABC':
    i_xs_all = {m: slices[m][i_letter]['x_m'] for m in slices}
    if max(i_xs_all.values()) - min(i_xs_all.values()) > 1:
        print(f'WARNING: slice {i_letter} is at different x for different models: {i_xs_all}')


# %%
##### MAP DATA (basin outline and slice lines)

## Basin outline: outer polygon + two inner polygons that are holes in it. Column names differ
## between his files, so look for the column with 'lon' and the one with 'lat' in the name.
polys = {}
if not use_demo:
    for i_key, i_file in [('outer', 'basin_depth_poly_outer.csv'),
                          ('inner1', 'basin_depth_poly_inner1.csv'),
                          ('inner2', 'basin_depth_poly_inner2.csv')]:
        try:
            i_arr = np.genfromtxt(f'{poly_dir}/{i_file}', delimiter=',', names=True, dtype=float)
            i_lon_name = [n for n in i_arr.dtype.names if 'lon' in n.lower()][0]
            i_lat_name = [n for n in i_arr.dtype.names if 'lat' in n.lower()][0]
            polys[i_key] = np.column_stack([i_arr[i_lon_name], i_arr[i_lat_name]])
        except Exception as exc:
            print(f'[map] could not read {poly_dir}/{i_file}: {exc}')

## Lon/lat of each slice line. With az = 0: SW4 x -> northing, SW4 y -> easting, and pyproj
## converts using the rfile projection. A constant x line is very slightly curved in lon/lat
## (a few km over the width), so compute it point by point.
try:
    from pyproj import Transformer
    transformer = Transformer.from_crs(proj4_string, 'EPSG:4326', always_xy=True)   # always_xy: (east, north) order
except Exception:
    transformer = None
    print('[map] pyproj not found, drawing straight lines at constant latitude')

ref_slices = slices[layout[0][0]]       # x positions are the same for all models
map_lines = {}                          # letter -> (lon array, lat array)
for i_letter, i_sl in ref_slices.items():
    i_y = np.linspace(i_sl['extent'][0], i_sl['extent'][1], 80)
    if transformer is not None:
        i_lon, i_lat = transformer.transform(i_y, np.full_like(i_y, i_sl['x_m']))
    else:
        i_lon = np.linspace(lon_min, lon_max, 80)
        i_lat = np.full(80, lat0 + i_sl['x_m'] / 111195.0)      # 1 degree latitude ~ 111.195 km
    map_lines[i_letter] = (np.asarray(i_lon), np.asarray(i_lat))


# %%
##### MAKE THE FIGURE

## Layout (a GridSpec is a grid of rectangles that axes are placed into):
##   +-------------+------------------------------------------+
##   | locator map |  model 1 (A,B,C)    |  model 2 (A,B,C)   |
##   | colour bar  |                                          |
##   | slice table |------------ gap between blocks ----------|
##   |             |  model 3 (A,B,C)    |  model 4 (A,B,C)   |
##   +-------------+------------------------------------------+
csfig = plt.figure(figsize=figure_dims)

## Outer grid: left column (map etc.) is 1 unit wide, right column (12 sections) 2.5 units
outer = csfig.add_gridspec(1, 2, width_ratios=[1.0, 2.5], wspace=0.14,
                           left=0.06, right=0.985, top=0.93, bottom=0.075)

## Left column: map / colour bar / spacer / text table
left_gs = outer[0].subgridspec(4, 1, height_ratios=[3.0, 0.22, 0.14, 2.2], hspace=0.5)

## Right column: 7 rows x 2 columns. Rows 0-2 = first block (A,B,C), row 3 = empty spacer,
## rows 4-6 = second block.
right_gs = outer[1].subgridspec(7, 2, height_ratios=[1, 1, 1, 0.6, 1, 1, 1], hspace=0.38, wspace=0.07)

## ---------------------------------------------------------------- cross sections
for i_block, i_blockmodels in enumerate(layout):          # 0 = top block, 1 = bottom block
    for i_col, i_model in enumerate(i_blockmodels):       # 0 = left column, 1 = right column
        for i_slice, i_letter in enumerate('ABC'):

            ## Axis for this panel (+4 skips the 3 rows of a block and the spacer row)
            ij_axis = csfig.add_subplot(right_gs[i_block * 4 + i_slice, i_col])
            ij_sl = slices[i_model][i_letter]
            ij_ext = ij_sl['extent']                       # [y_min, y_max, z_min, z_max]

            ## Mask values <= 0 (no data flags) so they stay blank and a log scale never sees 0
            ij_data = np.ma.masked_less_equal(ij_sl['data'], 0)

            ## imshow draws the 2-D array as a picture. extent = (left, right, bottom, top).
            ## Row 0 of the array is drawn at the TOP, so top = z_min and bottom = z_max.
            ## Same call he used.
            ij_axis.imshow(ij_data, extent=[ij_ext[0], ij_ext[1], ij_ext[3], ij_ext[2]],
                           cmap=opt['cmap'], norm=opt['norm'],
                           aspect='auto',                  # fill the panel (depth is exaggerated)
                           interpolation='nearest')        # no smoothing, show the real grid cells
            ij_axis.set_ylim(depth_max_m, 0)               # depth increases downward, cut at 6 km
            ij_axis.set_xlim(ij_ext[0], ij_ext[1])

            ## Horizontal axis in longitude: convert each wanted longitude to the matching
            ## meter position (linear between the model west and east edges). Tick labels only
            ## on the bottom panel (C) of each block to reduce clutter.
            ij_xpos = np.interp(lon_ticks, [lon_min, lon_max], [ij_ext[0], ij_ext[1]])
            ij_axis.set_xticks(ij_xpos)
            if i_slice == 2:
                ij_axis.set_xticklabels([f'{abs(l):g}\u00b0W' for l in lon_ticks])
                ij_axis.set_xlabel('Longitude', fontsize=9)    # his said 'W-E (km)' but the ticks are degrees
            else:
                ij_axis.set_xticklabels([])

            ## Vertical axis: depth in km, labels only on the left column
            ij_axis.set_yticks(np.arange(0, depth_max_m + 1, 1000))
            if i_col == 0:
                ij_axis.set_yticklabels([str(k) for k in range(depth_max_m // 1000 + 1)])
                ij_axis.set_ylabel('Depth (km)', fontsize=9)
            else:
                ij_axis.set_yticklabels([])
            ij_axis.tick_params(labelsize=8, length=3)

            ## Scale bar, lower right, in data coordinates so it is exactly scale_km long
            ij_width = ij_ext[1] - ij_ext[0]
            ij_xr = ij_ext[0] + 0.94 * ij_width            # bar ends 6% in from the right edge
            ij_xl = ij_xr - scale_km * 1000.0
            ij_ybar = 0.80 * depth_max_m
            ij_axis.plot([ij_xl, ij_xr], [ij_ybar, ij_ybar], color='k', lw=1)
            for k_x in (ij_xl, ij_xr):                     # end caps
                ij_axis.plot([k_x, k_x], [ij_ybar - 150, ij_ybar + 150], color='k', lw=1)
            ij_axis.text(0.5 * (ij_xl + ij_xr), ij_ybar + 250, f'{scale_km} km',
                         ha='center', va='top', fontsize=7)

            ## Red corner labels A ... A'. transform=transAxes: coordinates are fractions of the
            ## panel (0,0 = lower left, 1,1 = upper right) so they stay put if you resize.
            ij_axis.text(0.003, 1.01, i_letter, transform=ij_axis.transAxes, ha='left', va='bottom',
                         color=slice_line_color, fontweight='bold', fontsize=10)
            ij_axis.text(0.997, 1.01, i_letter + '\u2032', transform=ij_axis.transAxes, ha='right', va='bottom',
                         color=slice_line_color, fontweight='bold', fontsize=10)    # \u2032 = prime

            ## Model name above the A panel only (pad leaves room for the A / A' labels)
            if i_slice == 0:
                ij_axis.set_title(i_model, fontsize=12, pad=16)

## ---------------------------------------------------------------- locator map
map_axis = csfig.add_subplot(left_gs[0])

## Basin: fill the outer polygon gray, then paint the inner polygons white on top (holes)
if 'outer' in polys:
    map_axis.add_patch(MplPolygon(polys['outer'], closed=True, fc='0.82', ec='0.25', lw=0.6, zorder=1))
    for i_key in ('inner1', 'inner2'):
        if i_key in polys:
            map_axis.add_patch(MplPolygon(polys[i_key], closed=True, fc='white', ec='0.25', lw=0.6, zorder=2))

## Cities
for i_name, (i_lo, i_la) in cities.items():
    map_axis.plot(i_lo, i_la, 'o', ms=3.5, color='0.15', zorder=4)
    map_axis.text(i_lo + 0.05, i_la + 0.03, i_name, fontsize=8, color='0.15', zorder=4)

## Slice lines with A ... A' labels at the ends
slice_table = ['Slice positions (SW4 x, ~latitude)']
for i_letter, (i_lon, i_lat) in map_lines.items():
    map_axis.plot(i_lon, i_lat, color=slice_line_color, lw=1.6, zorder=5)
    map_axis.text(i_lon[0] - 0.04, i_lat[0], i_letter, ha='right', va='center', color=slice_line_color,
                  fontweight='bold', fontsize=10, zorder=5)
    map_axis.text(i_lon[-1] + 0.04, i_lat[-1], i_letter + '\u2032', ha='left', va='center',
                  color=slice_line_color, fontweight='bold', fontsize=10, zorder=5)
    slice_table.append(f"{i_letter}\u2013{i_letter}\u2032   x = {ref_slices[i_letter]['x_m'] / 1000:.0f} km   ({np.mean(i_lat):.2f}\u00b0N)")

map_axis.set_xlim(*map_xlim)
map_axis.set_ylim(*map_ylim)
## One degree of longitude is shorter than one of latitude (by cos(lat)); this aspect makes
## distances look right at ~45 N. anchor='N' keeps the map at the top of its cell.
map_axis.set_aspect(1.0 / np.cos(np.deg2rad(45.0)), anchor='N')
map_axis.set_xticks([-124, -123, -122])
map_axis.set_xticklabels(['124\u00b0W', '123\u00b0W', '122\u00b0W'])
map_axis.set_yticks([44, 45, 46])
map_axis.set_yticklabels(['44\u00b0N', '45\u00b0N', '46\u00b0N'])
map_axis.tick_params(labelsize=8)
map_axis.set_title('Cross-section locations', fontsize=10)

## ---------------------------------------------------------------- ONE shared colour bar
cbar_axis = csfig.add_subplot(left_gs[1])
## A ScalarMappable is a colour scale with no data attached, which is all colorbar() needs.
## It uses the same cmap and norm as the panels so the bar matches them exactly.
scalarmap = mpl.cm.ScalarMappable(norm=opt['norm'], cmap=opt['cmap'])
cbar = csfig.colorbar(scalarmap, cax=cbar_axis, orientation='horizontal')
cbar.set_ticks(opt['ticks'])
cbar.set_ticklabels([f'{t:g}' for t in opt['ticks']])    # plain numbers
cbar.ax.minorticks_off()                                 # log scales add clutter ticks
cbar.ax.tick_params(labelsize=8)
cbar.set_label('Vs (m/s)', fontsize=9)

## ---------------------------------------------------------------- slice position table
table_axis = csfig.add_subplot(left_gs[3])
table_axis.axis('off')
table_axis.text(0.0, 1.0, '\n'.join(slice_table), va='top', ha='left', fontsize=8,
                family='monospace', transform=table_axis.transAxes)


# %%
##### SAVE

## Use the main figure folder unless it does not exist (e.g. demo run on another machine)
Path(main_fig_dir).mkdir(parents=True, exist_ok=True)
path_png = f'{main_fig_dir}/{out_name}_{cmap_choice}.png'
path_pdf = f'{main_fig_dir}/{out_name}_{cmap_choice}.pdf'

csfig.savefig(path_png, dpi=fig_dpi, bbox_inches='tight')    # raster, for slides / quick looks
csfig.savefig(path_pdf, bbox_inches='tight')                 # vector, for the paper
print(f'saved {path_png}')
print(f'saved {path_pdf}')


# %%
##### OPTIONAL: draw slice A of the first model once per colour option, to compare them

if make_cmap_preview:
    previewfig, previewaxes = plt.subplots(nrows=len(color_options), ncols=1,
                                           figsize=(6.5, 2.0 * len(color_options)),
                                           constrained_layout=True)    # automatic spacing
    i_sl = slices[layout[0][0]]['A']
    i_ext = i_sl['extent']

    for i_ax, (i_key, i_opt) in zip(previewaxes, color_options.items()):
        i_ax.imshow(np.ma.masked_less_equal(i_sl['data'], 0),
                    extent=[i_ext[0], i_ext[1], i_ext[3], i_ext[2]],
                    cmap=i_opt['cmap'], norm=i_opt['norm'], aspect='auto', interpolation='nearest')
        i_ax.set_ylim(depth_max_m, 0)
        i_ax.set_title(i_opt['title'], fontsize=9, loc='left')
        i_ax.set_ylabel('Depth (m)', fontsize=8)
        i_ax.tick_params(labelsize=8)

        i_sm = mpl.cm.ScalarMappable(norm=i_opt['norm'], cmap=i_opt['cmap'])
        i_cb = previewfig.colorbar(i_sm, ax=i_ax, orientation='vertical', pad=0.01, fraction=0.04)
        i_cb.set_ticks(i_opt['ticks'])
        i_cb.set_ticklabels([f'{t:g}' for t in i_opt['ticks']])
        i_cb.ax.minorticks_off()
        i_cb.ax.tick_params(labelsize=7)

    path_preview = f'{main_fig_dir}/{out_name}_cmap_preview.png'
    previewfig.savefig(path_preview, dpi=150)
    print(f'saved {path_preview}')

########################
