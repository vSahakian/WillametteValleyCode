#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 2026

Remake of Figure 3: W-E Vs cross sections (A, B, C) for 4 SW4 models + the USGS CVM (read from
the Stephenson rfile), one shared colour bar in the bottom right subplot, approximate latitude
of each slice in the bottom left of each panel.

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
NORTH and y points EAST. A plane of constant x is therefore a W-E slice, and x also gives
the latitude of the slice (used for the latitude label in each panel).

The USGS CVM has no SW4 image files, so its slices are cut from the rfile at the SAME x as the
SW4 slices (pySW4 rfileIO get_z_profile, one profile per 0.2 km). The first run reads the >1 GB rfile and saves the
slices in <figures>/usgs_slices; later runs just load those small files.

To run: set the parameters in the first cell, then run the cells top to bottom.
Needs numpy, matplotlib, and pySW4 (pySW4 is only needed if use_demo = False).
Optional: pyproj (slightly more accurate latitude labels), cmcrameri (the 'batlow' colormap).
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import colors as mcolors
from glob import glob
from pathlib import Path
import re
import sys
import pySW4 as sw4
import pandas as pd


##### PARAMETERS and paths

## Switches:
# True = use made up slices (tests the layout, needs no SW4 files and no pySW4)
use_demo = False
# True = also make a figure that draws slice A once in every colour option
make_cmap_preview = False

## Colour option for the figure. Choices:
# 'gist_earth_orig' : his original colormap, linear scale
# 'batlow_log'      : Crameri batlow, log scale (needs cmcrameri, else falls back to cividis)
# 'viridis_log'     : viridis, log scale
# 'ylgnbu_log'      : YlGnBu reversed, log scale (sediment dark, rock pale)
# 'discrete_vs'     : viridis in 5 flat bins
# 'rdylbu_log'      : RdYlBu, log scale (slow = red)
cmap_choice = 'viridis_log'

## Vs limits (m/s) of the colour bar. vs_min is the minimum Vs in the models.
## Anything below vs_min is shown as the lowest colour, anything above vs_max as the highest.
vs_min = 600.0
vs_max = 3500.0

## Main directory
main_dir = '/Users/vjs/willamettevalley/wv_project'

## Main figure name:
figmain_name = 'Figure2'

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
## 'colorbar' marks the subplot that holds the shared colour bar
layout = [['EugSpe 1D', 'SRV 1D'],
          ['EugSpe SM', 'SRV SM'],
          ['USGS CVM', 'colorbar']]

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

## Latitude label in the bottom left of each panel: number of decimals (2 = 45.53, 1 = 45.5)
lat_decimals = 2

## SW4 / rfile geometry (copied from make_rfile_basin_model_1d.py)
proj4_string = '+proj=tmerc +datum=NAD83 +units=m +lon_0=-124.19 +lat_0=43.4 +no_defs'
lon0 = -124.19
lat0 = 43.4

## Output:
main_fig_dir = f'{main_dir}/figures/revisions/Figure2'
out_name = figmain_name + '_all_models_cs_Vs30histogram'
fig_dpi = 300

## USGS CVM, read from the Stephenson rfile (its own name in the layout above):
cvm_name = 'USGS CVM'
cvm_rfile = f'{main_dir}/rfiles/usgs_cvm/stephenson_rfile2.rfile'
## Where the extracted W-E slices are saved (so the rfile is only read once)
cvm_slice_dir = f'{main_fig_dir}/usgs_slices'
## Slice runs from y = start to y = end km EAST of the rfile origin. 215 is the value his rfile
## scripts use: the rfile is 1080 cells x 200 m = 216 km wide, so 215 km stays just inside it.
cvm_y_start_km = 0
cvm_y_end_km = 215
cvm_vs_max = 6000                # m/s, anything faster is a placeholder (rfile z = 0 layer is 9900)
cvm_dh_km = 0.2                  # spacing of the profiles along the slice (km), = rfile block 1 spacing
## Which of the 5 rfile properties is Vs. The order is (rho, vp, vs, qp, qs), so Vs = 2.
## (The script prints the mean Vp and Vs as a check: Vp must be the larger one.)
cvm_vs_index = 2
## The rfile has 100 m layers down to 1.2 km, 300 m layers to 9.9 km, 900 m below. The slice is
## resampled onto a regular depth grid with this spacing (m) for plotting.
cvm_dz_m = 100
## True = ignore the saved slices and read the rfile again
cvm_redo = False

## Figure dimensions (inches):
figure_dims = (7.5, 13.0)

## Spacing (these are the numbers that control how compact the figure is):
# panel_hspace : vertical gap between the A, B, C panels of one model (fraction of a panel height)
# block_gap    : height of the empty row between model blocks, in units of one panel height.
#                SMALLER = blocks closer together. It has to leave room for the 'Longitude' label
#                and the model name of the next block, so go down in small steps (0.6 was the old value).
# block_hspace : the gap added on each side of that empty row (same units as panel_hspace)
panel_hspace = 0.18
block_gap = 0.55
block_hspace = 0.2

## Colour bar (it sits in the bottom right slot, which is as tall as the 3 panels of a block):
# cbar_rows : relative heights of (space above the bar, the bar itself, space for ticks + label).
#             Smaller first number = bar moves UP. Bigger second number = thicker bar.
# cbar_side : empty width on each side of the bar relative to the bar (smaller = longer bar)
cbar_rows = (0.0, 0.25, 0.75)
cbar_side = 0.03
# cbar_raise : moves the colour bar (with its ticks and label) UP by this fraction of the figure height
cbar_raise = 0.011
# cbar_share : fraction of that bottom right slot (from the top) used by the colour bar; the rest holds
#              the station Vs30 histogram. Bigger = more room for the colour bar, less for the histogram.
cbar_share = 0.27

## Station Vs30 histogram (bottom right, under the colour bar). False = colour bar only, as before.
show_vs30_hist = True
## Station files of the three events (st_nm, st_lon, st_lat); stations are merged by name
station_files = [f'{main_dir}/observed_data/{ev}_eq/metadata/snr_stations.csv'
                 for ev in ('salem', 'scottsmills', 'springfield')]
## SRV 1D rfile (path from his rfile2z_surface.py) and the gridded Vs30 map (lon, lat, Vs30)
srv_rfile = f'{main_dir}/rfiles/wv_basin_model_1d/srv/rfile_srv_1d.rfile'
vs30_grid_file = f'{main_dir}/vs30/vs30_dom.xygt'
## Table of the Vs30 values per station (map, SRV 1D, USGS CVM), saved so the big files are only read once.
## A column that is missing from an existing table is computed and added; station_redo = True recomputes all.
station_table_file = f'{main_fig_dir}/station_vs30.csv'
station_redo = False             # True = recompute the table
vs30_depth_m = 30                # depth for the model average (m)
## Histogram: bin edges (m/s, log spaced to match the colour scale), colours, spacing
hist_bins = np.geomspace(100, 3000, 31)
hist_xticks = [100, 200, 500, 1000, 2500]
## colours (colour-blind safe, and different in lightness for grayscale); the CVM also gets a hatch
hist_colors = {'srv': '#034754', 'cvm': '#CC79A7', 'map': '#E69F00'}
hist_hatch = {'srv': None, 'cvm': '///', 'map': None}
hist_fill_alpha = 0.1           # transparency of the bin fill only; the outlines are always solid
hist_edge_lw = 1               # line width of the bin outlines
hist_ymin = 0.7                  # bottom of the log counts axis (counts are whole numbers, 1 is the smallest)
hist_ytop_factor = 3.0           # top of the axis = tallest bin x this (head room for the N label)
hist_yticks = [1, 10, 100]
hist_top_gap = 0.26              # space between the colour bar label and the histogram (relative units)
hist_left = 0.25                 # width reserved for the y tick labels + label (fraction of the slot width)
## histogram font sizes (points)
fs_hist_label = 15               # 'Vs30 (m/s)' and 'Stations'
fs_hist_ticks = 14               # tick labels
fs_hist_legend = 12.5            # legend and the N label
fs_panel = 15                    # the panel letters (a) ... (f)

## Colours:
corner_label_color = '#034754'     # the A, A', B, B', C, C' labels above each panel

## Key velocities (m/s) marked on the colour bar itself (GMM reference values).
## Each gets a black line across the bar and a bold, colour filled, outlined tick label.
## Set to [] to turn this off.
highlight_vs = [1000, 2500]

## Font sizes (points):
fs_axlabel = 13        # 'Longitude' and 'Depth (km)'
fs_ticks = 12          # tick labels on the cross sections
fs_lat = 12            # latitude label in each panel (inside the panel)
fs_scalebar = 11.5     # '50 km' under the scale bar (inside the panel)
fs_corner = 12         # the A, A', B, B', C, C' labels above each panel
fs_title = 14          # model names above the A panels
fs_cbar_ticks = 13     # colour bar tick labels
fs_cbar_label = 14     # 'Vs (m/s)'

## Label positions (smaller = closer to the panel):
corner_label_y = 1.0               # height of A / A' in axis fraction (was 1.01)
title_pad = 8                     # points between the panel and the model name (was 16)



# %%
##### COLOUR OPTIONS
## Each option bundles the colormap, the NORMALIZATION (how Vs maps onto the colormap) and the
## colour bar ticks. The normalization matters more than the colormap: a linear scale spends
## most of the colours on rock and squeezes the sediment into one dark band. A log scale gives
## the low velocities much more of the range.

## Colour bar ticks for the log options: vs_min first, then round numbers inside the range
log_ticks = [vs_min] + [t for t in (1000, 1500, 2500) if vs_min < t < vs_max] + [vs_max]

## batlow needs the cmcrameri package, fall back to cividis if it is not installed
try:
    import cmcrameri.cm as cmc
    batlow_cmap = cmc.batlow
    batlow_title = 'batlow, log'
except Exception:
    batlow_cmap = plt.get_cmap('cividis')
    batlow_title = 'cividis, log (cmcrameri not installed: pip install cmcrameri)'

discrete_bounds = [vs_min, 1000, 1500, 2000, 2500, vs_max]
discrete_cmap = plt.get_cmap('viridis', len(discrete_bounds) - 1)   # viridis sampled at 5 colours

color_options = {
    'gist_earth_orig': dict(cmap=plt.get_cmap('gist_earth'),
                            norm=mcolors.Normalize(vs_min, 3000, clip=True),   # clip: out of range values get the end colours
                            ticks=[vs_min, 1000, 2000, 3000],
                            title='gist_earth, linear (original colormap)'),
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
    

## Rough slice positions (m), estimated from where the lines sit in his Figure 1. Only used
## for the demo data.
demo_x = {'A': 237000.0, 'B': 192000.0, 'C': 113000.0}

## slices[model][letter] = dict with the data, extent, x position and file path
slices = {}

for i_row in layout:
    for i_model in i_row:

        ## The CVM (cut from the rfile below) and the colour bar slot have no SW4 image files
        if i_model in (cvm_name, 'colorbar'):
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
##### USGS CVM: W-E SLICES CUT FROM THE RFILE (saved to disk, so only slow the first time)

## The first SW4 model is the reference: the CVM is cut at exactly its A, B, C x positions.
## SW4 x and the rfile x are both measured north of the same origin (lat0 = 43.4 N).
ref_model = [m for r in layout for m in r if m in ims_dirs][0]
Path(cvm_slice_dir).mkdir(parents=True, exist_ok=True)

slices[cvm_name] = {}
cvm_model = None          # the rfile is only read if a saved slice is missing

for i_letter, i_sl in slices[ref_model].items():
    i_x_km = i_sl['x_m'] / 1000.0
    i_file = f"{cvm_slice_dir}/cvm_vs_x={i_sl['x_m']:.0f}m_dz{cvm_dz_m:g}_zmax{depth_max_m:g}.npz"

    if Path(i_file).exists() and not cvm_redo:
        ## Saved earlier: load it
        i_npz = np.load(i_file)
        i_vs = i_npz['vs']
        i_extent = [float(v) for v in i_npz['extent']]
        print(f'CVM slice {i_letter}: loaded {i_file}')
    else:
        ## Read the rfile (slow, >1 GB) once, then cut this slice
        if cvm_model is None:
            from pySW4.prep import rfileIO
            print('Reading the CVM rfile, this is slow the first time ...')
            cvm_model = rfileIO.read(cvm_rfile, 'all', verbose=False)

        ## Sample the rfile point by point with get_z_profile(north_km, east_km), the same call his
        ## rfile2z_surface.py uses for the Z1.0/Z2.5 maps. (get_cross_section gave identical slices
        ## for every x, so it is not used here.)
        i_east_km = np.arange(cvm_y_start_km, cvm_y_end_km + 1e-6, cvm_dh_km)
        i_prof = []
        for i_e in i_east_km:
            i_z, i_p = cvm_model.get_z_profile(i_x_km, i_e)        # i_p: (layers, 5) = rho, vp, vs, qp, qs
            i_prof.append(np.array(i_p, dtype='float64'))
        i_all = np.stack(i_prof, axis=1)                        # (layers, distance, 5)
        i_all[i_all == -999] = np.nan                          # -999 = no data
        i_z_km = np.asarray(i_z, dtype='float64')               # layer depths (km)
        i_dist_km = i_east_km                                  # distance along the slice (km)

        ## The top layer (z = 0) of this rfile holds a placeholder (Vs = 9900 m/s at the surface in the
        ## diagnostic). Treat anything above cvm_vs_max as bad and use the first layer below (0.1 km).
        i_bad = i_all[:, :, cvm_vs_index] > cvm_vs_max
        print(f'CVM slice {i_letter}: {int(i_bad.sum())} cells with Vs > {cvm_vs_max:g} m/s replaced (top layer)')
        i_all[i_bad, :] = np.nan
        i_top = np.isnan(i_all[0, :, cvm_vs_index])
        i_all[0, i_top, :] = i_all[1, i_top, :]

        ## Check the property order: Vp has to be larger than Vs
        i_vpmean = np.nanmean(i_all[:, :, 1])
        i_vsmean = np.nanmean(i_all[:, :, cvm_vs_index])
        print(f'CVM slice {i_letter}: x = {i_x_km:.1f} km, mean Vp = {i_vpmean:.0f}, mean property {cvm_vs_index} = {i_vsmean:.0f} m/s')
        if i_vsmean >= i_vpmean:
            print(f'WARNING: property {cvm_vs_index} is not smaller than Vp, so it is probably not Vs. Check cvm_vs_index.')

        ## Resample onto a regular depth grid: for each wanted depth take the last rfile layer
        ## at or above it (keeps the sharp basin edges, no smoothing between layers).
        i_zreg_km = np.arange(0, depth_max_m + 1, cvm_dz_m) / 1000.0
        i_rows = np.clip(np.searchsorted(i_z_km, i_zreg_km, side='right') - 1, 0, None)
        i_vs = i_all[i_rows, :, cvm_vs_index].astype('float32')

        ## Extent in meters as [y_min, y_max, z_min, z_max], padded by half a cell so cell
        ## centres sit on the sample positions (same convention as the SW4 slices above)
        i_dy = (i_dist_km[-1] - i_dist_km[0]) / (i_dist_km.size - 1) * 1000.0
        i_extent = [i_dist_km[0] * 1000.0 - i_dy / 2, i_dist_km[-1] * 1000.0 + i_dy / 2,
                    -cvm_dz_m / 2.0, depth_max_m + cvm_dz_m / 2.0]

        np.savez_compressed(i_file, vs=i_vs, extent=np.array(i_extent), x_m=i_sl['x_m'])
        print(f'CVM slice {i_letter}: saved {i_file}')

    slices[cvm_name][i_letter] = dict(data=i_vs, extent=i_extent, x_m=i_sl['x_m'], path=i_file)


# %%
##### STATION Vs30: SRV 1D MODEL, USGS CVM (TOP 30 m) AND THE Vs30 MAP, AT EVERY STATION OF THE STUDY

if show_vs30_hist:

    def rfile_vs30(model, north_km, east_km):
        """Vs30 of an rfile at each (north, east) point (km): travel time average of the top
        vs30_depth_m, Vs30 = 30 / sum(dz / Vs). The rfile layers are 100 m thick at the top, so Vs is
        interpolated linearly in depth between the layer values on a 1 m grid."""
        dz = 1.0
        zfine = np.arange(dz / 2, vs30_depth_m, dz)                   # layer mid points (m)
        out, n_badtop, z_last = [], 0, None
        for n_i, e_i in zip(north_km, east_km):
            try:
                z_i, p_i = model.get_z_profile(n_i, e_i)              # depth (km), (layers, 5)
                z_i = np.asarray(z_i, dtype='float64') * 1000.0       # -> m
                vs_i = np.array(p_i, dtype='float64')[:, 2]
            except Exception as err:
                print('[stations] profile failed at', n_i, e_i, err)
                out.append(np.nan)
                continue
            z_last = z_i
            ## -999 = no data, > cvm_vs_max = the z = 0 placeholder (9900) seen in the CVM rfile
            bad = np.isnan(vs_i) | (vs_i <= 0) | (vs_i > cvm_vs_max)
            n_badtop += int(bad[0])
            if (~bad).sum() < 2:
                out.append(np.nan)
                continue
            out.append(vs30_depth_m / np.sum(dz / np.interp(zfine, z_i[~bad], vs_i[~bad])))
        return np.array(out), n_badtop, z_last

    ## ---- the table: load it, or start it from the station files + the Vs30 map
    if Path(station_table_file).exists() and not station_redo:
        stations = pd.read_csv(station_table_file, dtype={'st_nm': str})
        print(f'stations: loaded {station_table_file} ({len(stations)} stations)')
    else:
        ## All stations of the three events, one row per station name (the same station is in
        ## several events, and the names 2172 / 7042 have to stay text)
        stations = pd.concat([pd.read_csv(f, dtype={'st_nm': str})[['st_nm', 'st_lon', 'st_lat']]
                              for f in station_files]).drop_duplicates('st_nm').reset_index(drop=True)
        print(f'stations: {len(stations)} unique stations in {len(station_files)} files')

        ## Vs30 from the gridded map: bilinear interpolation to each station.
        ## The file has 3 columns (lon, lat, Vs30), lat changes fastest, so it reshapes to (lon, lat).
        from scipy.interpolate import RegularGridInterpolator
        i_g = pd.read_csv(vs30_grid_file, sep=r'\s+', header=None).values
        i_glon = np.unique(i_g[:, 0])
        i_glat = np.unique(i_g[:, 1])
        assert np.allclose(i_g[:i_glat.size, 1], i_glat), 'vs30 grid is not ordered as expected'
        i_grid = i_g[:, 2].reshape(i_glon.size, i_glat.size)
        stations['vs30_map'] = RegularGridInterpolator((i_glon, i_glat), i_grid, bounds_error=False)(
            stations[['st_lon', 'st_lat']].values)

    ## ---- station position in the rfile: north / east (km) from the rfile origin
    try:
        from pyproj import Transformer
        i_east, i_north = Transformer.from_crs('EPSG:4326', proj4_string, always_xy=True).transform(
            stations['st_lon'].values, stations['st_lat'].values)
        i_east, i_north = np.asarray(i_east) / 1000, np.asarray(i_north) / 1000
    except Exception:
        print('[stations] pyproj not found, using a flat earth approximation for the station positions')
        i_north = (stations['st_lat'].values - lat0) * 111.195
        i_east = (stations['st_lon'].values - lon0) * 111.195 * np.cos(np.radians(stations['st_lat'].values))

    ## ---- Vs30 of each model rfile (only the columns that are not in the table yet)
    for i_col, i_path, i_name in (('vs30_srv1d', srv_rfile, 'SRV 1D'), ('vs30_cvm', cvm_rfile, 'USGS CVM')):
        if i_col in stations.columns:
            continue
        from pySW4.prep import rfileIO
        if i_col == 'vs30_cvm' and cvm_model is not None:
            i_model = cvm_model                                       # already read for the slices
        else:
            print(f'Reading the {i_name} rfile, this is slow ...')
            i_model = rfileIO.read(i_path, 'all', verbose=False)
        stations[i_col], i_n_badtop, i_zlast = rfile_vs30(i_model, i_north, i_east)
        print(f'{i_name} rfile: top layer (z = 0) was a bad value at {i_n_badtop} of {len(stations)} stations;'
              f' first depths of the last profile (m): {i_zlast[:4]}')
        if i_model is not cvm_model:
            del i_model                                               # free the memory (> 1 GB)
        Path(station_table_file).parent.mkdir(parents=True, exist_ok=True)
        stations.to_csv(station_table_file, index=False)
        print(f'stations: saved {station_table_file}')

    print(stations[['vs30_map', 'vs30_srv1d', 'vs30_cvm']].describe().round(0))


# %%
##### APPROXIMATE LATITUDE OF EACH SLICE

## With az = 0: SW4 x -> northing, SW4 y -> easting, and pyproj converts using the rfile
## projection. A constant x line is very slightly curved in lon/lat (a few km over the width),
## so take the mean latitude along the slice.
try:
    from pyproj import Transformer
    transformer = Transformer.from_crs(proj4_string, 'EPSG:4326', always_xy=True)   # always_xy: (east, north) order
except Exception:
    transformer = None
    print('[lat] pyproj not found, using lat = lat0 + x / 111.195 km (fine for a label)')

ref_slices = slices[layout[0][0]]       # x positions are the same for all models
slice_lat = {}                          # letter -> mean latitude of the slice
for i_letter, i_sl in ref_slices.items():
    if transformer is not None:
        i_y = np.linspace(i_sl['extent'][0], i_sl['extent'][1], 80)
        i_lon, i_lat = transformer.transform(i_y, np.full_like(i_y, i_sl['x_m']))
        slice_lat[i_letter] = float(np.mean(i_lat))
    else:
        slice_lat[i_letter] = lat0 + i_sl['x_m'] / 111195.0      # 1 degree latitude ~ 111.195 km
    print(f"slice {i_letter}: x = {i_sl['x_m'] / 1000:.0f} km, latitude ~ {slice_lat[i_letter]:.3f} N")


# %%
##### MAKE THE FIGURE

## Layout (a GridSpec is a grid of rectangles that axes are placed into):
##   +---------------------------------------------+
##   |  model 1 (A,B,C)    |  model 2 (A,B,C)      |
##   |---------- gap between blocks ---------------|
##   |  model 3 (A,B,C)    |  model 4 (A,B,C)      |
##   |---------- gap between blocks ---------------|
##   |  USGS CVM (A,B,C)   |  shared colour bar    |
##   +---------------------------------------------+
csfig = plt.figure(figsize=figure_dims)
panel_n = 0                      # counts the panels (a), (b), ... in the order they are drawn

## Sections: each block is 3 rows (A, B, C) followed by an empty spacer row (none after the
## last block). left/right/top/bottom are the page margins.
n_blocks = len(layout)
row_ratios = ([1, 1, 1, block_gap] * n_blocks)[:-1]
sections_gs = csfig.add_gridspec(len(row_ratios), 2, height_ratios=row_ratios, hspace=panel_hspace, wspace=0.07,
                                 left=0.09, right=0.985, top=0.96, bottom=0.04)

## ---------------------------------------------------------------- cross sections
for i_block, i_blockmodels in enumerate(layout):          # 0 = top block
    for i_col, i_model in enumerate(i_blockmodels):       # 0 = left column, 1 = right column

        ## The colour bar goes in this slot, it is drawn after the panels
        if i_model == 'colorbar':
            cbar_block, cbar_col = i_block, i_col
            continue

        for i_slice, i_letter in enumerate('ABC'):

            ## Axis for this panel (+4 skips the 3 rows of a block and the spacer row)
            ij_axis = csfig.add_subplot(sections_gs[i_block * 4 + i_slice, i_col])
            ij_sl = slices[i_model][i_letter]
            ij_ext = ij_sl['extent']                       # [y_min, y_max, z_min, z_max]
            ## All panels share the x range of the first SW4 model, so the longitude ticks and the
            ## scale bar are in the same place everywhere (the CVM slice is 215 km, not 216 km, wide)
            ij_ref = slices[ref_model][i_letter]['extent']

            ## Mask values <= 0 (no data flags) so they stay blank and a log scale never sees 0
            ij_data = np.ma.masked_less_equal(np.ma.masked_invalid(ij_sl['data']), 0)

            ## imshow draws the 2-D array as a picture. extent = (left, right, bottom, top).
            ## Row 0 of the array is drawn at the TOP, so top = z_min and bottom = z_max.
            ## Same call he used.
            ij_axis.imshow(ij_data, extent=[ij_ext[0], ij_ext[1], ij_ext[3], ij_ext[2]],
                           cmap=opt['cmap'], norm=opt['norm'],
                           aspect='auto',                  # fill the panel (depth is exaggerated)
                           interpolation='nearest')        # no smoothing, show the real grid cells
            ij_axis.set_ylim(depth_max_m, 0)               # depth increases downward, cut at 6 km
            ij_axis.set_xlim(ij_ref[0], ij_ref[1])


            ## Horizontal axis in longitude: convert each wanted longitude to the matching
            ## meter position (linear between the model west and east edges). Tick labels only
            ## on the bottom panel (C) of each block to reduce clutter.
            ij_xpos = np.interp(lon_ticks, [lon_min, lon_max], [ij_ref[0], ij_ref[1]])
            ij_axis.set_xticks(ij_xpos)
            if i_slice == 2:
                ij_axis.set_xticklabels([f'{abs(l):g}' for l in lon_ticks])     # no degree sign: bigger labels would collide
                ij_axis.set_xlabel('Longitude (\u00b0W)', fontsize=fs_axlabel)    # his said 'W-E (km)' but the ticks are degrees
            else:
                ij_axis.set_xticklabels([])

            ## Vertical axis: depth in km, labels only on the left column
            ij_axis.set_yticks(np.arange(0, depth_max_m + 1, 1000))
            if i_col == 0:
                ij_axis.set_yticklabels([str(k) for k in range(depth_max_m // 1000 + 1)])
                ij_axis.set_ylabel('Depth (km)', fontsize=fs_axlabel)
            else:
                ij_axis.set_yticklabels([])
            ij_axis.tick_params(labelsize=fs_ticks, length=3)

            ## Scale bar, lower right, in data coordinates so it is exactly scale_km long
            ij_width = ij_ref[1] - ij_ref[0]
            ij_xr = ij_ref[0] + 0.94 * ij_width            # bar ends 6% in from the right edge
            ij_xl = ij_xr - scale_km * 1000.0
            ij_ybar = 0.72 * depth_max_m
            ij_axis.plot([ij_xl, ij_xr], [ij_ybar, ij_ybar], color='k', lw=1)
            for k_x in (ij_xl, ij_xr):                     # end caps
                ij_axis.plot([k_x, k_x], [ij_ybar - 150, ij_ybar + 150], color='k', lw=1)
            ij_axis.text(0.5 * (ij_xl + ij_xr), ij_ybar + 280, f'{scale_km} km',
                         ha='center', va='top', fontsize=fs_scalebar)

            ## Approximate latitude of the slice, bottom left. transform=transAxes: coordinates
            ## are fractions of the panel (0,0 = lower left, 1,1 = upper right). The semi
            ## transparent white box keeps the text readable on any colour option.
            ij_axis.text(0.012, 0.05, f'{slice_lat[i_letter]:.{lat_decimals}f}\u00b0N',
                         transform=ij_axis.transAxes, ha='left', va='bottom', fontsize=fs_lat,
                         bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.5))

            ## Corner labels A ... A'  (\u2032 = prime)
            ij_axis.text(0.003, corner_label_y, i_letter, transform=ij_axis.transAxes, ha='left', va='bottom',
                         color=corner_label_color, fontweight='bold', fontsize=fs_corner)
            ij_axis.text(0.997, corner_label_y, i_letter + '\u2032', transform=ij_axis.transAxes, ha='right', va='bottom',
                         color=corner_label_color, fontweight='bold', fontsize=fs_corner)

            ## Model name above the A panel only (pad leaves room for the A / A' labels)
            if i_slice == 0:
                ij_axis.set_title(i_model, fontsize=fs_title, pad=title_pad)
                ## Panel letter (a), (b), ... above the top left corner of the A panel
                ij_axis.annotate(f'({chr(97 + panel_n)})', xy=(0, 1), xycoords='axes fraction',
                                 xytext=(0, 17), textcoords='offset points', ha='left', va='bottom',
                                 fontsize=fs_panel, fontweight='bold')
                panel_n += 1

## ---------------------------------------------------------------- ONE shared colour bar
## Put it in the 'colorbar' slot: a thin horizontal bar in the middle of that block (the slot
## covers the 3 rows of the block, split here into top gap / bar / room for ticks and label)
## The slot covers the 3 rows of the block. With the histogram it is split in two: colour bar on top.
cbar_full = sections_gs[cbar_block * 4:cbar_block * 4 + 3, cbar_col]
if show_vs30_hist:
    cbar_parts = cbar_full.subgridspec(2, 1, height_ratios=[cbar_share, 1 - cbar_share], hspace=0)
    cbar_region, hist_region = cbar_parts[0], cbar_parts[1]
else:
    cbar_region = cbar_full
cbar_slot = cbar_region.subgridspec(
    3, 3, width_ratios=[cbar_side, 1, cbar_side], height_ratios=list(cbar_rows), hspace=0)
cbar_axis = csfig.add_subplot(cbar_slot[1, 1])
cbar_pos = cbar_axis.get_position()                       # move the bar up (the ticks and label follow it)
cbar_axis.set_position([cbar_pos.x0, cbar_pos.y0 + cbar_raise, cbar_pos.width, cbar_pos.height])
## A ScalarMappable is a colour scale with no data attached, which is all colorbar() needs.
## It uses the same cmap and norm as the panels so the bar matches them exactly.
scalarmap = mpl.cm.ScalarMappable(norm=opt['norm'], cmap=opt['cmap'])
cbar = csfig.colorbar(scalarmap, cax=cbar_axis, orientation='horizontal')
cbar.set_ticks(opt['ticks'])
cbar.set_ticklabels([f'{t:g}' for t in opt['ticks']])    # plain numbers
cbar.ax.minorticks_off()                                 # log scales add clutter ticks
cbar.ax.tick_params(labelsize=fs_cbar_ticks)
cbar.set_label('Vs (m/s)', fontsize=fs_cbar_label)

## Mark the key velocities on the bar itself: a thin black line across the bar, and the tick
## label filled with the colour the bar has at that value, with a black outline so it stays
## readable. Set highlight_vs = [] to turn this off.
for i_v in highlight_vs:
    cbar.ax.axvline(i_v, color='k', lw=1.4)
for i_label in cbar.ax.get_xticklabels():
    for i_v in highlight_vs:
        if i_label.get_text() == f'{i_v:g}':
            i_label.set_fontweight('bold')
            i_label.set_color(opt['cmap'](opt['norm'](i_v)))                         # fill = bar colour at this Vs
            i_label.set_path_effects([pe.Stroke(linewidth=1.5, foreground='k'),      # black outline
                                      pe.Normal()])


## ---------------------------------------------------------------- station Vs30 histogram
if show_vs30_hist:
    ## bottom of this axis lines up with the bottom of the C panels (so its tick labels and label
    ## sit where the 'Longitude' label sits in the other panels)
    hist_slot = hist_region.subgridspec(2, 3, height_ratios=[hist_top_gap, 1], width_ratios=[hist_left, 1, 0.02],
                                        hspace=0, wspace=0)
    hist_axis = csfig.add_subplot(hist_slot[1, 1])

    ## One entry per histogram: column in the table, legend text, colour key (drawn bottom to top)
    hist_sets = [('vs30_cvm', 'USGS CVM', 'cvm'),            # drawn first = at the bottom
                 ('vs30_srv1d', 'SRV 1D model', 'srv'),
                 ('vs30_map', 'Vs30 map', 'map')]               # drawn last = on top
    i_ymax = 1
    for i_col, i_lab, i_key in hist_sets:
        i_vals = stations[i_col].dropna().values
        ## Each bin: transparent fill (alpha only on the face) + solid outline in the same colour.
        ## log=True makes the counts axis logarithmic and leaves empty bins undrawn.
        i_counts, _, _ = hist_axis.hist(i_vals, bins=hist_bins, log=True, label=i_lab,
                                        facecolor=mpl.colors.to_rgba(hist_colors[i_key], hist_fill_alpha),
                                        edgecolor=hist_colors[i_key], linewidth=hist_edge_lw,
                                        hatch=hist_hatch[i_key])
        i_ymax = max(i_ymax, i_counts.max())
    hist_axis.set_xscale('log')
    hist_axis.set_xlim(hist_bins[0], hist_bins[-1])
    hist_axis.set_xticks(hist_xticks)
    hist_axis.set_xticklabels([f'{t:g}' for t in hist_xticks])
    hist_axis.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    hist_axis.set_ylim(hist_ymin, i_ymax * hist_ytop_factor)
    hist_axis.set_yticks([t for t in hist_yticks if t < i_ymax * hist_ytop_factor])
    hist_axis.set_yticklabels([f'{t:g}' for t in hist_yticks if t < i_ymax * hist_ytop_factor])
    hist_axis.set_xlabel('Vs30 (m/s)', fontsize=fs_hist_label)
    hist_axis.set_ylabel('Stations', fontsize=fs_hist_label)
    hist_axis.tick_params(labelsize=fs_hist_ticks, length=4, width=1.1)
    hist_axis.tick_params(axis='y', which='minor', length=2)
    hist_axis.text(0.97, 0.96, f'N = {len(stations)}', transform=hist_axis.transAxes, ha='right', va='top',
                   fontsize=fs_hist_legend)
    ## Panel letter in the top left corner of the histogram (the next letter after the model panels)
    hist_axis.text(0.03, 0.96, f'({chr(97 + panel_n)})', transform=hist_axis.transAxes, ha='left', va='top',
                   fontsize=fs_panel, fontweight='bold')
    ## legend above the axis, so it can never cover the bars
    hist_axis.legend(fontsize=fs_hist_legend, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2,
                     frameon=False, handlelength=1.4, columnspacing=1.2, handletextpad=0.5)


# %%
##### SAVE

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
