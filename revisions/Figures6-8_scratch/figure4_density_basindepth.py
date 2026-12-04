#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 2026

Figure 4, density version coloured by the BASIN DEPTH of the model: the same plane as figure4_density.py,

    x = |delta_s| - |delta_c|           < 0 : SRV closer to the observation than the CVM
    y =  delta_s  -  delta_c            < 0 : SRV simulation STRONGER than the CVM  (y = ln(syn_CVM / syn_SRV))

with every station coloured by the depth of the basin at its location, to see where the stations that are not
'SRV closer and stronger' sit (basin edge, basin center, Portland / Tualatin).

depth_source = 'ifile' (default): the basin depth that DEFINES the model, read from the ifile (ifile_latlon_srv.txt,
    columns lon, lat, depth in m, positive down; > 0 inside the basin). It is the depth of the basin / basement interface:
    for the SRV models the top of the Siletz River Volcanics (~3.5 km/s), for the EugSpe models the Eugene-Spencer contact
    (~2.5 km/s). Continuous, not limited to the rfile layer spacing.
depth_source = 'rfile_diff': the basin bottom that SW4 actually used: at each station the SRV rfile and the CVM rfile
    profiles are compared, and the depth is the deepest layer where Vs differs (rfile_diff_tol). Independent of which
    ifile was used. Quantized by the rfile layer spacing. Use this to check the ifile.
depth_source = 'z25': Z2.5 of the model (depth where Vs reaches 2.5 km/s) from the z_surface file written by
    rfile2z_surface.py (z25_source = 'zsurface') or computed from the rfile at the station (z25_source = 'rfile').
    Z2.5 is quantized by the rfile layers (multiples of 0.3 km), and the z_surface can be 0 where the rfile has the
    Vs = 9900 placeholder in its top layer.

Top row     2D kernel density: valley = filled purple contours, mountain = green lines. Stations: fill colour = depth,
            edge colour = group (purple valley / green mountain), diamond = valley, circle = mountain.
Bottom row  bottom_mode = 'depth_by_quadrant': depth of the stations in each of the four quadrants (one dot per station,
            black bar = median); or bottom_mode = 'quadrant_pct': percentage of the stations in each quadrant.

Inputs: the same flatfiles as figure4_density.py (with 'st_lon' and 'st_lat'). Needs: pandas, numpy, matplotlib, pyproj
(and pySW4 for z25_source = 'rfile'). Run the cells top to bottom.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pyproj import Transformer


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
out_dir = f'{main_dir}/figures/revisions/Figure4'
out_name = 'Figure4_density_basindepth'
resrat_dir = f'{main_dir}/residual_ratio_analysis'                           # <resrat_dir>/<event>/<model>_res_ff.csv

## ------------------------------------------------------------ what to plot
events_plot = [('salem', 'Salem'),
               ('scottsmills', 'Scotts Mills'),
               ('springfield', 'Springfield')]
model = 'srv_1d'
cvm_tag = 'steph'
im = 'pgv'

groups = ['in_valley', 'out_valley']
group_labels = ['Valley stations', 'Mountain stations']
group_colors = ['#762A83', '#1B7837']                 # purple, green (same as figure4_scatter.py)
group_cmaps = ['Purples', 'Greens']                   # colour of the filled / line contours

## ------------------------------------------------------------ basin depth at the stations
depth_source = 'ifile'           # 'ifile' = basin depth from the ifile; 'z25' = Z2.5 of the SRV rfile;
                                 # 'rfile_diff' = what SW4 actually ran: the deepest depth at which the SRV rfile differs from the CVM rfile
ifile_basin = f'{main_dir}/ifiles/ifile_latlon_srv.txt'       # lon lat depth(m); for the EugSpe models: ifile_latlon_eugspe.txt
ifile_k = 4                      # the depth at a station is the inverse-distance mean of its k nearest ifile points
ifile_max_dist_km = 3.0          # farther than this from every ifile point = no basin there (depth 0)

## (only for depth_source = 'rfile_diff'; needs pySW4, slow to start)
rfile_cvm_path = f'{main_dir}/rfiles/usgs_cvm/stephenson_rfile2.rfile'
rfile_diff_tol = 0.01            # a layer 'differs' if |Vs_SRV - Vs_CVM| > tol * Vs_CVM (0.01 = 1 %)

## (only for depth_source = 'z25')
z25_source = 'zsurface'          # 'zsurface' = read the z_surface file; 'rfile' = take it from the rfile at each station
zsurf_file = f'{main_dir}/z_surfaces/z_surface_wv_model'      # columns: lon lat x y z1.0 z2.5 (x, y, z in km); full domain
## (z_surface_valley_wv_model.xyz is zero outside the valley: use the full file, so the mountain stations get a value too)
rfile_path = f'{main_dir}/rfiles/wv_basin_model_1d/srv/rfile_srv_1d.rfile'     # SRV rfile: for z25_source = 'rfile' and for depth_source = 'rfile_diff'
proj4_string = '+proj=tmerc +datum=NAD83 +units=m +lon_0=-124.19 +lat_0=43.4 +no_defs'   # lon/lat -> the rfile's x, y
vs_target = 2500                 # m/s, Z2.5 = first depth where Vs >= this
vs_max = 6000                    # m/s, larger values (placeholders) are ignored when reading the rfile

depth_cmap = 'YlOrRd'            # colormap of the stations (any matplotlib name; avoid purple/green: those are the groups)
depth_reverse = False
depth_vmin = 0.0                 # km
depth_vmax = 'auto'              # 'auto' = 98th percentile of the valley stations, rounded up to 0.5 km, or a number (km)
point_edge_lw = 1.4              # edge of the stations = colour of the group
depth_label = None               # y label of the bottom row; None = automatic
bottom_mode = 'depth_by_quadrant'     # or 'quadrant_pct'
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
show_points = True               # the stations themselves, small, on top
point_size = 60
point_alpha = 0.9
point_markers = ['D', 'o']

## ------------------------------------------------------------ axes
lim = 1.6
lim_step = 0.5
unreachable_color = '#E6E6E6'
diag_color = 'gray'
fs_quad_text = 12
fs_quad_ticks = 11               # quadrant names under the bottom panels
x_label = r'$|\delta_{SRV}| - |\delta_{CVM}|$'
y_label = r'$\delta_{SRV} - \delta_{CVM} = \ln(syn_{CVM}/syn_{SRV})$'

## Arrows along the axes: what each direction means (axes fractions; same settings as figure4_scatter.py)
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

## ------------------------------------------------------------ quadrant bars
quad_order = ['lower left', 'lower right', 'upper left', 'upper right']
quad_labels = {'lower left': 'SRV closer,\nstronger', 'lower right': 'SRV farther,\nstronger',
               'upper left': 'SRV closer,\nweaker', 'upper right': 'SRV farther,\nweaker'}
bar_width = 0.38
bar_alpha = 0.9
ref_line = None                  # e.g. 25 draws a dashed line at 25 % (what an even split would give)

## ------------------------------------------------------------ figure
fig_width_in = 16.0
kde_h_in = 5.6
bar_h_in = 3.4
fs_title = 24
fs_panel_letter = 28
fs_ticks = 14
fs_label = 15
fs_legend = 14
panel_letters = ('a)', 'b)', 'c)')
dpi = 300

quad_names = {'lower left': (-1, -1), 'upper left': (-1, 1), 'lower right': (1, -1), 'upper right': (1, 1)}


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
##### READ THE DATA

col_model = f'{im}_{model}_res'
col_cvm = f'{im}_{cvm_tag}_res'
data = {}
for i_folder, i_title in events_plot:
    i_file = f'{resrat_dir}/{i_folder}/{model}_res_ff.csv'
    i_df = pd.read_csv(i_file)
    for i_col in (col_model, col_cvm, 'location', 'st_lon', 'st_lat'):
        if i_col not in i_df.columns:
            raise KeyError(f"column '{i_col}' not in {i_file}; columns that contain '{im}': "
                           f"{[c for c in i_df.columns if im in c]}")
    i_df = i_df[['st_lon', 'st_lat', 'location', col_model, col_cvm]].copy()
    i_df['x'] = np.abs(i_df[col_model]) - np.abs(i_df[col_cvm])
    i_df['y'] = i_df[col_model] - i_df[col_cvm]
    i_ok = np.isfinite(i_df['x'].values) & np.isfinite(i_df['y'].values)
    data[i_folder] = i_df[i_ok].reset_index(drop=True)


# %%
##### Z2.5 OF THE MODEL AT EVERY STATION, AND THE QUADRANT OF EVERY STATION

transformer = Transformer.from_crs('EPSG:4326', proj4_string, always_xy=True)      # lon, lat -> east, north (m)


def bilinear(ux, uy, zg, px, py):
    """Bilinear interpolation on a regular grid zg[len(ux), len(uy)] at the points (px, py); outside: edge value."""
    i_fx = np.interp(px, ux, np.arange(len(ux)))
    i_fy = np.interp(py, uy, np.arange(len(uy)))
    i_ix = np.clip(np.floor(i_fx).astype(int), 0, len(ux) - 2)
    i_iy = np.clip(np.floor(i_fy).astype(int), 0, len(uy) - 2)
    i_tx, i_ty = i_fx - i_ix, i_fy - i_iy
    return (zg[i_ix, i_iy] * (1 - i_tx) * (1 - i_ty) + zg[i_ix + 1, i_iy] * i_tx * (1 - i_ty)
            + zg[i_ix, i_iy + 1] * (1 - i_tx) * i_ty + zg[i_ix + 1, i_iy + 1] * i_tx * i_ty)


i_all_xy = pd.concat([d[['st_lon', 'st_lat']] for d in data.values()]).drop_duplicates()
i_east, i_north = transformer.transform(i_all_xy['st_lon'].values, i_all_xy['st_lat'].values)
i_east_km, i_north_km = i_east / 1000, i_north / 1000

if depth_source == 'ifile':
    i_if = pd.read_csv(ifile_basin, sep=r'\s+', skiprows=1, header=None, usecols=[0, 1, 2]).values
    i_lat0 = float(np.mean(i_all_xy['st_lat']))
    i_kx = np.cos(np.radians(i_lat0)) * 111.195                                  # km per degree of longitude / latitude
    i_fx = (i_if[:, 0] - i_all_xy['st_lon'].min()) * i_kx
    i_fy = (i_if[:, 1] - i_all_xy['st_lat'].min()) * 111.195
    i_z = np.zeros(len(i_all_xy))
    for i_k, (i_lo, i_la) in enumerate(zip(i_all_xy['st_lon'].values, i_all_xy['st_lat'].values)):
        i_d2 = (i_fx - (i_lo - i_all_xy['st_lon'].min()) * i_kx) ** 2 + (i_fy - (i_la - i_all_xy['st_lat'].min()) * 111.195) ** 2
        i_nn = np.argpartition(i_d2, ifile_k)[:ifile_k]
        if np.sqrt(i_d2[i_nn].min()) > ifile_max_dist_km:
            i_z[i_k] = 0.0
        else:
            i_w = 1.0 / (i_d2[i_nn] + 1e-6)
            i_z[i_k] = np.sum(i_w * i_if[i_nn, 2]) / np.sum(i_w) / 1000.0         # m -> km
    print(f'ifile: {len(i_if)} points, depth {i_if[:, 2].min():.0f} - {i_if[:, 2].max():.0f} m; '
          f'{int(np.sum(i_z > 0))} of {len(i_z)} stations have a basin depth > 0')
elif depth_source == 'rfile_diff':
    from pySW4.prep import rfileIO
    i_rf = rfileIO.read(rfile_path, 'all', verbose=False)
    i_rc = rfileIO.read(rfile_cvm_path, 'all', verbose=False)
    i_z = np.zeros(len(i_east_km))
    for i_k, (i_n, i_e) in enumerate(zip(i_north_km, i_east_km)):
        i_d1, i_p1 = i_rf.get_z_profile(i_n, i_e)                                  # SRV: depth (km), (layers, 5): rho vp vs qp qs
        i_d2, i_p2 = i_rc.get_z_profile(i_n, i_e)                                  # CVM
        i_d1, i_d2 = np.asarray(i_d1, dtype='float64'), np.asarray(i_d2, dtype='float64')
        i_v1, i_v2 = np.array(i_p1, dtype='float64')[:, 2], np.array(i_p2, dtype='float64')[:, 2]
        i_g2 = np.isfinite(i_v2) & (i_v2 > 0) & (i_v2 <= vs_max)
        i_v2i = np.interp(i_d1, i_d2[i_g2], i_v2[i_g2])                            # CVM Vs on the SRV depths
        i_g1 = np.isfinite(i_v1) & (i_v1 > 0) & (i_v1 <= vs_max)
        i_dif = i_g1 & (np.abs(i_v1 - i_v2i) > rfile_diff_tol * i_v2i)
        i_z[i_k] = i_d1[i_dif].max() if i_dif.any() else 0.0                       # deepest layer that differs = basin bottom
    print(f'rfile_diff: SRV and CVM rfiles differ at {int(np.sum(i_z > 0))} of {len(i_z)} stations; max depth {i_z.max():.2f} km')
elif z25_source == 'zsurface':
    i_skip = 1 if open(zsurf_file).readline().strip().lower().startswith('lon') else 0
    i_zs = pd.read_csv(zsurf_file, sep=r'\s+', comment='#', header=None, skiprows=i_skip,
                       names=['lon', 'lat', 'x', 'y', 'z1', 'bdepth'])
    i_ux, i_uy = np.unique(i_zs['x'].values), np.unique(i_zs['y'].values)
    if len(i_zs) != len(i_ux) * len(i_uy) or not np.allclose(i_zs['x'].values[::len(i_uy)], i_ux):
        raise ValueError(f'{zsurf_file} is not a regular x, y grid written x-major (as rfile2z_surface.py does)')
    i_zgrid = i_zs['bdepth'].values.reshape(len(i_ux), len(i_uy))
    print(f'z_surface: {len(i_ux)} x {len(i_uy)} grid points, Z2.5 = 0 at {100 * np.mean(i_zgrid == 0):.1f} % of them')
    i_z = bilinear(i_ux, i_uy, i_zgrid, i_east_km, i_north_km)
elif z25_source == 'rfile':
    from pySW4.prep import rfileIO
    i_rf = rfileIO.read(rfile_path, 'all', verbose=False)
    i_z = np.full(len(i_east_km), np.nan)
    for i_k, (i_n, i_e) in enumerate(zip(i_north_km, i_east_km)):
        i_depth, i_prop = i_rf.get_z_profile(i_n, i_e)                      # depth (km), (layers, 5): rho vp vs qp qs
        i_vs = np.array(i_prop, dtype='float64')[:, 2]
        i_depth = np.asarray(i_depth, dtype='float64')
        i_ok = np.isfinite(i_vs) & (i_vs > 0) & (i_vs <= vs_max)
        i_hit = np.where(i_vs[i_ok] >= vs_target)[0]
        i_z[i_k] = i_depth[i_ok][i_hit[0]] if len(i_hit) else i_depth[i_ok][-1]     # no 2.5 km/s found: deepest layer
else:
    raise ValueError("z25_source must be 'zsurface' or 'rfile'")

depth_name = {'ifile': 'Basin depth', 'rfile_diff': 'Basin depth (rfile)'}.get(depth_source, 'Z2.5')
depth_label_use = depth_label or f'{depth_name} at the station (km)'
z25_lookup = {(round(i_lo, 6), round(i_la, 6)): i_zz
              for i_lo, i_la, i_zz in zip(i_all_xy['st_lon'], i_all_xy['st_lat'], i_z)}
for i_folder, i_title in events_plot:
    i_df = data[i_folder]
    i_df['bdepth'] = [z25_lookup[(round(i_lo, 6), round(i_la, 6))] for i_lo, i_la in zip(i_df['st_lon'], i_df['st_lat'])]
    i_df['quad'] = ''
    for i_q, (i_sx, i_sy) in quad_names.items():
        i_df.loc[(np.sign(i_df['x']) == i_sx) & (np.sign(i_df['y']) == i_sy), 'quad'] = i_q
    i_v = i_df.loc[i_df['location'] == groups[0], 'bdepth']
    print(f"{i_title}: {depth_name} at the valley stations: median {i_v.median():.2f} km, range {i_v.min():.2f} - {i_v.max():.2f}"
          f"; at the mountain stations: median {i_df.loc[i_df['location'] == groups[1], 'bdepth'].median():.2f} km")
    if depth_source == 'z25' and (i_v <= 0).mean() > 0.5:
        print('   WARNING: Z2.5 is 0 at most valley stations. The z_surface was probably made with the Vs = 9900 placeholder in the '
              "rfile's top layer; try z25_source = 'rfile'.")

i_vv = np.concatenate([d.loc[d['location'] == groups[0], 'bdepth'].values for d in data.values()])
vmax_z = float(np.ceil(np.nanpercentile(i_vv, 98) / 0.5) * 0.5) if depth_vmax == 'auto' else float(depth_vmax)
vmax_z = max(vmax_z, depth_vmin + 0.5)
z_top = float(np.nanmax([d['bdepth'].max() for d in data.values()])) * 1.08
depth_cm = plt.get_cmap(depth_cmap + ('_r' if depth_reverse and not depth_cmap.endswith('_r') else ''))
print(f'colour scale of the depth: {depth_vmin} - {vmax_z} km')

i_max = max(max(np.abs(d['x']).max(), np.abs(d['y']).max()) for d in data.values())
L = float(np.ceil(i_max * 1.05 / lim_step) * lim_step) if lim == 'auto' else float(lim)
i_out = int(sum(((np.abs(d['x']) > L) | (np.abs(d['y']) > L)).sum() for d in data.values()))
if i_out:
    print(f'WARNING: {i_out} stations fall outside the +/- {L} axes (increase lim)')
grid = np.linspace(-L, L, kde_grid)

## Percentage of each group in each quadrant (stations exactly on an axis are in no quadrant)
pct, cnt = {}, {}
for i_folder, i_title in events_plot:
    i_df = data[i_folder]
    for i_group in groups:
        i_sub = i_df[i_df['location'] == i_group]
        for i_q, (i_sx, i_sy) in quad_names.items():
            i_n = int(((np.sign(i_sub['x']) == i_sx) & (np.sign(i_sub['y']) == i_sy)).sum())
            cnt[(i_folder, i_group, i_q)] = i_n
            pct[(i_folder, i_group, i_q)] = 100 * i_n / max(len(i_sub), 1)
print(f'axes +/- {L}')


# %%
##### THE FIGURE

Path(out_dir).mkdir(parents=True, exist_ok=True)
n_col = len(events_plot)
fig_h_in = kde_h_in + bar_h_in
fig, axs = plt.subplots(2, n_col, figsize=(fig_width_in, fig_h_in), gridspec_kw={'height_ratios': [kde_h_in, bar_h_in]})

for i_c, (i_folder, i_title) in enumerate(events_plot):
    ij_k, ij_b = axs[0, i_c], axs[1, i_c]
    i_df = data[i_folder]

    ## ---------------- density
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
        if show_points:
            ij_k.scatter(i_sub['x'], i_sub['y'], marker=i_mk, s=point_size, c=i_sub['bdepth'], cmap=depth_cm,
                         vmin=depth_vmin, vmax=vmax_z, alpha=point_alpha, edgecolor=i_col, linewidth=point_edge_lw,
                         zorder=4)
    ij_k.set_xlim(-L, L)
    ij_k.set_ylim(-L, L)
    ij_k.set_aspect('equal')
    ij_k.set_title(i_title, fontsize=fs_title, pad=10)
    ij_k.text(0.0, 1.02, panel_letters[i_c], transform=ij_k.transAxes, fontsize=fs_panel_letter, fontweight='bold',
              ha='left', va='bottom')
    ij_k.tick_params(labelsize=fs_ticks)
    ij_k.set_xlabel(x_label, fontsize=fs_label)
    if i_c == 0:
        ij_k.set_ylabel(y_label, fontsize=fs_label)
    else:
        ij_k.set_yticklabels([])
    add_direction_arrows(ij_k, i_c == 0)

    ## ---------------- bottom row
    i_xpos = np.arange(len(quad_order))
    if bottom_mode == 'quadrant_pct':
        for i_g, (i_group, i_lab, i_col) in enumerate(zip(groups, group_labels, group_colors)):
            i_off = (i_g - 0.5) * bar_width
            i_h = [pct[(i_folder, i_group, i_q)] for i_q in quad_order]
            i_bars = ij_b.bar(i_xpos + i_off, i_h, width=bar_width, color=i_col, alpha=bar_alpha, edgecolor='black',
                              linewidth=0.8, zorder=3)
            for i_bar, i_q in zip(i_bars, quad_order):
                ij_b.text(i_bar.get_x() + i_bar.get_width() / 2, i_bar.get_height() + 1.0,
                          str(cnt[(i_folder, i_group, i_q)]), ha='center', va='bottom', fontsize=fs_quad_text)
        ij_b.set_ylim(0, 100)
        ij_b_label = '% of the stations of the group'
    else:
        i_rng = np.random.default_rng(0)
        for i_g, (i_group, i_lab, i_col) in enumerate(zip(groups, group_labels, group_colors)):
            i_off = (i_g - 0.5) * 0.36
            for i_p, i_q in zip(i_xpos, quad_order):
                i_zz = i_df.loc[(i_df['location'] == i_group) & (i_df['quad'] == i_q), 'bdepth'].values
                if len(i_zz) == 0:
                    continue
                ij_b.scatter(i_p + i_off + (i_rng.random(len(i_zz)) - 0.5) * 2 * strip_jitter, i_zz, s=strip_size,
                             color=i_col, alpha=strip_alpha, edgecolor='black', linewidth=0.4, zorder=3)
                ij_b.plot([i_p + i_off - 0.14, i_p + i_off + 0.14], [np.median(i_zz)] * 2, color='black', lw=2.5, zorder=4)
                ij_b.text(i_p + i_off, 1.01, str(len(i_zz)), transform=ij_b.get_xaxis_transform(), ha='center',
                          va='bottom', fontsize=fs_quad_text)
        ij_b.set_ylim(0, z_top)
        ij_b_label = depth_label_use
    if ref_line is not None and bottom_mode == 'quadrant_pct':
        ij_b.axhline(ref_line, color='gray', ls='--', lw=1, zorder=2)
    ij_b.set_xlim(-0.6, len(quad_order) - 0.4)
    ij_b.set_xticks(i_xpos)
    ij_b.set_xticklabels([quad_labels[i_q] for i_q in quad_order], fontsize=fs_quad_ticks)
    ij_b.tick_params(axis='y', labelsize=fs_ticks)
    ij_b.set_axisbelow(True)
    ij_b.grid(axis='y', color='#DDDDDD', lw=1)
    for i_s in ('top', 'right'):
        ij_b.spines[i_s].set_visible(False)
    if i_c == 0:
        ij_b.set_ylabel(ij_b_label, fontsize=fs_label)
    else:
        ij_b.set_yticklabels([])

fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=i_col, edgecolor='black', alpha=bar_alpha, label=i_lab)
                    for i_lab, i_col in zip(group_labels, group_colors)],
           loc='lower center', ncol=len(groups), fontsize=fs_legend, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.105, right=0.925, top=0.93, bottom=0.12, wspace=0.12, hspace=0.62)
i_cax = fig.add_axes([0.945, 0.60, 0.013, 0.30])
i_cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(depth_vmin, vmax_z), cmap=depth_cm), cax=i_cax)
i_cb.set_label(f'{depth_name} (km)', fontsize=fs_label)
i_cb.ax.tick_params(labelsize=fs_ticks)
fig.savefig(f'{out_dir}/{out_name}.png', dpi=dpi)
fig.savefig(f'{out_dir}/{out_name}.pdf', dpi=dpi)
print(f'saved {out_dir}/{out_name}.png and .pdf')
