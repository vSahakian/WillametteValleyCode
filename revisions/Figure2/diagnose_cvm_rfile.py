#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnose why the USGS CVM cross sections come out identical and basin-free.

Run once (in the sw4plots env). It reads stephenson_rfile2.rfile and answers three questions:
    1) Does the rfile reproduce the Crescent CVM viewer values at the same lon/lat points?
       (tried in both coordinate orders, so a north/east mix-up shows up)
    2) Do get_cross_section and get_z_profile give the same lines? Do different x give different lines?
    3) Does a map of Vs at 0.5 km show the Willamette Valley / Portland basin?
Everything is printed, and one map is saved. Send me the printout + the map.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from pySW4.prep import rfileIO

# %%
##### PARAMETERS

main_dir = '/Users/vjs/willamettevalley/wv_project'
cvm_rfile = f'{main_dir}/rfiles/usgs_cvm/stephenson_rfile2.rfile'
crescent_csv = f'{main_dir}/figures/revisions/usgs_slices/casc1.6_velmdl_xsection_data.csv'   # the viewer export
out_dir = f'{main_dir}/figures/revisions'

proj4_string = '+proj=tmerc +datum=NAD83 +units=m +lon_0=-124.19 +lat_0=43.4 +no_defs'
x_test_km = [100, 190, 240]          # the three slice positions (north, km)
depths_check_km = [0.0, 0.5, 1.0, 2.0]
map_step_km = 4                       # grid spacing of the Vs map (smaller = slower)
map_depth_km = 0.5

# %%
##### READ THE RFILE AND PRINT THE BLOCK HEADERS

model = rfileIO.read(cvm_rfile, 'all', verbose=False)
for i_b, i_block in enumerate(model.blocks):
    print(f'block {i_b}: hh={i_block.hh} ni/nj/nk=', getattr(i_block, 'ni', '?'), getattr(i_block, 'nj', '?'), getattr(i_block, 'nk', '?'),
          ' x_extent=', getattr(i_block, 'x_extent', '?'), ' y_extent=', getattr(i_block, 'y_extent', '?'))


def vs_profile(north_km, east_km):
    """Vs (m/s) with depth (km) at one point; -999 -> NaN"""
    i_z, i_p = model.get_z_profile(north_km, east_km)
    i_vs = np.array(i_p, dtype='float64')[:, 2]
    i_vs[i_vs == -999] = np.nan
    return np.asarray(i_z, dtype='float64'), i_vs


def vs_at_depth(north_km, east_km, depth_km):
    i_z, i_vs = vs_profile(north_km, east_km)
    i_ok = ~np.isnan(i_vs)
    if i_ok.sum() < 2:
        return np.nan
    return float(np.interp(depth_km, i_z[i_ok], i_vs[i_ok]))


# %%
##### 1) COMPARE WITH THE CRESCENT VIEWER AT THE SAME LON/LAT POINTS

from pyproj import Transformer
transformer = Transformer.from_crs('EPSG:4326', proj4_string, always_xy=True)   # lon, lat -> east, north (m)

import csv
i_rows = list(csv.DictReader(open(crescent_csv)))
print('\n=== 1) rfile vs Crescent viewer (Vs, m/s) ===')
for i_d in depths_check_km:
    i_sel = [r for r in i_rows if abs(float(r['depth']) - i_d) < 1e-6 and float(r['Vs']) > 0][::6]
    i_cres, i_ne, i_en = [], [], []
    for i_r in i_sel:
        i_e, i_n = transformer.transform(float(i_r['longitude']), float(i_r['latitude']))
        i_cres.append(float(i_r['Vs']))
        i_ne.append(vs_at_depth(i_n / 1000, i_e / 1000, i_d))    # (north, east): the order his z-surface script uses
        i_en.append(vs_at_depth(i_e / 1000, i_n / 1000, i_d))    # swapped, as a test
    i_cres, i_ne, i_en = map(np.array, (i_cres, i_ne, i_en))
    print(f'depth {i_d} km, {len(i_cres)} points:')
    print('   Crescent  ', i_cres.round(0)[:12])
    print('   rfile N,E ', i_ne.round(0)[:12], ' rms diff', np.sqrt(np.nanmean((i_ne - i_cres) ** 2)).round(0))
    print('   rfile E,N ', i_en.round(0)[:12], ' rms diff', np.sqrt(np.nanmean((i_en - i_cres) ** 2)).round(0))

# %%
##### 2) CROSS SECTION vs POINT SAMPLING, AND DOES x MATTER?

print('\n=== 2) get_cross_section vs get_z_profile ===')
east_km = np.arange(0, 215.01, 0.2)
lines_cs, lines_zp = {}, {}
for i_x in x_test_km:
    i_cs = model.get_cross_section(i_x, i_x, 0, 215)
    i_all = np.concatenate(i_cs.data, axis=0)
    i_all[i_all == -999] = np.nan
    lines_cs[i_x] = i_all[10, :, 2]                       # layer 10 (about 1 km down), Vs
    lines_zp[i_x] = np.array([vs_at_depth(i_x, i_e, 1.0) for i_e in east_km[::10]])
    print(f'x={i_x} km: cross_section Vs(1 km) min/max {np.nanmin(lines_cs[i_x]):.0f}/{np.nanmax(lines_cs[i_x]):.0f}; '
          f'point sampling min/max {np.nanmin(lines_zp[i_x]):.0f}/{np.nanmax(lines_zp[i_x]):.0f}')
print('cross_section lines identical for different x?',
      np.allclose(lines_cs[x_test_km[0]], lines_cs[x_test_km[1]], equal_nan=True),
      np.allclose(lines_cs[x_test_km[1]], lines_cs[x_test_km[2]], equal_nan=True))
print('point-sampled lines identical for different x?',
      np.allclose(lines_zp[x_test_km[0]], lines_zp[x_test_km[1]], equal_nan=True),
      np.allclose(lines_zp[x_test_km[1]], lines_zp[x_test_km[2]], equal_nan=True))
print('first rows of the Vs array in the cross section (z, then Vs at 5 columns):')
i_cs = model.get_cross_section(240, 240, 0, 215)
i_all = np.concatenate(i_cs.data, axis=0)
for i_k in range(4):
    print('  z=', i_cs.z[i_k], i_all[i_k, ::250, 2])
print('profile at (240, 100):', vs_profile(240, 100)[1][:6])

# %%
##### 3) MAP OF Vs AT map_depth_km

north_arr = np.arange(0, 378, map_step_km)
east_arr = np.arange(0, 216, map_step_km)
vs_map = np.full((north_arr.size, east_arr.size), np.nan)
for i_n, i_north in enumerate(north_arr):
    for i_e, i_east in enumerate(east_arr):
        vs_map[i_n, i_e] = vs_at_depth(i_north, i_east, map_depth_km)

csfig, ax = plt.subplots(figsize=(5, 8))
im = ax.imshow(vs_map, origin='lower', extent=[0, 216, 0, 378], cmap='viridis', vmin=600, vmax=3500)
for i_x in x_test_km:
    ax.axhline(i_x, color='w', lw=0.8)
ax.set_xlabel('East (km)')
ax.set_ylabel('North (km)')
ax.set_title(f'rfile Vs at {map_depth_km} km')
plt.colorbar(im, ax=ax, label='Vs (m/s)')
Path(out_dir).mkdir(parents=True, exist_ok=True)
csfig.savefig(f'{out_dir}/diagnose_cvm_vs_map.png', dpi=200, bbox_inches='tight')
print('\nsaved', f'{out_dir}/diagnose_cvm_vs_map.png')
print('Vs map min/max', np.nanmin(vs_map), np.nanmax(vs_map))
