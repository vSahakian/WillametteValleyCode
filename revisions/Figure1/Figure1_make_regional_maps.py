#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 6 2026

Remake of Figure 1: (a) regional data map, (b) station / basin depth map, and the two put side by side.

Replaces
    plot_regional_data_map.py   -> panel (a)   (was saved as figures/region_data_map.png)
    plot_station_loc_map.py     -> panel (b)   (Part 2, was saved as figures/st_loc_maps/paper_stations.png)
and the by-hand combination of the two with the big 'a)' 'b)' letters.

What changed compared with his scripts (everything is a parameter in the first cell):
    - cross section lines and their labels use the colour of the A, B, C labels in Figure 2
    - the DEM is lighter (transparency + weaker hillshade) in both (a) and (b)
    - inset: the valley outline colour / width, the land colour and the box colour / width are parameters
    - the place names, sub-basin names, earthquake codes and station names have a semi transparent
      white box behind them, are larger, and use one font; the legend has a semi transparent box
    - the cross section lines can be placed at the latitude of the SW4 slices used in Figure 2
      (cs_line_mode = 'slices'), or where his script put them ('original')
    - stations in (b) are picked by NAME instead of by row number

Needs: pandas, numpy, pygmt, shapely, matplotlib. Optional: pyproj (latitude of the Figure 2 slices).
Run the cells top to bottom. Output goes to <main_dir>/figures/revisions/Figure1/.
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
out_dir = f'{main_dir}/figures/revisions/Figure1'

## Input files (all under main_dir, same files as his scripts)
events_file = f'{main_dir}/observed_data/event_catalog_valevents.csv'
station_files = {'salem': f'{main_dir}/observed_data/salem_eq/metadata/snr_stations.csv',
                 'scottsmills': f'{main_dir}/observed_data/scottsmills_eq/metadata/snr_stations.csv',
                 'springfield': f'{main_dir}/observed_data/springfield_eq/metadata/snr_stations.csv'}
all_eq_stations_file = f'{main_dir}/observed_data/all_eq_st.csv'
wells_file = f'{main_dir}/wells_data/depth2units_wells.csv'
poly_outer_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_outer.csv'
poly_inner1_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner1.csv'
poly_inner2_file = f'{main_dir}/wv_poly_outlines/basin_depth_poly_inner2.csv'
ifile_eugspe = f'{main_dir}/ifiles/ifile_latlon_eugspe.txt'
grav_file = f'{main_dir}/grav_interp_depths/zzthick4.axyz'

## ------------------------------------------------------------ what to make
make_panel_a = True
make_panel_b = True
make_combined = True          # puts a) and b) side by side (needs both panels saved)
dpi_panels = 400              # the two panels (his panel a was 800: big files, slow)
dpi_combined = 300

## ------------------------------------------------------------ colours
## Colours can be '#RRGGBB' hex, or a GMT colour name ('red', 'gray50', ...), or 'r/g/b'.
## Cross section lines AND letters: the colour of the A, A', B, ... labels in Figure 2
cs_color = '#034754'
cs_pen_width = '1.3p'
cs_pen_style = '-.'            # dash-dot as before; '' = solid, '-' = dashed
cs_transparency = 0            # 0 = opaque (was 30)

## Where the three cross section lines are drawn:
# 'slices'   : at the latitude of the SW4 slices of Figure 2 (x = 240, 190, 100 km north of lat 43.4)
# 'original' : where his script put them (a station latitude + an offset, see below)
cs_line_mode = 'slices'
cs_x_m = {'A': 240000, 'B': 190000, 'C': 100000}      # SW4 x of the slices (m), from the Figure 2 file names
cs_lon_start, cs_lon_end = -124.19, -121.51           # W and E ends of the lines
cs_label_dy = 0.05                                    # degrees of latitude between the line and its letters
cs_label_dx = 0.07                                    # degrees of longitude: moves A, B, C in from the W end

## ------------------------------------------------------------ DEM (background topography) intensity
## Lighter DEM = less contrast with the symbols on top of it.
# dem_transparency : % of white mixed into the DEM. 0 = as before, 100 = no DEM.
# dem_shading      : hillshade, '+a<azimuth>+nt<contrast>+m<ambient>'. His default was '+a-45+nt1+m0'.
#                    Smaller contrast (nt0.6) = flatter. True = default shading, False = none.
dem_transparency = 45
dem_shading = '+a-45+nt0.6+m0'
dem_cmap = 'gray'
dem_series = (-14000, 5000)
water_color = 'whitesmoke'

## ------------------------------------------------------------ inset (the small map of the Pacific NW)
inset_land_color = '#DCDCDC'     # land (was 'gray' = 128 grey; lighter = less intense)
inset_water_color = 'white'
inset_valley_color = '#33046b'   # outline of the valley (was red)
inset_valley_width = '0.2p'      # was 0.2p
inset_box_color = '#2f59b5'      # the box showing the extent of the main map (was blue)
inset_box_width = '2p'
inset_frame = '+gwhite+p1p'      # background / border of the inset

## ------------------------------------------------------------ labels
label_fill = 'white@30'          # box behind the text, '@30' = 30 % transparent. None = no box
label_clearance = '0.05c/0.02c'  # room between the text and the edge of its box
place_font = 'Helvetica-Bold'
place_color = '25/25/112'
fs_place = 10                    # Eugene, Salem, Portland, SWV, NWV, TB (was 8, Bookman-Demi)
fs_event = 10                    # earthquake letters a, b, c (was 8)
fs_cs_letter = 12                # A, A', B, ... (was 10)
fs_legend = 8                    # legend text size
## The legend is kept narrow so it ends to the left of the 'A', 'B', 'C' letters. GMT cannot wrap a
## legend entry onto a second line, so the entries are short; change them here. The width is in cm
## and has to be at least as wide as the longest entry (text + symbol), otherwise the text sticks out.
legend_width = '2.9c'
legend_labels = {'outline': 'Basin outline', 'mcphee': 'McPhee region', 'stations': 'Stations',
                 'all_eq': 'All-EQ stations', 'wells': 'Wells', 'digi': 'Digitized wells',
                 'epicenter': 'EQ epicenter', 'cs': 'Cross section'}
legend_box = '+gwhite@15+p0.5p,gray50'   # background of the legend. None = no box
fs_station = 13                  # station names in (b) (was 12)
station_color = 'firebrick4'
fs_map_ticks = 14                # latitude / longitude annotations of panel (a) (his value)
fs_colorbar = 14                 # colour bar label of panel (b), before the scaling below
map_width_cm = 10                # width of both maps (his value)
## Panel (b) is taller than (a), so in the combined figure (same height) it is shrunk more and its text
## looks smaller. b_font_scale multiplies the tick labels, the colour bar and the scale bar text of (b)
## so they come out the same size as in (a). 'auto' = the ratio of the two map heights.
b_font_scale = 'auto'

## ------------------------------------------------------------ panel a: map extent and symbols
region_a = [-125.4, -121.4, 43.4, 46.3]
## NWV label and the end of its leader line (moved down: the label used to touch the B-B' line)
nwv_label = (-122.25, 45.00)
nwv_leader = ([-122.42, -122.9], [45.02, 45.05])
## ------------------------------------------------------------ panel b: map extent, stations to name
region_b = [-124.19, -121.51, 43.4, 46.1]
## station -> (dx, dy) shift of its name from the station, in degrees (his offsets)
stations_b = {'ALVY': (0.00, -0.09), 'MONO': (-0.25, 0.08), 'WLOO': (-0.18, 0.07), 'SAIL': (0.16, -0.07),
              'COBRA': (-0.18, 0.09), 'NOMA': (-0.06, -0.07), 'EYES': (-0.25, 0.00)}
## Event names in (b): index in the catalog (0 = Scotts Mills, 1 = Salem, 2 = Springfield) -> (name, dx, dy)
events_b = {0: ('Scotts Mills', 0.38, -0.03), 1: ('Salem', 0.28, -0.03), 2: ('Springfield', 0.38, -0.03)}
fs_event_name = 13               # (was 12)

## ------------------------------------------------------------ combined figure
fig_width_in = 11.0
fs_panel_letter = 30             # the big a) and b)
gap_in = 0.12                    # space between the two panels (inches)
trim_pad_px = 6                  # white border left around each panel after trimming it (pixels)
panel_letter_names = ('a)', 'b)')

## Projection of the SW4 / rfile model (only used for cs_line_mode = 'slices')
proj4_string = '+proj=tmerc +datum=NAD83 +units=m +lon_0=-124.19 +lat_0=43.4 +no_defs'
lat0 = 43.4


def gmt_color(c):
    """'#RRGGBB' -> 'r/g/b' (what GMT pens and fonts take); anything else is passed through."""
    if isinstance(c, str) and c.startswith('#') and len(c) == 7:
        return '/'.join(str(int(c[k:k + 2], 16)) for k in (1, 3, 5))
    return c


# %%
##### READ THE DATA

## Events: 0 Scotts Mills, 1 Salem, 2 Springfield
events = pd.read_csv(events_file)
evlon = events['longitude']
evlat = events['latitude']
evcode = events['Code']

## Stations of the three events
stations = {}
for i_event, i_file in station_files.items():
    stations[i_event] = pd.read_csv(i_file).drop_duplicates()
st_all_eq = pd.read_csv(all_eq_stations_file)               # stations that recorded all three events

## Wells; the digitized ones are picked by name
wells = pd.read_csv(wells_file)
digi_wells_names = ['Ira Baker', 'Porter', 'M & P Farms', 'HJ Miller ', 'Wolverton', 'Independence', 'Bruer ', 'Klohs ']
digi_wells = wells[np.isin(wells['SiteName'], digi_wells_names)]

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

## Basin depth (panel b): grid points of the ifile with depth > 0
i_if = np.genfromtxt(ifile_eugspe, skip_header=1)
i_pos = i_if[:, 2] > 0
eugspe_lons, eugspe_lats, eugspe_depths = i_if[i_pos, 0], i_if[i_pos, 1], i_if[i_pos, 2]

## Outline of the McPhee et al. gravity data region
i_grav = np.loadtxt(grav_file)
g_lons, g_lats = i_grav[:, 0].astype('float64'), i_grav[:, 1].astype('float64')
xpg = [g_lons.min(), g_lons.max(), g_lons.max(), g_lons.min(), g_lons.min()]
ypg = [g_lats.min(), g_lats.min(), g_lats.max(), g_lats.max(), g_lats.min()]


def map_height_cm(region, width_cm):
    """Height of a Mercator map (GMT projection M) of this region when it is width_cm wide."""
    merc_y = lambda lat: np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return width_cm * (merc_y(region[3]) - merc_y(region[2])) / np.radians(region[1] - region[0])


def trim_white(img, pad=6, thresh=0.985):
    """Cut the white border off a panel image (float RGB(A) array), keeping pad pixels."""
    ys, xs = np.where((img[..., :3] < thresh).any(axis=2))
    return img[max(ys.min() - pad, 0):ys.max() + pad + 1, max(xs.min() - pad, 0):xs.max() + pad + 1]


# %%
##### CROSS SECTION LINES: LATITUDE OF A, B, C

cs_lat = {}
if cs_line_mode == 'slices':
    ## SW4 x = metres north of lat0 (the rfile has az = 0). A line of constant x is almost, but not
    ## exactly, a line of constant latitude, so take the mean latitude along the slice (as the Figure 2
    ## latitude labels do).
    try:
        from pyproj import Transformer
        i_tr = Transformer.from_crs(proj4_string, 'EPSG:4326', always_xy=True)
        for i_letter, i_x in cs_x_m.items():
            i_y = np.linspace(0, 215000, 80)
            cs_lat[i_letter] = float(np.mean(i_tr.transform(i_y, np.full_like(i_y, i_x))[1]))
    except Exception:
        print('pyproj not found: latitude = lat0 + x / 111.195 km')
        for i_letter, i_x in cs_x_m.items():
            cs_lat[i_letter] = lat0 + i_x / 111195.0
elif cs_line_mode == 'original':
    ## His choice: a station latitude + offset (row numbers of the Salem station file)
    i_salem_lat = np.array(stations['salem']['st_lat'])
    cs_lat = {'A': i_salem_lat[88] + 0.03, 'B': i_salem_lat[63] - 0.09, 'C': i_salem_lat[20] + 0.03}
else:
    raise ValueError("cs_line_mode must be 'slices' or 'original'")
print('cross section latitudes:', {k: round(v, 3) for k, v in cs_lat.items()})


# %%
##### HELPERS (small functions that draw one kind of thing, so the panels below stay short)

def dem_background(fig):
    """The shaded DEM, made lighter by transparency and a weaker hillshade."""
    pygmt.makecpt(cmap=dem_cmap, series=dem_series)
    fig.grdimage('@earth_relief_03s', cmap=True, shading=dem_shading, transparency=dem_transparency, frame=True)


def put_text(fig, text, x, y, size, color, font='Helvetica-Bold', **kwargs):
    """Text with a semi transparent white box behind it, so it stays readable on any background."""
    fig.text(text=text, x=x, y=y, font=f'{size}p,{font},{gmt_color(color)}',
             fill=label_fill, clearance=label_clearance if label_fill else None, **kwargs)


# %%
##### PANEL (a): REGIONAL DATA MAP

if make_panel_a:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig = pygmt.Figure()
    with pygmt.config(FONT_ANNOT_PRIMARY=fs_map_ticks):
        fig.basemap(region=region_a, projection=f'M0/0/{map_width_cm}c', frame=True)   # (the north arrow is drawn once, at the end)
        dem_background(fig)
    fig.coast(water=water_color)

    ## Basin outline
    fig.plot(x=xpn_m, y=ypn_m, pen='0.6p,black', label=legend_labels['outline'])
    fig.plot(x=xph1_m, y=yph1_m, pen='0.6p,black')
    fig.plot(x=xph2_m, y=yph2_m, pen='0.6p,black')

    ## McPhee outline
    fig.plot(x=xpg, y=ypg, pen='1p,255/127/0,-', label=legend_labels['mcphee'])

    ## Cities: leader line, then name
    fig.plot(x=[-123.37, -123.1], y=[44.0, 44.05], pen=f'1p,{place_color}')
    fig.plot(x=[-123.42, -123.0], y=[44.95, 44.95], pen=f'1p,{place_color}')
    fig.plot(x=[-122.4, -122.76], y=[45.4, 45.45], pen=f'1p,{place_color}')
    put_text(fig, 'Eugene', -123.59, 44.0, fs_place, place_color, place_font)
    put_text(fig, 'Salem', -123.6, 44.95, fs_place, place_color, place_font)
    put_text(fig, 'Portland', -122.15, 45.4, fs_place, place_color, place_font)

    ## Sub-basins
    fig.plot(x=[-123.45, -123.1], y=[44.6, 44.5], pen=f'1p,{place_color}')
    fig.plot(x=nwv_leader[0], y=nwv_leader[1], pen=f'1p,{place_color}')
    fig.plot(x=[-123.23, -122.85], y=[45.73, 45.52], pen=f'1p,{place_color}')
    put_text(fig, 'SWV', -123.58, 44.6, fs_place, place_color, place_font)
    put_text(fig, 'NWV', nwv_label[0], nwv_label[1], fs_place, place_color, place_font)
    put_text(fig, 'TB', -123.27, 45.78, fs_place, place_color, place_font)

    ## Stations
    for i_n, i_event in enumerate(stations):
        fig.plot(x=stations[i_event]['st_lon'], y=stations[i_event]['st_lat'], style='t0.2c',
                 fill='77/175/74', pen='black', transparency=30, label=legend_labels['stations'] if i_n == 0 else None)
    fig.plot(x=st_all_eq['st_lon'], y=st_all_eq['st_lat'], style='t0.2c', fill='255/255/51', pen='black',
             transparency=30, label=legend_labels['all_eq'])

    ## Wells
    fig.plot(x=wells['Longitude'], y=wells['Latitude'], style='c0.2c', fill='152/78/163', pen='black',
             transparency=30, label=legend_labels['wells'])
    fig.plot(x=digi_wells['Longitude'], y=digi_wells['Latitude'], style='h0.2c', fill='55/126/184', pen='black',
             transparency=30, label=legend_labels['digi'])

    ## Earthquakes: star + letter
    fig.plot(x=evlon, y=evlat, style='a0.3c', fill='228/26/28', pen='black', label=legend_labels['epicenter'])
    put_text(fig, evcode, np.array(evlon) + 0.08, np.array(evlat) - 0.01, fs_event, 'brown')

    ## Inset
    with fig.inset(position='jBL+o0.01c', box=inset_frame, region=[-126.5, -119.2, 40, 48.2], projection='M3c'):
        fig.coast(land=gmt_color(inset_land_color), borders=[1, 2], shorelines='1/thin',
                  water=gmt_color(inset_water_color), area_thresh=10000)
        for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
            fig.plot(x=i_x, y=i_y, pen=f'{inset_valley_width},{gmt_color(inset_valley_color)}')
        ## box = extent of the main map
        fig.plot(data=[[region_a[0], region_a[2], region_a[1], region_a[3] + 0.05]], style='r+s',
                 pen=f'{inset_box_width},{gmt_color(inset_box_color)}')

    ## Cross section lines: colour of the A, B, C labels of Figure 2
    i_pen = f'{cs_pen_width},{gmt_color(cs_color)}' + (f',{cs_pen_style}' if cs_pen_style else '')
    for i_n, i_letter in enumerate('ABC'):
        fig.plot(x=[cs_lon_start, cs_lon_end], y=[cs_lat[i_letter]] * 2, pen=i_pen, transparency=cs_transparency,
                 label=legend_labels['cs'] if i_n == 0 else None)
        put_text(fig, i_letter, cs_lon_start + cs_label_dx, cs_lat[i_letter] + cs_label_dy, fs_cs_letter, cs_color)
        put_text(fig, i_letter + "'", cs_lon_end + 0.02, cs_lat[i_letter] + cs_label_dy, fs_cs_letter, cs_color)

    ## North arrow, scale, legend
    ## north arrow (the only one) and scale bar, as in his script
    fig.basemap(rose='JTR+o-1.4c+w0.9c+f1+l', map_scale='JBR+o-2.9/-0.6+w50')
    with pygmt.config(FONT_ANNOT_PRIMARY=f'{fs_legend}p'):
        fig.legend(position=f'jTL+w{legend_width}', box=legend_box)

    fig.savefig(f'{out_dir}/Figure1a_regional_data_map.png', dpi=dpi_panels)
    print('saved panel a')


# %%
##### PANEL (b): STATIONS AND BASIN DEPTH

if make_panel_b:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig = pygmt.Figure()
    ## Font scale: (b) is taller than (a), so its text has to be bigger to look the same in the combined figure
    i_fscale = map_height_cm(region_b, map_width_cm) / map_height_cm(region_a, map_width_cm) \
        if b_font_scale == 'auto' else float(b_font_scale)
    print(f'panel b: font scale {i_fscale:.2f} -> tick labels {fs_map_ticks * i_fscale:.1f} pt, '
          f'colour bar label {fs_colorbar * i_fscale:.1f} pt')
    with pygmt.config(FONT_ANNOT_PRIMARY=fs_map_ticks * i_fscale, FONT_ANNOT_SECONDARY=fs_map_ticks * i_fscale,
                      FONT_TITLE=fs_map_ticks * i_fscale, FONT_LABEL=fs_colorbar * i_fscale):
        fig.basemap(region=region_b, projection=f'M0/0/{map_width_cm}c', frame=True)
        dem_background(fig)

        ## Basin depth: one small dot per ifile grid point, coloured by depth
        pygmt.makecpt(cmap='abyss', reverse=True, series=[0, 5000])
        fig.plot(x=eugspe_lons, y=eugspe_lats, style='c0.01c', fill=eugspe_depths, cmap=True, transparency=50)

        fig.coast(water=water_color)
        fig.colorbar(position='JMB+w8c/0.8c', frame='af+lDepth (m)')
        ## scale bar, bottom right corner of the map (the same 50 km as in panel a)
        fig.basemap(map_scale='jBR+o0.5c/0.8c+w50')

        ## Earthquakes: yellow stars with their names
        fig.plot(x=evlon, y=evlat, style='a0.8c', fill='yellow', pen='black')
        for i_idx, (i_name, i_dx, i_dy) in events_b.items():
            put_text(fig, i_name, evlon[i_idx] + i_dx, evlat[i_idx] + i_dy, fs_event_name, 'black')

        ## Basin outline
        for i_x, i_y in ((xpn_m, ypn_m), (xph1_m, yph1_m), (xph2_m, yph2_m)):
            fig.plot(x=i_x, y=i_y, pen='0.7p,black')

        ## Stations used in the paper, picked by name from the Salem station file
        i_sal = stations['salem'].drop_duplicates('st_nm').set_index('st_nm')
        i_used = i_sal.loc[list(stations_b.keys())]
        fig.plot(x=i_used['st_lon'], y=i_used['st_lat'], style='t0.6c', fill='red', pen='black', transparency=30)
        for i_name, (i_dx, i_dy) in stations_b.items():
            put_text(fig, i_name, i_sal.loc[i_name, 'st_lon'] + i_dx, i_sal.loc[i_name, 'st_lat'] + i_dy,
                     fs_station, station_color)

    fig.savefig(f'{out_dir}/Figure1b_stations_basin_depth.png', dpi=dpi_panels)
    print('saved panel b')


# %%
##### COMBINE a) AND b) INTO ONE FIGURE

if make_combined:
    ## Cut the white border off both panels first, so the margins of the combined figure are tight
    i_imgs = [trim_white(plt.imread(f'{out_dir}/Figure1a_regional_data_map.png'), trim_pad_px),
              trim_white(plt.imread(f'{out_dir}/Figure1b_stations_basin_depth.png'), trim_pad_px)]
    i_aspects = [im.shape[1] / im.shape[0] for im in i_imgs]            # width / height of each panel

    ## Both panels get the same height; the figure width is fixed
    i_h_in = (fig_width_in - gap_in) / sum(i_aspects)
    i_top_in = fs_panel_letter / 72 * 1.05                            # a band just tall enough for the letters
    cfig = plt.figure(figsize=(fig_width_in, i_h_in + i_top_in))
    i_left_in = 0.0
    for i_im, i_aspect, i_letter in zip(i_imgs, i_aspects, panel_letter_names):
        i_w_in = i_aspect * i_h_in
        ij_axis = cfig.add_axes([i_left_in / fig_width_in, 0, i_w_in / fig_width_in, i_h_in / (i_h_in + i_top_in)])
        ij_axis.imshow(i_im)
        ij_axis.axis('off')
        cfig.text(i_left_in / fig_width_in, 1.0, i_letter, ha='left', va='top', fontsize=fs_panel_letter,
                  fontweight='bold')
        i_left_in += i_w_in + gap_in
    ## bbox_inches='tight' + a tiny pad: nothing but the panels and the letters is left on the page
    cfig.savefig(f'{out_dir}/Figure1.png', dpi=dpi_combined, bbox_inches='tight', pad_inches=0.02)
    cfig.savefig(f'{out_dir}/Figure1.pdf', dpi=dpi_combined, bbox_inches='tight', pad_inches=0.02)
    print(f'saved {out_dir}/Figure1.png and .pdf')
