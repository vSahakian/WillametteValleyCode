#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 04 2026

Manuscript Figures 10, 11 and 12 (v4) redone from the waveforms (no stitching of single-station PNGs): East component, SRV 1D and USGS CVM
synthetics against the observations, with thinner lines, a faint zero line on the seismograms, a thinner grid behind the spectra and larger
axis labels. Every size is a parameter below.

Figure 10: ALVY | MONO (rows: Salem, Scotts Mills, Springfield)   Figure 11: WLOO | SAIL (rows: Salem, Scotts Mills)
Figure 12: COBRA, EYES, NOMA (one block each, stacked; Salem)
Each block: unfiltered observed (grey, small panel on top), low-pass filtered (fmax) observed (blue), SRV model (red) and USGS CVM (green)
waveforms, and the multitaper spectra of the unfiltered and filtered observation, the model and the CVM.
Output: <out_dir>/Figure<#>.png/.pdf    (# = 10, 11, 12)

The component of each trace is taken by its position in the stream, as in the original scripts (0 = East, 1 = North, 2 = Vertical, the
last three traces); the channel code and file name of every trace used are printed (print_channels) so the order can be checked.
Needs: obspy, multitaper, numpy, matplotlib. Run the whole script (python Figures10_12.py).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import obspy as obs
from multitaper import MTSpec
from glob import glob
from pathlib import Path


# %%
##### PARAMETERS

## ------------------------------------------------------------ paths
main_dir = '/Users/vjs/willamettevalley/wv_project'
out_dir = f'{main_dir}/figures/revisions/Figures10_12'
## observed data: <obs_dir> = main_dir/observed_data/<obs_folder>/waveforms/observed_data_1hz_snr/ ; synthetics: main_dir/synthetic_data/sac_files/<event>/<model>/
## (obs_folder verified for Springfield only: check salem_eq and scottsmills_eq)
events = {'salem': dict(title='Salem', obs_folder='salem_eq'),
          'scottsmills': dict(title='Scotts Mills', obs_folder='scottsmills_eq'),
          'springfield': dict(title='Springfield', obs_folder='springfield_eq')}
model_dir = 'srv_1d'                 # folder of the synthetics of the model (the main figures use srv_1d)
model_label = 'SRV 1D'
cvm_dir = 'steph'
cvm_label = 'USGS CVM'

## ------------------------------------------------------------ what to plot
## figure number in the manuscript: rows of blocks, each block = (station, event)
figures = {10: [[('ALVY', 'salem'), ('MONO', 'salem')],
                [('ALVY', 'scottsmills'), ('MONO', 'scottsmills')],
                [('ALVY', 'springfield'), ('MONO', 'springfield')]],
           11: [[('WLOO', 'salem'), ('SAIL', 'salem')],
                [('WLOO', 'scottsmills'), ('SAIL', 'scottsmills')]],
           12: [[('COBRA', 'salem')],
                [('EYES', 'salem')],
                [('NOMA', 'salem')]]}
components = ['E']                   # any of 'E', 'N', 'Z' (one row of panels each); the main figures show East
comp_index = {'E': 0, 'N': 1, 'Z': 2}                       # position in the last three traces of the stream
comp_names = {'E': 'East', 'N': 'North', 'Z': 'Vertical'}
fmax = 1.0                           # low-pass (Hz) of the filtered waveforms
mt_nw = 4                            # multitaper time-bandwidth product (as time_bandwidth=4 in the original mtspec call)
mt_kspec = 7                         # number of Slepian tapers (as number_of_tapers=7 in the original calls; at most 2*nw - 1)
print_channels = True                # print the channel code of each trace used (to check the component order)

## ------------------------------------------------------------ figure
block_w = 10.0                       # width (in) of one block
comp_h = 3.0                         # height (in) of the panels of one component in a block
block_gap_h = 1.35                   # space (in) between the blocks vertically: holds the time label of the block above and the title of the next
block_gap_w = 1.0                    # space (in) between the blocks horizontally: holds the y labels of the block on the right
grid_top, grid_bottom = 0.95, 0.03   # top and bottom of the blocks (fraction of the figure)
legend_gap = 0.55                    # distance (in) between the top of the blocks and the legend (clears the block titles)
t_lim = (0, 75)                     # s
spec_fmin = 0.063                    # Hz, left limit of the spectra
spec_ymin = 1e-8
lw_obs = 0.7                         # unfiltered (grey) seismogram (the original figures used 2.0 for everything)
lw_wave = 1.1                        # filtered observed seismogram (blue)
lw_model_wave = 1.6                  # SRV 1D (dashed red) and USGS CVM (green) seismograms
lw_spec = 1.3                        # spectra of the observations (grey, blue)
lw_model_spec = 1.8                  # spectra of the SRV 1D (dashed red) and USGS CVM (green)
lw_grid = 0.25                       # grid behind the spectra
grid_alpha = 0.5
lw_zero = 0.6                        # zero line of the seismograms
zero_alpha = 0.3                     # the zero line is faint
ls_syn, ls_cvm = '--', '-.'          # line styles of the model and the CVM, as in the original figures ('-' for solid)
c_obs, c_obs_filt, c_syn, c_cvm = 'dimgrey', 'navy', 'darkred', 'green'
fs_letter, fs_block, fs_title, fs_label, fs_tick, fs_legend = 26, 22, 16, 24, 14, 28     # fs_label: axis labels
letter_pad = 10                      # points between the a), b), ... letters and the block titles
title_offset = 24                    # points between the top of the unfiltered panel and the block title (clears the 'East' title)
dpi = 300


# %%
##### MAKE THE FIGURES

for i_fig, i_rows in figures.items():
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    n_c = len(components)
    n_br, n_bc = len(i_rows), max(len(r) for r in i_rows)
    fig_w = block_w * n_bc + block_gap_w * (n_bc - 1)
    fig_h = (comp_h * n_c * n_br + block_gap_h * (n_br - 1)) / (grid_top - grid_bottom)
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = fig.add_gridspec(n_br, n_bc, hspace=block_gap_h / (comp_h * n_c), wspace=block_gap_w / block_w, top=grid_top, bottom=grid_bottom,
                             left=0.0, right=1.0)
    i_letters = iter('abcdefghijklmnopqrstuvwxyz')
    n_r = 7 * n_c                                            # 6 grid rows per component + 1 spacer

    for j_r, j_row in enumerate(i_rows):
        for j_b, (i_st, i_ev) in enumerate(j_row):
            i_letter = next(i_letters)
            i_title = events[i_ev]['title']
            i_obs_dir = f'{main_dir}/observed_data/{events[i_ev]["obs_folder"]}/waveforms/observed_data_1hz_snr/'
            i_syn_dir = f'{main_dir}/synthetic_data/sac_files/{i_ev}/{model_dir}/'
            i_cvm_dir = f'{main_dir}/synthetic_data/sac_files/{i_ev}/{cvm_dir}/'
            if not (glob(f'{i_obs_dir}*{i_st}*_unfilt.sac') and glob(f'{i_syn_dir}{i_st}.*v') and glob(f'{i_cvm_dir}{i_st}.*v')):
                print(f'F{i_fig}: no data for {i_st} - {i_title}, block left empty')
                continue

            ## the traces (last three, as in the original scripts); filtered copies by low-pass
            i_obs = obs.read(f'{i_obs_dir}*{i_st}*_unfilt.sac')[-3:]
            i_obs_f = i_obs.copy().filter('lowpass_cheby_2', freq=fmax)
            i_syn = obs.read(f'{i_syn_dir}{i_st}.*v').filter('lowpass_cheby_2', freq=fmax)[-3:]
            i_cvm = obs.read(f'{i_cvm_dir}{i_st}.*v').filter('lowpass_cheby_2', freq=fmax)[-3:]
            if print_channels:
                for i_nm, i_s in [('obs', i_obs), ('model', i_syn), ('cvm', i_cvm)]:
                    print(f'F{i_fig} {i_st} {i_title} {i_nm}: ' + ', '.join(f'[{k}] {t.stats.channel}' for k, t in enumerate(i_s)))

            inner = outer[j_r, j_b].subgridspec(n_r, 5, hspace=1.2, wspace=1.0)
            for k_c, k_comp in enumerate(components):
                k_i = comp_index[k_comp]
                k_o, k_of, k_s, k_cv = i_obs[k_i], i_obs_f[k_i], i_syn[k_i], i_cvm[k_i]
                k_r0 = 7 * k_c

                ## spectra (multitaper, amplitude = sqrt of the power spectral density), adaptive weighting, nfft = npts as before
                k_sp = []
                for m_tr in (k_o, k_of, k_s, k_cv):
                    m_mt = MTSpec(m_tr.data, nw=mt_nw, kspec=mt_kspec, dt=m_tr.stats.delta, nfft=m_tr.stats.npts)
                    m_f, m_p = m_mt.rspec()
                    k_sp.append((np.ravel(m_f), np.sqrt(np.ravel(m_p))))
                k_t_obs = k_o.times()
                k_t_syn = np.arange(k_s.stats.npts) / k_s.stats.sampling_rate
                k_t_cvm = np.arange(k_cv.stats.npts) / k_cv.stats.sampling_rate
                k_last = (k_c == n_c - 1)

                ## panel 1: unfiltered observed
                ax1 = fig.add_subplot(inner[k_r0:k_r0 + 2, 0:3])
                ax1.axhline(0, c='k', lw=lw_zero, alpha=zero_alpha, zorder=0)
                ax1.plot(k_t_obs, k_o.data, c=c_obs, lw=lw_obs)
                ax1.set_xlim(t_lim)
                ax1.set_ylim(-np.abs(k_o.data).max(), np.abs(k_o.data).max())
                ax1.set_title(comp_names[k_comp], fontsize=fs_title)
                ax1.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                ax1.tick_params(labelsize=fs_tick, labelbottom=False)
                ax1.locator_params(tight=True, nbins=4)
                if k_c == 0:
                    ax1.annotate(f'{i_st} - {i_title}', xy=(0.0, 1.0), xycoords='axes fraction', xytext=(0, title_offset), textcoords='offset points', fontsize=fs_block, fontweight='bold', va='bottom')
                    ax1.annotate(f'{i_letter})', xy=(0.0, 1.0), xycoords='axes fraction', xytext=(-letter_pad, title_offset), textcoords='offset points', fontsize=fs_letter, fontweight='bold', va='bottom', ha='right')

                ## panel 2: filtered waveforms
                ax2 = fig.add_subplot(inner[k_r0 + 2:k_r0 + 6, 0:3])
                ax2.axhline(0, c='k', lw=lw_zero, alpha=zero_alpha, zorder=0)
                ax2.plot(k_t_obs, k_of.data, c=c_obs_filt, lw=lw_wave, zorder=1)
                ax2.plot(k_t_syn, k_s.data, c=c_syn, lw=lw_model_wave, alpha=0.7, ls=ls_syn)
                ax2.plot(k_t_cvm, k_cv.data, c=c_cvm, lw=lw_model_wave, alpha=0.7, ls=ls_cvm)
                k_lim = max(np.abs(k_of.data).max(), np.abs(k_s.data).max())
                ax2.set_xlim(t_lim)
                ax2.set_ylim(-k_lim, k_lim)
                ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                ax2.tick_params(labelsize=fs_tick, labelbottom=k_last)
                ax2.locator_params(tight=True, nbins=4)
                ax2.set_ylabel('vel (m/s)', fontsize=fs_label)
                if k_last:
                    ax2.set_xlabel('time (sec)', fontsize=fs_label)

                ## panel 3: spectra
                ax3 = fig.add_subplot(inner[k_r0 + 1:k_r0 + 6, 3:5])
                ax3.loglog(k_sp[0][0], k_sp[0][1], c=c_obs, lw=lw_spec, alpha=0.7)
                ax3.loglog(k_sp[1][0], k_sp[1][1], c=c_obs_filt, lw=lw_spec, alpha=0.7)
                ax3.loglog(k_sp[2][0], k_sp[2][1], c=c_syn, lw=lw_model_spec, alpha=0.7, ls=ls_syn)
                ax3.loglog(k_sp[3][0], k_sp[3][1], c=c_cvm, lw=lw_model_spec, alpha=0.7, ls=ls_cvm)
                ax3.set_xlim(spec_fmin, k_o.stats.sampling_rate / 2)
                ax3.set_ylim(spec_ymin, k_sp[0][1].max() * 3)
                ax3.grid(which='both', axis='both', lw=lw_grid, color='grey', alpha=grid_alpha)
                ax3.set_axisbelow(True)
                ax3.tick_params(labelsize=fs_tick, labelbottom=k_last)
                ax3.set_ylabel('Amps', fontsize=fs_label)
                if k_last:
                    ax3.set_xlabel('Freqs [Hz]', fontsize=fs_label)

    ## one legend for the whole figure
    i_h = [Line2D([], [], color=c_obs, lw=3, label='Observed'), Line2D([], [], color=c_obs_filt, lw=3, label='Observed filt'),
           Line2D([], [], color=c_syn, lw=3, ls=ls_syn, label=model_label), Line2D([], [], color=c_cvm, lw=3, ls=ls_cvm, label=cvm_label)]
    i_fig_h = fig.get_size_inches()[1]
    fig.legend(handles=i_h, handlelength=3.5, loc='lower center', ncol=4 if n_bc > 1 else 2, fontsize=fs_legend, frameon=False,
               bbox_to_anchor=(0.5, grid_top + legend_gap / i_fig_h))
    i_name = f'Figure{i_fig}'
    fig.savefig(f'{out_dir}/{i_name}.png', dpi=dpi, bbox_inches='tight')
    fig.savefig(f'{out_dir}/{i_name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'saved {out_dir}/{i_name}.png')
