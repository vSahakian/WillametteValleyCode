#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 2026

Supplement waveform and spectra figures for the stations of manuscript Figures 10, 11 and 12 (v4), for the components that are not in the
main figures. The main figures show the East component only; here every station-earthquake pair of the figure is plotted for the
components in `components` (default East and Vertical, i.e. all but North; add 'N' to the list to get it too).

One figure per manuscript figure, with the station-earthquake pairs arranged like the main figure (the layout of each figure is set in
`figures`: rows of (station, event) blocks, lettered a), b), ... row by row). Each block has, for each component (one row of panels each):
    - the unfiltered observed waveform (grey, small panel on top)
    - the low-pass filtered (fmax = 1 Hz) observed (blue), SRV model (red) and USGS CVM (green) waveforms
    - the spectra (multitaper) of the unfiltered and filtered observation, the model and the CVM

Figure 10: ALVY | MONO (rows: Salem, Scotts Mills, Springfield)   Figure 11: WLOO | SAIL (rows: Salem, Scotts Mills)
Figure 12: COBRA, EYES, NOMA (one block each, stacked; Salem)
Output: <supp_dir>/F<#>WaveformPlots/F<#>WaveformPlots.png/.pdf     (# = number of the figure in the manuscript)

The component of each trace is taken by its position in the stream, as in the original scripts (0 = East, 1 = North, 2 = Vertical, the
last three traces); the channel code and file name of every trace used are printed (print_channels) so the order can be checked.
Needs: obspy, multitaper (pip install multitaper), numpy, matplotlib. Run the whole script (python Supplement_WaveformPlots.py).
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
supp_dir = f'{main_dir}/figures/revisions/supplement'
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
components = ['N', 'Z']              # any of 'E', 'N', 'Z' (one row of panels each)
comp_index = {'E': 0, 'N': 1, 'Z': 2}                       # position in the last three traces of the stream
comp_names = {'E': 'East', 'N': 'North', 'Z': 'Vertical'}
fmax = 1.0                           # low-pass (Hz) of the filtered waveforms
mt_nw = 4                            # multitaper time-bandwidth product (as time_bandwidth=4 in the original mtspec call)
mt_kspec = 7                         # number of Slepian tapers (as number_of_tapers=7 in the original calls; at most 2*nw - 1)
print_channels = True                # print the channel code of each trace used (to check the component order)

## ------------------------------------------------------------ figure
block_w = 10.0                       # width (in) of one block
comp_h = 3.6                         # height (in) of the panels of one component in a block
block_gap_h = 0.55                   # space between the blocks (fraction of the block size)
block_gap_w = 0.30
t_lim = (-5, 80)                     # s
spec_fmin = 0.063                    # Hz, left limit of the spectra
spec_ymin = 1e-8
lw = 1.2
c_obs, c_obs_filt, c_syn, c_cvm = 'dimgrey', 'navy', 'darkred', 'green'
fs_letter, fs_block, fs_title, fs_label, fs_tick, fs_legend = 26, 22, 16, 16, 13, 18
dpi = 300


# %%
##### MAKE THE FIGURES

for i_fig, i_rows in figures.items():
    i_out = f'{supp_dir}/F{i_fig}WaveformPlots'
    Path(i_out).mkdir(parents=True, exist_ok=True)
    n_c = len(components)
    n_br, n_bc = len(i_rows), max(len(r) for r in i_rows)
    fig = plt.figure(figsize=(block_w * n_bc + block_gap_w * block_w * (n_bc - 1), comp_h * n_c * n_br * 1.15))
    outer = fig.add_gridspec(n_br, n_bc, hspace=block_gap_h, wspace=block_gap_w)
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

            inner = outer[j_r, j_b].subgridspec(n_r, 5, hspace=1.4, wspace=1.1)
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
                ax1.plot(k_t_obs, k_o.data, c=c_obs, lw=lw)
                ax1.set_xlim(t_lim)
                ax1.set_ylim(-np.abs(k_o.data).max(), np.abs(k_o.data).max())
                ax1.set_title(comp_names[k_comp], fontsize=fs_title)
                ax1.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                ax1.tick_params(labelsize=fs_tick, labelbottom=False)
                ax1.locator_params(tight=True, nbins=4)
                if k_c == 0:
                    ax1.text(0.0, 2.05, f'{i_st} - {i_title}', transform=ax1.transAxes, fontsize=fs_block, fontweight='bold', va='bottom')
                    ax1.text(-0.2, 2.05, f'{i_letter})', transform=ax1.transAxes, fontsize=fs_letter, fontweight='bold', va='bottom', ha='right')

                ## panel 2: filtered waveforms
                ax2 = fig.add_subplot(inner[k_r0 + 2:k_r0 + 6, 0:3])
                ax2.plot(k_t_obs, k_of.data, c=c_obs_filt, lw=lw, zorder=0)
                ax2.plot(k_t_syn, k_s.data, c=c_syn, lw=lw, alpha=0.7)
                ax2.plot(k_t_cvm, k_cv.data, c=c_cvm, lw=lw, alpha=0.7)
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
                ax3.loglog(k_sp[0][0], k_sp[0][1], c=c_obs, lw=lw, alpha=0.7)
                ax3.loglog(k_sp[1][0], k_sp[1][1], c=c_obs_filt, lw=lw, alpha=0.7)
                ax3.loglog(k_sp[2][0], k_sp[2][1], c=c_syn, lw=lw, alpha=0.7)
                ax3.loglog(k_sp[3][0], k_sp[3][1], c=c_cvm, lw=lw, alpha=0.7)
                ax3.set_xlim(spec_fmin, k_o.stats.sampling_rate / 2)
                ax3.set_ylim(spec_ymin, k_sp[0][1].max() * 3)
                ax3.grid(which='both', axis='x')
                ax3.tick_params(labelsize=fs_tick, labelbottom=k_last)
                ax3.set_ylabel('Amps', fontsize=fs_label)
                if k_last:
                    ax3.set_xlabel('Freqs [Hz]', fontsize=fs_label)

    ## one legend for the whole figure
    i_h = [Line2D([], [], color=c_obs, lw=3, label='Observed'), Line2D([], [], color=c_obs_filt, lw=3, label='Observed filt'),
           Line2D([], [], color=c_syn, lw=3, label=model_label), Line2D([], [], color=c_cvm, lw=3, label=cvm_label)]
    fig.legend(handles=i_h, loc='upper center', ncol=4, fontsize=fs_legend, frameon=False, bbox_to_anchor=(0.5, 1.0 + 0.02 / n_br))
    i_name = f'F{i_fig}WaveformPlots'
    fig.savefig(f'{i_out}/{i_name}.png', dpi=dpi, bbox_inches='tight')
    fig.savefig(f'{i_out}/{i_name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'saved {i_out}/{i_name}.png')
