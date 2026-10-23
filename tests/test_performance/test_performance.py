"""
Investigating lagg when running laser_beam library.
- Loading the library
- resolving paths
- running a simple example
"""
print("start")

# helper fct: print string and time
def print_time(string, timer = None):
    import time
    timer_new = time.perf_counter()
    
    # first one
    if timer == None:
        print(f"{string}")
    else:
        duration = timer_new - timer
        print(f"{string}: {duration:.4e} seconds")

    return timer_new



timer = print_time('start')

# load all libraries manualy (as requied by pyproject.toml)

import xarray as xr
import numpy as np
import pint_xarray 
import matplotlib.pyplot as plt
import scipy
import pandas as pd
import openpyxl
import h5py

timer = print_time('loading python libraries', timer)


import laser_beam as lb

timer = print_time('loading laser_beam', timer)


# define beam
i_nf = lb.create_beam_xy(
    #type='SuperGaussSquare',
    type='Gauss',
    func_params={
        'width_x': 20,
        'width_y': 20,
        #'order': 4,
    },
    axis_unit='mm',
    axis_pixelsize = 0.25,
    axis_x_N=401,
    axis_y_N=401,
)

i_nf_noise = lb.add_noise(i_nf,           
    label = "Input",
    amplitude=0.2,
    # x = (0.5,'mm'),
    # y = (0.5,'mm'),
)

# --- Math --------------------
# I -> E
e_nf_noise = lb.Int_to_Efield(i_nf_noise)

# FT: E(x) -> E(k) ('mm' -> 'rad/mm')
e_ff_noise = lb.fft_xy(e_nf_noise,
        label = "Far Field",
)


# E(k) -> I(k)
i_ff_noise = lb.Efield_to_Int(e_ff_noise)


# get coordinate info (ToDo: extract coordinate info to match create_beam fct.)
ff_coord_dict = lb.get_da_coord_dict(i_ff_noise)

# create mask
# create_beam_2D rather than create_beam_xy: the mask lives on the reciprocal
# axis, and combine_beams matches dimensions by name, so it has to be built on
# 'k_x'/'k_y' rather than on 'x'/'y'
ff_mask = lb.create_beam_2D(
    label = "Input",
    type='Square',
    # type='Gauss',
    func_params={
        'width_x': 1.5,
        'width_y': 1.5,
    },
    axis_1_unit='rad/mm',
    axis_2_unit='rad/mm',
    axis_1_pixelsize=ff_coord_dict['k_x']['delta'],
    axis_2_pixelsize=ff_coord_dict['k_y']['delta'],
    axis_1_N=ff_coord_dict['k_x']['n'],
    axis_2_N=ff_coord_dict['k_y']['n'],
    dim_1='k_x',
    dim_2='k_y',
    dim_1_label='$k_x$',
    dim_2_label='$k_y$',
)

# apply mask E(k) -> E'(k)
e_ff_filtered = lb.combine_beams(e_ff_noise, ff_mask,
    label = 'Far-Field filtered',
    operation='*',
    )

# E'(k) -> E'(k)
i_ff_filtered = lb.Efield_to_Int(e_ff_filtered)

# iFT: E'(k) -> E'(x)
e_nf_filtered = lb.fft_xy(e_ff_filtered,
    label = 'Output',
    direction='inverse')

# E'(x) -> I'(x)
i_nf_filtered = lb.Efield_to_Int(e_nf_filtered)

timer = print_time('calculations', timer)

# --- Figures -----------------------------

fig,ax = plt.subplots(2, 2,figsize=(8,8))

range_nf = 20
range_ff = 3

# NF in
lb.plot_2D(i_nf_noise,
    coord_range=range_nf,
    ax=ax[0,0],
)
# NF out
lb.plot_2D(i_nf_filtered,
    coord_range=range_nf,
    ax=ax[0,1])

# FF raw
lb.plot_2D(i_ff_noise,
    log_scale=True,
    # value_range = (1e-10, 1e3),
    #coord_range = 1,
    ax=ax[1,0],
)

# FF filtered
lb.plot_2D(i_ff_filtered,
    # value_range = (1e-10, 1e2),
    coord_range = range_ff,
    log_scale = True,
    ax = ax[1,1],
)

timer = print_time('preparing figures', timer)

plt.tight_layout()
plt.show()