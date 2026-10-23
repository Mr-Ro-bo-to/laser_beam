# test append_coord_theta() from propagete.py module

import numpy as np
import matplotlib.pyplot as plt

import laser_beam as lb

# define beam
i_nf = lb.create_beam_xy(
    type='Gauss',
    func_params={
        'width_x': 10,
        'width_y': 10,
    },
    axis_unit='mm',
)

# add wavelength and focal length as singleton dimension
i_nf = lb.add_singleton_dim(i_nf, dim='wavelength', long_name = 'λ', value = 1000, units = 'nm')
i_nf = lb.add_singleton_dim(i_nf, dim='focal_length', value = 500, units = 'mm')

e_nf = lb.Int_to_Efield(i_nf)

e_ff = lb.fft_xy(e_nf,label='Far-Field')

e_ff = lb.append_coord_theta(e_ff,axis = 'k_x')
e_ff = lb.append_coord_theta(e_ff,axis = 'k_y')

e_ff = lb.append_coord_focus_spatial(e_ff,axis = 'k_x')
e_ff = lb.append_coord_focus_spatial(e_ff,axis = 'k_y')

i_ff = lb.Efield_to_Int(e_ff)

i_ff = lb.set_statistics(i_ff)

# --- Print Results -------------------
# analytical
# focus_size_ana = 

# numeric
focus_size_x = i_ff.coords['x_focus'].attrs['spread']
focus_size_units = i_ff.coords['x_focus'].attrs['units']
print(f"spotsize, D(1/e2): {4*focus_size_x:.3f} ({focus_size_units})")

divergence_x = i_ff.coords['theta_x'].attrs['spread']
divergence_units = i_ff.coords['theta_x'].attrs['units']
print(f"divergence, D(1/e2): {4*divergence_x:.3f} ({divergence_units})")
# --- Figures -----------------------------
ff_range = 2

fig,ax = plt.subplots(1, 3,figsize=(12,5))

lb.plot_2D(i_nf,ax=ax[0])
lb.plot_2D(i_ff,log_scale=True, 
    coord_range=ff_range,
    #value_range=[1e-20,1],
    ax=ax[1])

lb.plot_2D(i_ff,
    log_scale=False,
    x = 'x_focus',
    y = 'y_focus',
    #coord_range=ff_range,
    ax=ax[2])

plt.tight_layout()
plt.show()