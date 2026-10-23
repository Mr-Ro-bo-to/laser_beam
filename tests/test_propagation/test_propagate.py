# test fct propagate from propagete.py module


import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


import laser_beam as lb


# --- Define input --------

#
i_nf = lb.create_beam_xy(
    type='SuperGaussSquare',
    #type='Gauss',
    func_params={'width_x': 1, 'width_y': 1, 'order': 10},
    axis_unit='mm', axis_pixelsize = 0.02, axis_x_N=101, axis_y_N=101,
)

# i_nf = lb.add_singleton_dim(i_nf,
#     dim = 'wavelength',
#     value = 1000,
#     units = 'nm',
#     long_name = 'λ',
# )

wavelengths = xr.DataArray(
    [0.5, 1, 0.5], 
    #[1],
    dims=['wavelength'],
    #name='Intensity',
    coords={
        'wavelength': (['wavelength'], [700, 800, 900], {'units': 'nm', 'long_name': 'λ'})
        #'wavelength': (['wavelength'], [1000], {'units': 'nm', 'long_name': 'λ'})
    }
)
# ToDo: build wrapper fct that handles proper operation with broadcasting, attribute conservation, units
i_nf = i_nf * wavelengths
i_nf.name = 'Intensity'

z_values = arr = np.linspace(-100, 100, 41)

distance = xr.DataArray(
    data=z_values,
    dims=['z'],
    attrs={'units': 'mm', 'long_name': 'Propagation'},
    coords={
        'z': (['z'], z_values, {'units': 'mm', 'long_name': 'Propagation'}) # <-- Attached to the Axis Index
    }
)

# --- Propagate -------

# I -> E
e_nf = lb.Int_to_Efield(i_nf)

e_ff = lb.fft_xy(e_nf, label='Far-Field')

e_ff = lb.propagate(e_ff, distance = distance)

e_nf_p = lb.fft_xy(e_ff, direction='inverse', label='Pragation')
# 

i_nf_p = lb.Efield_to_Int(e_nf_p)

i_nf_crossection = lb.cross_section(i_nf_p, x = (-0.1,0.1,'mm'))



### -- Figures ------------
#i_nf_plot = i_nf.mean(dim='wavelength')
i_nf_plot = i_nf.sel(wavelength=800)
i_nf_crossection_plot = i_nf_crossection.sel(wavelength=800)

fig,ax = plt.subplots(1, 2,figsize=(10,4))

lb.plot_2D(i_nf_plot,
    ax = ax[0])

lb.plot_2D(i_nf_crossection_plot,
    x = 'z',
    y = 'y',
    aspect_match = False,
    ax = ax[1],
)

plt.tight_layout()
plt.show()

pass