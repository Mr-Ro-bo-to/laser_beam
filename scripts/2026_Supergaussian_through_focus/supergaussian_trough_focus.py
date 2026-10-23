# how does suppergaussian evolve through focus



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

import matplotlib.pyplot as plt
import numpy as np

import laser_beam as lb

timer = print_time('loading libraries', timer)

# --- Define Input ----------

# input parameter
beam_width = 10
beam_unit = 'cm'
beam_N = 200
pixel_size = beam_width * 0.04 # good FF resolution
wavelength = 800
wavelength_unit = 'nm'
focal_lenght = 200
focal_length_unit = 'cm'

propagation_values = arr = np.linspace(-4, 4, 81)
propagation_unit = 'mm'

# construct beam object
beam_nf_I = lb.create_beam_xy(
    type="SuperGaussSquare",
    label="Near Field",
    name = "Intensity",
    units = "arb.u.",
    func_params={
        'width_x': beam_width,
        'width_y': beam_width,
        'order': 10,
    },
    axis_unit=beam_unit,
    axis_pixelsize=pixel_size,
    axis_x_N=beam_N,
    axis_y_N=beam_N,
)

# append wavelength and focal length
beam_nf_I = lb.add_singleton_dim(beam_nf_I, dim='wavelength', long_name = 'λ', value = wavelength, units = wavelength_unit)
beam_nf_I = lb.add_singleton_dim(beam_nf_I, dim='focal_length', value = focal_lenght, units = focal_length_unit)


# define propagation coordinate


distance = lb.create_coord_da(
    values =propagation_values, 
    dim = 'z', 
    units= propagation_unit, 
    long_name = 'Propagation',
)

### --- Propagation

# I(x,y) -> E(x,y)
beam_nf_E = lb.Int_to_Efield(beam_nf_I)



# E(x,y) -> E(kx,ky)
beam_ff_E = lb.fft_xy(beam_nf_E)

# append focal spot coordinate f_x(kx,wl,fl)
beam_ff_E = lb.append_coord_focus_spatial(beam_ff_E, axis='k_x')
beam_ff_E = lb.append_coord_focus_spatial(beam_ff_E, axis='k_y')


# take focus as new nearfield: use x/y_focus as new x coordinates
beam_nf_E_focus = beam_ff_E.squeeze() # xr. workaround
beam_nf_E_focus = beam_nf_E_focus.swap_dims({'k_x': 'x_focus', 'k_y': 'y_focus'})
beam_nf_E_focus = beam_nf_E_focus.rename({'x_focus': 'x', 'y_focus': 'y'})


# reatach wavelength because of squeeze
beam_nf_E_focus = lb.add_singleton_dim(beam_nf_E_focus, dim='wavelength', long_name = 'λ', value = wavelength, units = wavelength_unit)

beam_ff_E_focus = lb.fft_xy(beam_nf_E_focus)

beam_ff_E_prop = lb.propagate(beam_ff_E_focus,distance = distance)

beam_nf_E_focus = lb.fft_xy(beam_ff_E_prop, direction='inverse', label = 'Focus')

#  E(kx,ky) ->  I(kx,ky)
beam_nf_I_focus = lb.Efield_to_Int(beam_nf_E_focus)

# selecto plotting ranges
# Intensiy at focus I(x,y,z=0)
beam_focus_I_z0 = beam_nf_I_focus.sel(z=0, method="nearest")
beam_focus_I_x0 = beam_nf_I_focus.sel(x=0, method="nearest")


timer = print_time('calculations', timer)

### --- Figures ---------------------------------------

fig,ax = plt.subplots(1, 3,figsize=(15,4))

lb.plot_2D(beam_nf_I,
    #coord_range = 15,
    ax=ax[0])
lb.plot_2D(beam_focus_I_z0,
    # x='x_focus',
    # y='y_focus',
    log_scale=False,
    ax=ax[1])
lb.plot_2D(beam_focus_I_x0,
    x = 'z',
    y = 'y',
    log_scale=False,
    ax=ax[2])
ax[2].set_box_aspect(1)

timer = print_time('figures', timer)

plt.tight_layout()
plt.show()

