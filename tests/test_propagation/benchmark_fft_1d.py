

import laser_beam as lb



import matplotlib.pyplot as plt
import numpy as np


sigma_t = 2.5
width_t = sigma_t * 4
sigma_t_unit = 'fs'


I_t = lb.create_beam_1D(
    type = 'Gauss',
    label = 'Input',
    func_params={
        'width': width_t,
        #'order': 4,
    },
    dim = 't',
    axis_N=100,
    axis_pixelsize=width_t/20,
    axis_unit = sigma_t_unit,
    axis_long_name = 'Time',
)

I_t.coords['t'].attrs['rec_units']  = '1/s'

# Spatial
sigma_x = 1
width_x = sigma_x * 4
sigma_x_unit = 'mm'

I_x = lb.create_beam_1D(
    type = 'Gauss',
    label = 'Input',
    func_params={
        'width': width_x,
        #'order': 4,
    },
    dim = 'x',
    axis_N=100,
    axis_pixelsize=width_x/20,
    axis_unit = sigma_x_unit,
    axis_long_name = 'Position',
)



# forward and inverse FFT, check that we get the same result back:
# I -> E
E_t = lb.Int_to_Efield(I_t)
E_x = lb.Int_to_Efield(I_x)

# FFT E(t/x) -> E(f/k)
E_f = lb.fft_1d(E_t, direction='forward', label='Reciprocal')
E_k = lb.fft_1d(E_x, direction='forward', label='Reciprocal')

# E(f/k) -> I(f/k)
I_f = lb.Efield_to_Int(E_f)
I_k = lb.Efield_to_Int(E_k)

# inverse FFT E(f/k) -> E(t/x)
E_t_rec = lb.fft_1d(E_f, direction='inverse', label='Reconstructed')
E_x_rec = lb.fft_1d(E_k, direction='inverse', label='Reconstructed')

# E(t/x) -> I(t/x)
I_t_rec = lb.Efield_to_Int(E_t_rec)
I_x_rec = lb.Efield_to_Int(E_x_rec)

# --- Compare: numeric vs analytical ---

# calculate statistics for all beams:
I_t = lb.set_statistics(I_t)
I_x = lb.set_statistics(I_x)

I_f = lb.set_statistics(I_f)
I_k = lb.set_statistics(I_k)

I_t_rec = lb.set_statistics(I_t_rec)
I_x_rec = lb.set_statistics(I_x_rec)

# extract widths and units:



# scale to SI
sigma_t_si = lb.rescale_by_units(sigma_t, unit_old=sigma_t_unit, unit_new='s')
sigma_x_si = lb.rescale_by_units(sigma_x, unit_old=sigma_x_unit, unit_new='m')

sigma_f = I_f.coords['f'].attrs['spread']
sigma_f_unit = I_f.coords['f'].attrs['units']
sigma_f_si = lb.rescale_by_units(sigma_f, unit_old=sigma_f_unit, unit_new='Hz')

sigma_k = I_k.coords['k_x'].attrs['spread']
sigma_k_unit = I_k.coords['k_x'].attrs['units']
sigma_k_si = lb.rescale_by_units(sigma_k, unit_old=sigma_k_unit, unit_new='rad/m')


sigma_t_rec = I_t_rec.coords['t'].attrs['spread']
sigma_t_rec_unit = I_t_rec.coords['t'].attrs['units']
sigma_t_rec_si = lb.rescale_by_units(sigma_t_rec, unit_old=sigma_t_rec_unit, unit_new='s')

sigma_x_rec = I_x_rec.coords['x'].attrs['spread']
sigma_x_rec_unit = I_x_rec.coords['x'].attrs['units']
sigma_x_rec_si = lb.rescale_by_units(sigma_x_rec, unit_old=sigma_x_rec_unit, unit_new='m')



# calculate analytical widths for Gaussian beam:
sigma_f_analytical = 1/(4*np.pi) / sigma_t_si
sigma_k_analytical = 1/2 / sigma_x_si

accuracy_f = np.abs(sigma_f_si - sigma_f_analytical)/sigma_f_analytical
accuracy_k = np.abs(sigma_k_si - sigma_k_analytical)/sigma_k_analytical

accuracy_roundtrip_t = np.abs(sigma_t_rec_si - sigma_t_si)/sigma_t_si
accuracy_roundtrip_x = np.abs(sigma_x_rec_si - sigma_x_si)/sigma_x_si

# check sums:
I_t_total = I_t.sum()
I_f_total = I_f.sum()
I_t_rec_total = I_t_rec.sum()


# print results:
print(f"---Duration---")
print(f"Input width: {sigma_t_si:.4e} s")
print(f"FFT width: {sigma_f_si:.4e} Hz")
print(f"Analytical FFT width: {sigma_f_analytical:.4e} Hz")
print(f"Accuracy (frequency): {accuracy_f:.4e}")
print(f"Accuracy (round-trip): {accuracy_roundtrip_t:.4e}")

print(f"---Sums---")
print(f"Input sum: {I_t_total:.4e}")
print(f"FFT sum: {I_f_total:.4e}")
print(f"Reconstructed sum: {I_t_rec_total:.4e}")

print(f"---Spatial---")
print(f"Input width: {sigma_x_si:.4e} m")
print(f"FFT width: {sigma_k_si:.4e} rad/m")
print(f"Analytical FFT width: {sigma_k_analytical:.4e} rad/m")
print(f"Accuracy (spatial frequency): {accuracy_k:.4e}")
print(f"Accuracy (round-trip): {accuracy_roundtrip_x:.4e}")

# --- Figures ---


# Temporal:
fig,ax = plt.subplots(1, 3,figsize=(12,4))

lb.plot_1D(I_t, 
    title='Temproal: Input and Reconstructed',
    ax=ax[0])
lb.plot_1D(I_t_rec,
    ax=ax[0])


lb.plot_1D(I_f, ax=ax[1], 
    #x_plot_units='THz',
    legend_show=False)
lb.plot_1D(I_t_rec, ax=ax[2], legend_show=False)

# Spatial:
fig, ax = plt.subplots(1, 3,figsize=(12,4))
lb.plot_1D(I_x,
    title='Spatial: Input and Reconstructed',
    ax=ax[0])
lb.plot_1D(I_x_rec,
    ax=ax[0])
lb.plot_1D(I_k, ax=ax[1],
    #x_plot_units='mm^-1',  
    legend_show=False)
lb.plot_1D(I_x_rec, ax=ax[2], legend_show=False)


plt.tight_layout()
plt.show()

