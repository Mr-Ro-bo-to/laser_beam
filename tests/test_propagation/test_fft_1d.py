import laser_beam as lb

import matplotlib.pyplot as plt

angular_frequency = True

lb_I_1 = lb.create_beam_1D(
    type = 'Gauss',
    label = 'Input',
    func_params={
        'width': 10,
        #'order': 4,
    },
    dim = 't',
    axis_N=1000,
    axis_pixelsize=0.2,
    axis_unit = 'seconds',
    #axis_long_name = 'Time',
)
lb_I_1 = lb.set_statistics(lb_I_1)

lb_E_1 = lb.Int_to_Efield(lb_I_1)

lb_fft_E_1 = lb.fft_1d(
    lb_E_1,
    direction='forward',
    angular_frequency = angular_frequency,
    label='Reciprocal',
)

lb_fft_I_1 = lb.Efield_to_Int(lb_fft_E_1)
lb_fft_I_1 = lb.set_statistics(lb_fft_I_1)

lb_E_1_rec = lb.fft_1d(
    lb_fft_E_1,
    direction= 'inverse',    
    angular_frequency = angular_frequency,
    label='Reconstructed',
)
lb_I_1_rec = lb.Efield_to_Int(lb_E_1_rec)

lb_I_1_rec = lb.set_statistics(lb_I_1_rec)  


# ---Figures-----------------------------------------------------------

fig,ax = plt.subplots(1, 3,figsize=(12,4))

ax[0] = lb.plot_1D(lb_I_1, ax=ax[0])
ax[0] = lb.plot_1D(lb_I_1_rec, ax= ax[0])

lb.plot_1D(lb_fft_I_1, ax=ax[1], 
    #x_plot_units='THz',
    legend_show=False)
lb.plot_1D(lb_I_1_rec, ax=ax[2], legend_show=False)

plt.tight_layout()
plt.show()