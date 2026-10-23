import matplotlib.pyplot as plt

import laser_beam as lb

beam_1 = lb.create_beam_xy(
    type='Gauss',
    func_params={
        'width_x': 10,
        'width_y': 10,
    },
    label='Input beam',
    name='Intensity',
    units='W/cm²',
    #axis_unit='mm',
    axis_pixelsize=0.1,
    axis_x_N=201,
    axis_y_N=201,
)

beam_2 = lb.normalize(beam_1,
    value=500,
    units='kW',
)

integral_1, units_1 =  lb.integrate(beam_1,unit='W')
integral_2, units_2 =  lb.integrate(beam_2,unit='kW')

beam_1.attrs['label'] = f"Beam {integral_1:.3f} {units_1}"
beam_2.attrs['label'] = f"Beam {integral_2:.0f} {units_2}"

fig, ax = plt.subplots(1, 2)
lb.plot_2D(beam_1,ax=ax[0])
lb.plot_2D(beam_2,ax=ax[1])

# validate
int

plt.tight_layout()
plt.show()