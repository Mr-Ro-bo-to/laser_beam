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
    units='J/cm²',
    axis_unit='mm',
    axis_pixelsize=0.1,
    axis_x_N=201,
    axis_y_N=201,
)




integral, units =  lb.integrate(beam_1, unit='mJ')

beam_1.attrs['label'] = f"Beam {integral:.0f} {units}"

print(f"integral: {integral:.3f} {units}")

lb.plot_2D(beam_1)

plt.tight_layout()
plt.show()