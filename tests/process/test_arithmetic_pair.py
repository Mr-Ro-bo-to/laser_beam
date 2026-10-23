# test combine_beams()


import matplotlib.pyplot as plt

import laser_beam as lb

beam = lb.create_beam_xy(
    label = 'Input Beam',
    type= 'Gauss',
    func_params={
        'width_x': 50,
        'width_y': 50,
    },
    axis_unit='mm',
    axis_x_N=100,
    axis_y_N=100,
)

filter = lb.create_beam_xy(
    label = 'Aperture',
    type = 'SuperGaussSquare',
    func_params={
        'width_x': 30,
        'width_y': 30,
    },
    axis_unit='mm',
    axis_x_N=100,
    axis_y_N=100,
)

beam_f = lb.combine_beams(beam, filter, operation='*')


lb.plot_2D(beam_f,
    )

plt.tight_layout()
plt.show()

