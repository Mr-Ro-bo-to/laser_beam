import laser_beam as lb

import matplotlib.pyplot as plt



lb_1 = lb.create_beam_1D(
    label = 'Super-Gaussian Distribution',
    type = 'SuperGauss',
    func_params={
        'width': 40.0,
        'order': 4,
    },
    dim = 'time',
    axis_N=1000,
    axis_pixelsize=0.1,
    axis_unit = 'ns',
)

# figure:
lb.plot_1D(lb_1)

plt.tight_layout()
plt.show()