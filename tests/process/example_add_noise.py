# test adding noise to intensity distribution

import matplotlib.pyplot as plt

import laser_beam as lb

# generate beam
beam_a = lb.create_beam_xy(
    type = 'SuperGaussSquare',
    label = 'Input',
    func_params={
        'width_x': 40,
        'width_y': 40,
    },
    axis_unit='mm',
)

beam_b = lb.create_beam_2D(
    type = 'SuperGaussRound',
    label = 'Mixed Dimensions',
    func_params={
        'width_x': 40,
        'width_y': 40,
    },
    dim_1 = 'x',
    dim_2 = 'Frequency',
    axis_1_unit='mm',
    axis_2_unit='THz',
    axis_1_N=100,
    axis_2_N=150,
)


noisy_a1 = lb.add_noise(
    beam_a,
    label = 'Noise 1',
)

noisy_a2 = lb.add_noise(
    beam_a,
    label = 'Noise 2',
    amplitude=0.2,
    amplitude_type='absolute',
    x=(3,'mm'),
    y=(0.1,'cm'),
)

noisy_b1 = lb.add_noise(
    beam_b,
    label = 'Noise 1',
    x=(0.1,'inch'),
    Frequency=(2000,'GHz'),
)

noisy_b2 = lb.add_noise(
    beam_b,
    label = 'Noise 2',
    amplitude=0.2,
    amplitude_type='absolute',
    #x=(0.1,'inch'),
    Frequency=(2000,'GHz'),
)

# plotting
fig, ax = plt.subplots(2, 3,figsize=(12,8))

lb.plot_2D(
    beam_a,
    ax=ax[0,0])

lb.plot_2D(
    noisy_a1,
    ax=ax[0,1])

lb.plot_2D(
    noisy_a2,
    ax=ax[0,2])

lb.plot_2D(
    beam_b,
    ax=ax[1,0])
ax[1,0].set_box_aspect(1)  # Height equals width visually

lb.plot_2D(
    noisy_b1,
    aspect_match=False,
    ax=ax[1,1])
ax[1,1].set_box_aspect(1)  # Height equals width visually

lb.plot_2D(
    noisy_b2,
    aspect_match=False,
    ax=ax[1,2])
ax[1,2].set_box_aspect(1)  # Height equals width visually

plt.tight_layout()
plt.show()