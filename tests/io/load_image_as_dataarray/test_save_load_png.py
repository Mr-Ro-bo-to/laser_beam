import matplotlib.pyplot as plt
from pathlib import Path

import laser_beam as lb

# write the png next to this script, so CWD doesn't matter
here = Path(__file__).parent

beam = lb.create_beam_xy(
    func_params={
        'width_x': 10,
        'width_y': 15,
    }
)

lb.save_dataarray_as_png(beam, file_name="Test.png", folder=here)
beam = lb.load_image_as_dataarray(file_name="Test.png", folder=here)

lb.plot_2D(beam)

plt.tight_layout()
plt.show()