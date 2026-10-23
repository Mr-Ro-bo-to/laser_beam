# test rescale_by_units_test() 

import numpy as np

from laser_beam.utils import rescale_by_units


match 1:
    case 1:
        data = 2 * np.pi
        unit_old = 'rad/s'
        unit_new = 'Hz'
        angular_frequency = True
    case 2:
        data = 2 * np.pi
        unit_old = ''
        unit_new = 'radians'
        angular_frequency = True
    case 3:
        data = 1/(2 * np.pi)
        unit_old = ''
        unit_new = '1/radian'
        angular_frequency = True
    case 4:
        data = 2 * np.pi
        unit_old = '1/(mrad/fs)'
        unit_new = 'fs'
        angular_frequency = True
    case 5:
        data = 2 * np.pi
        unit_old = '1/mm'
        unit_new = 'rad/mm'
        angular_frequency = True
    case 6:
        data = 1.01e-5
        unit_old = 'rad'
        unit_new = 'μrad'
        angular_frequency = False
    

data_new = rescale_by_units(
    data, 
    unit_old, 
    unit_new, 
    angular_frequency=angular_frequency, 
    debug=True)

print(f"{data:.3e}({unit_old}) = {data_new:.3e}({unit_new})")