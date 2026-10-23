import pint
import numpy as np

ureg = pint.UnitRegistry()

data = 2 * np.pi  # ~6.283 rad/s
quantity = data * ureg('rad/s')

# Using the 'spectroscopy' context built into Pint
with ureg.context('spectroscopy'):
    converted = quantity.to('Hz')

print(f"{data:.3f} rad/s = {converted.magnitude:.3f} Hz")
# Output: 6.283 rad/s = 1.000 Hz