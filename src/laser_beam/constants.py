"""Physical constants for laser_beam, in SI units.

This module is the single source for physical constants. It imports nothing
from the rest of the package, so it can be imported from anywhere without a
circular import.
"""

import numpy as np

__all__ = ['c0', 'mu_0', 'eps_0', 'eta_0']


# speed of light in vacuum ['m/s'], exact by definition
c0 = 299792458.0

# vacuum magnetic permeability ['H/m'], CODATA 2018
mu_0 = 1.25663706212e-6

# vacuum electric permittivity ['F/m'], derived so the three stay consistent
eps_0 = 1 / (mu_0 * c0 ** 2)

# impedance of free space ['ohm'], ~376.730
eta_0 = np.sqrt(mu_0 / eps_0)