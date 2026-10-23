"""Single pint unit registry for laser_beam.

Every module that touches units must take its registry from here. pint refuses
to combine quantities that came from different registries, and a unit defined
on one registry is invisible to the others, so the package owns exactly one.

It is the *application* registry, which is also what `pint.get_application_
registry()` hands a user script or any other pint-using library, so quantities
can be passed in and out freely.

This module imports nothing from the rest of the package, so it can be
imported from anywhere without a circular import.
"""

import pint

__all__ = ['ureg']


# the one registry for the whole package, shared with user code
ureg = pint.get_application_registry()

# compact pretty format, ex. 'GW/cm²' instead of 'gigawatt / centimeter ** 2'
ureg.formatter.default_format = '~P'

# arbitrary units, so 'arb.u.' becomes a real dimension instead of a
# whitelisted string (see ARBITRARY_UNITS in utils.py)
# ureg.define('[arbitrary] = []')
# ureg.define('arbitrary_unit = [arbitrary] = arb')
