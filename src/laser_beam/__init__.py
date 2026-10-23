"""
Author: Robert Boge
"""
# Import all necessary modules and functions
# * means to import everything defined in the module

# units: import first, so every module below shares this one registry
from .units import ureg

from .constants import *
from .utils import *
from .utils_xr import *
from .materials import *
from .create import *
from .process import *
from .visualize import *
from .io import *
from .propagate import *
from .propagate_nonlinear import *
from .analyse import *

__version__ = "0.1.0"