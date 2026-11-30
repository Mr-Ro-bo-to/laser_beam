"""
Loading and saving data for laser_beam.

One module per data source, side by side, no shared code:

    io_image      2D beam images: annotated png (save + load), camera
                  png/jpg/tiff/bmp, Ophir BeamGage bgData files.

    io_excel      1D tables in the laser_beam Excel format
                  (header / columns / data blocks). Owns load_excel.

    io_archiver   time series of PVs from the Phoebus/Cassandra
                  archive proxies.

    io_camera_archiver   camera images from the camera archive on the
                  T: drive, found by camera name and time.

    io_ophir      time series from Ophir log files: power / energy meter
                  (StarLab .txt, load_ophir_meter_log) and beam profiler
                  (BeamGage results .csv, load_ophir_profiler_log).

    io_oceanoptics   spectra from Ocean Optics SpectraSuite .ProcSpec files
                  (load_ocean_optics_spectrum, ocean_optics_spectrum_to_xlsx).

    io_netcdf     any DataArray / Dataset to a NetCDF4 file and back
                  (save_da, load_da), attributes and complex data kept.

Every public name is re-exported, so it is reachable as lb.<name>.
"""

from .io_image import *
from .io_excel import *
from .io_archiver import *
from .io_camera_archiver import *
from .io_ophir import *
from .io_oceanoptics import *
from .io_netcdf import *
