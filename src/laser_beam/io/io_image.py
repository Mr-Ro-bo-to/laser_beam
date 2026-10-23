"""Docstring for laser_beam.io.io_image

Load and save 2D beam images: annotated png, camera png/jpg/tiff/bmp, and
Ophir BeamGage bgData (HDF5) files.
"""

import xarray as xr

import numpy as np

from PIL import Image, PngImagePlugin
import h5py
import json

import os
import io

from laser_beam.utils import rescale_by_units

__all__ = ['save_dataarray_as_png', 'load_image_as_dataarray',
           'load_bgdata_ophir_as_dataarray',]

# save laser beam data array to png
def save_dataarray_as_png(
    data: xr.DataArray,
    file_name: str,
    folder: str = None
) -> None:
    """
    Save a 2D xarray DataArray as a PNG file (grayscale) with metadata.
    
    Parameters:
        data (xr.DataArray): The 2D DataArray to save.
        file_name (str): Name of the PNG file to save.
        folder (str, optional): Folder to save the file in.
    """
    print("running: save_dataarray_as_png()")

    # 1. Setup file path
    if folder is None:
        file_path = file_name
    else:
        os.makedirs(folder, exist_ok=True)
        file_path = os.path.join(folder, file_name)
    
    
    # 2. Validate input
    if data.ndim != 2:
        raise ValueError(f"DataArray must be 2D, got {data.ndim} dimensions")
    
    dim_names = list(data.dims)
    
    # 3. Prepare image data
    # Extract numpy array
    array = data.values
    
    # Store original min/max for later reconstruction
    data_min = float(np.min(array))
    data_max = float(np.max(array))
    
    # Flip upside down (image display convention)
    array = np.flipud(array)
    
    # Shift min to 0 (avoid negative values)
    array_norm = array - data_min
    
    # Normalize to 0-1
    if data_max != data_min:
        array_norm = array_norm / (data_max - data_min)
    else:
        array_norm = np.zeros_like(array_norm)  # Handle constant array case
    
    # Convert to 16-bit unsigned integer (2^16 - 1 = 65535)
    array_uint16 = (array_norm * 65535).astype(np.uint16)
    
    # 4. Create PIL image
    image = Image.fromarray(array_uint16, mode='I;16')
    
    # 5. Prepare metadata
    meta = PngImagePlugin.PngInfo()
    
    # Add format indicator
    meta.add_text("type", "xarray_dataarray")
    
    # 6. Serialize DataArray metadata
    
    # Save dimension names
    meta.add_text("dims", json.dumps(dim_names))
    
    # Save coordinates (arrays + attributes)
    coords_data = {}
    for coord_name in data.coords:
        coords_data[coord_name] = {
            'values': data.coords[coord_name].values.tolist(),
            'attrs': dict(data.coords[coord_name].attrs)
        }
    meta.add_text("coords", json.dumps(coords_data))

    # Save main DataArray attributes
    meta.add_text("attrs", json.dumps(dict(data.attrs)))

    # Save DataArray name
    meta.add_text("name", str(data.name) if data.name is not None else "")
    
    # Save min/max for reconstruction
    meta.add_text("data_min", str(data_min))
    meta.add_text("data_max", str(data_max))

    
    # 7. Save image with metadata
    image.save(file_path, pnginfo=meta)

# load image
def load_image_as_dataarray(
    file_name: str,
    folder: str = None,
    # Fallback parameters for cases without metadata:
    name: str = "intensity",
    units: str = "a.u.",
    axes_units: str = "px",
    pixel_size: float = 1.0,
    debug: bool = False,
) -> xr.DataArray:
    """
    Load a PNG, JPG, TIFF, BMP, etc. file as a 2D xarray DataArray.
    
    Handles three cases:
    1. Annotated PNG with xarray metadata (type="xarray_dataarray")
    2. ELI Camera PNG with MaxValue metadata
    3. Generic raw Image (PNG, JPG, TIFF, BMP, etc.) without metadata
    
    Parameters:
        file_name (str): Name of the PNG file to load.
        folder (str, optional): Folder path where the file is located.
        name (str): Default name for DataArray if not in metadata.
        units (str): Default unit for data values if not in metadata.
        axes_units (str): Default unit for axes if not in metadata.
        pixel_size (float): Default pixel size if not in metadata.
    
    Returns:
        xr.DataArray: 2D DataArray with reconstructed metadata.
    """
    
    # print("running: load_image_as_dataarray()")
    # import debugpy
    # print(f"Is debugger attached? {debugpy.is_client_connected()}")
    # breakpoint()

    # 1. Setup file path
    if folder is None:
        file_path = file_name
    else:
        file_path = os.path.join(folder, file_name)
    
    if debug:
        print(f"debugging (load_image_as_dataarray), path = '{file_path}'")

    # 2. Load image with PIL
    image = Image.open(file_path)

    
    # Extract metadata (will be empty dict {} for formats without metadata support)
    metadata = image.info
    
    # 3. Detect PNG type
    image_type = metadata.get("type")
    if image_type == "xarray_dataarray":
        load_case = "annotated"
    elif "MaxValue" in metadata:
        load_case = "eli_camera"
    else:
        load_case = "raw"

    if debug:
        print(f"load_case: {load_case}")
    
    # 4. Load data array
    data = np.array(image, dtype=np.float64)
    
    # If RGB/RGBA, convert to grayscale
    if data.ndim != 2:
        image = image.convert("L")
        data = np.array(image, dtype=np.float64)
        
    # # Validate that image is 2D grayscale
    # if data.ndim != 2:
    #     mode = image.mode
    #     raise ValueError(
    #         f"Loaded image must be grayscale (2D array).\n"
    #         f"Got {data.ndim} dimensions with shape {data.shape}.\n"
    #         f"Image mode is: {mode}"
    #     )
    
    # 5. Case 1: Annotated xarray PNG
    if load_case == "annotated":
        
        # Deserialize metadata
        dims = json.loads(metadata.get("dims"))
        coords_data = json.loads(metadata.get("coords"))
        attrs = json.loads(metadata.get("attrs"))
        name = metadata.get("name")
        if name == "":
            name = None
        data_min = float(metadata.get("data_min"))
        data_max = float(metadata.get("data_max"))
        
        # Flip upside down (reverse save operation)
        data = np.flipud(data)
        
        # Reconstruct intensity from 0-65535 range to original range
        data = data / 65535.0  # normalize to 0-1
        data = data * (data_max - data_min) + data_min  # scale to original range
        
        # Reconstruct coordinates
        coords = {}
        for coord_name, coord_info in coords_data.items():
            coords[coord_name] = (
                coord_name,
                np.array(coord_info['values']),
                coord_info['attrs']
            )
        
        # Create DataArray
        dataarray = xr.DataArray(
            data,
            dims=dims,
            coords=coords,
            name=name,
            attrs=attrs
        )

        dataarray.attrs['load_case'] = load_case

        return dataarray

    # 6. Case 2: ELI Camera PNG
    elif load_case == "eli_camera":
        # Extract MaxValue from metadata
        max_value = float(metadata.get("MaxValue"))
        
        # Flip upside down (convention)
        data = np.flipud(data)
        
        # Rescale from 0-65535 range to 0-MaxValue
        data = (data / 65535.0) * max_value
        
        # Get shape to build coordinates
        Nx, Ny = data.shape
        
        # Build coordinate arrays (centered at 0)
        x = pixel_size * (np.arange(Nx) - (Nx - 1) / 2)
        y = pixel_size * (np.arange(Ny) - (Ny - 1) / 2)
        
        # Create DataArray with basic metadata
        dataarray = xr.DataArray(
            data,
            dims=['x', 'y'],
            coords={
                'x': ('x', x, {'units': axes_units}),
                'y': ('y', y, {'units': axes_units}),
            },
            name=name,
            attrs={'units': units}
        )

        dataarray.attrs['load_case'] = load_case

        return dataarray


    # 7. Case 3: Generic raw image (any grayscale format)
    else:
        # Flip upside down (convention)
        data = np.flipud(data)
        
        # Get shape to build coordinates
        Nx, Ny = data.shape
        
        # Build coordinate arrays (centered at 0)
        x = pixel_size * (np.arange(Nx) - (Nx - 1) / 2)
        y = pixel_size * (np.arange(Ny) - (Ny - 1) / 2)
        
        # Create DataArray with default metadata
        dataarray = xr.DataArray(
            data,
            dims=['x', 'y'],
            coords={
                'x': ('x', x, {'units': axes_units}),
                'y': ('y', y, {'units': axes_units}),
            },
            name=name,
            attrs={'units': units}
        )

        dataarray.attrs['load_case'] = load_case

        return dataarray
    
def load_bgdata_ophir_as_dataarray(
    filepath: str,
    frame: int = 1,
    name: str = "Intensity",
    variable_unit: str = "a.u.",
    axis_unit: str = "mm",
    label = 'My Beam',
) -> xr.DataArray:
    """
    Load a background data frame from an Ophir HDF5 file as a 2D xarray DataArray.

    Parameters:
        filepath (str): Path to the HDF5 file.
        frame (int): Frame index to load (default: 1).
        name (str): Name for the DataArray.
        default_unit (str): Unit for the data values.

    Returns:
        xr.DataArray: 2D DataArray with physical axes in mm.
    """

    with h5py.File(filepath, "r") as f:
        frames = sorted(f["BG_DATA"].keys(), key=lambda x: int(x))
        print(f"Available frames: {frames}")

        data      = f[f"BG_DATA/{frame}/DATA"][()]
        data_type = f[f"BG_DATA/{frame}/DATA_TYPE"][0].decode()
        pixel_um  = f[f"BG_DATA/{frame}/RAWFRAME/PIXELSCALEXUM"][0]
        width     = f[f"BG_DATA/{frame}/RAWFRAME/WIDTH"][0]
        height    = f[f"BG_DATA/{frame}/RAWFRAME/HEIGHT"][0]

    # BeamGage writes DATA in two flavours, said by DATA_TYPE
    if data_type == 'IntegerArray':
        # a flat integer array, one value per pixel, row major
        image = data.reshape(height, width).astype(np.float32)
    else:
        # an embedded image file; decode raw bytes → float32 image
        image = np.array(Image.open(io.BytesIO(data.tobytes())), dtype=np.int32).view(np.float32)

    # Flip upside down (convention, matching load_image_as_dataarray)
    image = np.flipud(image)

    # Physical axes in mm, centered at 0
    Nx, Ny = image.shape
    x = pixel_um * (np.arange(Nx) - (Nx - 1) / 2)
    y = pixel_um * (np.arange(Ny) - (Ny - 1) / 2)

    x = rescale_by_units(x,'μm',axis_unit)
    y = rescale_by_units(y,'μm',axis_unit)

    dataarray = xr.DataArray(
        image,
        dims=["x", "y"],
        coords={
            "x": ("x", x, {"units": axis_unit, "long_name": "$x$"}),
            "y": ("y", y, {"units": axis_unit, "long_name": "$y$"}),
        },
        name=name,
        attrs={
            "units": variable_unit,
            'label': label},
    )

    return dataarray
