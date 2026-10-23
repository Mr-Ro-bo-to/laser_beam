"""Docstring for laser_beam.io.io_camera_archiver

Find and load camera images from the camera image archive.

The archive is split by domain (L1, L2, ...) and year: each domain has one
network share per year. Where that is, is written in camera_config.json as
'archive_path' per domain, with {year} filled in per shot:

    "L1": {"archive_path": "//users-L1.tier0.lcs.local/cpva-image-{year}/{year}", ...}

Folder layout below it (hour folders are in UTC, not local time):

    <archive_path>/<month>/<day>/<hour>/<camera>-_-IMG/<camera>-_-IMG_-_<epoch_ns>.png

    e.g. //users-L1.tier0.lcs.local/cpva-image-2026/2026/10/13/10/L1-PL2-C08-_-IMG/
         L1-PL2-C08-_-IMG_-_1791887614607079029.png

<epoch_ns> is the shot time in nanoseconds since 1970-01-01 00:00 UTC.
The domain of a camera is the domain it is listed under in camera_config.json;
cameras not listed are matched by the start of their name ('L1-...' -> L1).
All functions take root= to override this with a folder that holds the year
folders, e.g. root='T:/' for a mapped drive.

The archive does not store camera counts directly: each png is stretched by
its own factor so that the peak fills the 16 bit range. The loader undoes
this with 'Total power' (sum of counts) from the png metadata.

Note: the png reading here is very similar to the 'eli_camera' case of
load_image_as_dataarray in io_image.py (same camera software, same metadata).
They differ in the intensity scaling ('Total power' here, 'MaxValue' there)
and in the archive extras (shot time, camera name, camera_config). Kept
separate for now; whether to unify them is to be decided, see
PROJECT_SUMMARY.md, section 6.
"""

import os
import json
import ctypes
import fnmatch
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image

import laser_beam as lb


__all__ = [
    'list_camera_images_in_archiver',
    'find_latest_camera_image_in_archiver',
    'find_camera_image_in_archiver',
    'load_camera_image_from_archiver',
    'load_camera_image_from_file',
]



# find the archived image of one camera that is closest in time
def find_camera_image_in_archiver(
    camera: str,
    time,
    tolerance: str = '1s',
    root: str = None,
) -> str:
    """
    Return the path of the camera image taken closest to a given time.

    Only the hour folder that contains `time` is searched. A shot just across
    the hour boundary is therefore missed; the tolerance check turns such a
    miss into an error instead of a wrong image.

    Parameters
    ----------
    camera : str
        Full camera name as in the folder name, without '-_-IMG', e.g. 'L1-PL2-C08'.

    time : str, datetime or pd.Timestamp
        Wanted shot time, e.g. '2026-10-13 12:33:34'. Local time if no timezone.

    tolerance : str, default='1s'
        Largest accepted difference between `time` and the found shot,
        anything pandas.Timedelta understands ('1s', '500ms', '5min').

    root : str, default=None
        Folder that holds the year folders, e.g. 'T:/'. None uses the
        'archive_path' of the camera's domain in camera_config.json.

    Returns
    -------
    file_path : str
        Full path of the closest image.

    Examples
    --------
    find_camera_image_in_archiver('L1-PL2-C08', '2026-10-13 12:33:34')

    file_path = find_camera_image_in_archiver(
        camera='L1-PL2-C08',
        time='2026-10-13 12:33:34',
        tolerance='100ms',
    )
    """
    # TODO: validate camera name (e.g. accept short names like 'pl2-c08', as load_pv_from_archiver does)

    # convert the wanted time to UTC, because the folders are in UTC
    time_utc = to_utc_timestamp(time)
    time_ns = int(time_utc.value)

    # folder of this camera in this hour
    folder = camera_hour_folder(camera, time_utc, root=root)

    # TODO: if the folder is missing, list the cameras of that hour in the error message
    if not folder.is_dir():
        raise FileNotFoundError(
            f"No images of camera '{camera}' in hour folder '{folder}' "
            f"(folder missing, or no access to the share)."
        )

    # list all file names in the folder (one call, about 1 s for ~30 000 files)
    file_names = os.listdir(folder)

    # read the shot time of each image from its file name
    shot_names = []
    shot_times_ns = []
    for file_name in file_names:
        # skip anything that is not an image of this camera
        if not file_name.endswith('.png'):
            continue
        if FILE_TIME_SEPARATOR not in file_name:
            continue

        # 'L1-PL2-C08-_-IMG_-_1791887614607079029.png' -> 1791887614607079029
        stem = file_name[:-len('.png')]
        time_text = stem.split(FILE_TIME_SEPARATOR)[-1]

        # TODO: collect and report file names that do not parse, instead of skipping silently
        if not time_text.isdigit():
            continue

        shot_names.append(file_name)
        shot_times_ns.append(int(time_text))

    if len(shot_names) == 0:
        raise FileNotFoundError(f"No images found in '{folder}'.")

    # find the shot closest to the wanted time (int64 keeps full ns precision)
    shot_times_ns = np.array(shot_times_ns, dtype=np.int64)
    differences_ns = np.abs(shot_times_ns - time_ns)
    index_closest = int(np.argmin(differences_ns))

    # reject shots that are too far away (e.g. camera was off at that time)
    # TODO: also search the neighbouring hour folder when time is close to an hour boundary
    tolerance_ns = pd.Timedelta(tolerance).value
    if differences_ns[index_closest] > tolerance_ns:
        closest_time = pd.Timestamp(int(shot_times_ns[index_closest]), unit='ns', tz='UTC')
        closest_time_local = closest_time.tz_convert(LOCAL_TIMEZONE)
        raise FileNotFoundError(
            f"Closest image of '{camera}' is at {closest_time_local} (local), "
            f"more than {tolerance} away from {time}."
        )

    file_path = str(folder / shot_names[index_closest])

    return file_path


# load the archived image of one camera that is closest in time
def load_camera_image_from_archiver(
    camera: str,
    time,
    tolerance: str = '1s',
    root: str = None,
) -> xr.DataArray:
    """
    Load the camera image taken closest to a given time as a 2D DataArray.

    Finds the file with find_camera_image_in_archiver, then reads it with
    load_camera_image_from_file (see there for intensity units and axes).

    Parameters
    ----------
    camera : str
        Full camera name as in the folder name, without '-_-IMG', e.g. 'L1-PL2-C08'.

    time : str, datetime or pd.Timestamp
        Wanted shot time, e.g. '2026-10-13 12:33:34'. Local time if no timezone.

    tolerance : str, default='1s'
        Largest accepted difference between `time` and the found shot.

    root : str, default=None
        Folder that holds the year folders, e.g. 'T:/'. None uses the
        'archive_path' of the camera's domain in camera_config.json.

    Returns
    -------
    data : xr.DataArray
        2D image with dims ('x', 'y'), centered at 0. attrs hold the
        camera name, the shot time (local) and the camera_config entry.

    Examples
    --------
    load_camera_image_from_archiver('L1-PL2-C08', '2026-10-13 12:33:34')

    data = load_camera_image_from_archiver(
        camera='L1-PL2-C08',
        time='2026-10-13 12:33:34',
        tolerance='100ms',
    )
    """
    # find the file (lists the hour folder, about 1 s)
    file_path = find_camera_image_in_archiver(camera, time, tolerance=tolerance, root=root)

    # read it
    data = load_camera_image_from_file(file_path)

    return data


# load one archived camera image from its file path
def load_camera_image_from_file(file_path: str) -> xr.DataArray:
    """
    Load one archived camera png as a 2D DataArray.

    No folder listing, so this is fast enough to call once per frame, e.g. on
    the paths returned by list_camera_images_in_archiver.

    The intensity is in % of the camera full scale when the camera is listed
    in camera_config.json with a 'full_scale', otherwise in camera counts.
    attrs['units'] always says which one.

    The axes use the calibrated 'pixel_size' and 'pixel_size_units' from
    camera_config.json (size of one image pixel in the object plane),
    otherwise plain pixels ('px').

    Parameters
    ----------
    file_path : str
        Path of an archive png, e.g.
        'T:/2026/10/13/15/L1-CMP-C91-_-IMG/L1-CMP-C91-_-IMG_-_1791904800017558098.png'.
        Camera name and shot time are read from the folder and file name.

    Returns
    -------
    data : xr.DataArray
        2D image with dims ('x', 'y'), centered at 0. attrs hold the
        camera name, the shot time (local) and the camera_config entry.

    Examples
    --------
    images = list_camera_images_in_archiver('L1-CMP-C91', '2026-10-13 17:00')
    data = load_camera_image_from_file(images.iloc[0])

    data = load_camera_image_from_file(
        file_path=images.iloc[0],
    )
    """
    file_path = str(file_path)

    # camera name from the folder name: 'L1-CMP-C91-_-IMG' -> 'L1-CMP-C91'
    camera_folder_name = Path(file_path).parent.name
    camera = camera_folder_name[:-len(CAMERA_FOLDER_SUFFIX)]

    # load image and metadata
    image = Image.open(file_path)
    metadata = image.info
    measurements = json.loads(metadata['Measurements'])

    png = np.array(image, dtype=np.float64)

    # flip upside down (convention, matching load_image_as_dataarray)
    png = np.flipud(png)

    # undo the per image stretch: scale so that the sum equals the camera 'Total power'
    # (a completely black image has no stretch to undo; dividing by its sum 0 would give NaN)
    total_power = float(measurements['Total power'])
    png_sum = png.sum()
    if png_sum == 0:
        warnings.warn(f"Image is completely black (all pixels 0): {file_path}")
        counts = png
    else:
        counts = png * total_power / png_sum

    # read the camera entry from the config table (empty if file or camera is missing)
    domain_name, domain = find_camera_domain(camera)
    camera_entry = {}
    if domain is not None:
        camera_entry = domain['cameras'].get(camera, {})

    # express intensity in % of full scale if known, otherwise keep counts
    full_scale = camera_entry.get('full_scale')
    if full_scale is None:
        warnings.warn(f"No 'full_scale' for camera '{camera}' in camera_config.json, intensity in counts.")
        intensity = counts
        units = 'counts'
    else:
        intensity = counts / full_scale * 100
        units = '%'

    # effective pixel size in the object plane (calibrated imaging), otherwise plain pixels
    pixel_size = camera_entry.get('pixel_size')
    if pixel_size is None:
        warnings.warn(f"No 'pixel_size' for camera '{camera}' in camera_config.json, axes in px.")
        pixel_size = 1.0
        axes_units = 'px'
    else:
        axes_units = camera_entry['pixel_size_units']

    # build coordinate arrays (centered at 0)
    Nx, Ny = intensity.shape
    x = pixel_size * (np.arange(Nx) - (Nx - 1) / 2)
    y = pixel_size * (np.arange(Ny) - (Ny - 1) / 2)

    # shot time from the file name, as local time
    time_text = Path(file_path).stem.split(FILE_TIME_SEPARATOR)[-1]
    shot_time = pd.Timestamp(int(time_text), unit='ns', tz='UTC').tz_convert(LOCAL_TIMEZONE)

    # camera and shot time (to the ms) for plot title and legend, e.g. 'L1-PL2-C08  2026-10-13 12:33:34.508'
    shot_time_text = shot_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    title = f'{camera}  {shot_time_text}'

    # attributes: own info first, then everything that is filled in the config entry
    attrs = {
        'units': units,
        'long_name': 'Intensity',
        'label': title,
        'camera': camera,
        'time': str(shot_time.tz_localize(None)),
        'file_path': file_path,
    }
    if domain_name is not None:
        attrs['domain'] = domain_name
    for key, value in camera_entry.items():
        if value is not None:
            attrs[key] = value

    # create DataArray
    data = xr.DataArray(
        intensity,
        dims=['x', 'y'],
        coords={
            'x': ('x', x, {'units': axes_units, 'long_name': '$x$'}),
            'y': ('y', y, {'units': axes_units, 'long_name': '$y$'}),
        },
        name='intensity',
        attrs=attrs,
    )

    return data

# list the archived images of one camera: a whole hour, or only a time window
def list_camera_images_in_archiver(
    camera: str,
    time,
    stop=None,
    root: str = None,
) -> pd.Series:
    """
    List the images of one camera, either a whole hour or a time window.

    stop=None: all images in the hour folder that contains `time`. Listing a
    full folder takes about 1 s (~30 000 files), so call this once per hour
    and step through the result, e.g. in a player.

    stop given: only the images between `time` and `stop`, which may span two
    hour folders. Short windows (up to WINDOW_PATTERN_MAX_SECONDS) are found
    with a file name pattern per 10 s, filtered by the file server, so about
    50 ms per 10 s instead of listing whole folders.

    Parameters
    ----------
    camera : str
        Full camera name as in the folder name, without '-_-IMG', e.g. 'L1-PL2-C08'.

    time : str, datetime or pd.Timestamp
        stop=None: any time inside the wanted hour. Otherwise the start of the
        window. Local time if no timezone.

    stop : str, datetime or pd.Timestamp, default=None
        End of the window, local time if no timezone. None lists the whole hour.

    root : str, default=None
        Folder that holds the year folders, e.g. 'T:/'. None uses the
        'archive_path' of the camera's domain in camera_config.json.

    Returns
    -------
    images : pd.Series
        File paths, indexed by shot time (local, timezone naive), sorted by time.
        A window without images gives an empty Series; a missing or empty
        hour folder (stop=None) raises FileNotFoundError.

    Examples
    --------
    images = list_camera_images_in_archiver('L1-CMP-C91', '2026-10-13 17:00')

    images = list_camera_images_in_archiver(
        camera='L1-CMP-C91',
        time='2026-10-13 16:59:55',
        stop='2026-10-13 17:00:05',
    )
    first_path = images.iloc[0]
    first_time = images.index[0]
    """
    # convert the times to UTC, because folders and file names are in UTC
    start_utc = to_utc_timestamp(time)
    if stop is None:
        stop_utc = None
    else:
        stop_utc = to_utc_timestamp(stop)
        if stop_utc < start_utc:
            raise ValueError(f'stop ({stop}) must not be earlier than time ({time}).')

    # hour folders to look in: the one of `time`, or every hour the window touches
    folders = []
    hour = start_utc.floor('h')
    while True:
        folder = camera_hour_folder(camera, hour, root=root)
        folders.append(folder)
        hour = hour + pd.Timedelta('1h')
        if stop_utc is None or hour > stop_utc:
            break

    # whole hour: the folder has to exist
    if stop_utc is None and not folders[0].is_dir():
        raise FileNotFoundError(
            f"No images of camera '{camera}' in hour folder '{folders[0]}' "
            f"(folder missing, or no access to the share)."
        )

    # file name patterns for the window: one per 10 s block, the first 9 digits
    # of the epoch_ns are the time in units of 10 s ('*_-_179199137*.png')
    patterns = []
    if stop_utc is not None:
        window_seconds = (stop_utc - start_utc).total_seconds()
        if window_seconds <= WINDOW_PATTERN_MAX_SECONDS:
            block = int(start_utc.value // 10**10)          # 10 s blocks since 1970
            last_block = int(stop_utc.value // 10**10)
            while block <= last_block:
                patterns.append(f'*{FILE_TIME_SEPARATOR}{block}*.png')
                block = block + 1

    # collect (folder, file name) pairs
    found = []
    for folder in folders:
        if not folder.is_dir():
            continue

        # short window: let the file server filter by pattern
        if len(patterns) > 0:
            for pattern in patterns:
                for file_name in list_matching(folder, pattern):
                    found.append((folder, file_name))

        # whole hour or long window: list the full folder (about 1 s for ~30 000 files)
        else:
            for file_name in os.listdir(folder):
                found.append((folder, file_name))

    # read the shot time of each image from its file name
    if stop_utc is not None:
        start_ns = int(start_utc.value)
        stop_ns = int(stop_utc.value)
    file_paths = []
    shot_times_ns = []
    for folder, file_name in found:
        # skip anything that is not an image of this camera
        if not file_name.endswith('.png'):
            continue
        if FILE_TIME_SEPARATOR not in file_name:
            continue

        # 'L1-PL2-C08-_-IMG_-_1791887614607079029.png' -> 1791887614607079029
        stem = file_name[:-len('.png')]
        time_text = stem.split(FILE_TIME_SEPARATOR)[-1]
        if not time_text.isdigit():
            continue
        shot_time_ns = int(time_text)

        # window: keep only shots inside it (the 10 s blocks reach a bit beyond)
        if stop_utc is not None:
            if shot_time_ns < start_ns or shot_time_ns > stop_ns:
                continue

        file_paths.append(str(folder / file_name))
        shot_times_ns.append(shot_time_ns)

    if stop_utc is None and len(file_paths) == 0:
        raise FileNotFoundError(f"No images found in '{folders[0]}'.")

    # convert epoch ns to local, timezone naive times (as load_pv_from_archiver)
    shot_times = pd.to_datetime(shot_times_ns, unit='ns', utc=True)
    shot_times = shot_times.tz_convert(LOCAL_TIMEZONE).tz_localize(None)

    # one entry per image, sorted by time
    images = pd.Series(file_paths, index=shot_times, name=camera)
    images.index.name = 'time'
    images = images.sort_index()

    return images


# path of the newest archived image of one camera, e.g. for a live view
def find_latest_camera_image_in_archiver(
    camera: str,
    look_back: str = '20s',
    root: str = None,
):
    """
    Return the path of the newest image of one camera, or None if there is none.

    Searches the last `look_back` before now (plus 5 s ahead, in case the PC
    clock is behind the camera clock) with the fast window search. If that
    finds nothing, the current and then the previous hour folder are listed
    completely, so an older image can be returned; check its time (in the file
    name, or attrs['time'] after loading) to see how old it is.

    Parameters
    ----------
    camera : str
        Full camera name as in the folder name, without '-_-IMG', e.g. 'L1-PL2-C08'.

    look_back : str, default='20s'
        How far back the fast search looks, anything pandas.Timedelta understands.

    root : str, default=None
        Folder that holds the year folders, e.g. 'T:/'. None uses the
        'archive_path' of the camera's domain in camera_config.json.

    Returns
    -------
    file_path : str or None
        Full path of the newest image, None if neither hour folder has one.

    Examples
    --------
    find_latest_camera_image_in_archiver('L1-CMP-C91')

    file_path = find_latest_camera_image_in_archiver(
        camera='L1-CMP-C91',
        look_back='1min',
    )
    """
    # fast: the last few seconds
    now = pd.Timestamp.now(tz='UTC')
    start = now - pd.Timedelta(look_back)
    stop = now + pd.Timedelta('5s')
    images = list_camera_images_in_archiver(camera, start, stop=stop, root=root)
    if len(images) > 0:
        return images.iloc[-1]

    # slow fallback: whole current hour, then whole previous hour
    for hour in [now, now - pd.Timedelta('1h')]:
        try:
            images = list_camera_images_in_archiver(camera, hour, root=root)
        except FileNotFoundError:
            continue
        return images.iloc[-1]

    return None


# -----------------------------------------------------------------------------
# layout of the camera archive, read by the functions above and below
# -----------------------------------------------------------------------------

# 'L1-PL2-C08' -> folder 'L1-PL2-C08-_-IMG'
CAMERA_FOLDER_SUFFIX = '-_-IMG'

# separates the folder name from the epoch_ns in the file name
FILE_TIME_SEPARATOR = '_-_'

# naive times given by the user are read as this zone
LOCAL_TIMEZONE = 'Europe/Prague'

# windows up to this length are searched with file name patterns (one per 10 s, ~50 ms each);
# longer windows list the whole hour folders instead (~1 s each), which is faster then
WINDOW_PATTERN_MAX_SECONDS = 120

# private table of ELI domains (archive path per domain) and cameras (full scale, pixel size, ...)
# TODO: move camera_config.json out of the library before publishing
CAMERA_CONFIG_PATH = Path(__file__).parent / 'config' / 'camera_config.json'


# -----------------------------------------------------------------------------
# helpers, used only inside this module
# -----------------------------------------------------------------------------


# read camera_config.json (empty dict if there is none)
def read_camera_config() -> dict:
    """
    Return the content of camera_config.json, or {} if the file does not exist.

    Returns
    -------
    camera_config : dict
        {'domains': {'L1': {'archive_path': ..., 'cameras': {...}}, ...}, ...}
    """
    if not CAMERA_CONFIG_PATH.is_file():
        return {}

    with open(CAMERA_CONFIG_PATH, 'r', encoding='utf-8') as file:
        camera_config = json.load(file)

    return camera_config


# domain a camera belongs to: where it is listed, otherwise the start of its name
def find_camera_domain(camera: str):
    """
    Find the domain (L1, L2, ...) of a camera in camera_config.json.

    First the domain the camera is listed under; if it is not listed, the
    domain whose name the camera name starts with ('L1-XY-C99' -> 'L1').

    Parameters
    ----------
    camera : str
        Full camera name, e.g. 'L1-CMP-C91'.

    Returns
    -------
    domain_name : str or None
        e.g. 'L1'; None if no domain fits (or there is no config).

    domain : dict or None
        The domain entry: {'archive_path': ..., 'cameras': {...}}.
    """
    domains = read_camera_config().get('domains', {})

    # listed under a domain
    for domain_name, domain in domains.items():
        if camera in domain.get('cameras', {}):
            return domain_name, domain

    # not listed: domain from the start of the name
    for domain_name, domain in domains.items():
        if camera.startswith(domain_name + '-'):
            return domain_name, domain

    return None, None


# folder of one camera in one hour of the archive
def camera_hour_folder(camera: str, hour_utc: pd.Timestamp, root: str = None) -> Path:
    """
    Build the archive folder of a camera for one hour (UTC).

    Parameters
    ----------
    camera : str
        Full camera name, e.g. 'L1-CMP-C91'.

    hour_utc : pd.Timestamp
        Any time in the wanted hour, in UTC (the folders are in UTC).

    root : str, default=None
        Folder that holds the year folders, e.g. 'T:/'. None uses the
        'archive_path' of the camera's domain in camera_config.json.

    Returns
    -------
    folder : Path
        e.g. //users-L1.tier0.lcs.local/cpva-image-2026/2026/10/13/15/L1-CMP-C91-_-IMG
        (whether it exists is not checked).
    """
    # folder of the year: given root, or archive_path of the domain with the year filled in
    if root is not None:
        year_folder = Path(root) / str(hour_utc.year)
    else:
        domain_name, domain = find_camera_domain(camera)
        if domain is None:
            raise ValueError(
                f"Camera '{camera}' is in no domain of camera_config.json and its name starts "
                f"with no domain name. Add it to a domain, or pass root= (folder holding the year folders)."
            )
        year_folder = Path(domain['archive_path'].format(year=hour_utc.year))

    # month / day / hour, no zero padding in folder names
    folder = (
        year_folder
        / str(hour_utc.month)
        / str(hour_utc.day)
        / str(hour_utc.hour)
        / (camera + CAMERA_FOLDER_SUFFIX)
    )
    return folder


# convert a user time to a UTC timestamp, as used by the archive folders and file names
def to_utc_timestamp(time) -> pd.Timestamp:
    """
    Convert a time to a timezone-aware pandas Timestamp in UTC.

    Parameters
    ----------
    time : str, datetime or pd.Timestamp
        E.g. '2026-10-13 12:33:34'. A time without timezone is read as LOCAL_TIMEZONE.

    Returns
    -------
    timestamp_utc : pd.Timestamp
        The same moment, expressed in UTC.
    """
    timestamp = pd.Timestamp(time)

    # attach the local timezone to naive times
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(LOCAL_TIMEZONE)

    timestamp_utc = timestamp.tz_convert('UTC')

    return timestamp_utc


# names of the files in a folder that match a pattern, filtered by the file server
def list_matching(folder, pattern: str) -> list:
    """
    Return the names of the files in `folder` that match `pattern` ('*', '?').

    On Windows the pattern is handed to FindFirstFileW, so a network drive
    sends back only the matching names (~50 ms) instead of all ~30 000
    (~1 s, what os.listdir does). Elsewhere: os.listdir plus fnmatch.

    Parameters
    ----------
    folder : str or Path
        Folder to search, not searched recursively.

    pattern : str
        File name pattern, e.g. '*_-_179199137*.png'.

    Returns
    -------
    file_names : list of str
        Matching file names (not full paths), in no particular order.
        Empty if nothing matches or the folder does not exist.
    """
    # not Windows: plain listing, filtered here
    if os.name != 'nt':
        if not os.path.isdir(folder):
            return []
        file_names = []
        for file_name in os.listdir(folder):
            if fnmatch.fnmatch(file_name, pattern):
                file_names.append(file_name)
        return file_names

    # Windows API: FindFirstFileW / FindNextFileW / FindClose
    # (wintypes imported here: it only exists on Windows)
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.FindFirstFileW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.WIN32_FIND_DATAW)]
    kernel32.FindFirstFileW.restype = wintypes.HANDLE
    kernel32.FindNextFileW.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.WIN32_FIND_DATAW)]
    kernel32.FindNextFileW.restype = wintypes.BOOL
    kernel32.FindClose.argtypes = [wintypes.HANDLE]
    kernel32.FindClose.restype = wintypes.BOOL
    invalid_handle = wintypes.HANDLE(-1).value

    # first match; an invalid handle means no match or no folder
    find_data = wintypes.WIN32_FIND_DATAW()
    search = os.path.join(str(folder), pattern)
    handle = kernel32.FindFirstFileW(search, ctypes.byref(find_data))
    if handle == invalid_handle:
        return []

    # all further matches
    file_names = []
    try:
        while True:
            file_names.append(find_data.cFileName)
            more = kernel32.FindNextFileW(handle, ctypes.byref(find_data))
            if not more:
                break
    finally:
        kernel32.FindClose(handle)

    return file_names


if __name__ == '__main__':

    import matplotlib.pyplot as plt
    import laser_beam as lb

    # quick test: camera 91 (BB CMC out), a typical unsaturated shot at 17:00 local
    camera = 'L1-CMP-C91'
    wanted_time = '2026-10-13 17:00:00'

    # load the image as a 2D DataArray
    data = load_camera_image_from_archiver(camera, wanted_time)

    lb.plot_2D(data)

    plt.show()
