"""Check the measurements the Camera Manager stores in each archive png.

The camera only delivers the pixels. The Camera Manager (RMC110 Camera
Manager, NI IMAQ) calculates beam parameters from them and stores the
results in the metadata of every archive png ('Measurements': centroid,
D4 sigma, FWHM, 1/e^2, knife edge, ...) plus two lineouts. This script
recomputes them from the pixels and compares. The Camera Manager was never
optimized for 16 bit cameras.

Two example images are kept in ./images (copied from T:, camera folder name
kept, so load_camera_image_from_file can read them too):

    L1-BB-C06   12 bit camera, png stretched x16.003, peak  3 912 counts
    L1-CMP-C91  16 bit camera, png = counts,           peak 49 004 counts

Run:

    python tests/io/load_camera_image_from_archiver/validate_eli_camera_measurements.py

Prints one table per image and shows a figure (one row per image: the image
with centroid and lineouts, and the table), saved next to this script as
validate_eli_camera_measurements.png.

What the Camera Manager does (found with these images):
    - all lengths are in pixels of the saved (binned) image, not um
    - pixel (0, 0) is the top left corner, as in the png (no flipud)
    - centroid: centre of gravity of all pixels, no threshold, origin at
      (columns / 2, rows / 2); 'Centroid y' grows downwards
    - D4 sigma major / minor: 4 * sqrt of the second moments along the
      principal axes, no threshold
    - 'LineoutX' is the COLUMN through the centroid (a vertical profile),
      'LineoutY' the ROW through the centroid (a horizontal profile), in counts
    - FWHM and 1/e^2: full width of the lineout at 50 % / 13.5 % of its peak,
      edges interpolated linearly; 'Horizonal' (sic) on LineoutY, 'Vertical'
      on LineoutX
    - knife edge 90/10, 80/20: distance between 10 % and 90 % (20 %, 80 %) of
      the cumulative PROJECTION (image summed over the other axis), not of a lineout
    - calculated wrongly by the Camera Manager (the camera data is fine):
        'Horizonal' knife edges, 12 and 16 bit: 0.6 .. 0.9 instead of 30 .. 180 px.
            Cause unknown. Not a unit or scale error (not proportional to the
            real width); the values look like energy fractions, not positions.
            The vertical knife edge, same method, is correct.
        'MaxValue', 16 bit only: never above the 12 bit range (4088 .. 4092,
            just below 4095 = 2^12 - 1), also when the peak is 49 004 counts.
            Probably a 12 bit assumption / typecast; exact mechanism unknown
            (a plain 12 bit clip would give 4095).
        'Angle from vertical': 0 for a tilted beam that is not 'Astigmatic?'
            (not checked in this script)

Agreement column:
    ok              saved and calculated value agree
    fail (known)    they do not agree, known Camera Manager bug: shown, but the
                    test still passes, so a new problem is not hidden among known ones
    FAIL            they do not agree, unexpected: the test fails
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# folder with the example images (one sub folder per camera, as on T:)
IMAGE_FOLDER = Path(__file__).parent / 'images'

# figure is saved here
FIGURE_PATH = Path(__file__).with_suffix('.png')

# accepted differences for the 'exact' checks
TOLERANCE_PX = 1e-2         # centroid, D4 sigma, widths
TOLERANCE_COUNTS = 1.0      # lineouts (counts are rounded by the Camera Manager)

# bit depth of the example cameras (not stored in the png)
BIT_DEPTH = {
    'L1-BB-C06': 12,
    'L1-CMP-C91': 16,
}

# fractions of the peak for the width checks
LEVEL_FWHM = 0.5
LEVEL_1_E2 = np.exp(-2)     # 13.5 %

# table cell colours per status
STATUS_COLORS = {'ok': '#c8e6c9', 'fail (known)': '#ffe0b2', 'FAIL': '#ffcdd2'}


# read one archive png: counts image (row 0 = top), measurements and lineouts
def read_camera_png(path: Path) -> dict:
    """
    Read an archive png as the Camera Manager sees it.

    Parameters
    ----------
    path : Path
        Archive png.

    Returns
    -------
    image : dict
        'counts' (2D array, row 0 = top), 'measurements' (dict), 'max_value'
        (float), 'camera_type' (str), 'lineout_x' and 'lineout_y' (1D arrays).
    """
    png_image = Image.open(path)
    info = png_image.info
    measurements = json.loads(info['Measurements'])

    # undo the per image stretch, as load_camera_image_from_file does (but without flipud)
    png = np.asarray(png_image).astype(np.float64)
    counts = png * measurements['Total power'] / png.sum()

    image = {
        'counts': counts,
        'measurements': measurements,
        'max_value': float(info['MaxValue']),
        'camera_type': info.get('Camera type', 'unknown'),
        'lineout_x': np.array(json.loads(info['LineoutX'])['Pixels Line'], dtype=np.float64),
        'lineout_y': np.array(json.loads(info['LineoutY'])['Pixels Line'], dtype=np.float64),
    }
    return image


# full width of a profile at a fraction of its peak, edges interpolated between pixels
def width_at_level(profile: np.ndarray, fraction: float) -> float:
    """
    Width of a profile where it crosses `fraction` of its maximum.

    Takes the outermost points at or above the level and interpolates
    linearly to the level on both sides.

    Parameters
    ----------
    profile : np.ndarray
        1D profile, one value per pixel.

    fraction : float
        Level as a fraction of the maximum, e.g. 0.5 for the FWHM.

    Returns
    -------
    width : float
        Width in pixels.
    """
    level = fraction * profile.max()
    above = np.where(profile >= level)[0]
    first = above[0]
    last = above[-1]

    # left edge: between first - 1 (below) and first (above)
    if first == 0:
        left = 0.0
    else:
        below_value = profile[first - 1]
        above_value = profile[first]
        left = first - 1 + (level - below_value) / (above_value - below_value)

    # right edge: between last (above) and last + 1 (below)
    if last == len(profile) - 1:
        right = float(last)
    else:
        above_value = profile[last]
        below_value = profile[last + 1]
        right = last + (above_value - level) / (above_value - below_value)

    width = right - left
    return width


# knife edge width: distance between two levels of the cumulative profile
def knife_edge_width(profile: np.ndarray, low: float, high: float) -> float:
    """
    Distance between the positions where the cumulative profile reaches `low` and `high`.

    Parameters
    ----------
    profile : np.ndarray
        1D profile, one value per pixel.

    low, high : float
        Fractions of the total, e.g. 0.1 and 0.9.

    Returns
    -------
    width : float
        Width in pixels.
    """
    cumulative = np.cumsum(profile) / profile.sum()
    positions = np.arange(len(profile))
    position_low = np.interp(low, cumulative, positions)
    position_high = np.interp(high, cumulative, positions)
    width = position_high - position_low
    return width


# one compared quantity: values, difference and status
def compare(name: str, definition: str, camera_value: float, own_value: float, tolerance: float, kind: str) -> dict:
    """
    Compare a camera value with the own value.

    Status:
        'ok'            within the tolerance
        'fail (known)'  outside, but kind='known bug': the Camera Manager is known
                        to calculate this wrongly, does not fail the test
        'FAIL'          outside, unexpected (kind='exact'): fails the test

    Returns
    -------
    record : dict
        'name', 'definition', 'camera', 'own', 'difference', 'status'.
    """
    difference = own_value - camera_value

    if abs(difference) <= tolerance:
        status = 'ok'
    elif kind == 'known bug':
        status = 'fail (known)'
    else:
        status = 'FAIL'

    record = {
        'name': name,
        'definition': definition,
        'camera': camera_value,
        'own': own_value,
        'difference': difference,
        'status': status,
    }
    return record


# recompute all measurements of one image and compare
def validate_image(path: Path) -> dict:
    """
    Compare the Camera Manager's measurements of one png with own calculations.

    Returns
    -------
    result : dict
        'path', 'image' (from read_camera_png), 'centroid' (column, row) and
        'records' (list of dicts from compare).
    """
    image = read_camera_png(path)
    counts = image['counts']
    measurements = image['measurements']
    rows, columns = counts.shape

    records = []

    # ---- centre of gravity, origin at (columns / 2, rows / 2) ----
    row_grid, column_grid = np.mgrid[0:rows, 0:columns]
    total = counts.sum()
    centroid_column = (counts * column_grid).sum() / total
    centroid_row = (counts * row_grid).sum() / total

    records.append(compare('Centroid x', 'centre of gravity, from image centre',
                           measurements['Centroid x'], centroid_column - columns / 2, TOLERANCE_PX, 'exact'))
    records.append(compare('Centroid y', 'as x, grows downwards',
                           measurements['Centroid y'], centroid_row - rows / 2, TOLERANCE_PX, 'exact'))

    # ---- D4 sigma along the principal axes ----
    variance_column = (counts * (column_grid - centroid_column) ** 2).sum() / total
    variance_row = (counts * (row_grid - centroid_row) ** 2).sum() / total
    covariance = (counts * (column_grid - centroid_column) * (row_grid - centroid_row)).sum() / total
    eigenvalues = np.linalg.eigvalsh(np.array([[variance_column, covariance], [covariance, variance_row]]))
    d4_major = 4 * np.sqrt(eigenvalues[1])
    d4_minor = 4 * np.sqrt(eigenvalues[0])

    records.append(compare('D4 sigma major', '4 sqrt(2nd moment), principal axis',
                           measurements['D4 sigma major'], d4_major, TOLERANCE_PX, 'exact'))
    records.append(compare('D4 sigma minor', 'as major, other axis',
                           measurements['D4 sigma minor'], d4_minor, TOLERANCE_PX, 'exact'))

    # ---- lineouts: column / row through the centroid (max. difference in counts) ----
    column_through_centroid = counts[:, int(round(centroid_column))]
    row_through_centroid = counts[int(round(centroid_row)), :]
    difference_x = np.abs(column_through_centroid - image['lineout_x']).max()
    difference_y = np.abs(row_through_centroid - image['lineout_y']).max()

    records.append(compare('LineoutX', 'column through centroid (max diff)', 0.0, difference_x, TOLERANCE_COUNTS, 'exact'))
    records.append(compare('LineoutY', 'row through centroid (max diff)', 0.0, difference_y, TOLERANCE_COUNTS, 'exact'))

    # ---- FWHM and 1/e^2 on the stored lineouts ----
    horizontal = measurements['Horizonal']      # sic, spelled like this in the metadata
    vertical = measurements['Vertical']
    line_x = image['lineout_x']                 # vertical profile
    line_y = image['lineout_y']                 # horizontal profile

    records.append(compare('Horizontal FWHM', 'LineoutY width at 50 %',
                           horizontal['FWHM'], width_at_level(line_y, LEVEL_FWHM), TOLERANCE_PX, 'exact'))
    records.append(compare('Vertical FWHM', 'LineoutX width at 50 %',
                           vertical['FWHM'], width_at_level(line_x, LEVEL_FWHM), TOLERANCE_PX, 'exact'))
    records.append(compare('Horizontal 1/e^2', 'LineoutY width at 13.5 %',
                           horizontal['1/e^2'], width_at_level(line_y, LEVEL_1_E2), TOLERANCE_PX, 'exact'))
    records.append(compare('Vertical 1/e^2', 'LineoutX width at 13.5 %',
                           vertical['1/e^2'], width_at_level(line_x, LEVEL_1_E2), TOLERANCE_PX, 'exact'))

    # ---- knife edges on the projections (image summed over the other axis) ----
    projection_horizontal = counts.sum(axis=0)  # one value per column
    projection_vertical = counts.sum(axis=1)    # one value per row

    records.append(compare('Vertical 90/10 knife', '10..90 % of row projection',
                           vertical['90/10 knife'], knife_edge_width(projection_vertical, 0.1, 0.9), TOLERANCE_PX, 'exact'))
    records.append(compare('Vertical 80/20 knife', '20..80 % of row projection',
                           vertical['80/20 knife'], knife_edge_width(projection_vertical, 0.2, 0.8), TOLERANCE_PX, 'exact'))

    # horizontal knife edges are calculated wrongly by the Camera Manager (< 1 px), cause unknown
    records.append(compare('Horizontal 90/10 knife', '10..90 % of column proj. (Manager, cause unknown)',
                           horizontal['90/10 knife'], knife_edge_width(projection_horizontal, 0.1, 0.9), TOLERANCE_PX, 'known bug'))
    records.append(compare('Horizontal 80/20 knife', '20..80 % of column proj. (Manager, cause unknown)',
                           horizontal['80/20 knife'], knife_edge_width(projection_horizontal, 0.2, 0.8), TOLERANCE_PX, 'known bug'))

    # ---- peak: on 16 bit cameras MaxValue stays below the 12 bit maximum (~4092) ----
    records.append(compare('MaxValue', 'peak counts (16 bit: capped at 12 bit)', image['max_value'], counts.max(), 0.5, 'known bug'))

    result = {
        'path': path,
        'image': image,
        'centroid': (centroid_column, centroid_row),
        'records': records,
    }
    return result


# print the table of one image
def print_result(result: dict):
    image = result['image']
    rows, columns = image['counts'].shape

    print(f"{result['path'].parent.name} / {result['path'].name}")
    print(f"    {image['camera_type']}, {rows} x {columns} px, peak {image['counts'].max():.0f} counts")
    for record in result['records']:
        print(f"    {record['name']:24s} camera {record['camera']:12.3f}   own {record['own']:12.3f}   "
              f"diff {record['difference']:+10.3f}   {record['status']}")
    print()


# one row per image: image with centroid and lineouts left, table right
def plot_results(results: list):
    figure, axes = plt.subplots(
        len(results), 2,
        figsize=(17, 6.5 * len(results)),
        gridspec_kw={'width_ratios': [1, 2.6]},
        squeeze=False,
    )

    for row_number, result in enumerate(results):
        image = result['image']
        counts = image['counts']
        rows, columns = counts.shape
        centroid_column, centroid_row = result['centroid']
        ax_image = axes[row_number, 0]
        ax_table = axes[row_number, 1]

        # camera name from the folder, bit depth from BIT_DEPTH (not stored in the png)
        camera = result['path'].parent.name.replace('-_-IMG', '')
        bit_depth = BIT_DEPTH.get(camera)
        if bit_depth is None:
            bit_depth_text = 'bit depth unknown'
        else:
            bit_depth_text = f'{bit_depth} bit'

        # image as the Camera Manager shows it (row 0 at the top), centroid and lineouts
        ax_image.imshow(counts, cmap='nipy_spectral', origin='upper')
        ax_image.axvline(round(centroid_column), color='white', linewidth=0.8, label='LineoutX (column)')
        ax_image.axhline(round(centroid_row), color='white', linewidth=0.8, linestyle='--', label='LineoutY (row)')
        ax_image.plot(centroid_column, centroid_row, 'w+', markersize=12, markeredgewidth=2)
        ax_image.set_title(
            f"{camera}, {bit_depth_text}\n"
            f"{image['camera_type']}, {rows} x {columns} px, peak {counts.max():.0f} counts",
            fontsize=10,
        )
        ax_image.set_xlabel('column (px)')
        ax_image.set_ylabel('row (px)')
        ax_image.legend(loc='lower left', fontsize=8)

        # table: quantity, definition, saved, calculated, difference, agreement
        cell_text = []
        cell_colors = []
        for record in result['records']:
            cell_text.append([
                record['name'],
                record['definition'],
                f"{record['camera']:.3f}",
                f"{record['own']:.3f}",
                f"{record['difference']:+.3f}",
                record['status'],
            ])
            status_color = STATUS_COLORS[record['status']]
            cell_colors.append(['white', 'white', 'white', 'white', 'white', status_color])

        ax_table.axis('off')
        table = ax_table.table(
            cellText=cell_text,
            cellColours=cell_colors,
            colLabels=['quantity', 'definition (px of saved image)', 'saved', 'calculated', 'difference', 'agreement'],
            colWidths=[0.17, 0.37, 0.12, 0.12, 0.12, 0.10],
            cellLoc='left',
            loc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.35)

    figure.tight_layout()
    return figure


if __name__ == '__main__':

    # every png below IMAGE_FOLDER
    paths = sorted(IMAGE_FOLDER.glob('*/*.png'))
    if len(paths) == 0:
        raise FileNotFoundError(f'No example images in {IMAGE_FOLDER}')

    # validate and print each image
    results = []
    for path in paths:
        result = validate_image(path)
        print_result(result)
        results.append(result)

    # figure: one row per image
    figure = plot_results(results)
    figure.savefig(FIGURE_PATH, dpi=100)
    print(f'figure saved: {FIGURE_PATH}')

    # summary: count known and unexpected failures
    failed = []
    known_count = 0
    for result in results:
        for record in result['records']:
            if record['status'] == 'FAIL':
                failed.append(f"{result['path'].parent.name}: {record['name']}")
            if record['status'] == 'fail (known)':
                known_count = known_count + 1

    if len(failed) == 0:
        print(f'passed ({len(paths)} images): no unexpected failures, {known_count} known Camera Manager bugs')
    else:
        print(f'FAILED: {failed}')

    plt.show()

    if len(failed) > 0:
        raise AssertionError(f'unexpected failures: {failed}')
