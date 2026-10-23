"""Playground for load_excel — load one example table, look at it, plot it.

Generate the tables first (only needed once):

    python tests/io/load_excel/make_tables.py

Then run:

    python tests/io/load_excel/play_load_excel.py

Change CASE below to switch between the example tables.
"""

import matplotlib.pyplot as plt

from pathlib import Path

import laser_beam as lb


# folder holding the generated example tables
TABLE_FOLDER = Path(__file__).parent / 'tables'

# which example to load — see the table below
CASE = 'test'

# what each example table shows
CASES = {
    'test':           'me trying something',
    'full':           'every columns row, one axis shared by two value columns',
    'minimal':        'only a name_unique row, everything else defaults',
    'two_groups':     'two independent axes of different length',
    'axis_right':     'the axis row marks the second column',
    'conflict':       'header and columns block disagree about units -> raises',
    'duplicate_name': 'two columns claiming the same name -> raises',
    'coord_gap':      'gap inside the axis column -> raises',
    'no_markers':     'old style sheet without section markers -> raises',
}


# print what came back, one block per DataArray
def describe(data_arrays: dict) -> None:
    """
    Print the structure and attributes of every loaded DataArray.

    Parameters
    ----------
    data_arrays : dict
        Output of load_excel.
    """
    print(f"loaded {len(data_arrays)} DataArray(s): {list(data_arrays)}")

    for name in data_arrays:
        da = data_arrays[name]
        dim = da.dims[0]

        print('')
        print(f"  {name}")
        print(f"    axis         {dim}  ({da.sizes[dim]} points)")
        print(f"    values       {da.values.tolist()}")
        print(f"    axis values  {da.coords[dim].values.tolist()}")
        print(f"    units        {da.attrs.get('units')}")
        print(f"    axis units   {da.coords[dim].attrs.get('units')}")

        # the sheet writes 'label' and 'legend', the plot reads these two
        print(f"    y axis label {da.attrs.get('long_name', da.name)}")
        print(f"    x axis label {da.coords[dim].attrs.get('long_name', dim)}")
        print(f"    legend entry {da.attrs.get('label', da.name)}")

        # everything the header block contributed ends up here too
        rest = {}
        for key in da.attrs:
            if key not in ['units', 'long_name', 'label']:
                rest[key] = da.attrs[key]
        print(f"    other attrs  {rest}")


if __name__ == '__main__':
    file_path = TABLE_FOLDER / f'{CASE}.xlsx'

    print(f"case '{CASE}': {CASES[CASE]}")
    print(f"file: {file_path.name}")
    print('')

    # load, and show the error instead of a traceback for the failing cases
    try:
        data_arrays = lb.load_excel(file_path)
    except ValueError as error:
        print('load_excel refused this file:')
        print(f"  {error}")
        raise SystemExit(0)

    describe(data_arrays)

    # plot every value column, each one gets its own axes
    n_plots = len(data_arrays)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4), squeeze=False)

    for i, name in enumerate(data_arrays):
        lb.plot_1D(data_arrays[name], ax=axes[0][i], marker='o')

    plt.tight_layout()
    plt.show()
