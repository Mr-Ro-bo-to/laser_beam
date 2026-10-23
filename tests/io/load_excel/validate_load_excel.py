"""Check load_excel against the example tables.

Generate the tables first:

    python tests/io/load_excel/make_tables.py

Then run:

    python tests/io/load_excel/validate_load_excel.py
"""

from pathlib import Path

import laser_beam as lb


# folder holding the generated example tables
TABLE_FOLDER = Path(__file__).parent / 'tables'


# run a load that is expected to fail and return the error message
def expect_error(file_name: str) -> str:
    """
    Load a table that should raise, and hand back the message.

    Parameters
    ----------
    file_name : str
        Name of the table inside TABLE_FOLDER.

    Returns
    -------
    message : str
        Text of the raised ValueError.
    """
    try:
        lb.load_excel(TABLE_FOLDER / file_name)
    except ValueError as error:
        return str(error)

    raise AssertionError(f"expected '{file_name}' to raise, but it did not")


# 1: every row of the columns block, one axis shared by two value columns
def test_full():
    data_arrays = lb.load_excel(TABLE_FOLDER / 'full.xlsx')

    assert sorted(data_arrays) == ['d_x', 'd_y']

    d_x = data_arrays['d_x']
    assert d_x.name == 'd_x'
    assert d_x.dims == ('z',)
    assert d_x.values.tolist() == [3, 5, 8, 2]
    assert d_x.coords['z'].values.tolist() == [1, 2, 3, 4]

    # the sheet says 'label', the plot reads 'long_name'
    assert d_x.attrs['long_name'] == 'Beam diameter'
    assert data_arrays['d_y'].attrs['long_name'] == 'Beam diameter'

    # the sheet says 'legend', the plot reads 'label'
    assert d_x.attrs['label'] == 'X arm'
    assert data_arrays['d_y'].attrs['label'] == 'Y arm'

    # units per column, and the axis keeps its own
    assert d_x.attrs['units'] == 'um'
    assert d_x.coords['z'].attrs['units'] == 'mm'
    assert d_x.coords['z'].attrs['long_name'] == 'Propagation distance'

    # header attributes reach every column
    assert d_x.attrs['title'] == 'My test data'

    # structural rows must not leak into the attributes
    assert 'name_unique' not in d_x.attrs
    assert 'axis' not in d_x.attrs
    assert 'legend' not in d_x.attrs

    print('1 full                      ok')


# 2: only a name_unique row, so the defaults have to fill in
def test_minimal():
    data_arrays = lb.load_excel(TABLE_FOLDER / 'minimal.xlsx')

    # no axis row, so the first column becomes the axis
    assert list(data_arrays) == ['signal']

    signal = data_arrays['signal']
    assert signal.dims == ('z',)
    assert signal.values.tolist() == [10, 20, 30]
    assert signal.coords['z'].values.tolist() == [1, 2, 3]
    assert signal.attrs['units'] == 'arb.u.'

    # nothing to label with, so the plot falls back to the name
    assert 'long_name' not in signal.attrs
    assert 'label' not in signal.attrs

    print('2 minimal                   ok')


# 3: two axes of different length in one sheet
def test_two_groups():
    data_arrays = lb.load_excel(TABLE_FOLDER / 'two_groups.xlsx')

    assert sorted(data_arrays) == ['d_1', 'd_2']

    assert data_arrays['d_1'].dims == ('z1',)
    assert data_arrays['d_1'].values.tolist() == [310, 260, 215]

    # the shorter group keeps its own length, it is not padded to match
    assert data_arrays['d_2'].dims == ('z2',)
    assert data_arrays['d_2'].values.tolist() == [295, 250]
    assert data_arrays['d_2'].coords['z2'].values.tolist() == [0, 6]

    # same axis label on both, different legend entries
    assert data_arrays['d_1'].attrs['long_name'] == 'Width'
    assert data_arrays['d_2'].attrs['long_name'] == 'Width'
    assert data_arrays['d_1'].attrs['label'] == 'X arm'
    assert data_arrays['d_2'].attrs['label'] == 'Y arm'

    print('3 two groups                ok')


# 4: the axis row picks a column the position rule would miss
def test_axis_right():
    data_arrays = lb.load_excel(TABLE_FOLDER / 'axis_right.xlsx')

    # without the axis row the first column would have become the axis
    assert list(data_arrays) == ['signal']

    signal = data_arrays['signal']
    assert signal.dims == ('time',)
    assert signal.values.tolist() == [10, 20, 30]
    assert signal.coords['time'].values.tolist() == [0.0, 0.5, 1.0]
    assert signal.coords['time'].attrs['long_name'] == 'Delay'

    print('4 axis on the right         ok')


# 5: header and columns block disagree, so the sheet has to be fixed
def test_conflict():
    message = expect_error('conflict.xlsx')

    # the message has to name the file, attribute, column and both values
    assert 'conflict.xlsx' in message
    assert 'units' in message
    assert 'signal' in message
    assert 'mm' in message
    assert 'um' in message

    print('5 conflict                  ok')


# 6: a repeated name, with a pointer to the label row
def test_duplicate_name():
    message = expect_error('duplicate_name.xlsx')
    assert 'width' in message
    assert 'name_unique' in message

    # the error should teach the fix, not just refuse
    assert 'label' in message

    print('6 duplicate name            ok')


# 7: a sheet without section markers
def test_no_markers():
    message = expect_error('no_markers.xlsx')
    assert 'header' in message
    assert 'columns' in message
    assert 'data' in message

    print('7 missing markers           ok')


# 8: a gap inside an axis column would shift every value below it
def test_coordinate_gap():
    message = expect_error('coord_gap.xlsx')
    assert 'z' in message
    assert 'empty cell' in message

    print('8 axis gap                  ok')


if __name__ == '__main__':
    test_full()
    test_minimal()
    test_two_groups()
    test_axis_right()
    test_conflict()
    test_duplicate_name()
    test_no_markers()
    test_coordinate_gap()
    print('all checks passed')
