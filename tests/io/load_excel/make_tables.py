"""Generate the example tables used by validate_load_excel.py.

Run this once to (re)create the .xlsx fixtures:

    python tests/io/load_excel/make_tables.py

Only the tables listed at the bottom are written, your own scratch tables in
the same folder are left alone.
"""

import openpyxl

from pathlib import Path


# folder holding the generated example tables
TABLE_FOLDER = Path(__file__).parent / 'tables'


# write one list of rows to a fresh xlsx file
def write_table(file_name: str, rows: list) -> None:
    """
    Write rows to a single-sheet workbook.

    Parameters
    ----------
    file_name : str
        Name of the file inside TABLE_FOLDER.

    rows : list
        One list of cell values per sheet row. None leaves a cell empty.
    """
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = 'List1'

    # write the rows top to bottom, left to right
    for row in rows:
        sheet.append(row)

    TABLE_FOLDER.mkdir(parents=True, exist_ok=True)
    workbook.save(TABLE_FOLDER / file_name)
    print(f"wrote {file_name}")


# 1: every row of the columns block, one axis shared by two value columns
FULL = [
    ['header'],
    ['title',   'My test data'],
    ['date',    '04.14.2026'],
    ['comment', 'Some data to test the import function'],
    ['columns'],
    ['name_unique', 'z',                    'd_x',           'd_y'],
    ['axis',        'yes'],
    ['label',       'Propagation distance', 'Beam diameter', 'Beam diameter'],
    ['legend',      None,                   'X arm',         'Y arm'],
    ['units',       'mm',                   'um',            'um'],
    ['data'],
    [None, 1, 3, 5],
    [None, 2, 5, 3],
    [None, 3, 8, 6],
    [None, 4, 2, 5],
]

# 2: only a name_unique row, everything else falls back to defaults
MINIMAL = [
    ['header'],
    ['title', 'Minimal table'],
    ['columns'],
    ['name_unique', 'z', 'signal'],
    ['data'],
    [None, 1, 10],
    [None, 2, 20],
    [None, 3, 30],
]

# 3: two independent axes of different length
TWO_GROUPS = [
    ['header'],
    ['title', 'Both arms'],
    ['columns'],
    ['name_unique', 'z1',  'd_1',   'z2',  'd_2'],
    ['axis',        'yes', None,    'yes', None],
    ['label',       'z',   'Width', 'z',   'Width'],
    ['legend',      None,  'X arm', None,  'Y arm'],
    ['units',       'mm',  'um',    'mm',  'um'],
    ['data'],
    [None, 0,  310, 0, 295],
    [None, 5,  260, 6, 250],
    [None, 10, 215, None, None],
]

# 4: the axis is not the leftmost column
AXIS_RIGHT = [
    ['header'],
    ['title', 'Axis on the right'],
    ['columns'],
    ['name_unique', 'signal', 'time'],
    ['axis',        'no',     'yes'],
    ['label',       'Signal', 'Delay'],
    ['units',       'V',      'ps'],
    ['data'],
    [None, 10, 0.0],
    [None, 20, 0.5],
    [None, 30, 1.0],
]

# 5: the header and the columns block disagree about units
CONFLICT = [
    ['header'],
    ['title', 'Clashing units'],
    ['units', 'mm'],
    ['columns'],
    ['name_unique', 'z',   'signal'],
    ['axis',        'yes'],
    ['units',       'mm',  'um'],
    ['data'],
    [None, 1, 10],
    [None, 2, 20],
]

# 6: two columns claiming the same name
DUPLICATE_NAME = [
    ['header'],
    ['title', 'Repeated name'],
    ['columns'],
    ['name_unique', 'z',   'width', 'width'],
    ['axis',        'yes'],
    ['units',       'mm',  'um',    'um'],
    ['data'],
    [None, 1, 10, 12],
    [None, 2, 20, 22],
]

# 7: no section markers at all
NO_MARKERS = [
    ['title', 'Old style sheet'],
    [None],
    ['Coordinate', 'X', 'Y'],
    ['Position', 'Length', 'Length'],
    ['mm', 'um', 'um'],
    [1, 3, 5],
    [2, 5, 3],
]

# 8: a gap inside an axis column must be caught
COORD_GAP = [
    ['header'],
    ['title', 'Broken axis'],
    ['columns'],
    ['name_unique', 'z',   'signal'],
    ['axis',        'yes'],
    ['data'],
    [None, 1,    10],
    [None, None, 20],
    [None, 3,    30],
]


if __name__ == '__main__':
    write_table('full.xlsx', FULL)
    write_table('minimal.xlsx', MINIMAL)
    write_table('two_groups.xlsx', TWO_GROUPS)
    write_table('axis_right.xlsx', AXIS_RIGHT)
    write_table('conflict.xlsx', CONFLICT)
    write_table('duplicate_name.xlsx', DUPLICATE_NAME)
    write_table('no_markers.xlsx', NO_MARKERS)
    write_table('coord_gap.xlsx', COORD_GAP)
    print('done')
