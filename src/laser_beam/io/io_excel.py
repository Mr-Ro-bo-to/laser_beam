"""Docstring for laser_beam.io.io_excel

Import of Excel sheets written in the "laser_beam" table format.

Three reserved keywords in column A mark the sections. Every row belongs to
the section opened by the nearest marker above it. Column A holds labels
only, data values start in column B.

    header
    title        My test data
    date         04.14.2026
    columns
    name_unique  z                      d_x             d_y
    axis         yes
    label        Propagation distance   Beam diameter   Beam diameter
    legend                              X arm           Y arm
    units        mm                     um              um
    data
                 1                      3               5
                 2                      5               3

Rows of the columns block
-------------------------
name_unique : short handle without spaces, unique across the sheet. Becomes
    the DataArray name, the key of the returned dict, and the dimension name
    of an axis column.

axis : marks the column the others are plotted against. Any entry except
    'no', 'false', '0' and '-' counts as a mark. Columns without a mark are
    value columns and attach to the nearest marked column to their left.

label : what the plot writes on the axis. Stored as 'long_name'.

legend : what the plot writes in the legend. Stored as 'label'. Optional,
    the legend falls back to name_unique.

units : stored as 'units', defaults to 'arb.u.'.

Any other row is carried into attrs unchanged, so the vocabulary is open.

Header rows describe the whole sheet. They go into the attrs of every value
DataArray, but not into the axis coordinate. Anything an axis needs, such as
its units, belongs in the columns block.
"""

import pandas as pd
import xarray as xr

from pathlib import Path


__all__ = ['load_excel']


# read a laser_beam format excel sheet into one DataArray per value column
def load_excel(path, sheet=None) -> dict:
    """
    Load an Excel sheet written in the laser_beam table format.

    The sheet is split by the 'header', 'columns' and 'data' markers in
    column A. Each value column becomes one DataArray carrying the axis it
    is plotted against and the merged header and column attributes. The
    axis coordinate carries only its own column attributes.

    Parameters
    ----------
    path : str or Path
        Path to the .xlsx or .xls file.

    sheet : str or int, default=None
        Sheet name or index. None reads the first sheet.

    Returns
    -------
    data_arrays : dict
        name_unique -> xr.DataArray, one entry per value column.

    Examples
    --------
    load_excel(path='tests/io/load_excel/tables/full.xlsx')

    data_arrays = load_excel(
        path='tests/io/load_excel/tables/full.xlsx',
        sheet='List1',
    )
    """
    # setup file path
    file_path = Path(path)
    file_name = file_path.name

    # read the whole sheet untouched, the markers decide the structure later
    if file_path.suffix.lower() not in ['.xlsx', '.xls']:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    if sheet is None:
        sheet = 0

    raw = pd.read_excel(file_path, sheet_name=sheet, header=None, engine='openpyxl')

    # split the sheet into its three sections
    section_rows = find_section_rows(raw, file_name)

    header_start, header_end = section_bounds(raw, section_rows, 'header')
    columns_start, columns_end = section_bounds(raw, section_rows, 'columns')
    data_start, data_end = section_bounds(raw, section_rows, 'data')

    header = parse_header_block(raw, header_start, header_end)
    columns_block = parse_columns_block(raw, columns_start, columns_end)

    # describe the columns before touching the numbers
    n_cols = count_data_columns(columns_block, file_name)
    columns = classify_columns(columns_block, n_cols, file_name)

    data_columns = parse_data_block(raw, data_start, data_end, n_cols, file_name)

    # build the coordinate of each axis, so value columns can look them up
    coords_by_dim = {}
    for i in range(n_cols):
        if not columns[i]['is_axis']:
            continue

        values = data_columns[i]

        # a gap inside an axis would silently shift every value below it
        for value in values:
            if pd.isna(value):
                raise ValueError(
                    f"In '{file_name}': axis column '{columns[i]['name']}' has an "
                    f"empty cell between values. An axis must be complete, only "
                    f"trailing cells may be left blank."
                )

        # the header describes the sheet, not the axis, so leave it out here
        coord_attrs = resolve_column_attrs(
            header={},
            columns_block=columns_block,
            column_index=i,
            column_name=columns[i]['name'],
            file_name=file_name,
        )

        coords_by_dim[columns[i]['dim']] = xr.DataArray(
            data=values,
            dims=[columns[i]['dim']],
            name=columns[i]['dim'],
            attrs=coord_attrs,
        )

    # build one DataArray per value column
    data_arrays = {}
    for i in range(n_cols):
        if columns[i]['is_axis']:
            continue

        dim = columns[i]['dim']
        coord = coords_by_dim[dim]
        values = data_columns[i]

        # the column and its axis have to line up sample for sample
        if len(values) != len(coord):
            raise ValueError(
                f"In '{file_name}': column '{columns[i]['name']}' has "
                f"{len(values)} value(s) but its axis '{dim}' has {len(coord)}."
            )

        attrs = resolve_column_attrs(
            header=header,
            columns_block=columns_block,
            column_index=i,
            column_name=columns[i]['name'],
            file_name=file_name,
        )

        data_arrays[columns[i]['name']] = xr.DataArray(
            data=values,
            dims=[dim],
            coords={dim: coord},
            name=columns[i]['name'],
            attrs=attrs,
        )

    return data_arrays


# -----------------------------------------------------------------------------
# vocabulary of the sheet format, read by the helpers below
# -----------------------------------------------------------------------------

# section markers expected in column A
SECTION_MARKERS = ['header', 'columns', 'data']

# columns block rows that describe structure and never reach attrs
STRUCTURAL_LABELS = ['name_unique', 'axis']

# columns block rows stored under a different name in attrs
ATTR_RENAMES = {
    'label': 'long_name',   # plot_1D reads long_name for the axis label
    'legend': 'label',      # plot_1D reads label for the legend entry
}

# entries in the axis row that mean "not an axis column"
AXIS_FALSE_VALUES = ['no', 'false', '0', '-']

# used when the file states no units for a column
DEFAULT_UNITS = 'arb.u.'


# -----------------------------------------------------------------------------
# helpers, used only inside this module
# -----------------------------------------------------------------------------


# locate the row of each section marker in column A
def find_section_rows(raw: pd.DataFrame, file_name: str) -> dict:
    """
    Find the row index of every section marker.

    Parameters
    ----------
    raw : pd.DataFrame
        Whole sheet, read with header=None so row 0 is the first sheet row.

    file_name : str
        Name of the source file, used in error messages.

    Returns
    -------
    section_rows : dict
        Marker name -> row index, e.g. {'header': 0, 'columns': 4, 'data': 9}.
    """
    # scan column A for the reserved keywords
    section_rows = {}
    for i in range(len(raw)):
        cell = raw.iloc[i, 0]
        if pd.isna(cell):
            continue

        label = str(cell).strip().lower()
        if label not in SECTION_MARKERS:
            continue

        # a marker must sit alone on its row, so it cannot be confused with data
        rest_of_row = raw.iloc[i, 1:]
        if not rest_of_row.isna().all():
            raise ValueError(
                f"In '{file_name}': the section marker '{label}' in row {i + 1} "
                f"must be alone on its row, but that row also holds values."
            )

        if label in section_rows:
            raise ValueError(
                f"In '{file_name}': the section marker '{label}' appears twice "
                f"(rows {section_rows[label] + 1} and {i + 1})."
            )

        section_rows[label] = i

    # all three markers are required, there is no fallback for files without them
    missing = []
    for marker in SECTION_MARKERS:
        if marker not in section_rows:
            missing.append(marker)

    if missing:
        raise ValueError(
            f"In '{file_name}': missing section marker(s) {missing} in column A. "
            f"A laser_beam table needs all of {SECTION_MARKERS}."
        )

    # the data block is read to the end of the sheet, so it has to come last
    if section_rows['data'] < section_rows['columns']:
        raise ValueError(
            f"In '{file_name}': the 'data' marker (row {section_rows['data'] + 1}) "
            f"must come after the 'columns' marker "
            f"(row {section_rows['columns'] + 1})."
        )

    return section_rows


# find the first and last row belonging to one section
def section_bounds(raw: pd.DataFrame, section_rows: dict, marker: str) -> tuple:
    """
    Return the half-open row range of one section's body.

    Parameters
    ----------
    raw : pd.DataFrame
        Whole sheet.

    section_rows : dict
        Output of find_section_rows.

    marker : str
        Which section to bound, one of SECTION_MARKERS.

    Returns
    -------
    bounds : tuple
        (start_row, end_row), where start_row is the row after the marker and
        end_row is exclusive.
    """
    # the body starts right below the marker
    start_row = section_rows[marker] + 1

    # collect every marker sitting below this one
    later_rows = []
    for other_marker in SECTION_MARKERS:
        if section_rows[other_marker] > section_rows[marker]:
            later_rows.append(section_rows[other_marker])

    # stop at the nearest one, or run to the end of the sheet
    if later_rows:
        end_row = min(later_rows)
    else:
        end_row = len(raw)

    return start_row, end_row


# read the label/value rows of the header block
def parse_header_block(raw: pd.DataFrame, start_row: int, end_row: int) -> dict:
    """
    Read the shared-scope block into a flat dict.

    Parameters
    ----------
    raw : pd.DataFrame
        Whole sheet.

    start_row : int
        First row of the block body.

    end_row : int
        One past the last row of the block body.

    Returns
    -------
    header : dict
        Attribute name -> single value, applying to the whole sheet.
    """
    # each row is one label in column A and one value in column B
    header = {}
    for i in range(start_row, end_row):
        label_cell = raw.iloc[i, 0]
        if pd.isna(label_cell):
            continue

        label = str(label_cell).strip()
        value = raw.iloc[i, 1]

        # keep the native type, so a date stays a date
        if pd.isna(value):
            value = None

        # the sheet vocabulary differs from the attribute names
        attr_label = ATTR_RENAMES.get(label, label)
        header[attr_label] = value

    return header


# read the label/per-column-value rows of the columns block
def parse_columns_block(raw: pd.DataFrame, start_row: int, end_row: int) -> dict:
    """
    Read the column-scope block into a dict of per-column lists.

    Parameters
    ----------
    raw : pd.DataFrame
        Whole sheet.

    start_row : int
        First row of the block body.

    end_row : int
        One past the last row of the block body.

    Returns
    -------
    columns_block : dict
        Row label -> list of values, one entry per data column, None where
        the cell is empty. Structural labels keep their sheet name, the rest
        are renamed to their attribute name.
    """
    # each row is one label in column A and one value per data column after it
    columns_block = {}
    for i in range(start_row, end_row):
        label_cell = raw.iloc[i, 0]
        if pd.isna(label_cell):
            continue

        label = str(label_cell).strip()

        # column metadata is always text, so normalise it here
        values = []
        for j in range(1, raw.shape[1]):
            cell = raw.iloc[i, j]
            if pd.isna(cell):
                values.append(None)
            else:
                values.append(str(cell).strip())

        # structural rows are consumed later and keep their sheet name
        if label in STRUCTURAL_LABELS:
            columns_block[label] = values
        else:
            columns_block[ATTR_RENAMES.get(label, label)] = values

    return columns_block


# work out how many data columns the table has
def count_data_columns(columns_block: dict, file_name: str) -> int:
    """
    Count the data columns, using the name_unique row as the authority.

    Parameters
    ----------
    columns_block : dict
        Output of parse_columns_block.

    file_name : str
        Name of the source file, used in error messages.

    Returns
    -------
    n_cols : int
        Number of data columns.
    """
    # name_unique is the one mandatory row, every column must be named
    if 'name_unique' not in columns_block:
        raise ValueError(
            f"In '{file_name}': the columns block has no 'name_unique' row. "
            f"Every data column needs a short unique name."
        )

    # count names up to the first gap, so stray cells further right are ignored
    n_cols = 0
    for value in columns_block['name_unique']:
        if value is None:
            break
        n_cols += 1

    if n_cols == 0:
        raise ValueError(
            f"In '{file_name}': the 'name_unique' row of the columns block is "
            f"empty, so the table has no data columns."
        )

    return n_cols


# decide which columns are axes and which dimension each column belongs to
def classify_columns(columns_block: dict, n_cols: int, file_name: str) -> list:
    """
    Assign a role ('axis' or 'value') and a dim name to every column.

    A column marked in the axis row is an axis, and its name_unique is the
    dimension name. Every other column attaches to the nearest axis to its
    left, or to the only axis in the sheet if there is none to its left.
    With no axis row at all the first column becomes the axis.

    Parameters
    ----------
    columns_block : dict
        Output of parse_columns_block.

    n_cols : int
        Number of data columns.

    file_name : str
        Name of the source file, used in error messages.

    Returns
    -------
    columns : list
        One dict per column, with keys 'name', 'is_axis' and 'dim'.
    """
    names = columns_block['name_unique'][:n_cols]

    # the names key the returned dict and name the dims, so they must be unique
    seen_names = []
    for name in names:
        if name in seen_names:
            raise ValueError(
                f"In '{file_name}': the name '{name}' is used by more than one "
                f"column. 'name_unique' must be unique. Put the text you want "
                f"on the plot in the 'label' row instead, it may repeat."
            )
        seen_names.append(name)

    # step 1: which columns are axes
    axis_row = columns_block.get('axis')
    is_axis = []
    for i in range(n_cols):
        if axis_row is None:
            is_axis.append(False)
        else:
            is_axis.append(is_axis_mark(axis_row[i]))

    # nothing was marked, so the leftmost column is the axis
    if True not in is_axis:
        is_axis[0] = True

    # step 2: which dim each column belongs to
    dims = []
    for i in range(n_cols):
        if is_axis[i]:
            # an axis column is its own dim
            dims.append(names[i])
            continue

        # a value column joins the nearest axis to its left
        dim = None
        for j in range(i, -1, -1):
            if is_axis[j]:
                dim = names[j]
                break

        # nothing to the left, but a single axis in the sheet is unambiguous
        if dim is None:
            axis_positions = []
            for j in range(n_cols):
                if is_axis[j]:
                    axis_positions.append(j)
            if len(axis_positions) == 1:
                dim = names[axis_positions[0]]

        if dim is None:
            raise ValueError(
                f"In '{file_name}': column '{names[i]}' has no axis column to "
                f"its left to attach to. Mark its axis column in the 'axis' row, "
                f"or move it to the right of the axis it belongs to."
            )

        dims.append(dim)

    # collect the per-column description
    columns = []
    for i in range(n_cols):
        columns.append({
            'name': names[i],
            'is_axis': is_axis[i],
            'dim': dims[i],
        })

    return columns


# read one entry of the axis row as a yes/no mark
def is_axis_mark(entry) -> bool:
    """
    Decide whether an axis-row entry marks the column as an axis.

    Parameters
    ----------
    entry : str or None
        Cell content of the axis row for one column.

    Returns
    -------
    marked : bool
        True if the entry marks an axis column.
    """
    # an empty cell is not a mark
    if entry is None:
        return False

    # spell out the common ways of writing "not this one"
    if entry.strip().lower() in AXIS_FALSE_VALUES:
        return False

    return True


# read the numeric block into one list of values per column
def parse_data_block(
    raw: pd.DataFrame,
    start_row: int,
    end_row: int,
    n_cols: int,
    file_name: str,
    ) -> list:
    """
    Read the data block, one trimmed list of values per data column.

    Parameters
    ----------
    raw : pd.DataFrame
        Whole sheet.

    start_row : int
        First row of the block body.

    end_row : int
        One past the last row of the block body.

    n_cols : int
        Number of data columns.

    file_name : str
        Name of the source file, used in error messages.

    Returns
    -------
    data_columns : list
        One list of values per data column, trailing blanks removed.
    """
    # column A is the label column, so anything there is a mistake worth catching
    for i in range(start_row, end_row):
        if not pd.isna(raw.iloc[i, 0]):
            raise ValueError(
                f"In '{file_name}': row {i + 1} of the data block has a value in "
                f"column A. Column A holds labels only, data starts in column B."
            )

    # the columns block fixes the width, so a wider data block is a mistake too
    if raw.shape[1] > n_cols + 1:
        extra_block = raw.iloc[start_row:end_row, n_cols + 1:]
        if not extra_block.isna().all().all():
            raise ValueError(
                f"In '{file_name}': the data block is wider than the {n_cols} "
                f"column(s) declared in the columns block."
            )

    # read column by column, so columns may differ in length
    data_columns = []
    for j in range(1, n_cols + 1):
        values = []
        for i in range(start_row, end_row):
            values.append(raw.iloc[i, j])
        data_columns.append(trim_trailing_blanks(values))

    return data_columns


# drop the empty cells at the bottom of a column
def trim_trailing_blanks(values: list) -> list:
    """
    Remove trailing empty cells, so columns of different length can share a sheet.

    Parameters
    ----------
    values : list
        Cell values of one column, top to bottom.

    Returns
    -------
    trimmed : list
        The same values with trailing blanks removed.
    """
    # walk up from the bottom while the cells are empty
    last = len(values)
    while last > 0 and pd.isna(values[last - 1]):
        last -= 1

    trimmed = values[:last]

    return trimmed


# merge the header and column attributes for one column
def resolve_column_attrs(
    header: dict,
    columns_block: dict,
    column_index: int,
    column_name: str,
    file_name: str,
    ) -> dict:
    """
    Build the attrs of one column from the header and the columns block.

    Parameters
    ----------
    header : dict
        Output of parse_header_block, shared by every column.

    columns_block : dict
        Output of parse_columns_block.

    column_index : int
        Position of this column in the data block.

    column_name : str
        Name of this column, used in error messages.

    file_name : str
        Name of the source file, used in error messages.

    Returns
    -------
    attrs : dict
        Resolved attributes for this column.
    """
    context = f"file '{file_name}', column '{column_name}'"

    # collect every attribute either block mentions, keeping a stable order
    attr_labels = []
    for label in header:
        if label not in attr_labels:
            attr_labels.append(label)

    for label in columns_block:
        if label in STRUCTURAL_LABELS:
            continue
        if label not in attr_labels:
            attr_labels.append(label)

    # the shared header block first, then this column's own entry
    attrs = {}
    for label in attr_labels:
        value = None

        if label in header:
            value = set_value(
                current_value=value,
                new_value=header[label],
                attr_label=label,
                source_name='header block',
                context=context,
            )

        if label in columns_block and label not in STRUCTURAL_LABELS:
            value = set_value(
                current_value=value,
                new_value=columns_block[label][column_index],
                attr_label=label,
                source_name='columns block',
                context=context,
            )

        if value is not None:
            attrs[label] = value

    # units are needed downstream, so give them a harmless default
    if 'units' not in attrs:
        attrs['units'] = DEFAULT_UNITS

    return attrs


# resolve one attribute value against what an earlier source already set
def set_value(
    current_value,
    new_value,
    attr_label: str,
    source_name: str,
    context: str,
    ):
    """
    Combine an already-resolved attribute value with one from a later source.

    Called once per source per attribute, header block first and columns
    block second. It is the single gate through which every attribute
    passes, so that all attributes conflict in the same way. A conflict
    always raises, the fix is to edit the sheet.

    Parameters
    ----------
    current_value : any
        Value resolved so far, or None if no source has defined it yet.

    new_value : any
        Value offered by the current source, or None if this source is silent.

    attr_label : str
        Name of the attribute, e.g. 'units'. Used in the error message.

    source_name : str
        Name of the source offering new_value, e.g. 'columns block'. Used in
        the error message.

    context : str
        Where the value came from, e.g. "file 'scan.xlsx', column 'd_x'".
        Used in the error message.

    Returns
    -------
    value : any
        The value to carry forward.

    Examples
    --------
    set_value(None, 'mm', 'units', 'header block', "file 'scan.xlsx'")
    """
    # an empty cell means the source stays silent, so keep what we had
    if new_value is None:
        return current_value

    # nothing was defined before, so this source cannot contradict anything
    if current_value is None:
        return new_value

    # the columns block stringifies every cell, so compare loosely before
    # calling it a conflict, otherwise a header 800 fights a columns '800'
    if current_value == new_value:
        return new_value

    if str(current_value).strip() == str(new_value).strip():
        return new_value

    # the two sources genuinely disagree
    raise ValueError(
        f"Conflicting values for '{attr_label}' in {context}: already set to "
        f"{current_value!r}, but the {source_name} says {new_value!r}. "
        f"Edit the sheet so both agree."
    )
