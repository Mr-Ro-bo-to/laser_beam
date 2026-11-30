"""
Load Ocean Optics spectra as DataArrays:
    load_ocean_optics_spectrum      SpectraSuite .ProcSpec (zip holding ps_0.xml)
    ocean_optics_spectrum_to_xlsx   .ProcSpec -> .xlsx, for inspection

Author: Claude
Date: 04.11.2026
Modified: Claude, 04.11.2026 (added ocean_optics_spectrum_to_xlsx, moved from local script into laser_beam)
"""

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ['load_ocean_optics_spectrum', 'ocean_optics_spectrum_to_xlsx']


# XML paths inside ps_0.xml
SOURCE = 'sourceSpectra/com.oceanoptics.omnidriver.spectra.OmniSpectrum'
CERTIFICATES = 'certificates/com.oceanoptics.spectrasuite.processors.ProcessedSpectrumCertificate'
DARK_PROCESSOR = 'com.oceanoptics.spectrasuite.processors.coreprocessors.MinusDarkCoreProcessor'


# load one spectrum of a SpectraSuite .ProcSpec file
def load_ocean_optics_spectrum(
    file,
    data: str = 'processed',
    title: str = None,
    label: str = None,
) -> xr.DataArray:
    """
    Load a spectrum of an Ocean Optics SpectraSuite file (.ProcSpec).

    Author: Claude
    Date: 04.11.2026
    Modified: Claude, 04.11.2026 (moved from local script into laser_beam)

    Parameters
    ----------
    file : str or Path
        Path to the .ProcSpec file.

    data : str, default='processed'
        Which spectrum to load:
        'processed'  raw - dark, as displayed in SpectraSuite.
                     Falls back to raw if the file has no dark subtraction.
        'raw'        detector counts as acquired (averaged over scans_to_average),
                     use it to check saturation against max_intensity.
        'dark'       background spectrum.

    title : str, default=None
        Title of the measurement (attrs['title'], used as plot title).
        None uses the file name without extension.

    label : str, default=None
        Name of this trace, used for the legend.
        None uses the file name without extension.

    Returns
    -------
    da : xr.DataArray
        1D along dim 'wavelength' in nm, values in 'a.u.'.
        Acquisition settings and spectrometer info are in attrs, values as
        stored in the file, e.g. integration_time in µs (OmniDriver convention).

    Examples
    --------
    da = load_ocean_optics_spectrum('2026_10_23_PLST7 MP 450-40mJ compressed.ProcSpec')

    raw = load_ocean_optics_spectrum(
        file='measurement.ProcSpec',
        data='raw',
    )
    """
    file = Path(file)

    # read the xml, find the source spectrum and the dark subtraction step
    root = _read_xml(file)
    source = root.find(SOURCE)
    dark_certificate = _find_dark_certificate(root)
    dark_subtracted = dark_certificate is not None

    # pick the spectrum
    if data == 'raw':
        values = _doubles(source.find('pixelValues'))
    elif data == 'processed':
        if dark_subtracted:
            values = _doubles(dark_certificate.find('processedPixels'))
        else:
            values = _doubles(source.find('pixelValues'))
    elif data == 'dark':
        if not dark_subtracted:
            raise ValueError(f"{file.name} has no dark spectrum.")
        values = _doubles(dark_certificate.find('darkSpectrum/pixelValues'))
    else:
        raise ValueError(f"data must be 'processed', 'raw' or 'dark', got '{data}'")

    wavelength = _doubles(source.find('channelWavelengths'))

    # title and label default to the file name
    if title is None:
        title = file.stem
    if label is None:
        label = file.stem

    # spectrometer as model and serial number, e.g. 'HR4000 HR4D2250'
    model = source.findtext('spectrometerFirmwareVersion').split()[0]
    serial_number = source.findtext('spectrometerSerialNumber')
    spectrometer = f'{model} {serial_number}'

    # acquisition time, stored as ms since 1970
    milliseconds = int(source.findtext('acquisitionTime/milliTime'))
    acquisition_time = str(pd.to_datetime(milliseconds, unit='ms'))

    # build the DataArray
    wavelength_attrs = {'long_name': 'Wavelength', 'units': 'nm'}

    da = xr.DataArray(
        values,
        dims=['wavelength'],
        coords={'wavelength': ('wavelength', wavelength, wavelength_attrs)},
        name='spectrum',
        attrs={
            'units': 'a.u.',
            'long_name': 'Intensity',
            'label': label,
            'title': title,
            'data': data,
            'integration_time': int(source.findtext('integrationTime')),
            'scans_to_average': int(source.findtext('scansToAverage')),
            'boxcar_width': int(source.findtext('boxcarWidth')),
            'dark_subtracted': dark_subtracted,
            'saturated': source.findtext('saturated') == 'true',
            'max_intensity': float(source.findtext('spectrometerMaximumIntensity')),
            'spectrometer': spectrometer,
            'acquisition_time': acquisition_time,
            'user': source.findtext('userName'),
            'source': str(file),
        },
    )

    return da


# write all spectra and meta data of a .ProcSpec file to .xlsx for inspection
def ocean_optics_spectrum_to_xlsx(file_in, file_out) -> None:
    """
    Write the spectra and meta data of a .ProcSpec file to an .xlsx file.

    Author: Claude
    Date: 04.11.2026
    Modified: Claude, 04.11.2026 (moved from procspec_to_xlsx.py, renamed from procspec_to_xlsx,
              moved from local script into laser_beam)

    Parameters
    ----------
    file_in : str or Path
        Path to the .ProcSpec file.

    file_out : str or Path
        Path to the .xlsx file, with the sheets
        'data'  wavelength, raw, dark and processed (raw - dark) counts
        'meta'  all settings of the source spectrum, as stored in the file,
                plus the calibration coefficients

    Examples
    --------
    ocean_optics_spectrum_to_xlsx('spectrum.ProcSpec', 'spectrum.xlsx')
    """
    root = _read_xml(file_in)

    # source spectrum: wavelengths, raw counts and settings
    # dark certificate: dark spectrum and dark-subtracted counts
    source = root.find(SOURCE)
    dark_certificate = _find_dark_certificate(root)

    # spectra, one column each
    data = pd.DataFrame({
        'wavelength [nm]': _doubles(source.find('channelWavelengths')),
        'raw [counts]': _doubles(source.find('pixelValues')),
    })
    if dark_certificate is not None:
        data['dark [counts]'] = _doubles(dark_certificate.find('darkSpectrum/pixelValues'))
        data['processed (raw - dark) [counts]'] = _doubles(dark_certificate.find('processedPixels'))

    # every simple field of the source spectrum: no children and some text
    meta = {}
    for element in source:
        has_children = len(element) > 0
        has_text = element.text is not None and element.text.strip() != ''
        if has_text and not has_children:
            meta[element.tag] = element.text

    # acquisition time as date, settings of the dark spectrum
    milliseconds = int(source.findtext('acquisitionTime/milliTime'))
    meta['acquisitionTime'] = pd.to_datetime(milliseconds, unit='ms')
    if dark_certificate is not None:
        meta['dark integrationTime'] = dark_certificate.findtext('darkSpectrum/integrationTime')
        meta['dark scansToAverage'] = dark_certificate.findtext('darkSpectrum/scansToAverage')

    # calibration coefficients, without the 'has...' flags
    for coefficient in source.find('channelCoefficients'):
        if not coefficient.tag.startswith('has') and len(coefficient) == 0:
            meta[coefficient.tag] = coefficient.text

    meta = pd.DataFrame(meta.items(), columns=['key', 'value'])

    # write both sheets
    with pd.ExcelWriter(file_out) as writer:
        data.to_excel(writer, sheet_name='data', index=False)
        meta.to_excel(writer, sheet_name='meta', index=False)


# --- internal helpers ---

# read ps_0.xml out of a .ProcSpec zip
def _read_xml(file) -> ET.Element:
    """
    Read ps_0.xml of a .ProcSpec file (zip) into an XML tree.

    Author: Claude
    Date: 04.11.2026

    Parameters
    ----------
    file : str or Path
        Path to the .ProcSpec file.

    Returns
    -------
    root : xml.etree.ElementTree.Element
    """
    with zipfile.ZipFile(file) as z:
        content = z.read('ps_0.xml')

    # written by Java without encoding declaration, contains a latin-1 per-mill sign
    root = ET.fromstring(content.decode('latin-1'))

    return root


# find the certificate of the dark subtraction step
def _find_dark_certificate(root: ET.Element):
    """
    Find the processing certificate that holds the dark and the dark-subtracted spectrum.

    Author: Claude
    Date: 04.11.2026

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        Root of ps_0.xml.

    Returns
    -------
    certificate : Element or None
        None if the spectrum was saved without dark subtraction.
    """
    for certificate in root.findall(CERTIFICATES):
        if certificate.findtext('clazz') == DARK_PROCESSOR:
            return certificate

    return None


# read the <double> children of an XML node into an array
def _doubles(node: ET.Element) -> np.ndarray:
    """
    Read the <double> children of an XML node into an array.

    Author: Claude
    Date: 04.11.2026

    Parameters
    ----------
    node : xml.etree.ElementTree.Element
        Node like <pixelValues>, holding one <double> per pixel.

    Returns
    -------
    values : np.ndarray
    """
    values = np.array([float(d.text) for d in node.findall('double')])

    # nodes repeated in the XML only point to the first one: <x reference="..."/>
    if values.size == 0:
        raise ValueError(f"<{node.tag}> holds no values (reference: {node.get('reference')}).")

    return values
