"""Optical material properties for laser_beam.

Sellmeier equations for the principal refractive indices, the nonlinear index
n2, and the dispersion quantities derived from them (group index, group
velocity, group velocity dispersion).

Everything here is plain numpy on SI units, no xarray and no pint. Wavelengths
are in 'm' on input and output. This is the data layer the physics engine sits
on, unit handling belongs in the xarray wrappers above it.
"""

import numpy as np

from laser_beam.constants import c0

__all__ = [
    'MATERIALS', 'list_materials',
    'refractive_index', 'refractive_index_principal', 'nonlinear_index',
    'group_index', 'group_velocity', 'gvd',
]


# --- Sellmeier equations ---
# each takes wavelength in 'um' and returns the three principal indices

# vacuum
def _sell_vacuum(lm):
    n = np.ones_like(lm)
    return n, n.copy(), n.copy()


# air
def _sell_air(lm):
    n = 1 + 0.05792105 / (238.0185 - lm ** 2) + 0.00167917 / (57.362 - lm ** 2)
    return n, n.copy(), n.copy()


# fused silica (Malitson)
def _sell_fused_silica(lm):
    l2 = lm ** 2
    n = np.sqrt(1
                + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
                + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
                + 0.8974794 * l2 / (l2 - 9.896161 ** 2))
    return n, n.copy(), n.copy()


# YAG
def _sell_yag(lm):
    l2 = lm ** 2
    n = np.sqrt(1 + 2.282 * l2 / (l2 - 0.01185) + 3.27644 * l2 / (l2 - 282.734))
    return n, n.copy(), n.copy()


# KNbO3
def _sell_knbo3(lm):
    l2 = lm ** 2
    nx = np.sqrt(4.4208 + 0.10044 / (l2 - 0.054084) - 0.019592 * l2)
    ny = np.sqrt(4.8355 + 0.12839 / (l2 - 0.056342) - 0.025379 * l2)
    nz = np.sqrt(4.9873 + 0.15149 / (l2 - 0.064143) - 0.028775 * l2)
    return nx, ny, nz


# BBO
def _sell_bbo(lm):
    l2 = lm ** 2
    no = np.sqrt(2.7359 + 0.01878 / (l2 - 0.01822) - 0.01354 * l2)
    ne = np.sqrt(2.3753 + 0.01224 / (l2 - 0.01667) - 0.01516 * l2)
    return no, no.copy(), ne


# LBO
def _sell_lbo(lm):
    l2 = lm ** 2
    nx = np.sqrt(2.4542 + 0.0113 / (l2 - 0.0114) - 0.0139 * l2)
    ny = np.sqrt(2.539 + 0.0128 / (l2 - 0.0119) - 0.0185 * l2)
    nz = np.sqrt(2.5865 + 0.0131 / (l2 - 0.0122) - 0.0186 * l2)
    return nx, ny, nz


# BiBO
def _sell_bibo(lm):
    l2 = lm ** 2
    nx = np.sqrt(3.07317 + 0.03292 / (l2 - 0.03011) - 0.01257 * l2)
    ny = np.sqrt(3.16383 + 0.04007 / (l2 - 0.02545) - 0.01535 * l2)
    nz = np.sqrt(3.64825 + 0.05458 / (l2 - 0.02952) - 0.02019 * l2)
    return nx, ny, nz


# LiNbO3
def _sell_linbo3(lm):
    l2 = lm ** 2
    no = np.sqrt(4.9048 + 0.11768 / (l2 - 0.04750) - 2.7169e-2 * l2)
    ne = np.sqrt(4.582 + 0.099169 / (l2 - 0.04443) - 2.1950e-2 * l2)
    return no, no.copy(), ne


# MgO:LiNbO3
def _sell_mgo_linbo3(lm):
    l2 = lm ** 2
    no = np.sqrt(5.653 + 0.1185 / (l2 - 0.2091)
                 + 89.61 / (l2 - 10.85 ** 2) - 1.97e-2 * l2)
    ne = np.sqrt(5.756 + 0.0983 / (l2 - 0.2020)
                 + 189.32 / (l2 - 12.52 ** 2) - 1.32e-2 * l2)
    return no, no.copy(), ne


# DKDP
def _sell_dkdp(lm):
    l2 = lm ** 2
    no = np.sqrt(2.240921 + 0.009676393 / (l2 - 0.015620153)
                 + 2.2469564 * l2 / (l2 - 126.920659))
    ne = np.sqrt(2.126019 + 0.008578409 / (l2 - 0.011991324)
                 + 0.7844043 * l2 / (l2 - 123.403407))
    return no, no.copy(), ne


# --- material registry ---
# 'n2' in 'm^2/W', None where no value is tabulated
# 'range' is the validity window of the Sellmeier fit in 'm'
MATERIALS = {
    'vacuum':      {'sellmeier': _sell_vacuum,      'n2': 0.0,     'isotropic': True,
                    'range': (0.0, np.inf)},
    'air':         {'sellmeier': _sell_air,         'n2': 3.6e-23, 'isotropic': True,
                    'range': (0.23e-6, 1.69e-6)},
    'fused_silica': {'sellmeier': _sell_fused_silica, 'n2': 3e-20, 'isotropic': True,
                     'range': (0.21e-6, 6.7e-6)},
    'yag':         {'sellmeier': _sell_yag,         'n2': 6.5e-20, 'isotropic': True,
                    'range': (0.4e-6, 5.0e-6)},
    'knbo3':       {'sellmeier': _sell_knbo3,       'n2': None,    'isotropic': False,
                    'range': (0.4e-6, 4.0e-6)},
    'bbo':         {'sellmeier': _sell_bbo,         'n2': None,    'isotropic': False,
                    'range': (0.19e-6, 3.0e-6)},
    'lbo':         {'sellmeier': _sell_lbo,         'n2': None,    'isotropic': False,
                    'range': (0.16e-6, 2.6e-6)},
    'bibo':        {'sellmeier': _sell_bibo,        'n2': None,    'isotropic': False,
                    'range': (0.28e-6, 2.5e-6)},
    'linbo3':      {'sellmeier': _sell_linbo3,      'n2': None,    'isotropic': False,
                    'range': (0.4e-6, 5.0e-6)},
    'mgo_linbo3':  {'sellmeier': _sell_mgo_linbo3,  'n2': None,    'isotropic': False,
                    'range': (0.4e-6, 5.0e-6)},
    'dkdp':        {'sellmeier': _sell_dkdp,        'n2': None,    'isotropic': False,
                    'range': (0.2e-6, 1.6e-6)},
}


# list the available materials
def list_materials() -> list:
    """
    Names of the materials in the registry.

    Returns
    -------
    output : list of str
        Sorted material names accepted by the other functions in this module.

    Examples
    --------
    list_materials()
    """
    output = sorted(MATERIALS)
    return output


# look up a material, with a helpful error
def _get_material(material: str) -> dict:
    """Resolve a material name to its registry entry."""
    if material not in MATERIALS:
        raise KeyError(
            f"Unknown material '{material}'. "
            f"Available: {', '.join(list_materials())}"
        )
    return MATERIALS[material]


# principal indices of the index ellipsoid
def refractive_index_principal(wavelength, material: str, check_range: bool = True) -> tuple:
    """
    Principal refractive indices of a material from its Sellmeier equation.

    Parameters
    ----------
    wavelength : float or np.ndarray
        Wavelength in 'm'.

    material : str
        Material name, see list_materials().

    check_range : bool, default=True
        Warn when the wavelength falls outside the validity window of the fit.

    Returns
    -------
    output : tuple of np.ndarray
        The three principal indices (nx, ny, nz). For an isotropic material all
        three are equal, for a uniaxial one nx = ny = n_o and nz = n_e.

    Examples
    --------
    refractive_index_principal(wavelength=830e-9, material='fused_silica')

    nx, ny, nz = refractive_index_principal(
        wavelength=np.linspace(600e-9, 1200e-9, 128),
        material='bbo',
    )
    """
    entry = _get_material(material)
    wl = np.asarray(wavelength, dtype=float)

    # warn outside the validity window of the Sellmeier fit
    if check_range:
        lo, hi = entry['range']
        if np.any(wl < lo) or np.any(wl > hi):
            import warnings
            warnings.warn(
                f"Wavelength outside the Sellmeier validity range of "
                f"'{material}' ({lo * 1e9:.0f}-{hi * 1e9:.0f} nm), "
                f"the index is extrapolated.",
                RuntimeWarning,
            )

    # evaluate in microns
    output = entry['sellmeier'](wl * 1e6)
    return output


# refractive index along one principal axis
def refractive_index(wavelength, material: str, axis: str = 'x',
                     check_range: bool = True) -> np.ndarray:
    """
    Refractive index of a material along one principal axis.

    For an isotropic material the axis is irrelevant and all choices agree.

    Parameters
    ----------
    wavelength : float or np.ndarray
        Wavelength in 'm'.

    material : str
        Material name, see list_materials().

    axis : str, default='x'
        Principal axis, one of 'x', 'y', 'z'. For a uniaxial crystal 'x' and
        'y' give the ordinary index and 'z' the extraordinary one.

    check_range : bool, default=True
        Warn when the wavelength falls outside the validity window of the fit.

    Returns
    -------
    output : np.ndarray
        Refractive index, the shape of wavelength.

    Examples
    --------
    refractive_index(wavelength=830e-9, material='fused_silica')

    output = refractive_index(
        wavelength=np.linspace(600e-9, 1200e-9, 128),
        material='bbo',
        axis='z',
    )
    """
    if axis not in ('x', 'y', 'z'):
        raise ValueError(f"Invalid axis '{axis}', options=['x', 'y', 'z']")

    nx, ny, nz = refractive_index_principal(wavelength, material, check_range)

    output = {'x': nx, 'y': ny, 'z': nz}[axis]
    return output


# nonlinear index
def nonlinear_index(material: str) -> float:
    """
    Nonlinear refractive index n2 of a material.

    Parameters
    ----------
    material : str
        Material name, see list_materials().

    Returns
    -------
    output : float
        Nonlinear index in 'm^2/W'.

    Examples
    --------
    nonlinear_index(material='fused_silica')

    output = nonlinear_index(
        material='yag',
    )
    """
    entry = _get_material(material)

    # not every material in the registry has a tabulated n2
    if entry['n2'] is None:
        raise KeyError(
            f"No n2 tabulated for '{material}'. Pass it explicitly, or add it "
            f"to MATERIALS."
        )

    output = entry['n2']
    return output


# group index from the first derivative of the Sellmeier equation
def group_index(wavelength, material: str, axis: str = 'x') -> np.ndarray:
    """
    Group index n_g = n - lambda * dn/dlambda.

    The derivative is a central difference on the Sellmeier equation, taken with
    a relative step of 1e-4, which is well inside the smooth region of the fit.

    Parameters
    ----------
    wavelength : float or np.ndarray
        Wavelength in 'm'.

    material : str
        Material name, see list_materials().

    axis : str, default='x'
        Principal axis, one of 'x', 'y', 'z'.

    Returns
    -------
    output : np.ndarray
        Group index, dimensionless.

    Examples
    --------
    group_index(wavelength=830e-9, material='fused_silica')

    output = group_index(
        wavelength=1030e-9,
        material='yag',
        axis='x',
    )
    """
    wl = np.asarray(wavelength, dtype=float)
    h = wl * 1e-4

    # central difference for dn/dlambda
    n = refractive_index(wl, material, axis)
    n_p = refractive_index(wl + h, material, axis, check_range=False)
    n_m = refractive_index(wl - h, material, axis, check_range=False)
    dn_dl = (n_p - n_m) / (2 * h)

    output = n - wl * dn_dl
    return output


# group velocity
def group_velocity(wavelength, material: str, axis: str = 'x') -> np.ndarray:
    """
    Group velocity v_g = c0 / n_g.

    Parameters
    ----------
    wavelength : float or np.ndarray
        Wavelength in 'm'.

    material : str
        Material name, see list_materials().

    axis : str, default='x'
        Principal axis, one of 'x', 'y', 'z'.

    Returns
    -------
    output : np.ndarray
        Group velocity in 'm/s'.

    Examples
    --------
    group_velocity(wavelength=830e-9, material='fused_silica')

    output = group_velocity(
        wavelength=1030e-9,
        material='yag',
    )
    """
    output = c0 / group_index(wavelength, material, axis)
    return output


# group velocity dispersion from the second derivative of the Sellmeier equation
def gvd(wavelength, material: str, axis: str = 'x') -> np.ndarray:
    """
    Group velocity dispersion beta_2 = lambda^3 / (2 pi c0^2) * d2n/dlambda2.

    The second derivative is a central difference with a relative step of 1e-3,
    large enough to keep the cancellation error small and small enough that the
    truncation error stays negligible.

    Parameters
    ----------
    wavelength : float or np.ndarray
        Wavelength in 'm'.

    material : str
        Material name, see list_materials().

    axis : str, default='x'
        Principal axis, one of 'x', 'y', 'z'.

    Returns
    -------
    output : np.ndarray
        Group velocity dispersion in 's^2/m'. Divide by 1e-27 to read it in the
        usual 'fs^2/mm'.

    Examples
    --------
    gvd(wavelength=800e-9, material='fused_silica')

    output = gvd(
        wavelength=1030e-9,
        material='yag',
    ) / 1e-27
    """
    wl = np.asarray(wavelength, dtype=float)
    h = wl * 1e-3

    # central difference for d2n/dlambda2
    n = refractive_index(wl, material, axis)
    n_p = refractive_index(wl + h, material, axis, check_range=False)
    n_m = refractive_index(wl - h, material, axis, check_range=False)
    d2n_dl2 = (n_p - 2 * n + n_m) / h ** 2

    output = wl ** 3 / (2 * np.pi * c0 ** 2) * d2n_dl2
    return output