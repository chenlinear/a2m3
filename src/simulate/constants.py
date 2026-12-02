import astropy.units as u
import astropy.constants as const

ELECTRON_MASS_EV = (const.m_e * const.c**2).to(u.eV).value
THOMSON_CROSS_SECTION = const.sigma_T.to(u.cm**2).value