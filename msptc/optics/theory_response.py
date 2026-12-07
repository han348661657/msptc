"""Conditional Gaussian optical response; radians, metres and pascals throughout.

Prescribed slopes are inputs, not inferred structural measurements. Correlation
is a joint marginal Gaussian assumption, not a spatial-field representation.
"""
import math
import numpy as np
from scipy.special import erf
from scipy.optimize import brentq

BETA = .8544512226517987 / 1.2041183163746156
Q_SEA = .5 * 1.2041183163746156 * 10**2
OTHER_VARIANCE = .0028**2 + .001**2 + .001**2
_nodes, _weights = np.polynomial.legendre.leggauss(160)
XI, WEIGHTS = (_nodes + 1) / 2, _weights / 2

def mirror_sigma(static, wind, correlation=0.):
    if static < 0 or np.any(np.asarray(wind)<0) or not -1<=correlation<=1:
        raise ValueError('Nonnegative slopes and correlation in [-1,1] required')
    return np.sqrt(np.maximum(0,static**2+np.asarray(wind)**2+2*correlation*static*np.asarray(wind)))

def ray_sigma(static, wind, correlation=0., other_variance=OTHER_VARIANCE):
    if other_variance < 0:raise ValueError('Negative variance')
    return np.sqrt(other_variance+4*mirror_sigma(static,wind,correlation)**2)

def intercept(sigma, aperture=8.6, diameter=.08, rim_deg=80.):
    if aperture<=0 or diameter<=0 or not 0<rim_deg<180 or np.any(np.asarray(sigma)<0):
        raise ValueError('Invalid geometry or sigma')
    t=math.tan(math.radians(rim_deg)/2)
    f=aperture/(4*t)
    acceptance=(diameter/2)/(f*(1+(t*XI)**2))
    sig=np.asarray(sigma)[...,None]
    with np.errstate(divide='ignore'):
        return np.sum(WEIGHTS*erf(acceptance/(math.sqrt(2)*sig)),axis=-1)

def dimensionless(kappa,u,rim_deg=80.):
    t=math.tan(math.radians(rim_deg)/2)
    return np.sum(WEIGHTS*erf(kappa/((1+(t*XI)**2)*np.sqrt(1+np.asarray(u)[...,None]**2))),axis=-1)

def response(wind_sea, correlation=0., static=.0025, aperture=8.6,
             diameter=.08, beta=BETA, other_variance=OTHER_VARIANCE, rim_deg=80.):
    if not 0<beta<=1:raise ValueError('Density ratio must be in (0,1]')
    low=intercept(ray_sigma(static,wind_sea,correlation,other_variance),aperture,diameter,rim_deg)
    high=intercept(ray_sigma(static,beta*np.asarray(wind_sea),correlation,other_variance),aperture,diameter,rim_deg)
    return low,high,high-low

def gaussian_gain_bound(beta):
    """Only for centered Gaussian covariance model with r >= 0; not bias."""
    if not 0<beta<=1:raise ValueError('Density ratio must be in (0,1]')
    if beta==1:return 0.
    t=math.sqrt(math.log(1/beta)/(1-beta**2))
    return math.erf(t)-math.erf(beta*t)

def inverse_limit(target,aperture=8.6,diameter=.08,static=.0025,
                  other_variance=OTHER_VARIANCE,rim_deg=80.,pressure=Q_SEA):
    """r=0 only. Return explicit infeasibility instead of an invented slope."""
    if not 0<target<1 or pressure<=0:raise ValueError('Invalid target or pressure')
    base=float(ray_sigma(static,0.,other_variance=other_variance))
    g0=float(intercept(base,aperture,diameter,rim_deg))
    if target>g0:return {'feasible':False,'static_gamma':g0,'local_slope_rad':None,'compliance_rad_pa':None}
    sig=base if target==g0 else brentq(lambda s:float(intercept(s,aperture,diameter,rim_deg))-target,base,10.,xtol=1e-14)
    limit=.5*math.sqrt(max(0,sig**2-base**2))
    return {'feasible':True,'static_gamma':g0,'local_slope_rad':limit,'compliance_rad_pa':limit/pressure}
