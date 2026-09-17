import math
import numpy as np
import pytest
from msptc.optics.theory_response import *

def test_boundaries_and_sign():
    assert response(0)[2]==0
    assert response(.003,beta=1)[2]==0
    assert gaussian_gain_bound(1)==0
    s=.0018623960657382836;critical=-s*(1+BETA)/.005
    assert abs(response(s,critical)[2])<1e-14
    assert response(s,-1)[2]<0
    assert mirror_sigma(.0025,.0025,-1)==0
    assert mirror_sigma(.0025,.0025,1)==.005
    for r in np.linspace(-1,1,21):
        sw=np.linspace(.00001,.025,51)
        delta=response(sw,r)[2]
        assert np.all(delta*(sw*(1+BETA)+2*r*.0025)>=-1e-14)
        if r>=0:assert np.all((delta>=-1e-14)&(delta<=gaussian_gain_bound(BETA)))

def test_inverse_and_dimensions():
    inv=inverse_limit(.95)
    assert inv['local_slope_rad']==pytest.approx(.0010876091664561578,abs=1e-12)
    assert response(inv['local_slope_rad'])[0]==pytest.approx(.95,abs=1e-12)
    assert inverse_limit(.999)['feasible'] is False
    assert inverse_limit(float(intercept(ray_sigma(.0025,0))))['local_slope_rad']==0
    assert inverse_limit(.95,pressure=BETA*Q_SEA)['compliance_rad_pa']/inv['compliance_rad_pa']==pytest.approx(1/BETA)
    f=8.6/(4*math.tan(math.radians(40)));base=float(ray_sigma(.0025,0))
    for sw in [0,.001,.009]:
        assert dimensionless(.04/(math.sqrt(2)*f*base),2*sw/base)==pytest.approx(response(sw)[0],abs=1e-13)

def test_legacy_integral_equivalence():
    from msptc.optics.intercept import intercept_factor
    for w in [5.77,7.5,8.6]:
        f=w/(4*math.tan(math.radians(40)))
        for d in [.07,.08,.09]:
            for sg in [.002,.0025,.003]:
                for sw in [0,.001,.008]:
                    sigma=float(ray_sigma(sg,sw))
                    assert abs(intercept_factor(w,f,d,sigma)-intercept(sigma,w,d))<1e-6

def test_adapter_override_and_default(monkeypatch):
    from unittest.mock import MagicMock
    from msptc.optics.soltrace import SolTraceAdapter
    api=MagicMock()
    adapter=SolTraceAdapter({'aperture_m':8.6,'focal_m':2.56},{'d_abs_out_m':.08})
    monkeypatch.setattr(adapter,'_load_pysoltrace',lambda:api)
    eb={'sigma_sun_mrad':2.8,'sigma_slope_grav_mrad':2.5,'sigma_spec_mrad':1.,'sigma_track_mrad':1.}
    adapter.build_intercept_model(eb,slope_wind_mrad=3)
    assert api.PySolTrace.return_value.add_optic.return_value.front.slope_error==math.hypot(2.5,3)
    adapter.build_intercept_model(eb,slope_wind_mrad=3,total_mirror_slope_mrad=.5)
    assert api.PySolTrace.return_value.add_optic.return_value.front.slope_error==.5
