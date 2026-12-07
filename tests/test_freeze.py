import pytest
from msptc.freeze import freeze_guard_temp_C, freeze_parasitic_W
from msptc.receiver import make_ptr70_geom
from msptc.htf import SolarSalt, TherminolVP1, LowMeltSalt

GEOM = make_ptr70_geom()
L = 600.0


def test_guard_temp():
    assert freeze_guard_temp_C(SolarSalt()) == pytest.approx(250.0)
    assert freeze_guard_temp_C(TherminolVP1()) == pytest.approx(24.0)


def test_no_penalty_when_not_idle():
    assert freeze_parasitic_W(SolarSalt(), GEOM, -10.0, 3.0, L, idle=False) == 0.0


def test_no_penalty_when_warm():
    assert freeze_parasitic_W(SolarSalt(), GEOM, 300.0, 3.0, L, idle=True) == 0.0
    assert freeze_parasitic_W(TherminolVP1(), GEOM, 30.0, 3.0, L, idle=True) == 0.0


def test_salt_penalty_much_larger_than_oil():
    salt = freeze_parasitic_W(SolarSalt(), GEOM, -10.0, 3.0, L, idle=True)
    oil = freeze_parasitic_W(TherminolVP1(), GEOM, -10.0, 3.0, L, idle=True)
    assert salt > 0
    assert salt > oil


def test_colder_ambient_increases_penalty():
    warm = freeze_parasitic_W(SolarSalt(), GEOM, 20.0, 3.0, L, idle=True, sky_model="swinbank")
    cold = freeze_parasitic_W(SolarSalt(), GEOM, -20.0, 3.0, L, idle=True, sky_model="swinbank")
    assert cold > warm


def test_lowmelt_penalty_shrinks_with_freeze_point():
    """冰点下移 → 维持温度下移 → 寄生功率单调下降(§5.2 阈值扫描的机理)。"""
    p238 = freeze_parasitic_W(LowMeltSalt(238.0), GEOM, -10.0, 3.0, L, idle=True)
    p121 = freeze_parasitic_W(LowMeltSalt(120.8), GEOM, -10.0, 3.0, L, idle=True)
    p90 = freeze_parasitic_W(LowMeltSalt(90.0), GEOM, -10.0, 3.0, L, idle=True)
    assert p238 > p121 > p90 > 0


def test_freeze_point_guard_degeneracy():
    """寄生功率只依赖 冰点+guard 之和(维持温度): 手稿 §5.2 的
    T_f*(guard) = T_maint* - guard 平移关系依赖此不变量。"""
    a = freeze_parasitic_W(LowMeltSalt(120.0), GEOM, -10.0, 3.0, L, idle=True,
                           guard_margin_C=18.0)
    b = freeze_parasitic_W(LowMeltSalt(126.0), GEOM, -10.0, 3.0, L, idle=True,
                           guard_margin_C=12.0)
    assert a == pytest.approx(b, rel=1e-9)   # 120+18 == 126+12 == 138°C 维持温度
