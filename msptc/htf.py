"""Solar Salt (60% NaNO3 / 40% KNO3) 物性关联式。

来源: Zavoico (2001) SAND2001-2100; Bauer et al. T 单位 °C, 有效区间约 260-600°C。
"""
import math
import warnings

_T_MIN_C, _T_MAX_C = 238.0, 600.0


class SolarSalt:
    freeze_point_C = 238.0
    T_min_C = _T_MIN_C
    T_max_C = _T_MAX_C

    def _check(self, T_C):
        if T_C < self.T_min_C or T_C > self.T_max_C:
            warnings.warn(f"Solar Salt 温度 {T_C}°C 超出有效区间 [{self.T_min_C}, {self.T_max_C}]",
                          UserWarning, stacklevel=3)

    # Private no-check helpers (used internally to avoid duplicate warnings)
    def _rho(self, T_C):
        return 2090.0 - 0.636 * T_C

    def _cp(self, T_C):
        return 1443.0 + 0.172 * T_C

    def _mu(self, T_C):
        return (22.714 - 0.120 * T_C + 2.281e-4 * T_C**2 - 1.474e-7 * T_C**3) * 1e-3

    def _k(self, T_C):
        return 0.443 + 1.9e-4 * T_C

    def rho(self, T_C):   # kg/m^3
        self._check(T_C)
        return self._rho(T_C)

    def cp(self, T_C):    # J/(kg·K)
        self._check(T_C)
        return self._cp(T_C)

    def mu(self, T_C):    # Pa·s
        self._check(T_C)
        return self._mu(T_C)

    def k(self, T_C):     # W/(m·K)
        self._check(T_C)
        return self._k(T_C)

    def prandtl(self, T_C):
        self._check(T_C)
        return self._cp(T_C) * self._mu(T_C) / self._k(T_C)


class TherminolVP1:
    """Therminol VP1 (联苯/二苯醚共晶) 物性关联式。

    来源: Therminol VP-1 数据表(Eastman/Solutia)，cp/μ/k 由 scripts/fit_htf_props.py
    重拟合；中温区(172-222°C)以 Forristall(2003) NREL/TP-550-34169 Table 3.1 核验。
    ρ 沿用 Wagner & Gilman(2011) 关联式(误差<1%)。
    T 单位 °C，有效区间 12–400°C（>400°C 热裂解）。精度: cp±2%, μ±10%, k±2%。
    """
    freeze_point_C = 12.0
    T_min_C = 12.0
    T_max_C = 400.0

    def _check(self, T_C):
        if T_C < self.T_min_C or T_C > self.T_max_C:
            warnings.warn(f"Therminol VP1 温度 {T_C}°C 超出有效区间 "
                          f"[{self.T_min_C}, {self.T_max_C}]", UserWarning, stacklevel=3)

    def _rho(self, T_C):
        return 1083.25 - 0.90797 * T_C + 0.00078116 * T_C**2 - 2.367e-6 * T_C**3

    def _cp(self, T_C):
        # 3 次多项式拟合 Therminol VP-1 数据表 + Forristall Table 3.1（见 scripts/fit_htf_props.py）
        return (1477.7123064186394 + 3.8130037478420693 * T_C
                - 6.065114791997186e-3 * T_C**2 + 6.172294888589026e-6 * T_C**3)

    def _mu(self, T_C):
        # VFT 形式重拟合 Therminol VP-1 数据表（见 scripts/fit_htf_props.py）
        return 1e-3 * math.exp(4470.806231306911 / (T_C + 550.6530910139268)
                               - 6.888282290983753)

    def _k(self, T_C):
        # 2 次多项式拟合 Therminol VP-1 数据表 + Forristall Table 3.1（见 scripts/fit_htf_props.py）
        return 0.1426505333408285 - 1.4289156840445062e-4 * T_C - 1.3265126525680074e-8 * T_C**2

    def rho(self, T_C):   # kg/m^3
        self._check(T_C); return self._rho(T_C)

    def cp(self, T_C):    # J/(kg·K)
        self._check(T_C); return self._cp(T_C)

    def mu(self, T_C):    # Pa·s
        self._check(T_C); return self._mu(T_C)

    def k(self, T_C):     # W/(m·K)
        self._check(T_C); return self._k(T_C)

    def prandtl(self, T_C):
        self._check(T_C); return self._cp(T_C) * self._mu(T_C) / self._k(T_C)


class LowMeltSalt(SolarSalt):
    """低熔点多元硝酸盐情景（物性代理，冰点可注入）。

    默认冰点 121.0°C = Wang2025a (Solar Energy 286:113151) 三元
    NaNO3-KNO3-LiNO3 共晶盐（熔点 120.8°C，分解上限 565°C）。其余候选冰点见
    literature/refs/：Wang2025a 四元含 Ca ~110°C；Bonk2022 四元 Ca,Li,Na,K//NO3
    ~100°C（ΔT=360°C）。

    诚实声明（与手稿局限段同口径）：ρ/cp/μ/k 沿用 Solar Salt 关联式作同族
    近似——本情景只把**冰点**当自变量（防冻维持温度 = 冰点 + guard，见
    freeze.py），不声称复现某支具体盐的全套物性；低于 Solar Salt 关联式
    下限 238°C 的物性取值属外推。T_max_C=565（三元盐分解限），运行 T_hot
    保持 540°C 与 Solar Salt 基线一致（全一致对比，只隔离冰点效应）。
    """

    def __init__(self, freeze_point_C: float = 121.0):
        self.freeze_point_C = float(freeze_point_C)
        self.T_min_C = float(freeze_point_C)   # 物性检查下限随冰点下移(外推已声明)
        self.T_max_C = 565.0                   # Wang2025a 三元盐分解上限


class HitecXL:
    """Hitec XL (48% Ca(NO3)2 / 7% NaNO3 / 45% KNO3) 三元硝酸盐物性关联式。

    来源: NREL SAM/ssc (`tcs/htf_props.cpp` `Hitec_XL`)，源自 Coastal Chemical / NREL
    物性数据（Forristall 2003 Appendix A；Kearney et al. 2003 Table 2）。
    在 300 °C 处校验：ρ=1992.0 kg/m³、cp=1447.0 J/(kg·K)、μ=6.37 cP、k=0.519 W/(m·K)。
    有效区间: 120–500 °C。
    """
    freeze_point_C = 120.0
    T_min_C = 120.0
    T_max_C = 500.0

    def _check(self, T_C):
        if T_C < self.T_min_C or T_C > self.T_max_C:
            warnings.warn(f"Hitec XL 温度 {T_C}°C 超出有效区间 [{self.T_min_C}, {self.T_max_C}]",
                          UserWarning, stacklevel=3)

    def _rho(self, T_C):
        return max(2240.0 - 0.8266 * T_C, 800.0)

    def _cp(self, T_C):
        return max(1536.0 - 0.2624 * T_C - 0.0001139 * T_C**2, 1000.0)

    def _mu(self, T_C):
        return 1372000.0 * (max(T_C, 50.0) ** -3.364)

    def _k(self, T_C):
        return 0.519

    def rho(self, T_C):   # kg/m^3
        self._check(T_C)
        return self._rho(T_C)

    def cp(self, T_C):    # J/(kg·K)
        self._check(T_C)
        return self._cp(T_C)

    def mu(self, T_C):    # Pa·s
        self._check(T_C)
        return self._mu(T_C)

    def k(self, T_C):     # W/(m·K)
        self._check(T_C)
        return self._k(T_C)

    def prandtl(self, T_C):
        self._check(T_C)
        return self._cp(T_C) * self._mu(T_C) / self._k(T_C)


def make_htf(htf_type):
    """按配置 htf.type 返回 HTF 物性对象；也接受已构建的物性对象（原样返回）。"""
    if not isinstance(htf_type, str):
        return htf_type
    t = htf_type.lower()
    if t == "solar_salt":
        return SolarSalt()
    if t == "therminol_vp1":
        return TherminolVP1()
    if t == "low_melt_salt":
        return LowMeltSalt()
    if t == "hitec_xl":
        return HitecXL()
    raise ValueError(f"未知 HTF 类型: {htf_type}")
