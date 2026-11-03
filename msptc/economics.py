"""技术经济: CRF / LCOE / 分项投资。

货币口径为人民币 CNY。config 中的单位造价是继承的筛选情景，不是已追溯的
采购价或文献精确换算。NREL/TP-5500-57625 是塔式熔盐成本模型，不能直接
当作槽式油—盐 TES 分项证据；60 USD/kWh_th × 7.1 也不能得到 155 CNY/kWh_th。
发电块系数乘的是净额定功率；若引用 SAM 毛容量单价，口径尚未核对。
蓝皮书区间不得用来反向校准这些系数后再当作独立验证。
"""


def crf(discount_rate: float, lifetime_years: int) -> float:
    """资本回收系数。"""
    r, n = discount_rate, lifetime_years
    if r == 0:
        return 1.0 / n
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def storage_unit_cost(econ: dict, indirect: bool) -> float:
    """储热单位热容成本 (币/kWh_th)。间接(导热油)含油-盐换热器 → 更贵。"""
    base = econ["storage_cost_per_kWhth"]
    return base + econ["oil_salt_hx_cost_per_kWhth"] if indirect else base


def capex_total(econ: dict, aperture_area_m2: float, storage_kWhth: float,
                P_elec_rated_MW: float, indirect: bool) -> float:
    """总投资 = 集热场 + 储热(架构相关) + 发电块。"""
    field = econ["field_cost_per_m2"] * aperture_area_m2
    storage = storage_unit_cost(econ, indirect) * storage_kWhth
    pb = econ["powerblock_cost_per_MW"] * P_elec_rated_MW
    return field + storage + pb


def lcoe(capex: float, opex_annual: float, annual_net_MWh: float,
         discount_rate: float, lifetime_years: int) -> float:
    """平准化度电成本 (capex 币种 / MWh)。年净电≤0 时返回 inf。"""
    if annual_net_MWh <= 0:
        return float("inf")
    return (capex * crf(discount_rate, lifetime_years) + opex_annual) / annual_net_MWh
