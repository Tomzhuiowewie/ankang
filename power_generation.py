def calculate_effective_head(
    reservoir_level: float,       # 库水位（m）
    tailwater_level: float,       # 尾水位（m）
    head_loss: float = 1.2        # 损失水头（m）
) -> float:
    """
    计算有效水头 H（单位：米）

    参数:
        reservoir_level: 水库当前水位（m）
        tailwater_level: 尾水位（m）
        head_loss: 水头损失（默认 1.2m，可依据项目调整）

    返回:
        有效水头 H（用于发电计算的净水头）
    """
    H = reservoir_level - tailwater_level - head_loss

    if H <= 0:
        raise ValueError(f"无效水头(H={H:.2f})，请检查水位输入或损失设定")

    return H


def estimate_eta_from_yesterday(
    E_kWh: float,                  # 前一日发电量（kWh）
    reservoir_level: float,       # 平均库水位（m）
    tailwater_level: float,       # 平均尾水位（m）
    total_discharge_volume: float,# 总过机水量（m³）
    head_loss: float = 1.2,       # 水头损失（m）
    T: int = 86400,               # 时间（s）
    rho: int = 1000,              # 水密度（kg/m³）
    g: float = 9.81               # 重力加速度（m/s²）
) -> float:
    """
    根据前一日实际发电量和运行数据反推发电系统效率 η。

    参数:
        E_kWh: 前一日发电量（单位: kWh）
        reservoir_level: 平均库水位（单位: m）
        tailwater_level: 平均尾水位（单位: m）
        total_discharge_volume: 总过机水量（单位: m³）
        head_loss: 水头损失（单位: m）
        T: 发电持续时间（单位: 秒）
        rho: 水密度（单位: kg/m³）
        g: 重力加速度（单位: m/s²）

    返回:
        η: 发电效率（0 < η <= 1）
    """
    H = reservoir_level - tailwater_level - head_loss
    if H <= 0:
        raise ValueError("有效水头 H 必须大于 0")

    Q = total_discharge_volume / T
    if Q <= 0:
        raise ValueError("平均流量 Q 必须大于 0")

    E_joule = E_kWh * 3.6e6
    eta = E_joule / (rho * g * H * Q * T)

    if not (0 < eta <= 1):
        raise ValueError(f"反推效率 η 异常: {eta:.4f}")

    return eta


def calculate_hydro_power(
    eta: float,                   # 发电系统效率
    H: float,                     # 有效水头（m）
    Q_in: float,                  # 当日来水（m³/s）
    Q_max: float,                 # 机组最大过水能力（m³/s）
    Q_eco: float,                 # 生态流量要求（m³/s）
    Q_limit: float = None,        # 调度限流（m³/s）
    mode: str = "eco_priority"    # 调度模式：'eco_priority' 或 'full_power'
) -> tuple[float, float]:
    """
    计算水电站的预计发电量（kWh）和可用过机流量（m³/s）。

    参数:
        eta: 发电系统效率 (0 < η ≤ 1)
        H: 有效水头（单位: m）
        Q_in: 当日来水（单位: m³/s）
        Q_max: 最大机组流量（单位: m³/s）
        Q_eco: 最小生态流量（单位: m³/s）
        Q_limit: 调度限流（单位: m³/s）
        mode: 调度模式，可选 'eco_priority' 或 'full_power'

    返回:
        Tuple[float, float]: 预计发电量（kWh）与可用流量（m³/s）
    """
    rho = 1000
    g = 9.81
    T = 86400

    assert 0 < eta <= 1, "η 必须在 (0, 1] 之间"
    assert H > 0, "水头 H 必须大于 0"

    Q_avail = min(Q_in, Q_max)
    if Q_limit is not None:
        Q_avail = min(Q_avail, Q_limit)

    if mode == "eco_priority":
        Q_avail = max(Q_avail, Q_eco)  # 优先保障生态流量
    elif mode == "full_power":
        pass  # 不强制生态优先
    else:
        raise ValueError("mode 参数必须为 'eco_priority' 或 'full_power'")

    E_joule = eta * rho * g * H * Q_avail * T
    E_kWh = E_joule / 3.6e6

    return E_kWh, Q_avail


if __name__ == "__main__":
    # 输入示例数据
    E_kWh_yesterday = 85_000              # 昨日发电量（kWh）
    reservoir_level = 258.0               # 昨日平均库水位（m）
    tailwater_level = 147.0               # 昨日平均尾水位（m）
    total_discharge_volume = 350_000.0    # 昨日总过机水量（m³）

    # 反推出 η
    eta = estimate_eta_from_yesterday(
        E_kWh=E_kWh_yesterday,
        reservoir_level=reservoir_level,
        tailwater_level=tailwater_level,
        total_discharge_volume=total_discharge_volume
    )

    # 今日预测参数
    H = 50.0    # 有效水头（单位: m）
    Q_in = 100.0    # 当日来水（单位: m³/s）
    Q_max = 90.0    # 最大机组流量（单位: m³/s）
    Q_eco = 20.0    # 最小生态流量（单位: m³/s）
    Q_limit = 80.0  # 调度限流（单位: m³/s）

    # 预测发电量
    E_kWh_today, Q_avail_today = calculate_hydro_power(
        eta=eta,
        H=H,
        Q_in=Q_in,
        Q_max=Q_max,
        Q_eco=Q_eco,
        Q_limit=Q_limit,
        mode="eco_priority"
    )

    # 输出结果
    print(f"反推 η（效率）：{eta:.4f}")
    print(f"预计发电量：{E_kWh_today:,.2f} kWh")
    print(f"可用过机流量：{Q_avail_today:.2f} m³/s")
