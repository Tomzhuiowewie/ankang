import numpy as np
import pandas as pd
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.termination import get_termination
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.repair.rounding import RoundingRepair

# ===================== 配置 =====================
config = {
    "data_path": "./raw_data/",
    "n_units": 5,         # 机组数量
    "n_times": 24,        # 时间步数
    "delta_t": 1.0,     # 时间步长(小时)
    "demand": 255,        # 总发电量需求(万kWh)
    "v_down": 1335,         # 库容下限(百万m3)
    "v_up": 3244.63,         # 库容上限(百万m3)
    "z_down": 310,        # 水位下限(米)
    "z_up": 337.5,      # 水位上限(米)
    "init_z": 313.2,     # 初始水位(米)
    "z_downstream": 260, # 下游水位(米)
    "q_target": 150,        # 目标
    "c_penalty": 10000,     # 启停惩罚系数
    "init_N": [10, 0, 0, 5, 0]
}

# 机组功率上限(万kW)
P_max = [22,22,22,22,6]

# 入库流量和溢洪流量
Q_inflow = np.array([0] * 24)
Q_flood = np.array([0] * 24)

# ===================== 数据读取 =====================
def load_data(data_path):
    flow_dfs = [pd.read_csv(f"{data_path}NHQ_CURVEID_{i+1}.csv") for i in range(5)]
    storage_df = pd.read_csv(f"{data_path}storage_CURVEID.csv")
    return flow_dfs, storage_df

flow_dfs, storage_df = load_data(config['data_path'])

# ===================== 拟合5个机组独立 NHQ 曲线 =====================

flow_interpolators = []
for i in range(config["n_units"]):
    df = flow_dfs[i]
    points = df[['V1:水头', 'V0:出力']].values
    values = df['V2:过机流量'].values
    linear_interp = LinearNDInterpolator(points, values, fill_value=np.nan)
    nearest_interp = NearestNDInterpolator(points, values)
    def nhq_func(x, linear_interp=linear_interp, nearest_interp=nearest_interp):
        H, N = x
        q = linear_interp(H, N)
        if np.isnan(q):
            q = nearest_interp(H, N)
        return q
    flow_interpolators.append(nhq_func)

# ===================== 水位-库容多项式 =====================
# 水位→库容多项式
def level2storage(storage_df, Z_var):
    # 拟合4次多项式
    coef = np.polyfit(storage_df['V0:水位'], storage_df['V1:库容'], deg=4)
    # 用 polyval 计算库容
    V_var = np.polyval(coef, Z_var)
    return V_var

# 库容→水位多项式
def storage2level(storage_df, V_var):
    coef = np.polyfit(storage_df['V1:库容'].values, storage_df['V0:水位'].values, deg=4)
    Z_var = np.polyval(coef, V_var)
    return Z_var

# ===================== 自定义整数采样 =====================
from pymoo.core.sampling import Sampling

class IntegerSampling(Sampling):
    def __init__(self, n_units, n_times, P_max):
        super().__init__()
        self.n_units = n_units
        self.n_times = n_times
        self.P_max = P_max

    def _do(self, problem, n_samples, **kwargs):
        X = np.zeros((n_samples, problem.n_var))

        # 前半部分 u（开关量，直接0/1）
        X[:, :self.n_units*self.n_times] = np.random.randint(
            0, 2, size=(n_samples, self.n_units*self.n_times)
        )

        # 后半部分 N（功率，整数化）
        for i in range(self.n_units):
            start = self.n_units * self.n_times + i * self.n_times
            end = start + self.n_times
            X[:, start:end] = np.random.randint(0, self.P_max[i] + 1, size=(n_samples, self.n_times))

        return X

# ===================== HydroProblem问题 =====================
class HydroProblem(ElementwiseProblem):
    def __init__(self):
        n_units = config["n_units"]  # 机组数量
        n_times = config["n_times"]  # 时间步数

        n_var = n_units * n_times * 2  # 每个机组每个时段：两个变量 (u, N)
        xl = np.zeros(n_var)    # 功率下限=0
        xu = np.zeros(n_var)

        # u ∈ [0,1]
        xu[:n_units*n_times] = 1 # 是否开启
        # N ∈ [0, Pmax]
        xu[n_units*n_times:] = np.tile(np.array(P_max), n_times)  # 功率上限=机组上限重复 n_times 次

        super().__init__(n_var=n_var,  # 决策变量个数
                         n_obj=1,  # 目标函数个数
                         n_constr=2 * (n_times - 1) + 2,  # 约束个数
                         xl=xl,  # 决策变量下限
                         xu=xu  # 决策变量上限
                         )

    def _evaluate(self, x, out, *args, **kwargs):
        DEBUG = False # 打开调试输出

        n_units = config["n_units"]
        n_times = config["n_times"]
        delta_t = config["delta_t"]  # 小时

        # # ====== 拆分决策变量: 前一半是 u, 后一半是 N
        u = x[:n_units*n_times].reshape((n_units, n_times))
        N = np.round(x[n_units*n_times:].reshape((n_units, n_times))).astype(int)

        # 应用约束：关机时功率强制为 0
        N = N * u  # 关机功率为0

        # 初始化水位、库容
        Z = np.zeros(n_times)
        Z[0] = config["init_z"]
        V_prev = level2storage(storage_df, Z[0])

        delta_total = 0  # 偏差总和
        switch_total = 0  # 启停总次数
        g_list = []  # 约束列表
        total_outflow_list = [] # 计算每个时间步总出库流量

        # ====== 预计算初始状态 ======
        init_state = np.array([1 if n > 0 else 0 for n in config["init_N"]], dtype=np.int8)

        if DEBUG:
            print("\n===== DEBUG: 开始评估个体 =====")
            print(f"初始水位 Z[0]={Z[0]:.2f} m, 初始库容 V_prev={V_prev:.2f} 万m³\n")

        # ====== 循环 ======
        for t in range(n_times):
            # 水头计算，保证非负
            H = Z[t] - config["z_downstream"]
            total_outflow = 0  # 总发电流量
            Qi = 0.0   # 默认值，避免未定义

            # -------- 向量化计算流量 --------
            Ni = N[:, t]
            ui = u[:, t]

            # 批量调用插值器（逐个机组）
            Qi_all = np.array([
                flow_interpolators[i]([H, Ni[i]]) if (ui[i] == 1 and Ni[i] > 0) else 0.0
                for i in range(n_units)
            ])
            
            total_outflow = Qi_all.sum()
            total_outflow_list.append(total_outflow)

            if DEBUG:
                print(f"[t={t}] Ni={Ni}, H={H:.2f}, Z={Z[t]:.2f}, V_prev={V_prev:.2f}, Qi_all={Qi_all}")

            # 启停次数
            if t == 0:
                prev_state = init_state
            else:
                prev_state = u[:, t-1]
            
            # 当前时间步与上一时间步比较，累计启停次数
            switch_total += np.abs(u[:, t] - prev_state).sum()

            # -------- 偏差目标 --------
            delta_total += abs(total_outflow - config["q_target"])

            # ====== 输出 debug 信息 ======
            if DEBUG:
                print(f"--- 时间步 t={t} ---")
                print(f"水位 Z={Z[t]:.2f} m, 水头 H={H:.2f} m, 库容 V_prev={V_prev:.2f} 百万m³")
                print(f"机组开关状态 u={ui}, 功率 Ni={Ni}")
                print(f"机组流量 Qi={Qi_all}, 总流量={total_outflow:.2f}")
                print(f"启停次数累计 switch_total={switch_total}")
                print(f"delta_total={delta_total:.2f}\n")

            # 水量平衡计算下一时刻水位
            if t < n_times - 1:
                V_next = V_prev + (Q_inflow[t] - Q_flood[t] - total_outflow) * delta_t * 3600 / 1e6  # m³ 转万m³

                # 库容约束
                g_list.append(V_next - config["v_up"])  # V <= V_max
                g_list.append(config["v_down"] - V_next)  # V >= V_min

                penalty = 0.5  # 可调
                if V_next < config['v_down']:
                    delta_total += penalty * abs(config['v_down'] - V_next)
                elif V_next > config['v_up']:
                    delta_total += penalty * abs(V_next - config['v_up'])
                
                # 检查 V_next 是否合理
                if not np.isfinite(V_next) or V_next < 0:
                    if DEBUG:
                        print(f"  !!! V_next异常: {V_next}, delta_total={delta_total:.2f}")

                # 由库容反算水位
                Z[t+1] = storage2level(storage_df, V_next)
                V_prev = V_next

                if DEBUG:
                    print(f"当前发电流量与目标流量偏差 delta_total={delta_total:.2f}")
                    print(f"下一时刻库容 V_next={V_next:.2f}, 水位 Z[t+1]={Z[t+1]:.2f}\n")

        # 日平均出库流量
        Q_avg = np.mean(total_outflow_list)
        g_list.append(config["q_target"] - Q_avg) # 添加约束: Q_avg >= Q_target

        # 总发电量约束
        total_generation = N.sum() * delta_t
        g_list.append(config["demand"] - total_generation)

        # 发电机组数量
        n_units_used = np.sum(np.any(N > 0, axis=1))  # 计算本个体有多少台机组被使用

        # out["F"] = delta_total + config["c_penalty"] * switch_total        
        out["F"] = config["c_penalty"] * switch_total + config["c_penalty"] * n_units_used
        out["G"] = np.array(g_list)
        
        if DEBUG:
            print("===== DEBUG: 评估完成 =====")
            print(f"最终目标 F={out['F']:.2f}, 约束 G={out['G']}\n")

# ===================== 优化 =====================
problem = HydroProblem()

def my_comp(pop, P, **kwargs):
    """
    通用 tournament selection 比较函数
    支持单目标和多目标
    pop : Population 对象
    P   : shape (n_parents, pressure) 每组候选父母的索引
    返回 : 一维数组，每组候选中胜出的个体索引
    """
    F = pop.get("F")
    S = []
    for pair in P:
        f = F[pair]  # shape (pressure, n_obj)
        if F.shape[1] == 1:  # 单目标
            best = pair[np.argmin(f[:, 0])]
        else:  # 多目标
            rank = NonDominatedSorting().do(f, only_non_dominated_front=True)
            best = pair[rank[0][0]]
        S.append(best)
    return np.array(S)

algorithm = GA(
    pop_size=200,
    sampling=IntegerSampling(config["n_units"], config["n_times"], P_max),
    crossover=SBX(prob=0.9, eta=15, repair=RoundingRepair(), vtype=float),  # SBX + 修复器
    mutation=PolynomialMutation(eta=20, repair=RoundingRepair(), vtype=float),  # PM + 修复器
    selection=TournamentSelection(func_comp=my_comp),
    eliminate_duplicates=True,
    elitism=True
)

termination = get_termination("n_gen", 200)

# 自定义回调函数
def adaptive_callback(algorithm):
    # 当前进度（0~1）
    progress = algorithm.n_gen / termination.n_max_gen

    # 自适应交叉/变异概率
    pc_max, pc_min = 0.95, 0.6
    pm_max, pm_min = 0.3, 0.05

    # 更新 mating 内部算子的概率
    algorithm.mating.crossover.prob = pc_max - (pc_max - pc_min) * progress
    algorithm.mating.mutation.prob = pm_max - (pm_max - pm_min) * progress

    # 当前最优个体
    F = algorithm.pop.get("F")
    X = algorithm.pop.get("X")
    best_idx = F.argmin()
    best_F = F[best_idx]
    if isinstance(best_F, np.ndarray):
        best_F = best_F.item()  # 将 array 转成标量

    best_X = X[best_idx]

    # 输出
    print(f"迭代 {algorithm.n_gen}: 最优目标 F={best_F:.2f}, pc={algorithm.mating.crossover.prob:.3f}, pm={algorithm.mating.mutation.prob:.3f}")
    print(f"最优个体前10个变量: {np.round(best_X[:10],2)} ...")

res = minimize(problem,
               algorithm,
               termination=termination,
               callback=adaptive_callback,
               verbose=True)

# ===================== 输出 =====================
x_opt = res.X
u_opt = x_opt[:config["n_units"]*config["n_times"]].reshape((config["n_units"], config["n_times"]))
p_opt = x_opt[config["n_units"]*config["n_times"]:].reshape((config["n_units"], config["n_times"]))

u_opt = (u_opt > 0.5).astype(int)
p_opt = p_opt * u_opt

print("最优机组功率矩阵 P (MW):\n", np.round(p_opt, 0))
print("对应开关矩阵 U:\n", u_opt)