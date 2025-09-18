import numpy as np
import pandas as pd
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.termination import get_termination
from pymoo.core.population import Population
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

# ===================== 配置 =====================
config = {
    "data_path": "./raw_data/",
    "n_units": 5,
    "n_times": 24,
    "delta_t": 1.0,
    "demand": 255,
    "v_down": 1335,
    "v_up": 3244.63,
    "z_down": 310,
    "z_up": 337.5,
    "init_z": 313.2,
    "z_downstream": 260,
    "q_min": 150,
    "c_penalty": 0.1
}

P_max = [22, 22, 22, 22, 6]
Q_inflow = np.zeros(config["n_times"])
Q_flood = np.zeros(config["n_times"])

# ===================== 数据读取 =====================
def load_data(data_path):
    flow_dfs = [pd.read_csv(f"{data_path}NHQ_CURVEID_{i+1}.csv") for i in range(5)]
    storage_df = pd.read_csv(f"{data_path}storage_CURVEID.csv")
    return flow_dfs, storage_df

flow_dfs, storage_df = load_data(config['data_path'])

# ===================== NHQ 曲线插值 =====================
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
def level2storage(Z_var):
    coef = np.polyfit(storage_df['V0:水位'], storage_df['V1:库容'], deg=4)
    return np.polyval(coef, Z_var)

def storage2level(V_var):
    coef = np.polyfit(storage_df['V1:库容'], storage_df['V0:水位'], deg=4)
    return np.polyval(coef, V_var)

# ===================== 目标函数 =====================
def compute_objectives(N_matrix):
    N_matrix = np.round(N_matrix, 1)
    n_units, n_times = N_matrix.shape
    delta_t = config["delta_t"] * 3600
    Z = np.zeros(n_times)
    Z[0] = config["init_z"]
    V_prev = level2storage(Z[0])
    delta_total = 0
    switch_total = 0

    initial_state = (N_matrix[:,0]>0).astype(int)

    for t in range(n_times):
        H = Z[t] - config["z_downstream"]
        total_outflow = 0
        for i in range(n_units):
            Ni = N_matrix[i, t]
            if Ni > 0:
                Qi = flow_interpolators[i]([H, Ni])
                total_outflow += Qi
            if t == 0:
                prev_state = initial_state[i]
            else:
                prev_state = 1 if N_matrix[i, t-1] > 0 else 0
            curr_state = 1 if Ni > 0 else 0
            switch_total += abs(curr_state - prev_state)

        delta_total += abs(total_outflow - config["q_min"])
        if t < n_times-1:
            V_next = V_prev + (Q_inflow[t]-Q_flood[t]-total_outflow)*delta_t / 1000000
            penalty = 0.5
            if V_next < config['v_down']:
                delta_total += penalty * abs(config['v_down'] - V_next)
            elif V_next > config['v_up']:
                delta_total += penalty * abs(V_next - config['v_up'])
            Z_next = storage2level(V_next)
            Z[t+1] = Z_next
            V_prev = V_next

    total_generation = np.sum(N_matrix)
    demand_diff = max(0, config["demand"] - total_generation)

    # 计算开关机耗水量
    switch_water = switch_total * 10000

    return [delta_total, switch_water, demand_diff]

# ===================== 分阶段优化 =====================
n_units = config["n_units"]
n_times = config["n_times"]
N_total = np.zeros((n_units, n_times))

for k in range(1, n_units + 1):
    # # 优化前k台机组
    class StageProblem(ElementwiseProblem):
        def __init__(self, fixed_N):
            super().__init__(n_var=k*n_times, n_obj=3, n_constr=0,
                             xl=np.zeros(k*n_times), 
                             xu=np.tile(P_max[:k], n_times))
            self.fixed_N = fixed_N
        def _evaluate(self, x, out, *args, **kwargs):
            x = np.round(x, 1)
            N_stage = self.fixed_N.copy()
            N_stage[:k, :] = x.reshape((k, n_times))
            # N_stage[i, :] = x
            out["F"] = compute_objectives(N_stage)

    problem_i = StageProblem(N_total)

    # ===================== 自定义初始种群 =====================
    pop_size = 50
    base = N_total[:k, :]

    # 一半全域随机
    rand_part = np.random.uniform(0, np.array(P_max[:k])[:, None], (pop_size//2, k, n_times))

    # 一半局部扰动
    scale = np.array(P_max[:k])[None, :, None]
    perturb = np.random.uniform(-0.1, 0.1, (pop_size//2, k, n_times)) * scale
    local_part = np.clip(base + perturb, 0, scale)

    # 合并
    X_init = np.vstack([rand_part, local_part])
    # 保留一位小数
    X_init = np.round(X_init, 1)
    pop = Population.new("X", X_init.reshape(pop_size, k*n_times))

    # NSGA2 优化
    algorithm = NSGA2(
        pop_size=pop_size,
        crossover=SBX(prob=0.9, eta=15),
        mutation=PolynomialMutation(eta=20),
        eliminate_duplicates=True
    )

    res = minimize(problem_i, algorithm,
                   termination=get_termination("n_gen", 200),
                   verbose=True,
                   seed=1,
                   save_history=False,
                   # 使用自定义初始种群
                   X0=pop
                  )
    
    # 加权多目标，自己定义权重
    weights = np.array([0.5, 0.3, 0.2])  # 3个目标的权重
    weighted_score = np.dot(res.F, weights)
    best_idx = np.argmin(weighted_score)

    # 取出最优解
    best_solution = res.X[best_idx].reshape((k, n_times))
    N_total[:k, :] = best_solution

    # 检查是否满足目标
    F_best = compute_objectives(N_total)
    print(F_best[0], F_best[1], F_best[2])
    if F_best[0] < 30 and F_best[2] < 1e-2:  # 例：偏差总和和发电量偏差小于阈值
        print(f"阶段{k}台机组优化已满足要求，提前停止。")
        break
    else:
        print(f"阶段{k}台机组优化完成，继续下一阶段。")

N_total = np.round(N_total, 1)
P_opt = N_total
N_opt = (N_total > 0).astype(int)
# ===================== 输出 =====================
print("最终机组功率矩阵 P (MW):\n", N_total)
print("对应开关矩阵 N:\n", (N_total>0).astype(int))
