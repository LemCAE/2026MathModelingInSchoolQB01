"""
问题4：灵敏度分析与方案比较
- 4种参数变化场景下重新求解Q2和Q3
- 比较前后方案变化
- 评价模型鲁棒性
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
import time
from scipy.optimize import differential_evolution, NonlinearConstraint
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=RuntimeWarning)

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['lines.linewidth'] = 2

# ============================================================
# 全局参数与数据
# ============================================================
communities = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
N = 10
services = ['助餐', '日间照料', '上门护理', '康复理疗', '助浴', '紧急救助']

dist_matrix = np.array([
    [0, 600, 1200, 900, 1500, 1800, 1300, 700, 1100, 500],
    [600, 0, 800, 500, 1100, 1400, 900, 400, 700, 300],
    [1200, 800, 0, 700, 600, 900, 500, 900, 600, 700],
    [900, 500, 700, 0, 800, 1100, 600, 300, 500, 400],
    [1500, 1100, 600, 800, 0, 500, 400, 1000, 500, 800],
    [1800, 1400, 900, 1100, 500, 0, 500, 1200, 700, 1100],
    [1300, 900, 500, 600, 400, 500, 0, 800, 400, 600],
    [700, 400, 900, 300, 1000, 1200, 800, 0, 600, 300],
    [1100, 700, 600, 500, 500, 700, 400, 600, 0, 400],
    [500, 300, 700, 400, 800, 1100, 600, 300, 400, 0],
], dtype=float)

# 初始数据
S0 = np.array([496, 408, 632, 368, 536, 328, 592, 392, 504, 456], dtype=float)
H0 = np.array([152, 136, 208, 120, 176, 104, 192, 128, 168, 144], dtype=float)
D0 = np.array([64, 64, 80, 56, 72, 40, 80, 48, 64, 56], dtype=float)
income = np.array([3400, 3100, 3800, 2900, 3500, 2700, 3600, 3000, 3300, 3200], dtype=float)

demand_rates = np.array([
    [14, 20, 22], [8, 14, 18], [0, 6, 12],
    [2, 4, 6], [0, 2, 4], [0.15, 1, 3],
])
service_prices_base = np.array([10, 20, 30, 28, 25, 0])
service_costs_base = np.array([8, 16, 24, 23, 20, 8])
consumption_caps = np.array([0.20, 0.25, 0.30])

build_costs = np.array([18, 32, 45])
daily_op_cost_base = np.array([2000, 3200, 4400])
daily_capacity_arr = np.array([1000, 2000, 3000])
monthly_capacity_arr = daily_capacity_arr * 30
daily_subsidy_caps = {1: 1000, 2: 1800, 3: 2600}
depreciation_years = 20
SERVICE_RADIUS = 1000

size_names = {1: '小型', 2: '中型', 3: '大型'}

# ============================================================
# 满意度计算
# ============================================================
def calc_distance_satisfaction(dist):
    if dist <= 300: return 1.00
    elif dist <= 500: return 0.90
    elif dist <= 650: return 0.75
    elif dist <= 1000: return 0.60
    else: return 0.0

def calc_utilization_satisfaction(util_rate):
    if util_rate <= 0.60: return 1.00
    elif util_rate <= 0.75: return 0.93
    elif util_rate <= 0.85: return 0.85
    elif util_rate <= 0.95: return 0.72
    elif util_rate <= 1.00: return 0.60
    else: return 0.40

def calc_price_satisfaction(price_ratio):
    if price_ratio <= 1.00: return 1.00
    elif price_ratio <= 1.10: return 0.90
    elif price_ratio <= 1.20: return 0.75
    else: return 0.60

# ============================================================
# Q1: 人口预测（支持参数变化）
# ============================================================
def predict_population(d_rate, r_rate, alpha_rate, beta_rate):
    S, H, D = S0.copy(), H0.copy(), D0.copy()
    for _ in range(5):
        total_t = S + H + D
        S_next = (1 - d_rate) * (1 - alpha_rate) * S + r_rate * total_t
        H_next = (1 - d_rate) * alpha_rate * S + (1 - d_rate) * (1 - beta_rate) * H
        D_next = (1 - d_rate) * beta_rate * H + (1 - d_rate) * D
        S, H, D = S_next, H_next, D_next
    return S, H, D

def compute_constrained_demand(S5, H5, D5):
    theoretical_cost_per_type = np.zeros(3)
    for etype in range(3):
        theoretical_cost_per_type[etype] = np.sum(demand_rates[:, etype] * service_prices_base)

    constrained_demand_by_type = np.zeros((N, 3, 6))
    for k in range(N):
        inc = income[k]
        for etype in range(3):
            cap = consumption_caps[etype] * inc
            theo_cost = theoretical_cost_per_type[etype]
            if theo_cost > cap:
                sf = cap / theo_cost
                for s_idx in range(6):
                    constrained_demand_by_type[k, etype, s_idx] = int(round(demand_rates[s_idx, etype] * sf))
            else:
                for s_idx in range(6):
                    constrained_demand_by_type[k, etype, s_idx] = demand_rates[s_idx, etype]

    constrained_demand = np.zeros((N, 6))
    for k in range(N):
        for s_idx in range(6):
            constrained_demand[k, s_idx] = (
                constrained_demand_by_type[k, 0, s_idx] * S5[k] +
                constrained_demand_by_type[k, 1, s_idx] * H5[k] +
                constrained_demand_by_type[k, 2, s_idx] * D5[k]
            )
    return constrained_demand, constrained_demand_by_type

# ============================================================
# Q2: GA选址优化（满意度驱动不动点迭代分配）
# ============================================================
def assign_by_satisfaction_q4(station_sizes, constrained_demand, elderly_total):
    """满意度驱动分配（不动点迭代求解S2-利用率循环）"""
    if len(station_sizes) == 0:
        return {}, {}, {}, np.zeros(N), 0.0

    station_cap = {idx: monthly_capacity_arr[sz - 1] for idx, sz in station_sizes}
    comm_monthly_total = constrained_demand.sum(axis=1)

    S2_values = {si: 1.0 for si, _ in station_sizes}
    prev_assignment = {}

    for _ in range(30):
        assignment = {}
        for k in range(N):
            best_si = None; best_s = -1.0
            for si, _ in station_sizes:
                d = dist_matrix[k, si]
                if d > SERVICE_RADIUS: continue
                s = 0.2 * calc_distance_satisfaction(d) + 0.3 * S2_values[si] + 0.5 * 1.0
                if s > best_s: best_s = s; best_si = si
            if best_si is not None:
                assignment[k] = best_si

        station_effective = {si: 0.0 for si, _ in station_sizes}
        S_full = np.zeros(N)
        for k, si in assignment.items():
            d = dist_matrix[k, si]
            s = np.clip(0.2 * calc_distance_satisfaction(d) + 0.3 * S2_values[si] + 0.5 * 1.0, 0.6, 1.0)
            S_full[k] = s
            station_effective[si] += comm_monthly_total[k] * s

        new_S2 = {}
        for si, _ in station_sizes:
            util = station_effective[si] / station_cap[si] if station_cap[si] > 0 else 0.0
            new_S2[si] = calc_utilization_satisfaction(util)

        if assignment == prev_assignment: break
        prev_assignment = assignment.copy()
        S2_values = new_S2.copy()

    community_sat = np.zeros(N)
    covered_elderly = 0.0
    for k in range(N):
        si = assignment.get(k)
        if si is not None:
            d = dist_matrix[k, si]
            s = np.clip(0.2 * calc_distance_satisfaction(d) + 0.3 * new_S2[si] + 0.5 * 1.0, 0.6, 1.0)
            community_sat[k] = s
            covered_elderly += elderly_total[k]

    station_util = {}
    for si, _ in station_sizes:
        station_util[si] = station_effective[si] / station_cap[si] if station_cap[si] > 0 else 0.0

    return assignment, station_effective, station_util, community_sat, covered_elderly

def evaluate_q2_fitness(chromosome, constrained_demand, elderly_total, budget, daily_op_cost):
    total_cost = 0; station_sizes = []
    for k in range(N):
        sz = chromosome[k]
        if sz > 0:
            total_cost += build_costs[sz - 1]
            station_sizes.append((k, sz))

    if total_cost > budget or len(station_sizes) == 0:
        return -10.0, 0.0, 0.0, total_cost, 0, {}

    assignment, station_load, station_util, community_sat, covered = \
        assign_by_satisfaction_q4(station_sizes, constrained_demand, elderly_total)

    if len(assignment) == 0:
        return -5.0, 0.0, 0.0, total_cost, len(station_sizes), {}

    total_elderly = np.sum(elderly_total)
    coverage = covered / total_elderly if total_elderly > 0 else 0
    covered_idx = list(assignment.keys())
    avg_sat = np.mean(community_sat[covered_idx]) if covered_idx else 0.0
    fitness = 0.5 * coverage + 0.5 * avg_sat

    details = {'assignment': assignment, 'satisfaction': community_sat,
               'coverage_rate': coverage, 'avg_satisfaction': avg_sat,
               'station_util': station_util, 'station_load': station_load,
               'total_cost': total_cost, 'num_stations': len(station_sizes),
               'station_sizes': station_sizes, 'covered': len(covered_idx)}
    return fitness, coverage, avg_sat, total_cost, len(station_sizes), details

def run_ga(constrained_demand, elderly_total, budget, daily_op_cost, pop_size=100, gens=400):
    def create_ind():
        ind = np.zeros(N, dtype=int)
        n_s = np.random.randint(2, 6)
        sites = np.random.choice(N, n_s, replace=False)
        for k in sites: ind[k] = np.random.randint(1, 4)
        cost = sum(build_costs[ind[k] - 1] for k in range(N) if ind[k] > 0)
        while cost > budget:
            si_list = [k for k in range(N) if ind[k] > 0]
            if not si_list: break
            k = np.random.choice(si_list)
            ind[k] = ind[k] - 1 if ind[k] > 1 else 0
            cost = sum(build_costs[ind[k] - 1] for k in range(N) if ind[k] > 0)
        return ind

    np.random.seed(42)
    pop = [create_ind() for _ in range(pop_size)]
    best_f = -np.inf; best_ind = None

    for gen in range(gens):
        results = []
        for ind in pop:
            fit, cov, sat, cost, ns, det = evaluate_q2_fitness(ind, constrained_demand, elderly_total, budget, daily_op_cost)
            results.append((fit, cov, sat, cost, ns, det, ind))
        results.sort(key=lambda x: x[0], reverse=True)
        if results[0][0] > best_f:
            best_f = results[0][0]; best_ind = results[0][6].copy()
        elites = [r[6].copy() for r in results[:5]]
        new_pop = elites.copy()
        while len(new_pop) < pop_size:
            t1 = results[np.random.randint(0, pop_size // 2)]
            t2 = results[np.random.randint(0, pop_size // 2)]
            p1 = t1[6] if t1[0] > t2[0] else t2[6]
            t1 = results[np.random.randint(0, pop_size // 2)]
            t2 = results[np.random.randint(0, pop_size // 2)]
            p2 = t1[6] if t1[0] > t2[0] else t2[6]
            c1, c2 = p1.copy(), p2.copy()
            mask = np.random.random(N) < 0.5
            c1[mask], c2[mask] = p2[mask].copy(), p1[mask].copy()
            if np.random.random() < 0.15:
                k = np.random.randint(N)
                opts = [0, 1, 2, 3]; opts.remove(c1[k]); c1[k] = np.random.choice(opts)
            if np.random.random() < 0.15:
                k = np.random.randint(N)
                opts = [0, 1, 2, 3]; opts.remove(c2[k]); c2[k] = np.random.choice(opts)
            for c in [c1, c2]:
                cost_c = sum(build_costs[c[k] - 1] for k in range(N) if c[k] > 0)
                while cost_c > budget:
                    si_l = [k for k in range(N) if c[k] > 0]
                    if not si_l: break
                    kk = np.random.choice(si_l)
                    c[kk] = c[kk] - 1 if c[kk] > 1 else 0
                    cost_c = sum(build_costs[c[kk] - 1] for k in range(N) if c[kk] > 0)
            new_pop.append(c1)
            if len(new_pop) < pop_size: new_pop.append(c2)
        pop = new_pop[:pop_size]

    # 局部搜索精化
    improved = True; ls_rounds = 0
    while improved and ls_rounds < 10:
        improved = False; ls_rounds += 1
        for i in range(N):
            orig_val = best_ind[i]
            for new_val in range(4):
                if new_val == orig_val: continue
                test = best_ind.copy(); test[i] = new_val
                tc = sum(build_costs[test[k]-1] for k in range(N) if test[k]>0)
                if tc > budget: continue
                tf, _, _, _, _, _ = evaluate_q2_fitness(test, constrained_demand, elderly_total, budget, daily_op_cost)
                if tf > best_f:
                    best_f = tf; best_ind = test.copy(); improved = True; break
            if improved: break

    return evaluate_q2_fitness(best_ind, constrained_demand, elderly_total, budget, daily_op_cost)

# ============================================================
# Q3: 定价优化（简化版）
# ============================================================
def optimize_pricing_for_station(station_idx, station_size, assigned, constrained_demand, daily_op_cost):
    sz = station_size
    op_cost_annual = daily_op_cost[sz - 1] * 365
    dep_annual = build_costs[sz - 1] * 10000 / depreciation_years
    fixed_cost = op_cost_annual + dep_annual
    daily_subsidy_cap_station = daily_subsidy_caps[sz]

    distances = np.array([dist_matrix[k, station_idx] for k in assigned])
    S1_values = np.array([calc_distance_satisfaction(d) for d in distances])
    comm_demand = constrained_demand[assigned, :]

    def calc_financials(prices):
        prices_full = np.append(prices, 0.0)
        price_ratios = prices_full / (service_prices_base + 1e-10)
        S3_per_service = np.array([calc_price_satisfaction(pr) for pr in price_ratios])

        total_monthly_revenue = 0.0
        total_monthly_direct_cost = 0.0
        total_monthly_subsidy = 0.0

        for ci in range(len(assigned)):
            total_d = comm_demand[ci, :].sum()
            weighted_S3 = np.sum(comm_demand[ci, :] * S3_per_service) / total_d if total_d > 0 else 1.0
            S_k = np.clip(0.2 * S1_values[ci] + 0.3 * 0.85 + 0.5 * weighted_S3, 0.6, 1.0)

            for s_idx in range(6):
                effective = comm_demand[ci, s_idx] * S_k
                total_monthly_revenue += effective * prices_full[s_idx]
                total_monthly_direct_cost += effective * service_costs_base[s_idx]
                if s_idx < 5:
                    total_monthly_subsidy += effective * 2

        monthly_subsidy = min(total_monthly_subsidy, daily_subsidy_cap_station * 30)
        annual_revenue = total_monthly_revenue * 12
        annual_subsidy = monthly_subsidy * 12
        annual_direct_cost = total_monthly_direct_cost * 12
        profit = annual_revenue + annual_subsidy - annual_direct_cost - op_cost_annual - dep_annual
        profit_rate = profit / fixed_cost * 100
        return profit_rate, annual_revenue, annual_subsidy, annual_direct_cost, profit

    def objective(prices):
        prices_full = np.append(prices, 0.0)
        price_ratios = prices_full / (service_prices_base + 1e-10)
        S3_per_service = np.array([calc_price_satisfaction(pr) for pr in price_ratios])
        total_sat = 0.0
        for ci in range(len(assigned)):
            total_d = comm_demand[ci, :].sum()
            w_S3 = np.sum(comm_demand[ci, :] * S3_per_service) / total_d if total_d > 0 else 1.0
            S_k = np.clip(0.2 * S1_values[ci] + 0.3 * 0.85 + 0.5 * w_S3, 0.6, 1.0)
            total_sat += S_k
        return -total_sat / len(assigned)

    def c_profit_upper(p): return 8.0 - calc_financials(p)[0]
    def c_profit_lower(p): return calc_financials(p)[0]
    def c_sat_lower(p): return -objective(p) - 0.6

    bounds = [(sc * 0.95, bp * 1.3) for bp, sc in zip(service_prices_base[:5], service_costs_base[:5])]

    try:
        result = differential_evolution(
            objective, bounds,
            constraints=(NonlinearConstraint(c_profit_upper, 0, np.inf),
                        NonlinearConstraint(c_profit_lower, 0, np.inf),
                        NonlinearConstraint(c_sat_lower, 0, np.inf)),
            maxiter=500, popsize=30, seed=42, polish=True, disp=False
        )
        opt_prices = np.append(result.x, 0.0)
        pr, ar, asub, adc, profit = calc_financials(result.x)
        return opt_prices, -result.fun, pr, ar, asub, adc, profit
    except Exception:
        return service_prices_base.copy(), 0.85, 0.0, 0, 0, 0, 0

# ============================================================
# 场景定义
# ============================================================
# 题目Q4.1要求三个参数变化场景（分号分隔）：
# 场景1：老人增长率8%、自理→半失能5.5%、半失能→失能9.5%（三项组合）
# 场景2：日固定管理成本+20%
# 场景3：总建设预算调整为140万元
scenarios = {
    '基准方案': {'d': 0.05, 'r': 0.07, 'alpha': 0.045, 'beta': 0.10,
                'op_cost_mult': 1.0, 'budget': 120},
    '场景1：老人增长率+转移率调整': {'d': 0.05, 'r': 0.08, 'alpha': 0.055, 'beta': 0.095,
                              'op_cost_mult': 1.0, 'budget': 120},
    '场景2：日管理成本+20%': {'d': 0.05, 'r': 0.07, 'alpha': 0.045, 'beta': 0.10,
                          'op_cost_mult': 1.2, 'budget': 120},
    '场景3：预算140万': {'d': 0.05, 'r': 0.07, 'alpha': 0.045, 'beta': 0.10,
                       'op_cost_mult': 1.0, 'budget': 140},
}

print("=" * 70)
print("问题4：灵敏度分析与方案比较")
print("=" * 70)

all_results = {}

for scenario_name, params in scenarios.items():
    print(f"\n{'='*60}")
    print(f"  {scenario_name}")
    print(f"{'='*60}")

    t0 = time.time()

    # Q1: 人口预测
    S5_s, H5_s, D5_s = predict_population(params['d'], params['r'], params['alpha'], params['beta'])
    elderly_total_s = S5_s + H5_s + D5_s
    constrained_demand_s, _ = compute_constrained_demand(S5_s, H5_s, D5_s)

    total_elderly_s = int(elderly_total_s.sum())
    total_daily = constrained_demand_s.sum() / 30
    print(f"  第5年末总老人数: {total_elderly_s}")
    print(f"  总日需求(约束后): {total_daily:.0f} 人次/日")

    # Q2: GA选址
    daily_op_cost_s = daily_op_cost_base * params['op_cost_mult']
    budget_s = params['budget']

    fit, cov, avg_sat, cost, n_stations, details = run_ga(
        constrained_demand_s, elderly_total_s, budget_s, daily_op_cost_s
    )

    print(f"  选址结果: {n_stations}个站点, 成本={cost:.0f}万, 覆盖率={cov*100:.1f}%, 满意度={avg_sat:.4f}")

    # Q3: 定价优化（DE寻价 + 不动点S2核算利润）
    station_config_s = details['station_sizes']
    assignment_s = details['assignment']

    total_subsidy = 0.0
    total_profit = 0.0
    station_prices = {}
    station_pr = {}

    for idx, sz in station_config_s:
        assigned = [k for k, si in assignment_s.items() if si == idx]
        # DE寻优（内部用近似S2，快速找到价格方向）
        opt_prices, _, _, _, _, _, _ = optimize_pricing_for_station(
            idx, sz, assigned, constrained_demand_s, daily_op_cost_s
        )
        station_prices[idx] = opt_prices

        # 用不动点S2精确核算利润（与独立Q3一致）
        op_annual = daily_op_cost_s[sz-1] * 365
        dep_annual = build_costs[sz-1] * 10000 / depreciation_years
        fixed_cost = op_annual + dep_annual
        cap_t = monthly_capacity_arr[sz-1]
        prices = opt_prices.copy()

        # 不动点S2迭代
        raw_load = sum(constrained_demand_s[k, :].sum() for k in assigned)
        s2_val = calc_utilization_satisfaction(min(raw_load / cap_t, 1.0) if cap_t > 0 else 0.1)
        for _ in range(30):
            eff_all = 0.0
            for kk in assigned:
                kk_d = constrained_demand_s[kk, :]; kk_tot = kk_d.sum()
                kk_S1 = calc_distance_satisfaction(dist_matrix[kk, idx])
                kk_rat = prices / (service_prices_base + 1e-10)
                kk_wS3 = np.sum(kk_d * np.array([calc_price_satisfaction(p) for p in kk_rat])) / kk_tot if kk_tot > 0 else 1.0
                kk_S = np.clip(0.2 * kk_S1 + 0.3 * s2_val + 0.5 * kk_wS3, 0.6, 1.0)
                eff_all += kk_tot * kk_S
            u_new = eff_all / cap_t if cap_t > 0 else 0
            s2_new = calc_utilization_satisfaction(min(u_new, 1.0))
            if abs(s2_new - s2_val) < 0.001: break
            s2_val = s2_new

        # 精确核算
        total_m_rev = 0.0; total_m_cost = 0.0; total_m_sub = 0.0
        for k in assigned:
            kd = constrained_demand_s[k, :]
            S_k = np.clip(0.2 * calc_distance_satisfaction(dist_matrix[k, idx]) + 0.3 * s2_val + 0.5 * 1.0, 0.6, 1.0)
            for si in range(6):
                eff = kd[si] * S_k
                total_m_rev += eff * prices[si]
                total_m_cost += eff * service_costs_base[si]
                if si < 5: total_m_sub += eff * 2
        m_sub = min(total_m_sub, daily_subsidy_caps[sz] * 30)
        a_rev = total_m_rev * 12; a_sub = m_sub * 12; a_cost = total_m_cost * 12
        a_profit = a_rev + a_sub - a_cost - op_annual - dep_annual
        prate = a_profit / fixed_cost * 100

        # 后修正：微负利润上调价格
        corr = 0
        while a_profit < 0 and corr < 5:
            scale = 1.0 + (-a_profit + 1) / max(a_rev + a_sub, 1)
            prices = np.minimum(prices * scale, service_prices_base * 1.3)
            # 重算S2 + 财务
            s2_c = calc_utilization_satisfaction(min(raw_load / cap_t, 1.0) if cap_t > 0 else 0.1)
            for _ in range(20):
                eff_c = 0.0
                for kk in assigned:
                    kk_d = constrained_demand_s[kk, :]; kk_t = kk_d.sum()
                    kk_wS3 = np.sum(kk_d * np.array([calc_price_satisfaction(p) for p in (prices / (service_prices_base + 1e-10))])) / kk_t if kk_t > 0 else 1.0
                    kk_S = np.clip(0.2 * calc_distance_satisfaction(dist_matrix[kk, idx]) + 0.3 * s2_c + 0.5 * kk_wS3, 0.6, 1.0)
                    eff_c += kk_t * kk_S
                u_c = eff_c / cap_t if cap_t > 0 else 0; s2_c_new = calc_utilization_satisfaction(min(u_c, 1.0))
                if abs(s2_c_new - s2_c) < 0.001: break
                s2_c = s2_c_new
            total_m_rev = 0.0; total_m_cost = 0.0; total_m_sub = 0.0
            for k in assigned:
                kd = constrained_demand_s[k, :]
                S_k = np.clip(0.2 * calc_distance_satisfaction(dist_matrix[k, idx]) + 0.3 * s2_c + 0.5 * 1.0, 0.6, 1.0)
                for si in range(6):
                    eff = kd[si] * S_k
                    total_m_rev += eff * prices[si]; total_m_cost += eff * service_costs_base[si]
                    if si < 5: total_m_sub += eff * 2
            m_sub = min(total_m_sub, daily_subsidy_caps[sz] * 30)
            a_rev = total_m_rev * 12; a_sub = m_sub * 12; a_cost = total_m_cost * 12
            a_profit = a_rev + a_sub - a_cost - op_annual - dep_annual
            prate = a_profit / fixed_cost * 100
            corr += 1

        station_pr[idx] = {'profit_rate': prate, 'annual_revenue': a_rev,
                           'annual_subsidy': a_sub, 'annual_profit': a_profit}
        total_subsidy += a_sub
        total_profit += a_profit

    # 社区满意度（使用不动点迭代S2，与独立Q3一致）
    community_sat = np.zeros(N)
    for idx, sz in station_config_s:
        assigned = [k for k, si in assignment_s.items() if si == idx]
        if not assigned: continue
        prices = station_prices[idx]
        cap_t = monthly_capacity_arr[sz - 1]
        # 初始S2基于负载估计
        raw_load = sum(constrained_demand_s[k, :].sum() for k in assigned)
        station_S2 = calc_utilization_satisfaction(min(raw_load / cap_t, 1.0) if cap_t > 0 else 0.1)
        # 不动点迭代
        for _ in range(30):
            total_eff = 0.0
            for kk in assigned:
                kk_d = constrained_demand_s[kk, :]; kk_tot = kk_d.sum()
                kk_S1 = calc_distance_satisfaction(dist_matrix[kk, idx])
                kk_ratios = prices / (service_prices_base + 1e-10)
                kk_S3_per = np.array([calc_price_satisfaction(pr) for pr in kk_ratios])
                kk_wS3 = np.sum(kk_d * kk_S3_per) / kk_tot if kk_tot > 0 else 1.0
                kk_S = np.clip(0.2 * kk_S1 + 0.3 * station_S2 + 0.5 * kk_wS3, 0.6, 1.0)
                total_eff += kk_tot * kk_S
            util_new = total_eff / cap_t if cap_t > 0 else 0
            S2_new = calc_utilization_satisfaction(min(util_new, 1.0))
            if abs(S2_new - station_S2) < 0.001: break
            station_S2 = S2_new
        for k in assigned:
            d = dist_matrix[k, idx]
            S1 = calc_distance_satisfaction(d)
            k_demand = constrained_demand_s[k, :]
            kk_ratios = prices / (service_prices_base + 1e-10)
            kk_S3_per = np.array([calc_price_satisfaction(pr) for pr in kk_ratios])
            total_d = k_demand.sum()
            w_S3 = np.sum(k_demand * kk_S3_per) / total_d if total_d > 0 else 1.0
            community_sat[k] = np.clip(0.2 * S1 + 0.3 * station_S2 + 0.5 * w_S3, 0.6, 1.0)

    avg_community_sat = np.mean(community_sat[community_sat > 0]) if any(community_sat > 0) else 0

    elapsed = time.time() - t0
    print(f"  定价后满意度: {avg_community_sat:.4f}")
    print(f"  政府年补贴总额: {total_subsidy/10000:.1f}万元")
    print(f"  年总利润: {total_profit/10000:.1f}万元")
    print(f"  用时: {elapsed:.1f}s")

    all_results[scenario_name] = {
        'total_elderly': total_elderly_s,
        'daily_demand': total_daily,
        'n_stations': n_stations,
        'total_cost': cost,
        'coverage': cov,
        'q2_satisfaction': avg_sat,
        'q3_satisfaction': avg_community_sat,
        'total_subsidy': total_subsidy,
        'total_profit': total_profit,
        'station_config': station_config_s,
        'assignment': assignment_s,
        'station_prices': station_prices,
        'station_pr': station_pr,
        'station_count': len(station_config_s),
        'sizes_summary': [size_names[sz] for _, sz in station_config_s],
    }

# ============================================================
# 结果汇总与比较
# ============================================================
print("\n" + "=" * 70)
print("4.2 方案比较分析")
print("=" * 70)

comparison = []
for name, r in all_results.items():
    comparison.append({
        '场景': name,
        '第5年老人总数': r['total_elderly'],
        '日需求(人次)': f"{r['daily_demand']:.0f}",
        '站点数': r['n_stations'],
        '建设成本(万)': f"{r['total_cost']:.0f}",
        '覆盖率': f"{r['coverage']*100:.1f}%",
        'Q2满意度': f"{r['q2_satisfaction']:.4f}",
        '定价后满意度': f"{r['q3_satisfaction']:.4f}",
        '年补贴(万)': f"{r['total_subsidy']/10000:.1f}",
        '年利润(万)': f"{r['total_profit']/10000:.1f}",
        '站点配置': ', '.join(r['sizes_summary']),
    })

comp_df = pd.DataFrame(comparison)
print("\n方案对比表：")
for c in comparison:
    print(f"\n{c['场景']}:")
    print(f"  老人数={c['第5年老人总数']}, 日需求={c['日需求(人次)']}人次, "
          f"站点={c['站点数']}({c['站点配置']}), 成本={c['建设成本(万)']}万")
    print(f"  覆盖率={c['覆盖率']}, 满意度(Q2)={c['Q2满意度']}, 满意度(Q3)={c['定价后满意度']}")
    print(f"  年补贴={c['年补贴(万)']}万, 年利润={c['年利润(万)']}万")

# ============================================================
# 可视化
# ============================================================
# ============================================================
# 可视化（美化升级版，文件名与原版一致）
# ============================================================
print("\n生成美化版可视化图表...")

# ========== 全局样式 ==========
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'Arial'],
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'axes.edgecolor': '#777777',
    'axes.linewidth': 0.8,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'legend.fontsize': 9,
    'figure.facecolor': 'white',
})

# 统一低饱和学术色板
COLORS = {
    'blue':   '#3A6B8C',
    'red':    '#C44E52',
    'orange': '#D48E3C',
    'green':  '#4A8C7D',
    'purple': '#735D78',
    'gray':   '#666666',
}

# ===== 动态获取场景名，保留原逻辑 =====
scenario_names = list(all_results.keys())
n_scenarios = len(scenario_names)

# 生成短标签（用于x轴，避免过长换行）
# 如果你的原始键名是 "基准方案" "场景1\n增长率+转移" 这类，可以直接使用原短标签逻辑
# 这里用原方案中的短标签生成方式，并去除换行符
short_labels = []
for s in scenario_names:
    if '基准' in s:
        short_labels.append('基准')
    elif '场景1' in s:
        short_labels.append('场景1')
    elif '场景2' in s:
        short_labels.append('场景2')
    elif '场景3' in s:
        short_labels.append('场景3')
    else:
        short_labels.append(s[:5])  # 兜底截断

# ===== 数据提取 =====
coverage_vals = [all_results[s]['coverage'] * 100 for s in scenario_names]
sat_q2_vals = [all_results[s]['q2_satisfaction'] for s in scenario_names]
sat_q3_vals = [all_results[s]['q3_satisfaction'] for s in scenario_names]
cost_vals = [all_results[s]['total_cost'] for s in scenario_names]
subsidy_vals = [all_results[s]['total_subsidy'] / 10000 for s in scenario_names]
profit_vals = [all_results[s]['total_profit'] / 10000 for s in scenario_names]

# =============================================
# 图1：覆盖率与满意度对比 (原文件名)
# =============================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig1.subplots_adjust(wspace=0.35)

x = np.arange(n_scenarios)
width = 0.35

# 左：覆盖率柱状图 + 双轴满意度
bars = ax1.bar(x, coverage_vals, width, color=COLORS['blue'], alpha=0.9,
               edgecolor='white', linewidth=0.5, label='覆盖率 (%)')
ax1_twin = ax1.twinx()
line1, = ax1_twin.plot(x, sat_q2_vals, 'D-', color=COLORS['red'],
                       linewidth=2.2, markersize=9, label='满意度 Q2')
line2, = ax1_twin.plot(x, sat_q3_vals, 's--', color=COLORS['orange'],
                       linewidth=2.2, markersize=9, label='满意度 Q3')

# 数据标签
for bar, val in zip(bars, coverage_vals):
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', fontsize=9, color=COLORS['blue'])
for i, (q2, q3) in enumerate(zip(sat_q2_vals, sat_q3_vals)):
    ax1_twin.text(x[i], q2 , f'{q2:.3f}', ha='center', fontsize=8, color="#F2A9A9")
    ax1_twin.text(x[i], q3 , f'{q3:.3f}', ha='center', fontsize=8, color="#F2E2AC")

ax1.set_xticks(x)
ax1.set_xticklabels(short_labels)
ax1.set_ylabel('覆盖率 (%)', color=COLORS['blue'])
ax1_twin.set_ylabel('满意度', color=COLORS['red'])
ax1.set_title('覆盖率与满意度双维对比', fontweight='bold', pad=12)

# 固定双轴范围，确保标签在可视区内
ax1.set_ylim(0, max(coverage_vals) * 1.15)
all_sat = sat_q2_vals + sat_q3_vals
ax1_twin.set_ylim(min(all_sat) * 0.92, max(all_sat) * 1.08)

# 合并图例，放在右下角
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1_twin.legend(lines1 + lines2, labels1 + labels2, loc='lower right',
                frameon=True, fancybox=True, framealpha=0.9, edgecolor='#cccccc')
ax1.grid(True, axis='y', linestyle=':', alpha=0.4)


# 右：成本补贴水平条形图
y_pos = np.arange(n_scenarios)
bar_h = 0.25
ax2.barh(y_pos + bar_h, cost_vals, bar_h, color=COLORS['blue'], alpha=0.9, label='建设成本(万)')
ax2.barh(y_pos, subsidy_vals, bar_h, color=COLORS['orange'], alpha=0.9, label='年补贴(万)')
ax2.barh(y_pos - bar_h, profit_vals, bar_h, color=COLORS['green'], alpha=0.9, label='年利润(万)')

for i, (c, s, p) in enumerate(zip(cost_vals, subsidy_vals, profit_vals)):
    ax2.text(c + 1, y_pos[i] + bar_h, f'{c:.0f}', va='center', fontsize=8, color=COLORS['blue'])
    ax2.text(s + 0.3, y_pos[i], f'{s:.1f}', va='center', fontsize=8, color=COLORS['orange'])
    ax2.text(p + 0.3, y_pos[i] - bar_h, f'{p:.1f}', va='center', fontsize=8, color=COLORS['green'])

ax2.set_yticks(y_pos)
ax2.set_yticklabels(short_labels)
ax2.set_xlabel('金额 (万元)')
ax2.set_title('成本补贴与利润结构', fontweight='bold', pad=12)
ax2.legend(loc='lower right', frameon=True, fancybox=True)
ax2.grid(True, axis='x', linestyle=':', alpha=0.4)

plt.savefig('figures/问题4_灵敏度对比.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题4_灵敏度对比.png")

# =============================================
# 图2：站点配置 + 敏感性雷达图 (原文件名)
# =============================================
fig2 = plt.figure(figsize=(14, 6))
ax_left = fig2.add_subplot(1, 2, 1)

size_colors = {'大型': COLORS['red'], '中型': COLORS['orange'], '小型': COLORS['blue']}
size_order = ['大型', '中型', '小型']

for i, sname in enumerate(scenario_names):
    r = all_results[sname]
    sizes_count = {'小型':0, '中型':0, '大型':0}
    for sz in r['sizes_summary']:
        sizes_count[sz] = sizes_count.get(sz, 0) + 1

    left = 0
    for size in size_order:
        cnt = sizes_count[size]
        if cnt > 0:
            ax_left.barh(i, cnt, 0.6, left=left, color=size_colors[size],
                        alpha=0.9, edgecolor='white', linewidth=0.5,
                        label=size if i == 0 else '')
            left += cnt
    ax_left.text(left + 0.1, i, str(r['n_stations']), va='center',
                 fontweight='bold', fontsize=11, color='#333333')

ax_left.set_yticks(np.arange(n_scenarios))
ax_left.set_yticklabels(short_labels)
ax_left.set_xlabel('站点数量')
ax_left.set_title('站点规模构成', fontweight='bold', pad=12)
ax_left.legend(loc='lower right', ncol=3, frameon=True, fancybox=True)
ax_left.set_xlim(0, max([all_results[s]['n_stations'] for s in scenario_names]) + 1.5)
ax_left.grid(True, axis='x', linestyle=':', alpha=0.4)

# 右侧雷达图
ax_right = fig2.add_subplot(1, 2, 2, projection='polar')

metrics = ['老人数', '覆盖率', 'Q3满意度', '建设成本', '年补贴', '年利润']
n_metrics = len(metrics)
angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
angles += angles[:1]

# 自动识别基准方案（通常是第一个或包含"基准"的键）
base_key = [s for s in scenario_names if '基准' in s][0]
base = all_results[base_key]

scene_styles = [
    (COLORS['red'], '--'),
    (COLORS['orange'], '-.'),
    (COLORS['blue'], ':')
]

scene_idx = 0
for sname in scenario_names:
    if sname == base_key:
        continue
    r = all_results[sname]
    changes = [
        (r['total_elderly'] / base['total_elderly'] - 1) * 100,
        (r['coverage'] / base['coverage'] - 1) * 100,
        (r['q3_satisfaction'] / base['q3_satisfaction'] - 1) * 100,
        (r['total_cost'] / base['total_cost'] - 1) * 100 if base['total_cost'] > 0 else 0,
        (r['total_subsidy'] / base['total_subsidy'] - 1) * 100 if base['total_subsidy'] > 0 else 0,
        (r['total_profit'] / base['total_profit'] - 1) * 100 if base['total_profit'] != 0 else 0,
    ]
    values = changes + changes[:1]
    color, ls = scene_styles[scene_idx]
    label = short_labels[scenario_names.index(sname)]  # 使用对应的短标签
    ax_right.fill(angles, values, alpha=0.05, color=color)
    ax_right.plot(angles, values, 'o-', linewidth=2, linestyle=ls, color=color,
                  markersize=7, label=label)
    for ang, val in zip(angles, values):
        if abs(val) > 1:
            ax_right.text(ang, val + (3 if val>0 else -5), f'{val:.0f}%',
                          ha='center', fontsize=7, color=color)
    scene_idx += 1

ax_right.plot(angles, [0]*(n_metrics+1), color='gray', linewidth=0.8, linestyle='-', alpha=0.4)
ax_right.set_xticks(angles[:-1])
ax_right.set_xticklabels(metrics, fontsize=9)
ax_right.set_yticklabels([])
ax_right.set_title('参数敏感性雷达图\n(相对基准变化率)', fontweight='bold', pad=20, color='#333333')
ax_right.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=True, fancybox=True)
ax_right.grid(True, linestyle=':', alpha=0.4)

plt.tight_layout()
plt.savefig('figures/问题4_站点配置与敏感性.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题4_站点配置与敏感性.png")

# =============================================
# 额外添加的综合看板图（新文件）
# =============================================
fig3, axes = plt.subplots(2, 3, figsize=(16, 8))
# 用 subplots_adjust 手动控制间距，避免 tight_layout 计算溢出
fig3.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.08,
                     wspace=0.3, hspace=0.4)
fig3.suptitle('各场景关键指标相对基准变化率', fontsize=14, fontweight='bold')

metric_names = ['老人数', '覆盖率', 'Q3满意度', '建设成本', '年补贴', '年利润']
base_vals = [
    base['total_elderly'], base['coverage']*100, base['q3_satisfaction'],
    base['total_cost'], base['total_subsidy']/10000, base['total_profit']/10000
]

for idx, (ax, mname) in enumerate(zip(axes.flatten(), metric_names)):
    changes = []
    for sname in scenario_names:
        if sname == base_key:
            continue
        r = all_results[sname]
        vals = [
            r['total_elderly'], r['coverage']*100, r['q3_satisfaction'],
            r['total_cost'], r['total_subsidy']/10000, r['total_profit']/10000
        ]
        val = vals[idx]
        if base_vals[idx] != 0:
            ch = (val / base_vals[idx] - 1) * 100
        else:
            ch = 0
        changes.append(ch)

    x = np.arange(len(changes))
    bars = ax.bar(x, changes, color=[COLORS['red'], COLORS['orange'], COLORS['blue']],
                  alpha=0.85, edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels[scenario_names.index(s)] for s in scenario_names if s != base_key])
    ax.set_title(mname, fontweight='bold')
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.grid(True, axis='y', linestyle=':', alpha=0.4)
    for bar, ch in zip(bars, changes):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + (1 if ch>=0 else -1),
                f'{ch:.1f}%', ha='center', fontsize=8)

# 保存时不使用 bbox_inches='tight'，避免后端溢出
plt.savefig('figures/问题4_综合指标变化率看板.png', dpi=300)
plt.close()
print("  [OK] 额外添加：figures/问题4_综合指标变化率看板.png")
# ============================================================
# 保存结果
# ============================================================
comp_df.to_csv('results/问题4_方案对比.csv', index=False, encoding='utf-8-sig')
print("\n[OK] results/问题4_方案对比.csv")

with open('results/问题4_详细结果.txt', 'w', encoding='utf-8') as f:
    f.write("问题4：灵敏度分析与方案比较 - 详细结果\n")
    f.write("=" * 70 + "\n\n")
    for sname in scenario_names:
        r = all_results[sname]
        f.write(f"\n{sname}：\n")
        f.write(f"  第5年末总老人数: {r['total_elderly']}\n")
        f.write(f"  日需求: {r['daily_demand']:.0f} 人次\n")
        f.write(f"  站点数: {r['n_stations']}, 配置: {', '.join(r['sizes_summary'])}\n")
        f.write(f"  建设成本: {r['total_cost']:.0f}万\n")
        f.write(f"  覆盖率: {r['coverage']*100:.1f}%\n")
        f.write(f"  Q2满意度: {r['q2_satisfaction']:.4f}\n")
        f.write(f"  Q3满意度: {r['q3_satisfaction']:.4f}\n")
        f.write(f"  年补贴: {r['total_subsidy']/10000:.1f}万\n")
        f.write(f"  年利润: {r['total_profit']/10000:.1f}万\n")

    f.write("\n\n4.3 模型在实际推广中的不确定因素与应对策略：\n\n")
    f.write("1. 人口老龄化的非线性加速：当前模型假设线性增长率，但实际可能因\n")
    f.write("   政策变化（如延迟退休）、迁移等因素呈非线性变化。\n")
    f.write("   应对：引入情景分析方法，考虑高/中/低三种人口增长情景。\n\n")
    f.write("2. 土地使用与规划审批的不确定性：服务站选址可能受限于土地用途管制、\n")
    f.write("   社区反对、规划调整等因素，最优选址可能无法落地。\n")
    f.write("   应对：提供备选选址方案列表，增加选址的灵活性和鲁棒性。\n\n")
    f.write("3. 劳动力供给与成本波动：护理人员短缺和工资上涨可能显著改变\n")
    f.write("   运营成本结构，影响服务站的财务可持续性。\n")
    f.write("   应对：在成本模型中引入劳动力成本弹性系数，定期更新。\n\n")
    f.write("4. 技术替代效应：远程医疗、智能养老设备等技术进步可能改变\n")
    f.write("   服务需求结构，减少对某些现场服务的依赖。\n")
    f.write("   应对：建立动态调整机制，根据技术发展调整服务组合。\n\n")
    f.write("5. 政策补贴的可持续性：政府补贴的持续性和规模受财政状况影响，\n")
    f.write("   长期依赖补贴的模式存在政策风险。\n")
    f.write("   应对：设计渐进式补贴退出机制，逐步提高服务定价市场化程度。\n")

print("[OK] results/问题4_详细结果.txt")

print("\n" + "=" * 70)
print("问题4求解完成！")
print("=" * 70)
