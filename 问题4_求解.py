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

    # Q3: 定价优化
    station_config_s = details['station_sizes']
    assignment_s = details['assignment']

    total_subsidy = 0.0
    total_profit = 0.0
    station_prices = {}
    station_pr = {}

    for idx, sz in station_config_s:
        assigned = [k for k, si in assignment_s.items() if si == idx]
        opt_prices, opt_sat, pr, ar, asub, adc, profit = optimize_pricing_for_station(
            idx, sz, assigned, constrained_demand_s, daily_op_cost_s
        )
        station_prices[idx] = opt_prices
        station_pr[idx] = {'profit_rate': pr, 'annual_revenue': ar,
                           'annual_subsidy': asub, 'annual_profit': profit}
        total_subsidy += asub
        total_profit += profit

    # 社区满意度
    community_sat = np.zeros(N)
    for k in range(N):
        si = assignment_s.get(k)
        if si is not None:
            d = dist_matrix[k, si]
            S1 = calc_distance_satisfaction(d)
            prices = station_prices[si]
            price_ratios = prices / (service_prices_base + 1e-10)
            S3_per_service = np.array([calc_price_satisfaction(pr) for pr in price_ratios])
            k_demand = constrained_demand_s[k, :]
            total_d = k_demand.sum()
            w_S3 = np.sum(k_demand * S3_per_service) / total_d if total_d > 0 else 1.0
            community_sat[k] = np.clip(0.2 * S1 + 0.3 * 0.85 + 0.5 * w_S3, 0.6, 1.0)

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
print("\n生成可视化图表...")

scenario_names = list(all_results.keys())
n_scenarios = len(scenario_names)

# 图1：覆盖率与满意度对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

x_s = np.arange(n_scenarios)
coverage_vals = [all_results[s]['coverage'] * 100 for s in scenario_names]
sat_q2_vals = [all_results[s]['q2_satisfaction'] for s in scenario_names]
sat_q3_vals = [all_results[s]['q3_satisfaction'] for s in scenario_names]

width = 0.3
ax1.bar(x_s - width/2, coverage_vals, width, color='#2E86AB', alpha=0.85, label='覆盖率(%)')
ax1_twin = ax1.twinx()
ax1_twin.plot(x_s, sat_q2_vals, 'o-', color='#C1121F', linewidth=2.5, markersize=10, label='满意度(Q2)')
ax1_twin.plot(x_s, sat_q3_vals, 's--', color='#F18F01', linewidth=2.5, markersize=10, label='满意度(Q3)')

ax1.set_xticks(x_s)
short_labels = ['基准', '场景1\n增长率+转移', '场景2\n成本+20%', '场景3\n预算140']
ax1.set_xticklabels(short_labels, fontsize=8)
ax1.set_ylabel('覆盖率 (%)', fontsize=12, color='#2E86AB')
ax1_twin.set_ylabel('满意度', fontsize=12, color='#C1121F')
ax1.set_title('各场景覆盖率与满意度', fontsize=14)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1_twin.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='lower right')
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

# 右：成本与补贴
cost_vals = [all_results[s]['total_cost'] for s in scenario_names]
subsidy_vals = [all_results[s]['total_subsidy'] / 10000 for s in scenario_names]
profit_vals = [all_results[s]['total_profit'] / 10000 for s in scenario_names]

ax2.bar(x_s - width, cost_vals, width, color='#2E86AB', alpha=0.85, label='建设成本(万)')
ax2.bar(x_s, subsidy_vals, width, color='#F18F01', alpha=0.85, label='年补贴(万)')
ax2.bar(x_s + width, profit_vals, width, color='#2A9D8F', alpha=0.85, label='年利润(万)')
ax2.set_xticks(x_s)
ax2.set_xticklabels(short_labels, fontsize=8)
ax2.set_ylabel('金额 (万元)', fontsize=12)
ax2.set_title('各场景成本与补贴对比', fontsize=14)
ax2.legend(fontsize=9)
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/问题4_灵敏度对比.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题4_灵敏度对比.png")

# 图2：站点配置变化 + 参数敏感性雷达图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：各场景站点数量与规模
for i, sname in enumerate(scenario_names):
    r = all_results[sname]
    sizes_count = {'小型': 0, '中型': 0, '大型': 0}
    for sz_name in r['sizes_summary']:
        sizes_count[sz_name] = sizes_count.get(sz_name, 0) + 1
    bottom = 0
    for sz_label, color in [('大型', '#C1121F'), ('中型', '#F18F01'), ('小型', '#2E86AB')]:
        count = sizes_count.get(sz_label, 0)
        if count > 0:
            ax1.bar(i, count, 0.5, bottom=bottom, color=color, alpha=0.85, label=sz_label if i == 0 else '')
            bottom += count
    ax1.text(i, bottom + 0.1, f'{r["n_stations"]}', ha='center', fontsize=11, fontweight='bold')

ax1.set_xticks(x_s)
ax1.set_xticklabels(short_labels, fontsize=8)
ax1.set_ylabel('站点数量', fontsize=12)
ax1.set_title('各场景站点配置', fontsize=14)
ax1.legend(fontsize=10)
ax1.set_ylim(0, 8)
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

# 右：关键指标相对变化率（雷达图数据）
# 计算各场景相对基准的变化率
base = all_results['基准方案']
metrics_labels = ['老人数', '覆盖率', 'Q3满意度', '建设成本', '年补贴', '年利润']
n_metrics = len(metrics_labels)

for i, sname in enumerate(scenario_names[1:], 1):
    r = all_results[sname]
    changes = [
        (r['total_elderly'] / base['total_elderly'] - 1) * 100,
        (r['coverage'] / base['coverage'] - 1) * 100,
        (r['q3_satisfaction'] / base['q3_satisfaction'] - 1) * 100,
        (r['total_cost'] / base['total_cost'] - 1) * 100 if base['total_cost'] > 0 else 0,
        (r['total_subsidy'] / base['total_subsidy'] - 1) * 100 if base['total_subsidy'] > 0 else 0,
        (r['total_profit'] / base['total_profit'] - 1) * 100 if base['total_profit'] != 0 else 0,
    ]
    short_sname = ['场景1:增长率+转移', '场景2:成本+20%', '场景3:预算140'][i-1]
    ax2.plot(range(n_metrics), changes, 'o-', linewidth=2, markersize=8, label=short_sname)

ax2.set_xticks(range(n_metrics))
ax2.set_xticklabels(metrics_labels, fontsize=9)
ax2.set_ylabel('相对基准变化率 (%)', fontsize=12)
ax2.set_title('参数敏感性分析', fontsize=14)
ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
ax2.legend(fontsize=9)
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('figures/问题4_站点配置与敏感性.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题4_站点配置与敏感性.png")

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
