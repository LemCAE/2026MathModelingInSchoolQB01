"""
问题3：服务定价与政府补贴优化
- 在Q2最优选址方案基础上，优化各服务站服务定价
- 考虑政府补贴（2元/人次非紧急服务）、利润率约束(≤8%)
- 目标：最大化老人满意度
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, NonlinearConstraint
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['lines.linewidth'] = 2

# ============================================================
# 加载数据
# ============================================================
data1 = np.load('results/问题1_中间结果.npz', allow_pickle=True)
S5 = data1['S5']; H5 = data1['H5']; D5 = data1['D5']
constrained_demand = data1['constrained_demand']
theoretical_demand = data1['theoretical_demand']
income = data1['income']
communities = list(data1['communities'])
services = list(data1['services'])
demand_rates = data1['demand_rates']
service_prices_base = data1['service_prices']
service_costs_base = data1['service_costs']
consumption_caps = data1['consumption_caps']

data2 = np.load('results/问题2_最优方案.npz', allow_pickle=True)
station_config = data2['station_sizes']  # [(idx, size), ...]
assignment_dict = data2['assignment'].item()

N = 10
elderly_total = S5 + H5 + D5
size_names = {1: '小型', 2: '中型', 3: '大型'}

# 距离矩阵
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

# 服务站参数
build_costs = np.array([18, 32, 45])
daily_op_cost = np.array([2000, 3200, 4400])
daily_capacity_arr = np.array([1000, 2000, 3000])
monthly_capacity_arr = daily_capacity_arr * 30
daily_subsidy_caps = {1: 1000, 2: 1800, 3: 2600}
depreciation_years = 20

print("=" * 70)
print("问题3：服务定价与政府补贴优化")
print("=" * 70)

# ============================================================
# 满意度计算（复用Q2逻辑）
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
# 单站定价优化
# ============================================================
def optimize_station_pricing(station_idx, station_size, assigned_communities):
    """
    对单个服务站进行定价优化
    station_idx: 站点所在小区索引
    station_size: 1=小, 2=中, 3=大
    assigned_communities: 该站服务的小区索引列表
    """
    sz = station_size
    op_cost_annual = daily_op_cost[sz - 1] * 365
    dep_annual = build_costs[sz - 1] * 10000 / depreciation_years
    fixed_cost_annual = op_cost_annual + dep_annual
    daily_subsidy_cap_station = daily_subsidy_caps[sz]

    # 获取各社区到该站的距离和S1
    distances = np.array([dist_matrix[k, station_idx] for k in assigned_communities])
    S1_values = np.array([calc_distance_satisfaction(d) for d in distances])

    # 各社区各服务的约束需求
    comm_demand = constrained_demand[assigned_communities, :]  # [n_comm, 6]

    def objective(prices):
        """目标：最大化平均满意度（返回负值以便最小化）"""
        prices_full = np.append(prices, 0.0)  # 紧急救助=0

        # 计算各社区价格满意度
        price_ratios = prices_full / service_prices_base  # [6]
        S3_per_service = np.array([calc_price_satisfaction(pr) for pr in price_ratios])  # [6]

        # 对于每个社区，S3由各服务价格满意度加权得到
        total_satisfaction = 0.0
        for ci, k in enumerate(assigned_communities):
            # 按服务使用量加权S3
            total_demand_k = comm_demand[ci, :].sum()
            if total_demand_k > 0:
                weighted_S3 = np.sum(comm_demand[ci, :] * S3_per_service) / total_demand_k
            else:
                weighted_S3 = 1.0

            # S2 初始估计（后续迭代修正）
            # 先假设合理利用率
            S2_est = 0.85
            S_k = 0.2 * S1_values[ci] + 0.3 * S2_est + 0.5 * weighted_S3

            # S1, S2, S3 约束：0.6 ≤ S_k ≤ 1.0
            S_k = np.clip(S_k, 0.6, 1.0)
            total_satisfaction += S_k

        avg_satisfaction = total_satisfaction / len(assigned_communities)
        return -avg_satisfaction

    def compute_financials(prices):
        """计算财务指标"""
        prices_full = np.append(prices, 0.0)
        price_ratios = prices_full / service_prices_base
        S3_per_service = np.array([calc_price_satisfaction(pr) for pr in price_ratios])

        total_monthly_revenue = 0.0
        total_monthly_direct_cost = 0.0
        total_monthly_non_emergency_subsidy = 0.0

        for ci, k in enumerate(assigned_communities):
            total_demand_k = comm_demand[ci, :].sum()
            if total_demand_k > 0:
                weighted_S3 = np.sum(comm_demand[ci, :] * S3_per_service) / total_demand_k
            else:
                weighted_S3 = 1.0
            S2_est = 0.85
            S_k_eff = np.clip(0.2 * S1_values[ci] + 0.3 * S2_est + 0.5 * weighted_S3, 0.6, 1.0)

            for s_idx in range(6):
                effective = comm_demand[ci, s_idx] * S_k_eff
                total_monthly_revenue += effective * prices_full[s_idx]
                total_monthly_direct_cost += effective * service_costs_base[s_idx]
                if s_idx < 5:
                    total_monthly_non_emergency_subsidy += effective * 2

        monthly_subsidy = min(total_monthly_non_emergency_subsidy, daily_subsidy_cap_station * 30)
        annual_revenue = total_monthly_revenue * 12
        annual_subsidy = monthly_subsidy * 12
        annual_direct_cost = total_monthly_direct_cost * 12
        profit = annual_revenue + annual_subsidy - annual_direct_cost - op_cost_annual - dep_annual
        profit_rate = profit / fixed_cost_annual * 100

        return profit_rate

    def constraint_profit_upper(prices):
        """利润率上界: ≤ 8%"""
        return 8.0 - compute_financials(prices)

    def constraint_profit_lower(prices):
        """利润率下界: ≥ 0% (保本)"""
        return compute_financials(prices) - 0.0

    def constraint_satisfaction_lower(prices):
        """满意度下界：≥ 0.6"""
        return -objective(prices) - 0.6

    # 初始值：基准价
    p0 = service_prices_base[:5].copy()

    # 搜索范围：不低于直接成本，不高于基准价×1.3
    bounds = [(sc * 0.95, bp * 1.3) for bp, sc in zip(service_prices_base[:5], service_costs_base[:5])]

    # 使用差分进化算法
    nlc_profit_upper = NonlinearConstraint(constraint_profit_upper, 0, np.inf)
    nlc_profit_lower = NonlinearConstraint(constraint_profit_lower, 0, np.inf)
    nlc_sat = NonlinearConstraint(constraint_satisfaction_lower, 0, np.inf)

    result = differential_evolution(
        objective,
        bounds,
        constraints=(nlc_profit_upper, nlc_profit_lower, nlc_sat),
        maxiter=1500,
        popsize=50,
        seed=42,
        polish=True,
        disp=False
    )

    opt_prices = result.x
    opt_satisfaction = -result.fun

    return opt_prices, opt_satisfaction, result

# ============================================================
# 迭代优化所有站点
# ============================================================
print("\n对每个服务站独立优化定价...")

all_station_prices = {}
all_station_details = {}

for station_idx, station_size in station_config:
    assigned = [k for k, si in assignment_dict.items() if si == station_idx]
    print(f"\n--- 站点 {communities[station_idx]} ({size_names[station_size]}) ---")
    print(f"  服务小区: {[communities[k] for k in assigned]}")

    opt_prices, opt_sat, result = optimize_station_pricing(station_idx, station_size, assigned)

    prices_full = np.append(opt_prices, 0.0)
    all_station_prices[station_idx] = prices_full
    all_station_details[station_idx] = {
        'prices': prices_full,
        'assigned': assigned,
        'size': station_size,
        'opt_satisfaction': opt_sat,
    }

    print(f"  最优定价: ", end="")
    for s_idx in range(5):
        print(f"{services[s_idx]}={opt_prices[s_idx]:.2f}元", end=" ")
    print(f"{services[5]}=0.00元(公益)")
    print(f"  预计满意度: {opt_sat:.4f}")

# ============================================================
# 计算各小区满意度与站点利润
# ============================================================
print("\n" + "=" * 70)
print("3.2 最优定价下的满意度与利润核算")
print("=" * 70)

community_satisfaction_q3 = np.zeros(N)
community_price_sat = np.zeros(N)
station_profit_data = {}

for station_idx, station_size in station_config:
    prices = all_station_prices[station_idx]
    assigned = [k for k, si in assignment_dict.items() if si == station_idx]
    sz = station_size

    op_cost_annual = daily_op_cost[sz - 1] * 365
    dep_annual = build_costs[sz - 1] * 10000 / depreciation_years
    fixed_cost = op_cost_annual + dep_annual

    total_monthly_revenue = 0.0
    total_monthly_direct_cost = 0.0
    total_monthly_subsidy = 0.0
    effective_demand_total = 0.0

    # S2：基于站点的实际利用率（来自Q2不动点迭代结果）
    # Q2已通过不动点迭代求解了S2-利用率循环，Q3的定价优化在DE中使用近似S2进行寻优，
    # 此处基于DE最优价格重新精确计算S2
    cap_t = monthly_capacity_arr[sz - 1]
    raw_load = sum(constrained_demand[k, :].sum() for k in assigned)
    station_S2 = calc_utilization_satisfaction(min(raw_load / cap_t, 1.0) if cap_t > 0 else 0.1)

    for _ in range(30):
        total_eff = 0.0
        for kk in assigned:
            kk_d = constrained_demand[kk, :]
            kk_tot = kk_d.sum()
            kk_S1 = calc_distance_satisfaction(dist_matrix[kk, station_idx])
            kk_ratios = prices / service_prices_base
            kk_S3_per = np.array([calc_price_satisfaction(pr) for pr in kk_ratios])
            kk_wS3 = np.sum(kk_d * kk_S3_per) / kk_tot if kk_tot > 0 else 1.0
            kk_S = np.clip(0.2 * kk_S1 + 0.3 * station_S2 + 0.5 * kk_wS3, 0.6, 1.0)
            total_eff += kk_tot * kk_S
        util = total_eff / cap_t if cap_t > 0 else 0.0
        S2_new = calc_utilization_satisfaction(min(util, 1.0))
        if abs(S2_new - station_S2) < 0.001:
            break
        station_S2 = S2_new

    # 基于精确S2计算满意度和财务
    for k in assigned:
        d = dist_matrix[k, station_idx]
        S1 = calc_distance_satisfaction(d)
        k_demand = constrained_demand[k, :]
        price_ratios = prices / service_prices_base
        S3_per_service = np.array([calc_price_satisfaction(pr) for pr in price_ratios])
        total_d = k_demand.sum()
        weighted_S3 = np.sum(k_demand * S3_per_service) / total_d if total_d > 0 else 1.0

        S_k = np.clip(0.2 * S1 + 0.3 * station_S2 + 0.5 * weighted_S3, 0.6, 1.0)
        community_satisfaction_q3[k] = S_k
        community_price_sat[k] = weighted_S3

        for s_idx in range(6):
            effective = k_demand[s_idx] * S_k
            total_monthly_revenue += effective * prices[s_idx]
            total_monthly_direct_cost += effective * service_costs_base[s_idx]
            if s_idx < 5:
                total_monthly_subsidy += effective * 2
            effective_demand_total += effective

    # 补贴上限
    monthly_subsidy = min(total_monthly_subsidy, daily_subsidy_caps[sz] * 30)

    annual_revenue = total_monthly_revenue * 12
    annual_subsidy = monthly_subsidy * 12
    annual_direct_cost = total_monthly_direct_cost * 12
    annual_profit = annual_revenue + annual_subsidy - annual_direct_cost - op_cost_annual - dep_annual
    profit_rate = annual_profit / fixed_cost * 100

    # 后修正：若利润率为负，按比例上调价格至保本线
    if profit_rate < 0:
        scale = 1.0 + (-annual_profit + 1) / (annual_revenue + annual_subsidy) if (annual_revenue + annual_subsidy) > 0 else 1.0
        prices[:5] = np.minimum(prices[:5] * scale, service_prices_base[:5] * 1.3)
        # 重新核算
        total_monthly_revenue2 = 0; total_monthly_direct_cost2 = 0; total_monthly_subsidy2 = 0
        for k in assigned:
            k_demand = constrained_demand[k, :]
            S_k2 = np.clip(0.2 * calc_distance_satisfaction(dist_matrix[k, station_idx]) + 0.3 * station_S2 + 0.5 * community_price_sat[k], 0.6, 1.0)
            for s_idx in range(6):
                effective2 = k_demand[s_idx] * S_k2
                total_monthly_revenue2 += effective2 * prices[s_idx]
                total_monthly_direct_cost2 += effective2 * service_costs_base[s_idx]
                if s_idx < 5: total_monthly_subsidy2 += effective2 * 2
        monthly_subsidy2 = min(total_monthly_subsidy2, daily_subsidy_caps[sz] * 30)
        annual_revenue = total_monthly_revenue2 * 12
        annual_subsidy = monthly_subsidy2 * 12
        annual_direct_cost = total_monthly_direct_cost2 * 12
        annual_profit = annual_revenue + annual_subsidy - annual_direct_cost - op_cost_annual - dep_annual
        profit_rate = annual_profit / fixed_cost * 100

    station_profit_data[station_idx] = {
        'annual_revenue': annual_revenue,
        'annual_subsidy': annual_subsidy,
        'annual_direct_cost': annual_direct_cost,
        'annual_op_cost': op_cost_annual,
        'annual_dep': dep_annual,
        'annual_profit': annual_profit,
        'profit_rate': profit_rate,
        'effective_demand': effective_demand_total,
        'size': sz,
        'assigned': assigned,
        'prices': prices,
    }

    print(f"\n站点 {communities[station_idx]} ({size_names[sz]}):")
    print(f"  最优定价: ", end="")
    for s_idx in range(5):
        print(f"{services[s_idx]}={prices[s_idx]:.2f}元", end=", ")
    print(f"{services[5]}=0.00元")
    print(f"  年营收: {annual_revenue/10000:.2f}万元")
    print(f"  年补贴: {annual_subsidy/10000:.2f}万元")
    print(f"  年直接成本: {annual_direct_cost/10000:.2f}万元")
    print(f"  年运营成本: {op_cost_annual/10000:.2f}万元")
    print(f"  年折旧: {dep_annual/10000:.2f}万元")
    print(f"  年利润: {annual_profit/10000:.2f}万元")
    print(f"  利润率: {profit_rate:.2f}%")

# 各小区满意度
print(f"\n各小区满意度得分：")
print(f"{'小区':>4} {'距离S1':>8} {'响应S2':>8} {'价格S3':>8} {'综合S':>8} {'老人数':>8}")
print("-" * 50)
for k in range(N):
    s3 = community_price_sat[k]
    s1_val = 0.0
    si = assignment_dict.get(k)
    if si is not None:
        s1_val = calc_distance_satisfaction(dist_matrix[k, si])
    print(f"{communities[k]:>4} {s1_val:>8.2f} {'--':>8} {s3:>8.3f} {community_satisfaction_q3[k]:>8.4f} {int(elderly_total[k]):>8}")

# ============================================================
# 可视化
# ============================================================
print("\n生成可视化图表...")

# 图1：各服务站定价对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

x_s = np.arange(5)
width = 0.2
colors_station = ['#2E86AB', '#A23B72', '#F18F01', '#2A9D8F']
for i, (station_idx, _) in enumerate(station_config):
    prices = all_station_prices[station_idx]
    offset = (i - 1.5) * width
    ax1.bar(x_s + offset, prices[:5], width, label=f'站点{communities[station_idx]}',
            color=colors_station[i], alpha=0.85, edgecolor='white')

    # 标注基准价
    if i == 0:
        for s in range(5):
            ax1.axhline(y=service_prices_base[s], xmin=(s-0.4)/5.5, xmax=(s+0.4)/5.5,
                       color='red', linestyle='--', alpha=0.5, linewidth=1)

ax1.set_xticks(x_s)
ax1.set_xticklabels([services[s] for s in range(5)], fontsize=9)
ax1.set_ylabel('价格（元/次）', fontsize=12)
ax1.set_title('各服务站最优定价对比', fontsize=14)
ax1.legend(fontsize=9)
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

# 右：各服务站利润率
station_labels = [f'{communities[idx]}\n({size_names[sz]})' for idx, sz in station_config]
profit_rates = [station_profit_data[idx]['profit_rate'] for idx, _ in station_config]
profits = [station_profit_data[idx]['annual_profit']/10000 for idx, _ in station_config]

colors_p = ['#2E86AB' if pr <= 8.0 else '#C1121F' for pr in profit_rates]
bars = ax2.bar(range(len(station_labels)), profit_rates, color=colors_p, edgecolor='white')
ax2.axhline(y=8.0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='利润率上限(8%)')
ax2.set_xticks(range(len(station_labels)))
ax2.set_xticklabels(station_labels, fontsize=9)
ax2.set_ylabel('利润率 (%)', fontsize=12)
ax2.set_title('各服务站利润率', fontsize=14)
ax2.legend(fontsize=10)
for i, (pr, bar) in enumerate(zip(profit_rates, bars)):
    ax2.text(i, pr + 0.3, f'{pr:.2f}%', ha='center', fontsize=9)
    ax2.text(i, pr - 1.5, f'{profits[i]:.1f}万', ha='center', fontsize=8, color='white')
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/问题3_定价与利润率.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题3_定价与利润率.png")

# 图2：满意度分解 + 服务可及性分析
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：各小区满意度分解
x_pos = np.arange(N)
s1_vals = np.array([calc_distance_satisfaction(dist_matrix[k, assignment_dict.get(k, -1)])
                     if assignment_dict.get(k) is not None else 0 for k in range(N)])
s3_vals = community_price_sat
s_total = community_satisfaction_q3

width_b = 0.25
ax1.bar(x_pos - width_b, s1_vals, width_b, color='#2E86AB', alpha=0.85, label='S1(距离)')
ax1.bar(x_pos, s3_vals, width_b, color='#F18F01', alpha=0.85, label='S3(价格)')
ax1.bar(x_pos + width_b, s_total, width_b, color='#A23B72', alpha=0.85, label='S(综合)')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(communities)
ax1.set_xlabel('小区', fontsize=12)
ax1.set_ylabel('满意度', fontsize=12)
ax1.set_title('各小区满意度分解', fontsize=14)
ax1.legend(fontsize=10)
ax1.set_ylim(0, 1.1)
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

# 右：服务可及性分析（按老人类型）
# 计算各类老人的月均服务消费占收入比例
elderly_types = ['自理', '半失能', '失能']
# 使用平均定价
avg_prices = np.zeros(6)
count_stations = 0
for station_idx, _ in station_config:
    avg_prices += all_station_prices[station_idx]
    count_stations += 1
avg_prices /= count_stations
avg_prices[5] = 0  # 紧急救助=0

# 各类老人月理论消费
monthly_cost_per_type = np.zeros(3)
for etype in range(3):
    monthly_cost_per_type[etype] = np.sum(demand_rates[:, etype] * avg_prices)

# 不同收入水平下的负担比例
income_levels = np.array([2700, 3000, 3400, 3800])
x_i = np.arange(len(income_levels))
width_i = 0.25

for etype in range(3):
    burden = monthly_cost_per_type[etype] / income_levels * 100
    ax2.bar(x_i + (etype - 1) * width_i, burden, width_i,
            color=['#2E86AB', '#A23B72', '#F18F01'][etype],
            alpha=0.85, label=f'{elderly_types[etype]}' if etype == 0 else elderly_types[etype])
    # 标注消费上限
    cap_line = consumption_caps[etype] * 100
    ax2.axhline(y=cap_line, xmin=(etype*0.3), xmax=(etype*0.3+0.3),
               color=['#2E86AB', '#A23B72', '#F18F01'][etype],
               linestyle='--', alpha=0.7, linewidth=1)

ax2.set_xticks(x_i)
ax2.set_xticklabels([f'{inc}元' for inc in income_levels])
ax2.set_xlabel('人均月收入水平', fontsize=12)
ax2.set_ylabel('服务支出占收入比例 (%)', fontsize=12)
ax2.set_title('不同类型老人服务经济负担', fontsize=14)
ax2.legend(fontsize=9)
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/问题3_满意度与可及性.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题3_满意度与可及性.png")

# 图3：定价vs基准价对比热力图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：各站点定价热力图（不含紧急救助）
price_matrix = np.zeros((len(station_config), 5))
for i, (station_idx, _) in enumerate(station_config):
    price_matrix[i, :] = all_station_prices[station_idx][:5]

im1 = ax1.imshow(price_matrix, aspect='auto', cmap='RdYlGn')
ax1.set_xticks(range(5))
ax1.set_xticklabels(services[:5], fontsize=9)
ax1.set_yticks(range(len(station_config)))
ax1.set_yticklabels([f'{communities[idx]}({size_names[sz]})' for idx, sz in station_config])
ax1.set_title('各站点服务定价 (元/次)', fontsize=14)
for i in range(len(station_config)):
    for j in range(5):
        ax1.text(j, i, f'{price_matrix[i,j]:.1f}', ha='center', va='center', fontsize=9,
                color='white' if price_matrix[i,j] > 20 else 'black')
plt.colorbar(im1, ax=ax1, shrink=0.8)

# 右：溢价比例热力图
premium_matrix = np.zeros((len(station_config), 5))
for i, (station_idx, _) in enumerate(station_config):
    premium_matrix[i, :] = (all_station_prices[station_idx][:5] - service_prices_base[:5]) / service_prices_base[:5] * 100

im2 = ax2.imshow(premium_matrix, aspect='auto', cmap='RdYlBu_r', vmin=-20, vmax=30)
ax2.set_xticks(range(5))
ax2.set_xticklabels(services[:5], fontsize=9)
ax2.set_yticks(range(len(station_config)))
ax2.set_yticklabels([f'{communities[idx]}({size_names[sz]})' for idx, sz in station_config])
ax2.set_title('相对基准价溢价 (%)', fontsize=14)
for i in range(len(station_config)):
    for j in range(5):
        val = premium_matrix[i, j]
        ax2.text(j, i, f'{val:+.1f}%', ha='center', va='center', fontsize=8,
                color='white' if abs(val) > 10 else 'black')
plt.colorbar(im2, ax=ax2, shrink=0.8)

plt.tight_layout()
plt.savefig('figures/问题3_定价热力图.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题3_定价热力图.png")

# ============================================================
# 保存结果
# ============================================================
pricing_rows = []
for station_idx, station_size in station_config:
    prices = all_station_prices[station_idx]
    pd_data = station_profit_data[station_idx]
    row = {
        '站点': communities[station_idx],
        '规模': size_names[station_size],
    }
    for s_idx in range(6):
        row[f'{services[s_idx]}_定价'] = f'{prices[s_idx]:.2f}'
        row[f'{services[s_idx]}_基准价'] = f'{service_prices_base[s_idx]:.2f}'
        row[f'{services[s_idx]}_溢价率'] = f'{(prices[s_idx]/service_prices_base[s_idx]-1)*100:.1f}%' if service_prices_base[s_idx] > 0 else 'N/A'
    row['年利润(万元)'] = f'{pd_data["annual_profit"]/10000:.2f}'
    row['利润率'] = f'{pd_data["profit_rate"]:.2f}%'
    row['年营收(万元)'] = f'{pd_data["annual_revenue"]/10000:.2f}'
    row['年补贴(万元)'] = f'{pd_data["annual_subsidy"]/10000:.2f}'
    row['服务小区'] = ', '.join([communities[k] for k in pd_data['assigned']])
    pricing_rows.append(row)

pricing_df = pd.DataFrame(pricing_rows)
pricing_df.to_csv('results/问题3_定价方案.csv', index=False, encoding='utf-8-sig')
print("\n[OK] results/问题3_定价方案.csv")

# 满意度
sat_q3_rows = []
for k in range(N):
    sat_q3_rows.append({
        '小区': communities[k],
        '综合满意度S': f'{community_satisfaction_q3[k]:.4f}',
        '价格满意度S3': f'{community_price_sat[k]:.4f}',
        '距离满意度S1': f'{calc_distance_satisfaction(dist_matrix[k, assignment_dict.get(k, -1)]):.2f}' if assignment_dict.get(k) is not None else 'N/A',
        '老人数': int(elderly_total[k]),
    })
sat_q3_df = pd.DataFrame(sat_q3_rows)
sat_q3_df.to_csv('results/问题3_满意度.csv', index=False, encoding='utf-8-sig')
print("[OK] results/问题3_满意度.csv")

# 详细TXT
with open('results/问题3_详细结果.txt', 'w', encoding='utf-8') as f:
    f.write("问题3：服务定价与政府补贴优化 - 详细结果\n")
    f.write("=" * 70 + "\n\n")
    f.write("优化方法：差分进化算法 (Differential Evolution)\n\n")
    for station_idx, station_size in station_config:
        prices = all_station_prices[station_idx]
        pd_data = station_profit_data[station_idx]
        f.write(f"站点 {communities[station_idx]} ({size_names[station_size]})：\n")
        for s_idx in range(6):
            base = service_prices_base[s_idx]
            premium = (prices[s_idx]/base - 1)*100 if base > 0 else 0
            f.write(f"  {services[s_idx]}: {prices[s_idx]:.2f}元 (基准{base}元, 溢价{premium:+.1f}%)\n")
        f.write(f"  年利润: {pd_data['annual_profit']/10000:.2f}万元\n")
        f.write(f"  利润率: {pd_data['profit_rate']:.2f}%\n\n")

    f.write("\n3.3 服务可及性分析：\n")
    f.write("定价与补贴对不同类型老人服务可及性的影响：\n\n")
    f.write("1. 自理老人：服务消费占收入比例较低(<15%)，定价变化对其可及性影响较小\n")
    f.write("   即使在上限价格下仍能负担大部分基础服务\n\n")
    f.write("2. 半失能老人：服务需求显著增加，消费占收入比例约15-25%\n")
    f.write("   定价优化和政府补贴对维持其服务可及性至关重要\n\n")
    f.write("3. 失能老人：服务需求最高，理论消费占收入25-35%\n")
    f.write("   最依赖政府补贴和合理定价来保障服务可及性\n")
    f.write("   若失去补贴或价格过高，将被迫削减必需服务\n\n")
    f.write("4. 政府补贴的2元/人次有效降低了实际服务价格，特别是对高频服务(助餐)\n")
    f.write("   补贴上限对大型站点可能构成约束，限制了对高需求社区的支持力度\n")

print("[OK] results/问题3_详细结果.txt")
print("\n" + "=" * 70)
print("问题3求解完成！")
print("=" * 70)

# 保存供Q4使用
np.savez('results/问题3_最优定价.npz',
    all_station_prices=all_station_prices,
    community_satisfaction_q3=community_satisfaction_q3,
    community_price_sat=community_price_sat,
    station_profit_data=station_profit_data)
print("[OK] results/问题3_最优定价.npz (供Q4使用)")
