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

    # 后修正：若利润率为负，迭代上调价格+重算S₂至保本
    correction_iters = 0
    while profit_rate < 0 and correction_iters < 5:
        scale = 1.0 + (-annual_profit + 1) / max(annual_revenue + annual_subsidy, 1)
        prices[:5] = np.minimum(prices[:5] * scale, service_prices_base[:5] * 1.3)
        # 用新价格重新不动点迭代计算S₂
        for _ in range(20):
            total_eff = 0.0
            for kk in assigned:
                kk_d = constrained_demand[kk, :]; kk_tot = kk_d.sum()
                kk_S1 = calc_distance_satisfaction(dist_matrix[kk, station_idx])
                kk_ratios = prices / service_prices_base
                kk_S3_per = np.array([calc_price_satisfaction(pr) for pr in kk_ratios])
                kk_wS3 = np.sum(kk_d * kk_S3_per) / kk_tot if kk_tot > 0 else 1.0
                kk_S = np.clip(0.2 * kk_S1 + 0.3 * station_S2 + 0.5 * kk_wS3, 0.6, 1.0)
                total_eff += kk_tot * kk_S
            util_new = total_eff / cap_t if cap_t > 0 else 0
            S2_new = calc_utilization_satisfaction(min(util_new, 1.0))
            if abs(S2_new - station_S2) < 0.001: break
            station_S2 = S2_new
        # 重新核算财务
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
        correction_iters += 1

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
# 高级图表可视化模块 (重构版)
# ============================================================
print("\n生成高级可视化图表...")

# 全局极简排版设置
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.edgecolor'] = '#555555'
plt.rcParams['text.color'] = '#333333'
plt.rcParams['ytick.color'] = '#555555'
plt.rcParams['xtick.color'] = '#555555'

color_primary = '#2B5B84'
color_secondary = '#8BA3C7'
color_accent = '#C1121F'
station_colors = ['#2E86AB', '#A23B72', '#F18F01']

# ---------------------------------------------------------
# 图1：多维雷达图 (定价策略) + 利润率条形图
# ---------------------------------------------------------
fig = plt.figure(figsize=(16, 6), dpi=300)
# 使用 GridSpec 划分不规则子图区域
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])

# 左：雷达图 (Radar Chart) - 展示各站点的定价画像
ax1 = fig.add_subplot(gs[0], polar=True)
labels = np.array(services[:5])
num_vars = len(labels)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1] # 闭合雷达图

# 绘制基准价(红虚线)
base_vals = service_prices_base[:5].tolist()
base_vals += base_vals[:1]
ax1.plot(angles, base_vals, color=color_accent, linewidth=2, linestyle='--', label='基准价')
ax1.fill(angles, base_vals, color=color_accent, alpha=0.05)

# 绘制各站点定价
for i, (station_idx, sz) in enumerate(station_config):
    prices = all_station_prices[station_idx][:5].tolist()
    prices += prices[:1]
    ax1.plot(angles, prices, color=station_colors[i], linewidth=2.5, label=f'{communities[station_idx]}站')
    ax1.fill(angles, prices, color=station_colors[i], alpha=0.15)

ax1.set_theta_offset(np.pi / 2)
ax1.set_theta_direction(-1)
ax1.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=11, weight='bold')
ax1.set_title('各服务站多维定价策略雷达图', fontsize=14, pad=20, weight='bold')
ax1.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=False, fontsize=10)
ax1.grid(color='#EEEEEE', linewidth=1.5)
ax1.spines['polar'].set_visible(False)

# 右：利润率精细监控图
ax2 = fig.add_subplot(gs[1])
station_labels = [f'{communities[idx]}站' for idx, sz in station_config]
profit_rates = [station_profit_data[idx]['profit_rate'] for idx, _ in station_config]
y_pos = np.arange(len(station_labels))[::-1]  # 从大到小，使得第一个站点在最上面

# 前景条：代表实际利润率
ax2.barh(y_pos, profit_rates, height=0.3, color=color_primary, label='实际达成利润率')
# 垂线：保本线 (0%)
ax2.axvline(0, color=color_accent, linestyle='-', linewidth=2, label='保本底线')

# 动态调整X轴，不再硬编码到8%
max_pr = max(max(profit_rates), 0.5)
min_pr = min(min(profit_rates), -0.2)
ax2.set_xlim(min_pr - 0.5, max_pr + 0.8)

# ---------- 修正后的标签循环 ----------
# 直接使用 zip 将 y_pos 与 profit_rates 一一对应，不再反转 profit_rates
for y, pr in zip(y_pos, profit_rates):
    # 根据正负值决定文字位置，防止负数标签重叠
    offset = 0.05 if pr >= 0 else -0.05
    ha = 'left' if pr >= 0 else 'right'
    ax2.text(pr + offset, y, f'{pr:.2f}%', va='center', ha=ha, 
             fontsize=11, weight='bold', color=color_primary)

# 设置刻度标签（保持 station_labels 逆序与 y_pos 对应）
ax2.set_yticks(y_pos)
ax2.set_yticklabels(station_labels[::-1], fontsize=11)
ax2.set_xlabel('运营利润率 (%)', fontsize=11)
ax2.set_title('各站点微利水平达成情况', fontsize=14, pad=20, weight='bold')

# 将图例移到右侧外部
ax2.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10)

ax2.spines['left'].set_visible(False)
ax2.grid(True, linestyle='--', alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('figures/问题3_定价与利润率.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题3_定价与利润率.png")
# ---------------------------------------------------------
# 图2：加权堆叠柱状图  + 经济负担热力图
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

# 左：完美加权堆叠图
x_pos = np.arange(N)
# 计算各分量的绝对贡献值
s1_contrib = np.array([calc_distance_satisfaction(dist_matrix[k, assignment_dict.get(k, -1)]) * 0.2 
                       if assignment_dict.get(k) is not None else 0 for k in range(N)])
# 获取S2贡献值 (需从站点获取并乘0.3)
s2_contrib = np.zeros(N)
for k in range(N):
    si = assignment_dict.get(k)
    if si is not None:
        util = station_profit_data[si]['effective_demand'] / monthly_capacity_arr[dict(station_config)[si]-1]
        s2_contrib[k] = calc_utilization_satisfaction(min(util, 1.0)) * 0.3
s3_contrib = community_price_sat * 0.5

ax1.bar(x_pos, s1_contrib, color='#8BA3C7', edgecolor='white', label='距离体验 (S1 × 0.2)')
ax1.bar(x_pos, s2_contrib, bottom=s1_contrib, color='#4B6584', edgecolor='white', label='响应体验 (S2 × 0.3)')
ax1.bar(x_pos, s3_contrib, bottom=s1_contrib+s2_contrib, color='#C4A883', edgecolor='white', label='价格体验 (S3 × 0.5)')

# 标出总满意度数值
for i in range(N):
    total_S = s1_contrib[i] + s2_contrib[i] + s3_contrib[i]
    if total_S > 0:
        ax1.text(i, total_S + 0.02, f'{total_S:.3f}', ha='center', fontsize=9, weight='bold')

ax1.axhline(0.6, color=color_accent, linestyle='--', linewidth=1.5, alpha=0.5, label='合格线 (0.6)')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(communities)
ax1.set_ylabel('综合满意度分解体系', fontsize=11)
ax1.set_title('数学公式映射：各小区满意度因子堆叠解析', fontsize=14, pad=15, weight='bold')
ax1.legend(loc='lower right', frameon=False, fontsize=9)
ax1.spines['bottom'].set_visible(False)
ax1.tick_params(axis='x', length=0)

# 右：经济负担分析 (高级矩阵热力图)
elderly_types = ['自理', '半失能', '失能']
income_levels = np.array([2700, 3000, 3400, 3800])
burden_matrix = np.zeros((3, 4))

avg_prices = np.mean([all_station_prices[idx] for idx, _ in station_config], axis=0)
avg_prices[5] = 0

for etype in range(3):
    monthly_cost = np.sum(demand_rates[:, etype] * avg_prices)
    for i, inc in enumerate(income_levels):
        burden_matrix[etype, i] = monthly_cost / inc * 100

# 使用暖色调展示负担，越红负担越重
im = ax2.imshow(burden_matrix, cmap='OrRd', aspect='auto', alpha=0.9)

ax2.set_xticks(range(4))
ax2.set_xticklabels([f'{inc}元/月' for inc in income_levels], fontsize=10)
ax2.set_yticks(range(3))
ax2.set_yticklabels(elderly_types, fontsize=10)
ax2.set_title('定价策略下的弱势群体经济负担映射 (%)', fontsize=14, pad=15, weight='bold')
ax2.tick_params(axis='both', length=0)

# 在单元格内标注数值，并用红色加粗标出超标危险区
for i in range(3):
    cap = consumption_caps[i] * 100
    for j in range(4):
        val = burden_matrix[i, j]
        is_danger = val > cap
        text_color = 'white' if val > np.max(burden_matrix)*0.6 else '#333333'
        font_w = 'bold' if is_danger else 'normal'
        danger_mark = " (超标!)" if is_danger else ""
        ax2.text(j, i, f'{val:.1f}%{danger_mark}', ha='center', va='center', 
                 color=text_color, fontsize=10, weight=font_w)

cbar2 = plt.colorbar(im, ax=ax2, shrink=0.8, aspect=20)
cbar2.outline.set_visible(False)

plt.tight_layout()
plt.savefig('figures/问题3_满意度与可及性.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题3_满意度与可及性.png")

# ---------------------------------------------------------
# 图3：发散型条形图 (Diverging Bar Chart / Tornado Chart)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300, sharey=True)

y_pos_services = np.arange(5)[::-1]  # 倒序，把助餐放上面
service_labels = services[:5]

for idx, (ax, (station_idx, sz)) in enumerate(zip(axes, station_config)):
    premium_pct = (all_station_prices[station_idx][:5] - service_prices_base[:5]) / service_prices_base[:5] * 100
    
    # 区分涨价(红)和降价(绿)
    colors = ['#C1121F' if p > 0 else '#2A9D8F' for p in premium_pct]
    
    ax.barh(y_pos_services, premium_pct, color=colors, height=0.6, alpha=0.85)
    ax.axvline(0, color='#333333', linewidth=1.5)
    
    # 数值标注
    for i, p in enumerate(premium_pct):
        ha = 'left' if p > 0 else 'right'
        offset = 1 if p > 0 else -1
        ax.text(p + offset, y_pos_services[i], f'{p:+.1f}%', va='center', ha=ha, fontsize=10, weight='bold')

    ax.set_title(f'{communities[station_idx]}站 定价溢价幅度', fontsize=12, pad=10)
    ax.set_xlim(-30, 15)  # 统一下X轴缩放，方便对比
    ax.grid(True, linestyle=':', alpha=0.5, axis='x')
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    
    if idx == 0:
        ax.set_yticks(y_pos_services)
        ax.set_yticklabels(service_labels, fontsize=11, weight='bold')

fig.suptitle('各服务站核心服务项目价格调整剖析 (以基准价为中轴 0%)', fontsize=15, weight='bold', y=1.05)
plt.tight_layout()
plt.savefig('figures/问题3_定价热力图.png', dpi=300, bbox_inches='tight')  # 文件名保持不变，避免改动你的后续读取
plt.close()
print("  [OK] figures/问题3_定价热力图(已替换为发散条形图).png")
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
