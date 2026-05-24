"""
问题2：服务站选址与规模优化
- 多目标0-1整数规划设施选址模型
- 使用遗传算法(GA)求解
- 目标：在预算≤120万约束下，最大化服务覆盖率和服务满意度
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import warnings
import time
from multiprocessing import Pool, cpu_count
from functools import partial
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['lines.linewidth'] = 2

# ============================================================
# 加载Q1结果
# ============================================================
data = np.load('results/问题1_中间结果.npz', allow_pickle=True)
S5 = data['S5']
H5 = data['H5']
D5 = data['D5']
constrained_demand = data['constrained_demand']
theoretical_demand = data['theoretical_demand']
income = data['income']
communities = list(data['communities'])
services = list(data['services'])
demand_rates = data['demand_rates']
service_prices = data['service_prices']
service_costs = data['service_costs']

N = 10  # 小区数量
elderly_total = S5 + H5 + D5  # [N]
total_elderly_sum = np.sum(elderly_total)

print("=" * 70)
print("问题2：服务站选址与规模优化")
print("=" * 70)
print(f"\n第5年末总老人数：{int(total_elderly_sum)} 人")

# ============================================================
# 参数设置
# ============================================================
# 距离矩阵（米）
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

# 服务站参数 [small, medium, large]
build_costs = np.array([18, 32, 45])      # 万元
daily_op_cost = np.array([2000, 3200, 4400])  # 元/日
daily_capacity = np.array([1000, 2000, 3000])  # 人次/日
monthly_capacity = daily_capacity * 30          # 人次/月
depreciation_years = 20

BUDGET = 120  # 万元
SERVICE_RADIUS = 1000  # 米

# 每日需求（月需求/30）
daily_demand = constrained_demand.sum(axis=1) / 30  # [N]

print(f"总日需求（约束后）：{np.sum(daily_demand):.0f} 人次/日")
print(f"预算上限：{BUDGET} 万元")

# ============================================================
# 满意度计算函数
# ============================================================
def calc_distance_satisfaction(dist):
    """S1: 距离满意度"""
    if dist <= 300:
        return 1.00
    elif dist <= 500:
        return 0.90
    elif dist <= 650:
        return 0.75
    elif dist <= 1000:
        return 0.60
    else:
        return 0.0  # 超出有效半径

def calc_utilization_satisfaction(util_rate):
    """S2: 服务响应满意度（利用率）"""
    if util_rate <= 0.60:
        return 1.00
    elif util_rate <= 0.75:
        return 0.93
    elif util_rate <= 0.85:
        return 0.85
    elif util_rate <= 0.95:
        return 0.72
    elif util_rate <= 1.00:
        return 0.60
    else:
        return 0.40  # 超负荷运行

def calc_price_satisfaction(price_ratio):
    """S3: 价格满意度（基准价=1.0 for Q2）"""
    if price_ratio <= 1.00:
        return 1.00
    elif price_ratio <= 1.10:
        return 0.90
    elif price_ratio <= 1.20:
        return 0.75
    else:
        return 0.60

def calc_overall_satisfaction(dist, util_rate, price_ratio=1.0):
    """综合满意度 S = 0.2*S1 + 0.3*S2 + 0.5*S3"""
    s1 = calc_distance_satisfaction(dist)
    s2 = calc_utilization_satisfaction(util_rate)
    s3 = calc_price_satisfaction(price_ratio)
    return 0.2 * s1 + 0.3 * s2 + 0.5 * s3

# ============================================================
# 满意度驱动的不动点迭代分配
# ============================================================
def assign_by_satisfaction(station_sizes, constrained_demand):
    """
    基于满意度的分配：每个小区选择满意度最高的可达站点。
    满意度包含S2（依赖利用率），S2又依赖有效需求（依赖满意度）。
    通过不动点迭代求解该循环依赖。

    station_sizes: [(community_idx, size)] 站点列表
    constrained_demand: [N, 6] 各小区各服务需求
    返回: (assignment, station_load, station_util, community_satisfaction, covered_elderly)
    """
    if len(station_sizes) == 0:
        return {}, {}, {}, np.zeros(N), 0.0

    station_cap = {}       # {si: monthly_capacity}
    station_size_map = {}  # {si: size}
    for idx, sz in station_sizes:
        station_cap[idx] = monthly_capacity[sz - 1]
        station_size_map[idx] = sz

    # 每小区月总需求
    comm_monthly_total = constrained_demand.sum(axis=1)  # [N]

    # Step 1: 初始化 S2 = 1.0 (假设低负载)
    S2_values = {si: 1.0 for si, _ in station_sizes}
    prev_assignment = {}

    MAX_ITER = 30
    for iteration in range(MAX_ITER):
        # Step 2: 每个社区选满意度最高的可达站点
        assignment = {}
        station_load_raw = {si: 0.0 for si, _ in station_sizes}

        for k in range(N):
            best_si = None
            best_s = -1.0
            for si, _ in station_sizes:
                d = dist_matrix[k, si]
                if d > SERVICE_RADIUS:
                    continue
                s1 = calc_distance_satisfaction(d)
                s2 = S2_values[si]
                s = 0.2 * s1 + 0.3 * s2 + 0.5 * 1.0  # S3=1.0 in Q2
                if s > best_s:
                    best_s = s
                    best_si = si

            if best_si is not None:
                assignment[k] = best_si
                station_load_raw[best_si] += comm_monthly_total[k]

        # Step 3: 计算有效服务量 = 需求 × 满意度
        # (题目定义: 实际有效服务人次 = 理论需求人次 × 服务满意度)
        station_effective = {si: 0.0 for si, _ in station_sizes}
        S_full = np.zeros(N)

        for k, si in assignment.items():
            d = dist_matrix[k, si]
            s1 = calc_distance_satisfaction(d)
            s2 = S2_values[si]
            s = 0.2 * s1 + 0.3 * s2 + 0.5 * 1.0
            s = np.clip(s, 0.6, 1.0)
            S_full[k] = s
            station_effective[si] += comm_monthly_total[k] * s

        # Step 4: 计算利用率并更新 S2
        new_S2_values = {}
        for si, _ in station_sizes:
            util = station_effective[si] / station_cap[si] if station_cap[si] > 0 else 0.0
            new_S2_values[si] = calc_utilization_satisfaction(util)

        # Step 5: 检查收敛
        if assignment == prev_assignment:
            break
        prev_assignment = assignment.copy()
        S2_values = new_S2_values.copy()

    # 最终计算：覆盖率和满意度
    # (使用收敛后的S2重新精确计算)
    community_satisfaction = np.zeros(N)
    covered_elderly = 0.0

    for k in range(N):
        si = assignment.get(k)
        if si is not None:
            d = dist_matrix[k, si]
            s1 = calc_distance_satisfaction(d)
            s2 = new_S2_values[si]
            s = 0.2 * s1 + 0.3 * s2 + 0.5 * 1.0
            s = np.clip(s, 0.6, 1.0)
            community_satisfaction[k] = s
            covered_elderly += elderly_total[k]
        else:
            community_satisfaction[k] = 0.0

    # 最终利用率
    station_util = {}
    for si, _ in station_sizes:
        station_util[si] = station_effective[si] / station_cap[si] if station_cap[si] > 0 else 0.0

    return assignment, station_effective, station_util, community_satisfaction, covered_elderly

# ============================================================
# 适应度评估函数
# ============================================================
def evaluate_fitness(chromosome, constrained_demand, elderly_total):
    """
    评估染色体适应度（满意度驱动的不动点迭代分配）
    """
    total_cost = 0
    station_sizes = []
    for k in range(N):
        sz = chromosome[k]
        if sz > 0:
            total_cost += build_costs[sz - 1]
            station_sizes.append((k, sz))

    if total_cost > BUDGET:
        penalty = 1.0 + (total_cost - BUDGET) / BUDGET * 2.0
        return -penalty, 0.0, 0.0, total_cost, 0, {}

    if len(station_sizes) == 0:
        return -10.0, 0.0, 0.0, 0.0, 0, {}

    assignment, station_load, station_util, community_sat, covered = \
        assign_by_satisfaction(station_sizes, constrained_demand)

    if len(assignment) == 0:
        return -5.0, 0.0, 0.0, total_cost, len(station_sizes), {}

    total_elderly = np.sum(elderly_total)
    coverage_rate = covered / total_elderly if total_elderly > 0 else 0.0

    covered_indices = list(assignment.keys())
    avg_satisfaction = np.mean(community_sat[covered_indices]) if covered_indices else 0.0
    fitness = 0.5 * coverage_rate + 0.5 * avg_satisfaction

    details = {
        'assignment': assignment,
        'satisfaction': community_sat,
        'coverage_rate': coverage_rate,
        'avg_satisfaction': avg_satisfaction,
        'station_util': station_util,
        'station_load': station_load,
        'total_cost': total_cost,
        'num_stations': len(station_sizes),
        'station_sizes': station_sizes,
        'covered': len(covered_indices),
        'iterations': len(assignment),  # placeholder
    }

    return fitness, coverage_rate, avg_satisfaction, total_cost, len(station_sizes), details

# ============================================================
# 遗传算法
# ============================================================
def create_individual():
    """创建随机个体"""
    ind = np.zeros(N, dtype=int)
    # 随机选择2-5个站点
    n_stations = np.random.randint(2, 6)
    sites = np.random.choice(N, n_stations, replace=False)
    for k in sites:
        ind[k] = np.random.randint(1, 4)  # 1=小, 2=中, 3=大
    # 检查预算，超预算则缩小规模
    cost = sum(build_costs[ind[k] - 1] for k in range(N) if ind[k] > 0)
    while cost > BUDGET:
        # 随机选一个站点缩小规模或移除
        station_indices = [k for k in range(N) if ind[k] > 0]
        if not station_indices:
            break
        k = np.random.choice(station_indices)
        if ind[k] > 1:
            ind[k] -= 1
        else:
            ind[k] = 0
        cost = sum(build_costs[ind[k] - 1] for k in range(N) if ind[k] > 0)
    return ind

def crossover(p1, p2):
    """均匀交叉"""
    c1, c2 = p1.copy(), p2.copy()
    mask = np.random.random(N) < 0.5
    c1[mask], c2[mask] = p2[mask], p1[mask]
    return c1, c2

def mutate(ind, rate=0.1):
    """变异：随机改变一个基因"""
    mut = ind.copy()
    if np.random.random() < rate:
        k = np.random.randint(N)
        # 按概率分布选择新值
        options = [0, 1, 2, 3]
        options.remove(mut[k])
        mut[k] = np.random.choice(options)
        # 偏好中型站点
        if np.random.random() < 0.3:
            mut[k] = 2
    return mut

def repair(ind):
    """修复个体使其满足预算约束"""
    repaired = ind.copy()
    cost = sum(build_costs[repaired[k] - 1] for k in range(N) if repaired[k] > 0)
    max_attempts = 100
    attempts = 0
    while cost > BUDGET and attempts < max_attempts:
        station_indices = [k for k in range(N) if repaired[k] > 0]
        if not station_indices:
            break
        k = np.random.choice(station_indices)
        if repaired[k] > 1:
            repaired[k] -= 1
        else:
            repaired[k] = 0
        cost = sum(build_costs[repaired[k] - 1] for k in range(N) if repaired[k] > 0)
        attempts += 1
    return repaired

print("\n初始化遗传算法...")
POP_SIZE = 100
GENERATIONS = 400
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.15
ELITE_SIZE = 5

# 初始化种群
np.random.seed(42)
population = [create_individual() for _ in range(POP_SIZE)]

# 预计算适应度缓存
best_fitness_history = []
best_individual = None
best_details = None
best_fitness = -np.inf

print(f"种群大小: {POP_SIZE}, 迭代代数: {GENERATIONS}")
print("开始进化...")
t0 = time.time()

for gen in range(GENERATIONS):
    # 评估适应度
    fitness_results = []
    for ind in population:
        fit, cov, sat, cost, ns, details = evaluate_fitness(ind, constrained_demand, elderly_total)
        fitness_results.append((fit, cov, sat, cost, ns, details, ind))

    # 排序
    fitness_results.sort(key=lambda x: x[0], reverse=True)

    # 记录最优
    if fitness_results[0][0] > best_fitness:
        best_fitness = fitness_results[0][0]
        best_individual = fitness_results[0][6].copy()
        best_details = fitness_results[0][5]

    best_fitness_history.append(fitness_results[0][0])

    # 精英选择
    elites = [fr[6].copy() for fr in fitness_results[:ELITE_SIZE]]

    # 锦标赛选择创建新种群
    new_population = elites.copy()

    while len(new_population) < POP_SIZE:
        # 锦标赛选择（按适应度比较）
        t1 = fitness_results[np.random.randint(0, POP_SIZE // 2)]
        t2 = fitness_results[np.random.randint(0, POP_SIZE // 2)]
        p1 = t1[6] if t1[0] > t2[0] else t2[6]

        t1 = fitness_results[np.random.randint(0, POP_SIZE // 2)]
        t2 = fitness_results[np.random.randint(0, POP_SIZE // 2)]
        p2 = t1[6] if t1[0] > t2[0] else t2[6]

        if np.random.random() < CROSSOVER_RATE:
            c1, c2 = crossover(p1, p2)
            c1 = repair(mutate(c1, MUTATION_RATE))
            c2 = repair(mutate(c2, MUTATION_RATE))
            new_population.append(c1)
            if len(new_population) < POP_SIZE:
                new_population.append(c2)
        else:
            c1 = repair(mutate(p1.copy(), MUTATION_RATE))
            new_population.append(c1)

    population = new_population[:POP_SIZE]

    if (gen + 1) % 50 == 0:
        elapsed = time.time() - t0
        top = fitness_results[0]
        print(f"  第{gen+1:3d}代 | 适应度={top[0]:.4f} | "
              f"覆盖率={top[1]:.4f} | 满意度={top[2]:.4f} | "
              f"成本={top[3]:.0f}万 | 站点={top[4]} | 用时={elapsed:.1f}s")

elapsed_ga = time.time() - t0
print(f"\nGA进化完成，用时：{elapsed_ga:.1f}秒，最优适应度：{best_fitness:.4f}")

# ---- 局部搜索精化 ----
print("执行局部搜索...")
improved = True
ls_rounds = 0
while improved and ls_rounds < 10:
    improved = False
    ls_rounds += 1
    for i in range(N):
        orig_val = best_individual[i]
        for new_val in range(4):
            if new_val == orig_val:
                continue
            test_ind = best_individual.copy()
            test_ind[i] = new_val
            # 预算检查
            test_cost = sum(build_costs[test_ind[k]-1] for k in range(N) if test_ind[k] > 0)
            if test_cost > BUDGET:
                continue
            test_fit, test_cov, test_sat, test_cost2, _, _ = evaluate_fitness(
                test_ind, constrained_demand, elderly_total)
            if test_fit > best_fitness:
                best_fitness = test_fit
                best_individual = test_ind.copy()
                improved = True
                # 立即用新个体继续搜索
                break
        if improved:
            break

elapsed_total = time.time() - t0
if ls_rounds > 1:
    print(f"  局部搜索改进：{ls_rounds}轮, 新最优适应度={best_fitness:.4f}")
else:
    print(f"  局部搜索未找到改进，GA已达局部最优")
print(f"  总用时：{elapsed_total:.1f}秒")

# ============================================================
# 输出最优方案
# ============================================================
print("\n" + "=" * 70)
print("2.3 最优方案详情")
print("=" * 70)

details = evaluate_fitness(best_individual, constrained_demand, elderly_total)
_, coverage, avg_sat, total_cost, n_stations, details = details

print(f"\n建设成本：{total_cost:.0f} 万元（预算上限：{BUDGET}万元）")
print(f"站点数量：{n_stations} 个")
print(f"服务覆盖率：{coverage*100:.2f}%")
print(f"平均满意度：{avg_sat:.4f}")
print(f"覆盖小区数：{details['covered']}/{N}")

print("\n各站点配置：")
station_info = details['station_sizes']
size_names = {1: '小型', 2: '中型', 3: '大型'}
for idx, sz in station_info:
    cap = monthly_capacity[sz - 1]
    load = details['station_load'].get(idx, 0)
    util = details['station_util'].get(idx, 0)
    covered_communities = [communities[k] for k, si in details['assignment'].items() if si == idx]
    print(f"  小区{communities[idx]} - {size_names[sz]}站 "
          f"(容量:{cap:.0f}人次/月, 负荷:{load:.0f}人次/月, 利用率:{util:.2f})")
    print(f"    覆盖小区: {', '.join(covered_communities)}")

print("\n各小区满意度：")
header = f"{'小区':>4} {'距离(m)':>8} {'S1距离':>8} {'利用率':>8} {'S2响应':>8} {'S3价格':>8} {'综合S':>8} {'状态':>6}"
print(header)
print("-" * 85)
for k in range(N):
    si = details['assignment'].get(k)
    if si is not None:
        d = dist_matrix[k, si]
        util = details['station_util'].get(si, 0)
        s1 = calc_distance_satisfaction(d)
        s2 = calc_utilization_satisfaction(util)
        s3 = calc_price_satisfaction(1.0)
        s = details['satisfaction'][k]
        status = '已覆盖'
    else:
        d, s1, s2, s3, s = 0, 0, 0, 0, 0
        status = '未覆盖'
    print(f"{communities[k]:>4} {d:>8.0f} {s1:>8.2f} {util:>8.2f} {s2:>8.2f} {s3:>8.2f} {s:>8.4f} {status:>6}")

# 年度利润估算
print("\n各站点预计年度利润：")
annual_op_cost_total = 0
annual_revenue_total = 0
annual_subsidy_total = 0
annual_depreciation_total = 0

for idx, sz in station_info:
    load = details['station_load'].get(idx, 0)
    annual_op = daily_op_cost[sz - 1] * 365
    annual_dep = build_costs[sz - 1] * 10000 / depreciation_years  # 万元转元
    annual_op_cost_total += annual_op
    annual_depreciation_total += annual_dep

    # 有效服务人次（月）× 12
    # 按各项服务分别计算营收
    monthly_revenue = 0
    monthly_cost = 0
    covered_here = [k for k, si in details['assignment'].items() if si == idx]
    for k in covered_here:
        s_k = details['satisfaction'][k]
        for s_idx in range(6):
            effective_demand = constrained_demand[k, s_idx] * s_k
            monthly_revenue += effective_demand * service_prices[s_idx]
            monthly_cost += effective_demand * service_costs[s_idx]

    annual_revenue = monthly_revenue * 12
    annual_cost = monthly_cost * 12

    # 补贴：非紧急救助服务 2元/人次
    monthly_subsidy = 0
    for k in covered_here:
        s_k = details['satisfaction'][k]
        for s_idx in range(5):  # 不含紧急救助
            effective_demand = constrained_demand[k, s_idx] * s_k
            monthly_subsidy += effective_demand * 2
    # 日补贴上限
    daily_subsidy_cap = {1: 1000, 2: 1800, 3: 2600}
    monthly_subsidy = min(monthly_subsidy, daily_subsidy_cap[sz] * 30)
    annual_subsidy = monthly_subsidy * 12
    annual_subsidy_total += annual_subsidy

    annual_profit = annual_revenue + annual_subsidy - annual_cost - annual_op - annual_dep
    profit_rate = (annual_profit) / (annual_op + annual_dep) * 100 if (annual_op + annual_dep) > 0 else 0

    annual_revenue_total += annual_revenue
    print(f"  小区{communities[idx]}({size_names[sz]}): "
          f"年营收={annual_revenue/10000:.1f}万, 年补贴={annual_subsidy/10000:.1f}万, "
          f"年运营成本={annual_op/10000:.1f}万, 年折旧={annual_dep/10000:.2f}万, "
          f"年利润={annual_profit/10000:.1f}万, 利润率={profit_rate:.2f}%")

# ============================================================
# 可视化重构
# ============================================================
print("\n生成可视化图表...")

# 全局极简排版设置
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.edgecolor'] = '#555555'
plt.rcParams['text.color'] = '#333333'
plt.rcParams['ytick.color'] = '#555555'
plt.rcParams['xtick.color'] = '#555555'

# 定义色板
color_primary = '#2B5B84'    # 深邃蓝 (主色)
color_secondary = '#8BA3C7'  # 柔和蓝 (辅色)
color_highlight = '#C4A883'  # 沙金色 (高亮)
color_alert = '#D17C71'      # 砖红色 (警示)
color_bg = '#F8F9FA'         # 极浅灰背景

station_colors = {1: '#8BA3C7', 2: '#4B6584', 3: '#2B5B84'} # 按规模加深
station_markers = {1: 'o', 2: 's', 3: 'D'} # 按规模改形状

# ---------------------------------------------------------
# 图1：GA收敛曲线区域图 + 选址拓扑辐射网络图
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

# 左：收敛曲线 (优化为带底部填充的 Area Chart，突出稳定过程)
epochs = np.arange(len(best_fitness_history))
ax1.plot(epochs, best_fitness_history, color=color_primary, linewidth=2)
ax1.fill_between(epochs, min(best_fitness_history), best_fitness_history, 
                 color=color_primary, alpha=0.1)

ax1.set_xlabel('迭代代数 (Generations)', fontsize=11)
ax1.set_ylabel('最优适应度 (Fitness)', fontsize=11)
ax1.set_title('遗传算法收敛轨迹', fontsize=14, pad=15, weight='bold')
ax1.grid(True, linestyle='--', alpha=0.3)
ax1.axhline(y=best_fitness, color=color_alert, linestyle=':', alpha=0.8)
ax1.text(len(epochs)*0.8, best_fitness - 0.002, f'Global Best: {best_fitness:.4f}', 
         color=color_alert, fontsize=10, weight='bold')

# 右：MDS拓扑辐射网络图 (去除坐标轴，强化枢纽-节点关系)
from sklearn.manifold import MDS
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42, normalized_stress='auto')
coords = mds.fit_transform(dist_matrix.astype(float))
pos_x, pos_y = coords[:, 0], coords[:, 1]

# 绘制连接线 (先画线，放在底层)
for k in range(N):
    si = details['assignment'].get(k)
    if si is not None and si != k:
        sz = dict(station_info)[si]
        line_color = station_colors[sz]
        ax2.plot([pos_x[k], pos_x[si]], [pos_y[k], pos_y[si]], 
                 color=line_color, alpha=0.4, linewidth=1.5, zorder=1)

# 绘制未建站的小区 (灰色小圆点)
for k in range(N):
    if k not in dict(station_info):
        ax2.scatter(pos_x[k], pos_y[k], s=100, c='#E0E0E0', zorder=2, edgecolors='white', linewidth=1)
        ax2.annotate(communities[k], (pos_x[k], pos_y[k]), textcoords="offset points",
                     xytext=(0, 8), ha='center', fontsize=9, color='#777777')

# 绘制建站小区 (带光晕的大型图标)
for idx, sz in station_info:
    c = station_colors[sz]
    m = station_markers[sz]
    # 底部光晕
    ax2.scatter(pos_x[idx], pos_y[idx], s=900, c=c, alpha=0.2, marker=m, zorder=3, edgecolors='none')
    # 实体图标
    ax2.scatter(pos_x[idx], pos_y[idx], s=300, c=c, marker=m, zorder=4, edgecolors='white', linewidth=2)
    ax2.annotate(f'{communities[idx]} ({size_names[sz]})', (pos_x[idx], pos_y[idx]),
                 textcoords="offset points", xytext=(0, -18), ha='center', fontsize=10, weight='bold', color=c)

ax2.set_aspect('equal')
ax2.axis('off')
ax2.set_title('最优服务站空间布局与辐射拓扑', fontsize=14, pad=15, weight='bold')

plt.tight_layout()
plt.savefig('figures/问题2_选址优化结果.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题2_选址优化结果.png")

# ---------------------------------------------------------
# 图2：各站点利用率与各小区满意度 (改用高级棒棒糖图 Lollipop Chart)
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

# 左：站点利用率棒棒糖图 (横向，易读性更好)
station_labels = [f'{communities[idx]}站\n({size_names[sz]})' for idx, sz in station_info]
station_utils = [details['station_util'].get(idx, 0) for idx, _ in station_info]
y_pos_util = np.arange(len(station_labels))

# 添加阈值背景色带
ax1.axvspan(0, 0.75, color='#F0F4F8', alpha=0.5, zorder=0) # 安全区
ax1.axvspan(0.75, 0.95, color='#FFF7E6', alpha=0.5, zorder=0) # 预警区
ax1.axvspan(0.95, 1.2, color='#FDEAEA', alpha=0.5, zorder=0) # 超载区

ax1.hlines(y=y_pos_util, xmin=0, xmax=station_utils, color=color_primary, alpha=0.7, linewidth=3, zorder=2)
ax1.scatter(station_utils, y_pos_util, color=color_primary, s=120, zorder=3)

for i, u in enumerate(station_utils):
    ax1.text(u + 0.03, i, f'{u:.2f}', va='center', fontsize=10, weight='bold')

ax1.set_yticks(y_pos_util)
ax1.set_yticklabels(station_labels, fontsize=10)
ax1.set_xlim(0, max(max(station_utils)*1.2, 1.1))
ax1.set_xlabel('资源利用率', fontsize=11)
ax1.set_title('核心站点负载状态评估', fontsize=14, pad=15, weight='bold')
ax1.grid(True, linestyle='--', alpha=0.3, axis='x')
ax1.spines['left'].set_visible(False)
ax1.tick_params(axis='y', length=0)

# 右：各小区满意度棒棒糖图 (纵向)
x_pos_sat = np.arange(N)
sat_values = details['satisfaction']
avg_sat_nonzero = np.mean(sat_values[sat_values > 0]) if np.any(sat_values > 0) else 0

ax2.vlines(x=x_pos_sat, ymin=0, ymax=sat_values, color=color_secondary, alpha=0.7, linewidth=3, zorder=2)
ax2.scatter(x_pos_sat, sat_values, color=color_secondary, s=80, zorder=3)

# 未覆盖的小区用灰色区分
for i, s in enumerate(sat_values):
    if s > 0:
        ax2.text(i, s + 0.03, f'{s:.2f}', ha='center', fontsize=9)
    else:
        ax2.scatter(i, 0, color='#CCCCCC', s=80, zorder=4)

ax2.axhline(y=avg_sat_nonzero, color=color_alert, linestyle='--', alpha=0.6)
ax2.text(N-1.5, avg_sat_nonzero + 0.02, f'均值: {avg_sat_nonzero:.3f}', color=color_alert, fontsize=10)

ax2.set_xticks(x_pos_sat)
ax2.set_xticklabels(communities, fontsize=10)
ax2.set_ylim(0, 1.1)
ax2.set_ylabel('综合满意度 S', fontsize=11)
ax2.set_title('末端社区服务感知度', fontsize=14, pad=15, weight='bold')
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')
ax2.spines['bottom'].set_visible(False)
ax2.tick_params(axis='x', length=0)

plt.tight_layout()
plt.savefig('figures/问题2_利用率与满意度.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题2_利用率与满意度.png")

# ---------------------------------------------------------
# 图3：距离矩阵与覆盖关系 (雅致的单色热力与高级点阵图)
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

# 左：距离矩阵 (使用高级的紫蓝渐变 PuBu，拒绝高饱和色)
im1 = ax1.imshow(dist_matrix, cmap='PuBu', aspect='auto', alpha=0.9)
ax1.set_xticks(range(N))
ax1.set_xticklabels(communities)
ax1.set_yticks(range(N))
ax1.set_yticklabels(communities)
ax1.set_title('区域小区间空间阻力矩阵 (m)', fontsize=14, pad=15, weight='bold')
ax1.tick_params(axis='both', length=0)

# 动态调整字体颜色，保证在深蓝色块上字迹清晰
for i in range(N):
    for j in range(N):
        val = dist_matrix[i,j]
        # 如果距离大于最大值的55%，背景较深，字体用白色；否则用深灰色
        text_color = 'white' if val > np.max(dist_matrix) * 0.55 else '#444444'
        font_weight = 'bold' if val > np.max(dist_matrix) * 0.55 else 'normal'
        ax1.text(j, i, f'{val:.0f}', ha='center', va='center', 
                 fontsize=9, color=text_color, weight=font_weight)

# 给热力图加上一个细致的色标条 (Colorbar)
cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8, aspect=20)
cbar1.outline.set_visible(False)
cbar1.ax.tick_params(length=0) # 隐藏色标上的刻度线

# 右：覆盖矩阵优化为点阵图 (Dot Matrix)
# Y轴是需求小区，X轴是建站的小区
station_indices = [idx for idx, _ in station_info]
station_names = [f'{communities[idx]}站' for idx in station_indices]

# 绘制点阵网格线
ax2.set_yticks(range(N))
ax2.set_yticklabels(communities)
ax2.set_xticks(range(len(station_indices)))
ax2.set_xticklabels(station_names)
ax2.grid(True, linestyle='-', alpha=0.1)

for y, k in enumerate(range(N)):
    for x, si in enumerate(station_indices):
        is_covered = (details['assignment'].get(k) == si)
        if is_covered:
            # 建立连接的实体圆
            ax2.scatter(x, y, color=color_primary, s=250, zorder=3)
        else:
            # 未连接的空心小圆
            ax2.scatter(x, y, facecolors='none', edgecolors='#DDDDDD', s=100, zorder=2)

ax2.set_title('核心站点与末端社区的确定性映射', fontsize=14, pad=15, weight='bold')
ax2.tick_params(axis='both', length=0)
ax2.spines['left'].set_visible(False)
ax2.spines['bottom'].set_visible(False)

plt.tight_layout()
plt.savefig('figures/问题2_距离与覆盖矩阵.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题2_距离与覆盖矩阵.png")

# ============================================================
# 保存结果
# ============================================================
# 选址方案
station_rows = []
for idx, sz in station_info:
    covered = [communities[k] for k, si in details['assignment'].items() if si == idx]
    station_rows.append({
        '站点位置': communities[idx],
        '规模': size_names[sz],
        '建设成本(万元)': build_costs[sz - 1],
        '月容量(人次)': monthly_capacity[sz - 1],
        '月负荷(人次)': int(details['station_load'].get(idx, 0)),
        '利用率': f"{details['station_util'].get(idx, 0):.4f}",
        '覆盖小区': ', '.join(covered),
        '覆盖小区数': len(covered),
    })
station_df = pd.DataFrame(station_rows)
station_df.to_csv('results/问题2_选址方案.csv', index=False, encoding='utf-8-sig')
print("\n[OK] results/问题2_选址方案.csv")

# 满意度
sat_rows = []
for k in range(N):
    si = details['assignment'].get(k)
    sat_rows.append({
        '小区': communities[k],
        '被覆盖': '是' if si is not None else '否',
        '服务站点': communities[si] if si is not None else '-',
        '距离(m)': int(dist_matrix[k, si]) if si is not None else 0,
        '综合满意度': f"{details['satisfaction'][k]:.4f}" if si is not None else '0',
        '距离满意度S1': f"{calc_distance_satisfaction(dist_matrix[k, si]):.2f}" if si is not None else '0',
        '响应满意度S2': f"{calc_utilization_satisfaction(details['station_util'].get(si, 0)):.2f}" if si is not None else '0',
        '价格满意度S3': '1.00',
    })
sat_df = pd.DataFrame(sat_rows)
sat_df.to_csv('results/问题2_满意度明细.csv', index=False, encoding='utf-8-sig')
print("[OK] results/问题2_满意度明细.csv")

# 保存最优方案供Q3使用
opt_station_config = [(idx, sz) for idx, sz in station_info]
np.savez('results/问题2_最优方案.npz',
    best_individual=best_individual,
    station_sizes=opt_station_config,
    assignment=dict(details['assignment']),
    coverage=coverage,
    avg_satisfaction=avg_sat,
    total_cost=total_cost)
print("[OK] results/问题2_最优方案.npz (供Q3/Q4使用)")

# 详细结果TXT
with open('results/问题2_详细结果.txt', 'w', encoding='utf-8') as f:
    f.write("问题2：服务站选址与规模优化 - 详细结果\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"优化算法：遗传算法 (GA)\n")
    f.write(f"种群大小：{POP_SIZE}，迭代代数：{GENERATIONS}\n")
    f.write(f"交叉概率：{CROSSOVER_RATE}，变异概率：{MUTATION_RATE}\n\n")
    f.write(f"最优适应度：{best_fitness:.4f}\n")
    f.write(f"建设总成本：{total_cost:.0f} 万元\n")
    f.write(f"站点数量：{n_stations}\n")
    f.write(f"服务覆盖率：{coverage*100:.2f}%\n")
    f.write(f"平均满意度：{avg_sat:.4f}\n\n")
    f.write("算法时间复杂度分析：\n")
    f.write(f"  - 每代适应度评估：O(P × K² × I)，P={POP_SIZE}, K={N}, I为迭代次数(≤5)\n")
    f.write(f"  - 总复杂度：O(G × P × K²) ≈ {GENERATIONS} × {POP_SIZE} × {N}² ≈ 4×10⁶\n")
    f.write(f"  - 实际运行时间：{elapsed_total:.1f} 秒\n\n")
    f.write("模型局限性（至少3点）：\n")
    f.write("1. 假设老人只选择满意度最高的服务站，未考虑老人偏好的异质性和随机性\n")
    f.write("2. 未考虑服务站间的协同效应和资源共享可能性\n")
    f.write("3. 静态优化未考虑未来人口动态变化对选址方案的长期影响\n")
    f.write("4. 满意度模型为分段线性函数，未考虑更复杂的非线性交互效应\n\n")
    f.write("改进方向：\n")
    f.write("1. 引入随机效用模型(Logit choice model)描述老人服务选择行为\n")
    f.write("2. 构建多期动态规划模型，考虑分期建设策略\n")
    f.write("3. 引入鲁棒优化处理人口预测的不确定性\n")

print("[OK] results/问题2_详细结果.txt")
print("\n" + "=" * 70)
print("问题2求解完成！")
print("=" * 70)
