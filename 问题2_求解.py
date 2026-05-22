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
# 可视化
# ============================================================
print("\n生成可视化图表...")

# 图1：GA收敛曲线 + 选址结果网络图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：收敛曲线
ax1.plot(best_fitness_history, 'b-', linewidth=1.5, alpha=0.8)
ax1.set_xlabel('迭代代数', fontsize=12)
ax1.set_ylabel('最优适应度', fontsize=12)
ax1.set_title('遗传算法收敛曲线', fontsize=14)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.axhline(y=best_fitness, color='r', linestyle='--', alpha=0.5, label=f'最优={best_fitness:.4f}')
ax1.legend(fontsize=10)

# 右：选址网络图
# 小区位置用MDS或简单环形布局
# MDS多维缩放：将距离矩阵嵌入二维空间，位置反映真实距离
from sklearn.manifold import MDS
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42, normalized_stress='auto')
coords = mds.fit_transform(dist_matrix.astype(float))
pos_x = coords[:, 0]
pos_y = coords[:, 1]
pad = max(pos_x.max() - pos_x.min(), pos_y.max() - pos_y.min()) * 0.15
ax2.set_xlim(pos_x.min() - pad, pos_x.max() + pad)
ax2.set_ylim(pos_y.min() - pad, pos_y.max() + pad)

for k in range(N):
    ax2.scatter(pos_x[k], pos_y[k], s=200, c='#2E86AB', zorder=5, edgecolors='white', linewidth=1.5)
    ax2.annotate(communities[k], (pos_x[k], pos_y[k]), textcoords="offset points",
                xytext=(0, 10), ha='center', fontsize=12, fontweight='bold')

for idx, sz in station_info:
    color = {1: '#F18F01', 2: '#A23B72', 3: '#C1121F'}[sz]
    marker = {1: 's', 2: '^', 3: 'D'}[sz]
    ax2.scatter(pos_x[idx], pos_y[idx], s=400, c=color, marker=marker, zorder=6,
               edgecolors='black', linewidth=2)
    ax2.annotate(f'{size_names[sz]}站', (pos_x[idx], pos_y[idx]),
                textcoords="offset points", xytext=(0, -16), ha='center', fontsize=9, color=color)

for k in range(N):
    si = details['assignment'].get(k)
    if si is not None and si != k:
        ax2.plot([pos_x[k], pos_x[si]], [pos_y[k], pos_y[si]], 'gray', alpha=0.3, linewidth=1, zorder=1)

ax2.set_aspect('equal')
ax2.axis('off')
ax2.set_title('服务站选址与覆盖关系（MDS距离投影）', fontsize=14)

plt.tight_layout()
plt.savefig('figures/问题2_选址优化结果.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题2_选址优化结果.png")

# 图2：各站点利用率 + 各小区满意度
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：站点利用率
station_labels = [f'{communities[idx]}\n({size_names[sz]})' for idx, sz in station_info]
station_utils = [details['station_util'].get(idx, 0) for idx, _ in station_info]
colors_bar = ['#F18F01' if u < 0.75 else '#A23B72' if u < 0.95 else '#C1121F'
              for u in station_utils]
bars = ax1.bar(range(len(station_labels)), station_utils, color=colors_bar, edgecolor='white')
ax1.set_xticks(range(len(station_labels)))
ax1.set_xticklabels(station_labels, fontsize=9)
ax1.set_ylabel('利用率', fontsize=12)
ax1.set_title('各站点利用率', fontsize=14)
ax1.axhline(y=0.60, color='green', linestyle='--', alpha=0.5, label='S2=1.00阈值')
ax1.axhline(y=0.75, color='orange', linestyle='--', alpha=0.5, label='S2=0.93阈值')
ax1.axhline(y=0.85, color='red', linestyle='--', alpha=0.5, label='S2=0.85阈值')
ax1.legend(fontsize=8)
ax1.set_ylim(0, 1.2)
for i, (u, bar) in enumerate(zip(station_utils, bars)):
    ax1.text(i, u + 0.02, f'{u:.2f}', ha='center', fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

# 右：小区满意度
x_pos = np.arange(N)
satisfaction_values = details['satisfaction']
colors_sat = ['#2E86AB' if s > 0 else '#CCCCCC' for s in satisfaction_values]
ax2.bar(x_pos, satisfaction_values, color=colors_sat, edgecolor='white')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(communities)
ax2.set_xlabel('小区', fontsize=12)
ax2.set_ylabel('综合满意度 S', fontsize=12)
ax2.set_title('各小区服务满意度', fontsize=14)
ax2.set_ylim(0, 1.1)
ax2.axhline(y=np.mean(satisfaction_values[satisfaction_values > 0]), color='red',
           linestyle='--', alpha=0.5, label=f"均值={np.mean(satisfaction_values[satisfaction_values > 0]):.3f}")
ax2.legend(fontsize=10)
for i, (s, bar_h) in enumerate(zip(satisfaction_values, [0]*N)):
    if s > 0:
        ax2.text(i, s + 0.02, f'{s:.3f}', ha='center', fontsize=8)
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/问题2_利用率与满意度.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题2_利用率与满意度.png")

# 图3：覆盖关系热力图（距离矩阵 × 覆盖状态）
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：距离矩阵热力图
im1 = ax1.imshow(dist_matrix, cmap='YlOrRd', aspect='auto')
ax1.set_xticks(range(N))
ax1.set_xticklabels(communities)
ax1.set_yticks(range(N))
ax1.set_yticklabels(communities)
ax1.set_xlabel('目标小区', fontsize=12)
ax1.set_ylabel('出发小区', fontsize=12)
ax1.set_title('小区间距离矩阵 (m)', fontsize=14)
for i in range(N):
    for j in range(N):
        ax1.text(j, i, f'{dist_matrix[i,j]:.0f}', ha='center', va='center',
                fontsize=7, color='white' if dist_matrix[i,j] > 800 else 'black')
plt.colorbar(im1, ax=ax1, shrink=0.8)

# 右：覆盖矩阵（1=覆盖，0=未覆盖）
coverage_matrix = np.zeros((N, N))
for k in range(N):
    si = details['assignment'].get(k)
    if si is not None:
        coverage_matrix[k, si] = 1
        coverage_matrix[k, k] = 0.5 if si == k else 0  # 自覆盖标记

im2 = ax2.imshow(coverage_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
ax2.set_xticks(range(N))
ax2.set_xticklabels(communities)
ax2.set_yticks(range(N))
ax2.set_yticklabels(communities)
ax2.set_xlabel('站点所在小区', fontsize=12)
ax2.set_ylabel('被服务小区', fontsize=12)
ax2.set_title('服务覆盖矩阵', fontsize=14)
for i in range(N):
    for j in range(N):
        label = '✓' if coverage_matrix[i,j] > 0.5 else ('○' if coverage_matrix[i,j] > 0 else '')
        ax2.text(j, i, label, ha='center', va='center', fontsize=12)
plt.colorbar(im2, ax=ax2, shrink=0.8)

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
