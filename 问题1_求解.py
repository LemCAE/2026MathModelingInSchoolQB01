"""
问题1：未来五年老人数量与服务需求量预测
- 1.1 马尔可夫状态转移递推模型预测各类老人数量
- 1.2 预测第5年末各小区各项服务理论月需求次数
- 1.3 考虑消费约束的实际服务需求预测
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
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
# 数据加载
# ============================================================
communities = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
N = len(communities)

# 附件1：小区基础数据
pop_data = {
    'A': {'total': 3200, 'elderly': 712, 'self_care': 496, 'semi': 152, 'disabled': 64, 'income': 3400},
    'B': {'total': 2800, 'elderly': 608, 'self_care': 408, 'semi': 136, 'disabled': 64, 'income': 3100},
    'C': {'total': 4100, 'elderly': 920, 'self_care': 632, 'semi': 208, 'disabled': 80, 'income': 3800},
    'D': {'total': 2500, 'elderly': 544, 'self_care': 368, 'semi': 120, 'disabled': 56, 'income': 2900},
    'E': {'total': 3600, 'elderly': 784, 'self_care': 536, 'semi': 176, 'disabled': 72, 'income': 3500},
    'F': {'total': 2200, 'elderly': 472, 'self_care': 328, 'semi': 104, 'disabled': 40, 'income': 2700},
    'G': {'total': 3900, 'elderly': 864, 'self_care': 592, 'semi': 192, 'disabled': 80, 'income': 3600},
    'H': {'total': 2600, 'elderly': 568, 'self_care': 392, 'semi': 128, 'disabled': 48, 'income': 3000},
    'I': {'total': 3400, 'elderly': 736, 'self_care': 504, 'semi': 168, 'disabled': 64, 'income': 3300},
    'J': {'total': 3000, 'elderly': 656, 'self_care': 456, 'semi': 144, 'disabled': 56, 'income': 3200},
}

# 附件2：服务需求数据
services = ['助餐', '日间照料', '上门护理', '康复理疗', '助浴', '紧急救助']
# 每位老人月均服务需求次数 [self_care, semi, disabled]
demand_rates = np.array([
    [14, 20, 22],   # 助餐
    [8, 14, 18],    # 日间照料
    [0, 6, 12],     # 上门护理
    [2, 4, 6],      # 康复理疗
    [0, 2, 4],      # 助浴
    [0.15, 1, 3],   # 紧急救助
])

# 服务营收与支出
service_prices = np.array([10, 20, 30, 28, 25, 0])    # 营收单价
service_costs = np.array([8, 16, 24, 23, 20, 8])       # 直接支出

# 月服务消费上限（占月收入比例）
consumption_caps = np.array([0.20, 0.25, 0.30])  # 自理, 半失能, 失能

# 转移概率参数
d = 0.05      # 年均自然死亡率
r_new = 0.07  # 年均新增老人比例
alpha = 0.045  # 自理→半失能
beta = 0.10   # 半失能→失能

print("=" * 70)
print("问题1：未来五年老人数量与服务需求量预测")
print("=" * 70)

# ============================================================
# 1.1 人口递推预测模型
# ============================================================
print("\n" + "=" * 70)
print("1.1 未来五年各类老人数量递推预测")
print("=" * 70)

# 初始化：t=0 当前数据
S0 = np.array([pop_data[c]['self_care'] for c in communities], dtype=float)
H0 = np.array([pop_data[c]['semi'] for c in communities], dtype=float)
D0 = np.array([pop_data[c]['disabled'] for c in communities], dtype=float)
income = np.array([pop_data[c]['income'] for c in communities], dtype=float)

# 存储所有年份数据
S_history = np.zeros((N, 6))  # t=0..5
H_history = np.zeros((N, 6))
D_history = np.zeros((N, 6))
S_history[:, 0] = S0
H_history[:, 0] = H0
D_history[:, 0] = D0

S = S0.copy()
H = H0.copy()
D = D0.copy()

years = list(range(6))  # 0 (current) to 5

for t in range(5):
    total_t = S + H + D
    S_next = (1 - d) * (1 - alpha) * S + r_new * total_t
    H_next = (1 - d) * alpha * S + (1 - d) * (1 - beta) * H
    D_next = (1 - d) * beta * H + (1 - d) * D
    S, H, D = S_next, H_next, D_next
    S_history[:, t + 1] = S
    H_history[:, t + 1] = H
    D_history[:, t + 1] = D

# 输出预测结果表
print("\n各小区各年末各类老人数量预测：")
print("-" * 100)
for t_idx in range(6):
    yr_label = "当前" if t_idx == 0 else f"第{t_idx}年末"
    print(f"\n--- {yr_label} ---")
    header = f"{'小区':>4} {'自理':>8} {'半失能':>8} {'失能':>8} {'合计':>8}"
    print(header)
    print("-" * 45)
    for k in range(N):
        sk = int(round(S_history[k, t_idx]))
        hk = int(round(H_history[k, t_idx]))
        dk = int(round(D_history[k, t_idx]))
        print(f"{communities[k]:>4} {sk:>8} {hk:>8} {dk:>8} {sk+hk+dk:>8}")

# 汇总
print("\n各年末总老人数量：")
for t_idx in range(6):
    total = int(round(np.sum(S_history[:, t_idx] + H_history[:, t_idx] + D_history[:, t_idx])))
    yr_label = "当前" if t_idx == 0 else f"第{t_idx}年末"
    print(f"  {yr_label}: {total} 人")

# ============================================================
# 1.2 第5年末理论服务需求
# ============================================================
print("\n" + "=" * 70)
print("1.2 第5年末各小区各项服务理论月需求次数")
print("=" * 70)

S5 = S_history[:, 5]
H5 = H_history[:, 5]
D5 = D_history[:, 5]

# 理论需求：各类老人数量 × 月均需求率
theoretical_demand = np.zeros((N, 6))
for s_idx in range(6):
    theoretical_demand[:, s_idx] = (
        demand_rates[s_idx, 0] * S5 +
        demand_rates[s_idx, 1] * H5 +
        demand_rates[s_idx, 2] * D5
    )

print(f"\n第5年末各小区各项服务理论月需求次数（次/月）：")
print("-" * 100)
header = f"{'小区':>4} " + " ".join([f"{s:>8}" for s in services]) + f" {'合计':>8}"
print(header)
print("-" * 100)
for k in range(N):
    vals = [f"{int(round(theoretical_demand[k, s])):>8}" for s in range(6)]
    total = int(round(np.sum(theoretical_demand[k, :])))
    print(f"{communities[k]:>4} " + " ".join(vals) + f" {total:>8}")

total_theoretical = np.sum(theoretical_demand, axis=0)
print("-" * 100)
print(f"{'合计':>4} " + " ".join([f"{int(round(total_theoretical[s])):>8}" for s in range(6)]) + f" {int(round(np.sum(total_theoretical))):>8}")

# ============================================================
# 1.3 消费约束下的实际服务需求
# ============================================================
print("\n" + "=" * 70)
print("1.3 考虑消费约束后第5年末各小区各类老人月均服务需求")
print("=" * 70)

# 每位各类老人的理论月消费金额
theoretical_cost_per_type = np.zeros(3)
for etype in range(3):
    theoretical_cost_per_type[etype] = np.sum(demand_rates[:, etype] * service_prices)

print(f"\n各类老人理论月消费金额：")
print(f"  自理老人：{theoretical_cost_per_type[0]:.1f} 元/月")
print(f"  半失能老人：{theoretical_cost_per_type[1]:.1f} 元/月")
print(f"  失能老人：{theoretical_cost_per_type[2]:.1f} 元/月")

# 各类老人的月消费上限
caps_per_type = consumption_caps * income.mean()  # 使用平均收入计算
print(f"\n各类老人月消费上限（按平均收入 {income.mean():.0f} 元）：")
print(f"  自理老人：{consumption_caps[0]*100:.0f}% × {income.mean():.0f} = {caps_per_type[0]:.1f} 元/月")
print(f"  半失能老人：{consumption_caps[1]*100:.0f}% × {income.mean():.0f} = {caps_per_type[1]:.1f} 元/月")
print(f"  失能老人：{consumption_caps[2]*100:.0f}% × {income.mean():.0f} = {caps_per_type[2]:.1f} 元/月")

# 计算每个小区的约束需求（按各小区实际收入）
constrained_demand_by_type = np.zeros((N, 3, 6))  # [community, elderly_type, service]
scaling_factors = np.zeros((N, 3))  # 缩放因子

for k in range(N):
    inc = income[k]
    for etype in range(3):
        cap = consumption_caps[etype] * inc
        theo_cost = theoretical_cost_per_type[etype]
        if theo_cost > cap:
            sf = cap / theo_cost
            scaling_factors[k, etype] = sf
            for s_idx in range(6):
                constrained_demand_by_type[k, etype, s_idx] = int(round(demand_rates[s_idx, etype] * sf))
        else:
            scaling_factors[k, etype] = 1.0
            for s_idx in range(6):
                constrained_demand_by_type[k, etype, s_idx] = demand_rates[s_idx, etype]

# 各小区约束后总需求
constrained_demand = np.zeros((N, 6))
for k in range(N):
    for s_idx in range(6):
        constrained_demand[k, s_idx] = (
            constrained_demand_by_type[k, 0, s_idx] * S5[k] +
            constrained_demand_by_type[k, 1, s_idx] * H5[k] +
            constrained_demand_by_type[k, 2, s_idx] * D5[k]
        )

print(f"\n消费约束下每位各类老人月均服务需求（次/月），按小区C（收入{income[2]:.0f}元）示例：")
print(f"{'服务项目':<10} {'自理':>6} {'半失能':>6} {'失能':>6}")
print("-" * 35)
for s_idx in range(6):
    print(f"{services[s_idx]:<10} {int(constrained_demand_by_type[2, 0, s_idx]):>6} {int(constrained_demand_by_type[2, 1, s_idx]):>6} {int(constrained_demand_by_type[2, 2, s_idx]):>6}")

# 输出各小区约束后总需求
print(f"\n第5年末各小区约束后各项服务月需求次数（次/月）：")
print("-" * 100)
header = f"{'小区':>4} " + " ".join([f"{s:>8}" for s in services]) + f" {'合计':>8} {'缩减率':>8}"
print(header)
print("-" * 110)
for k in range(N):
    vals = [f"{int(round(constrained_demand[k, s])):>8}" for s in range(6)]
    total_c = int(round(np.sum(constrained_demand[k, :])))
    total_t = int(round(np.sum(theoretical_demand[k, :])))
    reduction = (1 - total_c / total_t) * 100 if total_t > 0 else 0
    print(f"{communities[k]:>4} " + " ".join(vals) + f" {total_c:>8} {reduction:>7.1f}%")

total_constrained = np.sum(constrained_demand, axis=0)
print("-" * 110)
print(f"{'合计':>4} " + " ".join([f"{int(round(total_constrained[s])):>8}" for s in range(6)]) + f" {int(round(np.sum(total_constrained))):>8}")

# ============================================================
# 图表可视化
# ============================================================
print("\n生成可视化图表...")

# 图1：各小区老人数量5年变化趋势（自理、半失能、失能）
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：10个小区各自的老人总数变化（折线图）
total_elderly = S_history + H_history + D_history
x_years = np.arange(6)
colors_10 = plt.cm.tab10(np.linspace(0, 1, N))
for k in range(N):
    ax1.plot(x_years, total_elderly[k, :], 'o-', color=colors_10[k],
             linewidth=1.8, markersize=5, label=f'小区{communities[k]}')
ax1.set_xlabel('年份', fontsize=12)
ax1.set_ylabel('老人总数（人）', fontsize=12)
ax1.set_title('各小区老人总数变化', fontsize=14)
ax1.set_xticks(x_years)
ax1.set_xticklabels(['当前', '第1年', '第2年', '第3年', '第4年', '第5年'], rotation=30)
ax1.legend(fontsize=7, ncol=2, frameon=True, loc='upper left')
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.yaxis.set_major_locator(MaxNLocator(integer=True))

# 右：10小区老人总数变化（按类型堆叠面积图）
S_total = S_history.sum(axis=0)
H_total = H_history.sum(axis=0)
D_total = D_history.sum(axis=0)
total_by_community = S_total + H_total + D_total
ax2.plot(x_years, S_total, 'o-', color='#2E86AB', linewidth=1.5, markersize=4, label='自理')
ax2.plot(x_years, S_total + H_total, 'o-', color='#A23B72', linewidth=1.5, markersize=4, label='半失能')
ax2.plot(x_years, total_by_community, 'o-', color='#F18F01', linewidth=1.5, markersize=4, label='失能')
ax2.fill_between(x_years, 0, S_total, color='#2E86AB', alpha=0.5, label='自理')
ax2.fill_between(x_years, S_total, S_total+H_total, color='#A23B72', alpha=0.5, label='半失能')
ax2.fill_between(x_years, S_total+H_total, total_by_community, color='#F18F01', alpha=0.5, label='失能')
#ax2.plot(x_years, total_by_community, 'k-', linewidth=1.5, markersize=4, marker='o',color="#12C1A1", label='总计')
ax2.set_xlabel('年份', fontsize=12)
ax2.set_ylabel('老人总数（人）', fontsize=12)
ax2.set_title('10小区老人总数变化趋势', fontsize=14)
ax2.set_xticks(x_years)
ax2.set_xticklabels(['当前', '第1年', '第2年', '第3年', '第4年', '第5年'], rotation=30)
ax2.legend(fontsize=10, frameon=True)
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/问题1_老人数量变化趋势.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题1_老人数量变化趋势.png")

# 图2：第5年末各小区理论需求 vs 约束需求对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：各小区服务需求总量对比
x_pos = np.arange(N)
width = 0.35
t_demand_total = theoretical_demand.sum(axis=1)
c_demand_total = constrained_demand.sum(axis=1)

bars1 = ax1.bar(x_pos - width/2, t_demand_total, width, color='#2E86AB', alpha=0.85, label='理论需求')
bars2 = ax1.bar(x_pos + width/2, c_demand_total, width, color='#F18F01', alpha=0.85, label='约束需求')
ax1.set_xlabel('小区', fontsize=12)
ax1.set_ylabel('月服务总需求（次/月）', fontsize=12)
ax1.set_title('第5年末各小区服务需求对比', fontsize=14)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(communities)
ax1.legend(fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

# 标注缩减率
for k in range(N):
    red = (1 - c_demand_total[k] / t_demand_total[k]) * 100
    if red > 0.5:
        ax1.annotate(f'-{red:.1f}%', (x_pos[k], c_demand_total[k] + 50),
                    ha='center', fontsize=8, color='#C1121F')

# 右：各项服务需求分布
service_theo = theoretical_demand.sum(axis=0)
service_const = constrained_demand.sum(axis=0)
x_s = np.arange(6)
width_s = 0.35
ax2.bar(x_s - width_s/2, service_theo, width_s, color='#2E86AB', alpha=0.85, label='理论需求')
ax2.bar(x_s + width_s/2, service_const, width_s, color='#F18F01', alpha=0.85, label='约束需求')
ax2.set_xlabel('服务项目', fontsize=12)
ax2.set_ylabel('月服务总需求（次/月）', fontsize=12)
ax2.set_title('各项服务月需求总量对比', fontsize=14)
ax2.set_xticks(x_s)
ax2.set_xticklabels(services, fontsize=9)
ax2.legend(fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('figures/问题1_服务需求对比.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题1_服务需求对比.png")

# 图3：三类老人结构变化热力图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左：各小区当前老人结构
structure_current = np.zeros((N, 3))
for k in range(N):
    total_k = S_history[k, 0] + H_history[k, 0] + D_history[k, 0]
    structure_current[k, 0] = S_history[k, 0] / total_k * 100
    structure_current[k, 1] = H_history[k, 0] / total_k * 100
    structure_current[k, 2] = D_history[k, 0] / total_k * 100

im1 = ax1.imshow(structure_current.T, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
ax1.set_xticks(range(N))
ax1.set_xticklabels(communities)
ax1.set_yticks(range(3))
ax1.set_yticklabels(['自理', '半失能', '失能'])
ax1.set_title('当前老人结构 (%)', fontsize=14)
for i in range(3):
    for j in range(N):
        ax1.text(j, i, f'{structure_current[j, i]:.1f}', ha='center', va='center',
                fontsize=8, color='white' if structure_current[j, i] > 50 else 'black')
plt.colorbar(im1, ax=ax1, shrink=0.8)

# 右：第5年末各小区老人结构
structure_y5 = np.zeros((N, 3))
for k in range(N):
    total_k = S_history[k, 5] + H_history[k, 5] + D_history[k, 5]
    structure_y5[k, 0] = S_history[k, 5] / total_k * 100
    structure_y5[k, 1] = H_history[k, 5] / total_k * 100
    structure_y5[k, 2] = D_history[k, 5] / total_k * 100

im2 = ax2.imshow(structure_y5.T, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
ax2.set_xticks(range(N))
ax2.set_xticklabels(communities)
ax2.set_yticks(range(3))
ax2.set_yticklabels(['自理', '半失能', '失能'])
ax2.set_title('第5年末老人结构 (%)', fontsize=14)
for i in range(3):
    for j in range(N):
        ax2.text(j, i, f'{structure_y5[j, i]:.1f}', ha='center', va='center',
                fontsize=8, color='white' if structure_y5[j, i] > 50 else 'black')
plt.colorbar(im2, ax=ax2, shrink=0.8)

plt.tight_layout()
plt.savefig('figures/问题1_老人结构热力图.png', dpi=300, bbox_inches='tight')
plt.close()
print("  [OK] figures/问题1_老人结构热力图.png")

# ============================================================
# 保存结果到CSV
# ============================================================
# 人口预测结果
pop_rows = []
for t_idx in range(6):
    yr = '当前' if t_idx == 0 else f'第{t_idx}年末'
    for k in range(N):
        pop_rows.append({
            '年份': yr, '小区': communities[k],
            '自理老人': int(round(S_history[k, t_idx])),
            '半失能老人': int(round(H_history[k, t_idx])),
            '失能老人': int(round(D_history[k, t_idx])),
            '合计': int(round(S_history[k, t_idx] + H_history[k, t_idx] + D_history[k, t_idx]))
        })

pop_df = pd.DataFrame(pop_rows)
pop_df.to_csv('results/问题1_人口预测结果.csv', index=False, encoding='utf-8-sig')
print("\n[OK] results/问题1_人口预测结果.csv")

# 服务需求结果（第5年末）
demand_rows = []
for k in range(N):
    row = {'小区': communities[k]}
    for s_idx in range(6):
        row[f'{services[s_idx]}_理论'] = int(round(theoretical_demand[k, s_idx]))
        row[f'{services[s_idx]}_约束'] = int(round(constrained_demand[k, s_idx]))
    row['理论总需求'] = int(round(np.sum(theoretical_demand[k, :])))
    row['约束总需求'] = int(round(np.sum(constrained_demand[k, :])))
    demand_rows.append(row)

demand_df = pd.DataFrame(demand_rows)
demand_df.to_csv('results/问题1_服务需求预测.csv', index=False, encoding='utf-8-sig')
print("[OK] results/问题1_服务需求预测.csv")

# 详细结果TXT
with open('results/问题1_详细结果.txt', 'w', encoding='utf-8') as f:
    f.write("问题1：未来五年老人数量与服务需求量预测 - 详细结果\n")
    f.write("=" * 70 + "\n\n")
    f.write("1.1 人口递推预测模型参数：\n")
    f.write(f"  自然死亡率 d = {d*100}%\n")
    f.write(f"  新增老人率 r = {r_new*100}%\n")
    f.write(f"  自理→半失能 α = {alpha*100}%\n")
    f.write(f"  半失能→失能 β = {beta*100}%\n\n")

    for t_idx in range(6):
        yr = '当前' if t_idx == 0 else f'第{t_idx}年末'
        f.write(f"\n{yr}：\n")
        f.write(f"{'小区':>4} {'自理':>8} {'半失能':>8} {'失能':>8} {'合计':>8}\n")
        for k in range(N):
            sk = int(round(S_history[k, t_idx]))
            hk = int(round(H_history[k, t_idx]))
            dk = int(round(D_history[k, t_idx]))
            f.write(f"{communities[k]:>4} {sk:>8} {hk:>8} {dk:>8} {sk+hk+dk:>8}\n")

    f.write("\n\n1.2 第5年末理论服务需求（次/月）：\n")
    f.write(f"{'小区':>4} " + " ".join([f"{s:>8}" for s in services]) + f" {'合计':>8}\n")
    for k in range(N):
        vals = [f"{int(round(theoretical_demand[k, s])):>8}" for s in range(6)]
        total = int(round(np.sum(theoretical_demand[k, :])))
        f.write(f"{communities[k]:>4} " + " ".join(vals) + f" {total:>8}\n")

    f.write("\n\n1.3 第5年末约束后服务需求（次/月）：\n")
    for k in range(N):
        vals = [f"{int(round(constrained_demand[k, s])):>8}" for s in range(6)]
        total = int(round(np.sum(constrained_demand[k, :])))
        f.write(f"{communities[k]:>4} " + " ".join(vals) + f" {total:>8}\n")

print("[OK] results/问题1_详细结果.txt")

# 保存中间结果供Q2/Q3/Q4使用
np.savez('results/问题1_中间结果.npz',
    S5=S5, H5=H5, D5=D5,
    constrained_demand=constrained_demand,
    theoretical_demand=theoretical_demand,
    income=income, communities=communities,
    services=services, demand_rates=demand_rates,
    service_prices=service_prices, service_costs=service_costs,
    consumption_caps=consumption_caps,
    constrained_demand_by_type=constrained_demand_by_type)
print("[OK] results/问题1_中间结果.npz (共享数据)")

print("\n" + "=" * 70)
print("问题1求解完成！")
print("=" * 70)
