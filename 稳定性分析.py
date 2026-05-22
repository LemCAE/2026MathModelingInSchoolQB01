"""
稳定性分析：GA(Q2) + DE(Q3) 各运行10次，报告均值±标准差
"""
import time, warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("稳定性分析：GA选址(Q2) 10次 + DE定价(Q3) 10次")
print("=" * 70)

# ============================================================
# 加载公共数据
# ============================================================
import numpy as np

data1 = np.load('results/问题1_中间结果.npz', allow_pickle=True)
S5 = data1['S5']; H5 = data1['H5']; D5 = data1['D5']
constrained_demand = data1['constrained_demand']
communities = list(data1['communities'])

N = 10
elderly_total = S5 + H5 + D5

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

build_costs = np.array([18, 32, 45])
daily_op_cost = np.array([2000, 3200, 4400])
daily_capacity = np.array([1000, 2000, 3000])
monthly_capacity_arr = daily_capacity * 30
BUDGET = 120
SERVICE_RADIUS = 1000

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

# ---- Q2: satisfaction-driven assignment ----
def assign_by_satisfaction(station_sizes):
    if len(station_sizes) == 0:
        return {}, {}, {}, np.zeros(N), 0.0
    station_cap = {idx: monthly_capacity_arr[sz-1] for idx, sz in station_sizes}
    comm_monthly_total = constrained_demand.sum(axis=1)
    S2_values = {si: 1.0 for si, _ in station_sizes}
    prev = {}
    for _ in range(30):
        assignment = {}
        for k in range(N):
            best_si, best_s = None, -1.0
            for si, _ in station_sizes:
                d = dist_matrix[k, si]
                if d > SERVICE_RADIUS: continue
                s = 0.2*calc_distance_satisfaction(d) + 0.3*S2_values[si] + 0.5*1.0
                if s > best_s: best_s = s; best_si = si
            if best_si is not None: assignment[k] = best_si
        station_eff = {si: 0.0 for si, _ in station_sizes}
        for k, si in assignment.items():
            d = dist_matrix[k, si]
            s = np.clip(0.2*calc_distance_satisfaction(d) + 0.3*S2_values[si] + 0.5*1.0, 0.6, 1.0)
            station_eff[si] += comm_monthly_total[k] * s
        new_S2 = {}
        for si, _ in station_sizes:
            util = station_eff[si]/station_cap[si] if station_cap[si] > 0 else 0
            new_S2[si] = calc_utilization_satisfaction(min(util, 1.0))
        if assignment == prev: break
        prev = assignment.copy()
        S2_values = new_S2.copy()
    community_sat = np.zeros(N); covered = 0.0
    for k in range(N):
        si = assignment.get(k)
        if si is not None:
            d = dist_matrix[k, si]
            s = np.clip(0.2*calc_distance_satisfaction(d) + 0.3*new_S2[si] + 0.5*1.0, 0.6, 1.0)
            community_sat[k] = s; covered += elderly_total[k]
    util_final = {}
    for si, _ in station_sizes:
        util_final[si] = station_eff[si]/station_cap[si] if station_cap[si] > 0 else 0
    return assignment, station_eff, util_final, community_sat, covered

# ---- GA ----
def run_ga(seed):
    np.random.seed(seed)
    POP, GENS = 100, 400
    def create_ind():
        ind = np.zeros(N, dtype=int)
        ns = np.random.randint(2, 6)
        sites = np.random.choice(N, ns, replace=False)
        for k in sites: ind[k] = np.random.randint(1, 4)
        cost = sum(build_costs[vi-1] for vi in ind if vi > 0)
        while cost > BUDGET:
            sl = [k for k in range(N) if ind[k] > 0]
            if not sl: break
            k = np.random.choice(sl)
            ind[k] = ind[k]-1 if ind[k] > 1 else 0
            cost = sum(build_costs[vi-1] for vi in ind if vi > 0)
        return ind

    def fitness(ind):
        tc = sum(build_costs[vi-1] for vi in ind if vi > 0)
        if tc > BUDGET: return -10, 0, 0, tc, 0, {}
        ss = [(i, vi) for i, vi in enumerate(ind) if vi > 0]
        if not ss: return -10, 0, 0, 0, 0, {}
        ass, ld, ut, cs, cv = assign_by_satisfaction(ss)
        if not ass: return -5, 0, 0, tc, len(ss), {}
        cov = cv / elderly_total.sum()
        ci = list(ass.keys())
        sat = np.mean(cs[ci]) if ci else 0
        f = 0.5*cov + 0.5*sat
        return f, cov, sat, tc, len(ss), {'assignment': ass, 'station_sizes': ss}

    pop = [create_ind() for _ in range(POP)]
    best_f = -np.inf; best_ind = None; best_det = None
    for gen in range(GENS):
        res = [(fitness(ind), ind) for ind in pop]
        res.sort(key=lambda x: x[0][0], reverse=True)
        if res[0][0][0] > best_f:
            best_f = res[0][0][0]; best_ind = res[0][1].copy(); best_det = res[0][0][5]
        elites = [r[1].copy() for r in res[:5]]
        new_pop = elites.copy()
        while len(new_pop) < POP:
            p1 = res[np.random.randint(0, POP//2)][1]
            p2 = res[np.random.randint(0, POP//2)][1]
            c1, c2 = p1.copy(), p2.copy()
            mask = np.random.random(N) < 0.5
            c1[mask], c2[mask] = p2[mask].copy(), p1[mask].copy()
            for c in [c1, c2]:
                if np.random.random() < 0.15:
                    k = np.random.randint(N)
                    opts = [0,1,2,3]; opts.remove(c[k]); c[k] = np.random.choice(opts)
                cost_c = sum(build_costs[vi-1] for vi in c if vi > 0)
                while cost_c > BUDGET:
                    sl = [k for k in range(N) if c[k] > 0]
                    if not sl: break
                    kk = np.random.choice(sl)
                    c[kk] = c[kk]-1 if c[kk] > 1 else 0
                    cost_c = sum(build_costs[vi-1] for vi in c if vi > 0)
            new_pop.append(c1)
            if len(new_pop) < POP: new_pop.append(c2)
        pop = new_pop[:POP]
    f, cov, sat, cost, ns, det = fitness(best_ind)
    return best_ind, cov, sat, cost, det['assignment']

# ---- Run GA 10 times ----
print("\n【Q2 遗传算法稳定性 - 10次运行】")
ga_best_ind = None
ga_best_f = -np.inf
covs, sats, costs = [], [], []

for seed in range(10):
    t0 = time.time()
    ga_ind, cov, sat, cost, ass = run_ga(seed)
    f = 0.5*cov + 0.5*sat
    covs.append(cov); sats.append(sat); costs.append(cost)
    n_st = len([1 for v in ga_ind if v > 0])
    n_cov = len(ass)
    print(f"  seed={seed}: fit={f:.4f}, cov={cov*100:.1f}%, sat={sat:.4f}, "
          f"cost={cost:.0f}万, stations={n_st}, covered={n_cov}/10, time={time.time()-t0:.1f}s")
    if f > ga_best_f:
        ga_best_f = f; ga_best_ind = ga_ind

print(f"\n  GA 10次汇总: cov={np.mean(covs)*100:.1f}±{np.std(covs)*100:.1f}%, "
      f"sat={np.mean(sats):.4f}±{np.std(sats):.4f}, fit={0.5*np.mean(covs)+0.5*np.mean(sats):.4f}±{0.5*(np.std(covs)+np.std(sats)):.4f}")

# ---- Save best GA result as consensus ----
best_ss = [(i, int(ga_best_ind[i])) for i in range(N) if ga_best_ind[i] > 0]
np.savez('results/问题2_最优方案.npz',
    best_individual=ga_best_ind, station_sizes=best_ss,
    assignment=dict(assign_by_satisfaction(best_ss)[0]),
    coverage=np.mean(covs), avg_satisfaction=np.mean(sats),
    total_cost=np.mean(costs))
print("  [OK] best saved to 问题2_最优方案.npz")

# ============================================================
# Q3 DE stability
# ============================================================
from scipy.optimize import differential_evolution, NonlinearConstraint

service_prices_base = np.array([10, 20, 30, 28, 25, 0])
service_costs_base = np.array([8, 16, 24, 23, 20, 8])
daily_subsidy_caps = {1: 1000, 2: 1800, 3: 2600}
depreciation_years = 20
daily_op_cost_arr = daily_op_cost

def calc_price_satisfaction(pr):
    if pr <= 1.00: return 1.00
    elif pr <= 1.10: return 0.90
    elif pr <= 1.20: return 0.75
    else: return 0.60

print("\n【Q3 差分进化稳定性 - 每站10次】")

for idx, sz in best_ss:
    assigned = [k for k in range(N) if assign_by_satisfaction(best_ss)[0].get(k) == idx]
    comm = communities[idx]
    op_annual = daily_op_cost_arr[sz-1]*365
    dep_annual = build_costs[sz-1]*10000/depreciation_years
    fixed_cost = op_annual + dep_annual
    cap_t = monthly_capacity_arr[sz-1]

    profits = []; sat_vals = []

    for seed2 in range(10):
        def objective(prices):
            p_full = np.append(prices, 0.0)
            pr_list = p_full/(service_prices_base+1e-10)
            S3_p = np.array([calc_price_satisfaction(pr) for pr in pr_list])
            total_s = 0.0
            for kk in assigned:
                kd = constrained_demand[kk, :]
                kt = kd.sum()
                wS3 = np.sum(kd*S3_p)/kt if kt > 0 else 1.0
                S1 = calc_distance_satisfaction(dist_matrix[kk, idx])
                s = np.clip(0.2*S1 + 0.3*0.85 + 0.5*wS3, 0.6, 1.0)
                total_s += s
            return -total_s/len(assigned)

        def calc_fin(prices):
            p_full = np.append(prices, 0.0)
            pr_list = p_full/(service_prices_base+1e-10)
            S3_p = np.array([calc_price_satisfaction(pr) for pr in pr_list])
            tr, td, ts = 0.0, 0.0, 0.0
            for kk in assigned:
                kd = constrained_demand[kk, :]
                kt = kd.sum()
                wS3 = np.sum(kd*S3_p)/kt if kt > 0 else 1.0
                S1 = calc_distance_satisfaction(dist_matrix[kk, idx])
                s = np.clip(0.2*S1 + 0.3*0.85 + 0.5*wS3, 0.6, 1.0)
                for si in range(6):
                    eff = kd[si]*s
                    tr += eff*p_full[si]; td += eff*service_costs_base[si]
                    if si < 5: ts += eff*2
            ms = min(ts, daily_subsidy_caps[sz]*30)
            ar = tr*12; asub = ms*12; adc = td*12
            prof = ar+asub-adc-op_annual-dep_annual
            return prof/fixed_cost*100, ar, asub, adc, prof

        def c_upper(p): return 8.0 - calc_fin(p)[0]
        def c_lower(p): return calc_fin(p)[0]
        boundaries = [(sc*0.95, bp*1.3) for bp,sc in zip(service_prices_base[:5], service_costs_base[:5])]
        try:
            result = differential_evolution(
                objective, boundaries,
                constraints=(NonlinearConstraint(c_upper,0,np.inf),
                            NonlinearConstraint(c_lower,0,np.inf)),
                maxiter=800, popsize=30, seed=seed2*100, polish=True, disp=False)
            pr, _, _, _, _ = calc_fin(result.x)
            profits.append(max(0, pr))
            sat_vals.append(-result.fun)
        except:
            profits.append(0); sat_vals.append(0)

    print(f"  {comm}(规模{sz}): profit_rate={np.mean(profits):.2f}±{np.std(profits):.2f}%, "
          f"sat={np.mean(sat_vals):.4f}±{np.std(sat_vals):.4f}")

print("\n" + "=" * 70)
print("稳定性分析完成")
print("=" * 70)
