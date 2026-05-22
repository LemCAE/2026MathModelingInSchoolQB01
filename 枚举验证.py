"""枚举验证：140万预算下是否存在优于基准的方案"""
import numpy as np, time
from itertools import product

ROOT = "D:/Project/MathModeling2026InSchool/QB01"
data1 = np.load(f'{ROOT}/results/问题1_中间结果.npz', allow_pickle=True)
S5, H5, D5 = data1['S5'], data1['H5'], data1['D5']
constrained_demand = data1['constrained_demand']
elderly_total = S5 + H5 + D5
N = 10

dist = np.array([
    [0,600,1200,900,1500,1800,1300,700,1100,500],
    [600,0,800,500,1100,1400,900,400,700,300],
    [1200,800,0,700,600,900,500,900,600,700],
    [900,500,700,0,800,1100,600,300,500,400],
    [1500,1100,600,800,0,500,400,1000,500,800],
    [1800,1400,900,1100,500,0,500,1200,700,1100],
    [1300,900,500,600,400,500,0,800,400,600],
    [700,400,900,300,1000,1200,800,0,600,300],
    [1100,700,600,500,500,700,400,600,0,400],
    [500,300,700,400,800,1100,600,300,400,0],
], dtype=float)

build = np.array([18,32,45])
daily_cap = np.array([1000,2000,3000])
mo_cap = daily_cap*30
SERVICE_RADIUS = 1000

def s1(d):
    if d<=300: return 1.0
    elif d<=500: return 0.9
    elif d<=650: return 0.75
    elif d<=1000: return 0.6
    else: return 0.0

def s2(u):
    if u<=0.6: return 1.0
    elif u<=0.75: return 0.93
    elif u<=0.85: return 0.85
    elif u<=0.95: return 0.72
    elif u<=1.0: return 0.6
    else: return 0.4

def eval_one(ss):
    if not ss: return -1,0,0,0,{}
    total_cost = sum(build[sz-1] for _,sz in ss)
    if total_cost > 140: return -1,0,0,total_cost,{}
    cap = {idx: mo_cap[sz-1] for idx,sz in ss}
    comm_tot = constrained_demand.sum(axis=1)
    s2v = {si:1.0 for si,_ in ss}; prev = {}
    for _ in range(30):
        ass = {}
        for k in range(N):
            best_si, best_s = None, -1.0
            for si,_ in ss:
                d = dist[k,si]
                if d>SERVICE_RADIUS: continue
                s = 0.2*s1(d) + 0.3*s2v[si] + 0.5*1.0
                if s>best_s: best_s=s; best_si=si
            if best_si is not None: ass[k]=best_si
        eff = {si:0.0 for si,_ in ss}
        for k,si in ass.items():
            dd = dist[k,si]
            ss_k = np.clip(0.2*s1(dd)+0.3*s2v[si]+0.5*1.0, 0.6, 1.0)
            eff[si] += comm_tot[k]*ss_k
        new_s2 = {}
        for si,_ in ss:
            u = eff[si]/cap[si] if cap[si]>0 else 0
            new_s2[si] = s2(min(u,1.0))
        if ass==prev: break
        prev=ass.copy(); s2v=new_s2.copy()
    if not ass: return -2,0,0,total_cost,{}
    csat = np.zeros(N); cov = 0.0
    for k in range(N):
        si = ass.get(k)
        if si is not None:
            dd = dist[k,si]
            csat[k] = np.clip(0.2*s1(dd)+0.3*new_s2[si]+0.5*1.0, 0.6, 1.0)
            cov += elderly_total[k]
    cov_r = cov/elderly_total.sum()
    ci = list(ass.keys())
    sat = np.mean(csat[ci]) if ci else 0
    return 0.5*cov_r+0.5*sat, cov_r, sat, total_cost, {'cost':total_cost, 'stations':ss, 'cov':cov_r, 'sat':sat}

print("生成所有有效配置并评估...")
t0 = time.time()

all_results = []
count = 0
for combo in product([0,1,2,3], repeat=N):
    cost = sum(build[c-1] for c in combo if c>0)
    if 0 < cost <= 140:
        ss = [(i,c) for i,c in enumerate(combo) if c>0]
        if len(ss) <= 7:
            r = eval_one(ss)
            all_results.append(r)
            count += 1
            if count % 5000 == 0:
                print(f"  {count} 配置, {time.time()-t0:.0f}s")

valid = [r for r in all_results if r[0]>0]
valid.sort(key=lambda x: x[0], reverse=True)

print(f"\n总配置: {count}, 有效: {len(valid)}, 用时: {time.time()-t0:.0f}s")

print(f"\n=== Top 15 ===")
for i, (f, cov, sat, cost, det) in enumerate(valid[:15]):
    stations = det['stations']
    desc = ','.join([f"{chr(65+idx)}({'小中大'[sz-1]})" for idx,sz in stations])
    print(f"#{i+1:2d}: fit={f:.4f}, cov={cov*100:.0f}%, sat={sat:.4f}, cost={cost}万, "
          f"n={len(stations)}, [{desc}]")

under109 = [r for r in valid if r[3]<=109]
over109  = [r for r in valid if 109<r[3]<=140]
print(f"\n预算≤109万最优: fit={under109[0][0]:.4f}, cost={under109[0][3]}万, n={len(under109[0][4]['stations'])}站")
if over109:
    print(f"预算109-140万最优: fit={over109[0][0]:.4f}, cost={over109[0][3]}万, n={len(over109[0][4]['stations'])}站")
    delta = over109[0][0] - under109[0][0]
    print(f"额外预算适应度提升: Δfit={delta:.4f} ({(delta/under109[0][0]*100):.2f}%)")
else:
    print("预算109-140万: 无预算≤109万的方案")
