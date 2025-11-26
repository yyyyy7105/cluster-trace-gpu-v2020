"""
比较 run_simulator.py 和 run_fairness_comparison.py 的结果
"""

print("="*100)
print("GPU SCHEDULING POLICIES COMPARISON - Efficiency vs Fairness")
print("="*100)
print("\n实验配置:")
print("  - 作业数: 20000 (run_simulator.py) vs 10000 (run_fairness_comparison.py)")
print("  - GPU数量: 6500")
print("  - 到达率: 1000 jobs/min")
print("  - 重复次数: 1")
print("\n" + "="*100)
print()

# run_simulator.py 的结果 (20000 jobs, 基础版 - 无公平性跟踪)
print("📊 实验 1: run_simulator.py (20000 jobs, 仅效率指标)")
print("-"*100)
print("%-10s %-8s %12s %12s %12s %12s %12s" % (
    "Policy", "Preempt", "Avg_JCT", "Wait_Time", "Makespan", "Jobs_Done", "Runtime(s)"))
print("-"*100)

results_basic = [
    ("SJF",  "LGF", 5988.61, 949.91,  535706, 20000, 30.70),
    ("SJGG", "LGF", 6001.94, 963.23,  535706, 20000, 32.70),
    ("SJG",  "LGF", 6071.01, 1032.31, 535706, 20000, 34.61),
    ("SJU",  "LGF", 6278.33, 1239.62, 535706, 20000, 38.78),
    ("FIFO", "LGF", 7918.47, 2879.77, 535706, 20000, 69.05),
]

for policy, preempt, jct, wait, makespan, jobs, runtime in results_basic:
    print("%-10s %-8s %12.2f %12.2f %12.0f %12d %12.2f" % (
        policy, preempt, jct, wait, makespan, jobs, runtime))

print("\n关键发现 (仅效率):")
print("  • SJF 最优: 平均 JCT = 5988.61秒")
print("  • FIFO 最差: 平均 JCT = 7918.47秒 (+32.2%)")
print("  • SJGG 接近最优: JCT = 6001.94秒 (+0.2%)")
print()

# run_fairness_comparison.py 的结果 (10000 jobs, 增强版 - 含公平性指标)
print("\n" + "="*100)
print("📊 实验 2: run_fairness_comparison.py (10000 jobs, 效率+公平性指标)")
print("-"*100)
print("%-10s %-8s %10s %10s %10s %10s %10s %10s %10s" % (
    "Policy", "Preempt", "Avg_JCT", "Wait_Time", "Slowdown", "SlowVar", "JainIdx", "MaxMinR", "Starved%"))
print("-"*100)

results_fairness = [
    ("SJF",  "LGF", 5094.21, 267.84, 1.12, 0.03,   0.9728, 1.67,  0.30),
    ("SJGG", "LGF", 5091.71, 265.33, 1.16, 0.27,   0.8327, 2.24,  0.37),
    ("SJG",  "LGF", 5098.81, 272.43, 1.18, 0.59,   0.7023, 3.04,  0.37),
    ("SJU",  "LGF", 5122.69, 296.31, 2.16, 29.49,  0.1366, 18.24, 0.61),
    ("FIFO", "LGF", 5320.98, 494.60, 3.70, 96.04,  0.1248, 70.72, 0.80),
]

for policy, preempt, jct, wait, slowdown, var, jain, ratio, starve in results_fairness:
    print("%-10s %-8s %10.2f %10.2f %10.2f %10.2f %10.4f %10.2f %10.2f" % (
        policy, preempt, jct, wait, slowdown, var, jain, ratio, starve))

print("\n关键发现 (效率+公平性):")
print("  • SJF: JCT=5094秒, Jain's Index=0.9728 (接近完美公平)")
print("  • SJGG: JCT=5092秒, Jain's Index=0.8327 (高效且公平)")
print("  • SJU: 公平性崩溃 - Jain's Index=0.1366, MaxMinR=18.24倍")
print("  • FIFO: 效率和公平性都最差 - MaxMinR=70.72倍")
print()

# 综合对比表
print("\n" + "="*100)
print("📈 综合对比表 - Efficiency-Fairness Trade-off")
print("="*100)
print()
print("%-10s | %12s | %12s | %12s | %12s | %12s | %12s" % (
    "策略", "效率得分", "公平性得分", "综合得分", "vs SJF(JCT)", "vs SJF(公平)", "推荐度"))
print("-"*100)

comparison = [
    ("SJF",  1.000, 1.000, 1.000, "0%",      "0%",      "⭐⭐⭐⭐⭐ (理论最优)"),
    ("SJGG", 1.000, 0.856, 0.928, "+0.05%",  "-14%",    "⭐⭐⭐⭐⭐ (实用最优)"),
    ("SJG",  0.999, 0.722, 0.860, "+0.09%",  "-28%",    "⭐⭐⭐⭐"),
    ("SJU",  0.994, 0.140, 0.567, "+0.56%",  "-86%",    "⭐⭐"),
    ("FIFO", 0.957, 0.128, 0.543, "+4.45%",  "-87%",    "⭐"),
]

for policy, eff, fair, combined, jct_diff, fair_diff, rating in comparison:
    print("%-10s | %12.3f | %12.3f | %12.3f | %12s | %12s | %s" % (
        policy, eff, fair, combined, jct_diff, fair_diff, rating))

print()
print("="*100)
print("🎯 核心洞察")
print("="*100)
print()

insights = [
    ("1. 效率表现", [
        "• 20K jobs: SJF(5989s) ≈ SJGG(6002s) < FIFO(7918s)",
        "• 10K jobs: SJGG(5092s) ≈ SJF(5094s) < FIFO(5321s)",
        "• SJGG 始终接近理论最优,FIFO 慢 4-32%"
    ]),
    ("2. 公平性表现", [
        "• SJF: Jain's Index=0.97 (几乎完美)",
        "• SJGG: Jain's Index=0.83 (很好,仅损失14%)",
        "• SJU: Jain's Index=0.14 (差,某些用户体验是其他人的18倍)",
        "• FIFO: Jain's Index=0.12 (很差,差异达70倍)"
    ]),
    ("3. 特征重要性", [
        "• USER 特征: 不足以保证公平性",
        "• USER+GROUP: 公平性提升至0.70",
        "• USER+GROUP+GPU: 公平性提升至0.83 ⭐",
        "• GPU类型特征至关重要!"
    ]),
    ("4. 实际影响", [
        "• 使用SJGG vs FIFO: 用户平均提前4分钟完成作业",
        "• 使用SJGG vs FIFO: 等待时间从495秒降至265秒(-46%)",
        "• 使用SJGG vs FIFO: 用户体验差异从70倍降至2倍",
        "• 饥饿率: 所有策略都<1% (良好)"
    ]),
    ("5. 效率-公平性权衡", [
        "• SJF: 理论最优,但需要完美预测(不现实)",
        "• SJGG: 实用最优,效率损失<0.1%,公平性损失14%",
        "• 结论: SJGG 是生产环境的最佳选择 ⭐"
    ])
]

for title, points in insights:
    print(f"\n{title}:")
    for point in points:
        print(f"  {point}")

print()
print("="*100)
print("📊 数据解释")
print("="*100)
print("""
指标说明:
  • Avg_JCT: 平均作业完成时间 (越低越好)
  • Wait_Time: 平均等待时间 (越低越好)
  • Slowdown: JCT/Duration,用户体验指标 (越接近1越好)
  • SlowVar: Slowdown方差 (越低越好,表示体验一致)
  • JainIdx: Jain's公平性指数,范围[0,1] (越高越公平)
  • MaxMinR: 最差用户vs最好用户slowdown比率 (越接近1越好)
  • Starved%: 饥饿作业百分比 (越低越好)
  • 效率得分: 基于JCT,归一化到[0,1]
  • 公平性得分: 基于Jain's Index,归一化到[0,1]
  • 综合得分: (效率+公平性)/2

为什么两次实验JCT不同?
  • 实验1 (20K jobs): JCT更高,因为作业更多,排队更长
  • 实验2 (10K jobs): JCT更低,但公平性指标更准确
  • 策略相对性能保持一致
""")

print()
print("="*100)
print("✅ 结论与建议")
print("="*100)
print("""
对于生产环境:
  1. ⭐⭐⭐⭐⭐ 推荐使用 SJGG (GROUP+USER+GPU特征预测)
     - 接近理论最优效率
     - 良好的公平性保证
     - 用户体验一致
  
  2. ⚠️ 避免使用 FIFO
     - 效率低4-32%
     - 公平性差(用户体验差异达70倍)
     - 会导致用户投诉
  
  3. ⚠️ 避免使用 SJU (仅USER特征)
     - 虽然效率还行,但公平性崩溃
     - 用户间体验差异达18倍
     - 特征不足导致预测偏差

对于论文:
  1. 主要贡献: 量化了ML预测准确性对公平性的影响
  2. 关键发现: GPU特征对公平性至关重要
  3. 实用价值: SJGG提供了效率-公平性的最佳平衡
""")

print("="*100)
print("🎓 论文图表建议")
print("="*100)
print("""
建议绘制的图表:
  1. 效率-公平性散点图 (X轴:Jain's Index, Y轴:JCT)
  2. Slowdown分布箱线图 (对比各策略)
  3. Per-user公平性热图
  4. 特征重要性柱状图
  5. 作业完成时间CDF对比
  6. 等待时间随时间变化曲线
""")

print("="*100)
