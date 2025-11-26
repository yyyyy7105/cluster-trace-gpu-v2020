# usage: python run_fairness_comparison.py

"""
Run fairness comparison experiments across different scheduling policies.
This script evaluates efficiency-fairness trade-offs.
"""

from simulator import Simulator
from utils import print_fn, ALLOC_POLICY_DICT, PREEMPT_POLICY_DICT
from ml_runtime_model import RuntimeLinearModel, OnlineRuntimeTrainer
import os
import time
import logging
import argparse
from pathlib import Path

DATE = "%02d%02d" % (time.localtime().tm_mon, time.localtime().tm_mday)

# INPUT TRACE FILE
CSV_FILE_PATH = Path(__file__).parent / 'traces/pai/'
DESCRIBE_FILE = None
CSV_FILE = 'pai_job_duration_estimate_100K.csv'

parser = argparse.ArgumentParser(description='Fairness Comparison Simulator.')
parser.add_argument("-r", "--arrival_rate", help="Arrival Rate", type=int, default=1000)
parser.add_argument("-n", "--num_jobs", help="Num of Jobs", type=int, default=5000)
parser.add_argument("-g", "--num_gpus", help="Num of GPUs", type=int, default=6500)
parser.add_argument("-p", "--repeat", help='Repeat', type=int, default=1)
parser.add_argument("-t", "--starvation_threshold", help='Starvation Threshold (seconds)', type=int, default=3600)
parser.add_argument("--runtime_model", type=Path, default=None, help="Path to saved runtime model (.npz) for SJML")
parser.add_argument("--online_update", action="store_true", help="Enable online retraining of runtime model during simulation")
args = parser.parse_args()

NUM_JOBS = args.num_jobs
ARRIVAL_RATE = args.arrival_rate
NUM_GPUS = args.num_gpus
REPEAT = args.repeat
STARVATION_THRESHOLD = args.starvation_threshold
runtime_predictor = RuntimeLinearModel.load(args.runtime_model) if args.runtime_model else None
if runtime_predictor is not None and args.online_update:
    runtime_predictor = OnlineRuntimeTrainer(runtime_predictor, update_interval=250, max_samples=20000, l2=1e-3)
SORT_NODE_POLICY = 3  # Load balancing

MAX_TIME = int(1e9)
VERBOSE = 0
LOG_LEVEL = logging.WARNING

NUM_NODES = 1
NUM_CPUS = round(23.22 * NUM_GPUS)
HETERO = False
PATTERN = 0
GPU_TYPE_MATCHING = 0

EXPORT_JOB_STATS = True
EXPORT_CLUSTER_UTIL = False
ENABLE_FAIRNESS = True  # Enable fairness tracking

RANDOM_SEED = 42
NUM_SPARE_NODE = 0
SORT_BY_JCT = True

# Logging
LOG_DIR = Path(__file__).parent / 'logs'
comments = '%dg_%dn_h%d_%dp_%dsn_%dgt-%dar-%dj-%dx-%dr-fairness' % (
    NUM_GPUS, NUM_NODES, HETERO, PATTERN, SORT_NODE_POLICY, 
    GPU_TYPE_MATCHING, ARRIVAL_RATE, NUM_JOBS, REPEAT, RANDOM_SEED)

log_time = int(time.time() % 100000)
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

log_file = LOG_DIR / ("%s-%s-%s-%s.log" % (DATE, CSV_FILE, log_time, comments))
logging.basicConfig(level=LOG_LEVEL, format="%(message)s", filename=log_file, filemode='a')
describe_file = CSV_FILE_PATH / DESCRIBE_FILE if DESCRIBE_FILE is not None else None

# Result dictionaries
results_dict = {}
fairness_dict = {}

print("log_file: %s" % log_file)
print("="*80)
print("%d_Jobs_repeated_%d_times - FAIRNESS COMPARISON" % (NUM_JOBS, REPEAT))
print("="*80)
print("%-10s %-6s %10s %10s %10s %10s %10s %10s %10s" % (
    "Policy", "Prempt", "Avg_JCT", "Wait_Time", "Slowdown", "SlowVar", "JainIdx", "MaxMinR", "Starved%"))
print("-"*80)

# Test different policies
alloc_policies = [0, 1, 2, 4, 8]  # SJF, SJU, SJG, SJGG, FIFO
if runtime_predictor is not None:
    alloc_policies.append(9)  # SJML

for alloc_policy in alloc_policies:
    for preempt_policy in [2]:  # LGF
        key = (alloc_policy, preempt_policy)
        policy_name = ALLOC_POLICY_DICT.get(alloc_policy, str(alloc_policy))
        preempt_name = PREEMPT_POLICY_DICT.get(preempt_policy, str(preempt_policy))
        
        start_time = time.time()
        print_fn("\n###### Testing: %s + %s ######" % (policy_name, preempt_name))
        
        simulator = Simulator(
            csv_file=CSV_FILE_PATH / CSV_FILE,
            alloc_policy=alloc_policy,
            preempt_policy=preempt_policy,
            sort_node_policy=SORT_NODE_POLICY,
            num_nodes=NUM_NODES,
            random_seed=RANDOM_SEED,
            max_time=MAX_TIME,
            num_spare_node=NUM_SPARE_NODE,
            pattern=PATTERN,
            hetero=HETERO,
            num_gpus=NUM_GPUS,
            num_cpus=NUM_CPUS,
            describe_file=describe_file,
            log_file=log_file,
            export_job_stats=EXPORT_JOB_STATS,
            export_cluster_util=EXPORT_CLUSTER_UTIL,
            arrival_rate=ARRIVAL_RATE,
            num_jobs_limit=NUM_JOBS,
            gpu_type_matching=GPU_TYPE_MATCHING,
            enable_fairness_tracking=ENABLE_FAIRNESS,
            starvation_threshold=STARVATION_THRESHOLD,
            runtime_predictor=runtime_predictor,
            verbose=VERBOSE)
        
        results = simulator.simulator_go(repeat=REPEAT)
        
        # Collect efficiency metrics
        num_jobs, avg_jct, wait_time, makespan = 0, 0, 0, 0
        for item in results:
            num_jobs += item[0]
            avg_jct += item[1]
            wait_time += item[2]
            makespan += item[3]
        
        avg_jct /= REPEAT
        wait_time /= REPEAT
        makespan /= REPEAT
        
        # Get fairness metrics
        if simulator.fairness_tracker is not None:
            fairness_summary = simulator.fairness_tracker.get_fairness_summary()
            fairness_dict[key] = fairness_summary
            
            avg_slowdown = fairness_summary['avg_slowdown']
            slowdown_var = fairness_summary['slowdown_variance']
            jain_idx = fairness_summary['jain_fairness_index']
            max_min_ratio = fairness_summary['max_min_ratio']
            starvation_rate = fairness_summary['starvation_rate'] * 100
        else:
            avg_slowdown = slowdown_var = jain_idx = max_min_ratio = starvation_rate = 0.0
        
        results_dict[key] = {
            'num_jobs': num_jobs,
            'avg_jct': avg_jct,
            'wait_time': wait_time,
            'makespan': makespan,
            'runtime': time.time() - start_time,
            'avg_slowdown': avg_slowdown,
            'slowdown_var': slowdown_var,
            'jain_idx': jain_idx,
            'max_min_ratio': max_min_ratio,
            'starvation_rate': starvation_rate
        }
        
        # Print results
        print("%-10s %-6s %10.2f %10.2f %10.2f %10.2f %10.4f %10.2f %10.2f" % (
            policy_name, preempt_name, avg_jct, wait_time, avg_slowdown,
            slowdown_var, jain_idx, max_min_ratio, starvation_rate))

# Summary sorted by JCT
print("\n" + "="*80)
print("SUMMARY - Sorted by Average JCT")
print("="*80)
print("%-10s %-6s %10s %10s %10s %10s %10s %10s %10s" % (
    "Policy", "Prempt", "Avg_JCT", "Wait_Time", "Slowdown", "SlowVar", "JainIdx", "MaxMinR", "Starved%"))
print("-"*80)

sorted_items = sorted(results_dict.items(), key=lambda x: x[1]['avg_jct'])
for key, metrics in sorted_items:
    policy_name = ALLOC_POLICY_DICT.get(key[0], str(key[0]))
    preempt_name = PREEMPT_POLICY_DICT.get(key[1], str(key[1]))
    
    print("%-10s %-6s %10.2f %10.2f %10.2f %10.2f %10.4f %10.2f %10.2f" % (
        policy_name, preempt_name,
        metrics['avg_jct'], metrics['wait_time'], metrics['avg_slowdown'],
        metrics['slowdown_var'], metrics['jain_idx'], 
        metrics['max_min_ratio'], metrics['starvation_rate']))

# Efficiency-Fairness Trade-off Analysis
print("\n" + "="*80)
print("EFFICIENCY-FAIRNESS TRADE-OFF ANALYSIS")
print("="*80)

best_jct = min(r['avg_jct'] for r in results_dict.values())
best_fairness = max(r['jain_idx'] for r in results_dict.values())

for key, metrics in sorted_items:
    policy_name = ALLOC_POLICY_DICT.get(key[0], str(key[0]))
    
    # Normalized scores (0-1, higher is better)
    efficiency_score = best_jct / metrics['avg_jct']  # Lower JCT is better
    fairness_score = metrics['jain_idx'] / best_fairness if best_fairness > 0 else 0
    
    # Combined score (equal weight)
    combined_score = (efficiency_score + fairness_score) / 2
    
    print("%-10s: Efficiency=%.3f, Fairness=%.3f, Combined=%.3f" % (
        policy_name, efficiency_score, fairness_score, combined_score))

print("\n" + "="*80)
print("Log file: %s" % log_file)
print("="*80)
