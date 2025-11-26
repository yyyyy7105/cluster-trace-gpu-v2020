# Fairness Metrics Module

## Overview

The fairness metrics module provides comprehensive fairness evaluation for GPU cluster scheduling policies. It includes:

- **Slowdown-based fairness metrics** (variance, standard deviation, percentiles)
- **Jain's Fairness Index** for system-wide fairness
- **Per-user fairness statistics**
- **Starvation detection** for identifying starved jobs
- **Aging mechanism** to prevent starvation

## Installation

The module is already integrated into the simulator. No additional dependencies required beyond the base simulator requirements.

## Quick Start

### 1. Enable Fairness Tracking in Existing Scripts

Add two parameters when creating a `Simulator`:

```python
simulator = Simulator(
    csv_file=CSV_FILE_PATH / CSV_FILE,
    # ... other parameters ...
    enable_fairness_tracking=True,      # Enable fairness metrics
    starvation_threshold=3600,          # 1 hour threshold for starvation
)
```

### 2. Run Fairness Comparison

```bash
# Compare fairness across policies with default settings
python run_fairness_comparison.py

# Custom job count and starvation threshold
python run_fairness_comparison.py -n 10000 -t 7200

# Custom arrival rate
python run_fairness_comparison.py -r 500 -n 5000
```

### 3. Standalone Usage

```python
from fairness_metrics import FairnessMetrics

# Create fairness tracker
tracker = FairnessMetrics(starvation_threshold=3600)

# Add completed jobs
for job in completed_jobs:
    tracker.add_completed_job(job)

# Get fairness summary
summary = tracker.get_fairness_summary()
print(f"Jain's Index: {summary['jain_fairness_index']:.4f}")
print(f"Avg Slowdown: {summary['avg_slowdown']:.2f}")
print(f"Starvation Rate: {summary['starvation_rate']*100:.2f}%")

# Print detailed report
tracker.print_fairness_report()
```

## Metrics Explained

### 1. Slowdown
**Definition**: `Slowdown = JCT / max(duration, 1)`

- Measures how much longer a job took compared to its execution time
- Lower slowdown = better user experience
- Example: If a 100s job waited 300s, slowdown = 400/100 = 4.0

### 2. Jain's Fairness Index (JFI)
**Definition**: `JFI = (Σx_i)² / (n × Σx_i²)`

- Range: [1/n, 1] where 1 is perfectly fair
- Measures equality of resource allocation
- Higher JFI = more fair scheduling

### 3. Max/Min Ratio
**Definition**: `max(avg_slowdown_per_user) / min(avg_slowdown_per_user)`

- Lower ratio = more balanced treatment across users
- Ratio of 1.0 = perfect fairness
- High ratio indicates some users experience much worse service

### 4. Starvation Rate
**Definition**: `num_starved_jobs / total_jobs`

- Percentage of jobs waiting beyond threshold
- Indicates anti-starvation effectiveness
- Should be close to 0% for good schedulers

## Key Features

### Fairness Metrics Collection

```python
# The module automatically tracks:
- Per-job slowdown
- Per-user statistics (avg JCT, wait time, slowdown)
- System-wide distributions
- Starved job information
```

### Anti-Starvation Detection

```python
# Detect starving jobs in queue
starving = tracker.detect_starvation(current_time, job_queue)
for job in starving:
    print(f"Job {job['job_id']} waiting {job['wait_time']}s")
```

### Aging Scheduler (Prevent Starvation)

```python
from fairness_metrics import AgingScheduler

# Create aging scheduler
aging = AgingScheduler(aging_factor=0.001, base_policy='sjf')

# Sort jobs with aging consideration
sorted_jobs = aging.sort_jobs_with_aging(
    job_list, 
    current_time, 
    predicted_durations
)
```

## Output Format

### Console Output Example

```
================================================================================
80_Jobs_repeated_1_times - FAIRNESS COMPARISON
================================================================================
Policy     Prempt    Avg_JCT  Wait_Time   Slowdown    SlowVar    JainIdx   MaxMinR  Starved%
--------------------------------------------------------------------------------
SJF        LGF       5988.61     949.91       2.15      12.45     0.8542      3.25      2.10
SJGG       LGF       6001.94     963.23       2.18      13.21     0.8501      3.42      2.35
SJG        LGF       6071.01    1032.31       2.24      15.67     0.8423      3.87      3.12
SJU        LGF       6278.33    1239.62       2.45      21.34     0.8102      4.56      4.89
FIFO       LGF       7918.47    2879.77       3.89      89.23     0.6234      8.91     18.45
```

### Saved Files

When `enable_fairness_tracking=True`, the following files are saved:

- `{log_name}.a{alloc}-p{preempt}-i{id}-fairness.npy`: Fairness metrics dictionary
- Contains all fairness statistics for post-processing

## Command Line Arguments

### run_fairness_comparison.py

```bash
python run_fairness_comparison.py [options]

Options:
  -n, --num_jobs N              Number of jobs to simulate (default: 5000)
  -r, --arrival_rate RATE       Jobs per minute (default: 1000)
  -g, --num_gpus GPUS          Number of GPUs in cluster (default: 6500)
  -p, --repeat N                Repeat experiment N times (default: 1)
  -t, --starvation_threshold T  Starvation threshold in seconds (default: 3600)
```

## Integration with Existing Code

### Minimal Changes Required

The fairness module is designed to be non-intrusive:

1. **No changes needed** to existing schedulers
2. **Backward compatible** - all new parameters are optional
3. **Zero overhead** when disabled (enable_fairness_tracking=False)

### Example: Modify run_simulator.py

```python
# Add these parameters to Simulator creation:
simulator = Simulator(
    # ... existing parameters ...
    enable_fairness_tracking=True,  # Add this
    starvation_threshold=3600,      # Add this
)
```

## Advanced Usage

### Custom Fairness Metrics

```python
from fairness_metrics import FairnessMetrics
import numpy as np

tracker = FairnessMetrics()

# Add jobs
for job in jobs:
    tracker.add_completed_job(job)

# Custom analysis
per_user = tracker.calculate_per_user_fairness()
for user, stats in per_user.items():
    print(f"User {user}: avg_slowdown={stats['avg_slowdown']:.2f}")

# Percentile analysis
print(f"P50 slowdown: {tracker.get_fairness_summary()['slowdown_p50']:.2f}")
print(f"P95 slowdown: {tracker.get_fairness_summary()['slowdown_p95']:.2f}")
print(f"P99 slowdown: {tracker.get_fairness_summary()['slowdown_p99']:.2f}")
```

### Implementing WSJF with Aging

```python
from fairness_metrics import AgingScheduler

# In your scheduler:
aging_scheduler = AgingScheduler(
    aging_factor=0.001,  # Increase priority by 0.001 per second
    base_policy='sjf'
)

def schedule_with_aging(self, job_list, current_time):
    # Get predicted durations from your ML model
    predictions = {job['job_id']: self.predict(job) for job in job_list}
    
    # Sort with aging
    sorted_jobs = aging_scheduler.sort_jobs_with_aging(
        job_list, 
        current_time, 
        predictions
    )
    
    return sorted_jobs
```

## Performance Notes

- **Memory overhead**: O(n) where n = number of jobs
- **Time complexity**: O(1) per job addition
- **Summary generation**: O(n) but only called at end of experiment
- **Recommended**: Enable for experiments ≤100K jobs

## Troubleshooting

### Issue: Fairness metrics not showing

**Solution**: Ensure `enable_fairness_tracking=True` in Simulator initialization

### Issue: High starvation rate

**Solution**: 
1. Consider using aging mechanism
2. Reduce starvation_threshold if too aggressive
3. Check if FIFO might be more appropriate

### Issue: Jain's Index too low

**Solution**: This indicates unfair scheduling. Consider:
1. Using FIFO for baseline fairness
2. Implementing aging to prevent starvation
3. Analyzing per-user statistics to identify problematic users

## References

1. Weng et al., "Towards Fair and Efficient GPU Scheduling for Deep Learning Training", NSDI 2022
2. R. Jain et al., "A quantitative measure of fairness and discrimination for resource allocation in shared computer systems"
3. Alibaba Cluster Trace Dataset v2020

## File Structure

```
simulator/
├── fairness_metrics.py           # Core fairness module
├── run_fairness_comparison.py    # Fairness comparison script
├── simulator.py                   # Modified to support fairness
└── FAIRNESS_README.md            # This file
```
