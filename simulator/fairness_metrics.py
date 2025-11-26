"""
Fairness and Anti-Starvation Metrics Module

This module provides comprehensive fairness metrics for GPU cluster scheduling,
including slowdown-based fairness, Jain's fairness index, per-user statistics,
and starvation detection.

Reference:
- Weng et al., "Towards Fair and Efficient GPU Scheduling", NSDI 2022
- Jain's Fairness Index: R. Jain et al., "A quantitative measure of fairness"
"""

import numpy as np
from collections import defaultdict
import logging


class FairnessMetrics:
    """
    Calculate and track fairness metrics for job scheduling.
    """
    
    def __init__(self, starvation_threshold=3600, verbose=0):
        """
        Args:
            starvation_threshold: Time threshold (seconds) to consider a job as starved
            verbose: Logging verbosity level
        """
        self.starvation_threshold = starvation_threshold
        self.verbose = verbose
        
        # Per-user statistics
        self.user_stats = defaultdict(lambda: {
            'num_jobs': 0,
            'total_jct': 0,
            'total_wait_time': 0,
            'total_slowdown': 0,
            'slowdowns': [],
            'jcts': [],
            'wait_times': []
        })
        
        # System-wide statistics
        self.all_slowdowns = []
        self.all_jcts = []
        self.all_wait_times = []
        self.starved_jobs = []
        
    def calculate_slowdown(self, job):
        """
        Calculate slowdown for a single job.
        
        Slowdown = JCT / max(duration, 1)
        
        Args:
            job: Job dictionary with 'jct' and 'duration' keys
            
        Returns:
            float: Job slowdown value
        """
        duration = max(job['duration'], 1)  # Avoid division by zero
        slowdown = job['jct'] / duration
        return slowdown
    
    def calculate_bounded_slowdown(self, job, bound=10):
        """
        Calculate bounded slowdown to reduce impact of very short jobs.
        
        Bounded Slowdown = JCT / max(duration, bound)
        
        Args:
            job: Job dictionary
            bound: Minimum duration bound (default: 10 seconds)
            
        Returns:
            float: Bounded slowdown value
        """
        duration = max(job['duration'], bound)
        slowdown = job['jct'] / duration
        return slowdown
    
    def add_completed_job(self, job):
        """
        Record a completed job and update fairness statistics.
        
        Args:
            job: Completed job dictionary
        """
        user = job.get('user', 'unknown')
        jct = job['jct']
        duration = job['duration']
        wait_time = jct - duration
        slowdown = self.calculate_slowdown(job)
        
        # Update per-user stats
        stats = self.user_stats[user]
        stats['num_jobs'] += 1
        stats['total_jct'] += jct
        stats['total_wait_time'] += wait_time
        stats['total_slowdown'] += slowdown
        stats['slowdowns'].append(slowdown)
        stats['jcts'].append(jct)
        stats['wait_times'].append(wait_time)
        
        # Update system-wide stats
        self.all_slowdowns.append(slowdown)
        self.all_jcts.append(jct)
        self.all_wait_times.append(wait_time)
        
        # Check for starvation
        if wait_time > self.starvation_threshold:
            self.starved_jobs.append({
                'job_id': job.get('job_id', 'unknown'),
                'user': user,
                'wait_time': wait_time,
                'slowdown': slowdown
            })
    
    def calculate_slowdown_variance(self):
        """
        Calculate variance of slowdowns across all jobs.
        Lower variance indicates more fair scheduling.
        
        Returns:
            float: Slowdown variance
        """
        if len(self.all_slowdowns) < 2:
            return 0.0
        return float(np.var(self.all_slowdowns))
    
    def calculate_slowdown_std(self):
        """
        Calculate standard deviation of slowdowns.
        
        Returns:
            float: Slowdown standard deviation
        """
        if len(self.all_slowdowns) < 2:
            return 0.0
        return float(np.std(self.all_slowdowns))
    
    def calculate_jain_fairness_index(self, metric='slowdown'):
        """
        Calculate Jain's Fairness Index.
        
        JFI = (sum(x_i))^2 / (n * sum(x_i^2))
        Range: [1/n, 1], where 1 is perfectly fair
        
        Args:
            metric: 'slowdown', 'jct', or 'wait_time'
            
        Returns:
            float: Jain's fairness index (0 to 1)
        """
        if metric == 'slowdown':
            values = self.all_slowdowns
        elif metric == 'jct':
            values = self.all_jcts
        elif metric == 'wait_time':
            values = self.all_wait_times
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        if len(values) == 0:
            return 1.0
        
        values = np.array(values)
        n = len(values)
        sum_x = np.sum(values)
        sum_x2 = np.sum(values ** 2)
        
        if sum_x2 == 0:
            return 1.0
        
        jfi = (sum_x ** 2) / (n * sum_x2)
        return float(jfi)
    
    def calculate_per_user_fairness(self):
        """
        Calculate per-user fairness metrics.
        
        Returns:
            dict: User-level fairness statistics
        """
        user_fairness = {}
        
        for user, stats in self.user_stats.items():
            if stats['num_jobs'] == 0:
                continue
                
            user_fairness[user] = {
                'num_jobs': stats['num_jobs'],
                'avg_jct': stats['total_jct'] / stats['num_jobs'],
                'avg_wait_time': stats['total_wait_time'] / stats['num_jobs'],
                'avg_slowdown': stats['total_slowdown'] / stats['num_jobs'],
                'slowdown_std': float(np.std(stats['slowdowns'])) if len(stats['slowdowns']) > 1 else 0.0,
                'slowdown_p50': float(np.percentile(stats['slowdowns'], 50)) if stats['slowdowns'] else 0.0,
                'slowdown_p95': float(np.percentile(stats['slowdowns'], 95)) if stats['slowdowns'] else 0.0,
                'slowdown_p99': float(np.percentile(stats['slowdowns'], 99)) if stats['slowdowns'] else 0.0,
            }
        
        return user_fairness
    
    def calculate_max_min_fairness_ratio(self):
        """
        Calculate the ratio between max and min average slowdowns across users.
        Lower ratio indicates better fairness.
        
        Returns:
            float: Max/min slowdown ratio
        """
        if len(self.user_stats) < 2:
            return 1.0
        
        avg_slowdowns = []
        for stats in self.user_stats.values():
            if stats['num_jobs'] > 0:
                avg_slowdown = stats['total_slowdown'] / stats['num_jobs']
                avg_slowdowns.append(avg_slowdown)
        
        if len(avg_slowdowns) < 2:
            return 1.0
        
        max_slowdown = max(avg_slowdowns)
        min_slowdown = min(avg_slowdowns)
        
        if min_slowdown == 0:
            return float('inf')
        
        return max_slowdown / min_slowdown
    
    def detect_starvation(self, current_time, job_queue):
        """
        Detect jobs that are experiencing starvation in the queue.
        
        Args:
            current_time: Current simulation time
            job_queue: List of waiting jobs
            
        Returns:
            list: Jobs experiencing starvation
        """
        starving_jobs = []
        
        for job in job_queue:
            wait_time = current_time - job['submit_time']
            if wait_time > self.starvation_threshold:
                starving_jobs.append({
                    'job_id': job.get('job_id', 'unknown'),
                    'user': job.get('user', 'unknown'),
                    'wait_time': wait_time,
                    'submit_time': job['submit_time']
                })
        
        return starving_jobs
    
    def get_fairness_summary(self):
        """
        Get comprehensive fairness summary statistics.
        
        Returns:
            dict: Complete fairness metrics
        """
        if len(self.all_slowdowns) == 0:
            return {
                'num_jobs': 0,
                'avg_slowdown': 0.0,
                'slowdown_variance': 0.0,
                'slowdown_std': 0.0,
                'slowdown_p50': 0.0,
                'slowdown_p95': 0.0,
                'slowdown_p99': 0.0,
                'jain_fairness_index': 1.0,
                'max_min_ratio': 1.0,
                'num_starved_jobs': 0,
                'starvation_rate': 0.0,
                'num_users': 0
            }
        
        summary = {
            'num_jobs': len(self.all_slowdowns),
            'avg_slowdown': float(np.mean(self.all_slowdowns)),
            'slowdown_variance': self.calculate_slowdown_variance(),
            'slowdown_std': self.calculate_slowdown_std(),
            'slowdown_p50': float(np.percentile(self.all_slowdowns, 50)),
            'slowdown_p95': float(np.percentile(self.all_slowdowns, 95)),
            'slowdown_p99': float(np.percentile(self.all_slowdowns, 99)),
            'jain_fairness_index': self.calculate_jain_fairness_index('slowdown'),
            'jain_fairness_index_jct': self.calculate_jain_fairness_index('jct'),
            'jain_fairness_index_wait': self.calculate_jain_fairness_index('wait_time'),
            'max_min_ratio': self.calculate_max_min_fairness_ratio(),
            'num_starved_jobs': len(self.starved_jobs),
            'starvation_rate': len(self.starved_jobs) / len(self.all_slowdowns),
            'num_users': len(self.user_stats)
        }
        
        return summary
    
    def print_fairness_report(self):
        """
        Print a detailed fairness report.
        """
        summary = self.get_fairness_summary()
        
        print("\n" + "="*60)
        print("FAIRNESS METRICS REPORT")
        print("="*60)
        print(f"Total Jobs: {summary['num_jobs']}")
        print(f"Total Users: {summary['num_users']}")
        print(f"\nSlowdown Statistics:")
        print(f"  Average Slowdown: {summary['avg_slowdown']:.2f}")
        print(f"  Std Dev: {summary['slowdown_std']:.2f}")
        print(f"  Variance: {summary['slowdown_variance']:.2f}")
        print(f"  P50: {summary['slowdown_p50']:.2f}")
        print(f"  P95: {summary['slowdown_p95']:.2f}")
        print(f"  P99: {summary['slowdown_p99']:.2f}")
        print(f"\nFairness Indices:")
        print(f"  Jain's Index (Slowdown): {summary['jain_fairness_index']:.4f}")
        print(f"  Jain's Index (JCT): {summary['jain_fairness_index_jct']:.4f}")
        print(f"  Jain's Index (Wait Time): {summary['jain_fairness_index_wait']:.4f}")
        print(f"  Max/Min Ratio: {summary['max_min_ratio']:.2f}")
        print(f"\nStarvation:")
        print(f"  Starved Jobs: {summary['num_starved_jobs']}")
        print(f"  Starvation Rate: {summary['starvation_rate']*100:.2f}%")
        print("="*60 + "\n")
    
    def reset(self):
        """Reset all metrics for a new experiment."""
        self.user_stats.clear()
        self.all_slowdowns.clear()
        self.all_jcts.clear()
        self.all_wait_times.clear()
        self.starved_jobs.clear()


class AgingScheduler:
    """
    Implements aging mechanism to prevent starvation.
    Gradually increases priority of waiting jobs over time.
    """
    
    def __init__(self, aging_factor=0.001, base_policy='sjf'):
        """
        Args:
            aging_factor: Priority increase per time unit
            base_policy: Base scheduling policy ('sjf', 'fifo', etc.)
        """
        self.aging_factor = aging_factor
        self.base_policy = base_policy
    
    def calculate_priority(self, job, current_time, predicted_duration=None):
        """
        Calculate priority with aging factor.
        
        Priority = base_priority - (aging_factor * wait_time)
        Lower priority value = higher priority
        
        Args:
            job: Job dictionary
            current_time: Current simulation time
            predicted_duration: Predicted job duration (for SJF-based policies)
            
        Returns:
            float: Job priority (lower is better)
        """
        wait_time = current_time - job['submit_time']
        
        # Base priority depends on policy
        if self.base_policy == 'sjf':
            if predicted_duration is not None:
                base_priority = predicted_duration
            else:
                base_priority = job.get('duration', 0)
        elif self.base_policy == 'fifo':
            base_priority = job['submit_time']
        else:
            base_priority = 0
        
        # Apply aging: reduce priority (increase urgency) as wait time increases
        aged_priority = base_priority - (self.aging_factor * wait_time)
        
        return aged_priority
    
    def sort_jobs_with_aging(self, job_list, current_time, predicted_durations=None):
        """
        Sort jobs considering both base policy and aging.
        
        Args:
            job_list: List of jobs to sort
            current_time: Current simulation time
            predicted_durations: Dict of job_id -> predicted duration
            
        Returns:
            list: Sorted job list
        """
        if predicted_durations is None:
            predicted_durations = {}
        
        # Calculate priority for each job
        job_priorities = []
        for job in job_list:
            job_id = job.get('job_id')
            pred_dur = predicted_durations.get(job_id, job.get('duration', 0))
            priority = self.calculate_priority(job, current_time, pred_dur)
            job_priorities.append((priority, job))
        
        # Sort by priority (lower priority value = higher urgency)
        job_priorities.sort(key=lambda x: (x[0], x[1].get('job_id', 0)))
        
        return [job for _, job in job_priorities]
