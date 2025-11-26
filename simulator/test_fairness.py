"""
Simple test script to verify fairness metrics module functionality.
"""

import sys
from fairness_metrics import FairnessMetrics, AgingScheduler

def test_basic_metrics():
    """Test basic fairness metrics calculation."""
    print("="*60)
    print("Test 1: Basic Fairness Metrics")
    print("="*60)
    
    tracker = FairnessMetrics(starvation_threshold=100)
    
    # Simulate some completed jobs
    test_jobs = [
        {'job_id': 1, 'user': 'alice', 'duration': 100, 'jct': 150, 'submit_time': 0},
        {'job_id': 2, 'user': 'bob', 'duration': 50, 'jct': 200, 'submit_time': 10},
        {'job_id': 3, 'user': 'alice', 'duration': 200, 'jct': 250, 'submit_time': 20},
        {'job_id': 4, 'user': 'charlie', 'duration': 80, 'jct': 100, 'submit_time': 30},
        {'job_id': 5, 'user': 'bob', 'duration': 60, 'jct': 300, 'submit_time': 40},
    ]
    
    for job in test_jobs:
        tracker.add_completed_job(job)
        slowdown = tracker.calculate_slowdown(job)
        print(f"Job {job['job_id']} ({job['user']}): JCT={job['jct']}, "
              f"Duration={job['duration']}, Slowdown={slowdown:.2f}")
    
    print("\nFairness Summary:")
    summary = tracker.get_fairness_summary()
    print(f"  Total Jobs: {summary['num_jobs']}")
    print(f"  Avg Slowdown: {summary['avg_slowdown']:.2f}")
    print(f"  Slowdown Std: {summary['slowdown_std']:.2f}")
    print(f"  Jain's Index: {summary['jain_fairness_index']:.4f}")
    print(f"  Max/Min Ratio: {summary['max_min_ratio']:.2f}")
    print(f"  Starved Jobs: {summary['num_starved_jobs']}")
    
    print("\nPer-User Stats:")
    per_user = tracker.calculate_per_user_fairness()
    for user, stats in per_user.items():
        print(f"  {user}: {stats['num_jobs']} jobs, "
              f"avg_slowdown={stats['avg_slowdown']:.2f}, "
              f"avg_wait={stats['avg_wait_time']:.1f}s")
    
    return True

def test_starvation_detection():
    """Test starvation detection."""
    print("\n" + "="*60)
    print("Test 2: Starvation Detection")
    print("="*60)
    
    tracker = FairnessMetrics(starvation_threshold=200)
    
    # Jobs in queue
    waiting_jobs = [
        {'job_id': 10, 'user': 'alice', 'submit_time': 0, 'duration': 100},
        {'job_id': 11, 'user': 'bob', 'submit_time': 50, 'duration': 50},
        {'job_id': 12, 'user': 'charlie', 'submit_time': 100, 'duration': 80},
        {'job_id': 13, 'user': 'alice', 'submit_time': 500, 'duration': 200},
    ]
    
    current_time = 600
    starving = tracker.detect_starvation(current_time, waiting_jobs)
    
    print(f"Current time: {current_time}")
    print(f"Starvation threshold: {tracker.starvation_threshold}s")
    print(f"\nWaiting jobs:")
    for job in waiting_jobs:
        wait_time = current_time - job['submit_time']
        status = "STARVING" if wait_time > tracker.starvation_threshold else "OK"
        print(f"  Job {job['job_id']} ({job['user']}): "
              f"waiting {wait_time}s [{status}]")
    
    print(f"\nTotal starving jobs: {len(starving)}")
    
    return True

def test_aging_scheduler():
    """Test aging scheduler."""
    print("\n" + "="*60)
    print("Test 3: Aging Scheduler")
    print("="*60)
    
    aging = AgingScheduler(aging_factor=0.001, base_policy='sjf')
    
    jobs = [
        {'job_id': 20, 'user': 'alice', 'submit_time': 0, 'duration': 100},
        {'job_id': 21, 'user': 'bob', 'submit_time': 100, 'duration': 50},
        {'job_id': 22, 'user': 'charlie', 'submit_time': 200, 'duration': 200},
        {'job_id': 23, 'user': 'alice', 'submit_time': 300, 'duration': 80},
    ]
    
    current_time = 500
    
    print(f"Current time: {current_time}")
    print(f"Aging factor: {aging.aging_factor}")
    print(f"\nJob priorities (lower = higher urgency):")
    
    priorities = []
    for job in jobs:
        priority = aging.calculate_priority(job, current_time)
        wait_time = current_time - job['submit_time']
        priorities.append((priority, job))
        print(f"  Job {job['job_id']}: duration={job['duration']}, "
              f"wait_time={wait_time}, priority={priority:.2f}")
    
    sorted_jobs = aging.sort_jobs_with_aging(jobs, current_time)
    print(f"\nScheduling order (with aging):")
    for i, job in enumerate(sorted_jobs, 1):
        print(f"  {i}. Job {job['job_id']} ({job['user']})")
    
    return True

def test_jain_index_calculation():
    """Test Jain's fairness index calculation."""
    print("\n" + "="*60)
    print("Test 4: Jain's Fairness Index")
    print("="*60)
    
    tracker = FairnessMetrics()
    
    # Test case 1: Perfectly fair (all equal)
    print("\nCase 1: Perfectly fair scheduling")
    for i in range(5):
        job = {'job_id': i, 'user': f'user{i}', 'duration': 100, 
               'jct': 150, 'submit_time': i*10}
        tracker.add_completed_job(job)
    
    jfi = tracker.calculate_jain_fairness_index()
    print(f"  All jobs: JCT=150, Duration=100, Slowdown=1.5")
    print(f"  Jain's Index: {jfi:.4f} (should be close to 1.0)")
    
    # Test case 2: Unfair (high variance)
    tracker.reset()
    print("\nCase 2: Unfair scheduling")
    unfair_jobs = [
        {'job_id': 10, 'user': 'user1', 'duration': 100, 'jct': 150, 'submit_time': 0},
        {'job_id': 11, 'user': 'user2', 'duration': 100, 'jct': 500, 'submit_time': 10},
        {'job_id': 12, 'user': 'user3', 'duration': 100, 'jct': 200, 'submit_time': 20},
        {'job_id': 13, 'user': 'user4', 'duration': 100, 'jct': 1000, 'submit_time': 30},
        {'job_id': 14, 'user': 'user5', 'duration': 100, 'jct': 180, 'submit_time': 40},
    ]
    
    for job in unfair_jobs:
        tracker.add_completed_job(job)
        slowdown = tracker.calculate_slowdown(job)
        print(f"  Job {job['job_id']}: JCT={job['jct']}, Slowdown={slowdown:.2f}")
    
    jfi = tracker.calculate_jain_fairness_index()
    print(f"  Jain's Index: {jfi:.4f} (should be lower, indicating unfairness)")
    
    return True

def run_all_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("FAIRNESS METRICS MODULE - TEST SUITE")
    print("="*60)
    
    tests = [
        ("Basic Metrics", test_basic_metrics),
        ("Starvation Detection", test_starvation_detection),
        ("Aging Scheduler", test_aging_scheduler),
        ("Jain's Index", test_jain_index_calculation),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
            print(f"\n✓ {name} test passed")
        except Exception as e:
            results.append((name, False))
            print(f"\n✗ {name} test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    passed = sum(1 for _, success in results if success)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    
    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print("="*60)
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
