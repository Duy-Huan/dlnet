# Stress run - DLNet 2.10.1 on container

Date: 2026-12-24  
image: registry.fedoraproject.org/fedora:latest  
rpm: DLNet-2.10.1-linux-x64.rpm  

Totals: 7 PASS, 1 FAIL

A row is PASS when it finished and every `_max` / `_min` limit of `qa/stress/thresholds.yaml` held; the limits are listed with the measurements below.

| ID | Long | Result | Detail |
|---|---|---|---|
| S1 |  | PASS | 84s |
| S2 | yes | PASS | 7252s |
| S3 |  | PASS | 27s |
| S4 |  | PASS | 356s |
| S5 |  | PASS | 122s |
| S6 |  | PASS | 93s |
| S7 |  | PASS | 105s |
| S8 | yes | FAIL | the row did not finish (no `DONE` line); rss_growth_pct: metric not reported; checkpoint_gap_s: metric not reported; verdict_violations: metric not reported; tracebacks: metric not reported |

## Thresholds and measurements

### S1: 8 designs + 8 trials in parallel (MCP HTTP + dashboard)

- parameters: designs=8, trials=8, max_jobs=3, design_budget=10s, trial_epochs=3, timeout_s=3600
- limits: lost_jobs_max=0, failed_jobs_max=0, order_violations_max=0, corrupt_metrics_max=0, dashboard_errors_max=0, tracebacks_max=0
- measured: lost_jobs=0, failed_jobs=0, order_violations=0, corrupt_metrics=0, dashboard_errors=0, tracebacks=0

### S2: dashboard, 3 tabs polling continuously

- parameters: duration_s=7200, tabs=3, poll_interval_s=1.0
- limits: rss_growth_pct_max=10, api_p95_ms_max=300, errors_max=0
- measured: rss_growth_pct=-22.16, api_p95_ms=4.6, errors=0, requests=21555

### S3: 200 concurrent read-only MCP calls, some with a wrong token

- parameters: calls=200, workers=32, wrong_token_every=4
- limits: five_xx_max=0, wrong_accepted_max=0, right_rejected_max=0, transport_errors_max=0
- measured: five_xx=0, wrong_accepted=0, right_rejected=0, transport_errors=0, tracebacks=0

### S4: large data under a memory limit (tabular 1M rows, HSI 512x512x200)

- parameters: memory=8g, tabular_rows=1000000, hsi_shape=512x512x200, budget=60s, timeout_s=3000
- limits: tracebacks_max=0, unclear_failures_max=0
- measured: tabular_rc=0, hsi_rc=0, tracebacks=0, unclear_failures=0

### S5: random SIGKILL on a trial, resume each time

- parameters: kills=20, epochs=40, max_kill_delay_s=4.0, timeout_s=3000, seed=5
- limits: kills_done_min=20, lost_for_good_max=0, inconsistent_max=0, tracebacks_max=0
- measured: kills_done=20, restarts=2, lost_for_good=0, inconsistent=0, tracebacks=0

### S6: disk full and read-only workspace mid-run

- parameters: disk_mb=48, budget=20s
- limits: old_data_damaged_max=0, tracebacks_max=0, unclear_failures_max=0
- measured: old_data_damaged=0, tracebacks=0, unclear_failures=0

### S7: update chain N-2 -> N-1 -> N with the workspace usable after each step

- parameters: -
- limits: steps_failed_max=0, tracebacks_max=0
- measured: steps_failed=0, tracebacks=0

### S8: long design budget on HSI: checkpoints, memory, verdict

- parameters: budget_s=7200, sample_interval_s=60
- limits: rss_growth_pct_max=25, checkpoint_gap_s_max=900, verdict_violations_max=0, tracebacks_max=0
- measured: -

## FAIL S8: long design budget on HSI: checkpoints, memory, verdict

Reason: the row did not finish (no `DONE` line); rss_growth_pct: metric not reported; checkpoint_gap_s: metric not reported; verdict_violations: metric not reported; tracebacks: metric not reported

```
Traceback (most recent call last):
  File "entry.py", line 13, in <module>
  File "dlnet/cli.py", line 516, in main
  File "dlnet/cli.py", line 603, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-stress-support/stress_rows.py", line 804, in <module>
    sys.exit(main(sys.argv))
             ^^^^^^^^^^^^^^
  File "/tmp/dlnet-stress-support/stress_rows.py", line 800, in main
    return ROWS[argv[1]]()
           ^^^^^^^^^^^^^^^
  File "/tmp/dlnet-stress-support/stress_rows.py", line 745, in s8
    write_big_hsi(d / "scene.npz", P["hsi_shape"])
                                   ~^^^^^^^^^^^^^
KeyError: 'hsi_shape'
[PYI-54:ERROR] Failed to execute script 'entry' due to unhandled exception!
```
