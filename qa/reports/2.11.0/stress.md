# Stress run - DLNet 2.11.0 on container

Date: 2026-12-24  
image: registry.fedoraproject.org/fedora:latest  
rpm: DLNet-2.11.0-linux-x64.rpm  

Totals: 6 PASS, 2 FAIL

A row is PASS when it finished and every `_max` / `_min` limit of `qa/stress/thresholds.yaml` held; the limits are listed with the measurements below.

| ID | Long | Result | Detail |
|---|---|---|---|
| S1 |  | PASS | 99s |
| S2 | yes | PASS | 7245s |
| S3 |  | PASS | 37s |
| S4 |  | PASS | 1028s |
| S5 |  | FAIL | lost_for_good = 5 exceeds max 0 |
| S6 |  | PASS | 96s |
| S7 |  | PASS | 127s |
| S8 | yes | FAIL | checkpoint_gap_s = 2760.1 exceeds max 900 |

## Thresholds and measurements

### S1: 8 designs + 8 trials in parallel (MCP HTTP + dashboard)

- parameters: designs=8, trials=8, max_jobs=3, design_budget=10s, trial_epochs=3, timeout_s=3600
- limits: lost_jobs_max=0, failed_jobs_max=0, order_violations_max=0, corrupt_metrics_max=0, dashboard_errors_max=0, tracebacks_max=0
- measured: lost_jobs=0, failed_jobs=0, order_violations=0, corrupt_metrics=0, dashboard_errors=0, tracebacks=0

### S2: dashboard, 3 tabs polling continuously

- parameters: duration_s=7200, tabs=3, poll_interval_s=1.0
- limits: rss_growth_pct_max=10, api_p95_ms_max=300, errors_max=0
- measured: rss_growth_pct=-16.94, api_p95_ms=6.6, errors=0, requests=21543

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
- measured: kills_done=20, restarts=10, lost_for_good=5, inconsistent=0, tracebacks=0

### S6: disk full and read-only workspace mid-run

- parameters: disk_mb=48, budget=20s
- limits: old_data_damaged_max=0, tracebacks_max=0, unclear_failures_max=0
- measured: old_data_damaged=0, tracebacks=0, unclear_failures=0

### S7: update chain N-2 -> N-1 -> N with the workspace usable after each step

- parameters: -
- limits: steps_failed_max=0, tracebacks_max=0
- measured: steps_failed=0, tracebacks=0

### S8: long design budget on HSI: checkpoints, memory, verdict

- parameters: hsi_shape=145x145x200, budget_s=7200, sample_interval_s=60
- limits: rss_growth_pct_max=25, checkpoint_gap_s_max=900, verdict_violations_max=0, tracebacks_max=0
- measured: rss_growth_pct=-3.03, checkpoint_gap_s=2760.1, verdict_violations=0, tracebacks=0, samples=119

## FAIL S5: random SIGKILL on a trial, resume each time

Reason: lost_for_good = 5 exceeds max 0

```
OK base design base
METRIC kills_done=20
METRIC restarts=10
METRIC lost_for_good=5
METRIC inconsistent=0
METRIC tracebacks=0
S5 DONE ok=1 bad=0
```

## FAIL S8: long design budget on HSI: checkpoints, memory, verdict

Reason: checkpoint_gap_s = 2760.1 exceeds max 900

```
OK the design ends with exit 0 after 7140s
OK a leaderboard with a verdict was written
METRIC rss_growth_pct=-3.03
METRIC checkpoint_gap_s=2760.1
METRIC verdict_violations=0
METRIC tracebacks=0
METRIC samples=119
S8 DONE ok=2 bad=0
```
