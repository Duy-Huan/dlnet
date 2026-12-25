# Stress run - DLNet 2.15.0 on container

Date: 2026-12-24  
image: registry.fedoraproject.org/fedora:latest  
rpm: DLNet-2.15.0-linux-x64.rpm  

Totals: 1 PASS

A row is PASS when it finished and every `_max` / `_min` limit of `qa/stress/thresholds.yaml` held; the limits are listed with the measurements below.

| ID | Long | Result | Detail |
|---|---|---|---|
| S6 |  | PASS | 122s |

## Thresholds and measurements

### S6: disk full and read-only workspace mid-run

- parameters: disk_mb=48, budget=20s
- limits: old_data_damaged_max=0, tracebacks_max=0, unclear_failures_max=0
- measured: old_data_damaged=0, tracebacks=0, unclear_failures=0
