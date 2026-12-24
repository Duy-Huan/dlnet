# Stress run - DLNet 2.10.0 on container

Date: 2026-12-23  
image: registry.fedoraproject.org/fedora:latest  
rpm: DLNet-2.10.0-linux-x64.rpm  

Totals: 2 PASS

A row is PASS when it finished and every `_max` / `_min` limit of `qa/stress/thresholds.yaml` held; the limits are listed with the measurements below.

| ID | Long | Result | Detail |
|---|---|---|---|
| S3 |  | PASS | 25s |
| S6 |  | PASS | 88s |

## Thresholds and measurements

### S3: 200 concurrent read-only MCP calls, some with a wrong token

- parameters: calls=200, workers=32, wrong_token_every=4
- limits: five_xx_max=0, wrong_accepted_max=0, right_rejected_max=0, transport_errors_max=0
- measured: five_xx=0, wrong_accepted=0, right_rejected=0, transport_errors=0, tracebacks=0

### S6: disk full and read-only workspace mid-run

- parameters: disk_mb=48, budget=20s
- limits: old_data_damaged_max=0, tracebacks_max=0, unclear_failures_max=0
- measured: old_data_damaged=0, tracebacks=0, unclear_failures=0
