---
id: INST-001
title: RPM installs and dlnet --version runs
automated: yes
needs: [rpm]
timeout: 120
---
## Preconditions
The rpm under test is installed in the target (the runner does this).

## Steps
```sh
rpm -q dlnet
dlnet --version
test -x /usr/bin/dlnet && echo BIN_OK
test -d /opt/dlnet && echo OPT_OK
```

## Expected
```expect
exit 0
stdout contains: dlnet-
stdout contains: BIN_OK
stdout contains: OPT_OK
```

## Cleanup
```sh
true
```

## Notes
`rpm -q dlnet` prints `dlnet-<version>`.
