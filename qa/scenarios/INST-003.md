---
id: INST-003
title: Removing the rpm leaves no /opt/dlnet and no /usr/bin/dlnet
automated: yes
needs: [rpm]
timeout: 300
---
## Preconditions
Installed rpm. The Cleanup block reinstalls it so later scenarios still find dlnet.

## Steps
```sh
$SUDO dnf remove -y dlnet
test -e /opt/dlnet && echo OPT_PRESENT || echo OPT_GONE
test -e /usr/bin/dlnet && echo BIN_PRESENT || echo BIN_GONE
rpm -q dlnet || echo RPM_GONE
```

## Expected
```expect
stdout contains: OPT_GONE
stdout contains: BIN_GONE
stdout contains: RPM_GONE
```

## Cleanup
```sh
$SUDO dnf install -y /qa/dlnet.rpm >/dev/null 2>&1 || $SUDO dnf install -y /tmp/dlnet-qa.rpm >/dev/null 2>&1 || true
```

## Notes
The package never touches user homes, so nothing under $HOME is checked here (see UNI-002).
