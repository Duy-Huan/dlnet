---
id: INST-002
title: dlnet selfcheck passes on the installed bundle
automated: yes
needs: [rpm]
timeout: 900
---
## Preconditions
Installed rpm. No network is needed; the selfcheck designs on built-in data.

## Steps
```sh
dlnet selfcheck
```

## Expected
```expect
exit 0
stdout not contains: Traceback
```

## Cleanup
```sh
true
```

## Notes
Runs in the throwaway HOME; the workspace is `$DLNET_WORKSPACE`.
