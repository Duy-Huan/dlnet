# QA scenario rerun on the released 2.9.0 (container target), package qa-scenarios-291

Command: `python qa/matrix/run_matrix.py --version 2.9.0 --target container --select START-skills,UI-drive-keyboard,UI-drive-mouse,CHAT-drive-keyboard,CHAT-drive-mouse`

| Scenario | Result |
|---|---|
| START-skills | PASS (count follows `dlnet skills list`) |
| UI-drive-keyboard | PASS (100 s, 111 checks) |
| UI-drive-mouse | FAIL, 133 ok / 1 bad: "after the server is back the page recovers", a product bug, see `bugs/BUG-016.md` |
| CHAT-drive-keyboard | PENDING: the 2.9.0 Chat dock opens but has no message composer |
| CHAT-drive-mouse | PENDING: same reason |

Runs were repeated while the drives were fixed (the keyboard walk now starts at the skip link, an aborted poll is not a failed request); the last full run is the table above, the keyboard drive passed on its own rerun.
