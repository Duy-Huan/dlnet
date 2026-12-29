# DLNet 2.19.1 bug hunt: `o6-lab` (Training Lab, experiments, remote training)

22 findings: 1 critical, 5 high, 10 medium, 6 low. Code: commit 92a8715. All runs in `localhost/dlnet-dev` (CPU), with local fakes for Colab and MLflow.

Each finding has a test in `test_o6-lab.py`; all 26 cases fail on this commit. Run them with

    python -m pytest -q -p no:cacheprovider qa/reports/2.19.1/hunt/test_o6-lab.py -k lab_01

The tests use a small stand-in for `train.py` (same flags and files, no torch); 03 and 20 were also run with a real designed package. Ids do not change with the order: 05 stands after the high ones.

## o6-lab-01: A refused `exp close` freezes old runs in the archive; the merged experiment then has the wrong numbers

Severity: critical

Affected: dlnet/exp/landing.py (`archive_runs`, line 37; `close`, line 272)

Impact: After one refused `exp close`, the runs of the experiment as it was then stay in `runs/archive/E002`. If the experiment is fixed, trained again and merged, the merge reports the new mean, but the archive keeps the old `run.json` files. The archive is what later experiments read as their baseline, so they are judged against wrong (here: much worse) numbers. Removing the worktree later deletes the only copy of the right runs.

Reproduction: start E002, write bad runs, dirty the checkout of main, `exp close E002 --reason x` (refused), clean main, commit a fix, train again (better runs), `exp merge E002`, read `verdict.runs_of(root, 'E002')`

Actual:

    close: main is checked out in .../lab with uncommitted changes or an open merge: commit or discard them first
    archive left: True
    merge verdict mean_exp: 0.9503
    runs read as baseline afterwards: {1: 0.8, 2: 0.82, 3: 0.78}

Expected: `{1: 0.951, 2: 0.959, 3: 0.941}`. The docstring of `close` says "Refused, with nothing changed" and names a dirty checkout of main as such a refusal.

Root cause: `close` copies the runs before it takes the lock and before `_record_rejected` can refuse; `archive_runs` never overwrites an existing file, so whatever got there first wins, without a message. A copy that was killed half way has the same effect.

Suggested fix: Do every refusal check before the copy, and undo a copy this call created when the call fails (as `merge` does). When an existing archive file differs from the run in the worktree, replace the archive as a whole (copy to a temporary folder, then rename) or refuse; do not skip silently. `merge` calls the same function.

Test: `FAILED test_o6-lab.py::test_o6_lab_01_a_refused_close_does_not_freeze_the_archive`

## o6-lab-02: The gate does not see the best merged experiment when its runs are not on this computer

Severity: high

Affected: dlnet/exp/verdict.py (`score`, line 198, with `result_text`, line 453)

Impact: In a fresh clone (runs are ignored by git), or after `runs/archive` was removed, a merged experiment has no score. The gate then calls a weaker experiment "the best on main" and passes a new one that is worse than what main already has, with no `below-best` question.

Reproduction: merge E002 (0.9503) over E001 (0.9000), `git clone` the project, train the baseline E001 there, start E003 with 0.9203, `exp validate E003`

Actual:

    result cell: val_acc=0.9503 vs E001 0.9000 (delta +0.0503, n=3, p=0.000175); test_acc=0.9000; validated 1x
    score(E002) -> None
    validate E003 -> ok True, baseline {'id': 'E001', 'source': 'best_on_main', 'best_id': 'E001', 'best_score': 0.9}
    "better: val_acc 0.9203 vs E001 0.9000"

Expected: E002 is the best on main (0.9503). The docstring of `score` promises "else the number in its log row".

Root cause: `score` calls `float()` on everything between `val_acc=` and the next `;`. `result_text`, the only writer of merged rows, puts ` vs E001 0.9000 (delta ...)` there, so it is a ValueError and the result is None.

Suggested fix: Read the leading number of the cell. Also say it when a finished row of main has no score, instead of leaving it out of the comparison. A row written by `result_text` should be the test input of `score`.

Test: `FAILED test_o6-lab.py::test_o6_lab_02_a_merged_row_counts_as_best_on_main_without_its_runs`

## o6-lab-03: `trials train` and `sweep run` refuse the default output folder of `dlnet design` (new in 2.19.1)

Severity: high

Affected: dlnet/trials.py (`Trials.start`, line 200); fix of BUG-098

Impact: `dlnet design` writes to `dlnet_out/` unless told otherwise. Since 2.19.1 no package from there can be trained by `dlnet trials train`, `dlnet sweep run` or a clone of an older trial; the same commands worked in 2.19.0. The message speaks of a server although the user is on their own command line.

Reproduction: `dlnet design --data data.csv --target y --budget 2ep`, then `dlnet trials train --package dlnet_out/top1_mlp --data data.csv --target y --epochs 1`, with the code of both tags

Actual:

    2.19.0 trials: exit 0, succeeded        2.19.0 sweep: exit 0, done 1/1
    2.19.1 trials: exit 2
    dlnet trials: dlnet_out/top1_mlp: packages executed by the server must be in a write-protected folder (runs/)
    2.19.1 sweep: exit 1, none of the 1 trials succeeded: (same text)

Expected: The command trains. The rule protects against a client of the MCP server that can write files; on the command line there is no such client.

Root cause: The check asks `ws.sandbox`, and `Workspace(root)` has `sandbox=True` by default, also in `trials_cli.run` and `sweep_cli.run`.

Suggested fix: Keep the check for the callers that serve a client (MCP, dashboard) and let the command line pass it; `manifest.verify` still guards the package there. `dlnet/benchmark.py:149` has the same condition and should be looked at with it.

Test: `FAILED test_o6-lab.py::test_o6_lab_03_the_default_output_of_design_can_be_trained`

## o6-lab-04: A deleted trial keeps its slot: the sweep waits for ever

Severity: high

Affected: dlnet/sweep.py (`_advance`, `run_local` / `run_colab`, line 279); BUG-116 was fixed only in part

Impact: Deleting a finished trial of a running sweep (allowed, one click on the Lab page) stops the sweep: with the default of one local slot no further trial ever starts and `dlnet sweep run` never returns.

Reproduction: sweep `lr=0.001,0.002` with one slot; delete the first trial when it has ended; keep calling `get`

Actual: after 10 s: `running [('deleted', 'tr-...'), ('pending', None)]`

Expected: The second trial runs and the sweep ends `done`.

Root cause: 2.19.1 gave a missing trial the status `deleted` and accepts it in the end condition, but the two slot counters still ask `not in FINAL`, so a deleted trial counts as running.

Suggested fix: Count with `(*FINAL, "deleted")` in both sums, best as one constant used in all four places.

Test: `FAILED test_o6-lab.py::test_o6_lab_04_a_deleted_trial_does_not_keep_its_slot`

## o6-lab-06: A Colab trial succeeds with half its curve when the last download fails once

Severity: high

Affected: dlnet/colab_runner.py (`_train_on_session`, line 158)

Impact: One dropped connection at the end and the trial is `succeeded` with the metrics of the last 20 s poll: best validation too low, epochs missing. A sweep ranks and promotes by that number.

Reproduction: `colab_runner.main` with a stand-in for the `colab` program whose first final download of `metrics.jsonl` fails (every later one would work)

Actual: exit code 0; `{'epochs_done': 1, 'best_val': 0.4, 'final': None}`; `metrics.jsonl` asked for once

Expected: best_val 0.9 (what the remote file says), or a failed trial. The weights, fetched three lines below, are tried three times and a loss makes the trial `failed`.

Root cause: `_download` of `metrics.jsonl` is called once and its result is ignored.

Suggested fix: Wrap it in `_try` like the weights and return an error code when it stays missing after a successful training.

Test: `FAILED test_o6-lab.py::test_o6_lab_06_a_colab_trial_is_not_a_success_with_half_its_curve`

## o6-lab-07: `exp close` loses the commits of a worktree on a detached HEAD

Severity: high

Affected: dlnet/exp/landing.py (`_refusals`, line 225)

Impact: Commits made on a detached HEAD in the worktree (after `git checkout <sha>`, or a rebase that was left) are on no branch after `close`. The command says the branch was kept.

Reproduction: in the worktree `git checkout --detach`, commit `work.py`, `exp close E002 --reason x`, then `git for-each-ref --contains <sha>`

Actual: close returns `{'state': 'rejected', 'branch': 'dlnet/archive/E002', 'worktree_removed': True}`; the list of refs is empty

Expected: A refusal. `update`, `commit` and step 1 of the gate all refuse a detached HEAD; `close`, the one that removes the folder, does not.

Root cause: `_refusals` looks at open merges and uncommitted files only. The worktree and its reflog go away, so the commits can be found only with `git fsck` until git collects them.

Suggested fix: Refuse when HEAD is detached and not contained in the branch of the experiment.

Test: `FAILED test_o6-lab.py::test_o6_lab_07_close_does_not_lose_commits_of_a_detached_head`

## o6-lab-05: `sweep cancel` leaves trials training and `sweep promote` fails after a trial was deleted

Severity: medium

Affected: dlnet/sweep.py (`cancel`, line 441; `_promote`, line 459; `_rows`, line 483); sibling places BUG-116 did not cover

Impact: `cancel` marks the sweep cancelled, then stops at the first deleted trial with an error: the trials after it go on training and nothing follows them any more. `promote` (and `--promote-best`) refuses a finished sweep that `show` ranks.

Reproduction: two slots, 300 epochs; cancel and delete the first trial; `cancel` the sweep. And: a finished sweep, delete one trial, `promote`

Actual:

    cancel: ServiceError unknown trial 'tr-...'; status of the other trial one second later: running
    promote: ServiceError unknown trial 'tr-...'

Expected: `cancel` stops every trial that still runs; `promote` uses the ranking `show` prints.

Root cause: These three places call `self.trials.get`, not `_trial_safe`. By reading: `cancel` also stops at the first trial that runs in another process (`E-JOB-BUSY` from `Trials.cancel`).

Suggested fix: Use `_trial_safe` everywhere. In `cancel`, try every trial, collect the errors and raise them at the end.

Test: `FAILED test_o6-lab.py::test_o6_lab_05_cancel_and_promote_survive_a_deleted_trial` ([cancel], [promote])

## o6-lab-08: Promoting an old trial puts the weights of another network into a redesigned package

Severity: medium

Affected: dlnet/trials.py (`_promote`, line 495)

Impact: After a second design into the same folder, `trials promote` of a trial made before copies weights of the old network into the new `top1_*` package. `predict.py` then cannot load them, or loads weights that do not belong to the design.

Reproduction: train a trial of `runs/r/top1_a`, write another network under that name (new manifest), `promote` the old trial

Actual: `{'promoted': 'tr-...', 'package': 'runs/r/top1_a', 'best_val': 0.5}` and `model.pt` is in the new package

Expected: A refusal. `promoted_score` knows this case ("A design that ran again into the same folder made another package") but only for the score.

Root cause: The trial does not record which package (manifest hash) it was made from, and `_promote` does not compare.

Suggested fix: Store `made_of` in `trial.json` at the start and refuse a promotion into another package. The automatic promotion of a trial that was running during the redesign goes the same way.

Test: `FAILED test_o6-lab.py::test_o6_lab_08_weights_of_an_old_design_do_not_enter_the_new_package`

## o6-lab-09: Two resumes at the same moment start two trainings of one trial

Severity: medium

Affected: dlnet/trials.py (`resume`, line 444)

Impact: A double click on Resume, or an agent and a person at once: two processes write one `metrics.jsonl` and one `last.pt`. `trial.json` knows only one job, so `cancel` leaves the other running.

Reproduction: two threads call `resume` on a cancelled trial behind a barrier. Without any slowing down it happened in 2 of 3 runs; the test makes the window 0.3 s long so that it always does

Actual: two unfinished jobs: `['job-1229011348-dcf9cb', 'job-1229011348-e82fc5']`

Expected: One training; the second call gets E-JOB-BUSY.

Root cause: The status check and `_launch` are not under `self.lock(trial_id)`, and nothing holds off another process.

Suggested fix: Hold a `SharedLock` of the trial from reading the state to saving the new job. `delete` has the same gap.

Test: `FAILED test_o6-lab.py::test_o6_lab_09_two_resumes_at_once_start_one_training`

## o6-lab-10: SIGTERM or a closed terminal leaves the training of `trials train` / `sweep run` running

Severity: medium

Affected: dlnet/trials_cli.py (`run`), dlnet/sweep_cli.py (`run`)

Impact: The command ends, its training goes on alone and holds the GPU until some later DLNet command looks at the job. BUG-011 and BUG-015 fixed this for the servers only.

Reproduction: start `python -m dlnet trials train ... --epochs 600` (also done with `sweep run`), send SIGTERM to it, look at the pid of the job

Actual: `alive True` for both commands

Expected: The training stops, as with Ctrl-C and as `serve`, `ui` and `mcp --stdio` do.

Root cause: The jobs have a session of their own, and the two commands do not use `cli_util.sigterm_as_interrupt()`. SIGHUP was not tried, but no code handles it.

Suggested fix: Wrap both commands in `sigterm_as_interrupt()` and let it handle SIGHUP too.

Test: `FAILED test_o6-lab.py::test_o6_lab_10_sigterm_to_trials_train_stops_the_training`

## o6-lab-11: A resumed fp16 trial is not the run that was not stopped

Severity: medium

Affected: dlnet/core.py (`train_full`, checkpoint at line 985) - not one of my files, found through `resume`

Impact: With `--amp fp16` (or `auto` on a GPU without bf16) a resumed trial skips optimiser steps and ends with other numbers. Compare BUG-029.

Reproduction: `train_full(..., amp="fp16", device="cpu")`, 6 epochs, stopped after 3 and resumed, against 6 epochs without a stop

Actual:

    not stopped: 1.0715 1.0484 0.9994 0.9730 0.9576 0.9448
    resumed:     1.0715 1.0484 0.9994 0.9748 0.9692 0.9572

Expected: The same losses, as the test of BUG-029 demands for full precision.

Root cause: `last.pt` has no `scaler.state_dict()`. The scale had settled at 16384 and starts again at 65536, so the first steps overflow and are skipped.

Suggested fix: Save and restore `tr.scaler.state_dict()` (accept an older checkpoint without it). Shown on the CPU; a CUDA run was not made.

Test: `FAILED test_o6-lab.py::test_o6_lab_11_a_resumed_fp16_run_equals_the_run_that_was_not_stopped`

## o6-lab-12: `trials clone` trains with other hyperparameters than its trial

Severity: medium

Affected: dlnet/trials.py (`clone`, line 554; `_resolve_hparams`)

Impact: A clone made after a sweep was promoted takes the promoted learning rate although the original did not have it. Whoever clones to repeat a run, or to change only the seed, compares two different settings.

Reproduction: trial with `{'epochs': 2}`; sweep `lr=0.3`, promote; clone the trial

Actual: original `{'epochs': 2}`, clone `{'lr': 0.3, 'epochs': 2}`

Expected: The docstring of `clone`: "the same package, data and hyperparameters (changed by `overrides`)".

Root cause: `clone` goes through `start`, which adds `best_hparams.json` for every value the trial did not name; the trial had used the searched value from `config.yaml`.

Suggested fix: Pass the values the trial really used (its `hparams` filled up from `searched`), or let `clone` skip the promoted defaults.

Test: `FAILED test_o6-lab.py::test_o6_lab_12_a_clone_has_the_hyperparameters_of_its_trial`

## o6-lab-13: A trial stays `running` for ever when the process id of its dead server is in use again

Severity: medium

Affected: dlnet/service.py (`Jobs._load`, line 474), seen through dlnet/trials.py (`refresh`, line 338)

Impact: After a crash or a reboot, any process that got the old pid keeps the trial `running`: it cannot be resumed, stopped or deleted ("runs in another process: stop it there"). BUG-055 covered only a pid that is gone.

Reproduction: a job record `running` whose `owner` is the pid of an unrelated `sleep`; a new `Jobs` and `Trials` on the workspace

Actual: status `running`; cancel: `trial tr-... runs in another process: stop it there`

Expected: `lost`, so that it can be resumed.

Root cause: `pid_alive(owner)` asks only whether the number is in use. `_stop_orphan` in the same file does check for a reused id.

Suggested fix: Compare the start time of the process with the `created` time of the job (`/proc/<pid>/stat`): a process that started later is not the owner. That needs no new field and also helps old records.

Test: `FAILED test_o6-lab.py::test_o6_lab_13_a_trial_of_a_dead_server_is_lost_when_its_pid_is_reused`

## o6-lab-14: A reused process id counts as a live agent and blocks train, validate and merge

Severity: medium

Affected: dlnet/exp/agents.py (`running_in`, line 97; `claim_agent`)

Impact: The claim of an agent session that died without a release blocks its experiment as soon as another process has its pid, and a new agent gets the role `reader`.

Reproduction: claim with the pid of an unrelated `sleep`, `exp validate`

Actual: step 1 failed: `something runs in the worktree (agent pid 470): stop it first`

Expected: A dead claim does not count.

Root cause: The same as o6-lab-13: `pid_alive` without the start time. The claim has `since`.

Suggested fix: One helper for both: alive and not started after the record was made.

Test: `FAILED test_o6-lab.py::test_o6_lab_14_a_reused_pid_is_not_a_live_agent`

## o6-lab-15: The token of one MLflow server is sent to another

Severity: medium

Affected: dlnet/mlflow_cli.py (`effective`, line 69); the environment of a job in dlnet/service.py (`_run_one`) is merged the same way

Impact: With a server and token set by `dlnet mlflow set`, exporting `MLFLOW_TRACKING_URI` for another server sends it the token of the first. Exported user name and password are ignored, because the stored token wins.

Reproduction: settings with token `SECRET` for server A; `MLFLOW_TRACKING_URI` of a local fake server B; `mlflow status`; again with `MLFLOW_TRACKING_USERNAME` and `_PASSWORD`

Actual: Authorization headers server B received: `['Bearer SECRET', 'Bearer SECRET']`

Expected: No header the first time, `Basic ...` the second time.

Root cause: The two sources are merged key by key.

Suggested fix: When the environment names an address, take the sign-in only from the environment; when it names a user or a token, drop the stored sign-in. `configure` also keeps the old token when only the address changes; decide that in the same fix.

Test: `FAILED test_o6-lab.py::test_o6_lab_15_the_token_of_one_mlflow_server_is_not_sent_to_another`

## o6-lab-16: Two projects with the same name: the experiment call goes to the one opened last

Severity: medium

Affected: dlnet/exp_service.py (`resolve_project`, line 46)

Impact: The MCP tool and the dashboard accept a project name. With `~/a/lab` and `~/b/lab` both registered, `lab` silently means the last one opened. IDs start at E001 in every project, so a train, merge or close can hit the wrong project.

Reproduction: open two projects named `lab`; `resolve_project("lab")`

Actual: `.../b/lab`, no error

Expected: An error that lists both paths; with no name at all the function already refuses to guess.

Root cause: The loop returns the first match of the registry.

Suggested fix: Collect the matches and refuse when there are several with different paths.

Test: `FAILED test_o6-lab.py::test_o6_lab_16_two_projects_of_one_name_are_not_guessed`

## o6-lab-17: One `run.json` with `"metrics": null` breaks the whole experiments table

Severity: low

Affected: dlnet/exp/lifecycle.py (`read_runs`), dlnet/exp/verdict.py (`_values`, line 148)

Impact: `exp status`, `exp validate` and the table of every experiment end with a traceback. A project's own script, or an agent, can write such a file for a failed run; the DLNet template does not.

Reproduction: set `status: failed, metrics: null` in one run, `exp.rows(root)`

Actual: `AttributeError: 'NoneType' object has no attribute 'get'`

Expected: The run is listed with its problem ("a run that cannot be read is listed, never skipped").

Root cause: `info.get("metrics", {})` gives None for a null, and `_values` reads the metric before it looks at the status.

Suggested fix: Treat metrics that are not an object as `{}`, or the run as `unreadable`.

Test: `FAILED test_o6-lab.py::test_o6_lab_17_a_run_with_null_metrics_does_not_take_the_table_down`

## o6-lab-18: `sweep promote` says that weights were copied when they were not

Severity: low

Affected: dlnet/sweep_cli.py (`run`, line 155)

Impact: The user believes the package has the weights of the sweep; the older, better ones are still there. The text output does not say so (`--json` does).

Reproduction: promote a trial with best validation 0.9, then `dlnet sweep promote` of a sweep whose best is 0.501

Actual: `best configuration written to runs/r/top1_a/best_hparams.json; weights of tr-... copied`, while `model.pt` still holds `weights of lr 0.4`

Expected: The reason that is in `r["weights"]`.

Root cause: The text is fixed.

Suggested fix: Print `r["weights"]` when it is not `copied`.

Test: `FAILED test_o6-lab.py::test_o6_lab_18_sweep_promote_says_when_the_weights_were_kept`

## o6-lab-19: A project path with the part `mcp` makes every training count as idle

Severity: low

Affected: dlnet/exp/agents.py (`is_idle`, line 119; `_MCP_WORD`, line 36)

Impact: In a project folder such as `~/mcp-lab`, `update`, `validate` and `merge` do not see a training that runs in the worktree and go on under it.

Reproduction: `is_idle("/usr/bin/python /home/u/mcp-lab/.dlnet/worktrees/E002/scripts/train.py E002")`

Actual: `True`

Expected: `False`: the docstring says that an argument of a training script never counts.

Root cause: The pattern is searched in the whole path of a word.

Suggested fix: Search the last part of a path only, and keep package names such as `@scope/some-mcp-server`.

Test: `FAILED test_o6-lab.py::test_o6_lab_19_a_training_in_a_folder_named_mcp_is_not_idle`

## o6-lab-20: `trials train` accepts values that cannot train

Severity: low

Affected: dlnet/trials.py (`_resolve_hparams`); sibling of BUG-094

Impact: The trial starts, fails, and the reason misleads: "training diverged" for zero epochs.

Reproduction: `dlnet trials train ...` on a real designed package with `--epochs 0`, `--batch 0`, `--lr nan`

Actual:

    --epochs 0: FloatingPointError: training diverged: no finite validation score in 0 epoch(s)
    --batch 0:  ValueError: range() arg 3 must not be zero
    --lr nan:   ValueError: Invalid learning rate: nan

Expected: Refused before a trial is made (`E-ARGS-INVALID`), as `sweep` does.

Root cause: Only the sweep checks values (`sweep._num`).

Suggested fix: Use the same check in `_resolve_hparams`.

Test: `FAILED test_o6-lab.py::test_o6_lab_20_a_trial_that_cannot_train_is_refused` ([bad0] to [bad3])

## o6-lab-21: `exp merge --tag` fails when git is set to sign tags

Severity: low

Affected: dlnet/exp/landing.py (`merge`, line 186)

Impact: With `tag.gpgSign=true` the merge ends after the whole gate with a message of git that names no cause. Main is not changed. With a real editor set, git would open it while main is locked (not tried).

Reproduction: `git config tag.gpgSign true`, `exp merge E002 --tag`

Actual: `ExpError: fatal: no tag message?`

Expected: The merge lands with its tag.

Root cause: `git tag NAME SHA` becomes a signed, annotated tag, which needs a message.

Suggested fix: `git -c tag.gpgSign=false tag ...`, or give it a message with `-m`.

Test: `FAILED test_o6-lab.py::test_o6_lab_21_merge_with_a_tag_when_git_signs_tags`

## o6-lab-22: One empty `trial.json` ends `sweep list` and `trials show|delete` with a traceback

Severity: low

Affected: dlnet/trials.py (`_refresh` / `refresh`, line 338; `get`, `delete`), dlnet/sweep.py (`_trial_safe`)

Impact: After a power loss a replaced file can be empty (the writes are not synced). That one trial takes down the list of all sweeps and cannot be deleted. `trials list` skips it.

Reproduction: empty the `trial.json` of a trial in a finished sweep; `Sweeps.listing(advance=False)`

Actual: `TypeError: 'NoneType' object is not subscriptable` (dlnet/trials.py:340)

Expected: The sweep is listed and the trial shown as unreadable.

Root cause: `_read` gives None for a broken file, and only `listing` checks for it; `_trial_safe` catches only ServiceError.

Suggested fix: Raise a ServiceError in `Trials` when the record cannot be read, and let `delete` remove such a folder.

Test: `FAILED test_o6-lab.py::test_o6_lab_22_an_empty_trial_json_does_not_break_the_sweeps`

## Checked and fine

Run:

- Project tests, runs, verdict and merge into a main that is not checked out: `exp validate` and `exp merge` land a good experiment.
- `log.showSignature=true` in git does not disturb the check for stale runs.
- A missing worktree whose branch is gone: `update` and `close` refuse with a clear message (there is no command that removes such an entry; I count that as a missing feature).
- The read-only `sweep list|show|rank` of BUG-116 with a deleted trial in a finished sweep.

By reading only:

- Checkpoints and `trial.json`, `sweep.json`, `mlflow.json`: written to a temporary file and renamed; `metrics.jsonl` is cut back to the checkpoint before a resume, and a half-written line is dropped.
- Best trial and ranking: the recorded `val` is a score where higher is better, so `max` is right; metrics to minimise are handled in `verdict.metric_mode`, and an unclear name is refused.
- Locks are `flock` and end with their process; `advance`, `put_back` and `_recovered` in the landing code.
- git paths with letters outside ASCII (`core.quotePath` is switched off for every call).
- Colab: the bundle for two files of one name, the stop of the session on every path, cancel while streaming.
- MLflow: steps are not recorded twice on resume and sync; a resumed run that had been closed goes on.
- Approvals: bound to project, experiment, arguments, commit and main; used once.

## Review of the 2.19.1 fixes in this area

- BUG-116: read-only commands and `--local-slots` are right; the deleted trial is fixed only for reading (o6-lab-04, o6-lab-05).
- BUG-098: closes the hole for servers, but breaks the command line (o6-lab-03).

## Not reproduced

- Two containers on one workspace: each sees no process of the other, so by the code a second one would mark the running trials of the first `lost`. Not run. `compose.yaml` uses one container for the dashboard and the MCP server.
- A stop between the first line of `metrics.jsonl` and the first `last.pt` would leave a trial that `resume` refuses ("has no checkpoint"). The window is a few milliseconds; not hit.
- After a killed `sweep run` the record stays `running` until a dashboard or MCP server looks at it, since `sweep show` no longer moves it on. By reading; `sweep cancel` ends it.

## Not covered

- CUDA (o6-lab-11 was shown on the CPU), Windows and macOS (`msvcrt` locks, process groups).
- The real Colab service and a real MLflow server, by the rules of the hunt; `mlflow_log.record_design` against a failing server.
- A data folder instead of a data file on Colab.
- `exp start` from many processes at once; a project folder that was moved after its worktrees were made.
