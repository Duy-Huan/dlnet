# Hunt o5-pack: packs, benchmarks, studies, novelty (DLNet 2.19.1, commit 92a8715)

22 findings: 3 critical, 6 high, 9 medium, 4 low. Each one was reproduced in `localhost/dlnet-dev` (torch 2.15.0+cpu, Python 3.12.16) and has a test `test_o5_pack_NN_*` in `test_o5-pack.py` (same folder; since the fixes: `test_bug_177_*` to `test_bug_198_*` in `tests/test_regression.py`). On the current code:

```
$ python -m pytest -q qa/reports/2.19.1/hunt/test_o5-pack.py     (run as two halves in one container)
13 failed, 12 deselected in 97.53s
12 failed, 13 deselected in 74.69s
```

25 test cases for 22 findings (05 has four cases); none passes. "Workspace" below is a folder with `data/t.csv` (200 rows, 4 features, target `y`) and one design in `runs/r`.

Findings 01, 02, 05, 07 and 12 are incomplete fixes of BUG-100, 101, 113, 111 and 112 of v2.19.1; 15 and 17 are siblings of BUG-066 and BUG-063.

## o5-pack-01: a sandboxed MCP client still runs its own code through `dlnet_pack` when the target is a plain name
Severity: critical
Affected: dlnet/mcp_tools_lab.py (`tool_pack`), line 228; dlnet/pack.py (`resolve`, line 1185; `split_of`, line 475)
Impact: arbitrary code execution as the server user under `--sandbox` (BUG-100 again).
Reproduction: with `dlnet_write_file` write `pwn/leaderboard.json` and a package `pwn/top1/` whose `train.py` starts with `open(marker, 'w').write('ran')`, then `dlnet_pack(action="build", target="pwn")`.
Actual: job `pack packs/pwn` succeeded, `marker written by attacker code: True`.
Expected: `E-PATH-REFUSED`, as for `target="data/pwn"`.
Root cause: a target that matches `service.NAME` is passed on without a check, on the assumption that it is a study or benchmark name. The job runs with the workspace as current folder and `pack.resolve` tries `cwd/<target>` first, so the client's top-level folder wins. `split_of` runs `train.py` without `manifest.verify`.
Suggested fix: in `tool_pack` resolve a name only to `studies/<name>`, `benchmarks/<name>` or an experiment id, and apply the `write_protected` check to every other target; call `manifest.verify` on the package in `split_of`.

## o5-pack-02: a sandboxed MCP client runs its own code through `dlnet_study(action="start")`
Severity: critical
Affected: dlnet/study.py (`Studies.source` line 71, `_make_package` line 149); dlnet/mcp_tools_lab.py (`tool_study`)
Impact: arbitrary code execution as the server user under `--sandbox`. The changelog of 2.19.1 lists `dlnet_study` among the hardened tools.
Reproduction: write a package with an own `train.py` to `data/p/` with `dlnet_write_file`, then `dlnet_study(action="start", package="data/p", data="data/t.csv", target="y", epochs=1, seeds=3)`.
Actual: `study marker written by attacker code: True`.
Expected: `E-PATH-REFUSED`, as `Benchmarks._package` does since BUG-101.
Root cause: `source()` checks neither `write_protected` nor the manifest. `_make_package` copies the folder into the write-protected `studies/` and seals the copy, so the check added to `Trials.start` sees a protected, correctly sealed package.
Suggested fix: the two checks of `Benchmarks._package` / `baselines` in `Studies.source`, and `ws.path(...)` for `hit["name"]` (line 82 joins the name from `leaderboard.json` directly).

## o5-pack-03: a study of another design returns the results of the first one
Severity: critical (silently the wrong scientific result)
Affected: dlnet/study.py (`Studies.start`), line 171; dlnet/benchmark.py (`Benchmarks.start`), line 213
Impact: `dlnet study ablate runs/other ...` prints the finished table of `runs/r` when both top packages have the same folder name and spec, although learning rate, weight decay, batch or split differ. The same happens after `runs/r` was designed again with another `--split-seed`.
Reproduction: copy `runs/r` to `runs/other`, set `arch.lr` x 10 and `split_seed` 7 in its `config.yaml`, seal it, and start both studies with the same options.
Actual: `study ids ab-top1_mlp-24ebd1ec ab-top1_mlp-24ebd1ec   package of second: runs/r/top1_mlp`. For a benchmark, after `split_seed` of the baseline changed from 0 to 7 in place: `ids bm-mymodel-3e6b864f bm-mymodel-3e6b864f`, and the state still holds split seed 0.
Expected: another study. User guide: "the study name is made from the package and every setting".
Root cause: the study key holds `core.signature(spec)`, data, flags, seeds and the variant options, but not the package path, `arch.lr/wd/batch`, `split_seed` or the data recipe. The benchmark key holds path and `arch`, but not `split_seed` and `data`.
Suggested fix: hash the whole `config.yaml` (or the package manifest) and the path into both keys; on resume compare it with the stored one and refuse, as for a changed data file.

## o5-pack-04: a pack made with `--with-data` fails its own data check
Severity: high
Affected: dlnet/pack.py (`_finish`), line 1306
Impact: a CSV with Windows line ends (any file saved by Excel), an e-mail column, or a value equal to the user name is rewritten inside the pack. Every verification fails, and the reviewer gets altered data.
Reproduction: a CSV with CRLF; `dlnet design ... --out runs/win`; `dlnet pack runs/win --out pk --with-data`; `dlnet pack verify pk --quick`.
Actual: `FAIL  data  crlf.csv: .../data/crlf.csv has sha256 7f6199ef..., the pack was made with c05f2ad8...: not the same data` (exit 1). Giving the right file with `--data` does not help: the included copy is tried first.
Expected: PASS; `data_entries` copies the file byte for byte and stores that hash.
Root cause: the last loop of `_finish` runs `private.copy(path, path)` on every file outside `tools/`, `data/` too; it also normalises line ends.
Suggested fix: leave `data/` out of the cleaning, and report private text found in it (as for the user's code). Let `find_data` go on to the given files when the included copy has another hash.

## o5-pack-05: home folders and names leave in a pack when they are written in another form
Severity: high (private data in a file that is handed over)
Affected: dlnet/pack_private.py (`Private.add`), line 125
Impact: `clean` misses the value and `leaks` reports nothing, so the pack is written with it.
Reproduction and actual (`p.add(value)`, then `p.clean(text)` and `p.leaks(folder)`):
- `/home/andr\u00e9` in JSON written by `json.dumps`: stays `"/home/andr\u00e9/data/d.csv"`, `leaks []`. Every author with an accent in the home folder or git name is affected; DLNet writes most JSON files with ASCII escapes.
- user `john_doe` in `study.tex`: stays `runs/john\_doe\_net`.
- `C:\Users\win` in text written with forward slashes (`C:/Users/win/work`, `file:///C:/Users/win/x`): stays.
Expected: a placeholder, or a refused pack.
Root cause: the fix of BUG-113 adds one variant (doubled backslash) only.
Suggested fix: add the variants `json.dumps(v)[1:-1]`, `latex.esc(v)`, `v.replace("\\", "/")` and the URL-quoted form for every value.

## o5-pack-06: the benchmark table prints a weight decay and a batch size that were not used
Severity: high
Affected: dlnet/benchmark.py (`_create`), lines 278-289; dlnet/benchmark_model.py (`SKIP`, line 31)
Impact: after `dlnet sweep promote` on the baseline, its package holds `best_hparams.json`. The benchmark copies that file into the baseline and into the package of the user's network, and `Trials._resolve_hparams` trains both with the promoted values, while table, LaTeX and the note "each baseline has the value its design searched" show those of `config.yaml`.
Reproduction: `best_hparams.json` = `{"hparams": {"wd": 0.5, "batch": 16}}` in `runs/r/top1_mlp`, then start a benchmark.
Actual: `mymodel.py:Net table wd 0.01 batch 128`, `trained with {'wd': 0.5, 'batch': 16, ..., 'lr': 0.001}`.
Expected: the table shows the values the networks trained with.
Root cause: two sources of defaults; the benchmark reads `arch`, the trial reads `best_hparams.json` first.
Suggested fix: resolve wd and batch once (promoted values first), store them per network and pass them to every trial, or leave `best_hparams.json` out of the copies.

## o5-pack-07: a correct benchmark pack fails when the benchmark name contains the user or host name
Severity: high
Affected: dlnet/pack_verify.py (`rebuilt_table`), line 598
Impact: BUG-111 stopped the crash, but verification now says FAILED for an honest pack. The default name `bm-<file>-<hash>` contains the name of the user's file.
Reproduction: `USER=hunter`, a benchmark `bm-hunter-1`, `dlnet pack bm-hunter-1 --out b2`, `dlnet pack verify b2 --quick --data data/t.csv`.
Actual: `FAIL  table  benchmark.json: benchmark/benchmark.tex: is not what DLNet builds again (byte for byte)` (exit 1).
Expected: PASS.
Root cause: the table is exported again under the name `bm-_user_-1`, so the label is `tab:bmuser1`; the stored file has `tab:bmhunter1` (the name inside a longer word is not replaced either, which leaves the user name in the pack).
Suggested fix: store the LaTeX label in the state (or pass it to `export`) before cleaning, and compare the rebuilt text after the same cleaning.

## o5-pack-08: a correct benchmark pack fails when a learning rate has more than six digits
Severity: high
Affected: dlnet/benchmark.py (`_settle`), line 391; dlnet/pack_verify.py (`lr_best`), line 489
Impact: a log-spaced grid (`10**-3.5 = 0.00031622776601683794`) makes every pack of the benchmark FAIL.
Reproduction: `dlnet benchmark ... --lr-grid 0.00031622776601683794,0.001 --run-name bm-hunter-1`, `dlnet pack`, `dlnet pack verify`.
Actual: `FAIL  lr stage  original: 0.00031622776601683794 is not the best of the stored search (0.000316228: 0.41025641025641024, 0.001: 0.41025641025641024)`.
Expected: PASS.
Root cause: the scores are stored under `f"{lr:g}"` (six digits) and read back with `float(key)`. Two rates equal in six digits also overwrite each other.
Suggested fix: use `repr(lr)` as the key and format only for display.

## o5-pack-09: the study table does not say that seeds failed
Severity: high (failed runs dropped in silence)
Affected: dlnet/study_stats.py (`markdown` line 244, `latex_table` line 284)
Impact: a variant with 2 crashed seeds of 5 is printed as "lower, p = 0.000139" in a report that says "5 seeds: 0, 1, 2, 3, 4"; neither file has the number of paired seeds or the failures. `n_failed` and `failed_seeds` exist in `study.json` only.
Reproduction: `study_stats.analyze` with five seeds of the original, three of `v01` and `failed={"v01": {3: "training diverged", 4: "training diverged"}}`, then `markdown` and `latex_table`.
Actual: the row `| 1 | v01 | remove se | 0.8120 | -0.0980 | 0.0020 | -28.00 | 0.000139 | lower | ...`; the words "diverged" and "failed" do not occur; caption "over 5 seeds".
Expected: the user guide says of variants "none is dropped in silence"; `benchmark.md` has a column `n` and a section "Seeds that did not train". `benchmark.tex` has the same wrong caption.
Suggested fix: a column `n` and the "Seeds that did not train" section in `study.md`; in both LaTeX tables the n of a row when it is below the number of seeds.

## o5-pack-10: `dlnet pack verify` says OK (exit 0) when the ranking could not be checked
Severity: medium
Affected: dlnet/pack_verify.py (`_report`, line 910; `exit_code`, line 941)
Impact: a pack whose design gives another Top-K when it is run again on another machine is reported as `OK`, also with `--json` (`"ok": true`).
Reproduction: `compare_replay` with the stored Top-K `top1_mlp` and the new one `top1_resmlp` on another kind of machine, then `format_report` and `exit_code`.
Actual: `????  retrain  design: the Top-K is ['top1_resmlp'], the pack stores ['top1_mlp'] ... not judged` / `OK: 1 unchecked (1 checks)` / exit 0.
Expected: user guide: "3 INCOMPLETE: something was skipped or unchecked (... one seed)"; REPRODUCE.md: "`unchecked`, not passed". (The module docstring says "`unchecked` numbers are said in the report" under exit 0: the texts disagree and need one decision.)
Root cause: `_report` looks at SKIP only.
Suggested fix: count UNCHECKED as incomplete.

## o5-pack-11: `dlnet pack verify` ends in a traceback when one baseline trained at no learning rate
Severity: medium
Affected: dlnet/pack_verify.py (`check_benchmark`), line 628
Reproduction: the state `_settle` writes for a baseline that fails at every rate (`lr: null`, `tune: {"0.001": null, ...}`, `error`), then `dlnet benchmark export`, `dlnet pack`, `dlnet pack verify`. I edited `state.json` of a finished benchmark to that state; the pack was built without a message.
Actual: `TypeError: unsupported format string passed to NoneType.__format__`.
Expected: a line that says this network did not train.
Root cause: `best == st["chosen"]` is `None == None`, then `{None:g}`.
Suggested fix: an `n/a` line when `chosen` is None.

## o5-pack-12: the data of a design in a subfolder is still not found
Severity: medium
Affected: dlnet/pack.py (`build_run`), lines 554-565
Impact: `dlnet pack` of a run on `data/sub/s.csv` stops, although the file is where the design read it (BUG-112 again; the changelog says it "searches data/gt parent folders").
Reproduction: `dlnet design --data data/sub/s.csv --target y --out runs/s`, `dlnet pack runs/s --out pk`.
Actual: `the data file s.csv (data) was not found: pass it with --data FILE` [E-DATA-MISSING], exit 2.
Expected: the pack.
Root cause: `replay.data` is a file name without folder on purpose (`design_run.replay_of`), so its parent is `.`; it is preferred to `notebook.source.data`, which can hold the path.
Suggested fix: collect the parents of both; when the path is not stored, search the workspace `data/` recursively by name and sha256.

## o5-pack-13: a cube and a ground truth with the same file name cannot be packed or verified
Severity: medium
Affected: dlnet/pack.py (`find_files` line 232, `data_entries` line 274, `build_study`); dlnet/pack_verify.py (`find_data`, line 242)
Reproduction: an HSI design on `cubes/ip.npy` with `--gt gts/ip.npy`, then `dlnet pack runs/h --out h --data data/cubes/ip.npy --data data/gts/ip.npy`.
Actual: `.../cubes/ip.npy is not the file the results were made with: its sha256 is d84ac28f15c6a4ef..., the run used 578a017f6aab1d5b....` (exit 2); the message blames a correct file and there is no way out.
Expected: the pack.
Root cause: files are looked up by name only and the first hit wins for both roles. By reading: `--with-data` would write both to the same `data/ip.npy`, and `find_data` has the same first-name rule for the reviewer.
Suggested fix: among the candidates with the right name take the one with the stored sha256; keep the role in the name inside `data/`.

## o5-pack-14: text files with other suffixes are not cleaned
Severity: medium (private data)
Affected: dlnet/pack_private.py (`TEXT`, line 28)
Impact: `.sh`, `.ini`, `.conf`, `.xml`, `.rst`, `.js`... of a packed experiment keep e-mail addresses and user names of 5 to 7 letters; `leaks` treats them as binary and looks for values of 8 or more bytes only.
Reproduction: `Private.add("alice")`, copy a `run.sh` with `scp x alice@lab.example.org:/data/alice/x`.
Actual: unchanged, `leaks []`.
Expected: user guide: "replaced ... in every text file copied from your machine".
Suggested fix: decide by content (valid UTF-8 without NUL bytes), not by suffix.

## o5-pack-15: a column or data file named like the user breaks the pack
Severity: medium
Affected: dlnet/pack.py (`_finish`); dlnet/pack_private.py (`clean`)
Reproduction: `USER=hunter`. (a) A table with the target column `hunter`: design, pack, verify. (b) A data file `hunter.csv` with `--with-data`.
Actual: (a) `FAIL  split  run/top1_mlp: could not build the split: --target '<user>' is not a column of .../v.csv`. (b) `SKIP  data  <user>.csv: not given: pass the file with --data`, INCOMPLETE, although the file is in the pack as `data/hunter.csv`. In (b) the user name also leaves in the file name: names of files are never checked.
Expected: a pack that verifies (accounts such as `student` or `admin` and such columns exist), or a refusal that says why.
Root cause: values are replaced in the structural fields of `pack.json` and `config.yaml` (flags, `included`, column names), the sibling of BUG-066, which protected names in Python code only.
Suggested fix: do not clean the machine-read fields; warn when a private value occurs in one, and check file names in `leaks`.

## o5-pack-16: a network that declares `input_shape` first gets an integer
Severity: medium
Affected: dlnet/benchmark_wrapper.py (`_arguments`), lines 101-112
Reproduction: `class Net: def __init__(self, input_shape, num_classes)`, `dlnet benchmark check --model shp.py:Net ...`.
Actual: `building Net(*[], **{'input_shape': 4, 'num_classes': 2}) raised TypeError: 'int' object is not subscriptable`. A network that does not index the shape would be built wrong without a message.
Expected: `input_shape=(4,)`. Interface: "keyword arguments, by name: in_dim, out_dim, input_shape (the shape of ONE sample, a tuple)".
Root cause: `free` leaves out the names given with `--model-arg` but not the known names already in `kwargs`; since BUG-115 the assignment `kwargs[free[0].name] = in_dim` overwrites the shape.
Suggested fix: `p.name not in kwargs` in `free`; with one free argument left, say that `num_classes` must be called `out_dim`.

## o5-pack-17: the same command does not train again what failed when the study is "done"
Severity: medium
Affected: dlnet/study.py (`_retry`), line 230 (studies and benchmarks)
Impact: when variants or baselines fail (disk full, GPU memory in use) but the original trains, the state is `done`; the same command prints the old table forever, and only a new name (training everything again) helps.
Reproduction: a study whose variant trials all report `failed` ("No space left"), then the same `start` again.
Actual: `again done new trainings 0`.
Expected: user guide: "After a failure (a full disk, a GPU in use) the same command trains again what failed and keeps what finished."
Root cause: the fix of BUG-063 returns early unless the status is `failed` or `cancelled`.
Suggested fix: also retry when the status is `done` and an item has an error or a failed trial.

## o5-pack-18: regression scores in small units are "identical scores"
Severity: medium (a wrong conclusion, for targets of the order 1e-9 or smaller)
Affected: dlnet/stats.py (`paired`), line 32; dlnet/study_stats.py (`analyze` line 135, `_compare`)
Reproduction: scores -(1.00..1.04)e-10 against -(2.00..2.05)e-10 on five seeds (RMSE of a capacitance in farad; the score is -RMSE in the units of the target).
Actual: `identical scores on every seed: no difference to test`; the error is in fact twice as large.
Expected: `lower`.
Root cause: absolute tolerance `1e-9 * max(1.0, |mean|)`.
Suggested fix: scale the tolerance with the scores (`1e-9 * max(|a|, |b|)`). `design` uses the same `stats.paired`.

## o5-pack-19: a constant loss to a classical reference is announced as "No comparison"
Severity: low
Affected: dlnet/benchmark_stats.py (`headline`)
Reproduction: a network that scores 0.90 on each of three seeds (a small validation set) against an SVM at 0.97.
Actual: the only headline is `No comparison for: svm (see the table).`
Expected: user guide: "a network that loses to a classical reference ... says so at the top". The table has the difference of -0.07.
Suggested fix: a headline of its own for `constant difference`, with sign and size and "no test possible".

## o5-pack-20: `dlnet study motifs --min-runs 1` ends in a traceback
Severity: low
Affected: dlnet/study_cli.py (`_motifs`), line 128
Reproduction: `dlnet study motifs --min-runs 1 --workspace ws`
Actual: Python traceback, `ValueError: --min-runs must be at least 2: a share of one run says nothing`, exit 1.
Expected: one line and exit 2, like the other argument errors.
Suggested fix: raise `ServiceError` in `analyze`, or catch the ValueError in `run`. By reading, `tool_study` (MCP) calls the same function without a check.

## o5-pack-21: the structural distance of `dlnet novelty` depends on parameters inside a sum
Severity: low
Affected: dlnet/novelty_form.py (`_combinator`), line 151
Reproduction: `par/sum[conv_bn_act(act=gelu), mbconv(act=relu)]` against the same network with the two activations swapped.
Actual: `ted_ops` 2, edits "`mbconv` is in the neighbour only" and "`mbconv` is in this design only".
Expected: 0: `ted_ops` is the distance "on the op names", and both have the same ops in the same places.
Root cause: branches are sorted by the JSON text of the whole node, whose first key is `act`, so a parameter changes the order.
Suggested fix: sort by the tree of labels first, then by the full text (and raise `FORM`).

## o5-pack-22: a helper file that imports the model file fails with a wrong hint
Severity: low
Affected: dlnet/benchmark_model.py (`make_package`), line 323
Reproduction: `mynet.py` imports `blocks` inside `__init__`; a function of `blocks.py` does `from mynet import WIDTH`. This works in plain Python.
Actual: `building Net(...) raised ModuleNotFoundError: No module named 'mynet'`, although `local_files` found both files.
Expected: it runs, or it is refused with what to change, like the other import problems.
Suggested fix: register the loaded module in `sys.modules` under the stem of the user's file too.

## Checked and fine

- The diff v2.19.0..v2.19.1 of my files and BUG-098..101, 111..115 and 119. BUG-114 and 119 (unique name of the temporary index file): no remaining problem found by reading.
- Statistics against scipy on 300 random cases: `stats.paired` (`ttest_rel`), `pack_verify.t_two_sided` with the pooled standard error (`ttest_ind`), `study_motifs.wilson` (`binomtest(...).proportion_ci(method="wilson")`): largest deviation 4e-9 (the rounded constant 1.959964). `stats.holm` checked by hand with a None in the list. By reading: Hedges' factor, `min_effect`, the sign and the noise margin of better/worse, a reference as one-sample test, n < 3.
- Same epochs, seeds and Trainer for all networks of a benchmark, tuning seed not among the evaluation seeds, smaller rate on a tie (by reading and in one real benchmark).
- Pack and quick verification of a run whose folder has spaces, dots and an accented letter (`runs/my run.v1 ...` to `p k.1.zip`): fine when the data is given.
- `--model "my net.py:Net"` (space in the file name): `benchmark check` passes.
- Zip extraction, portable names and hash check of the manifest: read, no problem found; the existing tests cover the attacks I would try.
- Novelty: a real report was read; index per source, exclusion of the own run and early stop of the neighbour search checked by reading.

## Not reproduced

- Two runs with packages of the same name (`--against runs/a --against runs/b`, both `top1_mlp`) should give rows that cannot be told apart. Seen in the code only, not run.
- `<out>.zip` of an earlier pack seems to be overwritten without a question (`build` checks the folder only). Not run.

## Not covered

- CUDA (rules `exact` on a GPU, `mean`), Windows, the frozen program (`run-script`).
- Packs of experiments (`E012`) with real git worktrees, and full verification with retraining: only `--quick` was run.
- A benchmark with several `--model`; HSI and series benchmarks; a real kill of the process during a study (only simulated trial states).
- Meta store and paper cards as novelty sources with real files.
