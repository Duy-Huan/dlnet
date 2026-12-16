# Branch coverage baseline (2026-12-15, integration agent)

Measured on branch `dlnet` at 82cc8da with `coverage run --branch -m pytest` (whole suite, CLI subprocesses included), `coverage report --fail-under=0`.

- Statements: 19,874, missed 0 (the 100% line floor holds).
- Branches: 6,020, partial 96 -> **98.4% of branches covered, 99% combined**. Never measured before.
- The partial branches are spread over about 60 files, one to nine per file; the largest counts are in `ui_server.py` (9), `mcp_http.py` (8), `mcp_tools.py` (7), `core.py` (6), `standalone.py` (6), `paper.py` (5), `search.py` (4).
- Typical shape: `if x:` whose false path or a loop that never runs zero times is untested (`NN->exit`, `NN->MM`).
- Plan (v2.9.0 item 1): after the four refactors are merged (line numbers move), re-measure, add one test per partial branch (assert behavior, no pragma), then set `branch = true` with the 100% floor in `pyproject.toml` and the CI `coverage` job.

Tail of the report (files with partial branches, last 45 lines of the run):

```
dlnet/core.py               482      0    156      6    99%   42->exit, 70->62, 88->87, 193->195, 471->476, 712->exit
dlnet/datacard.py           114      0     20      1    99%   195->198
dlnet/gan_data.py            48      0      6      1    98%   13->15
dlnet/gan_run.py            186      0     34      1    99%   275->253
dlnet/latex.py               61      0     22      1    99%   47->51
dlnet/mcp_http.py           562      0    194      8    99%   228->exit, 250->264, 316->exit, 327->exit, 331->exit, 349->exit, 364->exit, 40
dlnet/mcp_server.py         152      0     50      2    99%   110->exit, 209->211
dlnet/mcp_stdio.py           68      0     18      1    99%   50->exit
dlnet/mcp_tools.py          701      0    256      7    99%   891->890, 950->952, 1065->1069, 1223->1225, 1257->1255, 1295->1297, 1365->1367
dlnet/notebook.py            87      0     24      1    99%   490->487
dlnet/objectives.py          95      0     42      1    99%   93->89
dlnet/paper.py              436      0    182      5    99%   122->128, 375->374, 681->683, 772->780, 847->851
dlnet/paper_import.py      1210      0    690      3    99%   344->350, 765->767, 1755->exit
dlnet/plan.py               156      0     42      2    99%   212->216, 251->256
dlnet/plugins/hsi_sr.py      94      0     20      1    99%   166->165
dlnet/proxies.py            116      0     34      1    99%   110->109
dlnet/report.py             125      0     44      2    99%   94->109, 120->124
dlnet/search.py             403      0    196      4    99%   37->exit, 51->56, 373->370, 610->595
dlnet/seeds.py              150      0     80      2    99%   260->263, 271->276
dlnet/selfmanage_cli.py      80      0     30      1    99%   86->89
dlnet/service.py            411      0    134      1    99%   166->exit
dlnet/standalone.py         359      0    168      6    99%   166->165, 180->exit, 236->233, 239->217, 246->245, 529->532
dlnet/surrogate.py           95      0     18      1    99%   147->146
dlnet/sweep.py              332      0    136      2    99%   130->138, 239->exit
dlnet/tensor_lora.py        116      0     52      1    99%   156->158
dlnet/trials.py             335      0    118      2    99%   446->445, 459->458
dlnet/trials_cli.py         125      0     36      1    99%   143->145
dlnet/ui_server.py          699      0    272      9    99%   246->248, 255->263, 354->353, 356->353, 372->375, 516->510, 679->exit, 731->73
dlnet/unfold.py              88      0     18      2    98%   86->89, 116->102
dlnet/unfold_run.py          83      0     14      1    99%   115->117
dlnet/zoo/cost.py            47      0     10      1    98%   48->exit
dlnet/zoo/ops_domain.py     231      0     30      1    99%   368->371
dlnet/zoo/ops_freq.py       301      0     32      2    99%   354->356, 356->358
dlnet/zoo/ops_graph2.py     312      0     36      3    99%   98->96, 193->exit, 241->exit
dlnet/zoo/ops_hsi.py        304      0     34      1    99%   165->167
dlnet/zoo/ops_img.py        313      0     28      1    99%   322->324
dlnet/zoo/ops_lib.py        120      0     28      1    99%   160->exit
dlnet/zoo/ops_modern.py     151      0     14      1    99%   252->255
dlnet/zoo/ops_prim.py       599      0    210      1    99%   820->822
dlnet/zoo/presets.py        100      0     36      2    99%   317->324, 469->471
dlnet/zoo/space.py          314      0    152      1    99%   90->95
---------------------------------------------------------------------
TOTAL                     19874      0   6020     96    99%

54 files skipped due to complete coverage.
```


## Re-measured after the refactors (2026-12-16, branch refactor-tooling at the merge of dlnet 47af33c)

Same command (`coverage run --branch -m pytest`, whole suite with e2e, `coverage combine`, `coverage report --fail-under=0`): 20,774 statements, 0 missed; 6,054 branches, **82 partial** (98.6% of branches). The zoo has 1 partial branch left (`dlnet/zoo/presets.py`), the other 81 partial branches are listed here and are being closed one test per branch (see "Status" below).

| Module | Partial branches (line->line) |
|---|---|
| `dlnet/advisor.py` | 174->176 |
| `dlnet/core.py` | 42->exit, 70->62, 88->87, 193->195, 471->476, 712->exit |
| `dlnet/datacard.py` | 195->198 |
| `dlnet/design_run.py` | 105->95, 584->588, 796->804 |
| `dlnet/gan_data.py` | 13->15 |
| `dlnet/gan_run.py` | 275->253 |
| `dlnet/latex.py` | 47->51 |
| `dlnet/mcp_http.py` | 228->exit, 250->264, 316->exit, 327->exit, 331->exit, 349->exit, 364->exit, 404->408, 572->exit |
| `dlnet/mcp_server.py` | 210->212 |
| `dlnet/mcp_stdio.py` | 59->exit |
| `dlnet/mcp_tools.py` | 364->363, 426->428 |
| `dlnet/mcp_tools_explore.py` | 103->105, 137->135, 175->177 |
| `dlnet/mcp_tools_files.py` | 146->148 |
| `dlnet/mcp_tools_lab.py` | 54->58 |
| `dlnet/notebook.py` | 490->487 |
| `dlnet/objectives.py` | 93->89 |
| `dlnet/paper/card.py` | 93->99 |
| `dlnet/paper/compare.py` | 63->71, 138->142 |
| `dlnet/paper/official.py` | 33->32 |
| `dlnet/paper/package.py` | 215->217 |
| `dlnet/paper_import/graph.py` | 351->353 |
| `dlnet/paper_import/static.py` | 498->exit |
| `dlnet/paper_import/tracing.py` | 112->118 |
| `dlnet/plan.py` | 212->216, 251->256 |
| `dlnet/plugins/hsi_sr.py` | 169->168 |
| `dlnet/report.py` | 94->109, 120->124 |
| `dlnet/search.py` | 37->exit, 51->56, 349->346, 639->624 |
| `dlnet/seeds.py` | 260->263, 271->276 |
| `dlnet/selfmanage_cli.py` | 86->89 |
| `dlnet/service.py` | 177->exit |
| `dlnet/standalone.py` | 166->165, 180->exit, 236->233, 239->217, 246->245, 529->532 |
| `dlnet/start.py` | 133->136 |
| `dlnet/surrogate.py` | 147->146 |
| `dlnet/sweep.py` | 122->130, 225->exit |
| `dlnet/tensor_lora.py` | 156->158 |
| `dlnet/trials.py` | 453->452, 466->465 |
| `dlnet/trials_cli.py` | 143->145 |
| `dlnet/ui_app.py` | 58->57, 60->57, 76->79, 220->214 |
| `dlnet/ui_mcp.py` | 113->115, 122->130 |
| `dlnet/ui_server.py` | 93->exit, 145->147, 223->225 |
| `dlnet/unfold.py` | 86->89, 116->102 |
| `dlnet/unfold_run.py` | 117->119 |
| `dlnet/zoo/presets.py` | 476->478 |

Status: filled in as the tests land (see the commits "tests: branch ..."); `.coverage` data is never committed.

## Final status (rounds 1-14, `tests/test_branches.py`)

82 partial branches outside the zoo were measured; one behavior test per branch
landed in `tests/test_branches.py` (rounds 1-14), and `seeds.select` was
restructured (same result) to drop an unreachable loop exit. The last full
`coverage run --branch` measurement (before rounds 13-14) had about 25 partial
branches left; rounds 13-14 closed paper card/compare/official and notebook.

Still open (not re-measured after round 14) and why:

| Module | Branches | Why still open |
|---|---|---|
| `dlnet/design_run.py` | 105->95, 584->588, 796->804 | needs a full design-pipeline harness with injected stage results |
| `dlnet/gan_run.py` | 275->253 | loop exit needs a GAN training stub |
| `dlnet/mcp_http.py` | 572->exit | server-shutdown path, thread timing |
| `dlnet/paper/compare.py` | 63->71 | needs a card with a specific partial table |
| `dlnet/paper/package.py` | 215->217 | export of a card without optional section |
| `dlnet/paper_import/{graph,static,tracing}.py` | 351->353, 498->exit, 112->118 | need synthetic torch.fx graphs |
| `dlnet/plan.py` | 212->216 | budget corner case |
| `dlnet/plugins/hsi_sr.py` | 169->168 | likely unreachable on real data |
| `dlnet/search.py` | 349->346, 639->624 | need a deeper search harness |
| `dlnet/standalone.py` | 236->233, 239->217, 246->245 | need synthetic zoo modules; probably unreachable on the real zoo |
| `dlnet/ui_mcp.py` | 113->115, 122->130 | MCP bridge error paths |
| `dlnet/unfold_run.py` | 117->119 | loop exit |

These are the next candidates; none is hidden with `# pragma: no cover`.

## Result (2026-12-16, after the second pass)

All residual branches above were closed: a behavior test for each in `tests/test_branches.py`
(rounds 15+), or, where the branch could never be taken, the dead condition was removed from
the code (same behavior): `design_run._design` (`result` is always a dict),
`paper_import.static._functional_layer` (`elif group_norm` is the only case left: `else`),
`ui_server._send` (no `do_HEAD`, so a HEAD request never reaches it),
`paper_import.graph._function` (`_fname` strips the `_` of a function, so an in-place name is
always a method call).

Measured with the CI command (`coverage run -m pytest -q -p no:cacheprovider`, `coverage
combine`, `coverage report`) and `branch = true` in `pyproject.toml`:
**21330 statements, 6180 branches, 0 missed, 0 partial, 100%** (3614 passed, 2 skipped, 40 min).
