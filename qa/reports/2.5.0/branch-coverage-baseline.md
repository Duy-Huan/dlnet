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
