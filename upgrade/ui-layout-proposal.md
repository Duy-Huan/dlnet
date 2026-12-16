# Dashboard layout proposal (read before building)

Status: proposal for owner review. Update: the Studio (VS Code Server), Apps and MATLAB-style workbench parts were dropped; VS Code Server (with notebooks inside it) stays as the editor (v2.7.3); the top bar is Home, Projects, Editor, Toolbox, Examples, Results (sections below that describe Studio are historical). Nothing in this file is built yet. It replaces the five sections (Start, Designs, Lab, Files, Connect) with four plus Settings, and is the shell every later page (Chat, Examples, Projects, Apps, Studio) lives in.

## Layout proposal (simple first; the IDE is one workspace, not the front door)
Principles: one primary action per screen; advanced options sit under "More"; the same four words everywhere (Design, Compare, Examples, Studio); dark and light; keyboard first.
Top bar (always): `DLNet` | Home | Projects | Studio | Toolbox | Examples | Results | (right side) Chat toggle, Jobs indicator, Settings gear. Settings holds what is now Connect and System. Five sections become four plus Settings.

### Screen 1: Home (new user, 10 seconds to the first design)
```
+------------------------------------------------------------------------------------+
| DLNet   Home   Studio   Examples   Results                    [Chat] [Jobs 1] [gear] |
+------------------------------------------------------------------------------------+
|                                                                                    |
|        Design a network from your data                                             |
|        +--------------------------------------------------+                        |
|        |  Drop a file or folder here   [ Choose data... ] |   tabular, image, HSI, |
|        +--------------------------------------------------+   series, audio, 3D    |
|        Target column / labels:  [ auto-detected: "species"  v ]   Budget: [10 min v]|
|                                          [ Design ]   More options v               |
|                                                                                    |
|   ---------------------------------------------------------------------------      |
|   Start from an example            Continue                                        |
|   [HSI land cover] [Indian Pines]   > indian_pines_block  (3 designs, 2 h ago)    |
|   [MNIST] [Spectra regression]      > wine_experiment     (running)                |
|                                      [ Open all examples ]    [ Open a project ]   |
+------------------------------------------------------------------------------------+
```
### Screen 2: Studio (the MATLAB desktop; everything docked and resizable, layout saved per project)
```
+------------------------------------------------------------------------------------+
| DLNet   Home  [Studio]  Examples  Results                     [Chat] [Jobs 1] [gear] |
+------------------------------------------------------------------------------------+
| DESIGN | EXAMPLES | APPS | GIT          <- toolstrip tabs like MATLAB                |
| [New design] [Open data] [Run] [Compare] [Export]  |  Run section | Cell: [Run][Next]|
+--------------+-------------------------------------------+-------------------------+
| CURRENT      | EDITOR / NOTEBOOK                         | WORKSPACE (variables)   |
| FOLDER       |  example.py        design.ipynb    [+]    |  name   size    class   |
|  data/       | +---------------------------------------+|  cube  145x145x200 f32  |
|  examples/   | | # %% Load and visualize               ||  y      21025    int64   |
|  runs/       | | cube = dlnet.hsi.load("data/ip.mat")  ||  model  72k params       |
|  example.py  | | dlnet.hsi.colorize(cube)              ||  --------------------   |
|  AGENTS.md   | | # %% Design                           || DETAILS                 |
|              | | designs = dlnet.design(ds, budget=...)||  selected: cube         |
| GIT          | +---------------------------------------+|  [preview] [plot]       |
|  dev  3 changes [Commit] [Push]                          |                         |
+--------------+------------------------------------------+-------------------------+
| COMMAND WINDOW                      | FIGURES / OUTPUT              | JOBS          |
| >> designs = dlnet.design(...)      | [band 80  --o------]  RGB v   | design 42%  x |
| running 3/12 candidates...          | click pixel -> spectrum       |               |
+------------------------------------------------------------------------------------+
Chat dock (toggle, right side, over Workspace): conversation, model picker, usage, "changes + Undo".
```
### Screen 3: Results (one design run, simple)
```
+------------------------------------------------------------------------------------+
| Results > indian_pines                                          [Open in Studio]    |
| Verdict: DLNet top-1 beats the best baseline (OA 0.5037 vs 0.2890), 5 seeds, p 0.03 |
| +--------+-----------------------+--------+--------+----------+  [ Compare... ]     |
| | Rank   | Design                | Score  | Params | Verdict  |  [ Export ]         |
| | 1      | afno_block            | 0.5037 | 37k    | beats    |  [ Train longer ]   |
| | 2      | gfnet_block           | 0.4890 | 57k    | tie      |  [ Open notebook ]  |
| | base   | random_forest         | 0.2890 | -      | -        |                     |
| +--------+-----------------------+--------+--------+----------+                     |
| Diagram of top-1     |  Curves   |  Confusion matrix  |  Report  |  Code (model.py)  |
+------------------------------------------------------------------------------------+
```
Examples = gallery grouped by field (HSI, image, tabular...), card = title, task, data size, runtime; "Open" asks for a folder (outside DLNet) and offers git init and GitHub (public by default, per the owner), then lands in Studio.
Settings = AI clients and keys, workspace, system check (doctor), updates, theme.


## Projects (added after review)
A Projects section holds the project list, the New project wizard, Git and Sync (commit graph, changes, branches, stash, live diff, conflicts, versions), Worktrees, GitHub (repository, pull requests, issues, releases) and Health (project check and settings). Scope is in [v2.7.4.md](v2.7.4.md); the clickable mock shows each page.

## Studio and Toolbox split (after review)
Studio is VS Code Server in the whole frame with a slim project strip above it. The MATLAB-style panels (function browser and reference, workspace variables, command window, figures with the HSI Viewer, jobs) are on a separate Toolbox page. The first Studio wireframe above, with everything docked together, is superseded.
