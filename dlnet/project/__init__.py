"""Research project template (`dlnet project new`): layout, experiment log, checks, promotion.

`explog`, `manifest`, `runinfo` and DLNet's own `mlflow_log` use only the standard library (plus
PyYAML for configs) and are copied verbatim into every generated project as `src/<pkg>/lib/`, so the
project runs, tests and records its runs on an MLflow server without DLNet installed.
"""

from __future__ import annotations

LIB_MODULES = ("explog", "manifest", "mlflow_log", "runinfo")
