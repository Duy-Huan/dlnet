cd /home/win/orca/workspaces/dlnet/refactor-tooling
rm -f .coverage .coverage.*
podman run --rm -v .:/src:Z -w /src dlnet-dev sh -c "coverage run -m pytest -q -p no:cacheprovider 2>&1 | tail -n 6; coverage combine >/dev/null; coverage report 2>&1 | tail -40; echo REPORT_EXIT \$?"
echo DONE
