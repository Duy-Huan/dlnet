#!/bin/bash
# LIFECYCLE <channel> <step>: install / first-run / update / uninstall / reinstall / upgrade-workspace
# of one channel in a FRESH container (no dlnet, no python yet): plain bash, markers like the others.
# PKG_DIR holds the release assets (rpm, deb, tar.gz); the runner mounts it read-only.
ch=$1; life=$2
ok=0; bad=0
chk() { # name, condition-exit-code, detail
  if [ "$2" = 0 ]; then ok=$((ok+1)); echo "OK $1"; else bad=$((bad+1)); echo "BAD $1: $3" | cut -c1-500; fi
}
finish() { echo "LIFECYCLE DONE ok=$ok bad=$bad"; [ "$bad" = 0 ]; exit $?; }
asset() { ls "$PKG_DIR"/$1 2>/dev/null | head -1; }
export DEBIAN_FRONTEND=noninteractive
case $ch in
  rpm)  PKG=$(asset '*.rpm'); do_install() { dnf install -y "$PKG" >/tmp/inst.log 2>&1; }
        do_remove() { dnf remove -y dlnet >/tmp/rm.log 2>&1; }; BIN=dlnet; ROOT=/opt/dlnet ;;
  deb)  PKG=$(asset '*.deb'); do_install() { { apt-get update -qq && apt-get install -y "$PKG"; } >/tmp/inst.log 2>&1; }
        do_remove() { apt-get remove -y dlnet >/tmp/rm.log 2>&1; }; BIN=dlnet; ROOT=/opt/dlnet ;;
  tarball) PKG=$(asset '*.tar.gz'); do_install() { mkdir -p /opt/qa-portable && tar xzf "$PKG" -C /opt/qa-portable >/tmp/inst.log 2>&1 \
          && ln -sf "$(find /opt/qa-portable -maxdepth 3 -name dlnet -type f -perm -u+x | head -1)" /usr/local/bin/dlnet; }
        do_remove() { rm -rf /opt/qa-portable /usr/local/bin/dlnet; }; BIN=dlnet; ROOT=/opt/qa-portable ;;
  *) echo "BAD unknown channel $ch"; bad=1; finish ;;
esac
[ -n "$PKG" ] || { echo "BAD no $ch package in $PKG_DIR"; bad=1; finish; }
want=$(basename "$PKG" | sed -E 's/^[Dd][Ll][Nn]et-([0-9][0-9.]*).*/\1/')
export HOME=/root/qa-home DLNET_WORKSPACE=/root/qa-ws; mkdir -p "$HOME" "$DLNET_WORKSPACE"
mkdata() { { echo "a,b,c,y"; awk 'BEGIN{srand(3); for(i=0;i<200;i++){a=rand();b=rand();c=rand(); print a","b","c","(a+b>1)}}'; } > "$1"; }

do_install; chk "$ch installs" $? "$(tail -5 /tmp/inst.log)"
command -v dlnet >/dev/null; chk "dlnet is on PATH" $? "not found"
v=$(dlnet --version 2>&1); echo "$v" | grep -q "$want"; chk "dlnet --version is $want" $? "$v"

case $life in
  install)
    dlnet info 2>&1 | tee /tmp/info.txt | grep -q "version"; chk "dlnet info" $? "$(cat /tmp/info.txt | head -5)"
    case $ch in rpm) rpm -q dlnet >/dev/null; chk "rpm -q dlnet" $? "";; deb) dpkg -s dlnet >/dev/null 2>&1; chk "dpkg -s dlnet" $? "";; esac
    [ -d "$ROOT" ]; chk "$ROOT exists" $? "" ;;
  first-run)
    dlnet selfcheck >/tmp/sc.log 2>&1; chk "selfcheck" $? "$(tail -5 /tmp/sc.log)"
    mkdata "$DLNET_WORKSPACE/d.csv"
    dlnet design -d "$DLNET_WORKSPACE/d.csv" -t y -b 8s -k 1 -o "$DLNET_WORKSPACE/o" >/tmp/d.log 2>&1; chk "first design" $? "$(tail -5 /tmp/d.log)"
    [ -f "$DLNET_WORKSPACE/o/leaderboard.json" ]; chk "leaderboard.json written" $? ""
    dlnet doctor --json >/tmp/doc.log 2>&1; grep -q Traceback /tmp/doc.log; [ $? != 0 ]; chk "doctor has no traceback" $? "$(tail -3 /tmp/doc.log)" ;;
  update)
    dlnet update --check --json >/tmp/up.log 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 1 ]; chk "update --check reaches the release feed (exit $rc)" $? "$(tail -5 /tmp/up.log)"
    ! grep -q -e CERTIFICATE -e Traceback /tmp/up.log; chk "no TLS error or traceback" $? "$(tail -3 /tmp/up.log)"
    dlnet update >/tmp/plan.log 2>&1; chk "update without --yes prints a plan" $? "$(tail -5 /tmp/plan.log)"
    [ -d "$ROOT" ]; chk "the plan changed nothing" $? ""
    grep -qi -e "$ch" -e "dnf" -e "apt" -e "portable" -e "up to date" /tmp/plan.log; chk "the plan names the channel" $? "$(cat /tmp/plan.log | head -8)" ;;
  uninstall)
    mkdata "$DLNET_WORKSPACE/d.csv"; dlnet mcp register claude >/dev/null 2>&1
    dlnet uninstall --dry-run >/tmp/dry.log 2>&1; chk "uninstall --dry-run" $? "$(tail -5 /tmp/dry.log)"
    [ -f "$HOME/.claude.json" ]; chk "the dry run removed nothing" $? ""
    dlnet uninstall --yes >/tmp/un.log 2>&1; chk "uninstall --yes" $? "$(tail -8 /tmp/un.log)"
    if [ "$ch" = tarball ]; then  # a portable folder is not removed by dlnet: it says which folder to delete
      grep -q "delete the folder" /tmp/un.log; chk "the plan names the folder to delete" $? "$(head -8 /tmp/un.log)"
    else
      hash -r; ! command -v dlnet >/dev/null 2>&1 || [ ! -x "$(command -v dlnet)" ]; chk "dlnet is gone from PATH" $? "$(command -v dlnet)"
      [ ! -d "$ROOT" ]; chk "$ROOT is removed" $? "$(ls $ROOT | head -3)"
    fi
    [ ! -e "$HOME/.dlnet" ]; chk "no ~/.dlnet is left" $? "$(ls -A $HOME/.dlnet 2>/dev/null | head)"
    ! grep -q dlnet "$HOME/.claude.json" 2>/dev/null; chk "the client entry is gone" $? "$(cat $HOME/.claude.json 2>/dev/null | head -c 300)"
    [ -f "$DLNET_WORKSPACE/d.csv" ]; chk "the workspace is kept" $? "" ;;
  reinstall)
    mkdata "$DLNET_WORKSPACE/d.csv"
    dlnet design -d "$DLNET_WORKSPACE/d.csv" -t y -b 6s -k 1 -o "$DLNET_WORKSPACE/o" >/tmp/d.log 2>&1; chk "design before removal" $? "$(tail -3 /tmp/d.log)"
    do_remove; chk "package removal" $? "$(tail -3 /tmp/rm.log)"
    hash -r; [ ! -d "$ROOT" ]; chk "removal leaves no $ROOT" $? "$(ls $ROOT | head -3)"
    do_install; chk "second install" $? "$(tail -3 /tmp/inst.log)"
    v=$(dlnet --version 2>&1); echo "$v" | grep -q "$want"; chk "dlnet --version after reinstall" $? "$v"
    [ -f "$DLNET_WORKSPACE/o/leaderboard.json" ]; chk "the workspace survived" $? ""
    dlnet trials list --workspace "$DLNET_WORKSPACE" --json >/dev/null 2>&1; chk "the workspace opens" $? "" ;;
  upgrade-workspace)
    mkdata "$DLNET_WORKSPACE/d.csv"
    dlnet design -d "$DLNET_WORKSPACE/d.csv" -t y -b 6s -k 1 -o "$DLNET_WORKSPACE/runs/o" >/tmp/d.log 2>&1; chk "design" $? "$(tail -3 /tmp/d.log)"
    pk=$(ls -d "$DLNET_WORKSPACE"/runs/o/top1* | head -1)
    dlnet trials train --workspace "$DLNET_WORKSPACE" --package "$pk" --data "$DLNET_WORKSPACE/d.csv" --target y --epochs 2 --json >/tmp/t.log 2>&1; chk "a trial" $? "$(tail -3 /tmp/t.log)"
    do_remove; do_install; chk "reinstall over the workspace" $? ""
    dlnet trials list --workspace "$DLNET_WORKSPACE" --json 2>&1 | grep -q "tr-"; chk "the trial is still listed" $? ""
    dlnet latex "$DLNET_WORKSPACE/runs/o" >/dev/null 2>&1; chk "the old run still opens (latex)" $? "" ;;
esac
finish
