#!/usr/bin/env bash
# Bring a machine to what the Campus Demo needs: kernel, Intel GPU and NPU drivers, docker,
# python venv, permissions. Only what is missing is installed; nothing present is upgraded.
#
#   setup_host.sh check <user>                 lists what is missing, one word per line (no root)
#   sudo setup_host.sh apply <user> [debs]     installs it; prints REBOOT when a reboot is needed
#
# [debs] is the offline package folder made by build_bundle.sh. Without it apt goes online.
set -euo pipefail
mode=${1:?check|apply} user=${2:-$(id -un)} debs=${3:-}
NPU_VERSION=1.38.0
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# No "| grep -q" here: it exits early and pipefail then reports a match as a failure.
has() { [[ $(dpkg-query -W -f='${Status}' "$1" 2>/dev/null) == *" ok installed" ]]; }  # also "hold ok installed"

pci() {  # pci <class prefix> [device id]: is such an Intel device present?
  local d
  for d in /sys/bus/pci/devices/*; do
    [[ $(cat "$d/vendor") == 0x8086 && $(cat "$d/class") == $1* ]] || continue
    [[ -z ${2:-} || $(cat "$d/device") == "$2" ]] && return 0
  done
  return 1
}

perf_works() {
  local p
  # As monitor.py does: any version's perf will do when the running kernel has none.
  for p in /usr/lib/linux-tools/*/perf /usr/lib/linux-tools-*/perf /usr/bin/perf; do
    [[ -x $p ]] && "$p" --version >/dev/null 2>&1 && return 0
  done
  return 1
}

in_group() { [[ " $(id -nG "$user") " == *" $1 "* ]]; }

missing() {
  . /etc/os-release
  [[ $ID == ubuntu && $VERSION_ID == 24.04 ]] || echo unsupported-os
  # 6.17 is the oldest kernel any of the platforms runs these devices with.
  dpkg --compare-versions "$(uname -r)" ge 6.17 || echo kernel
  python3 -c 'import venv, ensurepip' 2>/dev/null || echo venv
  command -v docker >/dev/null || echo docker
  has libze-intel-gpu1 && has intel-opencl-icd || echo gpu
  command -v xpu-smi >/dev/null || echo xpu-smi
  ! pci 0x1200 || has intel-level-zero-npu || echo npu
  perf_works || echo perf
  in_group docker || echo group-docker
  in_group render || echo group-render
  [[ $(loginctl show-user "$user" -p Linger --value 2>/dev/null) == yes ]] || echo linger
  [[ $(cat /proc/sys/kernel/perf_event_paranoid) -le 0 ]] || echo perf-access
}

if [[ $mode == check ]]; then
  missing
  exit 0
fi
[[ $mode == apply ]] || { echo "unknown mode $mode" >&2; exit 2; }
[[ $(id -u) == 0 ]] || { echo "apply needs root" >&2; exit 2; }

need=" $(missing | tr '\n' ' ') "
want() { [[ $need == *" $1 "* ]]; }
want unsupported-os && { echo "只支持 Ubuntu 24.04" >&2; exit 1; }

packages=()
want kernel && packages+=(linux-generic-hwe-24.04 linux-tools-generic-hwe-24.04 linux-firmware)
want venv && packages+=(python3-venv)
want docker && packages+=(docker.io)
want gpu && packages+=(libze1 libze-intel-gpu1 intel-opencl-icd)
want xpu-smi && packages+=(xpu-smi)
want npu && packages+=(intel-driver-compiler-npu intel-fw-npu intel-level-zero-npu libtbb12)

export DEBIAN_FRONTEND=noninteractive
APT=(apt-get -o DPkg::Lock::Timeout=600)
if [[ -n $debs ]]; then  # only the bundle: a machine need not reach any package server
  offline=$(mktemp -d)
  mkdir -p "$offline/lists/partial" "$offline/cache/archives/partial"
  echo "deb [trusted=yes] file:$(realpath "$debs") ./" > "$offline/sources.list"
  APT+=(-o Dir::Etc::SourceList="$offline/sources.list" -o Dir::Etc::SourceParts=-
        -o Dir::State::Lists="$offline/lists" -o Dir::Cache="$offline/cache" -o APT::Sandbox::User=root)
fi
if ((${#packages[@]})); then
  echo "安装: ${packages[*]}"
  "${APT[@]}" update -qq
  "${APT[@]}" install -y -qq --no-install-recommends "${packages[@]}" >/var/log/campus-setup.log 2>&1 ||
    { tail -15 /var/log/campus-setup.log >&2; exit 1; }
fi

# perf belongs to the running kernel. A kernel the bundle does not cover needs the package server.
if want perf && ! want kernel && ! perf_works; then
  "${APT[@]}" update -qq || true
  "${APT[@]}" install -y -qq "linux-tools-$(uname -r)" linux-tools-common >>/var/log/campus-setup.log 2>&1 ||
    { apt-get update -qq && apt-get install -y -qq "linux-tools-$(uname -r)" >>/var/log/campus-setup.log 2>&1; } ||
    echo "警告: 装不上 perf，内存带宽将没有数据"
fi

printf 'kernel.perf_event_paranoid=0\n' > /etc/sysctl.d/60-campus-perf.conf
sysctl -q -w kernel.perf_event_paranoid=0 || true
# Platform telemetry (clock and bandwidth counters) readable by the render group.
mkdir -p /etc/udev/rules.d
if [[ ! -f /etc/udev/rules.d/70-intel-pmt-render.rules ]]; then
  echo 'ACTION=="add|change", SUBSYSTEM=="intel_pmt", KERNEL=="telem*", RUN+="/bin/chgrp render /sys%p/telem", RUN+="/bin/chmod 0440 /sys%p/telem"' \
    > /etc/udev/rules.d/70-intel-pmt-render.rules
  { udevadm control --reload && udevadm trigger --subsystem-match=intel_pmt; } 2>/dev/null || true
fi

getent group render >/dev/null || groupadd -r render
regroup=
for group in docker render; do
  in_group $group || { usermod -aG $group "$user"; regroup=1; }
done
want docker && systemctl enable --now docker >/dev/null 2>&1 || true
want linger && loginctl enable-linger "$user" || true

if want kernel; then
  echo REBOOT
elif [[ -n $regroup ]]; then  # a running user manager keeps the old groups until it restarts
  systemctl restart "user@$(id -u "$user")" || true
fi
echo done
