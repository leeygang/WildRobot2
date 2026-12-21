#!/usr/bin/env bash
# Run with bash diagnose_nvidia.sh on Ubuntu. A failed probe is useful evidence.
export LC_ALL=C
PATH="$PATH:/usr/sbin:/sbin"
umask 077
log=$(mktemp "./nvidia-diagnostics-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log") || exit 1
kernel=$(uname -r)
admin=()
if (( EUID != 0 )) && command -v sudo >/dev/null && [[ -t 0 ]]; then
    echo "Optional sudo access lets the script read restricted kernel logs."
    if sudo -v; then
        admin=(sudo -n)
    else
        echo "Continuing with current permissions."
    fi
fi

probe() {
    printf '\n$ %s\n' "$*" >&2
    timeout -k 3s 25s "$@" || printf '[exit %d]\n' "$?" >&2
}

boot_log() {
    printf '\n===== Kernel messages for boot %s =====\n' "$1"
    probe "${admin[@]}" journalctl -k -b "$1" --no-pager --no-hostname -o short-monotonic |
        grep -Ei 'Linux version |NVRM|nvidia|nouveau|secure boot|lockdown:|module verification|key was rejected|invalid module format|RmInitAdapter|Xid \(' |
        grep -Eiv 'Command line:|Kernel command line:' | tail -n 150
}

echo "Collecting NVIDIA diagnostics in $log ..."
{
    printf 'NVIDIA driver diagnostics, UTC %s\n' "$(date -u +%FT%TZ)"
    printf 'Running kernel %s (%s)\n' "$kernel" "$(uname -m)"
    grep '^PRETTY_NAME=' /etc/os-release
    probe ls -1 /boot/vmlinuz-* /lib/modules/
    probe df -h / /boot
    probe mokutil --sb-state
    probe lspci -nnk | grep -Ei -A3 'VGA compatible controller|3D controller|Display controller'

    printf '\n===== Driver state before nvidia-smi =====\n'
    probe lsmod | grep -E '^(nvidia|nouveau|vfio_pci)'
    probe cat /proc/driver/nvidia/version
    probe ls -l /dev/nvidia*
    probe modinfo -k "$kernel" nvidia |
        grep -E '^(filename|version|license|vermagic|signer|sig_key|depends):'
    # Dry run only. Do not insert modules or run modprobe install hooks.
    probe modprobe --dry-run --verbose nvidia
    probe modprobe --showconfig |
        grep -E '^(blacklist|install|alias)[[:space:]]+(nvidia|nouveau)([[:space:]]|[-_]|$)' | head -n 40
    probe nvidia-smi --query-gpu=name,pci.bus_id,driver_version --format=csv
    probe ldconfig -p | grep 'libnvidia-ml\.so'

    printf '\n===== Packages and kernel build =====\n'
    probe dpkg-query -W -f='${db:Status-Abbrev} ${binary:Package} ${Version}\n' |
        grep -E '^[^r].* (linux-(image|headers|modules-nvidia|objects-nvidia)|nvidia-(driver|dkms|kernel|firmware|utils|compute-utils)|libnvidia-compute|cuda-drivers|dkms)([-: ]|$)' |
        sort -V
    probe ls -ld "/lib/modules/$kernel/build" "/usr/src/linux-headers-$kernel"
    probe dkms status
    for build in /var/lib/dkms/nvidia*/*/"$kernel"/*/log/make.log /var/lib/dkms/nvidia*/*/build/make.log; do
        [[ -f "$build" ]] || continue
        probe "${admin[@]}" tail -n 200 "$build" |
            grep -Ei 'error:|fatal:|failed|unsupported|no such file|Error [0-9]' | tail -n 35
    done
    probe ubuntu-drivers devices

    printf '\n===== Recent driver and kernel package changes =====\n'
    for history in /var/log/dpkg.log.1 /var/log/dpkg.log; do
        [[ -f "$history" ]] || continue
        grep -E ' (install|upgrade|remove|purge) (linux-(image|headers|modules)|nvidia-|libnvidia-|cuda-drivers|dkms:)' "$history"
    done | tail -n 60

    boot_log -1
    boot_log 0
    printf '\n===== End of diagnostics =====\n'
} >"$log" 2>&1
printf 'Log saved to %s/%s\n' "$PWD" "${log#./}"
