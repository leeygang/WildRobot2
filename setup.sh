#!/usr/bin/env bash
# Run from the WR2 checkout on Ubuntu, or select a remote machine from the Mac.
set -euo pipefail
cd "$(dirname "$0")"

fail() { echo "WR2 setup: $*" >&2; exit 1; }
role=auto
check=0
for arg in "$@"; do
    case "$arg" in
        pc|pi|all) [[ $role == auto ]] || fail 'Select a single setup target.'; role=$arg ;;
        --check) check=1 ;;
        -h|--help)
            echo "Usage: bash setup.sh [pc|pi|all] [--check]"
            echo "Mac: select pc, pi or all to run over SSH. Ubuntu: auto-detect the local host."
            echo "Use --check to verify prerequisites without installing anything."
            exit 0 ;;
        *) fail "Unknown option $arg. Run bash setup.sh --help." ;;
    esac
done

if [[ $(uname -s) == Darwin ]]; then
    case "$role" in
        all)
            for host in pc pi; do
                if (( check )); then bash ./setup.sh "$host" --check; else bash ./setup.sh "$host"; fi
            done
            exit 0 ;;
        pc) host=${LINUX_PUBLIC_IP:?Set LINUX_PUBLIC_IP in your terminal}; port=${LINUX_PUBLIC_PORT:-22} ;;
        pi) host=wrdev.local; port=22 ;;
        *) fail 'Use bash setup.sh pc, pi or all from your Mac.' ;;
    esac
    # Send the script as a quoted command so sudo can use the terminal. No Git pull required.
    remote=$(python3 - "$@" <<'PY'
from pathlib import Path
import shlex, sys
script = 'cd "$HOME/projects/WildRobot2" || exit 1\n' + Path("setup.sh").read_text()
print(shlex.join(["bash", "-c", script, "setup.sh", *sys.argv[1:]]))
PY
)
    exec ssh -t -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes \
        -o ConnectTimeout=10 -p "$port" "leeygang@$host" "$remote"
fi

[[ $(uname -s) == Linux && -r /etc/os-release ]] || fail 'Expected Ubuntu Linux.'
. /etc/os-release
[[ $ID == ubuntu ]] || fail "Expected Ubuntu, found $ID."
case $(uname -m) in
    x86_64) machine=pc ;;
    aarch64)
        grep -aq 'Raspberry Pi' /proc/device-tree/model || fail 'Expected a 64-bit Raspberry Pi.'
        machine=pi ;;
    *) fail 'Expected x86_64 Linux PC or aarch64 Raspberry Pi.' ;;
esac
[[ $role == auto || $role == "$machine" ]] || fail "Requested $role on a $machine host."
[[ -f pyproject.toml && -f uv.lock && -d wr2 ]] || fail 'Run from a WildRobot2 checkout.'
[[ $EUID != 0 ]] || fail 'Run as the WR2 login user. The script uses sudo only for system changes.'
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
echo "WR2 $machine setup on $PRETTY_NAME as $(id -un)"
target=aarch64-unknown-linux-gnu
arm=arm-gnu-toolchain-13.3.rel1-x86_64-aarch64-none-linux-gnu
toolchain="$HOME/.local/opt/wr2/$arm"
cross="$toolchain/bin/aarch64-none-linux-gnu"
download=(curl -fsSL --retry 3 --proto '=https' --proto-redir '=https')

install_pc() {
    if ! command -v rustup >/dev/null; then
        "${download[@]}" https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
    fi
    rustup toolchain install stable --profile minimal --target "$target" --no-self-update
    # This compiler ships its own glibc 2.38. Host Ubuntu 26 libraries require 2.43.
    if [[ ! -x $cross-gcc || ! -x $cross-ar || ! -f $toolchain/.wr2-verified ]]; then
        local cache="$HOME/.cache/wr2-rust"
        mkdir -p "$cache" "$HOME/.local/opt/wr2"
        "${download[@]}" "https://developer.arm.com/-/media/Files/downloads/gnu/13.3.rel1/binrel/$arm.tar.xz" \
            -o "$cache/$arm.tar.xz"
        echo "322f0b4482fc0d9fa0bb468134841f08d8c554c54ff5aa29a13a7a24bf7e1eb5  $cache/$arm.tar.xz" | sha256sum -c -
        tar -xJf "$cache/$arm.tar.xz" -C "$HOME/.local/opt/wr2"
        touch "$toolchain/.wr2-verified"
    fi
}

install_pi() {
    local group user rules boot
    user=$(id -un)
    for group in dialout spi gpio; do
        getent group "$group" >/dev/null || sudo groupadd --system "$group"
        if ! id -nG "$user" | tr ' ' '\n' | grep -Fxq "$group"; then
            sudo usermod -aG "$group" "$user"
            echo "Log in again to activate $group membership."
        fi
    done
    rules=/etc/udev/rules.d/99-wr2-io.rules
    if [[ ! -e $rules ]]; then
        sudo tee "$rules" >/dev/null <<'RULES'
SUBSYSTEM=="spidev", KERNEL=="spidev0.0", GROUP="spi", MODE="0660"
KERNEL=="gpiomem", GROUP="gpio", MODE="0660"
KERNEL=="gpiochip0", GROUP="gpio", MODE="0660"
RULES
        sudo udevadm control --reload-rules
        echo 'Reboot the Pi to apply the WR2 device permissions.'
    fi
    boot=/boot/firmware/config.txt
    if [[ ! -e /dev/spidev0.0 ]]; then
        [[ -f $boot ]] || fail "SPI0 missing. Check $boot on this Ubuntu image."
        if ! grep -Eq '^[[:space:]]*dtparam=spi=on([[:space:]]|$)' "$boot"; then
            sudo cp -n "$boot" "$boot.wr2-backup"
            printf '\n[all]\n# WR2 ICM-45686\ndtparam=spi=on\n' | sudo tee -a "$boot" >/dev/null
        fi
        echo 'Reboot the Pi to enable SPI0. No automatic reboot.'
    fi
    sudo systemctl enable --now avahi-daemon
}

extras=(--extra runtime)
if [[ $machine == pc ]]; then
    export RUSTUP_TOOLCHAIN=stable
    extras+=(--extra training --extra sim --extra export --extra dev)
fi
if (( ! check )); then
    packages=(ca-certificates curl git openssh-server python3 build-essential binutils util-linux libgomp1)
    if [[ $machine == pc ]]; then
        packages+=(xz-utils pkg-config libgl1 libegl1 libglfw3)
    else
        packages+=(avahi-daemon udev psmisc)
        echo 'Keep servo power off. Setup never sends robot commands.'
    fi
    missing=()
    for package in "${packages[@]}"; do
        if [[ $(dpkg-query -W -f='${db:Status-Status}' "$package" 2>/dev/null || true) != installed ]]; then
            missing+=("$package")
        fi
    done
    if (( ${#missing[@]} )); then
        sudo apt-get update
        sudo apt-get install -y --no-install-recommends "${missing[@]}"
    fi
    if ! command -v uv >/dev/null; then
        "${download[@]}" https://astral.sh/uv/0.9.4/install.sh | UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
    fi
    if [[ $machine == pc ]]; then install_pc; else install_pi; fi
    uv python install 3.10
    # Keep an existing compatible project environment and unrelated installed packages.
    if [[ ! -x .venv/bin/python ]]; then
        extras+=(--python 3.10)
    fi
    UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --locked --inexact "${extras[@]}"
fi

uv --version
getconf GNU_LIBC_VERSION
[[ -x .venv/bin/python ]] || fail "Missing Python environment. Run bash setup.sh $machine first."
.venv/bin/python -B -c 'import sys,numpy,yaml,serial,imufusion,onnxruntime; print("Python",sys.version.split()[0],"ONNX Runtime",onnxruntime.__version__)'
if [[ $machine == pc ]]; then
    for tool in cc flock readelf sha256sum; do command -v "$tool" || fail "Missing $tool"; done
    version=$(rustc --version | cut -d' ' -f2)
    [[ $(printf '%s\n' 1.91.0 "$version" | sort -V | head -1) == 1.91.0 ]] || fail 'Rust 1.91+ required.'
    cargo --version
    rustup target list --installed | grep -Fx "$target"
    [[ -f $toolchain/.wr2-verified && -x $cross-ar && -x $cross-gcc ]] || fail 'Install the pinned Arm toolchain with bash setup.sh pc.'
    sysroot=$("$cross-gcc" -print-sysroot)
    [[ -n $sysroot && -f $sysroot/lib64/libm.so.6 ]] || fail 'Missing Arm libm in the compiler sysroot.'
    echo "Pi cross compiler: $("$cross-gcc" -dumpmachine)    sysroot: $sysroot"
    .venv/bin/python -B -c 'import jax,brax,mujoco,onnx,torch; print("JAX",jax.__version__,"PyTorch",torch.__version__)'
    if ! nvidia-smi -L; then echo 'GPU training needs a working NVIDIA driver. Rust builds can run on CPU.' >&2; fi
else
    command -v fuser
    systemctl is-active avahi-daemon
    echo "Pi address: $(hostname -s).local (Mac launcher expects wrdev.local)"
    if ! .venv/bin/python -B -m wr2.tools.check_hardware --os-only; then
        echo 'Check device access, log in again or reboot as indicated, then run setup.sh --check.' >&2
        exit 1
    fi
fi
echo "WR2 $machine prerequisites verified."
