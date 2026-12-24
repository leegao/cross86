#!/usr/bin/env bash
set -euo pipefail

# Set up a self-contained local Hangover Wine (aarch64) + proot + qemu-aarch64-static
# runner cached under REPOROOT/predownloaded/, mirroring .github/workflows/aot.yml.
#
# Cached layout under REPOROOT/predownloaded/:
#   hangover-proot-qemu.tar.xz   - portable Hangover Wine aarch64 + proot + qemu-aarch64-static bundle
#   hangover-proot-qemu/         - unpacked runtime bundle (debian-arm64-rootfs, proot-qemu, dxvk)
#   cross86/                     - cached cross86-arm64ec.dll (+ cross86-cache-service.exe)
#   apps/<label>/                - cached test apps from .github/workflows/aot.yml
#   work/                        - ephemeral bind-mounted /tmp for guest runs

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_DIR="${CROSS86_PREDOWNLOADED_DIR:-${REPO_ROOT}/predownloaded}"
BUNDLE_TAR="${CACHE_DIR}/hangover-proot-qemu.tar.xz"
BUNDLE_DIR="${CACHE_DIR}/hangover-proot-qemu"
CROSS86_CACHE_DIR="${CACHE_DIR}/cross86"
APPS_DIR="${CACHE_DIR}/apps"
WORK_DIR="${CACHE_DIR}/work"

HANGOVER_ZIP_URL="${HANGOVER_QEMU_URL:-https://github.com/leegao/hangover-wine-on-qemu-on-proot-on-gvisor/releases/download/v0.1/hangover-proot-qemu-keep32bit-true-nopatch-false.zip}"
SIBLING_TAR="${REPO_ROOT}/../hangover-qemu/pkg/hangover-proot-qemu-keep32bit-true-nopatch-false/hangover-proot-qemu.tar.xz"

FORCE_EXTRACT=0
REPLACE_FEX=0
SKIP_X11=0
CROSS86_DIR=""
CROSS86_TZST=""
FETCH_APPS=()

usage() {
    cat <<'EOF'
Usage: scripts/setup-local-qemu-runner.sh [options]

Prepares REPOROOT/predownloaded/ with:
  - Hangover Wine (aarch64) + proot + qemu-aarch64-static
  - Xvfb + real X11/GL/Vulkan/FreeType/Fontconfig libs (cached in predownloaded/debs/)
  - cross86-arm64ec.dll (and cross86-cache-service.exe if available)
  - Optional sample apps from .github/workflows/aot.yml

Options:
  --cache-dir DIR        Override predownloaded dir (default: REPOROOT/predownloaded)
  --cross86-dir DIR      Directory containing cross86-arm64ec.dll (and optional cache service)
  --cross86-tzst FILE    cross86-*.tzst package archive to install from
  --replace-fex          Also install cross86-arm64ec.dll as libarm64ecfex.dll and wow64cpu.dll
                         (originals are backed up as *.orig), matching aot.yml
  --skip-x11             Skip installing Xvfb + real X11/GL/Vulkan/FreeType libs into the rootfs
  --fetch-app LABEL      Cache an aot.yml app in predownloaded/apps/LABEL/
                         (kittytoy, aio-graphics-test, coremark, cpu-fidelity-suite,
                          minato, zombotron-reboot, or all). Repeatable.
  --force                Re-extract hangover-proot-qemu.tar.xz even if already unpacked
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cache-dir)
            CACHE_DIR="${2:?missing value for --cache-dir}"
            BUNDLE_TAR="${CACHE_DIR}/hangover-proot-qemu.tar.xz"
            BUNDLE_DIR="${CACHE_DIR}/hangover-proot-qemu"
            CROSS86_CACHE_DIR="${CACHE_DIR}/cross86"
            APPS_DIR="${CACHE_DIR}/apps"
            WORK_DIR="${CACHE_DIR}/work"
            shift 2
            ;;
        --cross86-dir)
            CROSS86_DIR="${2:?missing value for --cross86-dir}"
            shift 2
            ;;
        --cross86-tzst)
            CROSS86_TZST="${2:?missing value for --cross86-tzst}"
            shift 2
            ;;
        --replace-fex)
            REPLACE_FEX=1
            shift
            ;;
        --skip-x11)
            SKIP_X11=1
            shift
            ;;
        --fetch-app)
            FETCH_APPS+=("${2:?missing value for --fetch-app}")
            shift 2
            ;;
        --force)
            FORCE_EXTRACT=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

mkdir -p "${CACHE_DIR}" "${CROSS86_CACHE_DIR}" "${APPS_DIR}" "${WORK_DIR}"

fetch_bundle_tar() {
    if [[ -f "${BUNDLE_TAR}" ]]; then
        echo "[setup] Using cached bundle archive: ${BUNDLE_TAR}"
        return 0
    fi
    if [[ -f "${SIBLING_TAR}" ]]; then
        echo "[setup] Copying bundle archive from sibling repo: ${SIBLING_TAR}"
        cp -f "${SIBLING_TAR}" "${BUNDLE_TAR}"
        return 0
    fi
    echo "[setup] Downloading Hangover QEMU bundle from ${HANGOVER_ZIP_URL}"
    local tmp_zip="${CACHE_DIR}/.hangover-bundle.zip.tmp"
    curl -fSL -o "${tmp_zip}" "${HANGOVER_ZIP_URL}"
    unzip -p "${tmp_zip}" "*/hangover-proot-qemu.tar.xz" > "${BUNDLE_TAR}.tmp" || \
        unzip -p "${tmp_zip}" "hangover-proot-qemu.tar.xz" > "${BUNDLE_TAR}.tmp"
    mv -f "${BUNDLE_TAR}.tmp" "${BUNDLE_TAR}"
    rm -f "${tmp_zip}"
}

extract_bundle() {
    local sentinel="${BUNDLE_DIR}/proot-qemu/qemu-aarch64-static"
    if [[ "${FORCE_EXTRACT}" -eq 0 && -x "${sentinel}" && -d "${BUNDLE_DIR}/debian-arm64-rootfs" ]]; then
        echo "[setup] Using already extracted bundle: ${BUNDLE_DIR}"
        return 0
    fi
    echo "[setup] Extracting ${BUNDLE_TAR} -> ${BUNDLE_DIR} ..."
    rm -rf "${BUNDLE_DIR}"
    mkdir -p "${BUNDLE_DIR}"
    tar -xJf "${BUNDLE_TAR}" -C "${BUNDLE_DIR}"
    chmod +x "${BUNDLE_DIR}/proot-qemu/proot" "${BUNDLE_DIR}/proot-qemu/qemu-aarch64-static" 2>/dev/null || true
    mkdir -p "${BUNDLE_DIR}/proot_tmp" "${BUNDLE_DIR}/debian-arm64-rootfs/host-rootfs"
    touch "${BUNDLE_DIR}/debian-arm64-rootfs/etc/ld.so.preload"
    chmod 755 "${BUNDLE_DIR}/debian-arm64-rootfs/host-rootfs" "${BUNDLE_DIR}/debian-arm64-rootfs/etc/ld.so.preload" 2>/dev/null || true
    chmod 1777 "${BUNDLE_DIR}/debian-arm64-rootfs/tmp" 2>/dev/null || true
}

resolve_cross86() {
    if [[ -n "${CROSS86_TZST}" ]]; then
        [[ -f "${CROSS86_TZST}" ]] || { echo "ERROR: tzst not found: ${CROSS86_TZST}" >&2; exit 1; }
        echo "[setup] Extracting cross86 artifacts from ${CROSS86_TZST} -> ${CROSS86_CACHE_DIR}"
        tar --zstd -xf "${CROSS86_TZST}" -C "${CROSS86_CACHE_DIR}"
        return 0
    fi

    if [[ -n "${CROSS86_DIR}" ]]; then
        [[ -f "${CROSS86_DIR}/cross86-arm64ec.dll" ]] || {
            echo "ERROR: cross86-arm64ec.dll not found in ${CROSS86_DIR}" >&2
            exit 1
        }
        cp -fv "${CROSS86_DIR}/cross86-arm64ec.dll" "${CROSS86_CACHE_DIR}/cross86-arm64ec.dll"
        if [[ -f "${CROSS86_DIR}/cross86-cache-service.exe" ]]; then
            cp -fv "${CROSS86_DIR}/cross86-cache-service.exe" "${CROSS86_CACHE_DIR}/cross86-cache-service.exe"
        fi
        return 0
    fi

    # Prefer freshly built target output, falling back to predownloaded cache.
    for cand in \
        "${REPO_ROOT}/target/arm64ec-pc-windows-msvc/release" \
        "${REPO_ROOT}/target/arm64ec-pc-windows-msvc/release-dev" \
        "${REPO_ROOT}/target/arm64ec-pc-windows-msvc/debug" \
        "${CROSS86_CACHE_DIR}"; do
        if [[ -f "${cand}/cross86-arm64ec.dll" ]]; then
            if [[ "${cand}" != "${CROSS86_CACHE_DIR}" ]]; then
                echo "[setup] Caching cross86 artifacts from ${cand} -> ${CROSS86_CACHE_DIR}"
                cp -fv "${cand}/cross86-arm64ec.dll" "${CROSS86_CACHE_DIR}/cross86-arm64ec.dll"
                if [[ -f "${cand}/cross86-cache-service.exe" ]]; then
                    cp -fv "${cand}/cross86-cache-service.exe" "${CROSS86_CACHE_DIR}/cross86-cache-service.exe"
                fi
            else
                echo "[setup] Using cached cross86 artifacts in ${CROSS86_CACHE_DIR}"
            fi
            return 0
        fi
    done

    echo "ERROR: Could not find cross86-arm64ec.dll." >&2
    echo "       Build it first, or pass --cross86-dir / --cross86-tzst." >&2
    exit 1
}

install_cross86_into_rootfs() {
    local win_dir="${BUNDLE_DIR}/debian-arm64-rootfs/usr/lib/wine/aarch64-windows"
    [[ -d "${win_dir}" ]] || {
        echo "ERROR: Wine aarch64-windows dir not found: ${win_dir}" >&2
        exit 1
    }
    echo "[setup] Installing cross86-arm64ec.dll into ${win_dir}"
    cp -fv "${CROSS86_CACHE_DIR}/cross86-arm64ec.dll" "${win_dir}/cross86-arm64ec.dll"
    if [[ -f "${CROSS86_CACHE_DIR}/cross86-cache-service.exe" ]]; then
        cp -fv "${CROSS86_CACHE_DIR}/cross86-cache-service.exe" "${win_dir}/cross86-cache-service.exe"
    fi
    if [[ "${REPLACE_FEX}" -eq 1 ]]; then
        for alias_dll in libarm64ecfex.dll wow64cpu.dll; do
            if [[ -f "${win_dir}/${alias_dll}" && ! -f "${win_dir}/${alias_dll}.orig" ]]; then
                cp -a "${win_dir}/${alias_dll}" "${win_dir}/${alias_dll}.orig"
            fi
            cp -fv "${CROSS86_CACHE_DIR}/cross86-arm64ec.dll" "${win_dir}/${alias_dll}"
        done
    fi

    # Also mirror into the pre-initialized wineprefix system32 (like aot.yml).
    local sys32="${BUNDLE_DIR}/debian-arm64-rootfs/root/.wine/drive_c/windows/system32"
    if [[ -d "${sys32}" ]]; then
        echo "[setup] Installing cross86-arm64ec.dll into ${sys32}"
        cp -fv "${CROSS86_CACHE_DIR}/cross86-arm64ec.dll" "${sys32}/cross86-arm64ec.dll"
        if [[ -f "${CROSS86_CACHE_DIR}/cross86-cache-service.exe" ]]; then
            cp -fv "${CROSS86_CACHE_DIR}/cross86-cache-service.exe" "${sys32}/cross86-cache-service.exe"
        fi
        if [[ "${REPLACE_FEX}" -eq 1 ]]; then
            for alias_dll in libarm64ecfex.dll wow64cpu.dll; do
                if [[ -f "${sys32}/${alias_dll}" && ! -f "${sys32}/${alias_dll}.orig" ]]; then
                    cp -a "${sys32}/${alias_dll}" "${sys32}/${alias_dll}.orig"
                fi
                cp -fv "${CROSS86_CACHE_DIR}/cross86-arm64ec.dll" "${sys32}/${alias_dll}"
            done
        fi
    fi
}

fetch_app() {
    local label="$1"
    local base_url="https://github.com/leegao/hangover-wine-on-qemu-on-proot-on-gvisor/releases/download/kittytoy"
    local exe_name="" exe_url="" data_name="" data_url="" archive=""

    case "${label}" in
        kittytoy)
            exe_name="KittyToy.exe"; exe_url="${base_url}/KittyToy.exe"
            data_name="KittyToy.pck"; data_url="${base_url}/KittyToy.pck"
            ;;
        aio-graphics-test)
            exe_name="AIO-Graphics-Test-64bit.exe"; exe_url="${base_url}/AIO-Graphics-Test-64bit.exe"
            ;;
        coremark)
            exe_name="coremark.exe"; exe_url="${base_url}/coremark.exe"
            ;;
        cpu-fidelity-suite)
            exe_name="cpu_fidelity_suite.exe"; exe_url="${base_url}/cpu_fidelity_suite.exe"
            ;;
        minato)
            exe_name="Minato.exe"; exe_url="${base_url}/minato-win.zip"; archive="zip"
            ;;
        zombotron-reboot)
            exe_name="Zombotron.exe"; exe_url="${base_url}/Zombotron-Reboot-v1.4.9.135-Win64.zip"; archive="zip"
            ;;
        *)
            echo "ERROR: unknown app label '${label}'" >&2
            exit 1
            ;;
    esac

    local dest="${APPS_DIR}/${label}"
    mkdir -p "${dest}"
    if [[ -f "${dest}/${exe_name}" ]]; then
        echo "[setup] App '${label}' already cached at ${dest}/${exe_name}"
        return 0
    fi

    echo "[setup] Fetching app '${label}' into ${dest} ..."
    if [[ "${archive}" == "zip" ]]; then
        curl -fSL -o "${dest}/download.zip" "${exe_url}"
        unzip -o "${dest}/download.zip" -d "${dest}"
        rm -f "${dest}/download.zip"
        rm -rf "${dest}/__MACOSX"
        if [[ ! -f "${dest}/${exe_name}" ]]; then
            local found_exe found_dir
            found_exe="$(find "${dest}" -type f -name "$(basename "${exe_name}")" -print -quit)"
            found_dir="$(dirname "${found_exe}")"
            if [[ -n "${found_exe}" && "${found_dir}" != "${dest}" ]]; then
                cp -a "${found_dir}"/. "${dest}/"
                rm -rf "${found_dir}"
            fi
        fi
        test -f "${dest}/${exe_name}"
    else
        curl -fSL -o "${dest}/${exe_name}" "${exe_url}"
        if [[ -n "${data_name}" ]]; then
            curl -fSL -o "${dest}/${data_name}" "${data_url}"
        fi
    fi
}

fetch_bundle_tar
extract_bundle
if [[ "${SKIP_X11}" -eq 0 ]]; then
    echo "[setup] Ensuring Xvfb and real X11/GL/Vulkan/FreeType libs are installed in rootfs ..."
    python3 "${SCRIPT_DIR}/install-guest-x11-deps.py" \
        --cache-dir "${CACHE_DIR}" \
        --rootfs "${BUNDLE_DIR}/debian-arm64-rootfs"
fi
resolve_cross86
install_cross86_into_rootfs

if [[ ${#FETCH_APPS[@]} -gt 0 ]]; then
    for item in "${FETCH_APPS[@]}"; do
        if [[ "${item}" == "all" ]]; then
            for a in kittytoy aio-graphics-test coremark cpu-fidelity-suite minato zombotron-reboot; do
                fetch_app "${a}"
            done
        else
            fetch_app "${item}"
        fi
    done
fi

echo "[setup] Done. Local QEMU runner ready under: ${CACHE_DIR}"
echo "[setup] Try: scripts/run-local-qemu.sh artifacts/hello_test.exe"
