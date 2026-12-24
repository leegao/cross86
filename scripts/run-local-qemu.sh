#!/usr/bin/env bash
set -euo pipefail

# Run an x86_64 Windows .exe (plus optional side-by-side <exe>.aot.dll / .pck)
# under Hangover Wine (aarch64) + cross86 ARM64EC extension via proot +
# qemu-aarch64-static, using the cached bundle under REPOROOT/predownloaded/.
#
# Mirrors the runtime environment from .github/workflows/aot.yml:
#   - HODLL64=cross86-arm64ec.dll (overrideable)
#   - CROSS86_AOT_STRICT=1 when a companion .aot.dll is present (else 0)
#   - Software rendering defaults (llvmpipe) for headless runs

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_DIR="${CROSS86_PREDOWNLOADED_DIR:-${REPO_ROOT}/predownloaded}"
BUNDLE_DIR="${CACHE_DIR}/hangover-proot-qemu"
APPS_DIR="${CACHE_DIR}/apps"
WORK_DIR="${CACHE_DIR}/work"

APP_LABEL=""
AOT_DLL=""
LOG_FILE=""
TIMEOUT_SEC=""
STRICT_OVERRIDE=""
KEEP_WORK=0
USE_CROSS86_DIR=""
USE_XVFB=1
XVFB_SCREEN="1280x720x24"

usage() {
    cat <<'EOF'
Usage:
  scripts/run-local-qemu.sh [options] <path-to-x86_64.exe> [-- exe-args...]
  scripts/run-local-qemu.sh [options] --app <label> [-- exe-args...]

Options:
  --app LABEL            Run a cached aot.yml app from predownloaded/apps/LABEL/
                         (auto-fetches via setup-local-qemu-runner.sh if missing)
  --aot-dll FILE         Explicit companion .aot.dll to stage as <exe>.aot.dll
  --cross86-dir DIR      Reinstall cross86-arm64ec.dll from DIR before running
  --strict 0|1           Set CROSS86_AOT_STRICT (default: 1 if .aot.dll present, else 0)
  --timeout SEC          Kill execution after SEC seconds
  --log FILE             Tee stdout/stderr to FILE
  --xvfb                 Start guest Xvfb :99 (default when Xvfb is installed in rootfs)
  --headless, --no-xvfb  Run without starting guest Xvfb
  --screen WxHxD         Xvfb virtual screen geometry (default: 1280x720x24)
  --keep-work            Do not wipe predownloaded/work/ after running
  --cache-dir DIR        Override predownloaded dir (default: REPOROOT/predownloaded)
  -h, --help             Show this help message

Environment variables forwarded to Wine/cross86:
  HODLL64 (default: cross86-arm64ec.dll)
  WINEDEBUG (default: -all)
  WINEDLLOVERRIDES, LIBGL_ALWAYS_SOFTWARE, MESA_LOADER_DRIVER_OVERRIDE,
  GALLIUM_DRIVER, VK_ICD_FILENAMES, VK_DRIVER_FILES, DXVK_LOG_LEVEL,
  DXVK_HUD, WINE_D3D_CONFIG, CROSS86_*
EOF
}

app_exe_name() {
    case "$1" in
        kittytoy) echo "KittyToy.exe" ;;
        aio-graphics-test) echo "AIO-Graphics-Test-64bit.exe" ;;
        coremark) echo "coremark.exe" ;;
        cpu-fidelity-suite) echo "cpu_fidelity_suite.exe" ;;
        minato) echo "Minato.exe" ;;
        zombotron-reboot) echo "Zombotron.exe" ;;
        *)
            echo "ERROR: unknown app label '$1'" >&2
            exit 1
            ;;
    esac
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --app)
            APP_LABEL="${2:?missing value for --app}"
            shift 2
            ;;
        --aot-dll)
            AOT_DLL="${2:?missing value for --aot-dll}"
            shift 2
            ;;
        --cross86-dir)
            USE_CROSS86_DIR="${2:?missing value for --cross86-dir}"
            shift 2
            ;;
        --strict)
            STRICT_OVERRIDE="${2:?missing value for --strict}"
            shift 2
            ;;
        --timeout)
            TIMEOUT_SEC="${2:?missing value for --timeout}"
            shift 2
            ;;
        --log)
            LOG_FILE="${2:?missing value for --log}"
            shift 2
            ;;
        --xvfb)
            USE_XVFB=1
            shift
            ;;
        --headless|--no-xvfb)
            USE_XVFB=0
            shift
            ;;
        --screen)
            XVFB_SCREEN="${2:?missing value for --screen}"
            shift 2
            ;;
        --keep-work)
            KEEP_WORK=1
            shift
            ;;
        --cache-dir)
            CACHE_DIR="${2:?missing value for --cache-dir}"
            BUNDLE_DIR="${CACHE_DIR}/hangover-proot-qemu"
            APPS_DIR="${CACHE_DIR}/apps"
            WORK_DIR="${CACHE_DIR}/work"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            POSITIONAL+=("$@")
            break
            ;;
        -*)
            echo "ERROR: unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

ROOTFS="${BUNDLE_DIR}/debian-arm64-rootfs"
PROOT="${BUNDLE_DIR}/proot-qemu/proot"
QEMU="${BUNDLE_DIR}/proot-qemu/qemu-aarch64-static"
PROOT_TMP="${BUNDLE_DIR}/proot_tmp"

if [[ ! -x "${PROOT}" || ! -x "${QEMU}" || ! -d "${ROOTFS}" ]]; then
    echo "[run-local-qemu] Runner not initialized; running setup-local-qemu-runner.sh ..." >&2
    bash "${SCRIPT_DIR}/setup-local-qemu-runner.sh" --cache-dir "${CACHE_DIR}"
fi

if [[ -n "${USE_CROSS86_DIR}" ]]; then
    bash "${SCRIPT_DIR}/setup-local-qemu-runner.sh" --cache-dir "${CACHE_DIR}" --cross86-dir "${USE_CROSS86_DIR}"
fi

if [[ -n "${APP_LABEL}" ]]; then
    EXE_NAME="$(app_exe_name "${APP_LABEL}")"
    APP_PATH="${APPS_DIR}/${APP_LABEL}"
    if [[ ! -f "${APP_PATH}/${EXE_NAME}" ]]; then
        bash "${SCRIPT_DIR}/setup-local-qemu-runner.sh" --cache-dir "${CACHE_DIR}" --fetch-app "${APP_LABEL}"
    fi
    EXE_ARG="${APP_PATH}/${EXE_NAME}"
    EXE_ARGS=("${POSITIONAL[@]}")
else
    if [[ ${#POSITIONAL[@]} -lt 1 ]]; then
        usage >&2
        exit 1
    fi
    EXE_ARG="${POSITIONAL[0]}"
    EXE_ARGS=("${POSITIONAL[@]:1}")
fi

mkdir -p "${PROOT_TMP}" "${ROOTFS}/host-rootfs" "${WORK_DIR}"
touch "${ROOTFS}/etc/ld.so.preload"
chmod 755 "${ROOTFS}/host-rootfs" "${ROOTFS}/etc/ld.so.preload" 2>/dev/null || true
chmod 1777 "${WORK_DIR}" 2>/dev/null || true

HAS_AOT=0
if [[ -n "${APP_LABEL}" ]]; then
    # Stage entire app directory into /tmp/<label> so companion data/DLLs are found.
    STAGE_HOST="${WORK_DIR}/${APP_LABEL}"
    rm -rf "${STAGE_HOST}"
    mkdir -p "${STAGE_HOST}"
    cp -a "${APPS_DIR}/${APP_LABEL}"/. "${STAGE_HOST}/"
    GUEST_EXE="/tmp/${APP_LABEL}/${EXE_NAME}"
    GUEST_WORKDIR="/tmp/${APP_LABEL}"
    if [[ -n "${AOT_DLL}" ]]; then
        cp -f "${AOT_DLL}" "${STAGE_HOST}/${EXE_NAME}.aot.dll"
        HAS_AOT=1
    elif [[ -f "${STAGE_HOST}/${EXE_NAME}.aot.dll" ]]; then
        HAS_AOT=1
    fi
elif [[ -f "${EXE_ARG}" ]]; then
    BASENAME="$(basename "${EXE_ARG}")"
    STAGE_HOST="${WORK_DIR}/run"
    rm -rf "${STAGE_HOST}"
    mkdir -p "${STAGE_HOST}"
    cp -f "${EXE_ARG}" "${STAGE_HOST}/${BASENAME}"
    if [[ -n "${AOT_DLL}" ]]; then
        cp -f "${AOT_DLL}" "${STAGE_HOST}/${BASENAME}.aot.dll"
        HAS_AOT=1
    elif [[ -f "${EXE_ARG}.aot.dll" ]]; then
        cp -f "${EXE_ARG}.aot.dll" "${STAGE_HOST}/${BASENAME}.aot.dll"
        HAS_AOT=1
    fi
    PCK_PATH="${EXE_ARG%.exe}.pck"
    if [[ -f "${PCK_PATH}" ]]; then
        cp -f "${PCK_PATH}" "${STAGE_HOST}/$(basename "${PCK_PATH}")"
    fi
    GUEST_EXE="/tmp/run/${BASENAME}"
    GUEST_WORKDIR="/tmp/run"
else
    echo "ERROR: executable not found: ${EXE_ARG}" >&2
    exit 1
fi

# Clean stale wine socket/server state inside bound /tmp.
rm -rf "${WORK_DIR}/.wine"* 2>/dev/null || true
pkill -9 wineserver 2>/dev/null || true

if [[ -n "${STRICT_OVERRIDE}" ]]; then
    AOT_STRICT="${STRICT_OVERRIDE}"
elif [[ -n "${CROSS86_AOT_STRICT:-}" ]]; then
    AOT_STRICT="${CROSS86_AOT_STRICT}"
elif [[ "${HAS_AOT}" -eq 1 ]]; then
    AOT_STRICT="1"
else
    AOT_STRICT="0"
fi

FORWARD_ENV=(
    HOME=/root
    USER=root
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
    HODLL64="${HODLL64:-cross86-arm64ec.dll}"
    WINEDEBUG="${WINEDEBUG:--all}"
    LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
    MESA_LOADER_DRIVER_OVERRIDE="${MESA_LOADER_DRIVER_OVERRIDE:-llvmpipe}"
    GALLIUM_DRIVER="${GALLIUM_DRIVER:-llvmpipe}"
    CROSS86_AOT_STRICT="${AOT_STRICT}"
)

for var in WINEDLLOVERRIDES VK_ICD_FILENAMES VK_DRIVER_FILES DXVK_LOG_LEVEL DXVK_HUD WINE_D3D_CONFIG; do
    val="${!var:-}"
    if [[ -n "${val}" ]]; then
        FORWARD_ENV+=("${var}=${val}")
    fi
done

# Forward any CROSS86_* env vars (except ones handled explicitly above).
while IFS='=' read -r name val; do
    case "${name}" in
        CROSS86_AOT_STRICT|CROSS86_PREDOWNLOADED_DIR) continue ;;
        CROSS86_*) FORWARD_ENV+=("${name}=${val}") ;;
    esac
done < <(env)

GUEST_CMD=(/usr/bin/wine "${GUEST_EXE}" "${EXE_ARGS[@]}")
if [[ "${USE_XVFB}" -eq 1 && -x "${ROOTFS}/usr/bin/Xvfb" ]]; then
    XVFB_WRAPPER_HOST="${WORK_DIR}/.run_with_xvfb.sh"
    cat > "${XVFB_WRAPPER_HOST}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
DISP=":99"
SCREEN="${CROSS86_XVFB_SCREEN:-1280x720x24}"
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
mkdir -p /tmp/.X11-unix
chmod 1777 /tmp/.X11-unix
Xvfb "${DISP}" -screen 0 "${SCREEN}" -ac +extension GLX +render -noreset >/tmp/xvfb.log 2>&1 &
XVFB_PID=$!
cleanup() {
    /usr/bin/wineserver -k 2>/dev/null || true
    kill "${XVFB_PID}" 2>/dev/null || true
    wait "${XVFB_PID}" 2>/dev/null || true
}
trap cleanup EXIT
for _ in $(seq 1 100); do
    if [[ -S /tmp/.X11-unix/X99 ]]; then
        break
    fi
    if ! kill -0 "${XVFB_PID}" 2>/dev/null; then
        echo "[run-local-qemu] ERROR: Xvfb exited early:" >&2
        cat /tmp/xvfb.log >&2 || true
        exit 1
    fi
    sleep 0.2
done
if [[ ! -S /tmp/.X11-unix/X99 ]]; then
    echo "[run-local-qemu] ERROR: Timed out waiting for Xvfb socket /tmp/.X11-unix/X99" >&2
    cat /tmp/xvfb.log >&2 || true
    exit 1
fi
export DISPLAY="${DISP}"
exec_rc=0
"$@" || exec_rc=$?
exit "${exec_rc}"
EOF
    chmod +x "${XVFB_WRAPPER_HOST}"
    FORWARD_ENV+=("CROSS86_XVFB_SCREEN=${XVFB_SCREEN}")
    GUEST_CMD=(/tmp/.run_with_xvfb.sh /usr/bin/wine "${GUEST_EXE}" "${EXE_ARGS[@]}")
elif [[ "${USE_XVFB}" -eq 1 ]]; then
    echo "[run-local-qemu] WARNING: Xvfb not found in rootfs; run scripts/setup-local-qemu-runner.sh to install it." >&2
fi

CMD=(
    "${PROOT}"
    -r "${ROOTFS}"
    -q "${QEMU}"
    -b /dev -b /proc -b /sys -b "${WORK_DIR}:/tmp"
    -w "${GUEST_WORKDIR}"
    /usr/bin/env -i
    "${FORWARD_ENV[@]}"
    "${GUEST_CMD[@]}"
)

if [[ -n "${TIMEOUT_SEC}" ]]; then
    CMD=(timeout "${TIMEOUT_SEC}" "${CMD[@]}")
fi

ulimit -c 0
set +e
if [[ -n "${LOG_FILE}" ]]; then
    mkdir -p "$(dirname "${LOG_FILE}")"
    PROOT_NO_SECCOMP=1 PROOT_TMP_DIR="${PROOT_TMP}" "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
    RC="${PIPESTATUS[0]}"
else
    PROOT_NO_SECCOMP=1 PROOT_TMP_DIR="${PROOT_TMP}" "${CMD[@]}"
    RC=$?
fi
set -e

pkill -9 wineserver 2>/dev/null || true
chmod 755 "${ROOTFS}/host-rootfs" "${ROOTFS}/etc/ld.so.preload" 2>/dev/null || true
if [[ "${KEEP_WORK}" -eq 0 ]]; then
    rm -rf "${WORK_DIR}/run" "${WORK_DIR}/.wine"* 2>/dev/null || true
fi
exit "${RC}"
