#!/usr/bin/env bash
# Build portable llama-cli and llama-server binaries and pack them in an archive.
#
# Usage:
#   ./scripts/build-release.sh [--cpu] [-jN] [-- <extra cmake args>]
#
# --cpu : Linux only, build without CUDA (LongHaul needs a GPU, so it does not work in this build)
# -jN   : number of parallel jobs (default: all cores)
#
# macOS (arm64): Metal backend.
# Linux (x86_64): CUDA backend, the CUDA runtime libraries are copied into the archive.
# Windows: use scripts/build-release.ps1.
#
# Output: build-release-<backend>/llama-<commit>-bin-<os>-<backend>-<arch>.tar.gz

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CPU_ONLY=0
JOBS="-j$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --cpu) CPU_ONLY=1 ;;
        -j*)   JOBS="$1" ;;
        --)    shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "error: unknown argument: $1" >&2; exit 1 ;;
    esac
    shift
done

OS="$(uname -s)"
ARCH="$(uname -m)"

CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
    -DGGML_NATIVE=OFF
    -DLLAMA_BUILD_BORINGSSL=ON
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_BUILD_APP=OFF
)

case "${OS}" in
    Darwin)
        if [ "${ARCH}" != "arm64" ]; then
            echo "error: macOS builds need Apple Silicon (arm64), got ${ARCH}" >&2
            exit 1
        fi
        if [ "${CPU_ONLY}" -eq 1 ]; then
            echo "error: --cpu is for Linux only, macOS builds always use Metal" >&2
            exit 1
        fi
        OS_NAME=macos
        BACKEND=metal
        # OpenMP OFF so a Homebrew libomp is not linked in
        CMAKE_ARGS+=(
            -DCMAKE_INSTALL_RPATH=@loader_path
            -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3
            -DGGML_METAL=ON
            -DGGML_METAL_EMBED_LIBRARY=ON
            -DGGML_OPENMP=OFF
        )
        ;;
    Linux)
        if [ "${ARCH}" != "x86_64" ]; then
            echo "error: Linux builds need x86_64, got ${ARCH}" >&2
            exit 1
        fi
        OS_NAME=linux
        # one CPU backend per instruction set, picked at runtime
        CMAKE_ARGS+=(
            '-DCMAKE_INSTALL_RPATH=$ORIGIN'
            -DGGML_BACKEND_DL=ON
            -DGGML_CPU_ALL_VARIANTS=ON
        )
        if [ "${CPU_ONLY}" -eq 1 ]; then
            BACKEND=cpu
            CMAKE_ARGS+=(-DGGML_CUDA=OFF)
        else
            BACKEND=cuda
            NVCC="${CUDACXX:-$(command -v nvcc || true)}"
            if [ -z "${NVCC}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
                NVCC=/usr/local/cuda/bin/nvcc
            fi
            if [ -z "${NVCC}" ]; then
                echo "error: nvcc not found, install the CUDA toolkit or pass --cpu" >&2
                exit 1
            fi
            CMAKE_ARGS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_COMPILER=${NVCC}")
        fi
        ;;
    *)
        echo "error: unsupported OS: ${OS} (on Windows use scripts/build-release.ps1)" >&2
        exit 1
        ;;
esac

if command -v ninja &>/dev/null; then
    CMAKE_ARGS+=(-G Ninja)
fi

COMMIT="$(git -C "${ROOT_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BUILD_DIR="${ROOT_DIR}/build-release-${BACKEND}"
PKG_NAME="llama-${COMMIT}-bin-${OS_NAME}-${BACKEND}-${ARCH}"
PKG_DIR="${BUILD_DIR}/${PKG_NAME}"
ARCHIVE="${BUILD_DIR}/${PKG_NAME}.tar.gz"

echo "target   : ${OS_NAME}-${BACKEND}-${ARCH}"
echo "build dir: ${BUILD_DIR}"
echo "archive  : ${ARCHIVE}"
echo "jobs     : ${JOBS}"
echo

cmake --fresh -S "${ROOT_DIR}" -B "${BUILD_DIR}" "${CMAKE_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

# drop outputs of earlier builds, so only files of this build go in the archive
rm -rf "${BUILD_DIR}/bin"
mkdir -p "${BUILD_DIR}/bin"

cmake --build "${BUILD_DIR}" --config Release --target llama-cli llama-server "${JOBS}"

rm -rf "${PKG_DIR}" "${ARCHIVE}"
mkdir -p "${PKG_DIR}"

cp "${BUILD_DIR}/bin/llama-cli" "${BUILD_DIR}/bin/llama-server" "${PKG_DIR}/"
find "${BUILD_DIR}/bin" -maxdepth 1 \( -name '*.so*' -o -name '*.dylib' \) -exec cp -P {} "${PKG_DIR}/" \;
cp "${ROOT_DIR}/LICENSE" "${PKG_DIR}/"

if [ "${BACKEND}" = "cuda" ]; then
    # the CUDA runtime is not part of the driver, ship it next to libggml-cuda.so
    CUDA_ROOT="$(cd "$(dirname "${NVCC}")/.." && pwd)"
    CUDA_LIBS="$(LD_LIBRARY_PATH="${CUDA_ROOT}/lib64:${CUDA_ROOT}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}" \
        ldd "${PKG_DIR}/libggml-cuda.so" | grep -E '^\s*lib(cudart|cublas|cublasLt)\.so' || true)"
    if [ -z "${CUDA_LIBS}" ] || echo "${CUDA_LIBS}" | grep -q 'not found'; then
        echo "error: CUDA runtime libraries not found:" >&2
        echo "${CUDA_LIBS}" >&2
        exit 1
    fi
    echo "${CUDA_LIBS}" | awk '{print $3}' | while read -r lib; do
        cp -L "${lib}" "${PKG_DIR}/"
    done
fi

echo
echo "checking that the packaged binaries load..."
"${PKG_DIR}/llama-cli" --version
"${PKG_DIR}/llama-server" --version

tar -czf "${ARCHIVE}" -C "${BUILD_DIR}" "${PKG_NAME}"

echo
echo "package: ${ARCHIVE}"
