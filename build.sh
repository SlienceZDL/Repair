#!/bin/bash
set -euo pipefail
source /root/repair-a100/Repair/env.sh
cd "$BASE/VeriCCL"
[[ $(git rev-parse HEAD) == 48a4168b25de1711ea60f63df57c7bccf9d23305 ]]
git diff --exit-code HEAD -- >/dev/null
"$CUDA_HOME/bin/nvcc" --version | grep 'release 12.4'
"$MPI/bin/mpirun" --version | grep '4.1.5'
[[ $(uname -m) == x86_64 ]]
for tool in /usr/bin/{ssh,scp} gcc g++ make tar patch sha256sum; do command -v "$tool"; done
# No modifications to system Python, Conda, system libraries or drivers.
if [[ ! -x $BASE/uvtool/bin/uv ]]; then
    /usr/bin/python3 -m pip install --disable-pip-version-check --no-cache-dir --target "$BASE/uvtool" uv==0.11.11
fi
UV=$BASE/uvtool/bin/uv
if [[ ! -x "$PY" ]]; then
    "$UV" python install 3.12 --no-bin
    "$UV" venv --managed-python --python 3.12 "$BASE/env"
fi
"$UV" pip install --python "$PY" -r requirements-lock/python312.txt matplotlib==3.11.2
"$UV" pip check --python "$PY"
"$PY" -c 'import dd.cudd, gmpy2, pyscipopt, vericcl, matplotlib, z3; print(vericcl.__file__)'
if [[ ${BUILD_CPU:-0} == 1 && ! -f vericcl/native/libvericcl_core.so ]]; then
    CXX=/usr/bin/g++-11 "$PY" tools/build_native.py
fi
if [[ ${BUILD_CPU:-0} == 1 ]]; then
    VERICCL_CORE=require "$PY" -c 'from vericcl.native import library; print(library())'
fi
if [[ ! -d $BASE/rt ]]; then
    TRACE=1 "$PY" runtime/build_runtime.py --output-dir "$BASE/rt" --cuda-home "$CUDA_HOME" \
        --arch 80 --jobs 8 --timeout-s 7200
fi
# TRACE=1 compiles log support. Only the validation job enables per-call logging.
"$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["compiled"] and d["evidence_complete"] else 1)' "$BASE/rt/result.json"
grep -aq 'Bytes -> Algo' "$BASE/rt/build/lib/libnccl.so"
for part in probes native; do
    dest=$BASE/$part
    if [[ $part == probes ]]; then dest=$BASE/probe; fi
    if [[ ! -d $dest ]]; then
        "$PY" "runtime/build_$part.py" --output-dir "$dest" --cuda-home "$CUDA_HOME" \
            --arch 80 --mpi-bin "$MPI/bin" --msccl-build "$BASE/rt/build" --timeout-s 1800
    fi
    "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["compiled"] else 1)' "$dest/result.json"
done
mkdir -p "$BASE/bin"
tests=/mnt/agtest/nccl-tests
if [[ ${PERF_SOURCE:-build} == build ]]; then
    commit=$(git -C "$tests" rev-parse --verify 'b4300cc7^{commit}')
    [[ "$commit" == b4300cc7* ]]
    if [[ ! -d "$BASE/tests-src" ]]; then
        mkdir "$BASE/tests-src"
        git -C "$tests" archive "$commit" | tar -xf - -C "$BASE/tests-src"
    fi
    make -C "$BASE/tests-src" -j8 MPI=1 MPI_HOME="$MPI" CUDA_HOME="$CUDA_HOME" \
        NCCL_HOME="$BASE/rt/build" NVCC_GENCODE="-gencode=arch=compute_80,code=sm_80" \
        BIN_FILES_LIST="all_gather all_reduce"
    tests=$BASE/tests-src
elif [[ "$PERF_SOURCE" != existing ]]; then
    echo 'PERF_SOURCE must be build or existing' >&2
    exit 1
fi
printf '%s\n' "${PERF_SOURCE:-build}" > "$BASE/perf-origin"
for exe in all_gather_perf all_reduce_perf; do
    src=$tests/build/$exe
    if [[ ! -e "$BASE/bin/$exe" ]]; then install -m 700 "$src" "$BASE/bin/$exe"; fi
    cmp "$src" "$BASE/bin/$exe"
    ldd "$BASE/bin/$exe"
done
cd "$BASE/Repair"
"$PY" -m unittest discover -s tests -v
"$PY" -m repair.check
"$PY" -m repair.site manifest
echo 'Build and local checks completed.'
