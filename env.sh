# Source only in a dedicated gpu3 container shell.
if [[ -z "$BASH_VERSION" || "$EUID" != 0 || "$HOME" != /root || "$(cat /root/repair-a100/identity 2>/dev/null)" != gpu3 ]]; then
    echo "Expected gpu3 container marker and root's Bash" >&2
    return 1
fi
umask 077
for variable in ${!NCCL_@} ${!MSCCL_@} ${!OMPI_@} ${!VERICCL_@} ${!NCCLTESTS_@} ${!PMIX_@}; do
    unset "$variable"
done
unset LD_PRELOAD PYTHONHOME CUDA_LAUNCH_BLOCKING UCX_TLS CUDA_DEVICE_MAX_CONNECTIONS
export BASE=/root/repair-a100 REPAIR_ON_SITE=1
export PY=$BASE/env/bin/python
export CUDA_HOME=/usr/local/cuda-12.4 MPI=/usr/local/mpi
export PATH="$BASE/Repair/transport:$BASE/env/bin:$CUDA_HOME/bin:$MPI/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH="$BASE/Repair:$BASE/VeriCCL" PYTHONNOUSERSITE=1
# The optional native simulator returns exact decimal numerators and denominators.
export PYTHONINTMAXSTRDIGITS=1000000
export LD_LIBRARY_PATH="$BASE/rt/build/lib:$BASE/native/build/lib:$MPI/lib:$CUDA_HOME/lib64:/usr/local/nvidia/lib64"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_plm_rsh_agent="$BASE/Repair/transport/ssh" OMPI_MCA_plm_rsh_no_tree_spawn=1
export OMPI_MCA_orte_tmpdir_base=$BASE/tmp
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=tcp,self,vader OMPI_MCA_osc='^ucx'
export OMPI_MCA_oob_tcp_if_include=bond0 OMPI_MCA_btl_tcp_if_include=bond0
export NCCL_NET=IB CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=$BASE/mpl CUDA_CACHE_PATH=$BASE/cuda-cache
export TMPDIR=$BASE/tmp UV_PYTHON_INSTALL_DIR=$BASE/python UV_CACHE_DIR=$BASE/uv-cache
export UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$BASE"/{xml,logs,runs}
cd "$BASE/Repair" || return 1
