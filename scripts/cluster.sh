# Cluster settings, sourced by every job and setup script (DEV-10)
# Any value can be set in the env first to override the default
# Set ACCOUNT to your Slurm allocation first
# Jobs run under it, and the fla-core wheel and checkpoint archive go in ~/projects/$ACCOUNT/$USER
# Full H100s are the default, any other GPU needs ALLOW_NON_H100=1 and is logged as a deviation
# CPUS_PER_GPU and MEM_PER_GPU are one GPU's share of a node, used for a job-size warning

CLUSTER=${CLUSTER:-${CC_CLUSTER:-}}
if [ -z "${ACCOUNT:-}" ]; then
    echo "set ACCOUNT first" >&2
    return 1
fi

_cpus=; _mem=; _proj=$HOME/projects/$ACCOUNT/$USER
# defaults for the cluster this runs on, a Fir or Narval node has 48 cores and 4 GPUs (12 cores each)
case "$CLUSTER" in
    fir)          _gpu=h100; _cpus=12; _mem=281G ;;
    nibi|rorqual) _gpu=h100 ;;
    narval)       _gpu=a100; _cpus=12; _mem=124G; _proj=$HOME ;;  # Narval's project space is full
    *)            _gpu=h100 ;;  # anywhere else (laptop, dry run), settings only
esac
GPU=${GPU:-$_gpu}
CPUS_PER_GPU=${CPUS_PER_GPU:-$_cpus}
MEM_PER_GPU=${MEM_PER_GPU:-$_mem}
if [ "$CLUSTER" = narval ]; then _arch=$_proj/kda-archive; else _arch=$_proj/kda; fi
PROJECT_DIR=${PROJECT_DIR:-$_arch}  # where checkpoints are archived
WHEELS=${WHEELS:-$_proj/wheels}  # fla-core wheel, fetched by setup_cluster.sh
OUT=${OUT:-${SCRATCH:-$PWD/scratch}/kda}  # where runs write their results
MODULES=${MODULES:-"StdEnv/2023 python/3.11"}

# only full H100s unless explicitly allowed
if [ "$GPU" != h100 ]; then
    if [ "${ALLOW_NON_H100:-}" != 1 ]; then
        echo "GPU=$GPU is not a full H100: set ALLOW_NON_H100=1 to use it" >&2
        return 1
    fi
    echo "DEV: non-H100 hardware ($GPU on ${CLUSTER:-?})" >&2
fi

# the GPU name each job must see, e.g. h100 or nvidia_h100_80gb_hbm3_2g.20gb -> H100
_g=${GPU#nvidia_}
EXPECT_GPU=$(echo "${_g%%_*}" | tr '[:lower:]' '[:upper:]')
export CC_CLUSTER=${CC_CLUSTER:-$CLUSTER}  # recorded in every run record
export CLUSTER GPU ACCOUNT PROJECT_DIR WHEELS OUT MODULES EXPECT_GPU CPUS_PER_GPU MEM_PER_GPU
unset _gpu _cpus _mem _g _proj _arch
