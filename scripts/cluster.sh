# Cluster settings (DEV-10), sourced by submit_array.sh, submit_ablation.sh, gpu_preflight.sh and
# setup_cluster.sh. Every value can be set in the environment first.
# ACCOUNT is required and has no default: export ACCOUNT=<your Slurm account> (e.g. def-<pi>)
# before running any of those scripts. It is the account the jobs are billed to, and it names the
# project folder ~/projects/$ACCOUNT/$USER that holds the fla-core wheel and the archive.
# H100 clusters (fir, nibi, rorqual) are the default; any other GPU (A100, or a MIG slice) needs
# ALLOW_NON_H100=1 and is a deviation to log.
# MIG gres names on Fir: nvidia_h100_80gb_hbm3_1g.10gb, nvidia_h100_80gb_hbm3_2g.20gb,
# nvidia_h100_80gb_hbm3_3g.40gb.
# CPUS_PER_GPU / MEM_PER_GPU: one GPU's share of a node, for submit_array.sh's size warning (empty:
# read from sinfo). Fir node: 48 cores, 1,152,000 MB, 4x H100 -> 12 cores and 288,000 MB = 281G
# (Slurm G = 1024 MB) per GPU. Narval node (DEV-14 rescue): 48 cores, ~510,000 MB, 4x A100-40GB ->
# 12 cores and 124G per GPU (check: sinfo -h -N -o "%c %m %G" | grep -i gpu:a100:). Narval's
# /project is near its file limit, so there the archive and the wheel go to $HOME.
CLUSTER=${CLUSTER:-${CC_CLUSTER:-}}
if [ -z "${ACCOUNT:-}" ]; then
    echo "ACCOUNT is not set: export ACCOUNT=<your Slurm account>, e.g. def-<pi> (no default)" >&2
    return 1
fi
_cpus=; _mem=; _proj=$HOME/projects/$ACCOUNT/$USER
case "$CLUSTER" in
    fir)          _gpu=h100; _cpus=12; _mem=281G ;;
    nibi|rorqual) _gpu=h100 ;;
    narval)       _gpu=a100; _cpus=12; _mem=124G; _proj=$HOME ;;
    *)            _gpu=h100 ;;  # unknown (laptop, DRY_RUN): settings only
esac
GPU=${GPU:-$_gpu}
CPUS_PER_GPU=${CPUS_PER_GPU:-$_cpus}
MEM_PER_GPU=${MEM_PER_GPU:-$_mem}
if [ "$CLUSTER" = narval ]; then _arch=$_proj/kda-archive; else _arch=$_proj/kda; fi
PROJECT_DIR=${PROJECT_DIR:-$_arch}
WHEELS=${WHEELS:-$_proj/wheels}  # fla-core wheel, fetched by setup_cluster.sh
OUT=${OUT:-${SCRATCH:-$PWD/scratch}/kda}
MODULES=${MODULES:-"StdEnv/2023 python/3.11"}

if [ "$GPU" != h100 ]; then
    if [ "${ALLOW_NON_H100:-}" != 1 ]; then
        echo "GPU=$GPU is not a full H100: set ALLOW_NON_H100=1 to use it (and log it as a DEV)" >&2
        return 1
    fi
    echo "DEV: non-H100 hardware ($GPU on ${CLUSTER:-?}); log it in the deviations table" >&2
fi
# substring of torch's device name: h100 -> H100, nvidia_h100_80gb_hbm3_2g.20gb -> H100,
# a100_3g.20gb -> A100
_g=${GPU#nvidia_}
EXPECT_GPU=$(echo "${_g%%_*}" | tr '[:lower:]' '[:upper:]')
export CC_CLUSTER=${CC_CLUSTER:-$CLUSTER}  # recorded in every run JSON
export CLUSTER GPU ACCOUNT PROJECT_DIR WHEELS OUT MODULES EXPECT_GPU CPUS_PER_GPU MEM_PER_GPU
unset _gpu _cpus _mem _g _proj _arch
