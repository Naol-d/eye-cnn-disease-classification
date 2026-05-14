#!/bin/bash -l

#SBATCH --job-name=ops-jupyter
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --mem=30G
#SBATCH --signal=USR2
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/users/k24103029/eye_cnn_model_upd/container/slurms/slurm-%j.out

# get unused socket per https://unix.stackexchange.com/a/132524
readonly IPADDRESS=$(hostname -I | tr ' ' '\n' | grep '10.211.4.')
readonly PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')

SIF_PATH="/scratch/users/k24103029/eye_cnn_model_upd/container/cnn_container.sif"
WORKSPACE_PATH="/scratch/users/k24103029/eye_cnn_model_upd"

cat 1>&2 <<END
1. SSH tunnel from your workstation using the following command:

   Linux and MacOS:
   ssh -NL 8888:${HOSTNAME}:${PORT} ${USER}@hpc.create.kcl.ac.uk

   Windows:
   ssh -m hmac-sha2-512 -NL 8888:${HOSTNAME}:${PORT} ${USER}@hpc.create.kcl.ac.uk

   and point your web browser to http://localhost:8888/lab?token=<add the token from the jupyter output below>

When done using the notebook, terminate the job by
issuing the following command on the login node:

      scancel -f ${SLURM_JOB_ID}

END

singularity exec \
    --nv \
    --env LANG=C.UTF-8 \
    --env LC_ALL=C.UTF-8 \
    --bind ${WORKSPACE_PATH}:/workspace \
    ${SIF_PATH} \
    bash -c "source /opt/conda/bin/activate pytorch_env && \
             cd /workspace && \
             jupyter lab --ip=${IPADDRESS} --port=${PORT} --no-browser"
