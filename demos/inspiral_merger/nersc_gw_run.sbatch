#!/bin/bash
# Perlmutter batch job: the inspiral merger demo with its default (gravitational-wave) settings,
# 512^3 on a +/-20 M box with psi4 probes at 12, 16 and 18 M to t = 110 M.
# Solves the initial data on one node's CPU cores, then evolves on all 16 GPUs, writes everything
# to output/, then plots psi4 (gw_strain_probe.py) and fits BOB (bob_fit.py).
# Submit from demos/inspiral_merger with: sbatch nersc_gw_run.sbatch
#SBATCH -A m4656_g
#SBATCH -C "gpu&hbm80g"
#SBATCH -q regular
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -t 11:30:00
#SBATCH -J inspiral_gw
#SBATCH -o %x-%j.out

module load python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95  # the 512^3 RK4 step needs ~56 GiB per A100 on 4 nodes
srun -N 1 -n 1 --ntasks-per-node=1 -c 128 --cpu-bind=none --gpus-per-task=1     python -c "import inspiral_merger as b; b.prepare_initial_data(b.NUM_POINTS)"
srun --gpus-per-task=1 --gpu-bind=none     python inspiral_merger.py
python gw_strain_probe.py && python bob_fit.py
