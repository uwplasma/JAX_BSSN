#!/bin/bash
# Perlmutter batch job: 512^3 inspiral merger on a +/-20 M box for the gravitational-wave probe.
# Solves the initial data on one node's CPU cores, then evolves on all 16.
# Overrides the demo's globals for this run (quasi-circular orbit, dx = 0.078 M so the merged hole
# stays resolved, probes at 12, 16 and 18 M, t = 110 M), writes everything to output_gw/, then plots psi4 with
# gw_strain_probe.py. Submit from demos/inspiral_merger with: sbatch nersc_gw_run.sbatch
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
# demo settings for this run: quasi-circular orbit for the analytic (BOB) comparison, merger near
# t = 55 M plus several ringdown e-folding times at the probes, strain and psi4 sampled every 0.5 M
SETTINGS="import inspiral_merger as b; b.HALF_WIDTH = 20.0; b.FINAL_TIME = 110.0; b.PROBE_FRACTIONS = [0.30, 0.40, 0.45]; b.INFALL_MOMENTUM = 0.0; b.PROBE_INTERVAL = 0.5"

srun -N 1 -n 1 --ntasks-per-node=1 -c 128 --cpu-bind=none --gpus-per-task=1     python -c "$SETTINGS; b.prepare_initial_data(512, 'output_gw')"
srun --gpus-per-task=1 --gpu-bind=none     python -c "$SETTINGS; s, dx, h = b.run_inspiral_merger(512, 'output_gw', 3000); b.ROOT and print(f'Final H L2 = {h[-1, 1]:.4e}, M L2 = {h[-1, 2]:.4e}')"
python -c "import gw_strain_probe; gw_strain_probe.plot_strain('output_gw')"
