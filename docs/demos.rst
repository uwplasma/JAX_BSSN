Demos
=====

The supported physical examples are gauge wave, linear wave, spherical Cartoon
puncture, and axisymmetric Cartoon collision. Each demo owns its coordinates,
initial data, parameters, and run loop.

Install demo support first:

.. code-block:: bash

   python -m pip install -e ".[demos]"

Gauge wave
----------

The gauge-wave demo evolves the analytic positive-x harmonic gauge wave on a
periodic uniform grid with harmonic slicing and fixed zero shift. It reports
RMS errors against the analytic solution at the final time.

.. code-block:: bash

   python demos/gravitational_waves/gauge_wave.py

The default configuration uses ``grid_size=60``, amplitude ``0.1``, wavelength
``1``, CFL ``1``, and one wavelength of evolution.

Linear wave with FMR
--------------------

The linear-wave demo evolves a plus-polarized wave through a configurable
centered chain of 2:1 refinement patches (three total levels by default). It
uses synchronized RK4 and reports composite diagnostics using the finest
available value at each physical location.

.. code-block:: bash

   python demos/gravitational_waves/linear_wave.py

The default run writes the VisIt multiblock collection
``demos/gravitational_waves/output/linear_wave_fmr.visit``. Open that file in VisIt to
load the root and fine patches together. The collection spatially aligns the
overlapping blocks; it does not remove root cells covered by the fine patch or
encode native AMR nesting.

Each patch is also an independent file-based openPMD series, with per-patch
``.pmd`` helpers for ParaView. ``grid_size`` must be divisible by four so
the centered inclusive patch bounds land on coarse vertices. The demo rejects
a final normalized coarse or fine RMS wave error at or above five percent.

Pass ``mesh=`` to ``run_linear_wave`` to distribute every patch over an
existing field mesh; the default uses one device. Each patch extent must then
fit that mesh, so a deep hierarchy on a small root may need a larger
``grid_size``.


Spherical Cartoon puncture
--------------------------

The Cartoon puncture demo evolves time-symmetric Schwarzschild data
on ``Nr`` positive half-cell radii with four parity ghosts. Each RK stage
reconstructs a temporary Cartesian support grid, so the installed Cartesian
BSSN equations remain the single equation implementation.

.. code-block:: bash

   python demos/spherically_symmetric_cartoon_puncture/cartoon_puncture.py

The production defaults reproduce the comparison configuration:
``Nr=2000``, ``rmax=100M``, CFL ``0.2``, final time ``100M``, and 500 output
intervals. ``run_cartoon_puncture`` accepts smaller values for smoke runs.

Output is written under ``output/`` as ``cartoon_puncture.h5`` and
``constraint_l2.txt``. The openPMD series contains the complete reflected
``2*Nr x 1 x 1`` axis, including all BSSN tensor components and Hamiltonian and
momentum constraints. Constraint norms use only independent positive radii and
exclude the four outer stencil-affected samples.

Axisymmetric Cartoon Bowen–York collision
----------------------------------------

The collision demo initializes two nonspinning punctures on the z axis with
opposite inward momenta. It solves the Hamiltonian constraint directly on the
axisymmetric meridional grid and evolves the resulting x–z half-plane with
``JAX_BSSN.cartoon.axisymmetry.axisymmetric_rk4_step``.

.. code-block:: bash

   python demos/axisymmetric_blackhole_collision/axisymmetric_blackhole_collision.py
   python demos/axisymmetric_blackhole_collision/make_movies.py


The initial solve runs directly on the ``Nrho x 2*Nrho`` cell-centered
meridional grid. Newton–Raphson uses the centered finite-difference
axisymmetric Laplacian, with even reflection at the axis and zero regular
correction on the outer rho and z cells. The singular Brill–Lindquist factor
and Bowen–York curvature are evaluated analytically on the same plane.
Initialization sets ``W=psi**-2``, unit conformal metric, BSSN traceless
curvature ``psi**-6 * A_BY``, lapse ``W``, and zero trace curvature,
connection functions, and shift.

Static Planetary Mass
--------------------------
The static planetary mass demo recovers the Newtonian potential from a static
dust source in spacetime. From chapter 8 of "Solving Einstein's Equations on the Computer,"
the Newtonian potential is related to the lapse by :math:`\Phi = \frac{1}{2}(\alpha^2 - 1)`.
The demo graphs the comparison between the BSSN's lapse and the FFT-solved periodic box
Poisson potential and finds they match up to subtracting a zero mode from both. This demo
uses 1+log slicing and zero shift.

.. code-block:: bash

   python demos/static_planetary_mass/static_planetary_mass.py

The default parameters are set to Earth's physical parameters (if anyone wants to recover g),
``BOX_WIDTH = 10.0 * RADIUS``, ``NUM_POINTS = 160``, ``CFL = 0.4``,
``FINAL_TIME = 2.97e8`` (multiple box light crossing times), ``RADIAL_BINS = 60`` (used to profile
radial potentials in our Cartesian grid).

.. image:: images/static_planetary_mass.png
   :width: 100%

Inspiral Merger
--------------------------
The inspiral merger demo initializes two punctures on the x axis with equal and opposite
tangential momenta. It solves the Hamiltonian constraint on a cell centered full 3D grid
with analogous methods to the axisymmetric demo and then evolves with
``JAX_BSSN.parallel.tiled_rk4_step``. Movie making scripts (2D using Matplotlib, 3D using
Paraview) and a script comparing to the analytic Backwards One-Body (BOB) model is included.
The analytic comparison shows a matched waveform for the Weyl scalar and a ringdown frequency and decay time
within 10-15% of theory. For more, see "Analytical Black-Hole Binary Merger Waveforms" by
Sean T. McWilliams.

.. code-block:: bash

   python demos/inspiral_merger/inspiral_merger.py
   python demos/inspiral_merger/make_inspiral_movies.py
   pvpython demos/inspiral_merger/make_inspiral_movie_3d.py
   python demos/inspiral_merger/bob_fit.py

.. raw:: html

   <video controls loop muted playsinline width="100%" src="_static/inspiral_merger_lapse.mp4"></video>

.. image:: images/inspiral_merger_bob_fit.png
   :width: 100%
