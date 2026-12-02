# CR3BP Manifold Explorer

Numerical toolkit to compute periodic orbits and invariant manifold structures in the planar Circular Restricted 
Three-Body Problem (CR3BP).

---
## Table of Contents

- [Current State](#current-state)
- [Method Overview](#method-overview)
- [Project Structure](#project-structure)
- [Verification & Validation](#verification--validation)
- [Visuals](#visuals)
- [Installation & Quick Start](#installation--quick-start)
- [License & Citation](#license--citation)

---

## Current State

The following capabilities are available for any mass parameter $\mu$:

- Compute collinear libration point positions ($L_1, L_2, L_3$).
- Compute planar Lyapunov orbit families for any energy between $L_1$ and $L_3$.
- Compute perturbation vectors from the monodromy matrix along periodic orbits.
- Propagate stable and unstable manifolds with event detection:
  - Maximum propagation time.
  - Impact on primary and secondary.
  - Intersection with target Poincare sections.
  - Realm path detection.
- Dense-output interpolation is used for every event detection, thus matching integrator precision. 
- Manifolds intersecting the same Poincare section are projected into phase space for hetero/homoclinic connection
exploration.
- Reproduce literature phase space projections using configuration files based on *Dynamical Systems, the Three-Body
Problem and Space Mission Design* by W. S. Koon, M. W. Lo, J. E. Marsden, and S. D. Ross available at: 
[http://www.shaneross.com/books/](http://www.shaneross.com/books/).

---

## Method Overview

### 1. Planar Lyapunov Orbits
- Determination of libration points.
- Linearization of CR3BP dynamics at equilibrium points.
- Construction of initial guesses from linearized solutions.
- Differential correction to enforce symmetry conditions at half-period.
- Numerical integration using a fixed-step 4th-order Runge–Kutta (RK4) scheme.
- Automatic storing of Lyapunov seeds in a data directory for rapid downstream manifold computation.

### 2. Invariant Manifold Trajectories
- Extraction of monodromy matrix eigenvectors.
- Computation of stable/unstable and +/- perturbation vectors.
- Adaptive-step propagation using DOP45.
- Event detection using dense-output interpolation. 

---

## Project Structure

```text
Repository
├── config/         # Configuration yaml files
├── src/            # CR3BP core physics and algorithms
├── graphic/        # Matplotlib scripts for data visualization
├── data/           # Stored data from previous runs
└── docs/           # Assets and user guides
```

---

## Verification & Validation

The codebase enforces validation across progressive layers to ensure input type validity, respect model assumptions,
and verify dynamical/numerical accuracy:

1. **Variable Type & Object Mapping:** Confirms configuration inputs match expected variable types and converts 
serialized data into object instances.

2. **Physical & Model Constraints:** Verifies astrodynamics validity such as enforcing $0 < \mu < 1$ 
for the CR3BP mass parameter, valid Jacobi bounds $J_1 \ge Jacobi \ge J_3$, valid libration-to-section geometry, and non-degenerate integration
parameters.

3. **Analytical, Dynamical & Numerical Checks:** To ensure both high-precision numerical propagation and
mathematical consistency in chaotic three-body regimes, the codebase features the following checks:
   - **Jacobi Constant Invariance:** Each manifold strand can compute its Jacobi mean and standard deviation along its
   trajectory. 
   - **Numerical Convergence Analysis:** Each manifold strand can compute its Jacobi mean and standard deviation 
   across its integrator tolerance values from 1e-3 to 1e-14 empirically proving textbook algebraic truncation scaling
   and quantifying the accumulated double-precision round-off floor
   - **Symplectic Properties:** Each periodic orbit can check its monodromy matrix symplecticity to ensure 
   mathematically consistent initial perturbation vectors.
   - **Mirror Symmetry Verification:** Each manifold strand can propagate its time-reversed and space-mirrored trajectory 
   pair ``[t, x, y, vx, vy] `` to ``[-t, x, -y, -vx, vy]`` and compute the symmetry residuals.

---

## Visuals
<div align="center">
  <img src="docs/assets/lyapunov_family.png" alt="Planar Lyapunov Orbits and Manifolds" width="400">
  <p><em>Figure 1: Planar Lyapunov family from L1 and L2 in the Earth-Moon System.</em></p>
</div>

<div align="center">
  <img src="docs/assets/manifolds.png" alt="Planar Lyapunov Orbits and Manifolds" width="600">
  <p><em>Figure 2: Invariant manifold propagation from an L1 Lyapunov orbit showcasing the
4 types of manifold: stable/unstable and +/-.</em></p>
</div>

<div align="center">
  <img src="docs/assets/jacobi_std_vs_tolerance.png" alt="Numerical Convergence Analysis" width="600">
  <p><em>Figure 3: Numerical convergence analysis showing truncation scaling and precision limits of a manifold strand 
from page73.yaml configuration.</em></p>
</div>

<div align="center">
  <img src="docs/assets/page73_projection.png" alt="Poincare Section Phase Space Projection" width="600">
  <p><em>Figure 4: Poincare section phase-space projection from page73.yaml configuration file.</em></p>
</div>

<div align="center">
  <img src="docs/assets/unstable_stable_manifold.png" alt="Manifold propagation" width="600">
  <p><em>Figure 5: Unstable and stable manifold propagation (1st intersection with U2 only) from page76.yaml
configuration file.</em></p>
</div>

<div align="center">
  <img src="docs/assets/page76_projection.png" alt="Phase space projection" width="600">
  <p><em>Figure 6: Phase space projection of stable and unstable manifolds with their 1st intersection with U2 and U3 
from page76.yaml configuration file showcasing the existence of two heteroclinic connections between L1 and L2 
(the intersections between the two right side structures).</em></p>
</div>

## Installation & Quick Start

For deeper configuration details, workflow explanations, and programmatic usage:
- **Configuration Specification:** [docs/configuration_specification.md](./docs/configuration_specification.md): covers configuration file 
structure, and end-to-end workflows.
- **API Tutorial:** [docs/api_tutorial.ipynb](./docs/api_tutorial.ipynb): interactive walkthrough for 
calling models, periodic orbits, and manifold projections components directly from Python.


1. Clone the repository:
   ```bash
   git clone https://github.com/aevrard-dev/cr3bp-manifold-explorer.git
   cd cr3bp-manifold-explorer
   ```
2. Install requirements:
    ```bash
    pip install -r requirements.txt
    ```
3. Run default configuration file [config/page76.yaml](./config/page76.yaml) :

    ```bash
    python main.py
    ```
    or for a specific configuration file:
    ```bash
    python main.py --config path_to_configuration_file
    ```

## License & Citation

This project is distributed under the **MIT License**. See `LICENSE` for more details.

If you use this toolkit in your academic research or projects, please cite it as:
```bibtex
@software{cr3bp_manifold_explorer,
  author = {EVRARD Antonin},
  title = {CR3BP Manifold Explorer},
  year = {2026},
  url = {https://github.com/aevrard-dev/cr3bp-manifold-explorer}
}
```