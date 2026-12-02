"""
lyapunov.py

Purpose
-------
Generation and continuation of planar Lyapunov orbit families in the PCR3BP.

This module provides:
    - Initial condition estimation near libration points
    - Differential correction stabilization
    - Orbit family continuation
    - Seed export for downstream analysis

Implemented Methods
-------------------
- Single shooting differential correction
- Numerical continuation
- RK4 propagation
- State transition matrix initialization

Assumptions
-----------
- Planar Circular Restricted Three-Body Problem (PCR3BP)
- Non-dimensional canonical units
- Fixed integration timestep
- Symmetric periodic orbit constraints

Dependencies
------------
- physics.py
- propagator.py
- differential_correction.py
- numerical.py

"""
import src.differential_correction as dif
import numpy as np
import src.configuration as cfg
from src.propagator import Propagator, PropagationRequest, FullOrbit, PlaneCrossing
from src.continuation import continuation_step
from src.data import LibrationPoint, OrbitType, Integrator
from src.cr3bp_model import CR3BPModel
from src.numerical import NumericalSettings
from src.periodic_orbit import PeriodicOrbit
import os
from pathlib import Path


class Lyapunov:
    def __init__(self, system: CR3BPModel,
                 integrator: Integrator,
                 numerical: NumericalSettings,
                 libration_point: LibrationPoint,
                 max_iter=100,
                 ):
        self.system = system
        self.numerical = numerical
        self.integrator = integrator
        self.family = OrbitType.LYAPUNOV

        self.lyapunov_precision = self.numerical.periodic_orbit_precision
        l1, l2, l3 = self.system.compute_libration_points(self.numerical.libration_precision)
        self.libration_point = libration_point
        mapping = {
            LibrationPoint.L1: l1[0],
            LibrationPoint.L2: l2[0],
            LibrationPoint.L3: l3[0],
        }
        self.l_i = mapping[self.libration_point]

        self.max_iter = max_iter
        self.dt = self.numerical.time_step
        trajectory_file = f'{self.integrator.value}'.upper() + f'_{self.dt}.dat'
        system_folder_name = f'mu_{self.system.mu:.15g}'
        system_folder_path = (cfg.DATA_FOLDER / system_folder_name).resolve()

        l1_folder = (system_folder_path / 'L1').resolve()
        l2_folder = (system_folder_path / 'L2').resolve()

        system_folder_path.mkdir(parents=True, exist_ok=True)
        l1_folder.mkdir(parents=True, exist_ok=True)
        l2_folder.mkdir(parents=True, exist_ok=True)

        print(f'\n{self.family.value.title()} Check')
        if libration_point is LibrationPoint.L1:
            self.trajectory_file = (l1_folder / trajectory_file).resolve()
        elif libration_point is LibrationPoint.L2:
            self.trajectory_file = (l2_folder / trajectory_file).resolve()
        else:
            raise RuntimeError(f'Wrong libration point, only L1 and L2 are allowed, {libration_point}')

    def initial_condition(self, c):
        return self.system.initial_condition(c, self.l_i)

    def initialize_seeds(self):
        stm = np.eye(4).flatten()
        init_1 = self.system.initial_condition(c=-0.001, libration_point=self.l_i)
        init_1 = self.stabilize(init_1, self.lyapunov_precision)
        init_1 = np.concatenate((init_1, stm))
        init_2 = self.system.initial_condition(c=-0.002, libration_point=self.l_i)
        init_2 = self.stabilize(init_2, self.lyapunov_precision)
        init_2 = np.concatenate((init_2, stm))

        return [init_1, init_2]

    def stabilize(self, initial_condition, tol, full_list=False):
        state = initial_condition.copy()
        dx = np.zeros(4)
        init_conditions = []
        if full_list:
            request = PropagationRequest(
                system=self.system,
                integrator=self.integrator,
                numerical=self.numerical,
                state=state + np.zeros(20),
                conditions=[PlaneCrossing(system=self.system)]
            )
            propagator = Propagator(request=request)
            time, traj = propagator.propagate()
            init_conditions = [traj]
        for iteration in range(self.max_iter):
            dx, r = dif.update_dx(
                system=self.system,
                integrator=self.integrator,
                numerical=self.numerical,
                x=state,
                dx=dx,
            )
            if full_list:
                # state[:4] += dx
                state_buff = np.zeros(20)
                state_buff[:4] += state[:4] + dx
                request = PropagationRequest(
                    system=self.system,
                    integrator=self.integrator,
                    numerical=self.numerical,
                    state=state_buff,
                    conditions=[PlaneCrossing(system=self.system)]
                )
                propagator = Propagator(request=request)
                time, traj = propagator.propagate()
                init_conditions.append(traj)
            if np.linalg.norm(r) < tol:
                print(f"Converged in {iteration + 1} iterations state: {state[:4] + dx}")
                break
        result = state[:4] + dx
        return init_conditions if full_list else result

    def initialize_family(self) -> list[PeriodicOrbit]:
        orbit_family = []
        print(f'Initializing {self.family.value.title()} family')
        # INITIALIZE SEED 1
        init = self.system.initial_condition(c=0.001, libration_point=self.l_i)
        init, it_1 = dif.differential_correction(system=self.system,
                                                 integrator=self.integrator,
                                                 numerical=self.numerical,
                                                 x=init,
                                                 )
        request = PropagationRequest(
            system=self.system,
            integrator=self.integrator,
            numerical=self.numerical,
            state=init,
            conditions=[FullOrbit(system=self.system)]
        )
        propagator = Propagator(request=request)
        time, traj = propagator.propagate()
        orbit_1 = PeriodicOrbit(
            system=self.system,
            integrator=self.integrator,
            numerical=self.numerical,
            libration_point=self.libration_point,
            family=self.family,
            trajectory=traj,
            time=time,
        )
        orbit_family.append(orbit_1)
        print(f'Converged in {it_1:3} iterations, state:{" ".join(f"{x:25.15e}" for x in orbit_1.trajectory[0][:4])}'
              f'{orbit_1.jacobi_mean:25.15e}')

        # INITIALIZE SEED 2
        init = self.system.initial_condition(c=0.002, libration_point=self.l_i)
        init, it_2 = dif.differential_correction(system=self.system,
                                                 integrator=self.integrator,
                                                 numerical=self.numerical,
                                                 x=init,
                                                 )
        request = PropagationRequest(
            system=self.system,
            integrator=self.integrator,
            numerical=self.numerical,
            state=init,
            conditions=[FullOrbit(system=self.system)]
        )
        propagator = Propagator(request=request)
        time, traj = propagator.propagate()
        orbit_2 = PeriodicOrbit(
            system=self.system,
            integrator=self.integrator,
            numerical=self.numerical,
            libration_point=self.libration_point,
            family=self.family,
            trajectory=traj,
            time=time,
        )
        orbit_family.append(orbit_2)
        print(f'Converged in {it_2:3} iterations, state:{" ".join(f"{x:25.15e}" for x in orbit_2.trajectory[0][:4])}'
              f'{orbit_2.jacobi_mean:25.15e}')
        return orbit_family

    def generate_family(self, jacobi_limit, orbit_number=100, scale=1e-2) -> list[PeriodicOrbit]:
        orbit_family = self.initialize_family()
        # CONTINUATE FAMILY
        while True:
            init, iteration = continuation_step(
                self.system,
                periodic_orbits=orbit_family[-2:],
                integrator=self.integrator,
                numerical=self.numerical,
                scale=scale,
                tolerance=self.lyapunov_precision)
            if iteration >= 100 or len(orbit_family) >= orbit_number:
                break
            request = PropagationRequest(
                system=self.system,
                integrator=self.integrator,
                numerical=self.numerical,
                state=init,
                conditions=[FullOrbit(system=self.system)]
            )
            propagator = Propagator(request=request)
            time, traj = propagator.propagate()

            lyapunov_orbit = PeriodicOrbit(system=self.system,
                                           integrator=self.integrator,
                                           numerical=self.numerical,
                                           libration_point=self.libration_point,
                                           family=OrbitType.LYAPUNOV,
                                           trajectory=traj,
                                           time=time)

            print(
                f'Converged in {iteration:3} iterations, state:'
                f'{" ".join(f"{x:25.15e}" for x in lyapunov_orbit.trajectory[0][:4])}'
                f'{lyapunov_orbit.jacobi_mean:25.15e}')
            orbit_family.append(lyapunov_orbit)

            if lyapunov_orbit.jacobi_mean < jacobi_limit:
                break
        self._save_trajectory_data(orbit_family=orbit_family)
        return orbit_family

    def find_jacobi(self, jacobi_target, tolerance=1e-3):

        data = self._load_trajectory_data()

        if data is None:
            print(f'No data found, generating family, target jacobi: {jacobi_target}')
            self.generate_family(jacobi_limit=jacobi_target, orbit_number=100, scale=1e-2)
            data = self._load_trajectory_data()

        exact_seed = self._fetch_exact_seed(data=data, jacobi_target=jacobi_target, tolerance=tolerance)
        if exact_seed is not None:
            return exact_seed

        continuation_seeds = self._select_last_two_seeds(data=data,
                                                         jacobi_target=jacobi_target,
                                                         tolerance=tolerance)

        target_orbit = self._run_continuation_to_target(orbit_family=continuation_seeds,
                                                        jacobi_target=jacobi_target,
                                                        tolerance=tolerance)
        print(f'{" ".join(f"{x:25.15e}" for x in target_orbit.trajectory[0][:4])}')

        return target_orbit

    def _fetch_exact_seed(self, data: np.ndarray, jacobi_target: float, tolerance: float):
        if data is None:
            print(f'No data found')
            return None

        for row in data:
            jacobi = row[5]
            if np.abs(jacobi - jacobi_target) < tolerance:
                print(f'Found seed within tolerance: {jacobi} ∈ {jacobi_target} ± {tolerance}')
                return self._build_periodic_orbit(row[:4])
        print(f'No exact seed found for jacobi: {jacobi_target} ± {tolerance}')
        return None

    def _select_last_two_seeds(self, data: np.ndarray, jacobi_target: float, tolerance: float = 1e-3) \
            -> list[PeriodicOrbit] | None:

        if jacobi_target < data[-1][5] - tolerance:
            print(f'Jacobi out of range, generating family first')
            self.generate_family(jacobi_limit=jacobi_target, orbit_number=100, scale=1e-2)
            data = self._load_trajectory_data()

        for i in range(2, len(data)):
            jacobi = data[i][5]
            if jacobi < jacobi_target - tolerance:
                return [self._build_periodic_orbit(data[i - 2]), self._build_periodic_orbit(data[i - 1])]
        return None

    def _run_continuation_to_target(self, orbit_family: list[PeriodicOrbit], jacobi_target: float,
                                    tolerance: float = 1e-3) -> PeriodicOrbit:
        """Helper: Executes the adaptive continuation loop until the target Jacobi constant is hit."""
        scale = 1e-2

        # Initial seeds
        orbit_a = orbit_family[-2]
        orbit_b = orbit_family[-1]

        while True:

            # Continuation step
            init, iter_step = continuation_step(
                system=self.system,
                integrator=self.integrator,
                numerical=self.numerical,
                periodic_orbits=[orbit_a, orbit_b],
                scale=scale
            )
            if iter_step >= 100:
                break

            # Store every successfully computed periodic orbit
            periodic_orbit = self._build_periodic_orbit(init[:4])
            orbit_family.append(periodic_orbit)

            print(f'Jacobi tried: {periodic_orbit.jacobi_mean:.15f} | Target: {jacobi_target:.15f}')

            if np.abs(periodic_orbit.jacobi_mean - jacobi_target) < tolerance:
                print(f'Jacobi found: {periodic_orbit.jacobi_mean} ∈ {jacobi_target} ± {tolerance}')
                self._save_trajectory_data(orbit_family=orbit_family)
                return periodic_orbit

            if periodic_orbit.jacobi_mean < jacobi_target < orbit_b.jacobi_mean:
                print(f'Scaling down step size to {scale}')
                scale /= 2
            elif periodic_orbit.jacobi_mean > jacobi_target:
                orbit_a = orbit_b
                orbit_b = periodic_orbit

        raise RuntimeError("Warning: differential correction / continuation did not converge within max iterations.")

    def _load_trajectory_data(self) -> np.ndarray | None:
        """Helper: Loads and parses the trajectory text file if it exists."""
        if not self.trajectory_file.exists():
            return None

        repo_root = Path(__file__).resolve().parent.parent
        resolved = Path(repo_root.resolve()).resolve()
        relative_path = self.trajectory_file.relative_to(resolved.parent)

        print(f'{self.family.value.title()} family file for {self.libration_point.value.title()} at '
              f'dt={self.numerical.time_step} found at: {relative_path}')
        with open(self.trajectory_file, 'r') as f:
            data = [line.split() for line in f]
        return np.array(data, dtype=float) if data else None

    def _save_trajectory_data(self, orbit_family: list[PeriodicOrbit]):
        """Appends new orbits, skips duplicates, and sorts by jacobi_mean (descending)."""

        all_entries = []

        # Read existing entries
        if os.path.exists(self.trajectory_file):
            with open(self.trajectory_file, "r") as f:
                for line in f:
                    values = [float(x) for x in line.split()]
                    all_entries.append(values)

        # Add new orbits, skipping duplicates
        for orbit in orbit_family:
            seed = orbit.trajectory[0][:4]
            period = orbit.time[-1]
            jacobi_mean = orbit.jacobi_mean
            jacobi_std = orbit.jacobi_std

            new_entry = np.array([
                *seed,
                period,
                jacobi_mean,
                jacobi_std,
            ])

            # Check whether the entry already exists
            if any(np.allclose(new_entry, entry, rtol=1e-15, atol=1e-15)
                   for entry in all_entries):
                continue

            all_entries.append(new_entry.tolist())

        # Sort by jacobi_mean (column index 5), decreasing
        all_entries.sort(key=lambda data: data[5], reverse=True)

        # Rewrite the file
        with open(self.trajectory_file, "w") as f:
            for entry in all_entries:
                f.write(
                    f'{" ".join(f"{x:25.15e}" for x in entry)}\n'
                )

    def _build_periodic_orbit(self, initial_state: np.ndarray) -> PeriodicOrbit:
        """Helper: Propagates a seed state and wraps it into a PeriodicOrbit object."""
        init = np.concatenate((initial_state[:4], np.eye(4).flatten()))
        request = PropagationRequest(
            system=self.system,
            integrator=self.integrator,
            numerical=self.numerical,
            state=init,
            conditions=[FullOrbit(system=self.system)]
        )
        propagator = Propagator(request=request)
        time_vector, state_vector = propagator.propagate()
        return PeriodicOrbit(
            system=self.system,
            integrator=self.integrator,
            numerical=self.numerical,
            libration_point=self.libration_point,
            family=self.family,
            trajectory=state_vector,
            time=time_vector
        )

    def _resolve_family_from_cache(self) -> list[PeriodicOrbit] | None:
        """Helper: Validates bounds, checks exact tolerances, or extracts buffer seeds from cache."""
        data = self._load_trajectory_data()
        if data is None:
            return None
        family = []
        for i, row in enumerate(data):
            print(f'Rebuilding {self.family.value.title()} seed number {i}')
            periodic_orbit = self._build_periodic_orbit(initial_state=row[:4])
            family.append(periodic_orbit)
        return family

    # def find_jacobi_temp(self, jacobi_target, tolerance=1e-3):
    #
    #     # FETCHS THE CLOSEST LOWER SEED
    #     if self.trajectory_file.exists():
    #         seeds = []
    #         print('file found: ', self.trajectory_file)
    #         with open(self.trajectory_file, 'r') as f:
    #             data = []
    #             for line in f:
    #                 data.append(line.split())
    #             data = np.array(data, dtype=float)
    #         print(np.abs(jacobi_target - data[-1][5]), tolerance)
    #         if jacobi_target > data[0][5] + tolerance:
    #             raise RuntimeError(f'Target jacobi: {jacobi_target} cannot be greater than L1 jacobi')
    #         if jacobi_target < data[-1][5] - tolerance:
    #             print(f'Jacobi value out of range, generating family first')
    #             self.generate_seeds(jacobi_limit=jacobi_target,
    #                                 orbit_number=100
    #                                 )
    #             return self.find_jacobi_temp(jacobi_target=jacobi_target, tolerance=tolerance)
    #         else:
    #
    #             for i in range(len(data)):
    #                 if jacobi_target > data[i][5]:
    #                     seeds_buff = data[i - 2:i]
    #                     break
    #                 elif np.abs(jacobi_target - data[i][5]) <= tolerance:
    #                     init = np.concatenate((data[i][:4], np.eye(4).flatten()))
    #                     request = PropagationRequest(
    #                         system=self.system,
    #                         integrator=self.integrator,
    #                         numerical=self.numerical,
    #                         state=init,
    #                         conditions=[FullOrbit(system=self.system)]
    #                     )
    #
    #                     propagator = Propagator(request=request)
    #                     print(f'Found jacobi within tolerance: {data[i]}')
    #                     time_vector, state_vector = propagator.propagate()
    #                     periodic_orbit = PeriodicOrbit(
    #                         system=self.system,
    #                         integrator=self.integrator,
    #                         numerical=self.numerical,
    #                         libration_point=self.libration_point,
    #                         family=self.family,
    #                         trajectory=state_vector,
    #                         time=time_vector
    #                     )
    #                     return periodic_orbit
    #
    #             for seed in seeds_buff:
    #                 init = np.concatenate((seed[:4], np.eye(4).flatten()))
    #                 request = PropagationRequest(
    #                     system=self.system,
    #                     integrator=self.integrator,
    #                     numerical=self.numerical,
    #                     state=init,
    #                     conditions=[FullOrbit(system=self.system)]
    #                 )
    #                 propagator = Propagator(request=request)
    #                 time_vector, state_vector = propagator.propagate()
    #                 periodic_orbit = PeriodicOrbit(
    #                     system=self.system,
    #                     integrator=self.integrator,
    #                     numerical=self.numerical,
    #                     libration_point=self.libration_point,
    #                     family=self.family,
    #                     trajectory=state_vector,
    #                     time=time_vector
    #                 )
    #
    #                 seeds.append(periodic_orbit)
    #         orbit_family = seeds
    #     else:
    #
    #         orbit_family = self.initialize_family()
    #
    #     scale = 1e-2
    #
    #     while True:
    #         jacobi_1 = orbit_family[-2].jacobi_mean
    #         jacobi_2 = orbit_family[-1].jacobi_mean
    #
    #         # print(exists_data, exists_family)
    #         if np.abs(jacobi_1 - jacobi_target) < tolerance:
    #             print('Jacobi found -2: ', orbit_family[-2].jacobi_mean)
    #             # append here
    #             # Load existing data
    #             # print(len(orbit_family), orbit_family)
    #
    #             return orbit_family[-2]
    #         elif np.abs(jacobi_2 - jacobi_target) < tolerance:
    #             print('Jacobi found -1: ', orbit_family[-1].jacobi_mean)
    #
    #             # Save back to file
    #             with open(self.trajectory_file, "w") as f:
    #                 for orbit in orbit_family:
    #                     seed = orbit.trajectory[0][:4]
    #                     period = orbit.time[-1]
    #                     jacobi_mean = orbit.jacobi_mean
    #                     jacobi_std = orbit.jacobi_std
    #
    #                     f.write(
    #                         f'{" ".join(f"{x:25.15e}" for x in seed)} '
    #                         f'{period:25.15e} {jacobi_mean:25.15e} {jacobi_std:25.15e}\n'
    #                     )
    #             return orbit_family[-1]
    #         else:
    #             init, iteration = continuation_step(
    #                 system=self.system,
    #                 integrator=self.integrator,
    #                 numerical=self.numerical,
    #                 periodic_orbits=orbit_family,
    #                 scale=scale
    #             )
    #             # print('iteration = ', iteration)
    #             if iteration >= 100:
    #                 break
    #             request = PropagationRequest(
    #                 system=self.system,
    #                 integrator=self.integrator,
    #                 numerical=self.numerical,
    #                 state=init,
    #                 conditions=[FullOrbit(self.system)],
    #             )
    #
    #             propagator = Propagator(request=request)
    #             time_vector, state_vector = propagator.propagate()
    #
    #             periodic_orbit = PeriodicOrbit(
    #                 system=self.system,
    #                 integrator=self.integrator,
    #                 numerical=self.numerical,
    #                 libration_point=self.libration_point,
    #                 family=self.family,
    #                 trajectory=state_vector,
    #                 time=time_vector
    #             )
    #
    #             print('jacobi tried: ', periodic_orbit.jacobi_mean, ' jacobi target: ', jacobi_target)
    #             if periodic_orbit.jacobi_mean < jacobi_target < jacobi_2 or
    #             periodic_orbit.jacobi_mean > jacobi_target > jacobi_2:
    #                 print('scaled down')
    #                 scale /= 2
    #             else:
    #                 orbit_family.append(periodic_orbit)

    def generate_seeds(self, jacobi_limit, orbit_number=100, scale=1e-2):
        print(self.trajectory_file)
        orbit_family = self.generate_family(jacobi_limit=jacobi_limit, orbit_number=orbit_number, scale=scale)
        print(f'writing {len(orbit_family)} seeds')
        with open(self.trajectory_file, 'w') as f:
            for periodic_orbit in orbit_family:
                seed = periodic_orbit.trajectory[0][:4].copy()
                period = periodic_orbit.time[-1]
                jacobi_mean = periodic_orbit.jacobi_mean
                jacobi_std = periodic_orbit.jacobi_std
                f.write(
                    f'{" ".join(f"{x:25.15e}" for x in seed)} '
                    f'{period:25.15e} {jacobi_mean:25.15e} {jacobi_std:25.15e}\n'
                )
        return orbit_family
