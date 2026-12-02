from dataclasses import dataclass
import numpy as np
from src.data import OrbitType
from src.cr3bp_model import CR3BPModel
from src.numerical import check_stm_properties, NumericalSettings
from src.physics import compute_jacobi_statistics
from src.data import Integrator, LibrationPoint


@dataclass
class Seed:
    identification: str
    state: np.ndarray
    time: float


class PeriodicOrbit:
    def __init__(self, system: CR3BPModel,
                 integrator: Integrator,
                 numerical: NumericalSettings,
                 libration_point: LibrationPoint,
                 family: OrbitType,
                 trajectory: list[np.ndarray],
                 time: np.ndarray,
                 ):
        self.system = system
        self.integrator = integrator
        self.numerical = numerical
        self.family = family
        self.libration_point = libration_point
        self.trajectory = trajectory
        self.time = time
        self.seeds = self._generate_seeds()
        self.jacobi_mean, self.jacobi_std = self._compute_jacobi()
        self.monodromy_matrix = self.trajectory[-1][4:].reshape(4, 4)
        self.monodromy_check = check_stm_properties(stm=self.monodromy_matrix,
                                                    tol=self.numerical.monodromy_symplecticity)
        self.x_min = min(np.array(self.trajectory).T[0])
        self.x_max = max(np.array(self.trajectory).T[0])
        self.y_min = min(np.array(self.trajectory).T[1])
        self.y_max = max(np.array(self.trajectory).T[1])

    def get_seed_by_id(self, identification: str) -> Seed | None:
        """Searches across all strand collections to find a specific ID."""
        for seed in self.seeds:
            if seed.identification == identification:
                return seed
        return None

    def _generate_seeds(self):
        seeds = []
        for n, state in enumerate(self.trajectory):
            seeds.append(Seed(identification=str(n), state=self.trajectory[n], time=self.time[n]))
        return seeds

    def _compute_jacobi(self):
        return compute_jacobi_statistics(self.system.mu, self.trajectory)
