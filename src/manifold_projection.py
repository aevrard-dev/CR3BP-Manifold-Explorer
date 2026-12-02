import src.manifold as mf
from src.cr3bp_model import CR3BPModel
from src.manifold import ManifoldBranch
from src.data import LibrationPoint, Realm, PoincareSection, PropagationDirection, Integrator
from src.poincare_map import PoincareMap
from src.lyapunov import Lyapunov
from src.numerical import NumericalSettings
from src.scenario import Scenario


class ManifoldProjection:
    def __init__(
            self,
            model: CR3BPModel,
            numerical: NumericalSettings,

            libration_departure: LibrationPoint,
            branch: ManifoldBranch,

            scenario: Scenario,
            # jacobi: float,
            section: PoincareSection,

            intersection: int = 1,
            direction: PropagationDirection | None = None,

            verbose: bool = False
    ):
        self.system = model
        self.numerical = numerical

        self.lib_departure = libration_departure
        self.branch = branch
        self.scenario = scenario

        self.libration_precision = (1e-10 if self.numerical.libration_precision is None else
                                    self.numerical.libration_precision)
        self.lyapunov_precision = (1e-5 if self.numerical.periodic_orbit_precision is None else
                                   self.numerical.periodic_orbit_precision)
        self.manifold_precision = (1e-5 if self.numerical.manifold_tolerance is None else
                                   self.numerical.manifold_tolerance)
        self.density = (10 if self.numerical.seed_density is None else self.numerical.seed_density)

        self.verbose = verbose

        self.jacobi = self._compute_jacobi()

        self.section = section

        self.intersection = intersection
        self.direction = direction

        self.max_propagation_time = self.numerical.max_propagation_time

    def _compute_jacobi(self):
        l1, l2, l3 = self.system.compute_libration_points(self.libration_precision)
        l1_jacobi = float(self.system.compute_jacobi(l1))
        l2_jacobi = float(self.system.compute_jacobi(l2))
        l3_jacobi = float(self.system.compute_jacobi(l3))

        if self.scenario.jacobi_base is LibrationPoint.L1:
            jacobi_base = l1_jacobi
        elif self.scenario.jacobi_base is LibrationPoint.L2:
            jacobi_base = l2_jacobi
        elif self.scenario.jacobi_base is None:
            jacobi_base = 0.0
        else:
            raise RuntimeError(f'Jacobi base must be either L1, L2 or None')

        jacobi = jacobi_base + self.scenario.jacobi
        jacobi_name = 'target_jacobi'
        jacobi_bound = l1_jacobi >= jacobi >= l3_jacobi

        if not jacobi_bound:
            raise ValueError(f'{jacobi_name} must be bound l1_jacobi >= jacobi_target >= l3_jacobi')

        if self.verbose:
            result = '[PASS]'
            jacobi_bound_name = 'Jacobi Boundary Validity'
            jacobi_values = {
                'l1_jacobi': l1_jacobi,
                'l2_jacobi': l2_jacobi,
                'l3_jacobi': l3_jacobi,
            }

            lines = [
                '\nJacobi Check',
                f'{jacobi_bound_name:25s} result {result:>11}',
            ]
            for key, value in jacobi_values.items():
                lines.append(f'{key:25s} value: {value:25.14e}')
            lines.append(f'{jacobi_name:25s} value: {jacobi:25.14e}')

            rapport = '\n'.join(lines)
            print(rapport)

        return jacobi

    def _generate_periodic_orbits(self) -> None:
        lyapunov = Lyapunov(system=self.system,
                            integrator=Integrator.RK4,
                            numerical=self.numerical,
                            libration_point=self.lib_departure,
                            )
        self.periodic_orbit = lyapunov.find_jacobi(jacobi_target=self.jacobi,
                                                   tolerance=self.lyapunov_precision)

    def _generate_poincare_maps(self) -> None:
        self.depart_map = PoincareMap(section=self.section,
                                      max_intersections=self.intersection,
                                      direction=self.direction)

    def _generate_path(self) -> None:
        if self.lib_departure is LibrationPoint.L1:
            self.path = [Realm.R1]
        elif self.lib_departure is LibrationPoint.L2:
            self.path = [Realm.R2]
        else:
            raise RuntimeError(f'Wrong departure libration point: {self.lib_departure}, must be L1 or L2')
        if self.path[0] is Realm.R1:
            if self.section is PoincareSection.U1:
                self.path.append(Realm.P)
            else:
                self.path.append(Realm.S)
        elif self.path[0] is Realm.R2:
            if self.section is PoincareSection.U4:
                self.path.append(Realm.E)
            else:
                self.path.append(Realm.S)
        else:
            raise RuntimeError(f'Wrong departure realm: {self.path[0]} should be R1 or R2')

    def _generate_manifold_config(self) -> None:

        self.depart_config_f = mf.ManifoldConfig(
            system=self.system,
            numerical=self.numerical,
            integrator=Integrator.RKF45,
            periodic_orbit=self.periodic_orbit,
            lib_point=self.lib_departure,
            branch=self.branch,
            direction=mf.PropagationDirection.FORWARD,
            orbit_id='depart_f',
            epsilon=1e-4,
            tol=self.manifold_precision,
            poincare_map=self.depart_map,
            t_max=self.max_propagation_time,
            realm_cond=self.path,
            verbose=self.verbose
        )
        self.depart_config_b = mf.ManifoldConfig(
            system=self.system,
            numerical=self.numerical,
            integrator=Integrator.RKF45,
            periodic_orbit=self.periodic_orbit,
            lib_point=self.lib_departure,
            branch=self.branch,
            direction=mf.PropagationDirection.BACKWARD,
            orbit_id='depart_b',
            epsilon=1e-4,
            tol=self.manifold_precision,
            poincare_map=self.depart_map,
            t_max=self.max_propagation_time,
            realm_cond=self.path,
            verbose=self.verbose
        )

        self.manifold_configs = [
            self.depart_config_f,
            self.depart_config_b,
        ]

    def _check(self) -> None:
        rapports = {}

        # SECTION CHECK
        name = "poincare_section"
        if not isinstance(self.section, PoincareSection):
            raise TypeError(
                f"{name} must be a PoincareSection member, got {type(self.section).__name__}"
            )

        rapports[name] = (
            f"{name:25s} value: {str(self.section.value):>25s} is type PoincareSection"
        )

        # PATH CHECK
        name = 'path'
        if (self.lib_departure is LibrationPoint.L1 and self.section is PoincareSection.U4) or (
                self.lib_departure is LibrationPoint.L2 and self.section is PoincareSection.U1
        ):
            raise RuntimeError(
                f'Wrong intersection, {self.lib_departure.value} cannot intersect with '
                f'{self.section.value}'
            )
        if not isinstance(self.path, list):
            raise TypeError(
                f"{name} must be a list of Realm instances, got {type(self.path).__name__}"
            )

        if not all(isinstance(item, Realm) for item in self.path):
            bad_types = [type(item).__name__ for item in self.path if not isinstance(item, Realm)]
            raise TypeError(
                f"All items in {name} must be Realm instances, got invalid types: {bad_types}"
            )

        path_str = " to ".join(
            step.value if hasattr(step, "value") else str(step) for step in self.path
        )
        rapports[name] = f'{name:25s} value: {path_str:>25s} is type List[Realm]'

        if self.verbose:
            result = '[PASS]'
            header_name = 'Phase Space Path Validity'
            lines = [
                '\nManifold Projection Check',
                f'{header_name:25s} result {result:>11s}',
            ]
            lines.extend(rapports.values())

            rapport = '\n'.join(lines)
            print(rapport)

    def _propagate_manifolds(self) -> list[mf.ManifoldResult]:
        self._generate_periodic_orbits()
        self._generate_path()
        self._generate_poincare_maps()
        self._generate_manifold_config()
        self._check()
        manifolds = mf.ManifoldCatalog(configs=self.manifold_configs)
        manifolds_trajectories = manifolds.generate()
        return manifolds_trajectories

    def run(self):
        return self._propagate_manifolds()


#
# system = CR3BPModel(mu=0.1)
#
# jacobi_target = -0.03715 * 2
# poincare_section = PoincareSection.U1
# density = 10
# #
# test_1 = ManifoldProjection(
#     model=system,
#     libration_departure=LibrationPoint.L1,
#     branch=ManifoldBranch.STABLE,
#     jacobi=jacobi_target,
#     # jacobi_base=LibrationPoint.L1,
#     section=poincare_section,
#     intersection=1,
#     # direction=None,
#     seed_density=density,
#     max_propagation_time=20
# )
#
# test_2 = ManifoldProjection(
#     model=system,
#     libration_departure=LibrationPoint.L1,
#     branch=ManifoldBranch.UNSTABLE,
#     jacobi=jacobi_target,
#     jacobi_base=LibrationPoint.L1,
#     section=poincare_section,
#     intersection=2,
#     # direction=None,
#     seed_density=density,
#     max_propagation_time=20
# )
#
# # test_3 = TransferTrajectory(
# #     system=system,
# #     libration_departure=LibrationPoint.L2,
# #     branch=ManifoldBranch.STABLE,
# #     jacobi=jacobi_target,
# #     # jacobi_base=LibrationPoint.L1,
# #     section=pm.PoincareSection.U2,
# #     intersection=1,
# #     direction=None,
# #     density=density,
# #     max_propagation_time=20
# # )
# #
# # test_4 = TransferTrajectory(
# #     system=system,
# #     libration_departure=LibrationPoint.L1,
# #     branch=ManifoldBranch.UNSTABLE,
# #     jacobi=jacobi_target,
# #     # jacobi_base=LibrationPoint.L1,
# #     section=pm.PoincareSection.U3,
# #     intersection=1,
# #     density=density
# # )
#
# transfer_1 = test_1.run()
# transfer_2 = test_2.run()
# # transfer_3 = test_3.run()
# # transfer_4 = test_4.run()
#
# pl.plot_projection([
#     *transfer_1,
#     *transfer_2,
#     # *transfer_3,
#     # *transfer_4
# ])
#
# # for manifold in transfer_1:
# #     print(len(manifold.completed_trajectories), len(manifold.trajectories), len(manifold.excluded_trajectories),
# #           manifold.label, manifold.config.poincare_map.section.value)
# for manifold in transfer_2:
#     print(len(manifold.completed), len(manifold.trajectories), len(manifold.excluded),
#           manifold.label, manifold.config.poincare_map.section.value)
# #
# transfers = [
#     *transfer_1,
#     *transfer_2,
#     # *transfer_3,
#     # *transfer_4
# ]
#
# pl.draw_plot(transfers)
