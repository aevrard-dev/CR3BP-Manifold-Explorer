from src.data import LibrationPoint


class Scenario:

    def __init__(self,
                 jacobi: float,
                 jacobi_base: LibrationPoint | None,
                 verbose: bool = False
                 ):
        self.jacobi = jacobi
        self.jacobi_base = jacobi_base
        self.verbose = verbose
        self._validate_scenario()

    def _validate_scenario(self):

        values = {}

        # JACOBI
        name = 'jacobi'
        if not isinstance(self.jacobi, float):
            raise TypeError(f'{name} must be float, got {type(self.jacobi)}')
        else:
            label = f'{name:25s} value: {self.jacobi:25.14e} is type float'
            values[name] = label

        # JACOBI BASE
        name = 'jacobi_base'
        if not isinstance(self.jacobi_base, LibrationPoint) and self.jacobi_base is not None:
            raise TypeError()

        else:
            label = f'{name:25s} value: {str(self.jacobi_base):>25s} is type LibrationPoint or None'
            values[name] = label

        if self.verbose:
            print(f'\nScenario Check')
            label = 'Scenario Validity'
            result = '[PASS]'
            print(f'{label:25s} result {result:>11s}')
            for key, value in values.items():
                print(f'{value}')
