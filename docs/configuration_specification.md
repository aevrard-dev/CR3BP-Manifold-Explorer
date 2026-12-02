# Configuration file specification

The ``yaml`` configuration file is composed of several independent blocks. The following instructions follow the
default configuration file: [page76.yaml](../../config/page76.yaml) from the source material.

## System
System defines everything required to configure unequivocally a complete CR3BP system.
```yaml
system:
  type: 'SUN-JUPITER'
  mu: 
  primary:
  secondary:
  l_star:
```
* ### ``type``

  Lets you use CR3BP system presets including:
  *  ``SUN-EARTH``
  *  ``SUN-JUPITER``
  *  ``EARTH-MOON``

    If a system type is selected, all other parameters are overridden. 
    
    If no type or an invalid type is specified, the configuration reverts to the default ``CUSTOM`` type allowing
complete
    control over the system values.
    
    The input is case-insensitive as it is capitalized during parsing to follow the data format defined in 
[src/data.py](../../src/data.py).

* ### ``mu``
    If no ``type`` has been selected, the reduced mass parameter can be defined in float and is compatible
    with scientific notation. Authorized range: 0 < µ < 1
    
    If no ``mu`` and no ``type`` have been specified, the configuration reverts to the default µ=0.1 value.

* ### ``primary``/``secondary``
  If no ``type`` has been selected, the primary and secondary celestial bodies can be specified. A celestial body
  is defined by three parameters:
  * name: for labelling purposes
  * mass: in kg, currently unused during runtime as the gravitational potential is derived from the reduced mass
  parameter µ.
  * radius: in km, used during runtime for impact event detection with $r_{CR3BP} = radius / l_star$.

  If no ``primary``/``secondary`` is defined, the configuration reverts to the default:
    
  * name: Primary/Secondary
  * mass: 1-µ / µ
  * radius: 0.0

* ### ``l_star``
    In km, l_star defines the primary-secondary distance and is used for unit conversion. Default value: l_star = 1.0


## Numerical
Numerical configures all the parameters relative to numerical integration, differential correction, convergence tolerances,
and propagation conditions.
```yaml
numerical:
  time_step: 0.001
  tolerance: 1e-5
  seed_density: 20
  max_propagation_time: 10.0
  lyapunov_precision: 1e-9
```


* ### `time_step`
  Float, non-dimensional integration step size used exclusively by the fixed-step RK4 algorithm during periodic orbit 
computation and initial state-transition matrix evaluations.  
  *Default value:* `time_step = 0.001`

* ### `tolerance`
  Float, numerical solver error tolerance (absolute and relative bounds) used exclusively by the adaptive step-size
integrator (RK45 / DOP-family) during invariant manifold propagation.  
  *Default value:* `tolerance = 1e-5`

* ### ``seed_density``
  Integer, discretization  parameter governing the spacing of manifold seeds along the
periodic orbit. One in every "seed_density value" will be used for manifold propagation.

  *Default value:* `seed_density = 40`

* ### ``max_propagation_time``
  Float, non-dimensional time parameter for propagation guardrail.

  *Default value:* `max_propagation_time = 10.0`

* ### ``lyapunov_precision``
  Float, tolerance value used differential correction of the periodic orbits.

  *Default value:* `lyapunov_precision = 1e-10`

## Scenario
Scenario defines the parameters relative to the trajectory and the mission.
```yaml
scenario:
  jacobi: 1.5185 * 2
  jacobi_base:
````
* ### ``jacobi``
  Float or mathematical expression, defines the jacobi value of the trajectory, evaluated from the jacobi base.

  No default value, jacobi must be specified.
* ### ``jacobi_base``
  String, lets you use the jacobi value of the libration point L1 or L2 of the specified CR3BP system as basis for jacobi
computation.

  *Default value:* `jacobi_base = 0.0`

## Projections

```yaml
projections:
  projection_1:
    libration_point: 'L1'
    branch: 'unstable'
    intersection: '1'
    section: 'u2'
   ```

Projections let you define a list of independent manifold projections. Each projection follows the same structure.

* ### ``projection_name``
  String, custom projection name used for labelling.

* ### ``libration_point``
  String, libration point of departure periodic orbit, currently available:
  * ``L1``
  * ``L2``

  The input is case-insensitive as it is capitalized during parsing to follow the data format
defined in [src/data.py](../../src/data.py).
* ### ``branch``
  String, manifold branch to be propagated from the periodic orbit at the libration point:
  *  ``stable``, stable manifold branch to be propagated backward in time.
  *  ``unstable``, unstable manifold branch to be propagated forward in time.

* ### ``intersection``
  Integer, number of crossing of the Poincare section hyperplane before terminating the propagation.

  *Default value:* `intersection = 1`

* ### ``section``
  String, label of the poincare section targeted for the projection as described in the source material page 79 and 
shown page 117:
  * ``U1``, defined as the horizontal segment between inner right side of the Zero-Velocity-Zone and the primary 
at x < 0 and y =0.

  * ``U2``, defined as the vertical segment between the Zero-Velocity-Zone and the secondary at x = 1- µ and y < 0.

  * ``U3``, defined as the vertical segment between the Zero-Velocity-Zone and the secondary at x = 1- µ and y > 0.

  * ``U4``, defined as the horizontal line from $ x = -\inf $ to the left side of the Zero-Velocity-Zone near L3.


## Debug

```yaml
debug:
  verbose: true
   ```
Defines parameters related to software debugging and diagnostic output.
* ### ``verbose``
  Controls whether computation instances output detailed diagnostic logs to stdout (defaults to false when omitted).
    