<h1 align="center">
  <img src="doc/assets/hydromech3d-logo.svg" alt="HydroMech3D" width="360">
</h1>

<p align="center"><strong>Fluid flow and earthquake cycles in 3D</strong></p>

<p align="center">
  <a href="#quick-start">Quick&nbsp;start</a> ·
  <a href="#user-guide">User&nbsp;guide</a> ·
  <a href="#numerical-methods">Methods</a> ·
  <a href="#reproducing-the-manuscript">Reproducibility</a> ·
  <a href="#acknowledgments">Acknowledgments</a> ·
  <a href="#citation">Citation</a>
</p>

**HydroMech3D** simulates seismic and aseismic slip on three-dimensional faults.
The C++ solver couples fluid diffusion and rate-and-state friction with a
quasi-dynamic boundary element model. It tracks how fluid injection changes
pore pressure, where faults slip and how that slip redistributes stress in
the surrounding rock.

<p align="center">
  <a href="doc/assets/fault-model.svg">
    <img src="doc/assets/fault-model.svg" width="620" alt="Fluid injection into intersecting faults. Blue shading shows pore pressure and orange circles mark seismicity.">
  </a>
</p>

## Authors and Contact

- **Zhenhuan Wang** · <zhenhuan001@e.ntu.edu.sg>
- **Luca Dal Zilio** · <dalzilio.luca@gmail.com>

## Features

- Use triangular meshes in full space or a half-space and rectangular meshes in full space.
- Simulate sequences of earthquakes and aseismic slip using rate-and-state friction (RSF) with the aging law.
- Prescribe injection by mass rate or source pressure and solve for pressure diffusion along faults.
- Account for dilatancy, compaction and poroelastic pressure changes.
- Compute slip-induced stress and strain at observation points away from the fault.
- Compress elastic interactions with H-matrices and run in parallel with OpenMP or MPI.
- Save time series in NetCDF and resume simulations from JSON checkpoints.

## Quick start

### Build requirements

Use a **C++17 compiler**, **CMake 3.13+** and **Armadillo** linked to BLAS
and LAPACK. Run these commands from the repository root to build the solver
and run the tests.

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON
cmake --build build --parallel 2
(cd build && ctest --output-on-failure)
```

### Build options

<details>
<summary>Configure OpenMP, MPI, NetCDF and BLAS</summary>

CMake builds the solver `HydroMech3D` and the tensor postprocessor
`HydroMech3D_offfault`. The project requires CMake 3.12 or newer. The
`-S` and `-B` commands in this guide use 3.13 or newer. CMake detects
OpenMP automatically.

| CMake option | Default | Effect |
| --- | --- | --- |
| `USE_NETCDF` | OFF | Save the time series in NetCDF. Requires the NetCDF C and C++ libraries. |
| `HYDROMECH_USE_MPI` | OFF | Distribute H-matrix blocks and element-local friction across MPI ranks. Requires MPI for C++. |
| `HYDROMECH_HMATRIX_USE_BLAS` | ON | Use CBLAS for H-matrix products when available. |

To check your inputs on two MPI ranks, build with MPI enabled and replace
`path/to/parameters.json` with your parameter file.

```sh
cmake -S . -B build/mpi -DCMAKE_BUILD_TYPE=Release -DHYDROMECH_USE_MPI=ON
cmake --build build/mpi --target HydroMech3D --parallel 2
OMP_NUM_THREADS=1 mpirun -np 2 ./build/mpi/HydroMech3D --check-input -i path/to/parameters.json
```

Set `OMP_NUM_THREADS` to the number of threads available per rank. Use
`mpirun` only with an MPI build. For older scripts, the optional target
`cmake --build build --target 3DEQSim` creates a compatibility copy.
Rebuild that target after each solver change.

</details>

### Run a simulation

1. Prepare a [parameter JSON and a Gmsh fault mesh](#case-files). Set
   `Mesh.File` to the mesh path. For uniform properties, enter the values
   in JSON. For spatially varying properties, also supply an
   [element-wise CSV](#uniform-and-element-wise-properties).
2. Choose a fresh `Results path` and a `Base name` for the output files.
3. From the repository root, replace `path/to/parameters.json` with your
   file and check the inputs. Confirm the element count and operator in
   the summary before starting the run.

```sh
./build/HydroMech3D --check-input -i path/to/parameters.json
```

The check reads the input files without writing results. To build the
elastic operator and advance the solution, run the same command without
`--check-input`.

```sh
OMP_NUM_THREADS=1 ./build/HydroMech3D -i path/to/parameters.json
```

Adjust `OMP_NUM_THREADS` to the available cores. Look under `Results path`
for the resolved input and [saved fields](#outputs-and-restart). To resume
from a checkpoint, pass a [restart manifest](#restart-from-a-checkpoint)
with `-r`. Run `./build/HydroMech3D --help` for all command-line options.

<details>
<summary>

## User guide

</summary>

[Case files](#case-files) · [Injection schedules](#injection-schedules) ·
[Outputs and restart](#outputs-and-restart) ·
[Off-fault stress and strain](#off-fault-stress-and-strain)

### Case files

The parameter JSON describes the run and points to the other input files.
Mesh, element data and schedule paths are relative to the parameter JSON.
A relative `Results path` starts in the directory where you launch the solver.

| Top-level key | What to supply |
| --- | --- |
| `Base name` | Filename prefix without directory components |
| `Results path` | A fresh output directory for this run or restart |
| `Description` | A short description of the experiment |
| `Mesh` | Gmsh file, interpolation order and kernel domain |
| `Model parameters` | Rock, fault, fluid, initial state, flow and [injection](#injection-schedules) |
| `Solver parameters` | Time stepping, loading, elastic operator and output intervals |

<details>
<summary>Fault geometry and kernel domains</summary>

In `Mesh`, set `File` to the mesh path and `Interpolation order` to `0` for
piecewise constant elements. Choose a `Kernel domain` from the table below.

Export an ASCII Gmsh 2.x or 4.x mesh in metres. Use one surface element type
per fault mesh, either linear triangles (type 2) or four-node rectangles
(type 3). Points, lines and volume elements are ignored. The loader infers
the element type from connectivity. An optional `Problem` must agree with it.

| Surface | `Problem` | H-matrix kernel domains |
| --- | --- | --- |
| Triangles | `triangle` | `full_space` or `half_space` |
| Rectangles | `rectangle` | `full_space` |

The solver writes these names in resolved inputs and checkpoints. It still
reads `3dn` for triangles and `3dp` for rectangles in older inputs and
checkpoints. Embedded meshes also accept combined aliases such as `tri_hs`
and `tri_fs`. The same kernel domain restrictions apply.

</details>

#### Uniform and element-wise properties

Under `Model parameters`, specify `Rock properties`, `Fault properties`,
`Fluid properties`, `Fluid flow` and `Injection condition`. For uniform
properties, omit `Element-wise data file` and supply the in-situ stresses
and initial conditions in JSON. The loader applies the same values to
each element.

<details>
<summary>JSON fields, CSV header and Gmsh element tags</summary>

| Section | Fields |
| --- | --- |
| `Rock properties` | `Young's modulus`, `Poisson's ratio`, `Density`, `Shear wave speed` |
| `Fault properties.Friction` | `Formulation`, `Reference friction coefficient`, `Reference velocities`, `a-values`, `b-values`, `State evolution distances` |
| `Fault properties.Hydraulic properties` | `Porosity`, `Initial plastic porosity`, `Initial hydraulic aperture`, `Void compressibility`, `Permeability` |
| `Fluid properties` | `Rheology`, `Density`, `Viscosity`, `Fluid Compressibility` |
| `Fault in-situ conditions` | Global stress components `Sxx`, `Syy`, `Szz`, `Sxy`, `Sxz`, `Syz` |
| `Initial conditions` | Three-component `Initial DDs`, `Initial DDs rates` and `Internal loads`, plus the scalar `Initial state variable` |

Specify the initial state explicitly. The split format assumes rate-and-state
friction. Omit `Type` from `Friction` and `Hydraulic properties`. Choose
`Regularized`, `Classic` or `ClassicNoFloor` for `Formulation`. Permeability
is constant in time in this format.

For spatially variable properties, set `Element-wise data file` under
`Model parameters` to the CSV path. Use this exact header on one line.

```csv
Element,a-values,b-values,State evolution distances,Porosity,Initial plastic porosity,Void compressibility,Fluid Compressibility,Permeability,Sxx,Syy,Szz,Sxy,Sxz,Syz,Initial DDs 1,Initial DDs 2,Initial DDs 3,Initial DDs rates 1,Initial DDs rates 2,Initial DDs rates 3,Initial state variable,Internal loads 1,Internal loads 2,Internal loads 3
```

Supply one complete numeric row per fault element. The `Element` column uses
**Gmsh tags**, in any order. The loader rejects duplicate, extra or missing
tags. `Source element` in the injection settings uses the
**zero-based position** in the mesh's retained surface elements. Reordering
the CSV rows does not change the source index.

Remove every CSV-supplied property from the JSON, including the entire
`Fault in-situ conditions` and `Initial conditions` sections. Keep
`Formulation`, `Reference friction coefficient`, `Reference velocities`,
`Initial hydraulic aperture`, fluid rheology, density and viscosity in JSON.
Rock properties, injection and flow settings also stay in JSON.

</details>

<details>
<summary>Units and local axes</summary>

| Quantity | SI unit |
| --- | --- |
| Coordinates, displacement discontinuities (DDs), state evolution distances, hydraulic aperture | m |
| DD rates, reference and loading velocities, shear wave speed | m/s |
| Time, step size, state variable | s |
| Stress, internal loads, pore pressure, Young's modulus | Pa |
| Density, dynamic viscosity | kg/m³, Pa·s |
| Fluid and void compressibility, permeability | Pa⁻¹, m² |
| Porosity, friction coefficients, `a-values`, `b-values`, Poisson's ratio | Dimensionless |

Vertex order determines the local axes. Preserve component order **(s1, s2, n)**
for each displacement discontinuity and its rate. The first two components are
in-plane shear. The third is normal opening, masked as an elastic source in
`shear_only` mode. For `Internal loads`, the first two values are shear
corrections and **the third sets the initial pore pressure**.

</details>

<details>
<summary>Solver settings and H-matrix controls</summary>

Set these fields explicitly in `Solver parameters` when using a separate
mesh file.

| Purpose | Required fields |
| --- | --- |
| Time interval and step sizes (s) | `Initial time`, `Maximum time`, `Time step`, `Maximum time step` |
| Adaptive stepping | `Time step amplification factor`, `Time step reduction factor`, `Adaptive time step constant`, `Tolerance RK` |
| Output intervals (accepted steps) | `Export current solution every i time steps`, `Export stress every i time steps` |
| Tectonic loading | `Loading rate` (m/s), `Tectonic loading mode` |
| Elastic response | `Operator backend` and `problem_type` (`shear_only` or `full_mode`) |

Choose `constant loading rate`, `loading velocity vector` or `regional stress rate`
for `Tectonic loading mode`. The vector and stress modes also require
`Loading velocity vector` (m/s) or `Regional stress rate` (Pa/s), respectively.

Use `hmatrix` for compressed elastic interactions. Optional `H matrix control`
settings include `ACA tolerance`, `Admissibility`, `Leaf size` and
[storage and diagnostic options](#numerical-methods). The dense `direct`
backend supports only rectangular full-space meshes.

For inputs with an embedded mesh, the default `Maximum time step` is 10⁵ s.

</details>

### Injection schedules

In `Model parameters`, set `Fluid flow.Flow` to `true` or `false` and supply
`Injection condition` even when flow is disabled. For no injection, use
a constant mass rate of zero. With flow enabled, specify two additional
fields in `Solver parameters`.

- `Fluid pressure solver` selects `implicit` or `explicit` integration.
- `Pressure boundary condition` selects `Neumann` for zero outward flux or
  `Dirichlet` to hold boundary elements at their initial pressures. Keep
  the source away from fixed-pressure elements.

In `Injection condition`, choose a `Type` and the matching schedule object.
Set `Source element` to the zero-based index in mesh order.

| `Type` | Schedule object | Values |
| --- | --- | --- |
| `Rate control` | `Rate schedule` | Total mass rate (kg/s) |
| `Pressure control` | `Pressure schedule` | Target pressure (Pa) at one element, on the same reference as the initial pore pressure |

For a distributed rate, replace `Source element` with an array of unique
indices in `Source elements`. The solver divides the total rate in proportion
to element area. To override this distribution, supply one nonnegative
`Source weights` entry per index. The solver normalizes the weights by
their sum, which must be positive.

<details>
<summary>Schedule modes, interpolation and extrapolation</summary>

Set `Mode` inside the schedule object. For tables and files, times must
increase strictly in seconds.

| `Mode` | Fields in the schedule object |
| --- | --- |
| `constant` | `Value` holds a single rate or pressure. |
| `table` | `Times` and `Values` are arrays of equal length. |
| `file` | `Path` points to a two-column CSV with time first and rate or pressure second. The header is optional. |

| Option | Rate default | Pressure default | Choices |
| --- | --- | --- | --- |
| `Interpolation` | `linear` | `linear` | `linear` ramps between samples. `previous` or `step` holds each value until the next sample. |
| `Extrapolation before first point` | `constant` | `constant` | `constant` holds the first value. `zero` sets the value to zero. |
| `Extrapolation after last point` | `zero` | `constant` | `constant` holds the last value. `zero` sets the value to zero. |

A single sample holds its value for all times. With multiple samples, the
last value applies at the final listed time, before extrapolation begins.

</details>

<details>
<summary>Legacy inline arrays</summary>

Older inputs put two equal-length arrays directly in `Injection condition`.
The time key is `Time at which injection change - Source Elem` for both
controls. Their timing conventions differ.

- **Rate control** uses `Mass rate - Source Element` in kg/s. Each time
  marks the **end** of the corresponding rate interval. At the last time
  the rate becomes zero.
- **Pressure control** uses `Constant pressure - Source Element` in Pa.
  Each time marks the **start** of the corresponding pressure interval.
  The first pressure also applies before the first time.

The pressure aliases `Constant pressure source element`,
`Constant overpressure - Source Element` and `Constant overpressure source element`
all supply the target directly. The solver does not add the ambient pressure.

</details>

### Outputs and restart

Set `Export current solution every i time steps` to a positive integer.
Use 25 or fewer for new studies. The solver saves the first accepted step,
each requested interval and the final state. The step size adapts, so
samples generally have unequal time spacing.

- **JSON** snapshots go in `output_json/`. Sort by numeric `Current Time`
  in seconds. If six-decimal time labels collide, subsequent filenames use
  scientific notation.
- **NetCDF** builds store the time series in `output_nc/<Base name>.nc`
  and write a final JSON checkpoint in `output_json/`.
- **Split inputs** produce the original `<Base name>-parameters.json`, the
  mesh, any element CSV and a resolved `<Base name>-in.json` with the embedded
  mesh and expanded arrays.

<details>
<summary>Solution fields, units and effective compression</summary>

Each of these JSON fields has one value per element.

| Fields | Unit | Meaning |
| --- | --- | --- |
| `Slip1`, `Slip2` | m | Signed shear slip in local coordinates |
| `Slip_Rate1`, `Slip_Rate2` | m/s | Signed shear velocities |
| `Tau1`, `Tau2`, `SigmaN` | Pa | Local tractions, with compression positive on the fault |
| `Pressure`, `Poroelastic pressure` | Pa | Hydraulic and undrained pressure contributions |
| `Opening` | m | Hydraulic aperture |
| `Cumul. increment of opening` | m | Mechanical normal displacement discontinuity |
| `State variable` | s | Rate-and-state friction state |

For net shear slip, subtract each initial slip component from its final
value and take the vector length. For accumulated slip through a reversal,
integrate slip speed over time.

For ordinary hydraulic coupling, effective compression is `SigmaN − Pressure`.
With `static_undrained` coupling, friction uses both pressure contributions.
With `diffusive_source`, the undrained pressure rate feeds the hydraulic solve.
Adding the undrained field again would count its effect twice.

</details>

#### Restart from a checkpoint

Copy the parameter file and keep the same mesh and element order. If you
move the copy, update its relative input paths. Choose a new `Results path`
and set `Maximum time` beyond the checkpoint's `Current Time`. The solver
refuses to overwrite saved inputs or reuse occupied solution and stress
directories.

Create a restart manifest with both paths relative to the manifest file.
Point `Input file` to the updated parameters and `Checkpoint file` to the
saved JSON solution.

```json
{
  "Restart": {
    "Input file": "path/to/parameters.json",
    "Checkpoint file": "path/to/checkpoint.json"
  }
}
```

Check the manifest, then resume the simulation.

```sh
./build/HydroMech3D --check-input -r path/to/restart.json
OMP_NUM_THREADS=1 ./build/HydroMech3D -r path/to/restart.json
```

The checkpoint restores `Tau1`, `Tau2` and `SigmaN`. Changing the loading
rate, even to zero, preserves accumulated traction. Slip, shear radiation
damping, off-fault poroelastic traction and loading advance from that state.
Older checkpoints without the off-fault traction components use the configured
operator to reconstruct that contribution.

### Off-fault stress and strain

For traction output during a full-space H-matrix run, add
`-s path/to/observation.json`. Match the fault element type. A positive
`Export stress every i time steps` sets the interval for `off_fault_stress/`.
Zero disables this output.

For stress and strain tensors after a simulation, use `HydroMech3D_offfault`,
even if the run omitted `-s`. For split inputs, select the resolved
`<Base name>-in.json` if the results directory contains multiple inputs.

```sh
./build/HydroMech3D_offfault --results path/to/results --obs path/to/observation.json
./build/HydroMech3D_offfault --help
```

The postprocessor defaults to `direct` and the final saved time. Its
`hmatrix` backend supports rectangular full-space faults. Observation
points are element centroids. Keep them away from fault edges and corners.
Stress (Pa, tension positive) and strain (dimensionless) use global component
order `xx, yy, zz, xy, xz, yz`. The tensors describe the contribution from
saved slip and opening.

</details>

## Numerical methods

Use `hmatrix` for H-matrix elasticity. The `direct` backend assembles a
dense reference matrix for rectangular full-space faults. The solver
updates slip with an adaptive Runge–Kutta–Fehlberg method and computes
fluid exchange across shared element edges.

<details>
<summary>H-matrix storage and diagnostics</summary>

In `H matrix control`, set `Matrix directory` to reuse compatible factors.
Relative paths start at the active input file. If compatible factors are
unavailable, the solver builds and stores them. Omit the directory to turn
off factor storage.

`Plot structure` enables `Export structure`. The structure JSON describes
permutations, terminal block bounds, dense or low-rank storage and final ranks.
It contains no matrix coefficients. With factor storage disabled, structure
diagnostics go under the results path. Automatic plotting requires
`python`, Matplotlib and the [plot script](tools/plot_hmatrix_structure.py)
at its original build-time source path.

Construction reports tree preparation, a cost-weighted progress estimate,
completed blocks and elapsed time. Updates follow block completion at least
two seconds apart. Under MPI, interim reports cover rank zero. The final
report follows aggregation and packing. Loading a cached matrix skips
construction progress.

</details>

<details>
<summary>Slip direction and error control at each RKF45 stage</summary>

The integrator evaluates slip direction from each stage's driving shear
traction. It advances both tangential displacement components with vector RKF45
slopes while retaining the logarithmic slip-speed and state-variable equations.

#### Mechanical convention and stage construction

Let `u` denote the interleaved local displacement discontinuities `(s1, s2, n)`
in metres and `K u` the elastic resistance traction in Pa. The driving traction is

```math
\boldsymbol T(t,u)=\boldsymbol T_0-Ku+
\boldsymbol T_{\mathrm{off}}(t,u)+\dot{\boldsymbol T}_{\mathrm{load}}t.
```

The normal component is compression-positive. For isotropic friction and scalar
radiation damping, the shear force balance is

```math
\boldsymbol T_s=(\sigma_n-p)f(V,\theta)\boldsymbol e+
\eta V\boldsymbol e,\qquad \eta=\mu/(2c_s).
```

At stage `i`, set `e_i = T_s,i / |T_s,i|` and `v_i = V_i e_i`.
The scalar speed equation projects the physical driving-traction rate onto
`e_i`. The derivative of direction contributes no longitudinal term because
`e_i dot de_i/dt = 0`. Stored/output shear traction already subtracts `eta v`.
Rake is determined before this subtraction, so it does not depend on a lagged
damping direction. The existing loading-direction fallback at shear traction
norm `<= 1e-18 Pa` is retained.

For each stage, construct

```math
u_i=u_n+\Delta t\sum_{j<i}a_{ij}v_j,\qquad
Ku_i=Ku_n+\Delta t\sum_{j<i}a_{ij}Kv_j.
```

The cache stores all three receiver components of each raw `K v_j` before
subtracting the loading and off-fault terms. Linearity makes this reconstruction
valid even when the stage directions differ. Off-fault traction reconstruction
continues to use its own stage-rate products. Mechanical opening stays fixed.
Source opening masks and the existing direct-product fallback for unmasked,
nonzero opening rates remain in force.

`src/TimeIntegration/RKStageKinematics.h` stores the six vector displacement slopes and their
RKF45 combinations. After MPI gathers the scalar friction slopes, each rank
forms the same vector slopes from replicated directions without an additional
MPI collective per stage.

Both embedded displacement estimates sum vector slopes.
The existing `Tolerance RK` also
controls the dimensionless vector-displacement error

```math
E_{u,i}=\frac{\lVert\Delta u^{(5)}_{s,i}-\Delta u^{(4)}_{s,i}\rVert_2}
{D_{c,i}+\max(\lVert\Delta u^{(4)}_{s,i}\rVert_2,
              \lVert\Delta u^{(5)}_{s,i}\rVert_2)}.
```

The error uses increments to avoid cancellation against accumulated slip.
`Dc` supplies a frictional length scale when slip or one component vanishes.
The largest of the slip vector, speed and state errors determines acceptance.
Logs identify the slip vector constraint as `slip_vector`.
Nonfinite vector increments are rejected. This error controls displacement accuracy.
There is no separate angular tolerance near zero speed or zero traction.

The last RKF45 stage is at half-time. The accepted endpoint therefore receives
its own direction using the endpoint elastic product already computed for
output/continuation. Stored velocity and damped traction are aligned there.
Restart traction rebasing still uses the checkpoint's saved traction and velocity.

#### Elastic-product checks and cost

Set both elastic-product diagnostic switches to `0` or `1` consistently
across MPI ranks. These switches leave the rake method unchanged.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `HYDROMECH_RK_ELASTIC_REUSE` | `1` | Set to `0` to evaluate elastic products directly at every displacement stage. |
| `HYDROMECH_RK_ELASTIC_REUSE_VERIFY` | `0` | Set to `1`, with reuse enabled, to compare reconstructed traction against an additional direct operator application at every stage. |

Verification checks all three receiver components, reporting absolute Pa errors
and errors scaled by the product/accumulation magnitude with a 1 Pa lower scale.
Its `5e-11` bound checks floating-point reconstruction of the *same* operator.
ACA accuracy is a separate test. Verification deliberately adds six products
per attempted step and must be disabled for timing comparisons.

With reuse enabled, zero or masked opening rates and verification disabled,
the solver uses six elastic products per attempted step and one more per
accepted step. The displacement and stress-rate slopes share the first
velocity. A fresh run also needs one initial product.

</details>

<details>
<summary>Conservative fault-fluid diffusion</summary>

The solver conserves the linearised stored fluid volume
for prescribed, spatially variable storage and hydraulic width. With constant
reference density, the same balance conserves fluid mass. It does not account
for the extra storage terms required if these properties evolve in time.

The cell and edge coefficients are

- transmissivity `K_i = k_i*w_i/mu_i` [m^3/(Pa s)]
- capacity `C_i = A_i*w_i*S_i` [m^3/Pa]
- symmetric edge conductance `G_ij = l_ij/(d_i/K_i + d_j/K_j)` [m^3/(Pa s)]

The diffusion contribution is `dp_i/dt = sum_j G_ij*(p_j-p_i)/C_i`.
Thus `C_i*dp_i/dt + C_j*dp_j/dt = 0` for each internal edge.
Both explicit and implicit pressure updates use this balance. With
uniform storage and width it reduces to harmonic averaging of
`D=k/(mu*S)`, even when permeability or viscosity varies. The numerical
volume balance depends on linear solver tolerance and roundoff.

`FaultFluidModel::hydraulicCoefficients` constructs the physical coefficients.
`CpuFluidBackend::updateHydraulicCoefficients` forms capacities and supplies the
same row coefficients to explicit rates and the backward-Euler solve. Sources
remain pressure rates `q/(w*S)`, with q in m/s. A pressure-controlled source's
reported injection excludes exchange and other pressure-source contributions.
The `updateDiffusivity` entry point is a unit-storage scalar operator
for existing component clients.

Fluid backends must implement the hydraulic-coefficient entry point.
Its default implementation throws if the operation is unavailable.

</details>

<details>
<summary>CPU fluid solver and coupling to fault slip</summary>

#### Components

In `HydroMech3DSolver`, `RunApplication` passes a `FluidBackendFactory`
through `EQsolver` to RK45. The default factory, `MakeCpuFluidBackend`,
constructs one backend before time integration.
Fluid backend selection is independent of the elastic backend.

| Component | Ownership |
| --- | --- |
| `HydroMech3DSolver` | Application startup, parsing, RK45, coupling and output |
| `HydroMech3DFluid` | Shared fluid calculations and the reference CPU backend |
| `FaultFluidModel` | Hydraulic coefficients, source/flux conversions and the fixed-pressure correction passed to friction |
| `FluidStepper` | One implicit pressure trial, including coupling sources, Robin leakoff and pressure-controlled injection |
| `FluidBackend` | Whole-field diffusion and implicit assembly/solve operations |
| `CpuFluidBackend` | Existing shared-edge diffusion and `ImplicitDiffusionSolver` |

The shared-edge functions in `src/Fluid/HydraulicDiffusion.cpp` are
available through `src/Mesh/Utils.h`. Link `HydroMech3DFluid` when using them.

RK45 handles explicit RK combinations, stage times, injection schedules,
boundary conditions, coupling, pressure time-step limits and step acceptance.

#### Numerical contract

Arrays use global element order. Geometry is in metres and square metres,
hydraulic diffusivity in `m^2/s`, absolute pressure in Pa, and pressure rate in
Pa/s. Injection `Q` is volumetric flux per unit fault area in m/s. Hydraulic
aperture `h` is in metres and storage `S` in `1/Pa`.

For prescribed hydraulic width and storage, the solver uses the
conservative fault-fluid diffusion equation.
Both explicit and implicit updates divide the shared conductance of each edge
by the receiving cell capacity `A_i*h_i*S_i` in m³/Pa. This can make the matrix
nonsymmetric. Injection adds `Q/(h*S)` in Pa/s. Both update paths preserve
impermeable barriers and respect prescribed pressure conditions.

The backend receives the theta-method system and solve tolerances. The CPU
implementation retains its existing SuperLU preference when available and its
iterative alternatives otherwise, including the pressure-correction stopping
criterion in Pa.

The implicit update computes pressure at the end of the full trial
interval. RK45 saves that pressure only when it accepts the step.

Robin leakoff uses `M = 1 + lambda*dt` and adds
`lambda*(p_bulk - p_old)` to the source. The pressure update is

```text
(p_new-p_old)/dt + L p_new + lambda*p_new = source + lambda*p_bulk.
```

Under pressure control, the inferred injection flux includes the prescribed
base flux and the correction needed to match the target pressure. Exchange
and dilatancy terms remain separate from the injection rate. The
small-response fallback solves with the adjusted injection source only.

#### State, lifetime and failure

`FluidMeshView` borrows immutable mesh arrays that outlive the backend. The
descriptor itself can be temporary. `updateHydraulicCoefficients` captures the
current transmissivity and storage per unit area. Each trial borrows source,
pressure, boundary and mass fields only for the duration of the call.

RK45 owns accepted physical state. The backend owns rebuildable numerical workspaces.
Each implicit trial starts from the caller's accepted pressure, even after a
previous trial succeeded numerically and was rejected mechanically. Exceptions
from a solve enter RK45's existing timestep reduction/retry path. Trial results
must not enter output or restart state until RK45 accepts the step. No restart
keys, filenames, input aliases, or pressure/stress conventions change.

MPI ranks replicate the fluid calculation. They must agree on the accepted
state and timestep decisions. Communication goes through `MpiContext`.

</details>

## Reproducing the manuscript

Use these full-size inputs to rerun the benchmarks and manuscript studies.
The heterogeneous injection run alone can produce **1.4 TB** of NetCDF
output. Check the inputs from the repository root before allocating resources.
Remove `--check-input` to start a simulation and use a fresh `Results path`
for each run.

### SEAS benchmarks

| Case | Elements | Duration | NetCDF output (approx.) |
| --- | ---: | ---: | ---: |
| [BP4-QD](examples/BP4/parameters.json) | 38,400 squares | 1,500 yr | 89 GB |
| [BP5-QD](examples/BP5/parameters.json) | 32,000 triangles | 1,800 yr | 6.3 GB |
| [BP8-QD-GS](examples/BP8/parameters.json) | 6,561 squares | 30 days | 1.3 GB |

<details>
<summary>Check the three benchmark inputs and compare grids and loading</summary>

```sh
./build/HydroMech3D --check-input -i examples/BP4/parameters.json
./build/HydroMech3D --check-input -i examples/BP5/parameters.json
./build/HydroMech3D --check-input -i examples/BP8/parameters.json
```

#### BP4 and BP5

Both use 365-day years. Project local slip and slip rate onto the loading
direction before averaging. BP4 uses +x and BP5 uses −y.

#### BP8

Slip and pressure share an 810 × 810 m grid with 10 m cells and no flow
across the edges. A Gaussian source at the center injects 3 kg/s for 100 hours.

</details>

### Off-fault injection

The well is 100 m from the fault. Cases A, C0 and C inject 6 kg/s for
600,000 s. In the [filenames](examples/off_fault_injection/), `dt` gives
the maximum time step in seconds.

| File prefix | Model |
| --- | --- |
| A | Prescribed host-rock pressure |
| C0 (case B in the manuscript) | Host–fault exchange only |
| C | Exchange and along-fault diffusion |
| N | Case C without injection |

`C-dt1000` produced about 9.5 GB of NetCDF output.

```sh
./build/HydroMech3D --check-input -i examples/off_fault_injection/C-dt1000.json
```

### Heterogeneous fault restarts

Both [20-year runs](examples/heterogeneous_fault/) use the same reconstructed
checkpoint. The injection run ramps source overpressure to 8 MPa in 30 days
and holds it there. The control has no injection.

Allow about 1.4 TB for injection and 62 GB for the control in NetCDF,
plus space for checkpoints.

**Use `-r` with the manifests.** Using `-i` skips the loading history.

```sh
./build/HydroMech3D --check-input -r examples/heterogeneous_fault/injection-restart.json
./build/HydroMech3D --check-input -r examples/heterogeneous_fault/control-restart.json
```

## Acknowledgments

We thank **Federico Ciardo** for developing **3DEQSim**, the foundation of
HydroMech3D. We also thank the researchers and contributors who have
tested the code and shared feedback.

The rectangular fault kernels use the infinite-medium terms of
[Okada (1992)](https://doi.org/10.1785/BSSA0820021018). For triangular faults,
we adapted the **PyQuake3D** stress routines of
[Tang et al. (2025)](https://doi.org/10.1029/2025JH000871). These routines
implement the full-space and half-space solutions of
[Nikkhoo and Walter (2015)](https://doi.org/10.1093/gji/ggv035).

For fluid flow along faults, we extended the coupled boundary element and
finite volume method of [Romanet et al. (2025)](https://doi.org/10.1093/gji/ggaf377)
to three-dimensional fault surfaces.

## Citation
