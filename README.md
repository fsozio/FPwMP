# Frontal Polymerization with Microparticles (FPwMP)

**Version 0**

© Fabio Sozio -- University of Illinois Urbana--Champaign (UIUC)\
All rights reserved.

------------------------------------------------------------------------

## Overview

**FPwMP** is a finite element solver for frontal polymerization in heterogeneous media containing catalyst-loaded microparticles.\
The implementation is based on **FEniCSx** and supports:

-   Coupled heat transfer, catalyst diffusion, and cure kinetics
-   Heterogeneous domains (resin + microparticles)
-   Trigger-based thermal boundary condition
-   Optional transverse periodicity (2D/3D)
-   Structured CSV + XDMF output

------------------------------------------------------------------------

## Requirements

### Core Solver

-   Python ≥ 3.10
-   FEniCSx
-   dolfinx_mpc
-   mpi4py
-   numpy
-   pyyaml

### Meshing (recommended)

-   Gmsh (for generating `.msh` meshes with required physical groups)

------------------------------------------------------------------------

## Repository Structure

├── main.py\
├── config.yaml\
├── meshes/\
└── README.md

------------------------------------------------------------------------

## Running a Simulation

MPI example:

    mpirun -n 4 python main.py --config config.yaml

Serial example:

    python main.py --config config.yaml

The script automatically: - Loads the mesh - Assembles the variational problem - Executes the time-stepping loop - Writes output files - Logs terminal output to `<prefix>.log`

------------------------------------------------------------------------

## Output Files

For:

    paths:
      output_dir: "results"
      prefix: "run1"

The solver generates:

    results/run1.xdmf    # Field data (if export = true)
    results/run1.h5      # Field data (if export = true)
    results/run1.csv     # Summary data with front position
    results/run1.txt     # Live progress file
    results/run1.log     # Terminal log (rank 0)

------------------------------------------------------------------------

## Mesh Requirements

Meshes must be generated in Gmsh with specific physical group tags.

### Cell Physical Groups 

Tag 1 → Resin (dimension = DIM)\
Tag 2 → Microparticles (dimension = DIM)
Tag 3 → Thermal trigger facet (dimension = DIM − 1)

The solver integrates: - dx(1) → resin domain - dx(2) → microparticle domain. Incorrect tagging will produce incorrect physics.

------------------------------------------------------------------------

## Example Meshes

Two example coarse meshes are included in the `meshes/` directory:

- A **2D triangular mesh**
- A **3D tetrahedral mesh**

Both correspond to random distributions of microparticles embedded in a resin matrix.

The geometric scale of the meshes is expressed in **microns (µm)**.  
The solver converts coordinates to SI units using the `L_unit` parameter specified in `config.yaml`.

These meshes are provided as minimal working examples to illustrate:
- Required physical group tagging
- Heterogeneous matrix/particle regions
- Proper boundary tagging for the thermal trigger

------------------------------------------------------------------------

## Boundary Conditions

The trigger temperature is enforced through a *Robin boundary condition*, rather than a Dirichlet condition. This choice avoids introducing a discontinuity and interfere with the kinetic evolution. The convection heat transfer coefficient `hc` is intentionally set to a high value so that the boundary temperature closely follows the prescribed trigger temperature while remaining numerically smooth.

Lateral facets may be either adiabatic or periodic. Periodicity, when enabled, is handled geometrically within the solver. Periodic boundary conditions are imposed geometrically (not by physical
tags). Meshes must therefore have matching lateral coordinates and be aligned
exactly in transverse directions.

------------------------------------------------------------------------

## Configuration

All simulation parameters are defined in `config.yaml`, including:

-   Domain size and dimensionality
-   Time-stepping parameters
-   Material properties
-   Kinetic model (power-law or tabulated interpolation)
-   Output control

Derived quantities (diffusivities, thermal diffusivity, Tmax, etc.) are
computed internally by `main.py`.

------------------------------------------------------------------------

## License

This repository is currently private and provided for research use.\
All rights reserved unless otherwise specified.
