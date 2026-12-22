# FEniCSx-Nonlinear-Poisson-Equation
FEniCSx implementation of a 2D nonlinear Poisson equation using Newton's method and PETSc SNES, with manufactured-solution verification, L2 and maximum nodal error evaluation, and PyVista visualization.
# Nonlinear Poisson Equation Using FEniCSx

## Overview

This repository presents an educational implementation of the
two-dimensional nonlinear Poisson equation using the finite
element method (FEM) in FEniCSx.

The implementation is adapted from the FEniCSx tutorial
by Jørgen S. Dokken and extended with PyVista visualization.

## Problem Configuration

- Domain: Two-dimensional unit square
- Mesh resolution: 10 x 10
- Finite element space: First-order Lagrange (P1)
- Boundary conditions: Dirichlet
- Nonlinear coefficient: q(u) = 1 + u²
- Manufactured solution: u(x,y) = 1 + x + 2y

## Numerical Features

- Nonlinear variational formulation using UFL
- Manufactured solution using symbolic differentiation
- Newton's method
- PETSc SNES nonlinear solver
- GMRES linear solver
- HYPRE BoomerAMG preconditioner
- Nonlinear solver convergence monitoring
- L2 error computation
- Maximum nodal error computation
- Numerical and exact solution visualization using PyVista

## Requirements

- Python
- FEniCSx (DOLFINx with PETSc SNES support)
- UFL
- NumPy
- MPI4Py
- PETSc with HYPRE
- PyVista

## How to Run

Execute the script in a compatible FEniCSx environment:

```bash
python fenicsx_nonlinear_poisson.py
```

## Output

- Number of nonlinear solver iterations
- Solver convergence status
- L2 error
- Maximum nodal error
- Side-by-side numerical and exact solution visualization

The visualization is saved as:

`comparison_u_h_vs_u_exact.png`

For visualization, running the script with a single MPI process
is recommended.

## References and Attribution

Dokken, J. S. (2023). The FEniCSx Tutorial.
Chapter 2: A Nonlinear Poisson Equation — Implementation.

https://jsdokken.com/dolfinx-tutorial/stable/chapter2/nonlinpoisson_code.html

The original tutorial content is licensed under the Creative
Commons Attribution 4.0 International License (CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

This adaptation includes revised variable names and additional
PyVista visualization for comparing the numerical and exact solutions.

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
Email: mxr861@case.edu
