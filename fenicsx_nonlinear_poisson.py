
# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# 2D nonlinear Poisson equation using FEniCSx                          #
# Newton's method and PETSc SNES nonlinear solver                      #
# Manufactured solution and numerical error evaluation                #
# Adapted from Jorgen S. Dokken's FEniCSx tutorial                     #
# -------------------------------------------------------------------- #
# Source:
# https://jsdokken.com/dolfinx-tutorial/stable/chapter2/nonlinpoisson_code.html
# Tutorial license: CC BY 4.0
# https://creativecommons.org/licenses/by/4.0/
# Adaptations include revised variable names and PyVista visualization.

from dolfinx import fem , mesh
import ufl
import numpy as np
from mpi4py import MPI
from dolfinx.fem.petsc import NonlinearProblem

def q(u):
    return 1 + u**2

domain = mesh.create_unit_square(MPI.COMM_WORLD, 10 , 10)
V = fem.functionspace(domain,('Lagrange',1))
x = ufl.SpatialCoordinate(domain)
u_ufl = 1+x[0]+2*x[1]
f = -ufl.div(q(u_ufl)*ufl.grad(u_ufl))

def u_exact(x):
    return eval(str(u_ufl))

u_D = fem.Function(V)
u_D.interpolate(u_exact)
tdim = domain.topology.dim
fdim = tdim - 1
boundary_facets = mesh.locate_entities_boundary(
    domain,fdim, lambda x: np.full(x.shape[1] , True , dtype=bool))
boundary_dofs = fem.locate_dofs_topological(V,fdim,boundary_facets)
bc = fem.dirichletbc(u_D,boundary_dofs)

uh = fem.Function(V)
w = ufl.TestFunction(V)
F = q(uh)*ufl.dot(ufl.grad(uh),ufl.grad(w))* ufl.dx -f*w * ufl.dx

petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_atol": 1e-6,
    "snes_rtol": 1e-6,
    "snes_monitor": None,
    "ksp_error_if_not_converged": True,
    "ksp_type": "gmres",
    "ksp_rtol": 1e-8,
    "ksp_monitor": None,
    "pc_type": "hypre",
    "pc_hypre_type": "boomeramg",
    "pc_hypre_boomeramg_max_iter": 1,
    "pc_hypre_boomeramg_cycle_type": "v",
}
problem = NonlinearProblem(
    F,
    uh,
    bcs=[bc],
    petsc_options=petsc_options,
    petsc_options_prefix="nonlinpoisson",  
)
problem.solve()
converged = problem.solver.getConvergedReason()
num_iter = problem.solver.getIterationNumber()
assert converged > 0 , f'solver did not converged because of {converged}.'
print(
    f'solver conveged after {num_iter} iteration with converged reason {converged}.'
)

# Errors
# :: L2 error
V_ex = fem.functionspace(domain , ('Lagrange' ,2))
u_ex = fem.Function(V_ex)
u_ex.interpolate(u_exact)
error_local = fem.assemble_scalar(fem.form(ufl.dot(u_ex-uh,u_ex-uh)*ufl.dx))
error_L2 = np.sqrt(domain.comm.allreduce(error_local,op=MPI.SUM))
if domain.comm.rank ==0:
    print(f'L2 error is : {error_L2:.2e}')
# :: L_inf error (Compute values at mesh vertices)
error_max = domain.comm.allreduce(np.max(np.abs(uh.x.array - u_D.x.array)) , op=MPI.MAX)
if domain.comm.rank ==0:
    print(f'L_inf error (Error_max) is : {error_max:.2e}')
    

import pyvista
pyvista.OFF_SCREEN = True
from dolfinx import plot

# Convert mesh to VTK format
topology, cell_types, geometry = plot.vtk_mesh(V)
grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)

# Prepare exact solution in P1 for visualization
u_exact_vis = fem.Function(V)
u_exact_vis.interpolate(u_exact)

# Add both fields to the same grid
grid.point_data["u_h"] = uh.x.array.real
grid.point_data["u_exact"] = u_exact_vis.x.array.real

# Create a single plotter with 1 row, 2 columns
plotter = pyvista.Plotter(shape=(1, 2), window_size=(1200, 500))

# --- Left subplot: Numerical solution ---
plotter.subplot(0, 0)
plotter.add_mesh(grid, scalars="u_h", show_edges=False)
plotter.add_text("Numerical solution", font_size=12)

# --- Right subplot: Exact solution ---
plotter.subplot(0, 1)
plotter.add_mesh(grid, scalars="u_exact", show_edges=False)
plotter.add_text("Exact solution", font_size=12)

# Show or save
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    plotter.screenshot("comparison_u_h_vs_u_exact.png")

