from mpi4py import MPI
import argparse
import sys
import os
import time
from pathlib import Path
import numpy as np
import yaml
from dolfinx.fem import Function, Expression, functionspace, Constant, form, assemble_scalar, locate_dofs_topological
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmshio, XDMFFile
import ufl
from ufl import Measure, dot, grad, exp, lhs, rhs

# -----------------------------------------------------------------------------
# MPI / printing
# -----------------------------------------------------------------------------
comm = MPI.COMM_WORLD

def print_0(msg: str = "") -> None:
	if comm.rank == 0:
		print(msg)
		sys.stdout.flush()

class _Tee:
    """
	Class for logging. It allows us to:
        - Keep normal terminal output
        - Simultaneously write the same output to a .log file

    Used by replacing:
        sys.stdout = _Tee(sys.__stdout__, log_file)
        sys.stderr = _Tee(sys.__stderr__, log_file)
    """
    def __init__(self, *streams): # streams: typically (original_stdout, log_file)     
        self.streams = streams

    def write(self, data): # Called whenever print() writes to stdout/stderr       
        for s in self.streams:
            s.write(data)
            s.flush()  # ensure immediate write (important for live logging)

    def flush(self): # Ensures compatibility with Python's I/O expectations       
        for s in self.streams:
            s.flush()

# -----------------------------------------------------------------------------
# CLI + config load
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Run FP FEniCSx simulation from YAML config.")
parser.add_argument("--config", required=True, help="Path to config.yaml")
args = parser.parse_args()

config_path = Path(args.config).resolve()
os.chdir(config_path.parent)

with open(args.config, "r") as f:
	cfg = yaml.safe_load(f)
if not isinstance(cfg, dict):
	raise ValueError("Config must be a YAML mapping (dict).")

paths   = cfg["paths"]
domain  = cfg["domain"]
timecfg = cfg["time"]
init    = cfg["initial"]
trig    = cfg["trigger"]
chem    = cfg["chemistry"]
mat     = cfg["material"]
run     = cfg["run"]

# -----------------------------------------------------------------------------
# IO paths
# -----------------------------------------------------------------------------
export = bool(run.get("export", False))
meshpath = str(Path(paths["mesh"]).expanduser())
output_dir = Path(paths["output_dir"]).expanduser()
prefix     = paths["prefix"]
output_dir.mkdir(parents=True, exist_ok=True)
base = output_dir / prefix
log_path = str(base.with_suffix(".log"))
txt_path  = str(base.with_suffix(".txt"))
csv_path  = str(base.with_suffix(".csv"))
if export:
    xdmf_path = str(base.with_suffix(".xdmf"))

enable_log = bool(run.get("log", True))
if enable_log and comm.rank == 0:
    log_file = open(log_path, "w", buffering=1)  # line-buffered
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)

# -----------------------------------------------------------------------------
# Basic inputs
# -----------------------------------------------------------------------------
DIM      = int(domain["dim"])
L_unit   = float(domain["L_unit"])
periodic = bool(domain["periodic"])

dt     = float(timecfg["dt"])
tend   = float(timecfg["tend"])
dt_out = float(timecfg["dt_out"])
dt_exp = float(timecfg["dt_exp"])
t_trig = float(timecfg["t_trig"])

T0   = float(init["T0"])
a0   = float(init["a0"])

Ttol = float(trig["Ttol"])
Ttrig_cfg = trig.get("Ttrig", None)

loading = float(chem["loading"])

# -----------------------------------------------------------------------------
# Material parameters
# -----------------------------------------------------------------------------
kappa = float(mat["kappa"])
rho   = float(mat["rho"])
Cp    = float(mat["Cp"])
Hr    = float(mat["Hr"])
Rgas  = float(mat["R"])

Le    = float(mat["Le"])
LeP   = float(mat["LeP"])
LeC   = float(mat["LeC"])

Ta    = float(mat["Ta"])
Ddec  = float(mat["Ddec"])
hc    = float(mat["hc"])

DT  = kappa / (rho * Cp)  # [m^2/s]
Dg0 = DT / Le             # [m^2/s]
DgP = DT / LeP            # [m^2/s]
DgC = DT / LeC            # [m^2/s]

Tmax = T0 + Hr / Cp * (1.0 - a0)  # [°C]
Ttrig = Tmax if Ttrig_cfg in (None, "None") else float(Ttrig_cfg)

kin = chem["kinetics"]
kin_type = str(kin["type"]).lower()
if kin_type not in ("pola", "intrp"):
	raise ValueError(f"chemistry.kinetics.type must be 'pola' or 'intrp'; got '{kin_type}'")

if kin_type == "pola":
	A0k  = float(kin["A0"])
	A1k  = float(kin["A1"])
	Er0k = float(kin["Er0"])
	Er1k = float(kin["Er1"])
	kin_table = None
else:
	kin_table = np.asarray(kin["table"], dtype=float)
	if kin_table.ndim != 2 or kin_table.shape[1] != 3:
		raise ValueError("chemistry.kinetics.table must be an Nx3 table: [gamma, A, Er].")
	gamma_data = kin_table[:, 0]
	A_data     = kin_table[:, 1]
	Er_data    = kin_table[:, 2]

# -----------------------------------------------------------------------------
# Printout header + compact summary
# -----------------------------------------------------------------------------
textwidth = 73
print_0(f'\n{"=" * textwidth}')
print_0(f'{"FRONTAL POLYMERIZATION IN RESIN-MICROPARTICLE SYSTEMS":^{textwidth}}')
print_0(f'{"MASS TRANSPORT + AUGMENTED PHENOMELOGICAL MODEL":^{textwidth}}')
print_0(f"{'© Fabio Sozio - University of Illinois, 2025':^{textwidth}}")
print_0(f'{"=" * textwidth}\n')
print_0(f"Simulation starting on {time.strftime('%B %d, %Y at %H:%M:%S (%Z)')}\n" )

# -----------------------------------------------------------------------------
# Mesh loading and processing
# -----------------------------------------------------------------------------
print_0("\n* Loading mesh...")
mesh, cell_tags, facet_tags = gmshio.read_from_msh(meshpath+'.msh', comm, gdim=DIM)

quad_degree = 2
metadata = {"quadrature_degree": quad_degree}
dx = Measure("dx", domain=mesh, subdomain_data=cell_tags,  metadata=metadata)
ds = Measure('ds', domain=mesh, subdomain_data=facet_tags, metadata=metadata)

def assemble_meas(meas_form):
	compiled_form = form(meas_form)
	local_form = assemble_scalar(compiled_form)
	return compiled_form.mesh.comm.allreduce(local_form, op=MPI.SUM)
meas_matrix = assemble_meas(1*dx(1))
meas_particles = assemble_meas(1*dx(2))
meas_total = assemble_meas(1*dx)

x0, x1 = np.min(mesh.geometry.x[:,0]), np.max(mesh.geometry.x[:,0])
length = comm.allreduce(x1, op=MPI.MAX) - comm.allreduce(x0, op=MPI.MIN)
if DIM > 1:
	y0, y1 = np.min(mesh.geometry.x[:,1]), np.max(mesh.geometry.x[:,1])
	width_y = comm.allreduce(y1, op=MPI.MAX) - comm.allreduce(y0, op=MPI.MIN)
	widths = [width_y]
if DIM == 3:
	z0, z1 = np.min(mesh.geometry.x[:,2]), np.max(mesh.geometry.x[:,2])
	width_z = comm.allreduce(z1, op=MPI.MAX) - comm.allreduce(z0, op=MPI.MIN)
	widths.append(width_z)
	 
# -----------------------------------------------------------------------------
# Time-discretized variational problem
# -----------------------------------------------------------------------------
print_0("\n* Defining variational problem...")

if periodic and DIM > 1:
	import dolfinx_mpc

VT = functionspace(mesh, ("CG", 1))
Vg = functionspace(mesh, ("CG", 1))
Va = functionspace(mesh, ("DG", 0))
D0 = functionspace(mesh, ("DG", 0))

bcs = []

# Periodic boundary conditions
if periodic and DIM > 1:
	def periodic_bc(V, widths, DIM, bcs, atol):
		width_y = widths[0]
		mpc = dolfinx_mpc.MultiPointConstraint(V)
		def periodic_relation_y(x):
			out_x = x.copy()
			out_x[1] -= width_y
			return out_x
		if DIM == 2:
			def periodic_boundary_y(x):
				return np.isclose(x[1], width_y, atol=atol)
			mpc.create_periodic_constraint_geometrical(V, periodic_boundary_y,  periodic_relation_y, bcs)
		elif DIM == 3:
			width_z = widths[1]
			def periodic_relation_z(x):
				out_x = x.copy()
				out_x[2] -= width_z
				return out_x
			def periodic_relation_yz(x):
				out_x = x.copy()
				out_x[1] -= width_y
				out_x[2] -= width_z
				return out_x
			def periodic_boundary_y(x):
				return  np.isclose(x[1], width_y, atol=atol) & ~np.isclose(x[2], width_z, atol=atol)
			def periodic_boundary_z(x):
				return ~np.isclose(x[1], width_y, atol=atol) &  np.isclose(x[2], width_z, atol=atol)
			def periodic_boundary_yz(x):
				return  np.isclose(x[1], width_y, atol=atol) &  np.isclose(x[2], width_z, atol=atol)    
			mpc.create_periodic_constraint_geometrical(V, periodic_boundary_y,  periodic_relation_y,  bcs)
			mpc.create_periodic_constraint_geometrical(V, periodic_boundary_z,  periodic_relation_z,  bcs)
			mpc.create_periodic_constraint_geometrical(V, periodic_boundary_yz, periodic_relation_yz, bcs)
		mpc.finalize()
		V = mpc.function_space
		return mpc, V

	atol = length*1e-6
	mpc_T, VT = periodic_bc(VT, widths, DIM, bcs, atol)
	mpc_g, Vg = periodic_bc(Vg, widths, DIM, bcs, atol)

temp, gamma = ufl.TrialFunction(VT), ufl.TrialFunction(Vg)
u, w = ufl.TestFunction(VT), ufl.TestFunction(Vg)

temp0, gamma0, alpha0 = Function(VT, name="T"), Function(Vg, name="g"), Function(Va, name="a")

indicator = Function(D0, name="indicator")
indicator.x.array[:] = cell_tags.values
indicator_matrix = 2. - indicator
indicator_particles = indicator - 1.

if kin_type == "pola":
	relugamma0 = (gamma0 + abs(gamma0)) / 2.0
	A_of_g  = A0k  * relugamma0 ** A1k
	Er_of_g = Er0k * relugamma0 ** Er1k
	reactive = A_of_g * exp(-Er_of_g / Rgas / (temp0 + 273.15)) * (1.0 - alpha0) * indicator_matrix

elif kin_type == "intrp":
	arrhenius = Function(VT, name="reactive_term")
	reactive = arrhenius * (1.0 - alpha0) * indicator_matrix
	zero = np.nextafter(0.0, 1.0)

	def arrhenius_array(temp_field: Function, gamma_field: Function) -> np.ndarray:
		"""
		Build nodal Arrhenius values A(g)*exp(-E(g)/R/T) on VT nodes.
		"""
		gamma_intrp = temp_field.copy()
		gamma_intrp.interpolate(gamma_field)

		T_arr = temp_field.x.array
		g_arr = gamma_intrp.x.array
		relu_g = zero + (g_arr + np.abs(g_arr)) / 2.0

		A_arr  = 10 ** np.interp(np.log10(relu_g), np.log10(gamma_data), np.log10(A_data),  left=np.log10(zero))
		Er_arr = 10 ** np.interp(np.log10(relu_g), np.log10(gamma_data), np.log10(Er_data))

		return A_arr * np.exp(-Er_arr / Rgas / (T_arr + 273.15))

Dg_matrix    = DgC + (Dg0 - DgC) * (1.0 - alpha0) ** Ddec
Dg_particles = DgP * (1.0 - 1.0 / (1.0 + ((temp0 + 273.15) / (Ta + 273.15)) ** 100.0))
Dg = Dg_matrix * indicator_matrix + Dg_particles * indicator_particles


F1 = (
	rho * Cp * (temp - temp0) / dt * u
	+ kappa / L_unit**2 * dot(grad(temp), grad(u))
	- rho * Hr * reactive * u
) * dx

F1_conv = F1 + hc / L_unit * (temp - Ttrig) * u * ds(3)

F2 = (
	(gamma - gamma0) / dt * w
	+ Dg / L_unit**2 * dot(grad(gamma), grad(w))
) * dx

def F_LinearProblem(F, bcs, mpc):
	petscoptions = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
	if mpc is None:
		return LinearProblem(lhs(F), rhs(F), bcs=bcs, petsc_options=petscoptions)
	return dolfinx_mpc.LinearProblem(lhs(F), rhs(F), mpc, bcs=bcs, petsc_options=petscoptions)

if (not periodic) or DIM == 1:
	mpc_T, mpc_g = None, None

problem1      = F_LinearProblem(F1,      bcs, mpc_T)
problem1_conv = F_LinearProblem(F1_conv, bcs, mpc_T)
problem2      = F_LinearProblem(F2,      bcs, mpc_g)

# -----------------------------------------------------------------------------
# Initial conditions
# -----------------------------------------------------------------------------
print_0("\n* Initializing variables...")

### Initial temp T0 everywhere
temp0.x.array[:] = T0 

### Initital gamma (0 on matrix nodes)
gamma0.x.array[:] = 1.0
mesh.topology.create_connectivity(DIM,DIM)
matrix_dofs = locate_dofs_topological(Vg, mesh.topology.dim, cell_tags.find(1))
gamma0.x.array[matrix_dofs] = 0.0
correction = assemble_meas(gamma0*dx)
equiv_concentration = 7.41/loading
GC2_moles = meas_matrix * equiv_concentration
gamma0.x.array[:] = gamma0.x.array * GC2_moles / correction

### Initial alpha 0 in particles and 1 outside (Q has no ghost dofs, no need to scatter)
alpha0.interpolate(Expression(Constant(mesh,a0)*indicator_matrix, Va.element.interpolation_points()))

### Max temperature (no need to scatter)
tempMax = Function(VT, name='max temp')
tempMax.x.array[:] = T0

### Fields for exporting data
tempOut  = Function(VT,name="temp")
gammaOut = Function(Vg,name="gamma")
alphaOut = Function(Va,name="alpha")

### Export data
def export_data(file, time):
	tempOut.interpolate(temp0)
	gammaOut.interpolate(gamma0)
	alphaOut.interpolate(alpha0)
	file.write_function(tempOut, time)
	file.write_function(gammaOut, time)
	file.write_function(alphaOut, time)
	file.write_function(tempMax, time)
	file.write_function(indicator, time)

if export:
	file_results = XDMFFile(comm, xdmf_path, "w")
	file_results.write_mesh(mesh)
	export_data(file_results, 0.0)
	file_results.close()

	if comm.rank == 0:
		sep = " " * 4
		with open(csv_path, "w+") as csv_file:
			csv_header1 = (
				"Out step", f"{'Step':>7}", "Sim Time", "Split Elaps", "Tot Elapsed",
				"Front Pos", "Max Temp", "Min Temp",
			)
			csv_header2 = (
				f"{'[-]':>8}", f"{'[-]':>7}", f"{'[s]':>8}", f"{'[-]':>11}", f"{'[-]':>11}",
				f"{'[µm]':>9}", f"{'[°C]':>8}", f"{'[°C]':>8}",
			)
			csv_file.write(sep.join(csv_header1) + "\n" + sep.join(csv_header2) + "\n\n")

		with open(txt_path, "w+") as temp_file:
			temp_file.write("0\n")

# -----------------------------------------------------------------------------
# Printouts
# -----------------------------------------------------------------------------
print_0(f'\n\n{"* "*5+"SIMULATION PARAMETERS"+" *"*5 :^{textwidth}}\n')

keywidth = 23
print_0(f"{'Number of processes':<{keywidth}} : {comm.size}")
print_0("")
print_0(f"{'Time step'       :<{keywidth}} : {dt     :.2e} s")
print_0(f"{'Output time step':<{keywidth}} : {dt_out :.2e} s")
print_0(f"{'Export time step':<{keywidth}} : {dt_exp :.2e} s")
print_0(f"{'Trigger duration':<{keywidth}} : {t_trig :.2e} s")
print_0("")
print_0(f"{'Mesh dimensionality':<{keywidth}} : {DIM}D")
print_0(f"{'Domain length'      :<{keywidth}} : {length * L_unit * 1e6 :.2f} µm")
if DIM > 1:
	print_0(f"{'Domain width'   :<{keywidth}} : {width_y * L_unit * 1e6 :.2f} µm")
if DIM == 3:
	print_0(f"{'Domain depth'   :<{keywidth}} : {width_z * L_unit * 1e6 :.2f} µm")
if DIM > 1:
	print_0(f"{'Transversal periodicity':<{keywidth}} : {periodic}")
print_0("")

numwidth = len(f"{mesh.topology.index_map(DIM).size_global:,}")
print_0(f"{'Global cells':<{keywidth}} : {mesh.topology.index_map(DIM).size_global :>{numwidth},}")
print_0(f"{'   Matrix'   :<{keywidth}} : {comm.allreduce(cell_tags.find(1).shape[0], op=MPI.SUM) :>{numwidth},}")
print_0(f"{'   Particle' :<{keywidth}} : {comm.allreduce(cell_tags.find(2).shape[0], op=MPI.SUM) :>{numwidth},}")
print_0(f"{'Global nodes':<{keywidth}} : {mesh.topology.index_map(0).size_global:>{numwidth},}")
print_0(f"{'Global DOFS':<{keywidth}} : {VT.dofmap.index_map.size_global:>{numwidth},} + {Vg.dofmap.index_map.size_global:,}")
print_0("")
print_0(f"{'Initial temperature':<{keywidth}} : {T0 :.1f} °C")
print_0(f"{'Maximum adiabatic temp':<{keywidth}} : {Tmax :.1f} °C")
print_0(f"{'Trigger temperature':<{keywidth}} : {Ttrig :.1f} °C")
print_0(f"{'Initial degree of cure':<{keywidth}} : {a0 :.3f}")
print_0("")
print_0(f"{'Particle vol fraction':<{keywidth}} : {meas_particles / meas_total :.3%}")
print_0(f"{'Equiv monomer loading':<{keywidth}} : {loading:,.0f}:1")
print_0(f"{'Equiv GC2 concentration':<{keywidth}} : {equiv_concentration:.2e} mol/L")
print_0(f"{'Avg particle GC2 conc':<{keywidth}} : {GC2_moles / meas_particles:.2e} mol/L")
print_0(f"{'Max GC2 concentration':<{keywidth}} : {GC2_moles / correction:.2e} mol/L")
print_0("")

# Minimal “material block” (replaces par.display_all_parameters())
if comm.rank == 0:
	print("MATERIAL PARAMETERS")
	print(f"{'Hr':<8} = {Hr:.3e}  [J/kg]")
	print(f"{'R':<8} = {Rgas:.3e} [J/mol-K]")
	print(f"{'kappa':<8} = {kappa:.3e} [W/m-K]")
	print(f"{'rho':<8} = {rho:.3e} [kg/m^3]")
	print(f"{'Cp':<8} = {Cp:.3e} [J/kg-K]")
	print(f"{'hc':<8} = {hc:.3e} [W/m^2-K]")
	print(f"{'Le':<8} = {Le:.3e} [-]")
	print(f"{'LeP':<8} = {LeP:.3e} [-]")
	print(f"{'LeC':<8} = {LeC:.3e} [-]")
	print(f"{'Ta':<8} = {Ta:.3e} [°C]")
	print(f"{'Ddec':<8} = {Ddec:.3e} [-]")
	print("")
	print("DERIVED")
	print(f"{'DT':<8} = {DT:.3e} [m^2/s]")
	print(f"{'Dg0':<8} = {Dg0:.3e} [m^2/s]")
	print(f"{'DgP':<8} = {DgP:.3e} [m^2/s]")
	print(f"{'DgC':<8} = {DgC:.3e} [m^2/s]")
	print("")

	print("KINETICS")
	print(f"{'type':<8} = {kin_type}")
	if kin_type == "pola":
		print(f"{'A0':<8} = {A0k:.3e} [1/s]")
		print(f"{'A1':<8} = {A1k:.3e} [-]")
		print(f"{'Er0':<8} = {Er0k:.3e} [J/mol]")
		print(f"{'Er1':<8} = {Er1k:.3e} [-]")
	else:
		print(f"{'rows':<8} = {kin_table.shape[0]}")
		print(f"{'g_min':<8} = {gamma_data.min():.3e} [mol/L]")
		print(f"{'g_max':<8} = {gamma_data.max():.3e} [mol/L]")
	print("")

# -----------------------------------------------------------------------------
# Solution loop
# -----------------------------------------------------------------------------
print_0("\n* Solving (progress in .txt file and summary .csv file)...")
sep = " " * 4 # Convenience for CSV formatting
out_step = max(1, int(round(dt_out / dt)))
exp_step = max(1, int(round(dt_exp / dt)))
t, step = 0., 0
start_time = start_time_step = start_time_step_out = time.time()
front_global = np.array([0.0], dtype=float)
alpha_int = Function(Va)


while t < tend:
	t += dt
	step += 1

	# Solve linear problems (no need to scatter)
	if t < t_trig:
		solT = problem1_conv.solve()
	else:
		solT = problem1.solve()
	solg = problem2.solve()

	# Update unknowns
	temp0.x.array[:] = solT.x.array
	gamma0.x.array[:] = solg.x.array
	mntmp = comm.allreduce(np.min(temp0.x.array), op=MPI.MIN)

	# Progress file (txt)
	t_out = time.time() - start_time
	tot_elapsed_str = f"{int(t_out//3600)}h {int((t_out%3600))//60:02d}m {int(t_out%60):02d}s"
	t_split = time.time() - start_time_step
	spl_elapsed_str = f"{int(t_split//60):01d}m {int(t_split%60):02d}s {int((t_split%1)*1000):03d}ms"
	with open(txt_path, "w+") as temp_file:
		temp_file.write(f"Completed step {step}\n")
		temp_file.write(f"   Simulation time t  : {t:.3e} s\n")
		temp_file.write(f"   Split elapsed time : {spl_elapsed_str}\n")
		temp_file.write(f"   Total elapsed time : {tot_elapsed_str}\n")

	### Check for NaN values in solution
	is_nan0_local = np.isnan(temp0.x.array).any()
	is_nan1_local = np.isnan(gamma0.x.array).any()
	is_nan0_global = comm.allreduce(int(is_nan0_local), op=MPI.MAX)
	is_nan1_global = comm.allreduce(int(is_nan1_local), op=MPI.MAX)
	if is_nan0_global or is_nan1_global:
		parts = []
		if is_nan0_global: parts.append("temp field")
		if is_nan1_global: parts.append("gamma field")
		print_0("\nNaN detected in " + (" and ".join(parts)) + f".")
		print_0(f"Exiting solver at sim time t = {t:.4f} s.")
		break

	# Update Arrhenius term if using tabulated kinetics
	if kin_type == "intrp":
		arrhenius.x.array[:] = arrhenius_array(temp0, gamma0)

	# Update alpha (explicit Euler) and max temperature
	alpha0.interpolate(Expression(alpha0 + reactive * dt, Va.element.interpolation_points()))
	tempMax.x.array[:] = np.maximum(tempMax.x.array, temp0.x.array)

	# NaN check (time integration)
	is_nan_a_local = np.isnan(alpha0.x.array).any()
	is_nan_a = comm.allreduce(int(is_nan_a_local), op=MPI.MAX)
	if is_nan_a:
		print_0("\nNaN detected in alpha in at least one process.")
		print_0(f"Exiting solver at sim time t = {t:.4f} s.")
		break
	
	# Front position (based on alpha >= 0.5)
	cured_idx = np.where(alpha0.x.array >= 0.5)[0]
	if cured_idx.size > 0:
		front_local_step = np.max(alpha0.function_space.tabulate_dof_coordinates()[cured_idx, 0])
	else:
		front_local_step = 0.0
	front_global_step = comm.allreduce(front_local_step, op=MPI.MAX)
	if front_global_step < front_global[-1]: # Keep monotone front
		front_global_step = length
	front_global = np.append(front_global, front_global_step)

	# Write CSV
	if (step % out_step) == 0:
		mxtmp = comm.allreduce(np.max(temp0.x.array), op=MPI.MAX)
		if comm.rank == 0:
			t_out_split = time.time() - start_time_step_out
			spl_elapsed_out_str = f"{int(t_out_split//60):01d}m {int(t_out_split%60):02d}s"

			with open(csv_path, "a") as csv_file:
				csv_line = (
					f"{step//out_step:>8}", f"{step:>7}", f"{t:>8.4f}",
					f"{spl_elapsed_out_str:>11}", f"{tot_elapsed_str:>11}",
					f"{front_global[-1] * L_unit * 1e6:>9.1f}",
					f"{mxtmp:>8.1f}", f"{mntmp:>8.1f}",
				)
				csv_file.write(sep.join(csv_line) + "\n")

			start_time_step_out = time.time()

	# Export fields
	if export and (step % exp_step) == 0:
		file_results = XDMFFile(comm, xdmf_path, "a")
		export_data(file_results, t)
		file_results.close()
	
	# Stopping criterion
	if mntmp > T0 + Ttol:
		print_0(f'\nMinimum temperature reached {mntmp:.1f} °C.')
		print_0(f'Exiting solver at sim time t = {t:.4f} s.')
		break

	start_time_step = time.time()

# End-of-run messages
if t >= tend:
	print_0(f"\nSimulation reached end time t = {t:.4f} s.")

if export:
	print_0(f"\nResults exported to\n - {xdmf_path}\n - {csv_path}")

t_out = time.time() - start_time
elapsed_str = f"{int(t_out//3600)}h {int((t_out%3600))//60:02d}m {int(t_out%60):02d}s"
print_0(f"\nSolver elapsed time : {elapsed_str}\n")

if enable_log and comm.rank == 0:
    log_file.close()
