import numpy as np
import matplotlib.pyplot as plt
import matplotlib.collections as mc


#Note that this code assumes a square block of material and
#==================
#Inputs
#=================

#Dimensions and Mesh

Lx, Ly = 3, 10      # domain size [m]
nx, ny = 12, 40     # subdivisions/ mesh divisions in x and y

#surface load
x_min, x_max = 1.0, 2.0   # start and stop point of loading along the top boundary
p_surf_load = 0      # applied pressure [Pa]


# Heat

# Material properties
rho_c = 167360.0      # J/m³/K
lambda_T = 836.6      # J/day/m/K

T0_ref = 10        # reference temperature [°C]
dT_surf = 50.0      # top Dirichlet temperature increment [°C] (change from ref, not actual temp)

# Mechanics (plane strain)
E = 3.0e7           # Young's modulus [Pa]
nu = 0.4           # Poisson's ratio
alphaB = 1.0        # Biot coefficient
beta_s = .9e-6     # solid thermal expansion [1/K]


# Flow (units consistent with days)
S_p = 1.0e-4          # storage coefficient [Pa^-1]
K_perm = 4.0e-6     # permeability-like [m^2/day/Pa]
mu_visc = 1.0       # viscosity (aligned units)


p_surf = 1000      # reference pressure [Pa] (match to applied load for better plots)

#Time steps
# (delta t, number of steps) where t is in days
time_blocks = [
    (0.01, 10),
    (0.10, 9),
    (1, 100),
    (10, 90)
]
theta = 0.875

snapshot_times = [.01, 10, 1000]

#====================================================
#Make inputs into usable values (utility functions)
#====================================================

# nodes: (x, y) divides given region into squares (easy since space is known to be rectangular)
x = np.linspace(0.0, Lx, nx + 1)
y = np.linspace(0.0, Ly, ny + 1)
nodes = np.array([[xi, yi] for yi in y for xi in x], dtype=float)
Nn = nodes.shape[0]

# triangles: two per rectangle cell
conn = []
for j in range(ny):
    for i in range(nx):
        n1 = j * (nx + 1) + i
        n2 = n1 + 1
        n3 = n1 + (nx + 1)
        n4 = n3 + 1
        # split into two triangles (consistent orientation)
        conn.append([n1, n2, n4])
        conn.append([n1, n4, n3])
conn = np.array(conn, dtype=int)
Ne = conn.shape[0]

#k_over_mu creation
k_over_mu = K_perm / mu_visc


# Boundary node sets
tol = 1e-12  #numerical tolerance
bottom_nodes = np.where(np.abs(nodes[:, 1] - 0.0) < tol)[0]
top_nodes    = np.where(np.abs(nodes[:, 1] - Ly) < tol)[0]
left_nodes   = np.where(np.abs(nodes[:, 0] - 0.0) < tol)[0]
right_nodes  = np.where(np.abs(nodes[:, 0] - Lx) < tol)[0]

#pick out which top nodes are loaded
loaded_top_nodes = [n for n in top_nodes if x_min <= nodes[n,0] <= x_max]
loaded_top_nodes = np.array(loaded_top_nodes)
loaded_top_nodes = loaded_top_nodes[np.argsort(nodes[loaded_top_nodes,0])]
# Build edge list for loaded region
loaded_edges = [(loaded_top_nodes[i], loaded_top_nodes[i+1])
                for i in range(len(loaded_top_nodes)-1)]

def surface_pressure_load(edge_nodes, pressure_value):
    """
    Equivalent nodal forces for uniform vertical surface pressure (downward positive).
    edge_nodes: indices [n1, n2] on the boundary edge
    pressure_value: Pa
    """
    coords = nodes[edge_nodes]
    x1,y1 = coords[0]; x2,y2 = coords[1]
    Le = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    # vertical forces only on uy DOFs
    f_edge = np.array([0.0, -pressure_value*Le/2.0,
                       0.0, -pressure_value*Le/2.0])
    return f_edge


#========
#Triangle functions
#==========

def tri_area_and_gradN(coords):
    """
    Given triangle node coordinates (3x2):
    - A: area
    - B_grad: 2x3 matrix of shape function gradients (dN/dx; dN/dy)
    """
    x1, y1 = coords[0]; x2, y2 = coords[1]; x3, y3 = coords[2]
    A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    b1, c1 = y2 - y3, x3 - x2
    b2, c2 = y3 - y1, x1 - x3
    b3, c3 = y1 - y2, x2 - x1
    B_grad = (1.0 / (2.0 * A)) * np.array([[b1, b2, b3],
                                           [c1, c2, c3]])
    return A, B_grad

def tri_Bu_plane_strain(coords):
    """
    B_u (3x6) strain-displacement for linear triangle, plane strain.
    DOF per element: [u1x, u1y, u2x, u2y, u3x, u3y]
    """
    A, B_grad = tri_area_and_gradN(coords)
    dNdx = B_grad[0, :]
    dNdy = B_grad[1, :]

    B = np.zeros((3, 6))
    B[0, 0::2] = dNdx  # ε_xx
    B[1, 1::2] = dNdy  # ε_yy
    B[2, 0::2] = dNdy  # γ_xy
    B[2, 1::2] = dNdx
    return A, B

def D_plane_strain(E, nu):
    """
    Plane strain elasticity matrix D (3x3) with [ε_xx, ε_yy, γ_xy].
    """
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D = c * np.array([
        [1.0 - nu,     nu,           0.0],
        [    nu,   1.0 - nu,         0.0],
        [   0.0,       0.0,  0.5 - nu]
    ])
    return D

#=========================
#local heat and assembly funcs
#=========================

def local_heat_mats(coords):
    """
    For linear triangle:
    - H_T = rho_c * A/12 [[2,1,1],[1,2,1],[1,1,2]]
    - K_TT = lambda_T * (∇N)^T (∇N) * A
    """
    A, B_grad = tri_area_and_gradN(coords)
    M = (A / 12.0) * np.array([[2.0, 1.0, 1.0],
                               [1.0, 2.0, 1.0],
                               [1.0, 1.0, 2.0]])
    H_T  = rho_c   * M
    K_TT = lambda_T * (B_grad.T @ B_grad) * A
    return H_T, K_TT

def assemble_heat():
    H_T = np.zeros((Nn, Nn))
    K_TT = np.zeros((Nn, Nn))
    for e in range(Ne):
        edofs = conn[e]
        coords = nodes[edofs]
        He, Ke = local_heat_mats(coords)
        for a in range(3):
            A_gl = edofs[a]
            for b in range(3):
                B_gl = edofs[b]
                H_T[A_gl, B_gl]  += He[a, b]
                K_TT[A_gl, B_gl] += Ke[a, b]
    return H_T, K_TT

def apply_dirichlet(A, b, dofs, vals):
    for dof, val in zip(dofs, vals):
        b[:] -= A[:, dof] * val
        A[dof, :] = 0.0
        A[:, dof] = 0.0
        A[dof, dof] = 1.0
        b[dof] = val

#=================
#Heat Solve
#===============

def solve_heat():
    H_T, K_TT = assemble_heat()

    Tn = np.full(Nn, T0_ref)
    nsteps_total = sum(n for _, n in time_blocks)
    times = np.zeros(nsteps_total + 1)
    Thist = np.zeros((nsteps_total + 1, Nn))
    times[0] = 0.0
    Thist[0] = Tn

    t = 0.0
    istep = 0
    for dt, nsteps in time_blocks:
        for _ in range(nsteps):
            A = H_T / dt + theta * K_TT
            B = H_T / dt - (1.0 - theta) * K_TT
            rhs = B @ Tn

            A_mod = A.copy()
            rhs_mod = rhs.copy()

            # Dirichlet at top: T = T0_ref + dT_surf
            apply_dirichlet(A_mod, rhs_mod, top_nodes.tolist(), [T0_ref + dT_surf] * len(top_nodes))

            Tnp1 = np.linalg.solve(A_mod, rhs_mod)

            t += dt
            istep += 1
            times[istep] = t
            Thist[istep] = Tnp1
            Tn = Tnp1
    return times, Thist

#===============================
#thermoelastic + hydroilc
#==========================

def tri_gauss_points(coords):
    """
    Return 3-point Gauss quadrature for a triangle:
    - pts: list of (x,y)
    - wts: list of weights (each = A/3)
    - bary: corresponding barycentric coordinates (l1,l2,l3) at each point
    """
    x1,y1 = coords[0]; x2,y2 = coords[1]; x3,y3 = coords[2]
    A = 0.5 * ((x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1))
    bary = [(1.0/6.0, 1.0/6.0, 2.0/3.0),
            (1.0/6.0, 2.0/3.0, 1.0/6.0),
            (2.0/3.0, 1.0/6.0, 1.0/6.0)]
    pts  = []
    for l1, l2, l3 in bary:
        x = l1*x1 + l2*x2 + l3*x3
        y = l1*y1 + l2*y2 + l3*y3
        pts.append((x, y))
    wts = [abs(A)/3.0, abs(A)/3.0, abs(A)/3.0]
    return pts, wts, bary

def local_mech_flow_mats(coords):
    """
    3-point Gauss quadrature version for local (u, p) matrices:
      - K_uu^e = ∫ B_u^T D B_u dΩ  (exact with linear triangle)
      - H_p^e  = ∫ N^T S_p N dΩ    (integrated with 3-point Gauss)
      - K_pp^e = ∫ (∇N)^T (k/μ) (∇N) dΩ (exact with linear triangle)
      - Q^e    = ∫ N^T α_B (ε_v operator on u_dot) dΩ (3-point Gauss)
    Plane strain elasticity is assumed.
    """
    # Mechanics: stiffness (exact for linear triangle with constant B_u)
    A, B_u = tri_Bu_plane_strain(coords)
    D = D_plane_strain(E, nu)
    K_uu_e = (B_u.T @ D @ B_u) * abs(A)

    # Flow: conductivity (exact for linear triangle with constant ∇N)
    _, B_grad = tri_area_and_gradN(coords)  # 2x3
    K_pp_e = k_over_mu * (B_grad.T @ B_grad) * abs(A)

    # 3-point Gauss for H_p (storage) and Q (capacity coupling)
    H_p_e = np.zeros((3, 3))
    Q_e   = np.zeros((3, 6))

    # Volumetric strain operator on u: ε_v = ε_xx + ε_yy
    Gv = B_u[0, :] + B_u[1, :]  # 1x6

    pts, wts, bary = tri_gauss_points(coords)
    for (x, y), w, (l1, l2, l3) in zip(pts, wts, bary):
        N = np.array([l1, l2, l3])  # shape functions at Gauss point

        # H_p contribution: S_p * (N_i N_j) * w
        H_p_e += S_p * np.outer(N, N) * w

        # Q contribution: α_B * N_i * Gv * w
        # For each i, add a row vector proportional to Gv
        for i in range(3):
            Q_e[i, :] += alphaB * N[i] * Gv * w

    return K_uu_e, Q_e, H_p_e, K_pp_e

def local_thermal_force(coords, T_field_elem):
    """
    Equivalent nodal forces due to ε^T = [β_s ΔT, β_s ΔT, 0]^T (plane strain).
    f_th^e = ∫ B_u^T D ε^T dΩ with element-average ΔT.
    """
    A, B_u = tri_Bu_plane_strain(coords)
    D = D_plane_strain(E, nu)

    dT_elem = np.mean(T_field_elem - T0_ref)
    epsT = np.array([beta_s * dT_elem, beta_s * dT_elem, 0.0])
    f_e = (B_u.T @ (D @ epsT)) * A  # 6-vector
    return f_e

def assemble_up_matrices_and_force(T_field):
    """
    Assemble global C, K and F for (u, p).
    DOFs:
      - u: 2 per node → total 2*Nn
      - p: 1 per node → total Nn
    C = [[ 0,   0],
         [ Q,  H_p]]
    K = [[K_uu,   -Q^T],
         [  0,     K_pp]]
    """
    ndof_u = 2 * Nn
    ndof_p = Nn
    n_tot = ndof_u + ndof_p

    C = np.zeros((n_tot, n_tot))
    K = np.zeros((n_tot, n_tot))
    F = np.zeros(n_tot)

    def u_dofs_of_nodes(edofs):
        return np.array([2*edofs[0], 2*edofs[0]+1,
                         2*edofs[1], 2*edofs[1]+1,
                         2*edofs[2], 2*edofs[2]+1], dtype=int)
    def p_dofs_of_nodes(edofs):
        return edofs

    for e in range(Ne):
        edofs_nodes = conn[e]
        coords = nodes[edofs_nodes]

        K_uu_e, Q_e, H_p_e, K_pp_e = local_mech_flow_mats(coords)
        T_elem = T_field[edofs_nodes]
        f_u_e = local_thermal_force(coords, T_elem)

        u_edofs = u_dofs_of_nodes(edofs_nodes)
        p_edofs = p_dofs_of_nodes(edofs_nodes)

        # K[u,u]
        for a in range(6):
            A_gl = u_edofs[a]
            for b in range(6):
                B_gl = u_edofs[b]
                K[A_gl, B_gl] += K_uu_e[a, b]

        # K[u,p] = -Q^T
        for a in range(6):
            A_gl = u_edofs[a]
            for b in range(3):
                B_gl = ndof_u + p_edofs[b]
                K[A_gl, B_gl] += -Q_e[b, a]

        # K[p,p]
        for a in range(3):
            A_gl = ndof_u + p_edofs[a]
            for b in range(3):
                B_gl = ndof_u + p_edofs[b]
                K[A_gl, B_gl] += K_pp_e[a, b]

        # C[p,u] = Q
        for a in range(3):
            A_gl = ndof_u + p_edofs[a]
            for b in range(6):
                B_gl = u_edofs[b]
                C[A_gl, B_gl] += Q_e[a, b]

        # C[p,p] = H_p
        for a in range(3):
            A_gl = ndof_u + p_edofs[a]
            for b in range(3):
                B_gl = ndof_u + p_edofs[b]
                C[A_gl, B_gl] += H_p_e[a, b]

        # F[u]
        for a in range(6):
            F[u_edofs[a]] += f_u_e[a]

    if p_surf_load != 0.0:
        for (n1, n2) in loaded_edges:
            f_edge = surface_pressure_load([n1, n2], p_surf_load)
            u_edofs_edge = [2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
            for a in range(4):
                F[u_edofs_edge[a]] += f_edge[a]

    return C, K, F

def solve_consolidation(times, Thist):
    """
    Solve C Xdot + K X = F(T) with θ-method.
    X = [u; p], u has 2 DOFs per node, p 1 DOF per node.
    BCs:
      - u fixed at bottom edge: ux=0, uy=0
      - p drained at top edge: p=0
    """
    ndof_u = 2 * Nn
    ndof_p = Nn
    n_tot = ndof_u + ndof_p

    Xn = np.zeros(n_tot)

    nsteps_total = len(times) - 1
    X_hist = np.zeros((nsteps_total + 1, n_tot))
    X_hist[0] = Xn

    # DOFs for BCs
    u_dofs_bottom = []
    for n in bottom_nodes:
        u_dofs_bottom.extend([2*n, 2*n+1])
    p_dofs_top = (ndof_u + top_nodes).tolist()

    for istep in range(nsteps_total):
        dt = times[istep + 1] - times[istep]
        Tn   = Thist[istep]
        Tnp1 = Thist[istep + 1]

        Cn, Kn, Fn = assemble_up_matrices_and_force(Tn)
        Cnp1, Knp1, Fnp1 = assemble_up_matrices_and_force(Tnp1)

        # Capacity taken at tn (could average if desired)
        C = Cn
        K_theta = theta * Knp1 + (1.0 - theta) * Kn
        F_theta = theta * Fnp1 + (1.0 - theta) * Fn

        A = C / dt + K_theta
        B = C / dt
        rhs = B @ Xn + F_theta

        A_mod = A.copy()
        rhs_mod = rhs.copy()
        apply_dirichlet(A_mod, rhs_mod, u_dofs_bottom, [0.0] * len(u_dofs_bottom))
        apply_dirichlet(A_mod, rhs_mod, p_dofs_top,   [0.0] * len(p_dofs_top))

        Xnp1 = np.linalg.solve(A_mod, rhs_mod)

        X_hist[istep + 1] = Xnp1
        Xn = Xnp1

    u_hist = X_hist[:, :ndof_u].reshape(nsteps_total + 1, Nn, 2)  # (t, node, [ux, uy])
    p_hist = X_hist[:, ndof_u:]                                   # (t, node)
    return u_hist, p_hist



#==============
#MESH visualization
#===============

def plot_mesh():
    fig, ax = plt.subplots()

    # draw all triangles
    lines = []
    for tri in conn:
        coords = nodes[tri]
        coords = np.vstack([coords, coords[0]])  # close the triangle
        lines.append(coords)
    lc = mc.LineCollection(lines, colors='k', linewidths=0.5)
    ax.add_collection(lc)

    # overlay boundary nodes
    ax.scatter(nodes[top_nodes,0],    nodes[top_nodes,1],    c='r', s=20, label='top')
    ax.scatter(nodes[bottom_nodes,0], nodes[bottom_nodes,1], c='b', s=20, label='bottom')
    ax.scatter(nodes[left_nodes,0],   nodes[left_nodes,1],   c='g', s=20, label='left')
    ax.scatter(nodes[right_nodes,0],  nodes[right_nodes,1],  c='m', s=20, label='right')

    # highlight loaded region edges
    if len(loaded_edges) > 0:
        load_lines = []
        for (n1, n2) in loaded_edges:
            coords = nodes[[n1, n2]]
            load_lines.append(coords)
        lc_load = mc.LineCollection(load_lines, colors='orange', linewidths=2.5, label='loaded region')
        ax.add_collection(lc_load)

    ax.set_aspect('equal')
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Triangular FEM mesh with boundary nodes and loaded region")
    ax.legend()
    plt.show()



#============
#run and results
#===============

if __name__ == "__main__":

    #plot mesh
    plot_mesh()

    # Stage 1: heat
    times, Thist = solve_heat()

    # Stage 2: consolidation (u, p)
    u_hist, p_hist = solve_consolidation(times, Thist)

    # Sample nodes along mid-x vertical line (more points)
    mid_x = Lx * 0.5
    near_mid = np.where(np.abs(nodes[:, 0] - mid_x) < (Lx / nx) * 0.51)[0]
    near_mid = near_mid[np.argsort(nodes[near_mid, 1])]

    # pick 10 evenly spaced nodes along the column
    sample_nodes = near_mid[np.linspace(0, len(near_mid) - 1, 10, dtype=int)]

    # also add a second vertical line at quarter width
    quarter_x = Lx * 0.25
    near_quarter = np.where(np.abs(nodes[:, 0] - quarter_x) < (Lx / nx) * 0.51)[0]
    near_quarter = near_quarter[np.argsort(nodes[near_quarter, 1])]
    sample_nodes = np.concatenate([sample_nodes, near_quarter[np.linspace(0, len(near_quarter) - 1, 5, dtype=int)]])

    # Temperature vs time
    mask = times >= 1.0
    plt.figure()
    for nid in sample_nodes:
        plt.plot(times[mask], Thist[mask, nid], label=f"node {nid} (y={nodes[nid, 1]:.2f})")
    plt.xscale("log")
    plt.xlabel("t (days)")
    plt.ylabel("T (°C)")
    plt.title("Temperature vs time at sample nodes (starting at day 1)")
    plt.legend()

    # Vertical displacement vs time (uy; plot -uy for downward pos.)
    plt.figure()
    plt.figure()
    for nid in sample_nodes:
        plt.plot(times[mask], Thist[mask, nid], label=f"node {nid} (y={nodes[nid, 1]:.2f})")
    plt.xscale("log")
    plt.xlabel("t (days)")
    plt.ylabel("uy (relative units)")
    plt.title("Vertical displacement vs time at sample nodes")
    plt.legend()

    # Pore pressure vs time (normalized), exclude drained top
    plt.figure()
    for nid in sample_nodes:
        plt.plot(times[mask], Thist[mask, nid], label=f"node {nid} (y={nodes[nid, 1]:.2f})")
    plt.xscale("log")
    plt.xlabel("t (days)")
    plt.ylabel("p / p_surf")
    plt.title("Pore pressure vs time at sample nodes")
    plt.legend()

    plt.tight_layout()
    plt.show()

def plot_field_snapshots(times, Thist, u_hist, p_hist, snapshot_times, scale=50.0):

    # find nearest time indices
    idxs = [np.argmin(np.abs(times - t)) for t in snapshot_times]

    for idx, t in zip(idxs, snapshot_times):
        T_field = Thist[idx]
        u_field = u_hist[idx]
        p_field = p_hist[idx]

        fig, axs = plt.subplots(1, 3, figsize=(15,5))

        # Temperature contour
        tri = axs[0].tripcolor(nodes[:,0], nodes[:,1], conn, T_field,
                               shading='flat', cmap='hot')
        axs[0].set_title(f"Temperature at t={t:.2f} days")
        axs[0].set_aspect('equal')
        fig.colorbar(tri, ax=axs[0])

        # Pore pressure contour
        tri = axs[1].tripcolor(nodes[:,0], nodes[:,1], conn, p_field,
                               shading='flat', cmap='viridis')
        axs[1].set_title(f"Pore pressure at t={t:.2f} days")
        axs[1].set_aspect('equal')
        fig.colorbar(tri, ax=axs[1])

        # Deformed mesh plot
        deformed_nodes = nodes + scale * u_field
        lines = []
        for tri_nodes in conn:
            coords = deformed_nodes[tri_nodes]
            coords = np.vstack([coords, coords[0]])
            lines.append(coords)
        lc = mc.LineCollection(lines, colors='k', linewidths=0.5)
        axs[2].add_collection(lc)
        axs[2].set_title(f"Deformed mesh at t={t:.2f} days (scale={scale})")
        axs[2].set_aspect('equal')
        axs[2].set_xlim(nodes[:,0].min(), nodes[:,0].max())
        axs[2].set_ylim(nodes[:,1].min(), nodes[:,1].max())

        plt.tight_layout()
        plt.show()



plot_field_snapshots(times, Thist, u_hist, p_hist, snapshot_times, scale=50.0)
