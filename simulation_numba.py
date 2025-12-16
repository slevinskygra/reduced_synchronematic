#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import matplotlib as mpl
import numpy as np
import argparse, time
# Numba optional acceleration
try:
    from numba import njit, prange, atomic
    _NUMBA_OK = True
except Exception:
    _NUMBA_OK = False
import matplotlib.pyplot as plt
from matplotlib import animation
# ------------------Square lattice initialization (Supplementary simulations)------------------
def square_lattice_positions(N, L):
    """
    Place N particles on a square lattice in a box of length L.
    Returns an (N,2) array of positions.
    """
    n_side = int(np.ceil(np.sqrt(N)))
    spacing = L / n_side
    xs = np.linspace(spacing/2, L - spacing/2, n_side)
    ys = np.linspace(spacing/2, L - spacing/2, n_side)
    grid = np.array(np.meshgrid(xs, ys)).T.reshape(-1, 2)
    return grid[:N]

# ------------------ Periodic Boundary Conditions ------------------
def minimal_image(vec, box):
    return vec - np.round(vec / box) * box

# ------------------ Wrap angle to avoid discontinuities ------------------
def wrap_angle(ang):
    return (ang + np.pi) % (2*np.pi) - np.pi

# ------------------ Random initialisation ------------------
def initialize_positions(N, L, a=1.0, eps=0.01, max_tries=200000, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    dmin2 = (2*a + eps)**2
    positions, tries = [], 0
    while len(positions) < N and tries < max_tries:
        cand = rng.uniform(0, L, size=2)
        ok = True
        for p in positions:
            d = cand - p
            d -= np.round(d / L) * L
            if d[0]*d[0] + d[1]*d[1] < dmin2:
                ok = False; break
        if ok:
            positions.append(cand)
        tries += 1
    if len(positions) < N:
        raise RuntimeError("Could not place all particles with given dmin; lower rho or increase L.")
    return np.array(positions)

# ------------------ Kernels & coefficients (unchanged) ------------------
K_phi = 1.0   #phase interaction strength
K_chi = 1.0   #angle interaction strength
K_pos = 0.0   #no position interaction
# Phase interaction in case NUMBA is not installed:
# Phase interaction from the paper
def F_phi(dphi, psia, psib):
    dp = np.asarray(dphi)
    c1, c3 = np.cos(dp), np.cos(3*dp)
    s1, s3     = np.sin(dp), np.sin(3*dp)
    psia = np.asarray(psia); psib = np.asarray(psib)
    c_minus = np.cos(psia - psib)
    c_plus  = np.cos(psia + psib)
    base = (1.46038*c1 - 0.39032*c3 + 1.03477*s1+0.156147*s3)
    return c_minus*base + c_plus*base

#Angle interaction from the paper
def F_psi(dphi, psia, psib):
    dp = np.asarray(dphi)
    c1,c3 = np.cos(dp), np.cos(3*dp)
    s1,s3  = np.sin(dp), np.sin(3*dp)
    psia = np.asarray(psia); psib = np.asarray(psib)
    s_minus = np.sin(psia - psib)
    s_plus  = np.sin(psia + psib)
    base = (-2.67549*c1 + 1.50442*c3 + 0.111*s1+0.679667*s3)
    return s_minus*base + s_plus*base


#This handles phase/angle dependent repulsion/attraction, but is not used in the paper. 
#-------------------------------------
#-------------------------------------
a0, a1, a2, a3 = 0.0, 0.0, 0.0, 0.0
b1, b2, b3     = 0.0, 0.0, 0.0
def U_parallel_kernel(dphi, dpsi):
    return a0 + a1*np.cos(dphi) + a2*np.cos(dphi)*np.cos(dpsi) + a3*np.cos(2.0*dphi)
def U_perp_kernel(dphi, dpsi):
    return b1*np.sin(dphi) + b2*np.sin(dphi)*np.cos(dpsi) + b3*np.sin(dpsi)

# -------- WCA (unused)  --------
a_particle = 1.0
sigma = (2.0 * a_particle) / np.power(2.0, 1.0/6.0)  # r_c = 2^(1/6)*sigma = 2a
rc = np.power(2.0, 1.0/6.0) * sigma
eps_wca = 0.0
mu_wca  = 0.0
F_clip  = 20.0
def wca_force(r, rhat):
    inv_r = 1.0 / np.maximum(r, 1e-12)
    sr = sigma * inv_r
    sr6  = sr**6
    sr12 = sr6**2
    mag = 24.0*eps_wca * (2.0*sr12 - sr6) * inv_r
    mag = np.clip(mag, -F_clip, F_clip)
    return mag[:,None] * rhat
#-------------------------------------
#-------------------------------------


# ------------------ CLI ------------------
ap = argparse.ArgumentParser(description="Swarmalator reduced model (neighbor list + cutoff, same ops)")
ap.add_argument("--seed", type=int, default=12345)
ap.add_argument("--D_r", type=float, default=0.0, help="rotational diffusion [1/time]")
ap.add_argument("--rho", type=float, default=0.18, help="areal packing fraction")
ap.add_argument("--r_cut_hydro", type=float, default=50.0, help="hydro cutoff for 1/r^3 (0 = all pairs)")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
D_r  = args.D_r
rho  = args.rho

# ------------------ Simulation parameters (unchanged) ------------------
N = 1600
L = float(np.sqrt(N*np.pi*a_particle*a_particle/rho))
print("system size", L)
dt = 0.1
steps = 8000
sample_every = 10
soft2 = 0.0 # No soft part of the potential

# ------------------ Init state (unchanged) ------------------
# Initial phases and oscillation angles are drawn from a random distribution
x   = initialize_positions(N, L, a=a_particle, eps=0.01, rng=rng)
print("#######Simulation initialised#######")
phi = rng.uniform(-np.pi, np.pi, size=N)
chi = rng.uniform(-np.pi, np.pi, size=N)
omegas = np.zeros(N)

frames, frame_times = [], []
R_phase_list, S_chi_list = [], []

# ------------------ Static neighbor list (with mu_ij precomputed) ------------------
t0 = time.time()
rij_full = x[None,:,:] - x[:,None,:]
rij_full = minimal_image(rij_full, L)
dij2_full = (rij_full**2).sum(axis=2)
np.fill_diagonal(dij2_full, np.inf)
dij_full  = np.sqrt(dij2_full)

# Apply cutoff if requested
if args.r_cut_hydro and args.r_cut_hydro > 0.0:
    mask_pairs = (dij_full <= args.r_cut_hydro)
else:
    mask_pairs = np.isfinite(dij_full)  # all off-diagonals

# Build i<j list (each unordered pair once)
ii, jj = np.nonzero(mask_pairs)
keep = ii < jj
idx_i = ii[keep]
idx_j = jj[keep]
M = idx_i.size

# Geom per-pair (static)
r_vec = rij_full[idx_i, idx_j]            # (M,2)
r     = dij_full[idx_i, idx_j]            # (M,)
rhat  = r_vec / r[:,None]                  # (M,2)
that  = np.empty_like(rhat); that[:,0] = -rhat[:,1]; that[:,1] = rhat[:,0]
mu_ij = np.arctan2(r_vec[:,1], r_vec[:,0]) # (M,) — exactly your atan2, but only for neighbors

inv_d3 = (r*r + soft2)**(-1.5)
inv_d4 = (r*r + soft2)**(-2.0)
t1 = time.time()
print(f"Neighbor list built: M={M} pairs in {t1-t0:.3f}s (r_cut_hydro={args.r_cut_hydro})")


# ------------------ Numba accelerated pair accumulation ------------------
try:
    _NUMBA_OK
except NameError:
    _NUMBA_OK = False
#Numba implementation of phase and angle interaction functions
if _NUMBA_OK:
    @njit(parallel=True, fastmath=True)
    def _pair_accumulate_numba(di, dj, mu_ij, inv_d3, phi, chi, K_phi, K_chi):
        N = phi.shape[0]
        dphi_dt = np.zeros(N, dtype=np.float64)
        dchi_dt = np.zeros(N, dtype=np.float64)
        M = di.shape[0]
        for k in prange(M):
            i = di[k]; j = dj[k]
            dphi_ij = phi[j] - phi[i]
            psi_i   = chi[i] - mu_ij[k]
            psi_j   = chi[j] - mu_ij[k]

            c1 = np.cos(dphi_ij); c3 = np.cos(3.0*dphi_ij)
            s1 = np.sin(dphi_ij); s3 = np.sin(3.0*dphi_ij)
            cm = np.cos(psi_i - psi_j); cp = np.cos(psi_i + psi_j)
            sm = np.sin(psi_i - psi_j); sp = np.sin(psi_i + psi_j)

            base_phi = (1.46038*c1 - 0.39032*c3 + 1.03477*s1+0.156147*s3)
            base_psi = (-2.67549*c1 + 1.50442*c3 +0.111*s1+0.679667*s3)

            Hphi_ij = (cm + cp) * base_phi
            base_phi_ji = (1.46038*np.cos(-dphi_ij) - 0.39032*np.cos(-3.0*dphi_ij) + 1.03477*np.sin(-dphi_ij))
            Hphi_ji = (np.cos(-(psi_i - psi_j)) + np.cos(psi_j + psi_i)) * base_phi_ji

            Hchi_ij = (sm + sp) * base_psi
            base_psi_ji = (-2.67549*np.cos(-dphi_ij) + 1.50442*np.cos(-3.0*dphi_ij) + 0.679667*np.sin(-3.0*dphi_ij))
            Hchi_ji = (np.sin(-(psi_i - psi_j)) + np.sin(psi_j + psi_i)) * base_psi_ji

            wphi = K_phi * inv_d3[k]
            wchi = K_chi * inv_d3[k]

            atomic.add(dphi_dt, i, wphi * Hphi_ij)
            atomic.add(dphi_dt, j, wphi * Hphi_ji)
            atomic.add(dchi_dt, i, wchi * Hchi_ij)
            atomic.add(dchi_dt, j, wchi * Hchi_ji)
        return dphi_dt, dchi_dt
# ------------------ Main time loop (sparse but identical math) ------------------
out_path = "frames_dump.dat"
fout = open(out_path, "w")

for t in range(steps):
    di, dj = idx_i, idx_j  # aliases

    # Pair-wise angles from the definitions
    #   Element (i,j) uses:
    #   dphi_ij = phi[j] - phi[i]
    #   psi_i   = chi[i] - mu_ij
    #   psi_j   = chi[j] - mu_ij
    
    # --- Pairwise accumulation of dphi_dt and dchi_dt ---
    if _NUMBA_OK:
        dphi_dt, dchi_dt = _pair_accumulate_numba(di, dj, mu_ij, inv_d3, phi, chi, K_phi, K_chi)
    else:
        dphi_ij = phi[dj] - phi[di]
        psi_i   = chi[di] - mu_ij
        psi_j   = chi[dj] - mu_ij
        dpsi_ij = psi_j - psi_i  # for positional kernels

            # Hphi/Hchi for (i,j)
        Hphi_ij = F_phi(dphi_ij, psi_i, psi_j)
        Hchi_ij = F_psi(dphi_ij, psi_i, psi_j)

            # For the "transpose" (j,i) entries in the dense sum,
            # we must also include the contributions with swapped arguments:
            #   dphi_ji = -dphi_ij ; psi_i<->psi_j
        Hphi_ji = F_phi(-dphi_ij, psi_j, psi_i)
        Hchi_ji = F_psi(-dphi_ij, psi_j, psi_i)

            # Accumulate exactly as dense: sum over j of inv_d3_ij * H_{ij}
        dphi_dt = omegas.copy()
        dchi_dt = np.zeros_like(chi)

        np.add.at(dphi_dt, di, K_phi * inv_d3 * Hphi_ij)
        np.add.at(dphi_dt, dj, K_phi * inv_d3 * Hphi_ji)

        np.add.at(dchi_dt, di, K_chi  * inv_d3 * Hchi_ij)
        np.add.at(dchi_dt, dj, K_chi  * inv_d3 * Hchi_ji)

    # Positional drift (kept identical in form; unused since K_pos==0)
    if K_pos != 0.0:
        Upar_ij = U_parallel_kernel(dphi_ij, dpsi_ij)
        Uper_ij = U_perp_kernel(dphi_ij, dpsi_ij)
        # for (j,i): dphi flips, dpsi flips, psi swap
        Upar_ji = U_parallel_kernel(-dphi_ij, -dpsi_ij)
        Uper_ji = U_perp_kernel(-dphi_ij, -dpsi_ij)

        v_pair = np.zeros_like(x)
        # i gets +, j gets - with swapped kernels
        np.add.at(v_pair, di, K_pos * inv_d4[:,None] * (Upar_ij[:,None]*rhat + Uper_ij[:,None]*that))
        np.add.at(v_pair, dj, K_pos * inv_d4[:,None] * (Upar_ji[:,None]*(-rhat) + Uper_ji[:,None]*(-that)))
    else:
        v_pair = 0.0

    # -------- WCA steric repulsion (not used) --------
    # Short-circuit WCA if disabled

    # Integrate (unchanged)
    phi = wrap_angle(phi + dt * dphi_dt)
    chi_noise = np.sqrt(2.0 * D_r * dt) * rng.standard_normal(size=N)
    chi = wrap_angle(chi + dt * dchi_dt + chi_noise)
   # x   = (x + dt * v) % L

    # Order parameters (unchanged)
    R = np.abs(np.exp(1j*phi).mean())
    R_phase_list.append(R)
    mean_chi = np.angle(np.mean(np.exp(1j*chi)))
    S_chi = np.mean(np.cos(2.0*(chi - mean_chi)))
    S_chi_list.append(S_chi)

    # Record frames + dump (unchanged; note the original 0.02 factor)
    if t % sample_every == 0:
        print("recording frame: ", t)
        frames.append((x.copy(), phi.copy(), chi.copy()))
        frame_times.append(t*0.02)

        fout.write(f"{N}\n")
        np.savetxt(
            fout,
            np.column_stack([x[:,0], x[:,1], phi, chi]),
            fmt="%.9f %.9f %.9f %.9f"
        )

fout.close()

# ------------------ Animation ------------------
with open("box_length.dat", "w") as f:
    f.write(f"{L:.6f}\n")

def scatter_size_for_data_radius(ax, r_data, fig):
    x0, _ = ax.transData.transform((0, 0))
    xr, _ = ax.transData.transform((r_data, 0))
    r_pixels = abs(xr - x0)
    r_points = r_pixels * 72.0 / fig.dpi
    return np.pi * (r_points**2)

a_vis = a_particle
x0, phi0, chi0 = frames[0]
phase0 = (np.mod(phi0, np.pi)) / np.pi
norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
fig, ax = plt.subplots(figsize=(6,6))
ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect('equal', adjustable='box')
s_fixed = scatter_size_for_data_radius(ax, a_vis, fig)
scat = ax.scatter(x0[:,0], x0[:,1], c=phase0, s=s_fixed, cmap='hsv', norm=norm, edgecolors='none')
quiv  = ax.quiver(x0[:,0], x0[:,1],  np.cos(chi0),  np.sin(chi0), angles='xy', scale_units='xy', scale=0.7, width=0.004)
quiv2 = ax.quiver(x0[:,0], x0[:,1], -np.cos(chi0), -np.sin(chi0), angles='xy', scale_units='xy', scale=0.7, width=0.004)
txt = ax.text(0.02, 0.98, f't = {frame_times[0]:.2f}', transform=ax.transAxes, va='top')
cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap='hsv'), ax=ax)
cbar.set_label('phase φ / 2π')

def init_anim():
    scat.set_offsets(x0); scat.set_array(phase0)
    quiv.set_offsets(x0);  quiv.set_UVC(np.cos(chi0),  np.sin(chi0))
    quiv2.set_offsets(x0); quiv2.set_UVC(-np.cos(chi0), -np.sin(chi0))
    txt.set_text(f't = {frame_times[0]:.2f}')
    ax.set_title('Swarmalator reduced model')
    return scat, quiv, quiv2, txt

def update_anim(k):
    xk, phik, chik = frames[k]
    cvals = (np.mod(phik, np.pi)) / np.pi
    scat.set_offsets(xk); scat.set_array(cvals)
    quiv.set_offsets(xk);  quiv.set_UVC(np.cos(chik),  np.sin(chik))
    quiv2.set_offsets(xk); quiv2.set_UVC(-np.cos(chik), -np.sin(chik))
    txt.set_text(f't = {frame_times[k]:.2f}')
    return scat, quiv, quiv2, txt

anim = animation.FuncAnimation(fig, update_anim, init_func=init_anim,
                               frames=len(frames), interval=50, blit=True)
anim.save("synchronematic.mp4", writer='ffmpeg', fps=20, dpi=150)
plt.close(fig)

# ------------------ Order parameters plot (unchanged filename) ------------------
t_axis = np.arange(steps)*dt
plt.figure(figsize=(7,4))
plt.plot(t_axis, R_phase_list, label='Phase order R')
plt.plot(t_axis, S_chi_list, label='Nematic orient. S_chi')
plt.xlabel('time'); plt.ylabel('order parameter'); plt.legend(); plt.grid(True)
plt.tight_layout(); plt.savefig("order_params.png", dpi=150); plt.close()

print("Saved: synchronematic.mp4, order_params.png")


