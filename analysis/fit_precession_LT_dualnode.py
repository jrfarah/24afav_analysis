import numpy as np
import emcee, corner, matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm

from LTdisk2 import solve_rw

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "font.size": 5,  # minimum allowed by Nature
    "axes.titlesize": 6,
    "axes.labelsize": 6,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "legend.fontsize": 5,
    "pdf.fonttype": 42,  # embed fonts as TrueType
    "ps.fonttype": 42,
    "figure.dpi": 300,  # ensure high-res bitmap export when needed
    "savefig.dpi": 300,
    "axes.linewidth": 0.5,
    "lines.linewidth": 0.75,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.3,
    "ytick.minor.width": 0.3,
})



# ---------- constants ----------
G     = 6.67430e-8          # cgs
c     = 2.99792458e10       # cm s⁻¹
Msun  = 1.98847e33          # g
day   = 86400.0             # s
ROUT_RIN = 20

def annulus_LT_scaling():
    numerator = 1 - ROUT_RIN**(-7/4)
    denominator = 1 - ROUT_RIN**(-5/4)
    result = (5/7) * (ROUT_RIN**(7/4)) * (numerator / denominator)
    return result

print(annulus_LT_scaling())
input()

import pandas as pd


timing_data = pd.read_csv("timing.csv")
times_d = timing_data['times_d'].values
period_d = timing_data['period_d'].values
sigma_frac = timing_data['sigma_frac'].values

coef  = np.polyfit(times_d, period_d, 5)
P_LT  = np.poly1d(coef)

# ---------- model: r_wind ----------
A = 17.0/20.0
B = 21.0/8.0
C = 5/3
t0 = 30.0*day                        # s


def r_wind(t_s, alpha, B14, Mdot5, T_ms):
    T10   = T_ms / 10.0
    Mdot0 = (10**Mdot5) * 1e-5 *2.0e33/365.0/day

    def _rw(ts):
        return solve_rw(
            alpha,
            Mdot0,
            t0,
            ts,
            4.1e7 * B14**-2 * T10**2,
            T10,
            B14,
            A,
            B,
            C
        )

    ts = np.atleast_1d(t_s)
    out = np.array([_rw(ts_i) for ts_i in ts])
    return out if out.shape[0] > 1 else out[0]

# ---------- model: r_LT ----------
I_factor = 0.375
M_ns = 1.4*Msun
R_ns = 1.0e6                                      # cm

def r_LT(t_s, T_ms):
    P_spin_s = T_ms/1000.0
    Omega    = 2*np.pi/P_spin_s
    I        = I_factor*M_ns*R_ns**2
    J        = I*Omega
    P_LT_sec = P_LT(t_s/day)*day/annulus_LT_scaling()
    return ((P_LT_sec*G*J)/(np.pi*c**2))**(1./3.)   # cm



# ---------- log-prob ----------
# sigma_frac = 0.05  # 5% fractional error for debugging

def log_prior(theta):
    alpha, B14, Mdot5, Tms = theta
    if (0.01 < alpha < 0.1 and
        1.0 < B14 < 2.0 and            
        -5 < Mdot5 < 5 and        
        # 0.0000001 < Mdot5 < 10000 and        
        4.1 < Tms < 5.3):
        return 0.0
    return -np.inf

# def log_prior(theta):
#     alpha, B14, Mdot5, Tms = theta
#     if (0.01 < alpha < 0.1 and
#         0.001 < B14 < 4.0 and            
#         0.0001 < Mdot5 < 10 and       
#         1.0 < Tms < 6):
#         return 0.0
#     return -np.inf


def log_likelihood(theta):
    alpha, B14, Mdot5, Tms = theta
    t_s = times_d * day
    r_w = r_wind(t_s, alpha, B14, Mdot5, Tms)
    r_l = r_LT(t_s, Tms)
    resid = (r_w - r_l) / (sigma_frac * r_l)
    return -0.5 * np.sum(resid**2)

def log_prob(theta):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta)


ndim, nwalkers, steps = 4, 32, 1000
# ndim, nwalkers, steps = 4, 32, 6000
initial = np.array([0.05, 1.61, 2.1, 4.2])  
p0 = initial * (1 + 1e-3 * np.random.randn(nwalkers, ndim))

sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
sampler.run_mcmc(p0, steps, progress=True)

flat = sampler.get_chain(discard=20, thin=15, flat=True)
logp = sampler.get_log_prob(discard=20, thin=15, flat=True)

best_idx = np.argmax(logp)
best = flat[best_idx]

labels = [r"$\alpha$", r"$B_{14}$", r"$\dot M_0/(10^{-5}M_\odot\,\mathrm{yr}^{-1})$", r"$T\,[\mathrm{ms}]$"]
fig = corner.corner(
    flat,
    labels=labels,
    plot_datapoints=False,
    show_titles=True,
    quantiles=[],
    bins=75,
    levels=[0.60, 0.85],
    plot_contours=True,
    use_math_text=True,
    plot_density=False,
    fill_contours=True,
    contour_kwargs={"linewidths": 0.5},
    contourf_kwargs={"cmap": "Blues", "colors": None},
    smooth=2.5,
    hist_kwargs={"fill": True, "alpha": 1.0, "color": "steelblue"}
)
fig.savefig("corner.png", dpi=150)
plt.show()

alpha_bf, B14_bf, Mdot5_bf, T_bf = best
t_dense = np.linspace(70, 145, 500) * day
r_w_best = r_wind(t_dense, alpha_bf, B14_bf, Mdot5_bf, T_bf)
r_l_best = r_LT(t_dense, T_bf)

plt.figure(figsize=(3, 4.5))
plt.plot(t_dense/day, r_w_best, label="wind radius")
# plt.plot(t_dense/day, r_l_best, label="LT radius")
# scatter data points
# plt.scatter(times_d, r_wind(times_d*day, alpha_bf, B14_bf, Mdot5_bf, T_bf),
#             marker="o", color="k", s=20)
plt.scatter(times_d, r_LT(times_d*day, T_bf),
            marker="s", facecolors="none", edgecolors="k", s=20, label="LT radius")

plt.ylim(0.5*min(r_LT(times_d*day, T_bf)), 2*max(r_LT(times_d*day, T_bf)))

n_draws = 100  
rng = np.random.default_rng(42)
draw_idxs = rng.choice(len(flat), size=n_draws, replace=False)

for idx in draw_idxs:
    alpha, B14, Mdot5, T = flat[idx]
    r_draw = r_wind(t_dense, alpha, B14, Mdot5, T)
    plt.plot(t_dense/day, r_draw, color="steelblue", alpha=0.05, linewidth=0.5)


plt.xlabel("Time (days)")
plt.ylabel("Radius (cm)")
plt.legend()
plt.tight_layout()
plt.savefig("radius_fit.png", dpi=150)
plt.show()


def P_LT_from_r_LT(r_cm, T_ms):
    P_spin_s = T_ms / 1000.0
    Omega = 2 * np.pi / P_spin_s
    I = I_factor * M_ns * R_ns**2
    J = I * Omega
    P_sec = annulus_LT_scaling()*(np.pi * c**2 * r_cm**3) / (G * J)
    return P_sec / day  # returns P_LT in days




plt.figure(figsize=(3, 4.5))
plt.plot(t_dense/day, P_LT_from_r_LT(r_w_best, T_bf), label="wind period")
# plt.plot(t_dense/day, r_l_best, label="LT radius")
# scatter data points
# plt.scatter(times_d, r_wind(times_d*day, alpha_bf, B14_bf, Mdot5_bf, T_bf),
#             marker="o", color="k", s=20)
plt.scatter(times_d, P_LT_from_r_LT(r_LT(times_d*day, T_bf), T_bf),
            marker="s", facecolors="none", edgecolors="k", s=20, label="LT radius")

plt.ylim(0.5*min( P_LT_from_r_LT(r_LT(times_d*day, T_bf), T_bf)), 2*max( P_LT_from_r_LT(r_LT(times_d*day, T_bf), T_bf)))


n_draws = 100  
rng = np.random.default_rng(42)
draw_idxs = rng.choice(len(flat), size=n_draws, replace=False)

for idx in tqdm(draw_idxs):
    alpha, B14, Mdot5, T = flat[idx]
    p_draw = P_LT_from_r_LT(r_wind(t_dense, alpha, B14, Mdot5, T), T)
    plt.plot(t_dense/day, p_draw, color="steelblue", alpha=0.05, linewidth=0.5)


plt.xlabel("Time (days)")
plt.ylabel("Period (days)")
plt.legend()
plt.tight_layout()
plt.savefig("period_fit.png", dpi=150)
plt.show()


n_draws = 1000  
rng = np.random.default_rng(42)
draw_idxs = rng.choice(len(flat), size=n_draws, replace=False)

pdots = []
periods = []

for idx in tqdm(draw_idxs):
    alpha, B14, Mdot5, T = flat[idx]
    t_days = t_dense / day
    p_draw = P_LT_from_r_LT(r_wind(t_dense, alpha, B14, Mdot5, T), T)

    mask = (t_days >= 100) & (t_days <= 140)
    t_sel = t_days[mask]
    p_sel = p_draw[mask]

    dpdt = np.gradient(p_sel, t_sel)
    mean_pdot = np.mean(dpdt)
    pdots.append(mean_pdot)
    mean_p = np.mean(p_sel)
    periods.append(mean_p)

pdots = np.array(pdots)
periods = np.array(periods)

print("Average Pdot (days/day) (goal -0.41):", np.mean(pdots))
print("Pdot standard deviation:", np.std(pdots))
print("Average Period (days) (goal 21 days):", np.mean(periods))
print("Period standard deviation:", np.std(periods))

def save_mc_txt(filename, P1_samples, P2_samples, dPdt_samples):
    data = np.column_stack((P1_samples, P2_samples, dPdt_samples))
    np.savetxt(filename, data, header='P1_days P2_days dPdt_days_per_day')
save_mc_txt('precession_mc_LT_annulus.txt', periods, periods, pdots)

plt.clf(); plt.scatter(periods, pdots, s=1); plt.errorbar(21, -0.41, xerr=2, yerr=0.05, fmt='.'); plt.savefig("test1.png"); 

