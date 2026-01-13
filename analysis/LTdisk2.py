import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import matplotlib
#matplotlib.rc("text", usetex=True)
import matplotlib.pyplot as plt
plt.switch_backend('agg')
#plt.style.use('~/code/mesa.mplstyle')
import numpy as np
import scipy
from scipy.optimize import fsolve
colors = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9476bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf']

# constants
G    = 6.67e-8
c    = 3.0e10
me   = 9.11e-28
mp   = 1.67e-24
hbar = 1.05e-27
Msun = 2.0e33
Rsun = 7.0e10
day  = 24.0*3600.0

# parameters
t0     = 30.0*day # timescale for Mdot (s)
Mdot0  = 2.0e-5 # at t0 (Msun/yr)
Bfield = 1.0e14 # G
alpha  = 0.05
T      = 4.21 # ms
M_NS   = 1.4*Msun
R_NS   = 10.0*1.0e5 # cm
theta  = 90.0 # deg
HoverR = 0.1

# power laws
A = 17.0/20.0
B = 21.0/8.0
C = 5.0/3.0 # 19.0/16.0

# epochs
t1 = 80.0*day
t2 = 156.0*day
Ntimes = 100

###### calculations ######
t = np.linspace(t1, t2, Ntimes, endpoint=True)

Rg = G*M_NS/c/c
a_NS = 4.0*np.pi/5.0*c*R_NS*R_NS/G/M_NS/(T/1.0e3)
Rbreak = np.power( 4.0/3.0*np.sin(theta/180.0*np.pi)*a_NS/alpha/HoverR, 2.0/3.0) * Rg

Mdot0 = Mdot0*2.0e33/365.0/day # g/s

T10 = T/10.0
B14 = Bfield/1.0e14

# big prefactor
bracket = 4.0*np.pi*c*np.power(T10,4.0)*np.power(B14,-2.0)*2.0e5/4.75e42*np.power(alpha,-0.9)*np.power(Mdot0/1.0e16,A)*np.power(t0,A*C)*np.power(1.0e10,B)

# spin-down time
tp = 4.1e7*np.power(B14,-2.0)*np.power(T10,2.0)

# implicitly solve P_rad(r) + P_gas(r) = P_wind(r)
def find_rw(x, alpha, Mdot0, t0, t, tp, T10, B14, A, B, C) :
    Prad = 5.6e2*np.power(alpha,-0.8)*np.power(Mdot0/1.0e16,A+0.7)*np.power(t/t0,-C*(A+0.7))*np.power(x/1.0e10,-B-3.0/8.0)
    Pgas = 2.0e5*np.power(alpha,-0.9)*np.power(Mdot0/1.0e16,A)*np.power(t/t0,-A*C)*np.power(x/1.0e10,-B)
    Pwind = 4.75e42/4.0/np.pi/3.0e10*np.power(x,-2.0)*np.power(1.0+t/tp,-2.0)*np.power(T10,-4.0)*np.power(B14,2.0)
    return Prad+Pgas-Pwind


def solve_rw(alpha, Mdot0, t0, t, tp, T10, B14, A, B, C):
    rgas = np.power(bracket,1.0/(B-2.0)) * np.power(t,-A*C/(B-2.0)) * np.power(1.0+t/tp,2.0/(B-2.0))
    return fsolve(find_rw, rgas, args=(alpha,Mdot0,t0,t,tp,T10,B14,A,B,C))[0]

r_gas = np.zeros(Ntimes)
r_w = np.zeros(Ntimes)
for i in range(0,Ntimes) :
    # assuming gas pressure dominated
    r_gas[i] = np.power(bracket,1.0/(B-2.0)) * np.power(t[i],-A*C/(B-2.0)) * np.power(1.0+t[i]/tp,2.0/(B-2.0))

    # with gas and rad pressure
    # r_w[i] = fsolve(find_rw,r_gas[i],args=(alpha,Mdot0,t0,t[i],tp,T10,B14,A,B,C))[0]
    print(alpha,Mdot0,t0,t[i],tp,T10,B14,A,B,C)
    r_w[i] = solve_rw(alpha,Mdot0,t0,t[i],tp,T10,B14,A,B,C)

print('    r1gas:',r_gas[0]/1.0e8,'x 10^8 cm')
print('    r2gas:',r_gas[Ntimes-1]/1.0e8,'x 10^8 cm')
print('    r1:',r_w[0]/1.0e8,'x 10^8 cm')
print('    r2:',r_w[Ntimes-1]/1.0e8,'x 10^8 cm')
print('    ratio of radii:',r_w[Ntimes-1]/r_w[0])
print('    spin-down time:',tp/day,'days')
print('    a_NS:',a_NS)
print('    R break:',Rbreak)
print('    Rg:',Rg)
print('    Rbreak/Rg:',Rbreak/Rg)
print('    r1/Rbreak:',r_w[0]/Rbreak)
print('    r2/Rbreak:',r_w[Ntimes-1]/Rbreak)

plt.clf()
fig = plt.figure()
plt.plot(t/day, r_gas, '--', label=r'$P_{\rm gas}$')
plt.plot(t/day, r_w, '-', label=r'$P_{\rm gas}+P_{\rm rad}$')
plt.legend(fontsize=15)
plt.xlabel(r'$t$ (days)', fontsize=20)
plt.ylabel(r'$r$ (cm)', fontsize=20)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.tight_layout()
saveas = 'rw.pdf'
fig.savefig(saveas)
print('saved figure',saveas)

