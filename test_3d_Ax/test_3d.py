#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 29 15:40:25 2025

@author: michaelroop
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 21 16:39:40 2023

@author: michaelroop
"""

import numpy as np
import scipy.linalg
import inspect
import quflow as qf

from quflow.laplacian import solve_poisson, laplace
from quflow.geometry import norm_Linf
from quflow.integrators.isospectral import commutator, conj_subtract_
from quflow.integrators.isospectral import _SKEW_HERM_

def solve_mhd(statea):
    """
    Hamiltonian function for the standard MHD system.
    """
    W = state[0,:,:]
    Q = state[1,:,:]
    R = state[2,:,:]
    S = state[3,:,:]
    P = solve_poisson(W)
    J = Q - 2*P
    K = laplace(S)
    return P, J, K


def magmp_fixedpoint(state,
                     h, 
                     steps=100, 
                     hamiltonian=solve_mhd, 
                     time=None, 
                     forcing=None, 
                     stats=None,
                     callback=None,
                     tol=10**(-13), 
                     maxit=10, 
                     minit=1, 
                     verbatim=False, 
                     reinitialize=False):
    W = state[0,:,:]
    N = np.shape(W)[0]
    Q = state[1,:,:]
    R = state[2,:,:]
    S = state[3,:,:]
    tilde_W = W
    tilde_Q = Q
    tilde_R = R
    tilde_S = S
    W_new = np.copy(W)
    Q_new = np.copy(Q)
    R_new = np.copy(R)
    S_new = np.copy(S)
    for j in range(steps):
        tilde_W = W
        tilde_Q = Q
        tilde_R = R
        tilde_S = S
        for i in range(15):
            tilde_a = solve_poisson(tilde_W)
            tilde_b = -2*tilde_S-tilde_R
            tilde_c = tilde_Q-2*tilde_a
            tilde_d = laplace(tilde_S)
            
            tilde_W = W+h/2*(tilde_W@tilde_a-tilde_a@tilde_W)+h/2*(tilde_R@tilde_b-tilde_b@tilde_R)+h/2*(tilde_S@tilde_d-tilde_d@tilde_S)+h/2*(tilde_c@tilde_Q-tilde_Q@tilde_c)+h**2/4*(tilde_d@tilde_S@tilde_a+tilde_a@tilde_S@tilde_d-tilde_c@tilde_Q@tilde_a-tilde_a@tilde_Q@tilde_c+tilde_c@tilde_S@tilde_b+tilde_b@tilde_S@tilde_c+tilde_b@tilde_R@tilde_a+tilde_a@tilde_R@tilde_b+tilde_a@tilde_W@tilde_a)
            
            tilde_Q = Q+h/2*(tilde_Q@tilde_a-tilde_a@tilde_Q)+h/2*(tilde_b@tilde_S-tilde_S@tilde_b)+h**2/4*(tilde_a@tilde_Q@tilde_a-tilde_b@tilde_S@tilde_a-tilde_a@tilde_S@tilde_b)
            
            tilde_R = R+h/2*(tilde_R@tilde_a-tilde_a@tilde_R)+h/2*(tilde_S@tilde_c-tilde_c@tilde_S)+h**2/4*(tilde_a@tilde_R@tilde_a+tilde_c@tilde_S@tilde_a+tilde_a@tilde_S@tilde_c)
            
            tilde_S = S+h/2*(tilde_S@tilde_a-tilde_a@tilde_S)+h**2/4*tilde_a@tilde_S@tilde_a
        
        tilde_W = (tilde_W-tilde_W.conj().T)/2
        tilde_Q = (tilde_Q-tilde_Q.conj().T)/2
        tilde_R = (tilde_R-tilde_R.conj().T)/2
        tilde_S = (tilde_S-tilde_S.conj().T)/2
        
        tilde_a = solve_poisson(tilde_W)
        tilde_b = -2*tilde_S-tilde_R
        tilde_c = tilde_Q-2*tilde_a
        tilde_d = laplace(tilde_S)
        S = S+h*(tilde_S@tilde_a-tilde_a@tilde_S)
        R = R+h*(tilde_R@tilde_a-tilde_a@tilde_R)+h*(tilde_S@tilde_c-tilde_c@tilde_S)
        Q = Q+h*(tilde_Q@tilde_a-tilde_a@tilde_Q)+h*(tilde_b@tilde_S-tilde_S@tilde_b)
        W = W+h*(tilde_W@tilde_a-tilde_a@tilde_W)+h*(tilde_R@tilde_b-tilde_b@tilde_R)+h*(tilde_S@tilde_d-tilde_d@tilde_S)+h*(tilde_c@tilde_Q-tilde_Q@tilde_c)
    state_new = np.array([W,Q,R,S])
    return state_new



NMAT = 5
#Equal contribution to energy
lmax = 10  # How many spherical harmonics (SH) coefficients to include
np.random.seed(42)  # For reproducability
omega0 = np.random.randn(lmax**2)
omega0[0] = 0  # Array with SH coefficients
omega1 = np.random.randn(lmax**2)
omega1[0] = 0
#omega1 = np.zeros(lmax**2)
omega2 = np.random.randn(lmax**2)
omega2[0] = 0
omega3 = np.random.randn(lmax**2)
omega3[0] = 0
#omega3 = np.zeros(lmax**2)

W =qf.shr2mat(omega0, N=NMAT)
Q =qf.shr2mat(omega1, N=NMAT)
R =qf.shr2mat(omega2, N=NMAT)
S =qf.shr2mat(omega3, N=NMAT)

Psi = solve_poisson(W)
J = laplace(S)


state = np.array([W,Q,R,S])

state_new=magmp_fixedpoint(state, h=0.01, maxit = 10,steps=10)
W_new = state_new[0,:,:]
Q_new = state_new[1,:,:]
R_new = state_new[2,:,:]
S_new = state_new[3,:,:]
Psi_new = solve_poisson(W_new)
J_new = laplace(S_new)
#W_new,theta_new,chi_new=isomp_fixedpoint(W,theta,chi,alpha, stepsize=0.1, tol=10**(-10), maxit = 600,steps=200)
lambda0 = np.sort(np.imag(np.linalg.eig(S)[0]))[0]
tr1 = np.real(np.trace(Q@S))
tr2 = np.real(np.trace(R@S))
tr3 = np.real(np.trace(S@W-R@Q))
ham = np.real(np.trace(Psi@W-Q@Q)+np.trace(S@J-R@R))


lambda0_new = np.sort(np.imag(np.linalg.eig(S_new)[0]))[0]
tr1_new = np.real(np.trace(Q_new@S_new))
tr2_new = np.real(np.trace(R_new@S_new))
tr3_new = np.real(np.trace(S_new@W_new-R_new@Q_new))
ham_new = np.real(np.trace(Psi_new@W_new-Q_new@Q_new)+np.trace(S_new@J_new-R_new@R_new))

print(lambda0-lambda0_new)
print(tr1-tr1_new)
print(tr2-tr2_new)
print(tr3-tr3_new)
print((ham-ham_new)/ham)
print(np.max(W_new+W_new.conj().T))
