#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 18 11:22:18 2024

@author: michaelroop
"""

import numpy as np
import quflow as qf
from quflow.laplacian.tridiagonal import mat2diagh, diagh2mat,solve_tridiagonal_lapack, solve_tridiagonal_numba, compute_tridiagonal_laplacian, laplacian,dot_tridiagonal

_tridiagonal_helm_cache = dict()

def helmholtz(gamma,S,P):
    """
    This is the Helmholtz operator constructed for QG on S^2
    It uses built in quflow laplacian from "tridiagonal.py" function file
    We will use it as a reference implementation of the Helmholtz operator 
    for comparison and testing
    
    Parameters
    ----------
    gamma : Lamb's parameter
    
    S : ndarray(shape=(N,1), dtype=complex)
        Diagonal of the sin^2 projection matrix.
    P : ndarray(shape=(N,N), dtype=complex)
        Input stream matrix.

    Returns
    -------
    Q : ndarray(shape=(N,N), dtype=complex)
        Output potential vorticity matrix.
    """
    N = P.shape[0]
    Q = np.zeros((N,N),dtype=complex) #vorticity matrix
    cn = -(1j/2) * np.sqrt(N / (4*np.pi)) #normalizing constant
    for i in range(N):
        for j in range(N):
            Q[i,j] = -gamma*cn*(S[i]+S[j])*P[i,j]
    Q += qf.laplacian.laplace(P)
    return Q

def sin_sq_vector(N):
    S = np.zeros((N,1),dtype=complex)
    s = np.zeros(N)
    s[qf.elm2ind(0, 0)] = (2/3)*np.sqrt(np.pi) / np.sqrt(N)
    s[qf.elm2ind(2, 0)] = (4/3)*np.sqrt(np.pi/5) / np.sqrt(N)
    Smat = qf.shr2mat(s, N=N)
    S = np.diag(qf.shr2mat(s, N=N))
    return S, Smat

def helmholtz_anticomm(gamma,S,P):
    """
    This is the same as helmholtz function above,
    but implemented using the anticommutator
    """
    N = P.shape[0]
    cn = -(1j/2) * np.sqrt(N / (4*np.pi))
    Q = qf.laplacian.laplace(P)-gamma*cn*(S@P+P@S)
    return Q

def tilde_S(gamma,St):
    
    S = np.copy(St)
    N = len(S)
    S_tilde = np.zeros((N,N),dtype=np.float64)
    cn = -(1j/2) * np.sqrt(N / (4*np.pi))
    
    for i in range(N):
        for j in range(N):
            S_tilde[i,j] = np.real((S[i]+S[j])*cn*gamma)
    return S_tilde

def compute_helmholtz_tridiag(S_tildet,bc=False):
    """
    Tridiagonal Helmholtz operator

    Parameters
    ----------
    S_tilde : ndarray(shape=(N,N), dtype=np.float64)
        Matrix used to construct the operator

    Returns
    -------
    helm_tri1 : array, shape (N//2+1, 2, N).
        tridiagonal Helmholtz operator

    """
    S_tilde=np.copy(S_tildet)
    N = S_tilde.shape[0]
    helm_tri = laplacian(N, bc)
    
    helm_tri1 = np.copy(helm_tri)
    
    S_tilde_diagh = mat2diagh(S_tilde) #convert S_tilde to lower diagonal format
    helm_tri1[:, 0, :] -= S_tilde_diagh

    return helm_tri1

def helmholtz_tridiag(S_tilde,bc=False):
    global _tridiagonal_helm_cache

    if (bc) not in _tridiagonal_helm_cache:
        lapl = compute_helmholtz_tridiag(S_tilde,bc)
        _tridiagonal_helm_cache[(bc)] = lapl

    return _tridiagonal_helm_cache[(bc)]
    

def apply_helm_tridiag(helmt,Pt):
    """
    

    Parameters
    ----------
    helm : array, shape (N//2+1, 2, N).
        Tridiagoonal Helmholtz operator
    P : ndarray(shape=(N,N), dtype=complex)
        Input stream matrix.

    Returns
    -------
    Q : ndarray(shape=(N,N), dtype=complex)
        Output potential vorticity matrix.

    """
    helm = np.copy(helmt)
    P = np.copy(Pt)
    Q = dot_tridiagonal(helm,P)
    return Q

def solve_helmholtz_tridiag(helmt,Qt):
    """
    Solves the Helmholtz equation (equation defined by
                                   tridiagonal helm operator)

    Parameters
    ----------
    helm : array, shape (N//2+1, 2, N).
        Tridiagoonal Helmholtz operator
    Q : ndarray(shape=(N,N), dtype=complex)
        Input potential vorticity matrix.

    Returns
    -------
    P : ndarray(shape=(N,N), dtype=complex)
        Output stream matrix.

    """
    helm = np.copy(helmt)
    Q = np.copy(Qt)
    P = solve_tridiagonal_numba(helm, Q)
    return P