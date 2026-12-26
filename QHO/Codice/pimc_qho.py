# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 20:50:04 2026

@author: zecch
"""
import time
from numpy.polynomial.hermite import hermval
from math import factorial, pi
import numpy as np
from random import random
import matplotlib.pyplot as plt
from numba import njit
from scipy.linalg import eigh
@njit
def basis(x,d,g):
    g[0]=1.0
    for i in range(1,d):
        g[i]=g[i-1]*x
@njit
def E_vir(path):
    s=0
    for x in path:
        s+=x**2
    return s/len(path)
@njit
def sweep(path,beta,mc_length):
    N=len(path)
    eps=beta/N
    for t in range(N):
        step=random()*mc_length*2-mc_length
        dS=-(path[(t+1)%N]-path[t])**2/(2*eps)+(path[(t+1)%N]-step-path[t])**2/(2*eps)-(path[t]-path[(t-1)%N])**2/(2*eps)+(path[t]+step-path[(t-1)%N])**2/(2*eps)-eps*path[t]**2/2+eps*(path[t]+step)**2/2
        w=np.exp(-dS)
        test=random()
        if test<w:
            path[t]+=step

@njit
def metropolis(path_0,nmcs,beta,mc_length,n_equil,nb,xmax,k,k2,d):
    for n in range(n_equil):
        sweep(path_0,beta,mc_length)
    p=path_0
    N=len(p)
    dx=2*xmax/nb
    psi0=np.zeros(nb)
    C_k=np.zeros((d,d))
    C=np.zeros((d,d))
    E=E_vir(p)
    g0=np.empty(d)
    g1=np.empty(d)
    for n in range(nmcs):
        sweep(p,beta,mc_length)
        E+=E_vir(p)
        for t in range(N):
            basis(p[t],d,g0)
            basis(p[(t+k2)%N],d,g1)
            for i in range(d):
                for j in range(d):
                    C_k[i,j]+=g0[i]*g1[j]
                    C[i,j]+=g0[i]*g0[j]
            if abs(p[t])<xmax:
                a=int((p[t]+xmax)/dx)
                psi0[a]+=1
    return(psi0,C/(nmcs*N),C_k/(nmcs*N),E/(nmcs+1))
@njit
def metropolis_2(path_0,nmcs,beta,mc_length,n_equil,nb,xmax,k):
    for n in range(n_equil):
        sweep(path_0,beta,mc_length)
    p=path_0
    N=len(p)
    dx=2*xmax/nb
    psi0=np.zeros(nb)
    mat=np.zeros((nb,nb))
    E=E_vir(p)
    for n in range(nmcs):
        sweep(p,beta,mc_length)
        E+=E_vir(p)
        for t in range(N):
            if abs(p[t])<xmax:
                a=int((p[t]+xmax)/dx)
                psi0[a]+=1
                if abs(p[(t+k)%N])<xmax:
                    b=int((p[(t+k)%N]+xmax)/dx)
                    mat[a,b]+=1
    return(psi0,mat,E/(nmcs+1))
@njit
def random_path(x_max,N):
    path=np.empty(N)
    for t in range(N):
        path[t]=random()*2*x_max-x_max
    return path
beta=10
mc_length=0.4
N=200
n_equil=2000
nmcs=2000000
k=3
xmax=4
nb=41
k2=3
d=6
dx=2*xmax/nb
centers=-xmax+dx*(np.arange(nb)+0.5)
tau=k*beta/N
tau_2=k2*beta/N

metropolis_2(random_path(1,N),2,beta,mc_length,2,nb,xmax,k)
metropolis(random_path(1,N),2,beta,mc_length,2,nb,xmax,k,k2,d)
t0=time.perf_counter()
psi0,mat,E0=metropolis_2(random_path(1,N),nmcs,beta,mc_length,n_equil,nb,xmax,k)
t_hist=time.perf_counter()-t0
print(f"Metodo istogramma 2D: {t_hist:.1f} s")
psi0_dens=psi0/(psi0.sum()*dx)
plt.plot(centers,psi0/(psi0.sum()*dx))
xx=np.linspace(-3.5,3.5,400)
plt.plot(xx,np.exp(-xx**2)/np.sqrt(np.pi),'r-',label=r'$|\psi_0|^2$ esatta')
plt.xlabel('x')
plt.legend()
plt.show()
print(E0)
P=(mat+mat.T)/2
P=(P+P[::-1,::-1])/2
P/=P.sum()
pm=P.sum(axis=1)
mask=pm>1e-6
S=P[np.ix_(mask,mask)]/np.sqrt(np.outer(pm[mask],pm[mask]))
lam,v=np.linalg.eigh(S)
idx=np.argsort(lam)[::-1]
lam,v=lam[idx],v[:,idx]
def psi_exact(x,n):
    c=np.zeros(n+1); c[n]=1
    return hermval(x,c)*np.exp(-x**2/2)/np.sqrt(2.0**n*factorial(n)*np.sqrt(pi))
n_max=6
xx=np.linspace(-xmax,xmax,400)
for i in range(n_max):
    eigval=-np.log(lam[i])/tau+E0
    eigvec=v[:,i]
    psi_mc=eigvec/np.sqrt(dx)
    psi_mc*=np.sign(np.dot(psi_mc,psi_exact(centers[mask],i)))
    plt.plot(centers[mask],psi_mc,label=eigval)
    plt.plot(xx,psi_exact(xx,i),'r-',label=f'esatta i={i}')
    plt.legend()
    plt.show()

t0=time.perf_counter()
psi0,C,C_k,E0=metropolis(random_path(1,N),nmcs,beta,mc_length,n_equil,nb,xmax,k,k2,d)
t_gevp=time.perf_counter()-t0
print(f"Metodo GEVP: {t_gevp:.1f} s")
psi0_dens=psi0/(psi0.sum()*dx)
mask2=psi0_dens>1e-4        
xc=centers[mask2]
psi0_mc=np.sqrt(psi0_dens[mask2])
Ck=(C_k+C_k.T)/2
Cs=(C+C.T)/2
lam_g,vg=eigh(Ck,Cs)
idx=np.argsort(lam_g)[::-1]
lam_g,vg=lam_g[idx],vg[:,idx]



for n in range(min(n_max,d)):
    if lam_g[n]<=0:
        break
    eigval=-np.log(lam_g[n])/tau_2+E0
    poly=sum(vg[m,n]*xc**m for m in range(d))
    f=psi0_mc*poly
    f/=np.sqrt(np.sum(f**2)*dx)       
    f*=np.sign(np.dot(f,psi_exact(xc,n)))
    plt.plot(xc,f,label=eigval)
    plt.plot(xx,psi_exact(xx,n),'r-',label=f'esatta i={n}')
    plt.legend()
    plt.show()

# @njit
# def sweep_acc_tester(path,beta,mc_length):
#     N=len(path)
#     eps=beta/N
#     a=0
#     c=0
#     for t in range(N):
#         step=random()*mc_length*2-mc_length
#         dS=-(path[(t+1)%N]-path[t])**2/(2*eps)+(path[(t+1)%N]-step-path[t])**2/(2*eps)-(path[t]-path[(t-1)%N])**2/(2*eps)+(path[t]+step-path[(t-1)%N])**2/(2*eps)-eps*path[t]**2/2+eps*(path[t]+step)**2/2
#         w=np.exp(-dS)
#         test=random()
#         if test<w:
#             path[t]+=step
#             a+=1
#             c+=1
#         else:
#             c+=1
#     return a,c
# @njit
# def acc_tester(path_0,nmcs,beta,mc_length):
#     a=0
#     c=0
#     for n in range(nmcs):
#         da,dc=sweep_acc_tester(path_0,beta,mc_length)
#         a+=da
#         c+=dc
#     return a/c
# N=200
# beta=10
# mc_length=0.4
# x=np.linspace(0,1,100)
# y=np.empty(len(x))
# nmcs=10000
# for i in range(len(x)):
#     y[i]=acc_tester(random_path(1,N),nmcs,beta,x[i])
# plt.plot(x,y)
# plt.plot([0,1],[0.5,0.5])
# plt.show()
