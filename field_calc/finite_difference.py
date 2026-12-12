# -*- coding: utf-8 -*
import numba as nb

################################################################################
# Finite Difference Methods (FDM) – Numba-compiled kernels
#
# These routines solve Laplace / Poisson equations for electric potential
# using finite difference schemes on a structured grid.
#
# Boundary handling is controlled by the integer mask B:
#   B = 0 : equipotential (Dirichlet)
#   B = 1 : interior point
#   B = 2–5 : edges (Neumann: ∂E/∂n = 0, reflected boundary)
#   B = 6–9 : corners (Neumann: ∂E/∂n = 0, reflected boundary)
#
# Dielectric effects are included through D (permittivity or weights).
################################################################################



""" Allow to compilate the part of the code """
@nb.njit(boundscheck=True)
def fdm_drift(F1, F2, B, *args):
    """
    Finite difference solver for drift potential (Laplace equation).

    - Uses a 3D 6-point stencil
    - Neumann boundary conditions on edges and corners
    - Dirichlet conditions enforced via mask B
    """
    #F2 = F1.copy()
    for i in range(1, F1.shape[0]-1): # Dirichlet conditions - let field[0] = a; field[-1] = b
        for j in range(F1.shape[1]):
            for k in range(F1.shape[2]):
                """ Equipotential case """
                if B[i,j,k] == 0:
                    continue
                    """ general case"""
                elif B[i,j,k] == 1:
                    F2[i,j,k] = (F1[i+1,j,k] + F1[i,j+1,k] + F1[i,j,k+1] +  F1[i-1,j,k] +  F1[i,j-1,k] + F1[i,j,k-1])/6
                    """ edges reflected boundary conditions  - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 2: #k = 0
                    F2[i,j,k] = (F1[i+1,j,k] + F1[i-1,j,k] 
                                 + F1[i,j+1,k] + F1[i,j-1,k] 
                                 + 2 * F1[i, j, 1])/6
                    
                elif B[i,j,k] == 3: #k=-1
                    F2[i,j,k] = (F1[i+1,j,k]+  F1[i-1,j,k]
                                + F1[i,j+1,k] +  F1[i,j-1,k]
                                + 2 * F1[i,j,k-1] ) /6
                    
                elif B[i,j,k] == 4: #j = 0
                    F2[i,j,k] = (F1[i+1,j,k] + F1[i-1,j,k] 
                                + F1[i,j+1,k] + F1[i,j-1,-k-1] 
                                +  F1[i,j,k+1] + F1[i,j,k-1] )/6
                    
                elif B[i,j,k] == 5: #j = -1
                    F2[i,j,k] = (F1[i+1,-1,k] + F1[i-1,-1,k] + F1[i,-2,k] + F1[i,1,-k-1] +  F1[i,-1, k+1]  + F1[i,-1,k-1] )/6
                    
                    """ corners reflected boundary conditions - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 6:
                    F2[i,j,k] = (F1[i+1, 0, 0] + F1[i, 1, 0] + F1[i,-1,-2] + F1[i, 0, 1] +  F1[i,-2,-1] +  F1[i-1, 0, 0])/6
                    
                elif B[i,j,k] == 7:
                    F2[i, j, k] = ( F1[i+1, 0, -1] + F1[i, 1, -1] + F1[i,-1,1] + F1[i, 0, -2] +  F1[i,-2,0] +  F1[i-1, 0, -1])/6
                    
                elif B[i,j,k] == 8:
                    F2[i, j, k] = (F1[i+1, -1, 0] +  F1[i, -2, 0] + F1[i,0,-2] + F1[i, -1, 1] +  F1[i, 1,-1] +  F1[i-1, -1, 0])/6
                    
                elif B[i,j,k] == 9:
                    F2[i, j, k] = (F1[i+1, -1, -1] + F1[i, -2, -1] + F1[i,0,1] + F1[i, -1, -2] +  F1[i,1,0] +  F1[i-1, -1, -1])/6
    return  F2




@nb.njit(boundscheck=True)
def fdm_drift_SOR(F, B, D, omega, *args):

    delta_max = 0.0
    residual_max = 0.0
    for i in range(1, F.shape[0] - 1):
        for j in range(F.shape[1]):
            for k in range(F.shape[2]):
                old_value = F[i, j, k]
            # Cellules équipotentielles : on ne touche pas
                if B[i, j, k] == 0:
                    continue

                elif B[i, j, k] == 1: 
                    v_jacobi = (
                    F[i+1, j, k] +
                    F[i-1, j, k] +
                    F[i, j+1, k] +
                    F[i, j-1, k] +
                    F[i, j, k+1] +
                    F[i, j, k-1]
                    ) / 6.0

                elif B[i,j,k] == 2: #k = 0 
                    v_jacobi = (F[i+1,j,k] + F[i-1,j,k] + F[i,j+1,k] + F[i,j-1,k] + 2 * F[i,j, k+1])/6
                    
                elif B[i,j,k] == 3: #k = -1
                    v_jacobi = (F[i+1,j,-1] + F[i-1,j,-1] +
                                F[i, j+1,-1] + F[i, j-1,-1] + 
                                2 * F[i,j,k-1])/6
                            
                elif B[i,j,k] == 4: #j = 0
                    v_jacobi = (F[i+1,j,k] + F[i-1,j,k] 
                                + F[i,j+1,k] + F[i,j-1,-k-1] 
                                + F[i,j,k+1] + F[i,j,k-1] )/6
                    
                elif B[i,j,k] == 5:
                    v_jacobi = (F[i+1,-1,k] + F[i-1,-1,k] + 
                                2 * F[i,j-1,k] 
                                +  F[i,-1, k+1]  + F[i,-1,k-1] )/6

                elif B[i,j,k] == 6:
                    v_jacobi = (F[i+1, 0, 0] +  F[i-1, 0, 0]
                                 + F[i, 1, 0] + F[i,-1,-2] + F[i, 0, 1] +  F[i,-2,-1] )/6
                    
                elif B[i,j,k] == 7:
                    v_jacobi  = ( F[i+1, 0, -1] + F[i, 1, -1] + F[i,-1,1] + F[i, 0, -2] +  F[i,-2,0] +  F[i-1, 0,-1])/6
                    
                elif B[i,j,k] == 8:
                    v_jacobi = (F[i+1, -1, 0] +  F[i, -2, 0] + F[i,0,-2] + F[i, -1, 1] +  F[i, 1,-1] +  F[i-1, -1, 0])/6
                    
                elif B[i,j,k] == 9:
                    v_jacobi = (F[i+1, -1, -1] + F[i, -2, -1] + F[i,0,1] + F[i, -1, -2] +  F[i,1,0] +  F[i-1, -1, -1])/6
                
                """   

                elif B[i,j,k] == 6: # j=0 k=0
                    v_jacobi = (F[i+1, 0, 0] + F[i-1, 0, 0] + 
                                2 * F[i, 1, 0] + 2 * F[i, 0, 1])/6
                                  #F[i,-1,-2] +  +  F[i,-2,-1] +  )/6
                    
                elif B[i,j,k] == 7: # j=0 k=-1
                    v_jacobi = ( F[i+1, 0, -1] +  F[i-1, 0, -1]
                                +  2 * F[i, 0, -2] + 2 * F[i, 1, -1])/6
                                #  + F[i,-1,1] + +  F[i,-2,0])/6
                    
                elif B[i,j,k] == 8: # j=-1 k=0
                    v_jacobi = (F[i+1, -1, 0] + F[i-1, -1, 0]
                                + 2 * F[i, -2, 0] + 2 * F[i, -1, 1])/6
                                   #+ F[i,0,-2] +  +  F[i, 1,-1] +  )/6
                    
                elif B[i,j,k] == 9: # j=-1 k=-1
                    v_jacobi = (F[i+1, -1, -1] +  F[i-1, -1, -1]  +
                                2 * F[i, -2, -1] + 2 * F[i, -1, -2])/6
                                #+ F[i,0,1] +   F[i,1,0])/6
                """
                # Mise à jour SOR
                new_value = (
                    old_value +
                    omega * (v_jacobi - old_value)
                )

                F[i, j, k] = new_value

                # Variation maximale
                delta = abs(new_value - old_value)

                if delta > delta_max:
                    delta_max = delta

    return F, delta_max









""" Allow to compilate the part of the code """
@nb.jit(nopython = True)
def fdm_drift_dielec(F1, B, D):
    """
    Finite difference solver for drift potential (Laplace equation).

    - Uses a 3D 6-point stencil
    - Neumann boundary conditions on edges and corners
    - Dirichlet conditions enforced via mask B
    - Uses dielectric tensor
    """
    F2 = F1.copy()
    for i in range(1, F1.shape[0]-1): # Dirichlet conditions - let field[0] = a; field[-1] = b
        for j in range(F1.shape[1]):
            for k in range(F1.shape[2]):
                """ equipotential """
                if B[i,j,k] == 0:
                    continue
                    """ general case"""
                elif B[i,j,k] == 1:
                    F2[i,j,k] = (D[i+1,j,k]  * F1[i+1,j,k] + D[i,j+1,k] * F1[i,j+1,k] + D[i,j,k+1] * F1[i,j,k+1] + D[i-1,j,k] * F1[i-1,j,k] + D[i,j-1,k] * F1[i,j-1,k] + D[i,j,k-1] * F1[i,j,k-1]) / (D[i+1,j,k] + D[i,j+1,k] + D[i,j,k+1] + D[i-1,j,k] + D[i,j-1,k] + D[i,j,k-1])
                    """ edges reflected boundary conditions  - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 2:
                    F2[i,j,k] = (D[i+1,j,0] * F1[i+1,j,0] + D[i-1,j,0] * F1[i-1,j,0] + D[i,j+1,0] * F1[i,j+1,0] + D[i,j-1,0] * F1[i,j-1,0] + 2 * D[i,j, 1] * F1[i,j, 1]) / (D[i+1,j,0] + D[i,j+1,0] + 2 * D[i,j, 1] + D[i-1,j,0] + D[i,j-1,0])
                    
                elif B[i,j,k] == 3:
                    F2[i,j,k] = (D[i+1,j,-1] * F1[i+1,j,-1] + D[i,j+1,-1] * F1[i,j+1,-1] + 2 * D[i,j,-2] * F1[i,j,-2] + D[i-1,j,-1] * F1[i-1,j,-1] + D[i,j-1,-1] * F1[i,j-1,-1]) / (D[i+1,j,-1] + D[i,j+1,-1] + 2 * D[i,j,-2] + D[i-1,j,-1] + D[i,j-1,-1])
                    
                elif B[i,j,k] == 4:
                    F2[i,j,k] = (D[i+1,0,k] * F1[i+1,0,k] + D[i-1,0,k] * F1[i-1,0,k] + D[i,1,k] * F1[i,1,k] + D[i,-2,-k-1] * F1[i,-2,-k-1] +  D[i,0,k+1] * F1[i,0,k+1] + D[i,0,k-1] * F1[i,0,k-1] ) / (D[i+1,0,k] + D[i,1,k] + D[i,-2,-k-1] + D[i, 0, k+1] + D[i-1,0,k]  + D[i,0,k-1])
                    
                elif B[i,j,k] == 5:
                    F2[i,j,k] = (D[i+1,-1,k] * F1[i+1,-1,k] + D[i-1,-1,k] * F1[i-1,-1,k] + D[i,-2,k] * F1[i,-2,k] + D[i,1,-k-1] * F1[i,1,-k-1] + D[i,-1, k+1] * F1[i,-1, k+1]  + D[i,-1,k-1] * F1[i,-1,k-1] ) / (D[i+1,-1,k] + D[i,-2,k] + D[i,1,-k-1] + D[i,-1, k+1] + D[i-1,-1,k] + D[i,-1,k-1])
                    
                    """ corners reflected boundary conditions - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 6:
                    F2[i,j,k] = (D[i+1, 0, 0] * F1[i+1, 0, 0] + D[i, 1, 0] * F1[i, 1, 0] + D[i,-1,-2] * F1[i,-1,-2] + D[i, 0, 1] * F1[i, 0, 1] + D[i,-2,-1] * F1[i,-2,-1] + D[i-1, 0, 0] * F1[i-1, 0, 0])/ (D[i+1, 0, 0] + D[i, 1, 0] + D[i,-1,-2] + D[i, 0, 1] + D[i,-2,-1] + D[i-1, 0, 0])
                    
                elif B[i,j,k] == 7:
                    F2[i,j,k] = (D[i+1, 0, -1] * F1[i+1, 0, -1] + D[i, 1, -1] * F1[i, 1, -1] + D[i,-2,1] * F1[i,-1,1] + D[i, 0, -2] * F1[i, 0, -2] + D[i,-2,0] * F1[i,-2,0] + D[i-1, -2,0] * F1[i-1, -2,0])/(D[i+1, 0, -1]+ D[i, 1, -1] + D[i,-1,1] + D[i, 0, -2] + D[i,-2,0] + D[i-1, -2,0])
                    
                elif B[i,j,k] == 8:
                    F2[i,j,k] = (D[i+1, -1, 0] * F1[i+1, -1, 0] + D[i, -2, 0] * F1[i, -2, 0] + D[i,0,-2]  * F1[i,0,-2] + D[i, -1, 1] * F1[i, -1, 1] + D[i, 1,-1] * F1[i, 1,-1] + D[i-1, -1, 0] * F1[i-1, -1, 0])/(D[i+1, -1, 0] + D[i, -2, 0] + D[i,0,-2]  + D[i, -1, 1] + D[i, 1,-1] + D[i-1, -1, 0])
                    
                elif B[i,j,k] == 9:
                    F2[i,j,k] = (D[i+1, -1, -1] * F1[i+1, -1, -1] + D[i, -2, -1] * F1[i, -2, -1] + D[i,0,1] * F1[i,0,1] + D[i,-1,-2] * F1[i, -1, -2] + D[i,1,0] * F1[i,1,0] + D[i-1, -1, -1] * F1[i-1, -1, -1])/(D[i+1, -1, -1] + D[i, -2, -1] + D[i,0,1] + D[i, -1, -2] + D[i,1,0] + D[i-1, -1, -1])
    return  F2




@nb.njit(boundscheck=True)
def fdm_weighting_dielec(F1, B, D):
    """
    Finite difference solver for drift potential (Laplace equation).

    - Uses a 3D 6-point stencil
    - Neumann boundary conditions on edges and corners
    - Dirichlet conditions enforced via mask B
    """
    F2 = F1.copy()
    for i in range(1, F1.shape[0]-1): # Dirichlet conditions - let field[0] = a; field[-1] = b
        for j in range(F1.shape[1]):
            for k in range(F1.shape[2]):
                """ Equipotential case """
                if B[i,j,k] == 0:
                    continue
                    """ general case"""
                elif B[i,j,k] == 1:
                    F2[i,j,k] = (D[i+1,j,k]  * F1[i+1,j,k] + D[i,j+1,k] * F1[i,j+1,k] + D[i,j,k+1] * F1[i,j,k+1] + D[i-1,j,k] * F1[i-1,j,k] + D[i,j-1,k] * F1[i,j-1,k] + D[i,j,k-1] * F1[i,j,k-1]) / (D[i+1,j,k] + D[i,j+1,k] + D[i,j,k+1] + D[i-1,j,k] + D[i,j-1,k] + D[i,j,k-1])
                    """ edges reflected boundary conditions  - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 2:
                    F2[i,j,k] = (D[i+1,j,0]  * F1[i+1,j,0] + D[i,j+1,0] * F1[i,j+1,0] + 2 * D[i,j, 1] * F1[i,j, 1] + D[i-1,j,0] * F1[i-1,j,0] + D[i,j-1,0] * F1[i,j-1,0]) / (D[i+1,j,0] + D[i,j+1,0] + 2 * D[i,j, 1] + D[i-1,j,0] + D[i,j-1,0])
                    
                elif B[i,j,k] == 3:
                    F2[i,j,k] = (D[i+1,j,-1] * F1[i+1,j,-1] + D[i,j+1,-1] * F1[i,j+1,-1] + 2 * D[i,j,-2] * F1[i,j,-2] + D[i-1,j,-1] * F1[i-1,j,-1] + D[i,j-1,-1] * F1[i,j-1,-1]) / (D[i+1,j,-1] + D[i,j+1,-1] + 2 * D[i,j,-2] + D[i-1,j,-1] + D[i,j-1,-1])
                    
                elif B[i,j,k] == 4:
                    F2[i,j,k] = 0 #(F1[i+1,0,k] + 2 * F1[i,1,k] +  F1[i,0, k+1 ] + F1[i-1,0,k] + F1[i,0,k-1] )/6
                    
                elif B[i,j,k] == 5:
                    F2[i,j,k] = 0 #(F1[i+1,-1,k] + 2 * F1[i,-2,k] +  F1[i,-1, k+1] +F1[i-1,-1,k] + F1[i,-1,k-1] )/6
                    
                    """ corners reflected boundary conditions - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 6:
                    F2[i,j,k] = 0 #(F1[i+1, 0, 0] + 2 * F1[i, 1, 0] + 2 * F1[i, 0, 1] + F1[i-1, 0, 0])/6
                    
                elif B[i,j,k] == 7:
                    F2[i,j,k] = 0 #(F1[i+1, 0, -1] + 2 * F1[i, 1, -1] + 2 * F1[i, 0, -2] + F1[i-1, 0, -1])/6
                    
                elif B[i,j,k] == 8:
                    F2[i,j,k] = 0# (F1[i+1, -1, 0] + 2 * F1[i, -2, 0] + 2 * F1[i, -1, 1] + F1[i-1, -1, 0])/6
                    
                elif B[i,j,k] == 9:
                    F2[i,j,k] = 0# (F1[i+1, -1, -1] + 2 * F1[i, -2, -1] + 2 * F1[i, -1, -2] + F1[i-1, -1, -1])/6
    return F2


@nb.jit(nopython = True)
def fdm_weighting_boundary(F1, F2, B, D, b_min, b_max):
    """
    Finite difference solver for drift potential (Laplace equation).

    - Uses a 3D 6-point stencil
    - Neumann boundary conditions on edges and corners
    - Dirichlet conditions enforced via mask B
    - Fixe the boundary condition via the 2D calculation
    """
    F2 = F1.copy()
    for i in range(1, F1.shape[0]-1): # Dirichlet conditions - let field[0] = a; field[-1] = b
        for j in range(F1.shape[1]):
            for k in range(F1.shape[2]):
                """ Equipotential case """
                if B[i,j,k] == 0:
                    continue
                    """ general case"""
                elif B[i,j,k] == 1:
                    F2[i,j,k] = (D[i+1,j,k]  * F1[i+1,j,k] + D[i,j+1,k] * F1[i,j+1,k] + D[i,j,k+1] * F1[i,j,k+1] + D[i-1,j,k] * F1[i-1,j,k] + D[i,j-1,k] * F1[i,j-1,k] + D[i,j,k-1] * F1[i,j,k-1]) / (D[i+1,j,k] + D[i,j+1,k] + D[i,j,k+1] + D[i-1,j,k] + D[i,j-1,k] + D[i,j,k-1])
                    """ edges reflected boundary conditions  - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 2:
                    F2[i,j,k] = (D[i+1,j,0]  * F1[i+1,j,0] + D[i,j+1,0] * F1[i,j+1,0] + 2 * D[i,j, 1] * F1[i,j, 1] + D[i-1,j,0] * F1[i-1,j,0] + D[i,j-1,0] * F1[i,j-1,0]) / (D[i+1,j,0] + D[i,j+1,0] + 2 * D[i,j, 1] + D[i-1,j,0] + D[i,j-1,0])
                    
                elif B[i,j,k] == 3:
                    F2[i,j,k] = (D[i+1,j,-1] * F1[i+1,j,-1] + D[i,j+1,-1] * F1[i,j+1,-1] + 2 * D[i,j,-2] * F1[i,j,-2] + D[i-1,j,-1] * F1[i-1,j,-1] + D[i,j-1,-1] * F1[i,j-1,-1]) / (D[i+1,j,-1] + D[i,j+1,-1] + 2 * D[i,j,-2] + D[i-1,j,-1] + D[i,j-1,-1])
               
                elif B[i,j,k] == 4:
                    F2[i,j,k] = b_min[i,k] #(F1[i+1,0,k] + 2 * F1[i,1,k] +  F1[i,0, k+1 ] + F1[i-1,0,k] + F1[i,0,k-1] )/6
                    
                elif B[i,j,k] == 5:
                    F2[i,j,k] = b_max[i,k] #(F1[i+1,-1,k] + 2 * F1[i,-2,k] +  F1[i,-1, k+1] +F1[i-1,-1,k] + F1[i,-1,k-1] )/6
                    
                    """ corners reflected boundary conditions - Newman conditions dE/dn = 0"""
                elif B[i,j,k] == 6:
                    F2[i,j,k] = b_min[i,k] #y0[i,0] #(F1[i+1, 0, 0] + 2 * F1[i, 1, 0] + 2 * F1[i, 0, 1] + F1[i-1, 0, 0])/6
                    
                elif B[i,j,k] == 7:
                    F2[i,j,k] = b_min[i,k] #y0[i,-1] #(F1[i+1, 0, -1] + 2 * F1[i, 1, -1] + 2 * F1[i, 0, -2] + F1[i-1, 0, -1])/6
                    
                elif B[i,j,k] == 8:
                    F2[i,j,k] = b_max[i,k]# y1[i,0]# (F1[i+1, -1, 0] + 2 * F1[i, -2, 0] + 2 * F1[i, -1, 1] + F1[i-1, -1, 0])/6
                    
                elif B[i,j,k] == 9:
                    F2[i,j,k] = b_max[i,k] #y0[i,-1]# (F1[i+1, -1, -1] + 2 * F1[i, -2, -1] + 2 * F1[i, -1, -2] + F1[i-1, -1, -1])/6
    return F2




@nb.njit(boundscheck=True)
def fdm_weighting_2D(F1, F2, B, D):
    """
    Finite difference solver for drift potential (Laplace equation).

    - Uses a 2D 4-point stencil
    - Neumann boundary conditions on edges and corners
    - Dirichlet conditions enforced via mask B
    - Allow to fixe the boundary condition for the 3D calculation field 
    """
    F2 = F1.copy()
    for i in range(1, F1.shape[0] - 1): # Dirichlet conditions - let field[0] = a; field[-1] = b
        for j in range(F1.shape[1]):
                """ Equipotential case """
                if B[i,j] == 0:
                    continue
                    """ general case"""
                elif B[i,j] == 1 or B[i,j] == 3:
                    F2[i,j] = (D[i+1,j]  * F1[i+1,j] + D[i,j+1] * F1[i,j+1]  + D[i-1,j] * F1[i-1,j] + D[i,j-1] * F1[i,j-1]) / (D[i+1,j] + D[i,j+1] + D[i-1,j] + D[i,j-1])
                    """ fixe to 0 far away from the readout strip"""
                #elif B[i,j] == 4 or B[i,j] == 5 or B[i,j] == 6 or B[i,j] == 7 or B[i,j] == 8 or B[i,j] == 9:
                    #F2[i,0] = 0
    return F2



@nb.njit(boundscheck=True)
def fdm_weighting_2D_test(F1, F2, *args):
    """
    Finite difference solver for drift potential (Laplace equation).

    - Uses a 2D 4-point stencil
    - Neumann boundary conditions on edges and corners
    - Dirichlet conditions enforced via mask B
    - Allow to fixe the boundary condition for the 3D calculation field 
    """
    #F2 = F1.copy()
    B = args[0]
    for i in range(1, F1.shape[0] -1): # Dirichlet conditions - let field[0] = a; field[-1] = b
        for j in range(1, F1.shape[1] - 1):
        #for j in range(1, F1.shape[1] -1):
                """ Equipotential case """
                if B[i,j] == 0:
                    continue
                    """ general case"""
                elif B[i,j] == 3:                  
                    F2[i,j] =  (F1[i+1,j] + F1[i,j+1] + F1[i-1,j] + F1[i,j-1]) / 4
                    """ fixe to 0 far away from the readout strip"""
                #elif B[i,j] == 4 or B[i,j] == 5 or B[i,j] == 6 or B[i,j] == 7 or B[i,j] == 8 or B[i,j] == 9:
                    #F2[i,0] = 0
    return F2



@nb.njit
def fdm_weighting_2D_SOR(F, B, omega):

    delta_max = 0.0
    residual_max = 0.0
    for i in range(1, F.shape[0] - 1):
        for j in range(1, F.shape[1] - 1):

            # Cellules équipotentielles : on ne touche pas
            if B[i, j] == 0:
                continue



            old_value = F[i, j]
            # Calcul du résidu avant mise à jour
            residual = (
                F[i+1, j] +
                F[i-1, j] +
                F[i, j+1] +
                F[i, j-1] -
                4.0 * old_value
            )

            residual_abs = abs(residual)

            if residual_abs > residual_max:
                residual_max = residual_abs
            # Valeur obtenue par le stencil de Laplace
            v_jacobi = (
                F[i+1, j] +
                F[i-1, j] +
                F[i, j+1] +
                F[i, j-1]
            ) / 4.0

            # Mise à jour SOR
            new_value = (
                old_value +
                omega * (v_jacobi - old_value)
            )

            F[i, j] = new_value

            # Variation maximale
            delta = abs(new_value - old_value)

            if delta > delta_max:
                delta_max = delta

    return F, delta_max,residual_max




