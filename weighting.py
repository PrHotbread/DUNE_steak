#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from settings import args
import time as time



from geometry import build_geom
import build_field
from field_calc import finite_difference as fdm
from field_calc import setup_fdm

from settings import parameters
from settings import filesIO

from physics import materials


print("\nField Calculation by iterative method !\n")


# -------------------------------
# Geometry and parameters
# -------------------------------
args = args.weighting() # Argument parsing
params = parameters.get_parameters(args.setup)

g = params['geometry']
w = params['weighting']
p = params['physics']

def extract_boundary_planes(field):
    return field[:, 0, :].copy(), field[:, -1, :].copy()

print("Welcome to the weighting field calculation")
print("\n")
print(40*"#")
print("\n")
print("Settings used:")
print("View: %s " %(args.view))
print("Step: %0.2f mm" %g['step'])
print("\n")
print(40*"#")
print("\n")

""" Initialization of the initial conditions --> set strip, view, boundary and dielectric """
#view, view2D = set_view(args.view)

pcb = build_geom.PCB(g['ny'] + 1, g['nz'] + 1, g['step'], g['hole_radius'])

plane = pcb.hex_pattern(Ly = g['Ly'], Lz = g['Lz'], shift = 0)
plane_shifted = pcb.hex_pattern(Ly = g['Ly'], Lz = g['Lz'], shift = g['shift'])

shaper_2D = build_geom.FieldShaper(w['n_strip_2D'])

builder_2D = build_field.PotentialField(plane, plane_shifted, w['nx_2D'], g['ny'] + 1, g['nz'] + 1, 
                               w['idx_shield_2D'], w['idx_ind1_2D'], w['idx_ind2_2D'], w['idx_coll_2D'], g['idx_drift'], g['idx_ground'],
                               materials.LiquidArgon.dielectric_permitivity, materials.FR4.dielectric_permitivity, materials.Copper.dielectric_permitivity)





weighting_potential_2D, diel_2D, boundary_2D = builder_2D.set_weighting_2D(w['n_strip_2D'], g['step'], g['shift'], args.view, shaper_2D)
#plot.plot_weighting(weighting_potential, args.namefile, view)

print("Weighting_2D shape = ", weighting_potential_2D.shape)
print("Diel_2D shape = ", diel_2D.shape)
print("Boundary_2D shape = ", boundary_2D.shape)

pcb.plot_2d_field(weighting_potential_2D, "Weighting Potential at Induction 1 Plane with Nodes")

cfg_2D = setup_fdm.FDMConfig(
    fdm_func=fdm.fdm_weighting_2D_SOR,
    stopping_criterion=1e-5,
    delta = np.float64(500.),
    n_iter = np.int64(0)
)


""" Field calculation """
tstart=time.time()
#weighting_potential_2D = setup_fdm.solve_fdm(weighting_potential_2D, boundary_2D, diel_2D, cfg_2D)
weighting_potential_2D = setup_fdm.solve_fdm_SOR(weighting_potential_2D, boundary_2D, cfg_2D)
print(boundary_2D)
tstop=time.time()
print("Field calculation took %.2f s to run for a stopping convergence criterion -: %s V"%((tstop-tstart), args.conv))

pcb.plot_2d_field(weighting_potential_2D, "Weighting Potential at Induction 1 Plane with Nodes")


shaper_3D = build_geom.FieldShaper(g['n_strip'])
builder_3D = build_field.PotentialField(plane, plane_shifted, g['nx'], g['ny'] + 1, g['nz'] + 1, 
                               g['idx_shield'], g['idx_ind1'], g['idx_ind2'], g['idx_coll'], g['idx_drift'], g['idx_ground'],
                               materials.LiquidArgon.dielectric_permitivity, materials.FR4.dielectric_permitivity, materials.Copper.dielectric_permitivity)


weighting_potential_3D, diel_3D, boundary_3D = builder_3D.set_weighting_3D(g['n_strip'], g['step'], g['shift'], args.view, weighting_potential_2D, shaper_3D)

b_min, b_max = builder_3D.extract_boundary_planes(weighting_potential_3D)


cfg_3D = setup_fdm.FDMConfig(
    fdm_func=fdm.fdm_weighting_boundary,
    stopping_criterion=float(args.conv),
    delta = float(500.),
    n_iter = int(0),
    b_min=b_min,
    b_max=b_max
)


""" Field calculation """
tstart=time.time()
print("Field shape", weighting_potential_3D.shape)

weighting_potential_3D = setup_fdm.solve_fdm(weighting_potential_3D, boundary_3D, diel_3D, cfg_3D)

tstop=time.time()

print("Field calculation took %.2f s to run for a stopping convergence criterion -: %s V"%((tstop-tstart), args.conv))
#plot.plot_pattern(weighting_potential[params["idx_coll"], :, :], params)


weighting_potential_3D = shaper_3D.extend_volume(weighting_potential_3D, axis = 2)
pcb.plot_2d_field(weighting_potential_3D[g['idx_ind2']], "Weighting Potential at Induction 1 Plane with Nodes")
setup_electric_field = build_field.ElectricField(g['hx'], g['hyz'])
E = setup_electric_field.compute_field(weighting_potential_3D, "weighting")

f_io = filesIO.FieldIO(params['paths']['base'])
f_io.save_field(weighting_potential_3D, E[0], E[1], E[2], namefile = args.namefile, type_field="weighting", view=args.view)

#save_field(weighting_potential, Ex, Ey, Ez, g['path'], "weighting", args.namefile, args.view)

#plot.plot_weighting(weighting_potential, args.namefile, view)