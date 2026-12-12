#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Created on Thu Feb 16 09:33:56 2023

This script performs a 3D Drift Field calculation using the Finite Difference Method (FDM).
The computation is based on the anode technology using a stack of perforated 
Printed Circuit Boards (PCBs) for the Single Phase Vertical Drift from the DUNE project.

@author: pinchault
"""

import numpy as np
import time as time

from geometry import build_geom

import build_field

from field_calc import finite_difference as fdm

from field_calc import setup_fdm

from settings import parameters
from settings import args
from settings import filesIO


from physics import materials

# -------------------------------
# Geometry and parameters
# -------------------------------
args = args.drift() # Argument parsing
params = parameters.get_parameters(args.setup)
g = params['geometry']
p = params['physics']


def main():
    pcb = build_geom.PCB(g['ny'] + 1, g['nz'] + 1, g['step'], g['hole_radius'])

    plane = pcb.hex_pattern(Ly = g['Ly'], Lz = g['Lz'], shift =  0.0)
    plane_shifted = pcb.hex_pattern(Ly = g['Ly'], Lz = g['Lz'], shift = g['shift'])

    pcb.plot(plane_shifted, "PCB – Base Pattern")

    builder = build_field.PotentialField(plane, plane_shifted, g['nx'], g['ny'] + 1, g['nz'] + 1, 
                            g['idx_shield'], g['idx_ind1'], g['idx_ind2'], g['idx_coll'], g['idx_drift'], g['idx_ground'],
                            materials.LiquidArgon.dielectric_permitivity, materials.FR4.dielectric_permitivity, materials.Copper.dielectric_permitivity)

    drift_potential, diel, boundary = builder.set_drift(p['V_drift'], p['V_shield'], p['V_ind1'], p['V_ind2'], p['V_coll'], p['V_ground'])
    
    #drift_potential, diel, boundary = builder.set_drift(0, 0, 0, 0, 0, 0)
    shaper = build_geom.FieldShaper(g['n_strip'])


    # -------------------------------
    # Field calculation
    # -------------------------------

    cfg_fdm = setup_fdm.FDMConfig(
        fdm_func=fdm.fdm_drift,
        stopping_criterion=np.float32(args.conv),
        delta = np.float64(500.),
        n_iter = np.int64(0)
    )
    cfg_fdm_SOR = setup_fdm.FDMConfig(
        fdm_func=fdm.fdm_drift_SOR,
        stopping_criterion=np.float32(args.conv),
        delta = np.float64(500.),
        n_iter = np.int64(0)
    )

    tstart = time.time()
    drift_potential = setup_fdm.solve_fdm_SOR(drift_potential, boundary, diel, cfg_fdm_SOR)
    #drift_potential = setup_fdm.solve_fdm(drift_potential, boundary, diel, cfg_fdm)
    tstop = time.time()
    # Reshape field to match geometry
    shaper = build_geom.FieldShaper(g['n_strip'])
    drift_potential = shaper.extend_volume(drift_potential, axis = 1)
    drift_potential = shaper.extend_volume(drift_potential, axis = 2)

    # Compute electric field components
    setup_electric_field = build_field.ElectricField(g['hx'], g['hyz'])
    E = setup_electric_field.compute_field(drift_potential, "drift")
    pcb.plot_2d_field(drift_potential[g['idx_ind1']], "Drift Potential at Induction 1 Plane with Nodes")
    
    runtime = tstop - tstart
    return drift_potential, E, runtime

# -------------------------------
# Main execution
# -------------------------------

print("Welcome to the drift field calculation\n")
print("#" * 40)
print("\nSettings used:")
print("Voltage bias setup: shield = %.2f V ; view0 = %.2f V ; view1 = %.2f V ; view2 = %.2f V"
      % (p['V_shield'], p['V_ind1'], p['V_ind2'], p['V_coll']))
print("Step: %.2f mm" % g['step'])
print("\n" + "#" * 40 + "\n")

print("Ly:", g['Ly'])
print("Lz:", g['Lz'])
print("Holes shifted setup:", g['shift'])
print("Convergence criterion:", args.conv)

drift_potential, electric_field, runtime = main()


# Save results
f_io = filesIO.FieldIO(params['paths']['base'])
f_io.save_field(drift_potential, electric_field[0], electric_field[1], electric_field[2], 
                namefile = args.namefile, type_field="drift")

f_io.save_parameters(g, p, args, runtime)

print("Field calculation took %.2f s for convergence criterion: %s V" % (runtime, args.conv)) 
