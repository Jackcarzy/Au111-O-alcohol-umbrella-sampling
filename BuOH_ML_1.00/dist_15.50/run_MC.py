from __future__ import print_function
from simtk.openmm.app import *
from simtk.openmm import *
from simtk.unit import *
from sys import stdout
import urllib.request
from time import gmtime, strftime
from datetime import datetime
from MC import *
import os, sys
import numpy as np
from openmmplumed import PlumedForce

simulation_length = 50 # ns -- umbrella production for window O_OH.z = 15.50 A
write_frequency = 100000
NPT = False
sys.setrecursionlimit(16000)

home = os.getcwd()
ffdir_path = os.path.join(home,'ffdir')

out_dir = 'output_files'
if not os.path.isdir(out_dir): os.mkdir(out_dir)
pdb_files = ['PA4_ML_1.00.pdb']
residue_files = ['Au_spce_residues.xml', 'alcohols_residues.xml']
ff_files = ['Au_spce_electrode.xml', 'LIG.PA4.xml']

# Input for biasing:
plumed_input = '''
    UNITS LENGTH=A TIME=fs
    O_OH: POSITION ATOM=5604
    C_TM: POSITION ATOM=5605
    # Static umbrella restraint for this window
    restraint: RESTRAINT ARG=O_OH.z AT=15.50 KAPPA=20.0
    PRINT ARG=O_OH.z,C_TM.z,O_OH.x,O_OH.y,C_TM.x,C_TM.y,restraint.bias STRIDE=250 FILE=COLVAR
'''

MMsys = MM_base(pdb_list = [os.path.join(ffdir_path, f) for f in pdb_files], residue_xml_list = [os.path.join(ffdir_path, f) for f in residue_files], ff_xml_list = [os.path.join(ffdir_path, f) for f in ff_files])

MMsys.system.addForce(PlumedForce(plumed_input))

MMsys.select_surface_atoms(z_position=9.418000)
MMsys.apply_surface_charge_density(scd_microC_cm2=16.000000, anode_z=9.418000, cathode_z=98.001000)
MMsys.neutralize_net_charge_hollow()

net_charge = MMsys.compute_net_charge()
if abs(net_charge) > 1e-6:
    raise ValueError(f"System is not charge neutral: {net_charge:.12g} e")

for i in range(MMsys.system.getNumForces()):
    f = MMsys.system.getForce(i)
    type(f)
    f.setForceGroup(i)

#MMsys.set_platform('CPU')
MMsys.set_platform('CUDA')

MMsys.set_trajectory_output(os.path.join(home,out_dir,'md_output.dcd'), write_frequency=write_frequency)

print('Starting Simulation...')
t1 = datetime.now()

state = MMsys.simmd.context.getState(getEnergy=True,getForces=True,getVelocities=True,getPositions=True,enforcePeriodicBox=True)

# write initial pdb with drude oscillators
position = state.getPositions()
MMsys.simmd.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
MMsys.pdb.writeFile(MMsys.simmd.topology, position, open(os.path.join(home,out_dir,'start_drudes.pdb'), 'w'))

# initial energies
print(str(state.getKineticEnergy()))
print(str(state.getPotentialEnergy()))
for j in range(MMsys.system.getNumForces()):
   f = MMsys.system.getForce(j)
   print(type(f), str(MMsys.simmd.context.getState(getEnergy=True, groups=2**j).getPotentialEnergy()))

# setup electrode for MC code
celldim = MMsys.simmd.topology.getUnitCellDimensions()
print(celldim)
MMsys.MC = MC_parameters(MMsys.temperature, celldim, electrode_move="Anode", pressure = 1.0*bar, barofreq = 100, shiftscale = 0.2 )

MMsys.initialize_electrodes(MMsys)
MMsys.initialize_electrolyte()

print ('Minimizing...')
MMsys.simmd.minimizeEnergy(tolerance=0.0001)
print ('Done minimizing!')

# loop length = simulation_length * 10^6 / write_frequency
loop_range = int( simulation_length * 1000000 / write_frequency ) # output every 1 ps

g = open(os.path.join(home,out_dir,'energies.out'),'w+')
for i in range(loop_range):
    if NPT:
        MMsys.MC_Barostat_step()
    else:
    	MMsys.simmd.step(write_frequency)
    
    state = MMsys.simmd.context.getState(getEnergy=True,getForces=True,getPositions=True)
    print("time (ps) " , float(i))
    print('Kinetic:',str(state.getKineticEnergy()))
    print('Potential:',str(state.getPotentialEnergy()))
    g.write('Kinetic: %s\n' % state.getKineticEnergy())
    g.write('Potential: %s\n' % state.getPotentialEnergy())
    for j in range(MMsys.system.getNumForces()):
        f = MMsys.system.getForce(j)
        print(type(f), str(MMsys.simmd.context.getState(getEnergy=True, groups=2**j).getPotentialEnergy()))
        g.write('%s %s\n' % (type(f), str(MMsys.simmd.context.getState(getEnergy=True, groups=2**j).getPotentialEnergy())))
    g.flush()
g.close()

print('Done!')

sys.exit()

