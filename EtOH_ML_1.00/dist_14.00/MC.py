from simtk.openmm.app import *
from simtk.openmm import *
from simtk.unit import *
from sys import stdout
import random
import numpy
import subprocess
import sys
from OPLS_LJ import OPLS_LJ
import numpy as np
import matplotlib.pyplot as plt
from MDAnalysis.lib.distances import distance_array

class MM_base(object):
    def __init__(self, pdb_list, residue_xml_list, ff_xml_list, **kwargs):
        self.temperature=300*kelvin
        self.friction = 1/picosecond
        self.timestep = 0.001*picosecond
        self.cutoff = 1.4*nanometer
        self.nonbonded_method = 'PME'
	
        self.pressure = 1.0*atmosphere
        self.barofreq = 100
        self.NPT = False

        if 'temperature' in kwargs :
            self.temperature = int(kwargs['temperature'])*kelvin
        if 'friction' in kwargs :
            self.friction = int(kwargs['friction'])/picosecond
        if 'timestep' in kwargs :
            self.timestep = float(kwargs['timestep'])*picosecond
        if 'cutoff' in kwargs :
            self.cutoff = float(kwargs['cutoff'])*nanometer
        if 'nonbonded_method' in kwargs :
            self.nonbonded_method = kwargs['nonbonded_method']

        for residue_file in residue_xml_list:
            Topology().loadBondDefinitions(residue_file)

        self.pdb = PDBFile( pdb_list[0] )
        # create modeller
        self.modeller = Modeller(self.pdb.topology, self.pdb.positions)
        # create force field
        self.forcefield = ForceField(*ff_xml_list)

        self.modeller.addExtraParticles(self.forcefield) # creates drudes
        
        # create openMM system object
        self.system = self.forcefield.createSystem(self.modeller.topology, nonbondedCutoff=self.cutoff, rigidWater=True)
        #self.system = self.forcefield.createSystem(self.modeller.topology, nonbondedCutoff=self.cutoff, constraints=HBonds, rigidWater=True)
        self.system = OPLS_LJ(self.system)
        # get force types and set method
        self.nbondedForce = [f for f in [self.system.getForce(i) for i in range(self.system.getNumForces())] if type(f) == NonbondedForce][0]
        self.customNonbondedForce = [f for f in [self.system.getForce(i) for i in range(self.system.getNumForces())] if type(f) == CustomNonbondedForce][0]

        self.integrator = LangevinIntegrator(self.temperature, self.friction, self.timestep)

        # set long-range interaction method
        if self.nonbonded_method == 'NoCutoff':
            print( "setting NonbondedForce method to NoCutoff" )
            self.nbondedForce.setNonbondedMethod(NonbondedForce.NoCutoff)
        elif self.nonbonded_method == 'PME':
            print( "setting NonbondedForce method to PME" )
            self.nbondedForce.setNonbondedMethod(NonbondedForce.PME)
        else:
            print ('No such method for nbondedForce (long range interaction method not set correctly in MM_base)')
            sys.exit()

        if self.customNonbondedForce :
            print( "setting CustomNonbondedForce method to CutoffPeriodic" )
            self.customNonbondedForce.setNonbondedMethod(min(self.nbondedForce.getNonbondedMethod(),NonbondedForce.CutoffPeriodic))

    def set_trajectory_output( self, filename , write_frequency , append_trajectory=False, checkpointfile = None , write_checkpoint_frequency = 10000 ):
        self.simmd.reporters = []
        self.simmd.reporters.append(DCDReporter(filename, write_frequency, append=append_trajectory))
        # add checkpointing reporter if input
        if checkpointfile :
            self.simmd.reporters.append(CheckpointReporter(checkpointfile, write_checkpoint_frequency))

    def set_platform( self, platformname ):
        if platformname == 'Reference':
            self.platform = Platform.getPlatformByName('Reference')
            self.simmd = Simulation(self.modeller.topology, self.system, self.integrator, self.platform)
        elif platformname == 'CPU':
            self.platform = Platform.getPlatformByName('CPU')
            self.simmd = Simulation(self.modeller.topology, self.system, self.integrator, self.platform)
        elif platformname == 'OpenCL':
            self.platform = Platform.getPlatformByName('OpenCL')
            self.simmd = Simulation(self.modeller.topology, self.system, self.integrator, self.platform)
        elif platformname == 'CUDA':
            self.platform = Platform.getPlatformByName('CUDA')
            self.properties = {'Precision': 'mixed'}
            self.simmd = Simulation(self.modeller.topology, self.system, self.integrator, self.platform, self.properties)
        else:
            print(' Could not recognize platform selection ... ')
            sys.exit(0)
        self.simmd.context.setPositions(self.modeller.positions)

    def compute_net_charge(self):
        net_charge = 0
        for res in self.modeller.topology.residues():
            for atom in res._atoms:
                (q_i, sig, eps) = self.nbondedForce.getParticleParameters(atom.index)
                net_charge += q_i._value
        return net_charge

    def find_nearest_au_atoms(self, hydroxyl_pos, surface_positions, surface_indices, box_vectors):
        """
        Uses MDAnalysis distance_array to find the 7 nearest surface Au atoms to a hydroxyl group,
        using [lx, ly, lz, alpha, beta, gamma] format for PBC box.
        """
        # Convert OpenMM Vec3 positions to NumPy arrays
        hydroxyl_pos = np.array(hydroxyl_pos).reshape((1, 3))
        surface_positions = np.array(surface_positions)
    
        # Convert OpenMM box vectors to lengths and angles
        a = np.array([box_vectors[0][0]._value, box_vectors[0][1]._value, box_vectors[0][2]._value])
        b = np.array([box_vectors[1][0]._value, box_vectors[1][1]._value, box_vectors[1][2]._value])
        c = np.array([box_vectors[2][0]._value, box_vectors[2][1]._value, box_vectors[2][2]._value])
    
        lx = np.linalg.norm(a)
        ly = np.linalg.norm(b)
        lz = np.linalg.norm(c)
    
        alpha = np.degrees(np.arccos(np.dot(b, c) / (ly * lz)))
        beta  = np.degrees(np.arccos(np.dot(a, c) / (lx * lz)))
        gamma = np.degrees(np.arccos(np.dot(a, b) / (lx * ly)))
    
        box = [lx, ly, lz, alpha, beta, gamma]  # Format required by MDAnalysis
    
        # Compute distances
        dists = distance_array(hydroxyl_pos, surface_positions, box=box)[0]
        nearest_indices = np.argsort(dists)[:7]
    
        return [surface_indices[i] for i in nearest_indices]

    
    def select_surface_atoms(self, resname='ELC', z_position=9.418, tol=0.0001):
        """
        Identifies the topmost layer of the lowest z-value electrode slab.
        
        Parameters:
            resname (str): The residue name of the electrode atoms (default 'ELC').
            tol (float): Tolerance in Å for selecting atoms in the topmost layer.
        
        Returns:
            surface_indices (list): Indices of atoms in the surface layer.
            surface_positions (list of Vec3): Positions of selected surface atoms.
        """
        # Extract positions of all electrode atoms
        electrode_positions = []
        electrode_indices = []
    
        for res in self.modeller.topology.residues():
            if res.name == resname:
                for atom in res._atoms:
                    pos = self.modeller.positions[atom.index]._value
                    electrode_positions.append((pos[2], atom.index, pos))  # Store z-value, index, and full position
                    electrode_indices.append(atom.index)

        surface_indices = []
        surface_positions = []
    
        for z, index, pos in electrode_positions:
            if abs(z - (z_position/10)) < tol:
                surface_indices.append(index)
                surface_positions.append(pos)
    
        print(f"Identified {len(surface_indices)} surface atoms in the lowest slab.")
        return surface_indices, surface_positions

    def neutralize_net_charge_hollow(self):
        net_charge = self.compute_net_charge()
        print('Initial net charge:', net_charge)
    
        # Get box vectors for PBC handling
        box_vectors = self.pdb.topology.getPeriodicBoxVectors()
    
        surface_indices, surface_positions = self.select_surface_atoms()
        
        # Find hydroxyl oxygens (HDX))
        hydroxyl_positions = []
        hydroxyl_charges = []
        for res in self.modeller.topology.residues():
            if res.name == 'HDX':  # Hydroxyl groups
                hydroxyl_charge = 0
                for atom in res._atoms:
                    if atom.element.symbol == 'O':  # Select only the oxygen
                        hydroxyl_positions.append(self.modeller.positions[atom.index]._value)
                        (q_i, _, _) = self.nbondedForce.getParticleParameters(atom.index)
                        hydroxyl_charge += q_i._value
                    else:
                        (q_i, _, _) = self.nbondedForce.getParticleParameters(atom.index)
                        hydroxyl_charge += q_i._value
                hydroxyl_charges.append(hydroxyl_charge)
    
        # Dictionary to store charge updates for each Au atom
        charge_updates = {idx: 0.0 for idx in surface_indices}
    
        box_vectors = self.pdb.topology.getPeriodicBoxVectors()
        # Assign neutralizing charge to three nearest Au atoms for each hydroxyl
        for hydroxyl_pos, hydroxyl_charge in zip(hydroxyl_positions, hydroxyl_charges):
            nearest_au_atoms = self.find_nearest_au_atoms(hydroxyl_pos, surface_positions, surface_indices, box_vectors)
            charge_per_au = -1*hydroxyl_charge / 7  # Spread charge evenly among 3 Au atoms
            for au_idx in nearest_au_atoms:
                charge_updates[au_idx] += charge_per_au
    
        # Apply charge updates to Au atoms
        surface_charges = []
        for au_idx, charge_correction in charge_updates.items():
            (q_i, sig, eps) = self.nbondedForce.getParticleParameters(au_idx)
            self.nbondedForce.setParticleParameters(au_idx, q_i._value + charge_correction, sig, eps)
            surface_charges.append(q_i._value + charge_correction)
    
        # Final charge verification
        net_charge = self.compute_net_charge()
        print('Final net charge:', net_charge)
        plot_surface_charges(surface_positions, surface_charges, hydroxyl_positions)

    def apply_surface_charge_density(self, scd_microC_cm2, anode_z=9.418, cathode_z=98.001):
        """
        Applies a given surface charge density to the anode and cathode by modifying the charges of surface atoms.
        
        Parameters:
            scd_microC_cm2 (float): Surface charge density in microCoulombs per cm^2.
        """
        # Convert microCoulombs/cm² to elementary charges (e)
        e_per_microC = 6.241509074e12  # elementary charges per microCoulomb
        scd_e_per_nm2 = scd_microC_cm2 * e_per_microC * (1e-14)  # Convert from µC/cm² to e/nm²
        print (scd_microC_cm2, scd_e_per_nm2)
    
        # Get the box dimensions (assuming orthorhombic or triclinic cell)
        box_vectors = self.pdb.topology.getPeriodicBoxVectors()
        xy_area_nm2 = np.linalg.norm(np.cross(box_vectors[0]._value, box_vectors[1]._value))  # xy-plane area in nm²
    
        # Compute total charge per electrode (anode and cathode)
        total_charge_e = scd_e_per_nm2 * xy_area_nm2  # Total charge in elementary charges
    
        # Identify the surface atoms for both electrodes
        anode_indices, anode_positions = self.select_surface_atoms(z_position=anode_z)  # Anode (lower electrode top layer)
        cathode_indices, cathode_positions = self.select_surface_atoms(z_position=cathode_z)  # Cathode (upper electrode bottom layer)
    
        # Compute charge per surface atom
        charge_per_anode_atom = total_charge_e / len(anode_indices)
        charge_per_cathode_atom = -total_charge_e / len(cathode_indices)  # Equal and opposite
    
        print(f"Applying ±{scd_microC_cm2} µC/cm²:")
        print(f"  Anode atoms: {len(anode_indices)} → +{charge_per_anode_atom:.4f} e each")
        print(f"  Cathode atoms: {len(cathode_indices)} → {charge_per_cathode_atom:.4f} e each")
    
        # Apply charge modifications while preserving previous adjustments
        for anode_idx in anode_indices:
            (q_i, sig, eps) = self.nbondedForce.getParticleParameters(anode_idx)
            self.nbondedForce.setParticleParameters(anode_idx, q_i._value + charge_per_anode_atom, sig, eps)
    
        for cathode_idx in cathode_indices:
            (q_i, sig, eps) = self.nbondedForce.getParticleParameters(cathode_idx)
            self.nbondedForce.setParticleParameters(cathode_idx, q_i._value + charge_per_cathode_atom, sig, eps)
    
        # Compute final net charge for validation
        net_charge = self.compute_net_charge()
        print(f"Final net charge after charging electrodes: {net_charge:.6f} e")



    def initialize_electrodes(self, MMsys):
        self.Cathode = electrode(MMsys, electrode_resname='ELC', electrode_resid = 0)
        self.Anode   = electrode(MMsys, electrode_resname='ELC', electrode_resid = 1)
        Lgap1 = self.Cathode.max_z - self.Anode.min_z
        Lgap2 = self.Anode.max_z - self.Cathode.min_z
        self.Lcell = min(Lgap1,Lgap2)

    def initialize_electrolyte( self , Natom_cutoff=100):
        # make a set of electrolyte residue names, so that we don't have to keep counting atom numbers...
        electrolyte_names=set()
        # initialize list of electrolyte residue objects /atom indices
        self.electrolyte_residues=[]
        self.electrolyte_atom_indices=[]
        for res in self.simmd.topology.residues():
            if res.name in electrolyte_names:
                # add to electrolyte list
                self.electrolyte_residues.append(res)
                for atom in res._atoms:
                    self.electrolyte_atom_indices.append(atom.index)
            else:
                # this is a new residue name, see if its an electrolyte residue
                natoms = 0
                for a in res._atoms:
                    natoms+=1    
                if natoms < Natom_cutoff:
                    # this is an electrolyte residue
                    self.electrolyte_residues.append(res)
                    electrolyte_names.add( res.name )
                    # add to electrolyte list
                    for atom in res._atoms:
                        self.electrolyte_atom_indices.append(atom.index)
        

    def set_electrochemical_cell_parameters( self , positions , boxVecs ):
        # need to figure out Lcell, Lgap .  Get Lcell from first atoms in each electrode, assume electrodes are separated along z-axis

        # use z coord of 1st atom in each electrode to compute Lcell
        atom_index_cathode = self.Cathode.electrode_atoms[0].atom_index
        atom_index_anode   = self.Anode.electrode_atoms[0].atom_index

        # set these z coordinates, need these for analytic charge evaluation ...
        z_cath = positions[atom_index_cathode][2] / nanometer
        self.Cathode.set_z_pos(z_cath)
        z_anod = positions[atom_index_anode][2] / nanometer
        self.Anode.set_z_pos(z_anod)
        self.Lcell = abs(z_cath - z_anod)

        # now vacuum gap, = full z length of box minus Lcell
        self.Lgap = boxVecs[2][2] / nanometer - self.Lcell  # in nanometers ...

    def MC_Barostat_step( self ):
        print ('Attempting a MC step...', flush=True)
        # inner functions ...
        def metropolis(pecomp):
            if pecomp < 0.0 * self.MC.RT :
                return True
            elif (random.uniform(0.0,1.0) < numpy.exp(-pecomp/self.MC.RT)):
                return True
    
        def intra_molecular_vectors( residue_object , pos_ref, positions_array ):
            intra_vec = []
            # loop over atoms in residue
            for atom in residue_object._atoms:
                pos_res_i = positions_array[atom.index]
                vec_i = pos_res_i - pos_ref
                intra_vec.append(numpy.asarray(vec_i))
            return numpy.asarray(intra_vec)
    
    
        self.MC.ntrials += 1
    
        # ************** normal MD steps ****************
        self.simmd.step(self.MC.barofreq)
    
        # get final positions
        state = self.simmd.context.getState(getEnergy=True, getPositions=True)
        positions = state.getPositions().value_in_unit(nanometer)
    
        # energy before move
        oldE = state.getPotentialEnergy()
        # store positions
        oldpos = numpy.asarray(positions)
        newpos = numpy.asarray(positions)     
    
        # now generate trial move
        # randomly choose move distance ... (-1 , 1) Angstrom for now...
        deltalen = self.MC.shiftscale*(random.uniform(0, 1) * 2 - 1)
    
        # need a reference point for scaling relative positions.  Choose the stationary electrode for this.
        reference_atom_index = -1
        # Currently, can only move Anode, because we might have other conductors on Cathode (Buckyballs, nanotubes)
        # could easily generalize this to move other conductors as well, but haven't yet...
        if self.MC.electrode_move == "Anode" :
            reference_atom_index = self.Cathode.electrode_atoms[0].atom_index # since we are moving Anode, choose stationary cathode as reference...
            # move Anode
            for atom in self.Anode.electrode_atoms:
                newpos[atom.atom_index,2] += deltalen
            ## now see if we need to move any other chains in Anode
            #if len( self.Anode.electrode_extra_exclusions ) > 0 :
            #    for extra_anode_sheet in self.Anode.electrode_extra_exclusions :
            #        for index in extra_anode_sheet:
            #            newpos[index,2] += deltalen
        else:
            print( "Currently, can only move Anode in MC_Barostat_step...need to generalize for other Conductors ...")
            sys.exit()
    
        Lcell_old = self.Lcell
        Lcell_new = Lcell_old + deltalen
    
    
        N_electrolyte_mol=0
        # now loop over electrolyte molecules and move their COM
        for res in self.electrolyte_residues:
            N_electrolyte_mol += 1
            # use first atom in residue as reference...
            for atom in res._atoms:
                pos_ref = newpos[atom.index]
                break
            # get relative coordinates
            intra_vec = intra_molecular_vectors( res , pos_ref, newpos )
    
            # convert to coordinate system relative to stationary electrode ...
            pos_ref[2] = pos_ref[2] - newpos[reference_atom_index,2]
            # now scale this reference position by ratio of change in electrochemical cell volume
            pos_ref[2] = pos_ref[2] * Lcell_new / Lcell_old
            # now back to global coordinate system ...
            pos_ref[2] = pos_ref[2] + newpos[reference_atom_index,2]
            # now update positions of all atoms in this molecule
            index_in_molecule = 0
            for atom in res._atoms:
                newpos[atom.index] = pos_ref + intra_vec[index_in_molecule]
                index_in_molecule+=1
    
    
        #  Energy of trial move
        self.simmd.context.setPositions(newpos)
        statenew = self.simmd.context.getState(getEnergy=True,getPositions=True)
        newE = statenew.getPotentialEnergy()
   
        w = newE-oldE + self.MC.pressure*(deltalen * nanometer) - N_electrolyte_mol * self.MC.RT * numpy.log(Lcell_new/Lcell_old)
        print (w, newE, oldE, metropolis(w))
        if metropolis(w):
            print ('Move accepted')
            self.MC.naccept += 1
            # move is accepted, update electrochemical cell parameters...
            boxVecs = self.simmd.topology.getPeriodicBoxVectors()
            positions = statenew.getPositions()
            self.set_electrochemical_cell_parameters( positions, boxVecs )
        else:
            print ('Move rejected')
            # move is rejected, revert to old positions ...
            self.simmd.context.setPositions(oldpos)
    
        if self.MC.ntrials > 50 :
            #print(" After 50 more MC steps ...")
            #print("dE, exp(-dE/RT) ", w, numpy.exp(-w/ self.MC.RT))
            #print("Accept ratio for last 50 MC moves", self.MC.naccept / self.MC.ntrials)
            if (self.MC.naccept < 0.25*self.MC.ntrials) :
                self.MC.shiftscale /= 1.1
            elif self.MC.naccept > 0.75*self.MC.ntrials :
                self.MC.shiftscale *= 1.1
            # reset ...
            self.MC.ntrials = 0
            self.MC.naccept = 0


class MC_parameters(object):
    def __init__(self, temperature, celldim, electrode_move="Anode", pressure = 1.0*bar, barofreq = 25, shiftscale = 0.2 ):
        self.RT = BOLTZMANN_CONSTANT_kB * temperature * AVOGADRO_CONSTANT_NA     
        self.electrode_move = electrode_move
        self.pressure = pressure*celldim[0] * celldim[1] * AVOGADRO_CONSTANT_NA # convert pressure to force ...
        self.barofreq = barofreq
        self.shiftscale = shiftscale
        self.ntrials = 0
        self.naccept = 0

class atom_MM(object):
    def __init__(self, element, charge, atom_index , x , y , z ):
        self.element = element
        self.charge  = charge
        self.atom_index = atom_index
        self.x = x; self.y=y; self.z=z

        # this is vector normal to conductor surface at this atom.
        # will only be used by certain classes (e.g. Buckyball_Virtual)
        # we don't define getters/setters for this because it is so specialized...
        self.nx = 0.0; self.ny = 0.0; self.nz = 0.0

        # this will be set within specific child class
        self.area_atom = 0.0


class electrode(object):
    def __init__(self, MMsys, electrode_resname, electrode_resid):
        self.electrode_name = electrode_resname
        self.electrode_resid = electrode_resid
        self.electrode_atoms = []
        state = MMsys.simmd.context.getState(getEnergy=False,getForces=False,getVelocities=False,getPositions=True)
        positions = state.getPositions()

        for res in MMsys.simmd.topology.residues():
            if res.name == self.electrode_name and res.index == self.electrode_resid:
                for atom in res._atoms:
                    (q_i, sig, eps) = MMsys.nbondedForce.getParticleParameters(atom.index)
                    atom_object = atom_MM( 'Au' , q_i._value , atom.index, positions[atom.index][0]._value , positions[atom.index][1]._value , positions[atom.index][2]._value )
                    self.electrode_atoms.append( atom_object )
        #for atom_index in electrode_atom_dict[electrode_name]:
        #    #element = atom.element
        #    (q_i, sig, eps) = MMsys.nbondedForce.getParticleParameters(atom_index)
        #    atom_object = atom_MM( "Au" , q_i._value , atom_index, positions[atom_index][0]._value , positions[atom_index][1]._value , positions[atom_index][2]._value )
        #    self.electrode_atoms.append( atom_object )

        self.Natoms = len(self.electrode_atoms)
        
        electrode_zs = []
        for atom in self.electrode_atoms:
            electrode_zs.append(atom.z)
        self.min_z = max(electrode_zs)
        self.max_z = min(electrode_zs)

    def get_total_charge( self ):
        sumQ = 0.0
        for atom in self.electrode_atoms:
            sumQ += atom.charge
        return sumQ

    def set_z_pos(self, z):
        self.z_pos = z


def plot_surface_charges(surface_positions, surface_charges, hydroxyl_positions):
    """
    Plots the charges of surface atoms as a scatter plot in the xy plane,
    coloring each atom based on its charge. Hydroxyl group positions are also shown.

    Parameters:
        surface_positions (list of Vec3): Positions of surface atoms.
        surface_charges (list of float): Corresponding charges of surface atoms.
        hydroxyl_positions (list of Vec3): Positions of hydroxyl oxygen atoms.
    """
    # Extract x, y coordinates for surface atoms
    x_surface = [pos[0] for pos in surface_positions]
    y_surface = [pos[1] for pos in surface_positions]

    # Extract x, y coordinates for hydroxyl groups
    x_hydroxyl = [pos[0] for pos in hydroxyl_positions]
    y_hydroxyl = [pos[1] for pos in hydroxyl_positions]

    # Create scatter plot
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(x_surface, y_surface, c=surface_charges, cmap='coolwarm', edgecolors='k', s=50, label='Surface Atoms')
    plt.scatter(x_hydroxyl, y_hydroxyl, color='black', marker='x', s=80, label='Oxo O Positions')  # oxo oxygens as black 'x'

    # Add colorbar and labels
    plt.colorbar(scatter, label='Charge (e)')
    plt.xlabel('X Position (Å)')
    plt.ylabel('Y Position (Å)')
    plt.title('Surface Atom Charges and Oxo Positions')
    plt.legend()
    plt.savefig('surface_charges_and_oxygen.png', dpi=300)
    #sys.exit()



