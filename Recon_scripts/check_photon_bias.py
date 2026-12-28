"""Prints the photon energy bias tables of the performance tag, one per experiment: bin edges, weights, and the weight that photons
outside of the table get ("Out of range bin"). No input file. In a basf2 shell:

    basf2 check_photon_bias.py > photon_bias.log 2>&1
"""
import basf2 as b2
from ROOT import Belle2

EXPERIMENTS = [12, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 30, 31, 32, 33, 35]
TABLE = 'PhotonEnergyBiasCorrection'

b2.conditions.prepend_globaltag('performance_release08_20261126')


class PrintTable(b2.Module):
    def initialize(self):
        self.event_info = Belle2.PyStoreObj('EventMetaData')
        self.table = Belle2.PyDBObj(TABLE, Belle2.ParticleWeightingLookUpTable.Class())

    def beginRun(self):
        b2.B2INFO(f'===== {TABLE}, experiment {self.event_info.obj().getExperiment()}')
        self.table.obj().printParticleWeightingLookUpTable()


path = b2.Path()
path.add_module('EventInfoSetter', expList=EXPERIMENTS, runList=[1] * len(EXPERIMENTS), evtNumList=[1] * len(EXPERIMENTS))
path.add_module(PrintTable())
b2.process(path)
