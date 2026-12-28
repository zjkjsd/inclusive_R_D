# photon efficiency weight of the photons that pass the ROE cuts of 3_Reconstruction_2611.py, generic MC
import numpy as np
import basf2 as b2
import modularAnalysis as ma
import stdPhotons
from variables import variables as vm
from ROOT import Belle2

b2.conditions.append_globaltag(ma.getAnalysisGlobaltag())
b2.conditions.prepend_globaltag('performance_release08_20261126')
path = b2.Path()
ma.inputMdstList(filelist='from_command_line.root', path=path)
stdPhotons.stdPhotons(listtype='base', beamBackgroundMVAWeight='MC16rd', fakePhotonMVAWeight='MC16rd', path=path)
table = 'PhotonEfficiencyDataMCRatio'
ma.addPhotonEfficiencyRatioVariables(['gamma:base'], table, path=path)
ma.cutAndCopyList('gamma:roe', 'gamma:base', '0.05 < clusterE < 5.5 and thetaInCDCAcceptance and abs(clusterTiming) < 200 and '
                  'abs(clusterTimeNorm90) < 3 and beamBackgroundSuppression > 0.5 and fakePhotonSuppression > 0.1', path=path)


class Weights(b2.Module):
    def initialize(self):
        self.rows = {'gamma:base': [], 'gamma:roe': []}

    def event(self):
        for name, rows in self.rows.items():
            photons = Belle2.PyStoreObj(name).obj()
            for i in range(photons.getListSize()):
                p = photons.getParticle(i)
                rows.append([vm.evaluate(v, p) for v in ('E', 'theta', f'extraInfo({table}_Weight)', 'mcPDG')])

    def terminate(self):
        for name, rows in self.rows.items():
            E, theta, w, pdg = np.array(rows, dtype=float).T
            print(f'\n{name}: {len(E)} photons, {np.mean(pdg == 22):.3f} matched to a true photon. Below: the true ones')
            print('      E [GeV]   photons   no weight   <=0   0 to 1   1 to 1.2    >1.2   mean w   sum(1-w)   sum(w-1)')
            edges = [0, 0.03, 0.05, 0.1, 0.2, 0.5, 1, 20]
            for lo, hi in list(zip(edges[:-1], edges[1:])) + [(0, 20)]:
                x = w[(pdg == 22) & (E >= lo) & (E < hi)]
                ok = x[x > 0]
                print(f'{lo:6.2f}-{hi:5.2f} {len(x):9d} {np.isnan(x).sum():11d} {(x <= 0).sum():5d} {((x > 0) & (x < 1)).sum():8d} '
                      f'{((x >= 1) & (x <= 1.2)).sum():10d} {(x > 1.2).sum():7d} {ok.mean() if len(ok) else np.nan:8.4f} '
                      f'{(1 - ok[ok < 1]).sum():10.1f} {(ok[ok > 1] - 1).sum():10.1f}')
            t = theta[np.isnan(w)] * 180 / np.pi
            if len(t):
                print('  photons without a weight: theta from', t.min(), 'to', t.max(), 'degrees, median E', np.median(E[np.isnan(w)]))
            print('  the largest weights:', np.unique(w[~np.isnan(w)])[-5:])


path.add_module(Weights())
b2.process(path)
