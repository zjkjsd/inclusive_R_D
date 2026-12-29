# -*- coding: utf-8 -*-
"""Reconstruction for all samples: data and MC (generic, signal, gap modes), on- and off-resonance.

Successor of 2_Reconstruction.py, which stays as it was; what changed: docs/details/NEXT_REPROCESSING.md, sections 2 and 3.
Release: light-2611-makemake. One script and one selection for everything; do not mix with ntuples of other releases.
What still has to be settled, the samples, the test and the submission: docs/details/NEXT_REPROCESSING.md.

    basf2 3_Reconstruction_2611.py -i <mdst file> -o test.root -n 2000                        (MC, the default)
    basf2 3_Reconstruction_2611.py -i <mdst file> -o test.root -n 2000 -- --data_type Data    (data)

Output: trees B0_e, B0_mu (D and lepton of correct charge), B0_wc_e, B0_wc_mu (wrong charge), and the histogram
event_counter/expNum (processed events per experiment, before any selection).
Data and MC trees have the same variables, except the event-level truth, which only MC has.
"""
# +
import basf2 as b2
import modularAnalysis as ma
from variables import variables as vm
import variables.collections as vc
import variables.utils as vu
import vertex as vx
import argparse
import stdPhotons
import stdV0s

# ------------------------------------------------------------------------------------------------------------------
# Settings, to confirm before the first big submission (docs/details/NEXT_REPROCESSING.md, "To settle").
# One set of values for data and all MC. Global tag and photon table: from b2help-recommendation (2026-12-27).
# ------------------------------------------------------------------------------------------------------------------
# default of the option --data_type. For the data projects on the grid set 'Data' here (it is not tested how gbasf2 passes
# options to this script). A job whose input does not agree with it stops at once.
DATA_TYPE = 'MC'
# analysis global tag (photon MVAs). '' = basf2 looks it up in every job; for the production write the name from the log of
# the local test here ("Appending analysis GT: ..."), so that all projects use the same one
ANALYSIS_GT = 'analysis_tools_light-2611-makemake'
# global tag with the track corrections and clusterTimeNorm90: take the name printed by b2help-recommendation
PERFORMANCE_GT = 'performance_release08_20261126'
# photon energy bias correction, applied to data only: table name from b2help-recommendation ('' = not applied)
PHOTON_BIAS_TABLE = 'PhotonEnergyBiasCorrection'
# electronIDNN and muonIDNN of the lepton. With 0.6 the looser leptons are kept, for PID studies and as a sideband (0.6-0.9)
# to test the fake leptons in data. Events with two leptons above 0.9 are rejected in any case, so "PIDNN > 0.9 and
# nTightLep == 1", applied before the best candidate selection, gives the candidates of the 0.9 selection back (e trees:
# ell_BFbrems_electronIDNN). Their ROE variables can differ slightly if there is a second, looser lepton
LEPTON_PID_CUT = 0.6
# photons of the rest of event: minimal clusterE in GeV (forward endcap, barrel, backward endcap), and the timing cut.
# Forward and backward are above the 0.05 of the present ntuples, for the working group review (user, 2026-12-28).
# |clusterTimeNorm90| < 3 is the recommended cut (marked preliminary: check data / MC). Timing cut of the present ntuples: '[abs(clusterTiming) < formula(2*clusterErrorTiming)]'
ROE_GAMMA_E = (0.08, 0.05, 0.06)
ROE_GAMMA_TIME = '[abs(clusterTimeNorm90) < 3]'
# photon efficiency correction (data / MC) of the rest of event, MC only: second ROE mask eff_mask, '' = off
PHOTON_EFF_TABLE = 'PhotonEfficiencyDataMCRatio'
# extra K_L truth (tree MC_KL with every generated K_L, K_L clusters in the rest of event), all MC. On since step C1 (K_L matters)
KL_DETAILS = True
# K_S -> pi+ pi- candidates (tree KS), data and all MC: the K_S yield in data / MC measures the number of neutral kaons.
# KSHORT_CUT: loose cut on top of the standard list, '' = none (for example 'significanceOfDistance > 3' if the files get too big)
KSHORT_TREE = True
KSHORT_CUT = ''
# the full generated decay as text (branch __MCDecayString__ in the four candidate trees), MC only. On since the size test: 3 % of the file
MC_DECAY_TEXT = True


# ------------------------------------------------------------------------------------------------------------------
# Truth of both B mesons of the event: inputs of MCAmbulance and HAMMER, and of the gap mode templates
# ------------------------------------------------------------------------------------------------------------------
# Generator values in the lab frame, from the MCParticle itself (no smearing).
TRUTH_P4 = {'E': 'mcE', 'px': 'mcPX', 'py': 'mcPY', 'pz': 'mcPZ'}

# Decay tree of one B, as (path, quantities). The path is the list of daughter numbers from the B down:
# () the B; (0,) its first daughter; (0, 1) the second daughter of the first daughter; ...
# Always check the PDG codes: the number of the lepton depends on the decay.
#   D, D*, D** l nu (also the gap modes)   0 = X_c, 1 = lepton, 2 = neutrino, 3 and 4 = photons (PHOTOS)
#   D(*) pi l nu, D(*) eta l nu            0 = D(*), 1 = pi or eta, 2 = lepton, 3 = neutrino, 4 = photon
#   D(*) pi pi l nu                        0 = D(*), 1 and 2 = pi, 3 = lepton, 4 = neutrino
# (1, k) are tau daughters only if number 1 is a tau; (0, 0, k) are D* daughters only if (0, 0) is a D*.
TRUTH_TREE = [
    ((),        ('index', 'PDG', 'nDau', 'p4')),
    ((0,),      ('PDG', 'nDau', 'M', 'p4')),     # M is the generated D** mass (MCAmbulance)
    ((1,),      ('PDG', 'nDau', 'p4')),
    ((2,),      ('PDG', 'p4')),
    ((3,),      ('PDG', 'p4')),
    ((4,),      ('PDG', 'p4')),
    *[((i,),    ('PDG',)) for i in range(5, 10)],    # complete daughter list, for the decay class of this B
    ((0, 0),    ('PDG', 'nDau', 'p4')),          # e.g. D1' -> D*(0) pi(1)
    ((0, 1),    ('PDG', 'p4')),
    ((0, 2),    ('PDG', 'p4')),
    ((0, 3),    ('PDG', 'p4')),                  # photon of D** -> D(*) pi pi gamma (PHOTOS)
    ((0, 0, 0), ('PDG', 'p4')),
    ((0, 0, 1), ('PDG', 'p4')),
    ((1, 0),    ('PDG', 'p4')),
    ((1, 1),    ('PDG', 'p4')),
    ((1, 2),    ('PDG', 'p4')),
    ((1, 3),    ('PDG', 'p4')),
]


def truth_chain_variables():
    """List of (alias, basf2 expression) for the decay trees of the two true B mesons (mcB1, mcB2).

    Names: mcB<1|2>[_<daughter number>...]_<quantity>, e.g. mcB1_0_M = mass of the first daughter of B number 1,
    mcB2_1_2_px = p_x of the third daughter of daughter 1 (tau) of B number 2.
    Codes and counters are -1 where the particle does not exist; four-vectors and masses are NaN there.
    """
    out = []
    for b in (0, 1):
        for path, quantities in TRUTH_TREE:
            name = '_'.join([f'mcB{b + 1}'] + [str(i) for i in path])

            def expression(var):
                for i in reversed((b,) + path):
                    var = f'mcDaughter({i}, {var})'
                return f'genUpsilon4S({var})'

            for q in quantities:
                if q == 'p4':
                    out += [(f'{name}_{c}', expression(var)) for c, var in TRUTH_P4.items()]
                elif q == 'M':
                    out.append((f'{name}_M', expression('M')))
                else:
                    var = {'index': 'genParticleID', 'PDG': 'PDG', 'nDau': 'nMCDaughters'}[q]
                    out.append((f'{name}_{q}', f'ifNANgiveX({expression(var)}, -1.0)'))
    return out


def argparser():
    """
    Parse options as command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-MCdecay', "--printMCDecayTree",action="store_true",
                        help="print the MC truth decay tree for each event")
    parser.add_argument('-dtype', "--data_type", default=DATA_TYPE,
                        choices=['Data', 'MC',],
                        help="Specify the type of sample to run, Data or MC")
    
    return parser


if __name__ == "__main__":
    
    args = argparser().parse_args()
    is_mc = args.data_type == 'MC'

    analysis_gt = ANALYSIS_GT or ma.getAnalysisGlobaltag()
    b2.B2INFO(f"Appending analysis GT: {analysis_gt}")
    b2.conditions.append_globaltag(analysis_gt)
    b2.conditions.prepend_globaltag('pid_nn_release08_v1')
    b2.conditions.prepend_globaltag(PERFORMANCE_GT) # needed for clusterTimeNorm90 and Differential Track Momentum Scale and Energy Loss Corrections

    # fixed seed: a job that runs again gives the same eff_mask (basf2 combines the seed with experiment, run and event number)
    b2.set_random_seed('inclusive_R_D')

    # Define the path
    main_path = b2.Path()

    input_file = 'MC16rd_release-08-00-08_e0012_4S_offres_ccbar.root'
    #'/group/belle2/dataprod/MC/MC15ri/mixed/sub00/mdst_000001_prod00024821_task10020000001.root'
    output_file = 'MC_control.root'

    ma.inputMdstList(filelist=input_file, path=main_path)

    class CheckDataType(b2.Module):
        """Stop at once if --data_type does not agree with the input file."""

        def initialize(self):
            from ROOT import Belle2
            if Belle2.Environment.Instance().isMC() != is_mc:
                b2.B2FATAL(f'The input file does not agree with --data_type {args.data_type}')
    main_path.add_module(CheckDataType())

    # count the processed events per experiment before any selection (N_generated of the signal and gap MC weights;
    # failed or missing grid jobs are then accounted for). Run 1: experiments <= 26
    ma.variablesToHistogram('', variables=[('expNum', 60, -0.5, 59.5)], filename=output_file,
                            directory='event_counter', path=main_path)

    # kinematic vars in CMS frame
    cms_kinematics = vu.create_aliases(vc.kinematics, "useCMSFrame({variable})", "CMS")
    # cms_mc_kinematics = vu.create_aliases(vc.mc_kinematics, "useCMSFrame({variable})", "CMS")
    # cms_momentum_uncertainty = vu.create_aliases(vc.momentum_uncertainty, "useCMSFrame({variable})", "CMS")

    # ----------------------------------
    # Fill fsp list.
    # ----------------------------------
    goodTrack = '[abs(dz)<2] and [dr<0.5] and thetaInCDCAcceptance and [nCDCHits>0] and [nSVDHits>0]'
    ma.fillParticleList('pi+:mypi', cut=goodTrack + ' and [pionIDNN > 0.1] and [p>0.1]', path=main_path)
    ma.fillParticleList('K-:goodk', cut=goodTrack + ' and [kaonIDNN > 0.9] and [p>0.3]', path=main_path)

    ma.fillParticleList("e+:uncorrected",cut=goodTrack + f' and [electronIDNN>{LEPTON_PID_CUT}] and [p>0.2]', path=main_path)
    ma.fillParticleList("mu+:goodmu",cut=goodTrack + f" and [muonIDNN>{LEPTON_PID_CUT}] and inKLMAcceptance and [p>0.6]", path=main_path)


    # ---------------------------------------------------------------------------
    # Differential Track Momentum Scale and Energy Loss Corrections & Systematics
    # ---------------------------------------------------------------------------
    # Before the brems correction, so that the electron and its photon are added with the corrected electron momentum.
    # basf2 picks the payload for data or MC by itself (adds _data or _MC to the names).
    # The vertex fits (treeFit) use the momentum scale of K, pi and mu but not the energy loss correction: D_M and D_p have
    # only the scale, while D_BFM and the momenta of K, pi and lepton have both.
    # Electron in the B fit (B0_recMissM2, B0_Mbc, B0_deltaE): with a brems photon it enters with both corrections, without one
    # as the raw track with neither (correctBrems makes a new particle with scale 1). Estimated effect on MissM2: 0.01 GeV^2
    # for a scale of 1e-3; MissM2 with the corrected lepton can be computed offline from D_CMS_*, ell_CMS_* and Ecms.
    payload_name_cosTheta = "tracking_MomentumScaling"
    payload_name_Eloss = "tracking_EnergyLoss"
    
    particle_lists = ["pi+:mypi", 'K+:goodk', 'e+:uncorrected', 'mu+:goodmu'] #choose your lists
    sf_name = "central"

    ## scale track momenta according to SFs given in the payload
    ma.scaleTrackMomenta(inputListNames=particle_lists,payloadName=payload_name_cosTheta,scalingFactorName=sf_name,path=main_path)
    ma.correctTrackEnergy(inputListNames=particle_lists,payloadName=payload_name_Eloss,correctionName=sf_name,path=main_path)
    ##
    ## The tracks are scaled according to "central"; the total variations are stored with it for the systematics.
    ## Also in the payload: misAl, bias_corr, pdg, stat (each _down, _up).
    ##
    track_variables = []
    for sf_key in ["central", "total_down", "total_up"]:
      vm.addAlias(f"{sf_key}_momScale", f"extraInfo({payload_name_cosTheta}_{sf_key})")
      vm.addAlias(f"{sf_key}_Ecorrection", f"extraInfo({payload_name_Eloss}_{sf_key})")
      track_variables += [f"{sf_key}_momScale", f"{sf_key}_Ecorrection"]


    # ------------------------------------------------------------
    # Photons, brems correction and event cut
    # ------------------------------------------------------------
    # This call also fills beamBackgroundSuppression and fakePhotonSuppression for the ROE photons (all photon lists share
    # the same photons) and corrects their energies in data: keep it before correctBrems, the pi0s and the ROE.
    # Not corrected: clusterE (energy cuts of the ROE photons) and B0_roeEextra, which are read from the cluster itself.
    stdPhotons.stdPhotons(listtype="base", beamBackgroundMVAWeight="MC16rd", fakePhotonMVAWeight="MC16rd",
                          biasCorrectionTable='' if is_mc else PHOTON_BIAS_TABLE, path=main_path)
    # Photon efficiency: a true photon of the ROE is dropped at random with probability 1 - (data / MC efficiency), in the
    # second mask eff_mask only. All photon lists share the same photons, so the ROE sees the weight and the random number.
    use_eff = is_mc and PHOTON_EFF_TABLE != ''
    if use_eff:
        eff_w = f'extraInfo({PHOTON_EFF_TABLE}_Weight)'
        ma.addPhotonEfficiencyRatioVariables(['gamma:base'], PHOTON_EFF_TABLE, path=main_path)
        ma.variablesToExtraInfo('gamma:base', {'random': 'effRandom'}, path=main_path)
        ma.variablesToHistogram('gamma:base', [(eff_w, 200, 0.8, 1.2)], filename=output_file, directory='photon_eff', path=main_path)
    gamma_cut = '[E > 0.020] and [E < 1.500] and [clusterNHits >= 1.5] and [abs(clusterTiming) < 200] and [abs(clusterTimeNorm90) < 3]'
    ma.fillParticleList('gamma:brems', gamma_cut, path=main_path)

    # brems correction
    ma.correctBrems(outputList='e+:goode', inputList='e+:uncorrected', gammaList='gamma:brems', 
                    maximumAcceptance=3.0, multiplePhotons=False, usePhotonOnlyOnce=True, path=main_path)
    # the momentum cut of the electron comes after the correction: electrons that radiated are not lost
    ma.applyCuts('e+:goode', 'p > 0.3', path=main_path)
    vm.addAlias("isBremsCorrected", "extraInfo(bremsCorrected)")
    
    # select events containing a lepton, and not more than 1 lepton with PIDNN > 0.9
    # (exactly 1 lepton if LEPTON_PID_CUT is 0.9)
    ma.cutAndCopyList('e+:tight', 'e+:goode', cut='[daughter(0, electronIDNN) > 0.9]', path=main_path)
    ma.cutAndCopyList('mu+:tight', 'mu+:goodmu', cut='[muonIDNN > 0.9]', path=main_path)
    vm.addAlias('nLooseLep', 'formula(nParticlesInList(e+:goode) + nParticlesInList(mu+:goodmu))')
    vm.addAlias('nTightLep', 'formula(nParticlesInList(e+:tight) + nParticlesInList(mu+:tight))')
    ma.applyEventCuts('[nLooseLep >= 1] and [nTightLep <= 1]', path=main_path)

    # Event Kinematics
    ma.buildEventKinematics(fillWithMostLikely=True,path=main_path) 


    # --------------------------------------------------------
    # Reconstruct D, 1 sigma == 0.005, mean==1.87, vertex fit
    # --------------------------------------------------------
    DMcut1 = '[1.78 <M< 1.96]'
    DMcut2 = '[1.79 <M< 1.82 or 1.92 <M< 1.95 or 1.855 <M< 1.885]'
    ma.reconstructDecay('D+:K2pi -> K-:goodk pi+:mypi pi+:mypi', cut=DMcut1, path=main_path)

    ma.variablesToExtraInfo('D+:K2pi', variables={'M':'D_BFM','InvM':'D_BFInvM'},option=0, path=main_path)
    vm.addAlias('BFM','extraInfo(D_BFM)')
    vm.addAlias('BFInvM','extraInfo(D_BFInvM)')

    # vertex fitting D, save vtx variables before the 2nd treefit
    vx.treeFit('D+:K2pi', conf_level=0.00, updateAllDaughters=True, massConstraint=[], ipConstraint=False, path=main_path)
    vm.addAlias('vtxChi2','extraInfo(chiSquared)')
    vm.addAlias('vtxNDF','extraInfo(ndf)')
    vm.addAlias('vtxReChi2','formula(vtxChi2/vtxNDF)')
    vm.addAlias('flightDistanceSig','formula(flightDistance/flightDistanceErr)')
    vm.addAlias('flightTimeSig','formula(flightTime/flightTimeErr)')
    ma.variablesToExtraInfo('D+:K2pi', variables={'flightDistanceSig':'D_A1FflightDistanceSig'},option=1, path=main_path)
    vm.addAlias('A1FflightDistanceSig_IP','extraInfo(D_A1FflightDistanceSig)')

    vertex_vars = ['vtxReChi2',]#'vtxNDF','flightDistanceSig','flightTimeSig',]

    # the mass cut is needed again because the treefit updates the daughters
    ma.applyCuts('D+:K2pi', f'[vtxReChi2<13] and [{DMcut2}]', path=main_path)


    # ----------------
    # D* Veto
    # ----------------
    from stdPi0s import stdPi0s

    # create a pi0
    pi0_list ='eff50_May2020Fit'
    stdPi0s(listtype=pi0_list, beamBackgroundMVAWeight='MC16rd',fakePhotonMVAWeight='MC16rd', path=main_path)
    pi0_daughter_cut = '''daughter(0, beamBackgroundSuppression)>0.5 and daughter(1, beamBackgroundSuppression)>0.5
     and daughter(0, fakePhotonSuppression)>0.1 and daughter(1, fakePhotonSuppression)>0.1'''
    ma.cutAndCopyList('pi0:slow',f'pi0:{pi0_list}', cut=pi0_daughter_cut+' and useCMSFrame(p) < 0.25', path=main_path)
    vm.addAlias('nPi0', 'nParticlesInList(pi0:slow)')

    vm.addAlias('massDiff_0', 'massDifference(0)')
    vm.addAlias('dis_massDiff_0','abs( massDiff_0 - 0.14065 )')
    # DstVeto_* below is the best pair of the event, also if it has another D. This one is the best pair of the candidate's own D
    # (window or sideband), -1: no slow pi0. It is for studies, the veto stays the one of the event
    vm.addAlias('ownDstVeto_massDiff_0', 'ifNANgiveX(extraInfo(ownDst_massDiff_0), -1.0)')
    veto_vars = []
    # DstVeto_*: D± from the correct mass window. DstVetoSB_*: the same with D± from the D_M sidebands (fake D of the D* veto
    # region from data; do not use it to veto)
    for sb, D_list, D_cut in (('', 'D+:good', '1.855 <M< 1.885'), ('SB', 'D+:sideband', 'M<1.855 or 1.885<M')):
        ma.cutAndCopyList(D_list, 'D+:K2pi', cut=D_cut,path=main_path)
        ma.reconstructDecay(f'D*+:veto{sb} -> {D_list} pi0:slow', cut='', path=main_path)

        # best pair of each D (D_ownDstVeto_massDiff_0): the worst pair comes first, so the last value written to the D is the best
        ma.rankByHighest(f'D*+:veto{sb}', 'dis_massDiff_0', outputVariable='ownDst_rank', path=main_path)
        ma.variablesToDaughterExtraInfo(f'D*+:veto{sb}', f'D*+:veto{sb} -> ^{D_list} pi0:slow', {'massDiff_0':'ownDst_massDiff_0'},
                                        option=2, path=main_path)
        # best pair of the event: BCS and save
        ma.rankByLowest(f'D*+:veto{sb}', 'dis_massDiff_0', numBest=1, path=main_path)
        veto_dict = {'massDiff_0':f'DstVeto{sb}_massDiff_0', 'daughter(1,p)':f'pi0{sb}_p', 'daughter(1,cosTheta)':f'pi0{sb}_cosTheta',
                     'daughter(0,p)':f'DstVeto{sb}_D_p',}
        # photons of this pi0 and its mass before the mass fit, to test tighter pi0 cuts offline (clusterReg: 1 forward, 2 barrel, 3 backward)
        veto_dict['daughter(1,InvM)'] = f'pi0{sb}_InvM'
        gamma_vars = ['E', 'clusterReg', 'beamBackgroundSuppression', 'fakePhotonSuppression'] + (['mcPDG'] if is_mc else [])
        veto_dict.update({f'daughter(1,daughter({i},{v}))':f'pi0{sb}_gamma{i+1}_{v}' for i in (0, 1) for v in gamma_vars})
        if is_mc:
            # is the pi0 real, what is its mother, and is the pair a true D* (mcPDG 413)?
            ma.matchMCTruth(f'D*+:veto{sb}', path=main_path)
            veto_dict.update({'mcPDG':f'DstVeto{sb}_mcPDG', 'daughter(1,isSignal)':f'pi0{sb}_isSignal',
                              'daughter(1,genMotherPDG)':f'pi0{sb}_genMotherPDG'})
        ma.variablesToEventExtraInfo(f'D*+:veto{sb}', veto_dict, path=main_path)
        for value in veto_dict.values():
            vm.addAlias(value, f'ifNANgiveX(eventExtraInfo({value}), -1.0)')
            veto_vars.append(value)
    
    
    # --------------------------
    # Reconstruct B, vertex fit
    # --------------------------
    ma.reconstructDecay('B0:De =norad=> D-:K2pi e+:goode ?addbrems', cut='', path=main_path)
    ma.reconstructDecay('B0:Dmu =norad=> D-:K2pi mu+:goodmu ?addbrems', cut='', path=main_path)

    # treefit
    vx.treeFit('B0:De', conf_level=0, updateAllDaughters=False, massConstraint=[], ipConstraint=True, path=main_path)
    vx.treeFit('B0:Dmu', conf_level=0, updateAllDaughters=False, massConstraint=[], ipConstraint=True, path=main_path)
    
    # Get the distance between vertices De/IP and D+
    # vm.addAlias('vtxDDSig', 'vertexDistanceOfDaughterSignificance(0,0)')
    # vm.addAlias('vtxIPDSig', 'vertexDistanceOfDaughterSignificance(0)') this output the same distribution as above

    # Angle bewteen 1st and 2nd daughter
    vm.addAlias('cos_angle_0_1', 'cos( daughterAngle(0,1) )')
    vm.addAlias('CMS_cos_angle_0_1', 'useCMSFrame( cos_angle_0_1 )')

    # Calculate DOCA(D,l)
    ma.calculateDistance('B0:De', 'B0:De -> ^D-:K2pi ^e+:goode', "vertextrack", path=main_path)
    ma.calculateDistance('B0:Dmu', 'B0:Dmu -> ^D-:K2pi ^mu+:goodmu', "vertextrack", path=main_path)
    
    vm.addAlias('D_l_DisSig', 'formula( extraInfo(CalculatedDistance) / extraInfo(CalculatedDistanceError) )')

    # define the total reChi2 and p_D_l
    vm.addAlias('D_ReChi2', 'formula( vtxReChi2 + daughter(0, vtxReChi2) )')
    vm.addAlias('p_0_1', 'formula( daughter(0, CMS_p) + daughter(1, CMS_p) )')

    ma.applyCuts('B0:De', 'vtxReChi2<14', path=main_path)
    ma.applyCuts('B0:Dmu', 'vtxReChi2<14', path=main_path)
    

    # MC Truth Matching
    ma.matchMCTruth('B0:De', path=main_path)
    ma.matchMCTruth('B0:Dmu', path=main_path)

    vm.addAlias('genGMPDG','genMotherPDG(1)')
    vm.addAlias('mcDaughter_0_PDG', 'mcDaughter(0,PDG)')
    vm.addAlias('mcDaughter_1_PDG', 'mcDaughter(1,PDG)')
    vm.addAlias('mcXc_M', 'mcDaughter(0, M)')                # mass of the first daughter of the matched B: D, D* or D**
    vm.addAlias('mcRecoD_M', 'daughterMCInvariantMass(0)')   # mass of the matched D (called mcDaughter_0_M before)
    B_mcDaughters_vars = ['mcDaughter_0_PDG','mcDaughter_1_PDG','mcXc_M','mcRecoD_M']

    # the B that the particle comes from, whatever the decay: signed PDG code, number of daughters and their PDG codes.
    # Kept in data too (-1 or NaN there), so that data and MC have the same candidate variables
    Ancestor_info = []
    B_types = ['511','521']

    for t in B_types:
        for i in range(10):  # check 10 daughters
            name = f'{t}_{i}_daughterPDG'
            var = f'varForFirstMCAncestorOfType({t}, mcDaughter({i}, PDG))'
            vm.addAlias(name, f'ifNANgiveX({var}, -1.0)')
            Ancestor_info.append(name)
        for name, var in ((f'{t}_PDG', 'PDG'), (f'{t}_nDaughters', 'nMCDaughters')):
            vm.addAlias(name, f'ifNANgiveX(varForFirstMCAncestorOfType({t}, {var}), -1.0)')
            Ancestor_info.append(name)
    # which of the two true B mesons it is (compare with mcB1_index, mcB2_index; -1: none), true momentum in its rest frame
    vm.addAlias('ancestorB_index', 'ancestorBIndex')
    vm.addAlias('mcP_Bframe', 'useMCancestorBRestFrame(mcP)')
    Ancestor_info += ['ancestorB_index', 'mcP_Bframe']

    # event-level truth, the same for all candidates of an event; MC only
    truth_vars = []
    if is_mc:
        # number of K_L: all (also those made in the detector), and only those of the generator
        ma.fillParticleListFromMC('K_L0:mc', cut='', path=main_path)
        ma.fillParticleListFromMC('K_L0:gen', cut='', skipNonPrimary=True, path=main_path)
        vm.addAlias('nMC_K_L', 'nParticlesInList(K_L0:mc)')
        vm.addAlias('nMC_K_L_gen', 'nParticlesInList(K_L0:gen)')
        truth_vars += ['nMC_K_L', 'nMC_K_L_gen']
        if MC_DECAY_TEXT:
            ma.printMCParticles(onlyPrimaries=True, maxLevel=-1, suppressPrint=True, storeCompact=True, path=main_path)
        # decay trees of both B mesons
        for name, var in truth_chain_variables():
            vm.addAlias(name, var)
            truth_vars.append(name)

    general_mc_vars = ['genGMPDG','genMotherPDG','mcErrors','mcPDG']


    # ----------
    # Build ROE
    # ----------
    ma.buildRestOfEvent('B0:De', fillWithMostLikely=True,path=main_path)
    ma.buildRestOfEvent('B0:Dmu', fillWithMostLikely=True,path=main_path)
    

    loose_track = 'dr<10 and abs(dz)<20 and thetaInCDCAcceptance and E < 5.5' 
    # never above the cuts of ROE_GAMMA_E: the later update of the mask cannot bring photons back
    loose_gamma = f"{min(0.05, *ROE_GAMMA_E)}< clusterE < 5.5"
    tight_track = 'nCDCHits>=0 and thetaInCDCAcceptance and pValue>=0.0005 and \
                    [[pt<0.15 and formula(dr**2/36+dz**2/16)<1] or \
                    [0.15<pt<0.25 and formula(dr**2/49+dz**2/64)<1] or \
                    [0.25<pt<0.5 and formula(dr**2/49+dz**2/16)<1] or \
                    [0.5<pt<1 and formula(dr**2/25+dz**2/36)<1] or \
                    [pt>1 and formula(dr**2+dz**2)<1]]'
    # energy cut per ECL region; the clusters between barrel and endcaps (clusterReg 11, 13) get the barrel cut
    E_fwd, E_barrel, E_bwd = ROE_GAMMA_E
    tight_gamma = f'thetaInCDCAcceptance and [[clusterReg==1 and clusterE>{E_fwd}] or [clusterReg==3 and clusterE>{E_bwd}] or \
                    [clusterReg!=1 and clusterReg!=3 and clusterE>{E_barrel}]] and \
                    [abs(clusterTiming) < 200] and {ROE_GAMMA_TIME} and \
                    beamBackgroundSuppression>0.5 and fakePhotonSuppression>0.1'
    if is_mc and KL_DETAILS:
        # calorimeter clusters made by a K_L that pass the photon cuts of the ROE
        ma.fillParticleList('gamma:KLroe', f'[{loose_gamma}] and {tight_gamma} and \
                            [formula(clusterTotalMCMatchWeightForKlong/clusterE)>0.5]', path=main_path)
        vm.addAlias('nKLcl_ROE', 'nParticlesInList(gamma:KLroe)')
        vm.addAlias('E_KLcl_ROE', 'totalEnergyOfParticlesInList(gamma:KLroe)')
        truth_vars += ['nKLcl_ROE', 'E_KLcl_ROE']
    # my_mask: the ROE as reconstructed. eff_mask: MC with the photon efficiency of data
    roe_masks = [('my_mask',  loose_track, loose_gamma)]
    roe_tight = {'my_mask': tight_gamma}
    if use_eff:
        # only photons matched to a true photon; a weight above 1 cannot be applied this way and leaves the photon in, and so does
        # a weight <= 0, which a table can give outside its range
        roe_masks.append(('eff_mask', loose_track, loose_gamma))
        roe_tight['eff_mask'] = tight_gamma + f' and [[ifNANgiveX(mcPDG, 0) != 22] or \
                    [ifNANgiveX(extraInfo(effRandom), 0) < ifNANgiveX({eff_w}, 1)] or [ifNANgiveX({eff_w}, 1) <= 0]]'
    ma.appendROEMasks('B0:De', roe_masks, path=main_path)
    ma.appendROEMasks('B0:Dmu', roe_masks, path=main_path)
    

    # creates V0 particle lists and uses V0 candidates to update/optimize the Rest Of Event
    ma.updateROEUsingV0Lists('B0:De', mask_names=list(roe_tight), default_cleanup=True, selection_cuts=None,
                             apply_mass_fit=True, fitter='treefit', path=main_path)
    ma.updateROEUsingV0Lists('B0:Dmu', mask_names=list(roe_tight), default_cleanup=True, selection_cuts=None,
                             apply_mass_fit=True, fitter='treefit', path=main_path)
    

    for mask, gamma_selection in roe_tight.items():
        ma.updateROEMask("B0:De", mask, tight_track, gamma_selection, path=main_path)
        ma.updateROEMask("B0:Dmu", mask, tight_track, gamma_selection, path=main_path)
    

    # ----------
    # ROE vars
    # ----------
    roe_kinematics = ["roeP(my_mask)", "roeE(my_mask)",]# "roePx(my_mask)",
                      #"roePy(my_mask)","roePz(my_mask)","roePt(my_mask)",]
    # roe_MC_kinematics = ['roeMC_E','roeMC_M','roeMC_P',
    #                      'roeMC_PTheta','roeMC_Pt',
    #                      'roeMC_Px','roeMC_Py','roeMC_Pz',]

    # Kinematic variables in CMS
    roe_cms_kinematics = vu.create_aliases(roe_kinematics, "useCMSFrame({variable})", "CMS")
    # roe_cms_MC_kinematics = vu.create_aliases(roe_MC_kinematics, "useCMSFrame({variable})", "CMS")

    roe_Mbc_Deltae = ["roeMbc(my_mask)", "roeM(my_mask)","roeDeltae(my_mask)",]

    roe_E_Q = ['roeCharge(my_mask)', 'roeEextra(my_mask)',] #'roeNeextra(my_mask)',

    roe_multiplicities = ['nROE_Tracks(my_mask)','nROE_Photons(my_mask)',]
      # 'nROE_ECLClusters(my_mask)',
      # 'nROE_NeutralECLClusters(my_mask)','nROE_KLMClusters',
      # 'nROE_NeutralHadrons(my_mask)',
      # 'nROE_Composites(my_mask)','roeMC_MissFlags(my_mask)',]

    vm.addAlias('weMissPTheta_2','weMissPTheta(my_mask,2)')
    vm.addAlias('weMissPTheta_3','weMissPTheta(my_mask,3)')
    vm.addAlias('CMS_weMissM2_3','useCMSFrame(weMissM2(my_mask,3))')
    vm.addAlias('CMS_weQ2lnuSimple_3','useCMSFrame(weQ2lnuSimple(my_mask,3))')
    vm.addAlias('CMS_weMissM2_4','useCMSFrame(weMissM2(my_mask,4))')
    vm.addAlias('CMS_weQ2lnuSimple_4','useCMSFrame(weQ2lnuSimple(my_mask,4))')

    weVars = ['weMissPTheta_2','weMissPTheta_3','CMS_weMissM2_3','CMS_weQ2lnuSimple_3','CMS_weMissM2_4','CMS_weQ2lnuSimple_4']


    # ------------------
    # Tag side B vertex
    # ------------------
    # vx.TagV("anti-B0:Dl", fitAlgorithm="Rave", maskName='my_mask', path=main_path)
    vx.TagV('B0:De',confidenceLevel=0.0,trackFindingType='standard_PXD',MCassociation='breco',constraintType='tube', 
            reqPXDHits=0, maskName='my_mask', fitAlgorithm='KFit', kFitReqReducedChi2=5.0, path=main_path)
    vx.TagV('B0:Dmu',confidenceLevel=0.0,trackFindingType='standard_PXD',MCassociation='breco',constraintType='tube', 
            reqPXDHits=0, maskName='my_mask', fitAlgorithm='KFit', kFitReqReducedChi2=5.0, path=main_path)
    
    vm.addAlias('TagVReChi2','formula(TagVChi2/TagVNDF)')
    vm.addAlias('TagVReChi2IP','formula(TagVChi2IP/TagVNDF)')

    TVVariables = ['TagVReChi2IP',] #'TagVReChi2', 'DeltaZ',        'DeltaZErr',    
    #                'TagVx',     'TagVxErr',     'TagVy',         'TagVyErr',
    #                'TagVz',     'TagVzErr',     'TagVNTracks']

    ma.applyCuts('B0:De', '[4<roeMbc(my_mask)] and [-5<roeDeltae(my_mask)<5] and \
                  [abs(roeCharge(my_mask))<3] and [0<TagVReChi2IP<100]', path=main_path)
    ma.applyCuts('B0:Dmu', '[4<roeMbc(my_mask)] and [-5<roeDeltae(my_mask)<5] and \
                  [abs(roeCharge(my_mask))<3] and [0<TagVReChi2IP<100]', path=main_path)
    

    # ---------------------
    # Continuum Suppression
    # ---------------------
    for mask in roe_tight:
        ma.buildContinuumSuppression(list_name="B0:De", roe_mask=mask, path=main_path)
        ma.buildContinuumSuppression(list_name="B0:Dmu", roe_mask=mask, path=main_path)
    

    # vm.addAlias('KSFWV1','KSFWVariables(pt_sum)') #correlates with p_D + p_l
    vm.addAlias('KSFWV2','KSFWVariables(mm2, my_mask)') #correlates with mm2
    vm.addAlias('KSFWV3','KSFWVariables(hso00, my_mask)')
    vm.addAlias('KSFWV4','KSFWVariables(hso01, my_mask)')
    vm.addAlias('KSFWV5','KSFWVariables(hso02, my_mask)')
    vm.addAlias('KSFWV6','KSFWVariables(hso03, my_mask)')
    vm.addAlias('KSFWV7','KSFWVariables(hso04, my_mask)')
    vm.addAlias('KSFWV8','KSFWVariables(hso10, my_mask)')
    vm.addAlias('KSFWV9','KSFWVariables(hso12, my_mask)')
    vm.addAlias('KSFWV10','KSFWVariables(hso14, my_mask)')
    vm.addAlias('KSFWV11','KSFWVariables(hso20, my_mask)') #correlates with mm2
    vm.addAlias('KSFWV12','KSFWVariables(hso22, my_mask)')
    vm.addAlias('KSFWV13','KSFWVariables(hso24, my_mask)')
    vm.addAlias('KSFWV14','KSFWVariables(hoo0, my_mask)')
    vm.addAlias('KSFWV15','KSFWVariables(hoo1, my_mask)')
    vm.addAlias('KSFWV16','KSFWVariables(hoo2, my_mask)')
    vm.addAlias('KSFWV17','KSFWVariables(hoo3, my_mask)')
    vm.addAlias('KSFWV18','KSFWVariables(hoo4, my_mask)')
    # vm.addAlias('CC1','CleoConeCS(1)')
    # vm.addAlias('CC2','CleoConeCS(2)')
    # vm.addAlias('CC3','CleoConeCS(3)')
    # vm.addAlias('CC4','CleoConeCS(4)')
    # vm.addAlias('CC5','CleoConeCS(5)')
    # vm.addAlias('CC6','CleoConeCS(6)')
    # vm.addAlias('CC7','CleoConeCS(7)')
    # vm.addAlias('CC8','CleoConeCS(8)')
    # vm.addAlias('CC9','CleoConeCS(9)')

    CSVariables = [
        'isContinuumEvent',
                          "KSFWV2",  "KSFWV3",    "KSFWV4",    "KSFWV5",   "KSFWV6",
        "KSFWV7",        "KSFWV8",  "KSFWV9",    "KSFWV10",   "KSFWV11",  "KSFWV12",
        "KSFWV13",      "KSFWV14",  "KSFWV15",   "KSFWV16",   "KSFWV17",  "KSFWV18",
    #     "CC1",              "CC2",  "CC3",       "CC4",       "CC5",      "CC6",
    #     "CC7",              "CC8",  "CC9",
    ]

    # with two ROE masks these need the mask name, without it they are NaN (the branch names stay the same)
    CS_named = []
    for name in ('R2', 'thrustBm', 'thrustOm', 'cosTBTO', 'cosTBz'):
        vm.addAlias(f'B0_{name}', f'{name}(my_mask)')
        CS_named.append(f'B0_{name}')
    # the same ROE quantities with the photon efficiency correction, branches B0_..._eff_mask
    eff_vars = []
    if use_eff:
        ksfw = {i + 2: name for i, name in enumerate(['mm2', 'hso00', 'hso01', 'hso02', 'hso03', 'hso04', 'hso10', 'hso12', 'hso14',
                                                      'hso20', 'hso22', 'hso24', 'hoo0', 'hoo1', 'hoo2', 'hoo3', 'hoo4'])}
        eff = {f'KSFWV{i}': f'KSFWVariables({name}, eff_mask)' for i, name in ksfw.items()}
        eff.update({name: f'{name}(eff_mask)' for name in ('R2', 'thrustOm', 'cosTBTO', 'roeMbc', 'roeM', 'roeDeltae', 'roeEextra',
                                                           'nROE_Photons')})
        eff.update({f'CMS_{name}': f'useCMSFrame({name}(eff_mask))' for name in ('roeE', 'roeP')})
        for name, var in eff.items():
            vm.addAlias(f'B0_{name}_eff_mask', var)
            eff_vars.append(f'B0_{name}_eff_mask')

    pid_vars = ['p','cosTheta','theta','phi','charge','PDG','mcPDG','mdstIndex']      # mdstIndex: which track (see tree KS)
    lepton_pid = ['electronIDNN','muonIDNN']
    # the data collections contain only events with the HLT hadron flag, the MC is not skimmed: store the flag, no cut
    vm.addAlias('HLT_hadron', 'SoftwareTriggerResult(software_trigger_cut&skim&accept_hadron)')
    # beam background and injection, for the comparison of run 1 and run 2 (b2help-recommendation). The injection variables can be
    # NaN: no cut and no dropna on them. The recommended timeSinceLastInjectionMicroSeconds needs the payload TTDOffsets, which is in
    # none of our global tags (an ERROR per event); ...Signal... is the same time without the delay (one constant per ring, HER or LER)
    background_vars = ['nECLOutOfTimeCrystals', 'nExtraCDCHits', 'nExtraCDCHitsPostCleaning', 'timeSinceLastInjectionSignalMicroSeconds',
                       'injectionInHER']
    event_vars = ['Ecms', 'isMC', 'HLT_hadron', 'L1Trigger', 'HighLevelTrigger', 'nPi0', 'nLooseLep', 'nTightLep'] + background_vars \
        + veto_vars + truth_vars
    

    # ---------------------
    # Save to ntuples
    # ---------------------
    if args.printMCDecayTree:
        ma.printMCParticles(onlyPrimaries=False, maxLevel=-1, path=main_path,
                            showProperties=False, showMomenta=False, showVertices=False, showStatus=False, 
                            suppressPrint=True)

    ########################################### electron mode ##########################################
    b_e_vars = vu.create_aliases_for_selected(
        list_of_variables= vc.deltae_mbc + roe_Mbc_Deltae + roe_E_Q + roe_cms_kinematics + roe_multiplicities
        + CSVariables + vertex_vars + TVVariables + B_mcDaughters_vars
        + ['mcErrors','mcPDG','dr','D_l_DisSig','CMS_cos_angle_0_1','recMissM2',
           'recQ2Bh','recQ2BhSimple','mcMomTransfer2','missingMomentumOfEvent_theta',],
        decay_string='^B0:De =norad=> D-:K2pi e+:goode',
        prefix=['B0'])

    D_e_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + vc.dalitz_3body + vc.inv_mass 
        + vertex_vars + general_mc_vars + Ancestor_info
        + ['pErr','dM','BFM','A1FflightDistanceSig_IP','ownDstVeto_massDiff_0'],
        decay_string='B0:De =norad=> ^D-:K2pi e+:goode',
        prefix=['D'])

    D_daughter_e_vars = vu.create_aliases_for_selected(
        list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'] + track_variables,
        decay_string='B0:De =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] e+:goode',
        prefix=['K', 'pi1', 'pi2'])

    # the track before the brems correction (daughter 0): PID and scale factors belong to it
    uncorrected_e_pid = []
    for variable in lepton_pid + pid_vars + track_variables + ['isCloneTrack']:
        vm.addAlias(f'BFbrems_{variable}', f'daughter(0, {variable})')
        uncorrected_e_pid.append(f'BFbrems_{variable}')
        
    e_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + uncorrected_e_pid + Ancestor_info
        + ['isBremsCorrected','pValue','mcSecPhysProc'], 
        decay_string='B0:De =norad=> D-:K2pi ^e+:goode',
        prefix=['ell'])

    candidate_e_vars = event_vars + CS_named + eff_vars + b_e_vars + D_e_vars + D_daughter_e_vars + e_vars

    ma.variablesToNtuple('B0:De', candidate_e_vars, useFloat=True,
                         filename=output_file, treename='B0_e', path=main_path, basketsize=200_000)

    ########################################### muon mode ##########################################
    b_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= vc.deltae_mbc + roe_Mbc_Deltae + roe_E_Q + roe_cms_kinematics + roe_multiplicities
        + CSVariables + vertex_vars + TVVariables + B_mcDaughters_vars
        + ['mcErrors','mcPDG','dr','D_l_DisSig','CMS_cos_angle_0_1','recMissM2',
           'recQ2Bh','recQ2BhSimple','mcMomTransfer2','missingMomentumOfEvent_theta',],
        decay_string='^B0:Dmu =norad=> D-:K2pi mu+:goodmu',
        prefix=['B0'])

    D_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + vc.dalitz_3body + vc.inv_mass 
        + vertex_vars + general_mc_vars + Ancestor_info
        + ['pErr','dM','BFM','A1FflightDistanceSig_IP','ownDstVeto_massDiff_0'],
        decay_string='B0:Dmu =norad=> ^D-:K2pi mu+:goodmu',
        prefix=['D'])

    D_daughter_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'] + track_variables,
        decay_string='B0:Dmu =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] mu+:goodmu',
        prefix=['K', 'pi1', 'pi2'])
        
    mu_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + Ancestor_info + pid_vars
        + lepton_pid + track_variables + ['pValue','isCloneTrack','mcSecPhysProc'], 
        decay_string='B0:Dmu =norad=> D-:K2pi ^mu+:goodmu',
        prefix=['ell'])

    candidate_mu_vars = event_vars + CS_named + eff_vars + b_mu_vars + D_mu_vars + D_daughter_mu_vars + mu_vars

    ma.variablesToNtuple('B0:Dmu', candidate_mu_vars, useFloat=True,
                         filename=output_file, treename='B0_mu', path=main_path, basketsize=200_000)

    
    ########################################### wrong charge reconstruction ##########################################
    # for every sample: the continuum normalization of the wrong charge regions needs off-resonance data and MC, too
    
    ma.reconstructDecay('B0:wc_De =norad=> D-:K2pi e-:goode ?addbrems',cut='',allowChargeViolation=True,path=main_path)
    ma.reconstructDecay('B0:wc_Dmu =norad=> D-:K2pi mu-:goodmu ?addbrems',cut='',allowChargeViolation=True,path=main_path)
    
    vx.treeFit('B0:wc_De', conf_level=0, updateAllDaughters=False, massConstraint=[], ipConstraint=True, path=main_path)
    vx.treeFit('B0:wc_Dmu', conf_level=0, updateAllDaughters=False, massConstraint=[], ipConstraint=True, path=main_path)

    ma.calculateDistance('B0:wc_De', 'B0:wc_De -> ^D-:K2pi ^e-:goode', "vertextrack", path=main_path)
    ma.calculateDistance('B0:wc_Dmu', 'B0:wc_Dmu -> ^D-:K2pi ^mu-:goodmu', "vertextrack", path=main_path)

    ma.applyCuts('B0:wc_De', 'vtxReChi2<14', path=main_path)
    ma.applyCuts('B0:wc_Dmu', 'vtxReChi2<14', path=main_path)

    ma.matchMCTruth('B0:wc_De', path=main_path)
    ma.matchMCTruth('B0:wc_Dmu', path=main_path)

    ma.buildRestOfEvent('B0:wc_De', fillWithMostLikely=True,path=main_path)
    ma.buildRestOfEvent('B0:wc_Dmu', fillWithMostLikely=True,path=main_path)

    ma.appendROEMasks('B0:wc_De', roe_masks, path=main_path)
    ma.appendROEMasks('B0:wc_Dmu', roe_masks, path=main_path)

    ma.updateROEUsingV0Lists('B0:wc_De', mask_names=list(roe_tight), default_cleanup=True, selection_cuts=None,
                             apply_mass_fit=True, fitter='treefit', path=main_path)
    ma.updateROEUsingV0Lists('B0:wc_Dmu', mask_names=list(roe_tight), default_cleanup=True, selection_cuts=None,
                             apply_mass_fit=True, fitter='treefit', path=main_path)

    for mask, gamma_selection in roe_tight.items():
        ma.updateROEMask("B0:wc_De", mask, tight_track, gamma_selection, path=main_path)
        ma.updateROEMask("B0:wc_Dmu", mask, tight_track, gamma_selection, path=main_path)

    vx.TagV('B0:wc_De',confidenceLevel=0.0,trackFindingType='standard_PXD',MCassociation='breco',constraintType='tube', 
            reqPXDHits=0, maskName='my_mask', fitAlgorithm='KFit', kFitReqReducedChi2=5.0, path=main_path)
    vx.TagV('B0:wc_Dmu',confidenceLevel=0.0,trackFindingType='standard_PXD',MCassociation='breco',constraintType='tube', 
            reqPXDHits=0, maskName='my_mask', fitAlgorithm='KFit', kFitReqReducedChi2=5.0, path=main_path)

    ma.applyCuts('B0:wc_De', '[4<roeMbc(my_mask)] and [-5<roeDeltae(my_mask)<5] and \
                  [abs(roeCharge(my_mask))<3] and [0<TagVReChi2IP<100]', path=main_path)
    ma.applyCuts('B0:wc_Dmu', '[4<roeMbc(my_mask)] and [-5<roeDeltae(my_mask)<5] and \
                  [abs(roeCharge(my_mask))<3] and [0<TagVReChi2IP<100]', path=main_path)

    for mask in roe_tight:
        ma.buildContinuumSuppression(list_name="B0:wc_De", roe_mask=mask, path=main_path)
        ma.buildContinuumSuppression(list_name="B0:wc_Dmu", roe_mask=mask, path=main_path)
    
    ########################################### WC electron mode ##########################################
    b_wc_e_vars = vu.create_aliases_for_selected(
        list_of_variables= vc.deltae_mbc + roe_Mbc_Deltae + roe_E_Q + roe_cms_kinematics + roe_multiplicities
        + CSVariables + vertex_vars + TVVariables + B_mcDaughters_vars
        + ['mcErrors','mcPDG','dr','D_l_DisSig','CMS_cos_angle_0_1','recMissM2',
           'recQ2Bh','recQ2BhSimple','mcMomTransfer2','missingMomentumOfEvent_theta',],
        decay_string='^B0:wc_De =norad=> D-:K2pi e-:goode',
        prefix=['B0'])

    D_wc_e_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + vc.dalitz_3body + vc.inv_mass 
        + vertex_vars + general_mc_vars + Ancestor_info
        + ['pErr','dM','BFM','A1FflightDistanceSig_IP','ownDstVeto_massDiff_0'],
        decay_string='B0:wc_De =norad=> ^D-:K2pi e-:goode',
        prefix=['D'])

    D_daughter_wc_e_vars = vu.create_aliases_for_selected(
        list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'] + track_variables,
        decay_string='B0:wc_De =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] e-:goode',
        prefix=['K', 'pi1', 'pi2'])

    wc_e_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + uncorrected_e_pid + Ancestor_info
        + ['isBremsCorrected','pValue','mcSecPhysProc'], 
        decay_string='B0:wc_De =norad=> D-:K2pi ^e-:goode',
        prefix=['ell'])

    candidate_wc_e_vars = event_vars + CS_named + eff_vars + b_wc_e_vars + D_wc_e_vars + D_daughter_wc_e_vars + wc_e_vars

    ma.variablesToNtuple('B0:wc_De', candidate_wc_e_vars, useFloat=True,
                         filename=output_file, treename='B0_wc_e', path=main_path, basketsize=200_000)

    ########################################### WC muon mode ##########################################
    b_wc_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= vc.deltae_mbc + roe_Mbc_Deltae + roe_E_Q + roe_cms_kinematics + roe_multiplicities
        + CSVariables + vertex_vars + TVVariables + B_mcDaughters_vars
        + ['mcErrors','mcPDG','dr','D_l_DisSig','CMS_cos_angle_0_1','recMissM2',
           'recQ2Bh','recQ2BhSimple','mcMomTransfer2','missingMomentumOfEvent_theta',],
        decay_string='^B0:wc_Dmu =norad=> D-:K2pi mu-:goodmu',
        prefix=['B0'])

    D_wc_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + vc.dalitz_3body + vc.inv_mass 
        + vertex_vars + general_mc_vars + Ancestor_info
        + ['pErr','dM','BFM','A1FflightDistanceSig_IP','ownDstVeto_massDiff_0'],
        decay_string='B0:wc_Dmu =norad=> ^D-:K2pi mu-:goodmu',
        prefix=['D'])

    D_daughter_wc_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'] + track_variables,
        decay_string='B0:wc_Dmu =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] mu-:goodmu',
        prefix=['K', 'pi1', 'pi2'])
        
    wc_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + Ancestor_info + pid_vars
        + lepton_pid + track_variables + ['pValue','isCloneTrack','mcSecPhysProc'], 
        decay_string='B0:wc_Dmu =norad=> D-:K2pi ^mu-:goodmu',
        prefix=['ell'])

    candidate_wc_mu_vars = event_vars + CS_named + eff_vars + b_wc_mu_vars + D_wc_mu_vars + D_daughter_wc_mu_vars + wc_mu_vars

    ma.variablesToNtuple('B0:wc_Dmu', candidate_wc_mu_vars, useFloat=True,
                         filename=output_file, treename='B0_wc_mu', path=main_path, basketsize=200_000)


    ########################################### neutral kaons ##########################################
    # Must stay the last modules: the event cut keeps only events with a candidate in one of the four trees. The trees below have
    # one row per kaon; join on __experiment__, __run__, __event__ (and __production__ in MC). ROE and the trees above are not touched
    ma.applyEventCuts('[nParticlesInList(B0:De)>0] or [nParticlesInList(B0:Dmu)>0] or \
                      [nParticlesInList(B0:wc_De)>0] or [nParticlesInList(B0:wc_Dmu)>0]', path=main_path)
    if is_mc and MC_DECAY_TEXT and (KSHORT_TREE or KL_DETAILS):
        # without the decay text in the kaon trees (it is in the four trees above): one level only, a short constant text
        ma.printMCParticles(onlyPrimaries=True, maxLevel=1, suppressPrint=True, storeCompact=True, path=main_path)
    kaon_truth = {'index':'genParticleID', 'motherPDG':'genMotherPDG', 'GMPDG':'genMotherPDG(1)',
                  # 1: mother, 2: grandmother, ...; 0: no such ancestor
                  'levelDplus':'hasAncestor(411, 0)', 'levelD0':'hasAncestor(421, 0)', 'levelDs':'hasAncestor(431, 0)',
                  'ancestorB_index':'ancestorBIndex'}
    if KSHORT_TREE:
        # K_S -> pi+ pi-, data and MC: standard list with vertex fit and 0.45 < M < 0.55 GeV. No track cuts. The momentum
        # corrections are only in pions that are also in pi+:mypi. A K_S that shares a track with the B candidate: compare the mdstIndex of the tracks offline
        stdV0s.stdKshorts(path=main_path)                                        # K_S0:merged
        if KSHORT_CUT:
            ma.applyCuts('K_S0:merged', KSHORT_CUT, path=main_path)
        KS_vars = {'M':'M', 'p':'p', 'cosTheta':'cosTheta', 'phi':'phi', 'CMS_p':'useCMSFrame(p)',
                   'distance':'distance', 'distanceSig':'significanceOfDistance', 'dr':'dr',
                   'cosPointing':'cosAngleBetweenMomentumAndVertexVector', 'chiProb':'chiProb', 'goodBelle':'goodBelleKshort',
                   'pi1_mdstIndex':'daughter(0, mdstIndex)', 'pi2_mdstIndex':'daughter(1, mdstIndex)',
                   'pi1_p':'daughter(0, p)', 'pi2_p':'daughter(1, p)'}
        if is_mc:
            ma.matchMCTruth('K_S0:merged', path=main_path)
            KS_vars.update({'isSignal':'isSignal', **kaon_truth})
        for name, var in KS_vars.items():
            vm.addAlias(f'KS_{name}', var)
        ma.variablesToNtuple('K_S0:merged', [f'KS_{name}' for name in KS_vars], useFloat=True, storeEventType=False,
                             filename=output_file, treename='KS', path=main_path, basketsize=200_000)
    if is_mc and KL_DETAILS:
        # every K_L of the generator
        KL_vars = {'p':'p', 'cosTheta':'cosTheta', 'phi':'phi', 'CMS_p':'useCMSFrame(p)', **kaon_truth,
                   'seenInECL':'seenInECL', 'seenInKLM':'seenInKLM', 'endRho':'mcDecayVertexRho', 'endZ':'mcDecayVertexZ'}
        for name, var in KL_vars.items():
            vm.addAlias(f'KL_{name}', var)
        ma.variablesToNtuple('K_L0:gen', [f'KL_{name}' for name in KL_vars], useFloat=True, storeEventType=False,
                             filename=output_file, treename='MC_KL', path=main_path, basketsize=200_000)


    b2.process(path=main_path)
