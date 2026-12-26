# -*- coding: utf-8 -*-
"""Reconstruction of the gap-mode signal MC (semileptonic and semitauonic gap samples), release light-2505-deimos.

Same selection as the present ntuples (deimos_1): this is 2_Reconstruction.py of commit 2fdba34, the last version for
light-2505-deimos, with these additions, all marked "gap MC":

1. truth variables for MCAmbulance and HAMMER: the decay chains of both true B mesons of the event (function
   truth_chain_variables), and the ancestor-B variables of docs/NEXT_REPROCESSING.md;
2. histogram event_counter/expNum: number of processed events per experiment, filled before any selection
   (N_generated of the weight formula; failed or missing grid jobs are then accounted for automatically);
3. option --setup: which version of the selection to use. It must be the one that made the present ntuples
   (docs/GAP_MC.md, step 1); the default below is only the most likely one until that is checked.

Samples, run steps and use of the output: docs/GAP_MC.md. Sample list: Recon_scripts/gap_samples.json.

Local test:  basf2 3_Reconstruction_gapMC.py -i <mdst file> -o gap_test.root -n 2000
Not tested with basf2 by the author (no basf2 on that machine): run the local test before submitting to the grid.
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

# ------------------------------------------------------------------------------------------------------------------
# gap MC: truth of both B mesons of the event (inputs of MCAmbulance and HAMMER; docs/NEXT_REPROCESSING.md, 2026-11-27)
# ------------------------------------------------------------------------------------------------------------------
# Generator values in the lab frame, from the MCParticle itself (no smearing).
TRUTH_P4 = {'E': 'mcE', 'px': 'mcPX', 'py': 'mcPY', 'pz': 'mcPZ'}

# Decay tree of one B, as (path, quantities). The path is the list of daughter numbers from the B down:
# () the B; (0,) its first daughter; (0, 1) the second daughter of the first daughter; ...
# For a semileptonic decay: 0 = X_c (D, D*, D**), 1 = charged lepton, 2 = neutrino, 3 and 4 = PHOTOS photons if any.
# Do not rely on the order alone: check the PDG codes.
TRUTH_TREE = [
    ((),        ('index', 'PDG', 'nDau', 'p4')),
    ((0,),      ('PDG', 'nDau', 'M', 'p4')),     # X_c; M is the generated D** mass (MCAmbulance)
    ((1,),      ('PDG', 'nDau', 'p4')),          # lepton
    ((2,),      ('PDG', 'p4')),                  # neutrino
    ((3,),      ('PDG', 'p4')),
    ((4,),      ('PDG',)),
    ((0, 0),    ('PDG', 'nDau', 'p4')),          # D*, D** daughters, e.g. D1' -> D*(0) eta(1)
    ((0, 1),    ('PDG', 'p4')),
    ((0, 2),    ('PDG', 'p4')),
    ((0, 0, 0), ('PDG', 'p4')),                  # daughters of the D* of a D**
    ((0, 0, 1), ('PDG', 'p4')),
    ((1, 0),    ('PDG', 'p4')),                  # tau daughters
    ((1, 1),    ('PDG', 'p4')),
    ((1, 2),    ('PDG', 'p4')),
    ((1, 3),    ('PDG', 'p4')),
]


def truth_chain_variables():
    """List of (alias, basf2 expression) for the decay trees of the two true B mesons (mcB1, mcB2).

    Names: mcB<1|2>[_<daughter number>...]_<quantity>, e.g. mcB1_0_M = mass of the first daughter of B number 1,
    mcB2_1_2_px = p_x of the third daughter of the lepton (tau) of B number 2.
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


# The three versions of the light-2505-deimos selection (commits of 2_Reconstruction.py). Everything else is equal in them.
#   K_pi_p_cuts:  p > 0.1 GeV for the pions and p > 0.3 GeV for the kaon of the D
#   roe_brackets: outer brackets around the pt bins of the ROE track mask. Without them "and" binds tighter than "or", so
#                 for pt > 0.15 GeV only the dr-dz condition is applied and pValue >= 0.0005 is not
SETUPS = {
    'apr2026': {'K_pi_p_cuts': False, 'roe_brackets': False},   # 242d67c, 2026-04-17 (and beccf93, 2026-08-05)
    'aug2026': {'K_pi_p_cuts': True, 'roe_brackets': False},    # dd56577, 2026-08-13
    'sep2026': {'K_pi_p_cuts': True, 'roe_brackets': True},     # 2fdba34, 2026-09-05
}
DEFAULT_SETUP = 'apr2026'


def argparser():
    """
    Parse options as command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-MCdecay', "--printMCDecayTree",action="store_true",
                        help="print the MC truth decay tree for each event")
    parser.add_argument('-dtype', "--data_type", default='MC',
                        choices=['Data', 'MC',],
                        help="Specify the type of sample to run, Data or MC")
    parser.add_argument('-E', "--Energy", default='4S',
                        choices=['4S', '4S_offres',],
                        help="Specify the collision energy of sample to run, 4S or 4S_offres")
    parser.add_argument('-setup', "--setup", default=DEFAULT_SETUP, choices=list(SETUPS),
                        help="Version of the selection; must be that of the present ntuples (docs/GAP_MC.md, step 1)")
    
    return parser


if __name__ == "__main__":
    
    args = argparser().parse_args()
    setup = SETUPS[args.setup]
    print('gap MC: selection setup', args.setup, setup)

    analysis_gt = ma.getAnalysisGlobaltag()
    b2.B2INFO(f"Appending analysis GT: {analysis_gt}")
    b2.conditions.append_globaltag(analysis_gt)
    b2.conditions.prepend_globaltag('pid_nn_release08_v1')

    # Define the path
    main_path = b2.Path()

    input_file = 'gap_test_mdst.root'  # replaced by -i, or by gbasf2
    output_file = 'gap_MC.root'

    ma.inputMdstList(filelist=input_file, path=main_path)

    # gap MC: count the processed events per experiment before any selection (run 1: experiments <= 26)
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
    # gap MC: with or without the momentum cuts (SETUPS)
    pi_p_cut, K_p_cut = (' and [p>0.1]', ' and [p>0.3]') if setup['K_pi_p_cuts'] else ('', '')
    ma.fillParticleList('pi+:mypi', cut=goodTrack + ' and [pionIDNN > 0.1]' + pi_p_cut, path=main_path)
    ma.fillParticleList('K-:goodk', cut=goodTrack + ' and [kaonIDNN > 0.9]' + K_p_cut, path=main_path)

    ma.fillParticleList("e+:uncorrected",cut=goodTrack + ' and [electronIDNN>0.9]', path=main_path)
    ma.fillParticleList("mu+:mymu",cut=goodTrack + " and [muonIDNN>0.9]", path=main_path)

    stdPhotons.stdPhotons(listtype="cdc", beamBackgroundMVAWeight="MC16rd", fakePhotonMVAWeight="MC16rd", path=main_path)
    ma.cutAndCopyList("gamma:brems", "gamma:cdc", cut="[0.05<clusterE<2.5] and [beamBackgroundSuppression>0.2]", path=main_path)

    # ---------------------------------------------------------------------------
    # Differential Track Momentum Scale and Energy Loss Corrections & Systematics
    # ---------------------------------------------------------------------------
    ## Choose the GT, payload, particle lists and SF name

    # global tag containing the payloads. Valid for both MC16rd and data (Run1 + Run2 2025). 
    gt_name = "tracking_release08_20260119_EnergyMomentumScale"
    # For more information on this separation see appendix C of BELLE2-NOTE-PH-2023-069 V7.
    
    # !!! Important: There are different payloads to be used for Data and MC, so you need to pick the correct payloads corresponding to the dataset you running over!
    data_or_mc = args.data_type # "MC" or "Data" 
    
    payload_name_cosTheta = "tracking_MomentumScaling_Data"
    payload_name_Eloss = "tracking_EnergyLoss_Data"
    
    if data_or_mc == "MC":
        payload_name_cosTheta = "tracking_MomentumScaling_MC"
        payload_name_Eloss = "tracking_EnergyLoss_MC"
        
        # create a MC K_L list for counting K_L in the event
        ma.fillParticleListFromMC('K_L0:mc', cut='', path=main_path)
        vm.addAlias('nMC_K_L', 'nParticlesInList(K_L0:mc)')

    print('data_or_mc' ,data_or_mc)
    print('payload_name_cosTheta', payload_name_cosTheta)
    
    particle_lists = ["pi+:mypi", 'K+:goodk', 'e+:uncorrected', 'mu+:mymu'] #choose your lists
    sf_name = "central"
    
    sf_keys = ["central",
            "misAl_down", "misAl_up",
            "bias_corr_down", "bias_corr_up",
            "pdg_down", "pdg_up",
            "stat_down", "stat_up",
            "total_down", "total_up"]
    
    ## scale track momenta according to SFs given in the payload
    b2.conditions.prepend_globaltag(gt_name)
    ma.scaleTrackMomenta(inputListNames=particle_lists,
        payloadName=payload_name_cosTheta,
        scalingFactorName=sf_name,
        path=main_path)
    ma.correctTrackEnergy(inputListNames=particle_lists,
        payloadName=payload_name_Eloss,
        correctionName=sf_name,
        path=main_path)
    ##
    ## Add aliases for the corrections to store as new variables.
    ## Here the tracks are scaled according to "central" but the variations
    ## could still be included as extra variables in the tuples to be used
    ## offline.
    ##
    track_variables = []
    for sf_key in sf_keys:
      vm.addAlias(f"{sf_key}_momScale", f"extraInfo({payload_name_cosTheta}_{sf_key})")
      vm.addAlias(f"{sf_key}_Ecorrection", f"extraInfo({payload_name_Eloss}_{sf_key})")
      track_variables += [f"{sf_key}_momScale", f"{sf_key}_Ecorrection"]
    
    # ------------------------------------------------------------
    # Brems correction and event cut
    # ------------------------------------------------------------
    ma.cutAndCopyList("e+:uncorrected_p", "e+:uncorrected", cut="[p>0.3]", path=main_path)
    ma.cutAndCopyList("mu+:goodmu", "mu+:mymu", cut="inKLMAcceptance and [p>0.6]", path=main_path)

    # brems correction
    ma.correctBremsBelle(outputListName="e+:goode", inputListName="e+:uncorrected_p", gammaListName="gamma:brems",
                         angleThreshold=0.15, multiplePhotons=True, path=main_path)
    # ma.correctBrems(outputList="e+:corrected", inputList="e+:uncorrected", gammaList="gamma:bremsinput", 
    #                 maximumAcceptance=3.0, multiplePhotons=False, usePhotonOnlyOnce=True, path=main_path)
    vm.addAlias("isBremsCorrected", "extraInfo(bremsCorrected)")
    
    # select events only containing 1 lepton
    ma.applyEventCuts('formula(nParticlesInList(e-:goode) + nParticlesInList(mu-:goodmu)) == 1', path=main_path)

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
    stdPi0s(listtype=pi0_list, beamBackgroundMVAWeight='MC16rd',
            fakePhotonMVAWeight='MC16rd', path=main_path)
    pi0_daughter_cut = '''daughter(0, beamBackgroundSuppression)>0.5 and daughter(1, beamBackgroundSuppression)>0.5
     and daughter(0, fakePhotonSuppression)>0.1 and daughter(1, fakePhotonSuppression)>0.1'''
    ma.cutAndCopyList('pi0:slow',f'pi0:{pi0_list}', cut=pi0_daughter_cut, path=main_path)
    vm.addAlias('nPi0', 'nParticlesInList(pi0:slow)')

    # use good D± from the correct mass window
    ma.cutAndCopyList('D+:good', 'D+:K2pi', cut='1.855 <M< 1.885',path=main_path)
    ma.reconstructDecay('D*+:veto -> D+:good pi0:slow', cut='', path=main_path)
    
    # BCS and save
    vm.addAlias('massDiff_0', 'massDifference(0)')
    vm.addAlias('dis_massDiff_0','abs( massDiff_0 - 0.14065 )')
    ma.rankByLowest('D*+:veto', 'dis_massDiff_0', numBest=1, path=main_path)   
    
    veto_dict = {'massDiff_0':'DstVeto_massDiff_0', 'daughter(1,p)':'pi0_p', 'daughter(1,cosTheta)':'pi0_cosTheta',}
    ma.variablesToEventExtraInfo('D*+:veto', veto_dict, path=main_path)
    veto_vars = []
    for key, value in veto_dict.items():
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
    # as in the present ntuples: the mass of the matched reconstructed D. The D** mass is mcXc_M (and mcB<1|2>_0_M)
    vm.addAlias('mcDaughter_0_M', 'daughterMCInvariantMass(0)')
    vm.addAlias('mcXc_M', 'mcDaughter(0, M)')
    B_mcDaughters_vars = ['mcDaughter_0_PDG','mcDaughter_1_PDG','mcDaughter_0_M','mcXc_M']

    Ancestor_info = []
    B_types = ['511','521']

    for t in B_types:
        for i in range(10):  # gap MC: 10 daughters (7 before)
            name = f'{t}_{i}_daughterPDG'
            var = f'varForFirstMCAncestorOfType({t}, mcDaughter({i}, PDG))'
            vm.addAlias(name, f'ifNANgiveX({var}, -1.0)')
            Ancestor_info.append(name)
        # gap MC: signed PDG code and number of daughters of the ancestor B
        for name, var in ((f'{t}_PDG', 'PDG'), (f'{t}_nDaughters', 'nMCDaughters')):
            vm.addAlias(name, f'ifNANgiveX(varForFirstMCAncestorOfType({t}, {var}), -1.0)')
            Ancestor_info.append(name)
    # gap MC: which of the two true B mesons the particle comes from (compare with mcB1_index, mcB2_index; -1: none)
    vm.addAlias('ancestorB_index', 'ancestorBIndex')
    Ancestor_info.append('ancestorB_index')

    # gap MC: decay trees of both B mesons, the same for all candidates of an event
    truth_chain = truth_chain_variables()
    for name, var in truth_chain:
        vm.addAlias(name, var)
    truth_vars = ['nMC_K_L'] + [name for name, _ in truth_chain]

    general_mc_vars = ['genGMPDG','genMotherPDG','mcErrors','mcPDG']


    # ----------
    # Build ROE
    # ----------
    ma.fillParticleList('pi+:all', '', path=main_path)
    ma.tagCurlTracks('pi+:all', mcTruth=True, selectorType='mva', path=main_path)
    vm.addAlias('isCurl', 'extraInfo(isCurl)')
    vm.addAlias('isTruthCurl', 'extraInfo(isTruthCurl)')
    vm.addAlias('truthBundleSize', 'extraInfo(truthBundleSize)')

    ma.buildRestOfEvent('B0:De', fillWithMostLikely=True,path=main_path)
    ma.buildRestOfEvent('B0:Dmu', fillWithMostLikely=True,path=main_path)
    

    loose_track = 'dr<10 and abs(dz)<20 and thetaInCDCAcceptance and E < 5.5' 
    loose_gamma = "0.05< clusterE < 5.5"
    tight_track = 'nCDCHits>=0 and thetaInCDCAcceptance and pValue>=0.0005 and \
                    [[pt<0.15 and formula(dr**2/36+dz**2/16)<1] or \
                    [0.15<pt<0.25 and formula(dr**2/49+dz**2/64)<1] or \
                    [0.25<pt<0.5 and formula(dr**2/49+dz**2/16)<1] or \
                    [0.5<pt<1 and formula(dr**2/25+dz**2/36)<1] or \
                    [pt>1 and formula(dr**2+dz**2)<1]]'
    if not setup['roe_brackets']:  # gap MC: the mask before commit 2fdba34
        tight_track = tight_track.replace('[[', '[').replace(']]', ']')
    tight_gamma = 'clusterE>0.05 and abs(clusterTiming)<formula(2*clusterErrorTiming) and abs(clusterTiming)<200 and \
                    beamBackgroundSuppression>0.5 and fakePhotonSuppression>0.1'
    roe_mask1 = ('my_mask',  loose_track, loose_gamma)
    ma.appendROEMasks('B0:De', [roe_mask1], path=main_path)
    ma.appendROEMasks('B0:Dmu', [roe_mask1], path=main_path)
    

    # creates V0 particle lists and uses V0 candidates to update/optimize the Rest Of Event
    ma.updateROEUsingV0Lists('B0:De', mask_names='my_mask', default_cleanup=True, selection_cuts=None,
                             apply_mass_fit=True, fitter='treefit', path=main_path)
    ma.updateROEUsingV0Lists('B0:Dmu', mask_names='my_mask', default_cleanup=True, selection_cuts=None,
                             apply_mass_fit=True, fitter='treefit', path=main_path)
    

    ma.updateROEMask("B0:De","my_mask",tight_track, tight_gamma, path=main_path)
    ma.updateROEMask("B0:Dmu","my_mask",tight_track, tight_gamma, path=main_path)
    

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

    roe_multiplicities = ['nROE_Tracks(my_mask)',]
      # "nROE_Charged(my_mask)",'nROE_ECLClusters(my_mask)',
      # 'nROE_NeutralECLClusters(my_mask)','nROE_KLMClusters',
      # 'nROE_NeutralHadrons(my_mask)',"nROE_Photons(my_mask)",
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
    ma.buildContinuumSuppression(list_name="B0:De", roe_mask="my_mask", path=main_path)
    ma.buildContinuumSuppression(list_name="B0:Dmu", roe_mask="my_mask", path=main_path)
    

    vm.addAlias('KSFWV1','KSFWVariables(et)') #correlates with p_D + p_l
    vm.addAlias('KSFWV2','KSFWVariables(mm2)') #correlates with mm2
    vm.addAlias('KSFWV3','KSFWVariables(hso00)')
    vm.addAlias('KSFWV4','KSFWVariables(hso01)')
    vm.addAlias('KSFWV5','KSFWVariables(hso02)')
    vm.addAlias('KSFWV6','KSFWVariables(hso03)')
    vm.addAlias('KSFWV7','KSFWVariables(hso04)')
    vm.addAlias('KSFWV8','KSFWVariables(hso10)')
    vm.addAlias('KSFWV9','KSFWVariables(hso12)')
    vm.addAlias('KSFWV10','KSFWVariables(hso14)')
    vm.addAlias('KSFWV11','KSFWVariables(hso20)') #correlates with mm2
    vm.addAlias('KSFWV12','KSFWVariables(hso22)')
    vm.addAlias('KSFWV13','KSFWVariables(hso24)')
    vm.addAlias('KSFWV14','KSFWVariables(hoo0)')
    vm.addAlias('KSFWV15','KSFWVariables(hoo1)')
    vm.addAlias('KSFWV16','KSFWVariables(hoo2)')
    vm.addAlias('KSFWV17','KSFWVariables(hoo3)')
    vm.addAlias('KSFWV18','KSFWVariables(hoo4)')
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
        'isContinuumEvent',  "R2",  "thrustBm",  "thrustOm",  "cosTBTO",  "cosTBz",
        "KSFWV1",        "KSFWV2",  "KSFWV3",    "KSFWV4",    "KSFWV5",   "KSFWV6",
        "KSFWV7",        "KSFWV8",  "KSFWV9",    "KSFWV10",   "KSFWV11",  "KSFWV12",
        "KSFWV13",      "KSFWV14",  "KSFWV15",   "KSFWV16",   "KSFWV17",  "KSFWV18",
    #     "CC1",              "CC2",  "CC3",       "CC4",       "CC5",      "CC6",
    #     "CC7",              "CC8",  "CC9",
    ]

    pid_vars = ['p','cosTheta','theta','charge','PDG','mcPDG']
    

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
        + ['pErr','dM','BFM','A1FflightDistanceSig_IP'],
        decay_string='B0:De =norad=> ^D-:K2pi e+:goode',
        prefix=['D'])

    D_daughter_e_vars = vu.create_aliases_for_selected(
        list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'],
        decay_string='B0:De =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] e+:goode',
        prefix=['K', 'pi1', 'pi2'])

    uncorrected_e_pid = []
    for variable in ['electronIDNN']+pid_vars:
        vm.addAlias(f'BFbrems_{variable}', f'daughter(0, {variable})')
        uncorrected_e_pid.append(f'BFbrems_{variable}')
        
    e_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + uncorrected_e_pid + Ancestor_info
        #+ track_variables
        + ['isBremsCorrected','pValue','isCloneTrack','mcSecPhysProc'], 
        decay_string='B0:De =norad=> D-:K2pi ^e+:goode',
        prefix=['ell'])

    candidate_e_vars = ['Ecms', 'nPi0',] + veto_vars + b_e_vars + D_e_vars + D_daughter_e_vars + e_vars
    if data_or_mc == "MC":
        candidate_e_vars += truth_vars

    ma.variablesToNtuple('B0:De', candidate_e_vars, useFloat=True,
                         filename=output_file, treename='B0_e', path=main_path, basketsize=1_000_000)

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
        + ['pErr','dM','BFM','A1FflightDistanceSig_IP'],
        decay_string='B0:Dmu =norad=> ^D-:K2pi mu+:goodmu',
        prefix=['D'])

    D_daughter_mu_vars = vu.create_aliases_for_selected(
        list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'],
        decay_string='B0:Dmu =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] mu+:goodmu',
        prefix=['K', 'pi1', 'pi2'])
        
    mu_vars = vu.create_aliases_for_selected(
        list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + Ancestor_info + pid_vars
        #+ track_variables
        + ['pValue','isCloneTrack','mcSecPhysProc', 'muonIDNN'], 
        decay_string='B0:Dmu =norad=> D-:K2pi ^mu+:goodmu',
        prefix=['ell'])

    candidate_mu_vars = ['Ecms', 'nPi0',] + veto_vars + b_mu_vars + D_mu_vars + D_daughter_mu_vars + mu_vars
    if data_or_mc == "MC":
        candidate_mu_vars += truth_vars

    ma.variablesToNtuple('B0:Dmu', candidate_mu_vars, useFloat=True,
                         filename=output_file, treename='B0_mu', path=main_path, basketsize=1_000_000)

    
    ########################################### wrong charge reconstruction ##########################################
    if args.Energy=='4S':
        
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
    
        ma.appendROEMasks('B0:wc_De', [roe_mask1], path=main_path)
        ma.appendROEMasks('B0:wc_Dmu', [roe_mask1], path=main_path)
    
        ma.updateROEUsingV0Lists('B0:wc_De', mask_names='my_mask', default_cleanup=True, selection_cuts=None,
                                 apply_mass_fit=True, fitter='treefit', path=main_path)
        ma.updateROEUsingV0Lists('B0:wc_Dmu', mask_names='my_mask', default_cleanup=True, selection_cuts=None,
                                 apply_mass_fit=True, fitter='treefit', path=main_path)
    
        ma.updateROEMask("B0:wc_De","my_mask",tight_track, tight_gamma, path=main_path)
        ma.updateROEMask("B0:wc_Dmu","my_mask",tight_track, tight_gamma, path=main_path)
    
        vx.TagV('B0:wc_De',confidenceLevel=0.0,trackFindingType='standard_PXD',MCassociation='breco',constraintType='tube', 
                reqPXDHits=0, maskName='my_mask', fitAlgorithm='KFit', kFitReqReducedChi2=5.0, path=main_path)
        vx.TagV('B0:wc_Dmu',confidenceLevel=0.0,trackFindingType='standard_PXD',MCassociation='breco',constraintType='tube', 
                reqPXDHits=0, maskName='my_mask', fitAlgorithm='KFit', kFitReqReducedChi2=5.0, path=main_path)
    
        ma.applyCuts('B0:wc_De', '[4<roeMbc(my_mask)] and [-5<roeDeltae(my_mask)<5] and \
                      [abs(roeCharge(my_mask))<3] and [0<TagVReChi2IP<100]', path=main_path)
        ma.applyCuts('B0:wc_Dmu', '[4<roeMbc(my_mask)] and [-5<roeDeltae(my_mask)<5] and \
                      [abs(roeCharge(my_mask))<3] and [0<TagVReChi2IP<100]', path=main_path)
    
        ma.buildContinuumSuppression(list_name="B0:wc_De", roe_mask="my_mask", path=main_path)
        ma.buildContinuumSuppression(list_name="B0:wc_Dmu", roe_mask="my_mask", path=main_path)
        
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
            + ['pErr','dM','BFM','A1FflightDistanceSig_IP'],
            decay_string='B0:wc_De =norad=> ^D-:K2pi e-:goode',
            prefix=['D'])
    
        D_daughter_wc_e_vars = vu.create_aliases_for_selected(
            list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'],
            decay_string='B0:wc_De =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] e-:goode',
            prefix=['K', 'pi1', 'pi2'])
    
        uncorrected_e_pid = []
        for variable in ['electronIDNN']+pid_vars:
            vm.addAlias(f'BFbrems_{variable}', f'daughter(0, {variable})')
            uncorrected_e_pid.append(f'BFbrems_{variable}')
            
        wc_e_vars = vu.create_aliases_for_selected(
            list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + uncorrected_e_pid + Ancestor_info
            #+ track_variables
            + ['isBremsCorrected','pValue','isCloneTrack','mcSecPhysProc'], 
            decay_string='B0:wc_De =norad=> D-:K2pi ^e-:goode',
            prefix=['ell'])
    
        candidate_wc_e_vars = ['Ecms', 'nPi0',] + veto_vars + b_wc_e_vars + D_wc_e_vars + D_daughter_wc_e_vars + wc_e_vars
        if data_or_mc == "MC":
            candidate_wc_e_vars += truth_vars
    
        ma.variablesToNtuple('B0:wc_De', candidate_wc_e_vars, useFloat=True,
                             filename=output_file, treename='B0_wc_e', path=main_path, basketsize=1_000_000)
    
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
            + ['pErr','dM','BFM','A1FflightDistanceSig_IP'],
            decay_string='B0:wc_Dmu =norad=> ^D-:K2pi mu-:goodmu',
            prefix=['D'])
    
        D_daughter_wc_mu_vars = vu.create_aliases_for_selected(
            list_of_variables= pid_vars + ['pionIDNN','kaonIDNN','mcErrors','electronIDNN','muonIDNN'],
            decay_string='B0:wc_Dmu =norad=> [D-:K2pi -> ^K+:myk ^pi-:mypi ^pi-:mypi] mu-:goodmu',
            prefix=['K', 'pi1', 'pi2'])
            
        wc_mu_vars = vu.create_aliases_for_selected(
            list_of_variables= cms_kinematics + vc.kinematics + general_mc_vars + Ancestor_info + pid_vars
            #+ track_variables
            + ['pValue','isCloneTrack','mcSecPhysProc', 'muonIDNN'], 
            decay_string='B0:wc_Dmu =norad=> D-:K2pi ^mu-:goodmu',
            prefix=['ell'])
    
        candidate_wc_mu_vars = ['Ecms', 'nPi0',] + veto_vars + b_wc_mu_vars + D_wc_mu_vars + D_daughter_wc_mu_vars + wc_mu_vars
        if data_or_mc == "MC":
            candidate_wc_mu_vars += truth_vars
    
        ma.variablesToNtuple('B0:wc_Dmu', candidate_wc_mu_vars, useFloat=True,
                             filename=output_file, treename='B0_wc_mu', path=main_path, basketsize=1_000_000)
    

    b2.process(path=main_path)
