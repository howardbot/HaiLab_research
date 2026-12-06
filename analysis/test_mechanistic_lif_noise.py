"""Narrow parameter/provenance-independent contracts for the fixed noise arms."""
from dataclasses import asdict, replace
import unittest
from unittest.mock import patch

import numpy as np
import mechanistic_lif_noise as model


class NoiseArmChecks(unittest.TestCase):
    def test_sigma_mapping_changes_no_other_physical_or_graph_parameter(self):
        p=replace(model.lif.Parameters(),dt_s=.001,start_s=-1.25,end_s=.5,noise_sd_pa=60.)
        original=asdict(p)
        reference=model.lif.build_network(4,4,p,seed=71)
        for i,gain in enumerate((1.,1.,1.,1.,2.,4.)):
            arm=model.arm_parameters(p,i);expected=dict(original,noise_sd_pa=60.*gain)
            self.assertEqual(asdict(arm),expected)
            network=model.lif.build_network(4,4,arm,seed=71)
            for k in ('area','inhibitory','readout_indices','weights_exc_ns','weights_inh_ns'):
                np.testing.assert_array_equal(network[k],reference[k])
        with self.assertRaises(ValueError):model.arm_parameters(p,6)

    def test_renaming_b25_without_rescaling_is_exact_engine_replay(self):
        p=replace(model.lif.Parameters(),dt_s=.001,start_s=-.02,end_s=.04,noise_sd_pa=60.,record_every_n=1)
        n=model.lif.build_network(4,4,p,seed=72)
        n=model.recruitment.current_network(n,[300.,320.,130.,140.,140.,150.])
        parent=model.combined.simulate(n,p,((0.,.03),),3,97,model.combined.MECHANISMS[3])
        renamed=model.combined.simulate(n,p,((0.,.03),),3,97,model.NEW_MECHANISMS[0])
        for k,v in parent.items():np.testing.assert_array_equal(renamed[k],v)

    def test_calibration_delegates_own_baseline_then_visual_with_same_arm_and_seeds(self):
        network=object();p=model.lif.Parameters();target=np.arange(8.)+10.;rates=np.arange(4.)+10.
        baseline=np.array([200.,220.]);seeds=np.array([71,81]);warm=np.array([100.,110.,120.,130.])
        final=np.r_[baseline,warm];stage=dict(selected_rates=target[:2]);current=dict(mean_rates=np.r_[target[:2],rates[2:]])
        history=object();mechanism=model.NEW_MECHANISMS[1]
        with patch.object(model.combined,'baseline_calibration',return_value=(baseline,stage)) as first, \
             patch.object(model.combined,'visual_calibration',return_value=(final,current,history)) as second:
            result=model.calibration(network,p,target,rates,seeds,mechanism,warm)
        self.assertIs(result[0],final);self.assertIs(result[1],current)
        args=first.call_args.args
        self.assertIs(args[0],network);self.assertIs(args[1],p);np.testing.assert_array_equal(args[2],target[:2]);self.assertIs(args[3],seeds);self.assertIs(args[4],mechanism)
        args=second.call_args.args
        self.assertIs(args[0],network);self.assertIs(args[1],p);self.assertIs(args[2],target);np.testing.assert_array_equal(args[3],rates[2:]);self.assertIs(args[4],seeds);self.assertIs(args[5],mechanism);self.assertIs(args[6],baseline);self.assertIs(args[7],warm)


if __name__=='__main__':unittest.main()
