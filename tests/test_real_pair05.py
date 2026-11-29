"""Real-video split isolation and independent annotation provenance regressions."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_real_pair05 import require_reviewed,reviewed_targets,gates


def rows():
    return [dict(stem=s,split=s,video_id=v,frame_index=i,timestamp_s=t,
                 source_video_sha256=d*64,annotation_status='reviewed')
            for s,v,i,t,d in [('train','handling',15,.5,'a'),('val','handling',150,5.,'a'),('test','clean',15,.5,'b')]]


def metric(f1=.8,recall=.8,fp=2):
    return {'overall':{'f1':f1,'fp':fp},'per_class_1based':{'5':{'recall':recall},'6':{'recall':recall}}}


class RealPairProtocolTests(unittest.TestCase):
    def test_exact_gap_and_separate_recording(self):
        groups,gap,_=require_reviewed(rows(),4.5)
        self.assertEqual(gap,4.5)
        self.assertEqual(len(groups['test']),1)

    def test_rejects_short_gap(self):
        value=rows();value[1]['timestamp_s']=4.99
        with self.assertRaises(ValueError):require_reviewed(value,4.5)

    def test_rejects_same_recording_test(self):
        value=rows();value[2]['video_id']='handling'
        with self.assertRaises(ValueError):require_reviewed(value,4.5)

    def test_rejects_pending_annotation(self):
        value=rows();value[0]['annotation_status']='pending'
        with self.assertRaises(ValueError):require_reviewed(value,4.5)

    def test_real_improvement_cannot_hide_synthetic_regression(self):
        baseline={'real_validation':metric(.7),'synthetic_validation':metric(.9)}
        candidate={'real_validation':metric(.85),'synthetic_validation':metric(.84)}
        result=gates(candidate,baseline)
        self.assertTrue(result['real_improvement'])
        self.assertFalse(result['synthetic_validation_f1_drop_at_most_.05'])

    def test_overall_gain_cannot_hide_class_recall_drop(self):
        baseline={'real_validation':metric(.7,.8),'synthetic_validation':metric(.9)}
        candidate={'real_validation':metric(.85,.69),'synthetic_validation':metric(.9)}
        self.assertFalse(gates(candidate,baseline)['each_class_recall_drop_at_most_.10'])


class RealPairAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.path=Path(self.temporary.name)
        self.row={'stem':'example','split':'train','mask':'mask.png','meta':'meta.json','label':'label.txt'}
        mask=np.zeros((40,40),np.uint16);mask[8:20,8:20]=1
        cv2.imwrite(str(self.path/'mask.png'),mask)
        (self.path/'label.txt').write_text('4 .2 .2 .475 .2 .475 .475 .2 .475\n',encoding='utf-8')
        self.meta={'annotation_source':'independent_cv_manual','annotation_method':'assistant_visual_review; no_model_predictions',
                   'instances':[{'class_id':4,'mask_id':1}]}

    def tearDown(self):self.temporary.cleanup()

    def check(self):
        (self.path/'meta.json').write_text(json.dumps(self.meta),encoding='utf-8')
        return reviewed_targets(self.path,self.row,True)

    def test_negative_provenance_statement_is_not_pseudolabel(self):
        target,_,shape,_,quality=self.check()
        self.assertEqual(target[0]['class_id'],4)
        self.assertEqual(shape,(40,40))
        self.assertAlmostEqual(quality['5'],1)

    def test_positive_pseudolabel_flag_rejected(self):
        self.meta['model_prediction_as_ground_truth']=True
        with self.assertRaises(ValueError):self.check()

    def test_class_instance_swap_rejected(self):
        self.meta['instances'][0]['mask_id']=2
        with self.assertRaises(ValueError):self.check()


if __name__=='__main__':unittest.main()
