"""Artificial protocol fixtures only; these do not establish webcam accuracy."""
import copy,json,unittest
import numpy as np
from edugaze.education.demo import demo_study
from edugaze.education.study import load_diagram,load_student_gaze
from edugaze.collection.importer import load_raw_session,sample_density
from pathlib import Path

class RawCollectionTests(unittest.TestCase):
    def setUp(self):
        p=Path('data/educational/synthetic/cnn_demo/diagram_original.png')
        if not p.exists(): p=next(Path('data/educational/synthetic/cnn_demo').glob('*original*.png'))
        self.asset=load_diagram(p.read_bytes(),diagram_id='fixture',version='original')
        w,h=self.asset.image_size
        self.session=dict(schema_version=1,data_kind='webcam_raw_estimates',participant_id='fixture_only',session_id='fixture',
            consent={'accepted_utc':'2026-01-01T00:00:00Z'},validation={'passed':False},
            diagram=dict(sha256=self.asset.sha256,diagram_id='fixture',version='original',width=w,height=h,
                viewport=dict(width=w+200,height=h+100),rectangle=dict(left=100,top=50,width=w,height=h)),
            task=dict(start_ms=100,end_ms=300),samples=[dict(sample_index=i,t_ms=110+i*40,task_elapsed_ms=10+i*40,x_css=200,y_css=150,valid_prediction=True) for i in range(4)])
    def load(self):return load_raw_session(json.dumps(self.session),self.asset)
    def test_alignment_and_occupancy(self):
        rows=self.load();self.assertEqual(rows.x_image.tolist(),[100]*4);self.assertEqual(rows.y_image.tolist(),[100]*4)
        density=sample_density(rows,self.asset.image_size,sigma=0);self.assertEqual(density[100,100],4);self.assertEqual(density.sum(),4)
        self.assertEqual(rows.attrs['quality']['callback_rate_hz'],25);self.assertFalse(rows.attrs['quality']['calibration_passed'])
        self.assertNotIn('fixation_index',rows)
    def test_invalid_predictions_and_outside_preserved(self):
        self.session['samples'][0].update(x_css=None,y_css=None,valid_prediction=False)
        self.session['samples'][1]['x_css']=0
        rows=self.load();self.assertEqual(len(rows),4);self.assertEqual(rows.coordinate_valid.sum(),2)
    def test_timing_rejected(self):
        for mutate in [lambda s:s['task'].update(end_ms=0),lambda s:s['samples'][1].update(t_ms=109),lambda s:s['samples'][0].update(task_elapsed_ms=1)]:
            old=copy.deepcopy(self.session);mutate(self.session)
            with self.assertRaises(ValueError):self.load()
            self.session=old
    def test_identity_and_consent(self):
        self.session['diagram']['sha256']='wrong'
        with self.assertRaises(ValueError):self.load()
        self.session['diagram']['sha256']=self.asset.sha256;self.session['consent']={}
        with self.assertRaises(ValueError):self.load()
    def test_raw_is_not_fixation_csv(self):
        rows=self.load()
        with self.assertRaises(ValueError):load_student_gaze(rows.to_csv(index=False).encode(),diagrams={('fixture','original'):self.asset},study_id='fixture',data_origin='recorded_student')
    def test_smoothing_and_input(self):
        rows=self.load();density=sample_density(rows,self.asset.image_size,sigma=8)
        self.assertEqual(density.shape,self.asset.pixels_bgr.shape[:2]);self.assertTrue(np.isfinite(density).all())
        with self.assertRaises(ValueError):sample_density(rows,self.asset.image_size,sigma=-1)
