"""Artificial contract fixtures; no real student learning data is claimed."""
from dataclasses import asdict
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from edugaze.analysis import AOI
from edugaze.education import (load_diagram,load_student_gaze,load_comprehension,matched_diagram,
    annotation_files,load_annotations,analyze_study)
from edugaze.education.demo import demo_study
from edugaze.education.interaction import selected_rectangle
from edugaze.education.reports import study_exports,study_zip
from edugaze.dashboard import service

ROOT=Path(__file__).resolve().parents[1]


class EducationalStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.demo=demo_study()

    def load(self, content=None, origin='synthetic_demo'):
        s=self.demo
        return load_student_gaze(content or s['gaze_csv'],diagrams=s['diagrams'],study_id=s['study_id'],data_origin=origin)

    def csv(self, changes):
        frame=pd.read_csv(io.BytesIO(self.demo['gaze_csv']),dtype=str,keep_default_na=False)
        changed=changes(frame)
        if isinstance(changed,pd.DataFrame):frame=changed
        return frame.to_csv(index=False).encode()

    def test_demo_is_isolated_and_bound_to_two_diagrams(self):
        gaze=self.load()
        self.assertEqual(len(gaze),64)
        self.assertEqual(set(gaze.version),{'original','redesigned'})
        self.assertEqual(set(gaze.data_origin),{'synthetic_demo'})
        self.assertTrue(gaze.inside_image.all())
        self.assertTrue(gaze.valid_duration.all())
        self.assertEqual(gaze.participant_id.nunique(),4)
        for key,diagram in self.demo['diagrams'].items():
            selected=gaze[(gaze.diagram_id==key[0])&(gaze.version==key[1])]
            self.assertEqual(set(selected.diagram_sha256),{diagram.sha256})

    def test_coco_schema_and_provenance_substitution_rejected(self):
        with self.assertRaisesRegex(ValueError,'COCO'):
            self.load(b'name,subject,X,Y,T\nphoto.jpg,1,840,525,100\n')
        with self.assertRaisesRegex(ValueError,'provenance mismatch'): self.load(origin='recorded_student')
        mixed=self.csv(lambda f:f.loc.__setitem__((0,'data_origin'),'recorded_student'))
        with self.assertRaises(ValueError):self.load(mixed)

    def test_image_hash_version_and_registration_errors(self):
        cases=[lambda f:f.__setitem__('diagram_sha256','wrong'),
               lambda f:f.__setitem__('version','unknown'),
               lambda f:f.__setitem__('canvas_width','999'),
               lambda f:f.loc.__setitem__((0,'content_x'),'5'),
               lambda f:f.__setitem__('coordinate_space','normalized_guessed')]
        for edit in cases:
            with self.subTest(edit=edit),self.assertRaises(ValueError): self.load(self.csv(edit))

    def test_display_padding_inverse_transform_and_outliers(self):
        diagram=self.demo['diagrams'][('cnn_demo','original')]
        frame=pd.read_csv(io.BytesIO(self.demo['gaze_csv']))
        frame=frame[(frame.version=='original')&(frame.participant_id=='demo_01')].iloc[:3].copy()
        frame['coordinate_space']='display_pixels';frame['canvas_width']=1600;frame['canvas_height']=1000
        frame['content_x']=200;frame['content_y']=140;frame['content_width']=1200;frame['content_height']=720
        frame['x']=[800,199,1400];frame['y']=[500,500,500]
        gaze=self.load(frame.to_csv(index=False).encode())
        np.testing.assert_array_equal(gaze.x_image,[600,-1,1200])
        np.testing.assert_array_equal(gaze.y_image,[360,360,360])
        self.assertEqual(gaze.inside_image.tolist(),[True,False,False])
        self.assertEqual(diagram.image_size,(1200,720))

    def test_missing_durations_and_timing_never_imputed(self):
        content=self.csv(lambda f:f.drop(columns=['duration_ms','fixation_onset_ms','trial_start_ms']))
        gaze=self.load(content)
        result=analyze_study(gaze,self.demo['diagrams'])
        self.assertTrue(result['trial_statistics'].total_fixation_duration_ms.isna().all())
        self.assertTrue(result['trial_statistics'].time_to_first_fixation_ms.isna().all())
        matched=matched_diagram(gaze,self.demo['diagrams'][('cnn_demo','original')],data_origin='synthetic_demo')
        heat=service.generate_heatmap(matched,weighting='count',sigma=0,dpi=60)
        self.assertEqual(heat['metadata']['used_fixations'],32)
        with self.assertRaises(ValueError):service.generate_heatmap(matched,weighting='duration',dpi=60)

    def test_recorded_format_contract_preserves_supplied_values(self):
        # Test-only artificial records simulate the measured-data contract in memory.
        # No file or output is presented as an actual student measurement.
        s=self.demo
        frame=pd.read_csv(io.BytesIO(s['gaze_csv']))
        frame=frame[(frame.version=='original')&(frame.participant_id=='demo_01')].iloc[:2].copy()
        frame['participant_id']='fixture_01';frame['data_origin']='recorded_student'
        frame['duration_ms']=[123,np.nan]
        frame=frame.drop(columns=['fixation_onset_ms','trial_start_ms'])
        gaze=load_student_gaze(frame.to_csv(index=False).encode(),diagrams=s['diagrams'],study_id=s['study_id'],data_origin='recorded_student')
        self.assertEqual(gaze.duration_ms.iloc[0],123)
        self.assertTrue(pd.isna(gaze.duration_ms.iloc[1]))
        result=analyze_study(gaze,s['diagrams'])['trial_statistics'].iloc[0]
        self.assertTrue(pd.isna(result.total_fixation_duration_ms))
        self.assertTrue(pd.isna(result.time_to_first_fixation_ms))
        self.assertEqual(matched_diagram(gaze,s['diagrams'][('cnn_demo','original')],data_origin='recorded_student').data_kind,'recorded_student_gaze')

    def test_duplicate_and_invalid_fixation_indices_rejected(self):
        frame=pd.read_csv(io.BytesIO(self.demo['gaze_csv']))
        with self.assertRaises(ValueError):self.load(pd.concat([frame,frame.iloc[:1]]).to_csv(index=False).encode())
        with self.assertRaises(ValueError):self.load(self.csv(lambda f:f.loc.__setitem__((0,'fixation_index'),'1.5')))

    def test_annotation_checksum_roundtrip_and_interactive_selection(self):
        s=self.demo;diagram=s['diagrams'][('cnn_demo','original')];aois=s['annotations'][('cnn_demo','original')]
        files=annotation_files(diagram,aois,study_id=s['study_id'],data_origin='synthetic_demo')
        for suffix in ['.csv','.json']:
            self.assertEqual(load_annotations(files['annotations'+suffix],suffix,diagram,study_id=s['study_id'],data_origin='synthetic_demo'),aois)
            with self.assertRaises(ValueError):load_annotations(files['annotations'+suffix],suffix,s['diagrams'][('cnn_demo','redesigned')],study_id=s['study_id'],data_origin='synthetic_demo')
        selection={'x':[1150,1050],'y':[140,100]}
        a=selected_rectangle(selection,aoi_id='test_region',name='Fixture region',diagram=diagram,existing=aois)
        self.assertEqual((a.x,a.y,a.width,a.height),(1050,100,100,40))
        with self.assertRaises(ValueError):selected_rectangle({'x':[100,400],'y':[200,400]},aoi_id='overlap',name='Overlap',diagram=diagram,existing=aois)

    def test_scores_exact_join_bounds_and_no_fabrication(self):
        s=self.demo;gaze=self.load()
        def scores(content):return load_comprehension(content,gaze=gaze,diagrams=s['diagrams'],study_id=s['study_id'],data_origin='synthetic_demo')
        valid=scores(s['scores_csv'])
        self.assertEqual(len(valid),8)
        self.assertTrue(valid.score_percent.between(0,100).all())
        frame=pd.read_csv(io.BytesIO(s['scores_csv']),dtype=str)
        for field,value in [('trial_id','not_observed'),('score','11'),('max_score','0'),('diagram_sha256','other')]:
            broken=frame.copy();broken.loc[0,field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):scores(broken.to_csv(index=False).encode())
        with self.assertRaises(ValueError):scores(pd.concat([frame,frame.iloc[:1]]).to_csv(index=False).encode())
        no_scores=analyze_study(gaze,s['diagrams'])
        self.assertTrue(no_scores['gaze_score_associations'].empty)
        self.assertNotIn('score_percent',no_scores['comprehension_join'])

    def test_matched_version_comparisons_and_participant_level_associations(self):
        s=self.demo;gaze=self.load()
        scores=load_comprehension(s['scores_csv'],gaze=gaze,diagrams=s['diagrams'],study_id=s['study_id'],data_origin='synthetic_demo')
        result=analyze_study(gaze,s['diagrams'],annotations=s['annotations'],scores=scores)
        self.assertEqual(len(result['paired_version_comparison']),4)
        self.assertEqual(len(result['paired_comprehension']),4)
        self.assertEqual(set(result['gaze_score_associations'].independent_participants),{4})
        self.assertEqual(len(result['aoi_trial_statistics']),32)
        no_pair=analyze_study(gaze[gaze.version=='original'],s['diagrams'])
        self.assertTrue(no_pair['paired_version_comparison'].empty)
        constant=scores.copy();constant['score_percent']=50
        associations=analyze_study(gaze,s['diagrams'],scores=constant)['gaze_score_associations']
        self.assertTrue(associations.pearson_r.isna().all())

    def test_repeated_trials_do_not_inflate_independent_sample_size(self):
        s=self.demo;gaze=self.load()
        score=load_comprehension(s['scores_csv'],gaze=gaze,diagrams=s['diagrams'],study_id=s['study_id'],data_origin='synthetic_demo')
        duplicate=gaze.copy();duplicate['trial_id']='trial_02';duplicate['record_index']+=100
        more=score.copy();more['trial_id']='trial_02'
        result=analyze_study(pd.concat([gaze,duplicate]),s['diagrams'],scores=pd.concat([score,more]))
        self.assertEqual(set(result['gaze_score_associations'].independent_participants),{4})
        self.assertEqual(result['participant_comparison'].trial_count.tolist(),[2]*8)

    def test_different_image_sizes_do_not_create_pixel_path_deltas(self):
        s=self.demo;assets=dict(s['diagrams'])
        stream=io.BytesIO();Image.new('RGB',(800,600),'white').save(stream,format='PNG')
        smaller=load_diagram(stream.getvalue(),diagram_id='cnn_demo',version='redesigned')
        assets[('cnn_demo','redesigned')]=smaller
        frame=pd.read_csv(io.BytesIO(s['gaze_csv']))
        mask=frame.version.eq('redesigned')
        frame.loc[mask,'diagram_sha256']=smaller.sha256
        frame.loc[mask,'x']=frame.loc[mask,'x']*800/1200
        frame.loc[mask,'y']=frame.loc[mask,'y']*600/720
        frame.loc[mask,['canvas_width','content_width']]=800
        frame.loc[mask,['canvas_height','content_height']]=600
        gaze=load_student_gaze(frame.to_csv(index=False).encode(),diagrams=assets,study_id=s['study_id'],data_origin='synthetic_demo')
        paired=analyze_study(gaze,assets)['paired_version_comparison']
        self.assertFalse(paired.pixel_path_comparable.any())
        self.assertTrue(paired.total_scanpath_length_px_delta_redesigned_minus_original.isna().all())

    def test_jpeg_orientation_is_explicit_and_transparent_png_is_white(self):
        stream=io.BytesIO();image=Image.new('RGB',(100,50),'white')
        image.save(stream,format='JPEG')
        asset=load_diagram(stream.getvalue(),diagram_id='test',version='original')
        self.assertEqual(asset.image_size,(100,50));self.assertEqual(asset.suffix,'.jpg')
        rotated=io.BytesIO();exif=Image.Exif();exif[274]=6;image.save(rotated,format='JPEG',exif=exif)
        with self.assertRaisesRegex(ValueError,'EXIF'):load_diagram(rotated.getvalue(),diagram_id='test',version='original')
        alpha=io.BytesIO();Image.new('RGBA',(10,10),(0,0,0,0)).save(alpha,format='PNG')
        white=load_diagram(alpha.getvalue(),diagram_id='test',version='original')
        np.testing.assert_array_equal(white.pixels_bgr[0,0],[255,255,255])

    def test_synthetic_plot_png_metadata_and_report_labels(self):
        s=self.demo;gaze=self.load();diagram=s['diagrams'][('cnn_demo','original')]
        matched=matched_diagram(gaze,diagram,data_origin='synthetic_demo',participant='demo_01')
        scan=service.generate_scanpath(matched,participant='demo_01',record_index=0,dpi=60)
        self.assertIn('SYNTHETIC DEMO',scan['interactive_json'])
        with Image.open(io.BytesIO(scan['png'])) as image:
            self.assertEqual(json.loads(image.info['Description'])['data_kind'],'synthetic_demo')
        files,report=study_exports(gaze,s['diagrams'],study_id=s['study_id'],data_origin='synthetic_demo',annotations=s['annotations'],dpi=60,include_individual_plots=False)
        self.assertEqual(report['data_origin'],'synthetic_demo')
        self.assertIn('NO MEASURED STUDENTS',report['notice'])
        with Image.open(io.BytesIO(files['cnn_demo/original/aoi_overlay.png'])) as image:
            self.assertEqual(json.loads(image.info['Description'])['data_kind'],'synthetic_demo')
        for name,content in files.items():
            if name.endswith('.csv') and content.strip():
                frame=pd.read_csv(io.BytesIO(content))
                if len(frame):self.assertEqual(set(frame.data_origin),{'synthetic_demo'},name)
        import zipfile
        with zipfile.ZipFile(io.BytesIO(study_zip(files))) as archive:
            self.assertIn('cnn_demo/redesigned/heatmap_all_count.png',archive.namelist())
        with self.assertRaises(ValueError):study_zip({'../escape':b'no'})

    def test_invalid_images_rejected_and_identity_is_preserved(self):
        with self.assertRaises(ValueError):load_diagram(b'not an image',diagram_id='valid',version='original')
        s=self.demo;diagram=s['diagrams'][('cnn_demo','original')]
        with self.assertRaises(ValueError):load_diagram(diagram.content,diagram_id='../escape',version='original')
        gaze=self.load();matched=matched_diagram(gaze,diagram,data_origin='synthetic_demo')
        np.testing.assert_array_equal(matched.fixations.x,matched.fixations.x_image)
        np.testing.assert_array_equal(matched.fixations.y,matched.fixations.y_image)


class EducationalDashboardTests(unittest.TestCase):
    def app(self):
        at=AppTest.from_file(str(ROOT/'streamlit_app.py'),default_timeout=120).run()
        at.radio(key='navigation').set_value('Educational study').run()
        self.assertFalse(at.exception,[e.message for e in at.exception]);self.assertFalse(at.error,[e.value for e in at.error])
        return at

    def test_complete_synthetic_dashboard_workflow(self):
        at=self.app()
        self.assertIn('SYNTHETIC DEMO',at.warning[0].value)
        at.button(key='edu_generate_scan').click().run();at.button(key='edu_generate_heat').click().run()
        self.assertEqual(at.session_state['edu_scan']['metadata']['data_kind'],'synthetic_demo')
        at.selectbox(key='edu_population').set_value('All students').run()
        at.button(key='edu_generate_heat').click().run()
        self.assertEqual(at.session_state['edu_heat']['metadata']['used_fixations'],32)
        at.button(key='edu_compare').click().run()
        self.assertEqual(len(at.session_state['edu_comparison']['paired_version_comparison']),4)
        at.button(key='edu_export').click().run()
        artifact=at.session_state['edu_exports']
        self.assertEqual(artifact['report']['data_origin'],'synthetic_demo')
        self.assertIn('selected_student_heatmap.png',artifact['files'])
        self.assertFalse(at.exception);self.assertFalse(at.error)
        at.selectbox(key='edu_version').set_value('redesigned').run()
        self.assertNotIn('edu_exports',at.session_state)

    def test_educational_route_does_not_load_coco(self):
        at=AppTest.from_file(str(ROOT/'streamlit_app.py'),default_timeout=120)
        at.session_state['navigation']='Educational study'
        with patch('edugaze.dashboard.app._dataset',side_effect=AssertionError('COCO must not load')):
            at.run()
        self.assertFalse(at.exception,[e.message for e in at.exception])
        self.assertFalse(at.error)

    def test_recorded_upload_mode_rejects_synthetic_data(self):
        s=demo_study();at=self.app()
        at.radio(key='edu_mode').set_value('Recorded student study').run()
        at.text_input(key='edu_study_id').set_value(s['study_id']).run()
        at.text_input(key='edu_diagram_id').set_value('cnn_demo').run()
        original=s['diagrams'][('cnn_demo','original')];redesigned=s['diagrams'][('cnn_demo','redesigned')]
        at.file_uploader(key='edu_original').set_value(('original.png',original.content,'image/png')).run()
        at.file_uploader(key='edu_redesigned').set_value(('redesigned.png',redesigned.content,'image/png')).run()
        at.file_uploader(key='edu_gaze_upload').set_value(('synthetic.csv',s['gaze_csv'],'text/csv')).run()
        self.assertFalse(at.exception)
        self.assertTrue(any('provenance mismatch' in e.value for e in at.error))
