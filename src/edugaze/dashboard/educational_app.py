"""Separate educational-study workspace; never loads or repurposes COCO gaze."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

from edugaze.analysis import analyze_gaze
from edugaze.education import (GAZE_COLUMNS,SCORE_COLUMNS,load_diagram,load_student_gaze,
    load_comprehension,matched_diagram,annotation_files,load_annotations,analyze_study)
from edugaze.education.demo import demo_study
from edugaze.education.study import identifier
from edugaze.education.interaction import annotation_canvas,selected_rectangle
from edugaze.education.reports import study_exports,study_zip
from . import service


@st.cache_data(show_spinner=False)
def _demo(): return demo_study()


def _clear():
    for key in ['edu_scan','edu_heat','edu_comparison','edu_exports']:
        st.session_state.pop(key,None)


def _token(study_id,origin,diagram):
    return f'{study_id}|{origin}|{diagram.diagram_id}|{diagram.version}|{diagram.sha256}'


def _annotation_panel(diagram, aois, *, token, study_id, origin):
    st.markdown('#### Define and save important regions')
    st.caption('Drag a box on the diagram, enter a unique logical ID/name and add it. The same ID should refer to the same teaching element in both versions. Overlapping regions are rejected.')
    st.caption(f'{len(aois)} saved regions for {diagram.version}')
    figure=annotation_canvas(diagram,data_origin=origin,aois=aois)
    event=st.plotly_chart(figure,width='stretch',on_select='rerun',selection_mode='box',key=f'edu_canvas_{token}')
    boxes=event.selection.get('box',[])
    left,right=st.columns(2)
    region_id=left.text_input('Region ID',value='region_1',key=f'edu_aoi_id_{token}')
    name=right.text_input('Region name',value='Important region',key=f'edu_aoi_name_{token}')
    if boxes:
        st.caption(f'Selected image-pixel rectangle: {boxes[-1]}')
    if st.button('Add selected region',key='edu_add_region',disabled=not boxes):
        aoi=selected_rectangle(boxes[-1],aoi_id=region_id,name=name,diagram=diagram,existing=aois)
        st.session_state.edu_aoi_store[token]=aois+[aoi]
        st.session_state['edu_editor_revision']=st.session_state.get('edu_editor_revision',0)+1
        _clear();st.rerun()
    frame=pd.DataFrame([asdict(a) for a in aois],columns=['aoi_id','name','x','y','width','height'])
    edited=st.data_editor(frame,num_rows='dynamic',width='stretch',hide_index=True,
                         key=f'edu_editor_{token}_{st.session_state.get("edu_editor_revision",0)}')
    if st.button('Apply AOI table',key='edu_apply_aois'):
        if edited.empty:
            updated=[]
        else: updated=service.parse_aois(edited.to_csv(index=False).encode(),'.csv',diagram.image_size)
        st.session_state.edu_aoi_store[token]=updated
        st.session_state['edu_editor_revision']=st.session_state.get('edu_editor_revision',0)+1
        _clear();st.rerun()
    uploaded=st.file_uploader('Import saved diagram annotations',type=['json','csv'],key=f'edu_annotation_upload_{token}')
    if uploaded and st.button('Import annotations',key='edu_import_aois'):
        updated=load_annotations(uploaded.getvalue(),Path(uploaded.name).suffix.lower(),diagram,
                                 study_id=study_id,data_origin=origin)
        st.session_state.edu_aoi_store[token]=updated
        st.session_state['edu_editor_revision']=st.session_state.get('edu_editor_revision',0)+1
        _clear();st.rerun()
    if aois:
        saved=annotation_files(diagram,aois,study_id=study_id,data_origin=origin)
        a,b=st.columns(2)
        a.download_button('Save AOIs as JSON',saved['annotations.json'],f'{diagram.version}_annotations.json','application/json',on_click='ignore',key='edu_save_aoi_json')
        b.download_button('Save AOIs as CSV',saved['annotations.csv'],f'{diagram.version}_annotations.csv','text/csv',on_click='ignore',key='edu_save_aoi_csv')
    else: st.info('No AOIs yet. Draw a region or add rows to the table; no whole-diagram AOI is assumed.')


def main():
    st.subheader('Educational diagram study')
    st.caption('A separate study workflow: uploaded educational stimuli, student fixation events and optional measured assessment scores.')
    mode=st.radio('Educational data source',['Synthetic demonstration','Recorded student study'],horizontal=True,key='edu_mode')
    demo_mode=mode=='Synthetic demonstration'
    if demo_mode:
        st.warning('SYNTHETIC DEMO — every gaze point, duration, timestamp and score is artificial. No real students or learning evidence.')
        study=_demo();study_id=study['study_id'];origin='synthetic_demo';diagrams=study['diagrams']
        gaze_content=study['gaze_csv'];score_content=study['scores_csv']
        a,b=st.columns(2)
        a.download_button('Synthetic gaze CSV',gaze_content,'SYNTHETIC_gaze.csv','text/csv',on_click='ignore',key='edu_demo_gaze')
        b.download_button('Synthetic scores CSV',score_content,'SYNTHETIC_scores.csv','text/csv',on_click='ignore',key='edu_demo_scores')
    else:
        st.info('Use consented, pseudonymous student records and the exact presented diagram files. Follow your institution’s ethics review and data-protection requirements. See docs/educational_studies.md.')
        a,b=st.columns(2)
        study_id=a.text_input('Study ID',value='study_001',key='edu_study_id')
        diagram_id=b.text_input('Diagram family ID',value='diagram_001',key='edu_diagram_id')
        a,b=st.columns(2)
        original=a.file_uploader('Original educational diagram',type=['png','jpg','jpeg'],key='edu_original')
        redesigned=b.file_uploader('Redesigned educational diagram (optional)',type=['png','jpg','jpeg'],key='edu_redesigned')
        diagrams={}
        for version,uploaded in [('original',original),('redesigned',redesigned)]:
            if uploaded:
                asset=load_diagram(uploaded.getvalue(),diagram_id=diagram_id,version=version)
                diagrams[(diagram_id,version)]=asset
        if not diagrams:
            st.info('Upload a CNN, network, flowchart, biology or other instructional diagram to begin. COCO photographs and fixations are not substituted.')
            return
        origin='recorded_student'
        a,b=st.columns(2)
        gaze_upload=a.file_uploader('Recorded student fixation CSV',type=['csv'],key='edu_gaze_upload')
        score_upload=b.file_uploader('Comprehension results CSV (optional)',type=['csv'],key='edu_score_upload')
        gaze_content=gaze_upload.getvalue() if gaze_upload else None
        score_content=score_upload.getvalue() if score_upload else None
    identifier(study_id)
    st.session_state.setdefault('edu_aoi_store',{})
    for key,asset in diagrams.items():
        token=_token(study_id,origin,asset)
        if token not in st.session_state.edu_aoi_store:
            st.session_state.edu_aoi_store[token]=list(study['annotations'][key]) if demo_mode else []
    versions=[key[1] for key in diagrams]
    if st.session_state.get('edu_version') not in versions: st.session_state.edu_version=versions[0]
    version=st.selectbox('Diagram version',versions,key='edu_version')
    diagram=next(asset for asset in diagrams.values() if asset.version==version)
    token=_token(study_id,origin,diagram)
    asset_metadata=[{'study_id':study_id,'diagram_id':asset.diagram_id,'version':asset.version,
        'data_origin':origin,'diagram_sha256':asset.sha256,'image_width':asset.image_size[0],
        'image_height':asset.image_size[1]} for asset in diagrams.values()]
    with st.expander('Stimulus identity and alignment requirements'):
        st.dataframe(pd.DataFrame(asset_metadata),hide_index=True,width='stretch')
        st.caption('Checksums bind records and annotations to the exact file. For display pixels, provide the measured rendered rectangle; the app never guesses centering, cropping or resizing. Metadata checks cannot replace tracker calibration.')
    a,b,c=st.columns(3)
    a.download_button('Student gaze template',(','.join(GAZE_COLUMNS)+'\n').encode(),'student_gaze_template.csv','text/csv',on_click='ignore',key='edu_gaze_template')
    b.download_button('Comprehension template',(','.join(SCORE_COLUMNS)+'\n').encode(),'comprehension_template.csv','text/csv',on_click='ignore',key='edu_score_template')
    c.download_button('Stimulus manifest',json.dumps(asset_metadata,indent=2).encode(),'stimulus_manifest.json','application/json',on_click='ignore',key='edu_manifest')
    diagram_tab,gaze_tab,visual_tab,compare_tab,export_tab=st.tabs(['Diagram & AOIs','Imported gaze','Student visualizations','Comparisons & scores','Study exports'])
    with diagram_tab:
        _annotation_panel(diagram,st.session_state.edu_aoi_store[token],token=token,study_id=study_id,origin=origin)
    annotations={key:st.session_state.edu_aoi_store[_token(study_id,origin,asset)] for key,asset in diagrams.items()}
    signature=hashlib.sha256((study_id+origin+''.join(a.sha256 for a in diagrams.values())).encode()+(gaze_content or b'')+(score_content or b'')+
        json.dumps({str(k):[asdict(a) for a in values] for k,values in annotations.items()},sort_keys=True).encode()).hexdigest()
    if signature!=st.session_state.get('edu_signature'):
        _clear();st.session_state.edu_signature=signature
    if gaze_content is None:
        with gaze_tab: st.info('Import measured fixation events in the educational CSV format. No student gaze is fabricated from the diagram or COCO.')
        with visual_tab: st.info('Student visualizations become available after a matching gaze CSV is imported.')
        return
    if len(gaze_content)>50*1024*1024 or (score_content and len(score_content)>10*1024*1024):
        raise ValueError('Gaze CSV is limited to 50 MB and comprehension CSV to 10 MB')
    gaze=load_student_gaze(gaze_content,diagrams=diagrams,study_id=study_id,data_origin=origin)
    scores=load_comprehension(score_content,gaze=gaze,diagrams=diagrams,study_id=study_id,data_origin=origin) if score_content else None
    with gaze_tab:
        st.metric('Imported educational fixations',len(gaze))
        st.caption(f'{int(gaze.inside_image.sum())} coordinate-valid events; {int((~gaze.inside_image).sum())} outliers/padding/missing positions retained and flagged. Provenance: {origin}.')
        st.dataframe(gaze,hide_index=True,width='stretch',height=300)
    current=gaze[gaze.diagram_id.eq(diagram.diagram_id)&gaze.version.eq(version)]
    if current.empty:
        with visual_tab: st.info('No gaze records for this diagram version. Other imported versions can still be compared/exported.')
    else:
        with visual_tab:
            people=sorted(current.participant_id.unique())
            if st.session_state.get('edu_student') not in people: st.session_state.edu_student=people[0]
            student=st.selectbox('Student participant',people,key='edu_student')
            selected=current[current.participant_id.eq(student)]
            trials=sorted(int(v) for v in selected.record_index.unique())
            if st.session_state.get('edu_trial') not in trials: st.session_state.edu_trial=trials[0]
            trial=st.selectbox('Student source trial',trials,key='edu_trial')
            a,b,c=st.columns(3)
            scope=a.selectbox('Heatmap population',['Selected student','All students'],key='edu_population')
            weighting=b.selectbox('Educational heatmap weighting',['duration','count'],key='edu_weighting')
            sigma=c.slider('Educational smoothing (pixels)',0.,100.,24.,1.,key='edu_sigma')
            a,b=st.columns(2)
            alpha=a.slider('Educational opacity',0.,1.,.65,.05,key='edu_alpha')
            dpi=b.selectbox('Educational PNG DPI',[150,300],key='edu_dpi')
            plot_context=(signature,version,student,trial,scope,weighting,sigma,alpha,dpi)
            if plot_context!=st.session_state.get('edu_plot_context'):
                for key in ['edu_scan','edu_heat','edu_exports']: st.session_state.pop(key,None)
                st.session_state.edu_plot_context=plot_context
            one=matched_diagram(gaze,diagram,data_origin=origin,participant=student)
            all_students=matched_diagram(gaze,diagram,data_origin=origin)
            a,b=st.columns(2)
            if a.button('Generate student scanpath',key='edu_generate_scan',type='primary'):
                st.session_state.edu_scan=service.generate_scanpath(one,participant=student,record_index=trial,dpi=dpi)
            if b.button('Generate student heatmap',key='edu_generate_heat',type='primary'):
                st.session_state.edu_heat=service.generate_heatmap(one if scope=='Selected student' else all_students,
                    weighting=weighting,sigma=sigma,alpha=alpha,dpi=dpi)
            if 'edu_scan' in st.session_state:
                st.plotly_chart(pio.from_json(st.session_state.edu_scan['interactive_json']),width='stretch',key='edu_scan_chart')
                st.download_button('Save student scanpath PNG',st.session_state.edu_scan['png'],'student_scanpath.png','image/png',on_click='ignore',key='edu_download_scan')
            if 'edu_heat' in st.session_state:
                st.image(st.session_state.edu_heat['png'],width='stretch')
                st.download_button('Save student heatmap PNG',st.session_state.edu_heat['png'],'student_heatmap.png','image/png',on_click='ignore',key='edu_download_heat')
            result=analyze_gaze(one.fixations,image_size=diagram.image_size)
            st.dataframe(pd.DataFrame([result.summary]),hide_index=True,width='stretch')
            st.caption('Durations and endpoint distances describe viewing, not understanding or difficulty. Heatmap colors have a per-map relative peak; compare tables for absolute values.')
    with compare_tab:
        st.warning('Longer fixation is not automatically better learning or greater difficulty. Version differences and score associations are descriptive, not causal evidence.')
        if scores is None: st.info('No comprehension scores imported. Gaze-only comparisons are available; no scores are estimated.')
        if st.button('Compare participants and versions',key='edu_compare',type='primary'):
            st.session_state.edu_comparison=analyze_study(gaze,diagrams,annotations=annotations,scores=scores)
        tables=st.session_state.get('edu_comparison')
        if tables is not None:
            st.dataframe(tables['participant_comparison'],hide_index=True,width='stretch')
            st.dataframe(tables['version_summary'],hide_index=True,width='stretch')
            st.plotly_chart(px.bar(tables['participant_comparison'],x='participant_id',y='fixation_count',color='version',
                                   barmode='group',title=('SYNTHETIC DEMO · ' if demo_mode else '')+'Mean trial fixation counts by participant/version'),width='stretch',key='edu_counts_chart')
            st.markdown('##### Matched participant version comparisons')
            st.dataframe(tables['paired_version_comparison'],hide_index=True,width='stretch')
            st.markdown('##### Region-level attention')
            st.dataframe(tables['aoi_participant_comparison'],hide_index=True,width='stretch')
            if scores is not None:
                joined=tables['comprehension_join']
                st.dataframe(joined,hide_index=True,width='stretch')
                paired_measurements=joined.dropna(subset=['mean_fixation_duration_ms','score_percent','assessment_id'])
                if len(paired_measurements):
                    st.plotly_chart(px.scatter(paired_measurements,x='mean_fixation_duration_ms',y='score_percent',color='version',
                        hover_data=['participant_id','trial_id','assessment_id'],facet_col='assessment_id',
                        title=('SYNTHETIC DEMO · ' if demo_mode else '')+'Fixation duration and assessment score'),width='stretch',key='edu_scores_chart')
                else:
                    st.info('No matched duration/score measurements are available; missing values are not filled.')
                st.caption('Scores must match the exact student, trial, diagram/version and assessment. Synthetic demo scores are artificial and cannot support a learning claim.')
                st.dataframe(tables['gaze_score_associations'],hide_index=True,width='stretch')
                st.dataframe(tables['paired_comprehension'],hide_index=True,width='stretch')
    with export_tab:
        st.caption('Exports preserve study provenance, diagram checksums, annotations, alignment, missing values and measured/synthetic labels. Save real student records only to approved local storage.')
        include=st.checkbox("Include each student's PNGs (larger bundle)",False,key='edu_export_individual')
        report_dpi=st.selectbox('Study report PNG DPI',[150,300],key='edu_report_dpi')
        if (include,report_dpi) != st.session_state.get('edu_include_context'):
            st.session_state.pop('edu_exports',None)
            st.session_state.edu_include_context=(include,report_dpi)
        if st.button('Prepare educational study report',key='edu_export',type='primary'):
            with st.spinner('Generating study tables and annotated visualizations…'):
                files,report=study_exports(gaze,diagrams,study_id=study_id,data_origin=origin,annotations=annotations,scores=scores,dpi=report_dpi,
                                          include_individual_plots=include)
                files['imported_student_gaze.csv']=gaze_content
                if score_content: files['imported_comprehension.csv']=score_content
                for key,name in [('edu_scan','selected_student_scanpath.png'),('edu_heat','selected_student_heatmap.png')]:
                    if key in st.session_state: files[name]=st.session_state[key]['png']
                st.session_state.edu_exports={'files':files,'report':report}
        artifact=st.session_state.get('edu_exports')
        if artifact:
            files=artifact['files']
            st.success(f'{len(files)} study files ready. Provenance: {origin}.')
            st.download_button('Download educational study JSON',files['study_report.json'],'study_report.json','application/json',on_click='ignore',key='edu_download_json')
            st.download_button('Download aligned student CSV',files['aligned_student_fixations.csv'],'aligned_student_fixations.csv','text/csv',on_click='ignore',key='edu_download_csv')
            st.download_button('Download complete educational study',study_zip(files),'educational_study.zip','application/zip',on_click='ignore',key='edu_download_zip')
