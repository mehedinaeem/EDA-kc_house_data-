"""Educational research exports with explicit measured/synthetic provenance."""
import io
import json
from pathlib import PurePosixPath
import zipfile
import pandas as pd

from edugaze.analysis.reports import _json_safe, _table_records
from edugaze.dashboard.service import analyze_and_export, generate_scanpath, generate_heatmap
from .annotations import annotation_files
from .comparison import analyze_study
from .study import KEYS, matched_diagram


def study_exports(gaze, diagrams, *, study_id, data_origin, annotations=None, scores=None, dpi=300, include_individual_plots=True):
    if gaze.empty or not gaze.study_id.eq(study_id).all() or not gaze.data_origin.eq(data_origin).all():
        raise ValueError('Export identity/provenance must match the educational records')
    annotations=annotations or {}
    tables=analyze_study(gaze,diagrams,annotations=annotations,scores=scores)
    report={'study_id':study_id,'data_origin':data_origin,'png_dpi':dpi,
            'notice':'SYNTHETIC DEMO - NO MEASURED STUDENTS OR LEARNING EVIDENCE' if data_origin=='synthetic_demo' else 'Recorded student fixation data and optional measured comprehension scores',
            'interpretation':'Descriptive comparisons/associations only. Longer fixation does not establish understanding or difficulty. No causal learning effect is inferred.',
            'comprehension_available':scores is not None and len(scores)>0,
            'gaze_source_sha256':gaze.attrs.get('source_sha256'),
            'comprehension_source_sha256':scores.attrs.get('source_sha256') if scores is not None else None,
            'tables':{name:_table_records(table) for name,table in tables.items()},
            'diagrams':[{'diagram_id':a.diagram_id,'version':a.version,'sha256':a.sha256,'image_size':list(a.image_size)} for a in diagrams.values()],
            'omitted_visualizations':[]}
    files={}
    for name,table in tables.items():
        if not len(table.columns):
            files[name+'.csv']=b'study_id,data_origin\n'
        else:
            copy=table.copy()
            if 'data_origin' not in copy: copy['data_origin']=data_origin
            files[name+'.csv']=copy.to_csv(index=False,na_rep='').encode()
    files['aligned_student_fixations.csv']=gaze.to_csv(index=False,na_rep='').encode()
    for key,diagram in diagrams.items():
        selected=gaze[gaze.diagram_id.eq(key[0])&gaze.version.eq(key[1])]
        if selected.empty: continue
        matched=matched_diagram(gaze,diagram,data_origin=data_origin)
        prefix=f'{diagram.diagram_id}/{diagram.version}/'
        files[prefix+diagram.image_name]=diagram.content
        aois=annotations.get(key,[])
        if aois:
            provenance={'study_id':study_id,'data_origin':data_origin,'diagram_sha256':diagram.sha256,
                        'coordinate_mapping':'Per-trial explicit registration in aligned_student_fixations.csv'}
            result=analyze_and_export(matched,aois,dpi=dpi,provenance=provenance)
            for name,content in result['files'].items():
                if name.endswith('.csv'):
                    frame=pd.read_csv(io.BytesIO(content),dtype=str,keep_default_na=False)
                    frame['data_origin']=data_origin;frame['study_id']=study_id
                    frame['diagram_id']=diagram.diagram_id;frame['version']=diagram.version
                    content=frame.to_csv(index=False,na_rep='').encode()
                files[prefix+name]=content
            for name,content in annotation_files(diagram,aois,study_id=study_id,data_origin=data_origin).items(): files[prefix+name]=content
        for weighting in ['duration','count']:
            try:
                files[prefix+f'heatmap_all_{weighting}.png']=generate_heatmap(matched,weighting=weighting,dpi=dpi)['png']
            except ValueError as exc:
                report['omitted_visualizations'].append({'diagram':key,'plot':weighting,'reason':str(exc)})
        for participant in (selected.participant_id.unique() if include_individual_plots else []):
            one=matched_diagram(gaze,diagram,data_origin=data_origin,participant=participant)
            try: files[prefix+f'heatmap_{participant}.png']=generate_heatmap(one,dpi=dpi)['png']
            except ValueError as exc: report['omitted_visualizations'].append({'participant':participant,'plot':'heatmap','reason':str(exc)})
            for record in one.fixations.record_index.unique():
                try: files[prefix+f'scanpath_{participant}_{record}.png']=generate_scanpath(one,participant=participant,record_index=int(record),dpi=dpi)['png']
                except ValueError as exc: report['omitted_visualizations'].append({'participant':participant,'plot':'scanpath','reason':str(exc)})
    files['study_report.json']=json.dumps(_json_safe(report),indent=2,allow_nan=False).encode()
    return files,report


def study_zip(files):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,content in files.items():
            path=PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts: raise ValueError('Unsafe study archive path')
            archive.writestr(name,content)
    return stream.getvalue()
