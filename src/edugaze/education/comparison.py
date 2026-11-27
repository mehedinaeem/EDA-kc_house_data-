"""Participant-aware descriptive comparisons, not learning-effect inference."""
import numpy as np
import pandas as pd

from edugaze.analysis import analyze_gaze, analyze_aois
from .study import KEYS

METRICS=['fixation_count','mean_fixation_duration_ms','total_fixation_duration_ms','total_scanpath_length_px']
PERSON=['study_id','diagram_id','data_origin','participant_id']


def _aggregate(df, keys, metrics):
    columns=keys+['trial_count']+[c for m in metrics for c in [m,m+'_available_trials']]
    rows=[]
    for identity,group in df.groupby(keys,sort=False,dropna=False):
        identity=(identity,) if not isinstance(identity,tuple) else identity
        row=dict(zip(keys,identity),trial_count=len(group))
        for metric in metrics:
            valid=pd.to_numeric(group[metric],errors='coerce').dropna()
            row[metric]=float(valid.mean()) if len(valid) else None
            row[metric+'_available_trials']=len(valid)
        rows.append(row)
    return pd.DataFrame(rows,columns=columns)


def _paired(df, keys, metrics):
    original=df[df.version.eq('original')];redesigned=df[df.version.eq('redesigned')]
    paired=original.merge(redesigned,on=keys,how='inner',suffixes=('_original','_redesigned'),validate='one_to_one')
    for metric in metrics:
        paired[metric+'_delta_redesigned_minus_original']=pd.to_numeric(paired[metric+'_redesigned'],errors='coerce')-pd.to_numeric(paired[metric+'_original'],errors='coerce')
    return paired


def analyze_study(gaze, diagrams, *, annotations=None, scores=None):
    if gaze.empty: raise ValueError('No educational fixation records')
    if gaze.study_id.nunique()!=1 or gaze.data_origin.nunique()!=1 or gaze.data_origin.iloc[0] not in {'recorded_student','synthetic_demo'}:
        raise ValueError('Analyze one educational study and one explicit provenance at a time')
    annotations=annotations or {}
    trials=[];regions=[]
    for identity,frame in gaze.groupby(KEYS,sort=False):
        diagram=diagrams[(identity[1],identity[2])]
        stats=analyze_gaze(frame,image_size=diagram.image_size)
        base=dict(zip(KEYS,identity),data_origin=str(frame.data_origin.iloc[0]),diagram_sha256=diagram.sha256)
        trials.append(dict(base,**stats.summary))
        aois=annotations.get((diagram.diagram_id,diagram.version),[])
        if aois:
            analysis=analyze_aois(frame,aois,image_size=diagram.image_size)
            for region in analysis.summary.to_dict('records'):
                regions.append(dict(base,**region))
    trial_table=pd.DataFrame(trials)
    people=_aggregate(trial_table,PERSON+['version'],METRICS)
    versions=_aggregate(people,['study_id','diagram_id','data_origin','version'],METRICS)
    versions=versions.rename(columns={'trial_count':'participant_count',**{m+'_available_trials':m+'_available_participants' for m in METRICS}})
    paired=_paired(people,PERSON,METRICS)
    if len(paired):
        paired['pixel_path_comparable']=[diagrams[(d,'original')].image_size==diagrams[(d,'redesigned')].image_size for d in paired.diagram_id]
        paired.loc[~paired.pixel_path_comparable,'total_scanpath_length_px_delta_redesigned_minus_original']=np.nan
    region_table=pd.DataFrame(regions)
    region_people=_aggregate(region_table,PERSON+['version','aoi_id'],['fixation_count','percentage_of_fixations','total_fixation_duration_ms']) if len(region_table) else pd.DataFrame()
    if scores is not None and len(scores):
        join_keys=KEYS+['data_origin','diagram_sha256']
        joined=trial_table.merge(scores,on=join_keys,how='left',validate='one_to_one')
        scored=joined[joined.assessment_id.notna()].copy()
        score_people=_aggregate(scored,PERSON+['version','assessment_id'],METRICS+['score_percent'])
        score_pairs=_paired(score_people,PERSON+['assessment_id'],['score_percent'])
        associations=[]
        for identity,group in score_people.groupby(['study_id','diagram_id','data_origin','version','assessment_id'],sort=False):
            for metric in METRICS:
                valid=group[[metric,'score_percent']].dropna()
                available=len(valid)>=3 and valid[metric].nunique()>1 and valid.score_percent.nunique()>1
                associations.append(dict(zip(['study_id','diagram_id','data_origin','version','assessment_id'],identity),
                                         metric=metric,independent_participants=len(valid),
                                         pearson_r=float(np.corrcoef(valid[metric].astype(float),valid.score_percent.astype(float))[0,1]) if available else None,
                                         status='descriptive_association_only' if available else 'insufficient_or_constant_data'))
        association_table=pd.DataFrame(associations)
    else:
        joined=trial_table.copy();score_pairs=pd.DataFrame();association_table=pd.DataFrame()
    return {'trial_statistics':trial_table,'participant_comparison':people,'version_summary':versions,
            'paired_version_comparison':paired,'aoi_trial_statistics':region_table,
            'aoi_participant_comparison':region_people,'comprehension_join':joined,
            'gaze_score_associations':association_table,'paired_comprehension':score_pairs}
