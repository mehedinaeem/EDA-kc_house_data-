"""Validate exported raw estimates and align to the educational image plane.

No fixation detector is implemented. Sample occupancy is not fixation count or
 dwell time and must not enter fixation-statistics or AOI fixation APIs.
"""
import json
import numpy as np
import pandas as pd
import cv2
from edugaze.datasets.alignment import ContentRectangle, align_coordinates


def load_raw_session(content, diagram):
    data=json.loads(content)
    if data.get('data_kind')!='webcam_raw_estimates' or data.get('schema_version')!=1:
        raise ValueError('Expected a version-1 raw webcam session, not fixation events')
    if not isinstance(data.get('consent'),dict) or not data['consent'].get('accepted_utc'):
        raise ValueError('Consent evidence missing')
    identity=data.get('diagram') or {}
    if (identity.get('sha256')!=diagram.sha256 or identity.get('width')!=diagram.image_size[0]
            or identity.get('height')!=diagram.image_size[1]
            or identity.get('diagram_id')!=diagram.diagram_id or identity.get('version')!=diagram.version):
        raise ValueError('Diagram identity/dimensions mismatch')
    task=data.get('task') or {};start=task.get('start_ms');end=task.get('end_ms')
    if not isinstance(start,(int,float)) or not isinstance(end,(int,float)) or not np.isfinite([start,end]).all() or end<=start:
        raise ValueError('A completed task with monotonic timestamps is required')
    df=pd.DataFrame(data.get('samples',[]))
    required=['sample_index','t_ms','task_elapsed_ms','x_css','y_css','valid_prediction']
    if df.empty or not set(required).issubset(df): raise ValueError('No raw sample records')
    for c in required[:-1]: df[c]=pd.to_numeric(df[c],errors='coerce')
    t=df.t_ms.to_numpy();elapsed=df.task_elapsed_ms.to_numpy()
    if (not np.isfinite(t).all() or (np.diff(t)<=0).any() or (t<start).any() or (t>end).any()
            or not np.allclose(elapsed,t-start,atol=.01,rtol=0)
            or not np.array_equal(df.sample_index,np.arange(len(df)))):
        raise ValueError('Invalid raw sequence or timestamps')
    if not df.valid_prediction.map(lambda v:isinstance(v,bool)).all(): raise ValueError('Prediction validity must be boolean')
    r=identity['rectangle'];v=identity['viewport']
    x,y,valid,inside=align_coordinates(df.x_css,df.y_css,image_size=diagram.image_size,
        canvas_size=(v['width'],v['height']),rectangle=ContentRectangle(r['left'],r['top'],r['width'],r['height']))
    df['x_image']=x;df['y_image']=y;df['coordinate_valid']=valid&inside&df.valid_prediction
    df['participant_id']=data['participant_id'];df['session_id']=data['session_id'];df['data_kind']='webcam_raw_estimates'
    intervals=np.diff(t);duration=end-start
    quality={'sample_count':len(df),'usable_count':int(df.coordinate_valid.sum()),
        'callback_rate_hz':1000*(len(df)-1)/(t[-1]-t[0]) if len(df)>1 else None,
        'max_interval_ms':float(intervals.max()) if len(intervals) else None,
        'valid_coordinate_fraction':float(df.coordinate_valid.mean()),
        'first_sample_delay_ms':float(t[0]-start),'last_sample_gap_ms':float(end-t[-1]),
        'task_duration_ms':duration,'calibration_passed':bool(data.get('validation',{}).get('passed')),
        'fixation_detection':'not implemented; samples are never treated as fixations'}
    df.attrs.update(quality=quality,session=data)
    return df


def sample_density(records, image_size, *, sigma=32):
    """Count-weighted raw sample occupancy, NOT fixation or time density."""
    if not np.isfinite(sigma) or sigma<0 or sigma>max(image_size): raise ValueError('Invalid smoothing width')
    if not records.data_kind.eq('webcam_raw_estimates').all(): raise ValueError('Expected raw estimates')
    w,h=image_size;selected=records[records.coordinate_valid]
    if selected.empty: raise ValueError('No estimates align inside the diagram')
    bins=np.zeros((h,w),dtype=float)
    np.add.at(bins,(np.floor(selected.y_image).astype(int),np.floor(selected.x_image).astype(int)),1)
    if sigma:
        radius=int(np.ceil(4*sigma));bins=cv2.GaussianBlur(bins,(2*radius+1,2*radius+1),sigma,borderType=cv2.BORDER_CONSTANT)
    return bins
