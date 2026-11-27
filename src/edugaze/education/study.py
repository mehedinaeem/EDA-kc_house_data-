"""Educational study records. No COCO import or natural-photo gaze substitution."""
from dataclasses import dataclass
import hashlib
import io
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from edugaze.datasets import MatchedImage
from edugaze.datasets.alignment import ContentRectangle, align_coordinates

ORIGINS={'recorded_student','synthetic_demo'}
KEYS=['study_id','diagram_id','version','participant_id','trial_id']
REGISTRATION=['coordinate_space','canvas_width','canvas_height','content_x','content_y','content_width','content_height']
GAZE_COLUMNS=KEYS+['data_origin','diagram_sha256','fixation_index','x','y']+REGISTRATION+['duration_ms','fixation_onset_ms','trial_start_ms']
SCORE_COLUMNS=KEYS+['data_origin','diagram_sha256','assessment_id','score','max_score']


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',value) or '..' in value:
        raise ValueError('Identifiers must be 1–64 safe pseudonymous characters (letters, digits, _, -, .)')
    return value


@dataclass
class Diagram:
    diagram_id: str
    version: str
    sha256: str
    pixels_bgr: np.ndarray
    content: bytes
    suffix: str

    @property
    def image_size(self):
        return self.pixels_bgr.shape[1],self.pixels_bgr.shape[0]

    @property
    def image_name(self):
        return f'{self.diagram_id}__{self.version}{self.suffix}'


def load_diagram(content, *, diagram_id, version):
    identifier(diagram_id)
    if version not in {'original','redesigned'}:
        raise ValueError('Diagram version must be original or redesigned')
    if len(content)>20*1024*1024:
        raise ValueError('Diagram exceeds 20 MB')
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in {'PNG','JPEG'}:
                raise ValueError('Use a PNG or JPEG educational diagram')
            if image.width*image.height>20_000_000:
                raise ValueError('Diagram exceeds 20 million pixels')
            if image.getexif().get(274,1)!=1:
                raise ValueError('Normalize EXIF orientation before presenting the stimulus; no silent rotation is allowed')
            suffix='.png' if image.format=='PNG' else '.jpg'
            rgba=image.convert('RGBA')
            background=Image.new('RGBA',rgba.size,'white')
            rgb=np.asarray(Image.alpha_composite(background,rgba).convert('RGB'))
    except (OSError,Image.DecompressionBombError) as exc:
        raise ValueError('Cannot decode uploaded diagram') from exc
    return Diagram(diagram_id,version,hashlib.sha256(content).hexdigest(),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),content,suffix)


def _csv(content, required):
    try:
        df=pd.read_csv(io.BytesIO(content),dtype=str,keep_default_na=False)
    except (pd.errors.ParserError,pd.errors.EmptyDataError,UnicodeDecodeError) as exc:
        raise ValueError('CSV must contain a UTF-8 header and records') from exc
    if not set(required).issubset(df):
        raise ValueError(f'Missing educational study columns: {sorted(set(required)-set(df))}. COCO gaze is not student diagram data.')
    if df.empty:
        raise ValueError('Study CSV contains no records')
    return df


def _identity(df, diagrams, study_id, origin):
    if origin not in ORIGINS:
        raise ValueError('Declare recorded_student or synthetic_demo provenance explicitly')
    identifier(study_id)
    if not df.study_id.eq(study_id).all() or not df.data_origin.eq(origin).all():
        raise ValueError('Study identity/provenance mismatch; synthetic and measured student records cannot be mixed')
    for field in KEYS:
        for value in df[field].unique(): identifier(value)
    for (diagram_id,version),group in df.groupby(['diagram_id','version'],sort=False):
        asset=diagrams.get((diagram_id,version))
        if asset is None:
            raise ValueError(f'Upload the exact diagram for {diagram_id}/{version} before importing these records')
        if not group.diagram_sha256.eq(asset.sha256).all():
            raise ValueError(f'Diagram checksum mismatch for {diagram_id}/{version}; use the exact presented file')


def load_student_gaze(content, *, diagrams, study_id, data_origin):
    """Read fixation events, not raw tracker samples. Preserve unknown measurements."""
    required=[c for c in GAZE_COLUMNS if c not in {'duration_ms','fixation_onset_ms','trial_start_ms'}]
    df=_csv(content,required);_identity(df,diagrams,study_id,data_origin)
    for field in ['fixation_index','x','y','duration_ms','fixation_onset_ms','trial_start_ms']:
        df[field]=pd.to_numeric(df[field],errors='coerce') if field in df else np.nan
    indices=df.fixation_index
    if not np.isfinite(indices).all() or (indices<0).any() or (indices!=np.floor(indices)).any():
        raise ValueError('fixation_index must be a nonnegative integer from the recorded sequence')
    df['fixation_index']=indices.astype(int)
    if df.duplicated(KEYS+['fixation_index']).any():
        raise ValueError('Duplicate fixation within an educational trial')
    frames=[]
    for record_index,(_,trial) in enumerate(df.groupby(KEYS,sort=False)):
        trial=trial.copy()
        if any(trial[c].nunique(dropna=False)!=1 for c in REGISTRATION):
            raise ValueError('Coordinate registration must be constant within each trial')
        row=trial.iloc[0];asset=diagrams[(row.diagram_id,row.version)];w,h=asset.image_size
        dims=[]
        for field in ['canvas_width','canvas_height']:
            try: number=float(row[field])
            except (ValueError,TypeError) as exc: raise ValueError('Canvas dimensions must be observed positive integers') from exc
            if not np.isfinite(number) or number<=0 or number!=int(number):
                raise ValueError('Canvas dimensions must be observed positive integers')
            dims.append(int(number))
        try: rect=ContentRectangle(*(float(row[c]) for c in ['content_x','content_y','content_width','content_height']))
        except (ValueError,TypeError) as exc: raise ValueError('Supply the actual rendered diagram rectangle') from exc
        if row.coordinate_space=='image_pixels':
            if tuple(dims)!=(w,h) or (rect.left,rect.top,rect.width,rect.height)!=(0,0,w,h):
                raise ValueError('image_pixels requires the exact image dimensions and full-image rectangle')
        elif row.coordinate_space!='display_pixels':
            raise ValueError('coordinate_space must be image_pixels or display_pixels')
        xi,yi,valid,inside=align_coordinates(trial.x,trial.y,image_size=(w,h),canvas_size=tuple(dims),rectangle=rect)
        trial['image_name']=asset.image_name;trial['image_width']=w;trial['image_height']=h
        trial['record_index']=record_index  # Adapter key; original trial_id is retained.
        trial['x_image']=xi;trial['y_image']=yi;trial['valid_display']=valid;trial['inside_image']=inside
        trial['x_normalized']=xi/w;trial['y_normalized']=yi/h
        trial['valid_duration']=np.isfinite(trial.duration_ms)&trial.duration_ms.gt(0)
        trial['valid_for_image']=trial.inside_image&trial.valid_duration
        frames.append(trial)
    result=pd.concat(frames).sort_index()
    result.attrs.update(source_sha256=hashlib.sha256(content).hexdigest(),data_origin=data_origin)
    return result


def load_comprehension(content, *, gaze, diagrams, study_id, data_origin):
    if gaze.empty or not gaze.data_origin.eq(data_origin).all() or not gaze.study_id.eq(study_id).all():
        raise ValueError('Assessment provenance must match the student gaze study')
    df=_csv(content,SCORE_COLUMNS);_identity(df,diagrams,study_id,data_origin)
    if df.duplicated(KEYS).any():
        raise ValueError('One assessment result per exact trial is required')
    for value in df.assessment_id.unique(): identifier(value)
    for column in ['score','max_score']: df[column]=pd.to_numeric(df[column],errors='coerce')
    if (not np.isfinite(df[['score','max_score']]).all().all() or df.max_score.le(0).any()
            or df.score.lt(0).any() or df.score.gt(df.max_score).any()):
        raise ValueError('Scores must be finite, with 0 <= score <= positive max_score')
    if df.groupby(['study_id','diagram_id','assessment_id']).max_score.nunique().gt(1).any():
        raise ValueError('The same assessment_id must use one scoring scale')
    known=set(map(tuple,gaze[KEYS].drop_duplicates().to_numpy()))
    if any(tuple(row) not in known for row in df[KEYS].to_numpy()):
        raise ValueError('Comprehension result has no exact matching student gaze trial')
    df['score_percent']=100*df.score/df.max_score
    df.attrs['source_sha256']=hashlib.sha256(content).hexdigest()
    return df


def matched_diagram(gaze, diagram, *, data_origin, participant=None):
    selected=gaze[gaze.diagram_id.eq(diagram.diagram_id)&gaze.version.eq(diagram.version)].copy()
    if participant is not None: selected=selected[selected.participant_id.eq(str(participant))].copy()
    if selected.empty: raise ValueError('No student fixation records match this diagram/participant')
    if not selected.data_origin.eq(data_origin).all() or not selected.diagram_sha256.eq(diagram.sha256).all():
        raise ValueError('Student provenance or diagram identity mismatch')
    w,h=diagram.image_size
    return MatchedImage(Path(diagram.image_name),diagram.pixels_bgr,selected,ContentRectangle(0,0,w,h),
                        'synthetic_demo' if data_origin=='synthetic_demo' else 'recorded_student_gaze')
