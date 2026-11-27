"""Checksum-bound educational annotations; geometry validation uses Phase 4."""
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import pandas as pd
from edugaze.analysis import load_aois, validate_aois
from .study import identifier, ORIGINS


def annotation_files(diagram, aois, *, study_id, data_origin):
    identifier(study_id)
    if data_origin not in ORIGINS: raise ValueError('Declare educational data provenance')
    validate_aois(aois,image_size=diagram.image_size)
    metadata={'schema_version':1,'study_id':study_id,'diagram_id':diagram.diagram_id,'version':diagram.version,
              'diagram_sha256':diagram.sha256,'data_origin':data_origin,
              'image_width':diagram.image_size[0],'image_height':diagram.image_size[1]}
    payload=dict(metadata,aois=[asdict(a) for a in aois])
    csv=pd.DataFrame([dict(metadata,**asdict(a)) for a in aois]).to_csv(index=False).encode()
    return {'annotations.json':json.dumps(payload,indent=2,allow_nan=False).encode(),'annotations.csv':csv}


def load_annotations(content, suffix, diagram, *, study_id, data_origin):
    if len(content)>2*1024*1024:raise ValueError('Annotation file exceeds 2 MB')
    expected={'study_id':study_id,'diagram_id':diagram.diagram_id,'version':diagram.version,
              'diagram_sha256':diagram.sha256,'data_origin':data_origin,
              'image_width':str(diagram.image_size[0]),'image_height':str(diagram.image_size[1])}
    if suffix=='.json':
        value=json.loads(content)
        if not isinstance(value,dict) or value.get('schema_version')!=1:
            raise ValueError('Use a saved educational annotation document, not unbound COCO AOIs')
        for key,required in expected.items():
            if str(value.get(key))!=str(required): raise ValueError(f'Annotation identity mismatch: {key}')
        raw=json.dumps(value.get('aois')).encode()
    elif suffix=='.csv':
        frame=pd.read_csv(io.BytesIO(content),dtype=str,keep_default_na=False)
        for key,required in expected.items():
            if key not in frame or not frame[key].eq(str(required)).all(): raise ValueError(f'Annotation identity mismatch: {key}')
        raw=frame[['aoi_id','name','x','y','width','height']].to_csv(index=False).encode()
    else: raise ValueError('Annotations must be CSV or JSON')
    with tempfile.TemporaryDirectory(prefix='edugaze-education-aois-') as folder:
        path=Path(folder)/('aois.json' if suffix=='.json' else 'aois.csv')
        path.write_bytes(raw)
        return load_aois(path,image_size=diagram.image_size)
