"""A self-contained artificial CNN diagram study. No COCO records are used."""
from dataclasses import asdict
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from edugaze.analysis import AOI
from .annotations import annotation_files
from .study import GAZE_COLUMNS, SCORE_COLUMNS, load_diagram


STUDY_ID='synthetic_cnn_study'
DIAGRAM_ID='cnn_demo'


def _font(size):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)
    except OSError: return ImageFont.load_default()


def demo_study():
    rng=np.random.default_rng(2026)
    diagrams={};annotations={};gaze=[];scores=[]
    stages=[('input','Input image'),('convolution','Convolution'),('features','Feature maps'),('prediction','Prediction')]
    layouts={'original':[(110,210,270,120),(710,170,270,120),(280,460,270,120),(820,440,270,120)],
             'redesigned':[(40,290,245,140),(330,290,245,140),(620,290,245,140),(910,290,245,140)]}
    for version,boxes in layouts.items():
        image=Image.new('RGB',(1200,720),'#f6f8fb');draw=ImageDraw.Draw(image)
        draw.text((35,25),'SYNTHETIC DEMO - NO REAL STUDENT DATA',font=_font(29),fill='#ae2337')
        draw.text((35,82),f'Illustrative CNN architecture - {version} layout',font=_font(26),fill='#173f5f')
        draw.text((35,650),'Artificial gaze and scores test the software only; no learning effect is demonstrated.',font=_font(19),fill='#ae2337')
        for before,after in zip(boxes,boxes[1:]):
            x0,y0,w0,h0=before;x1,y1,w1,h1=after
            start=(x0+w0,y0+h0//2);end=(x1,y1+h1//2)
            draw.line([start,end],fill='#64748b',width=4)
            draw.ellipse((end[0]-5,end[1]-5,end[0]+5,end[1]+5),fill='#64748b')
        aois=[]
        for (identifier,name),box in zip(stages,boxes):
            x,y,w,h=box;draw.rounded_rectangle((x,y,x+w,y+h),radius=15,fill='#dceff1',outline='#147d83',width=3)
            label='Convolution\n+ ReLU' if identifier=='convolution' else name
            draw.multiline_text((x+18,y+30),label,font=_font(24),fill='#173f5f',spacing=5)
            aois.append(AOI(identifier,name,x,y,w,h))
        stream=io.BytesIO();image.save(stream,format='PNG')
        diagram=load_diagram(stream.getvalue(),diagram_id=DIAGRAM_ID,version=version)
        diagrams[(DIAGRAM_ID,version)]=diagram;annotations[(DIAGRAM_ID,version)]=aois
        for number in range(1,5):
            participant=f'demo_{number:02d}';trial='trial_01';onset=100.
            for index,stage in enumerate([0,1,2,3,0,2,1,3]):
                a=aois[stage];duration=float(rng.integers(90,361))
                gaze.append(dict(study_id=STUDY_ID,diagram_id=DIAGRAM_ID,version=version,
                    participant_id=participant,trial_id=trial,data_origin='synthetic_demo',diagram_sha256=diagram.sha256,
                    fixation_index=index,x=float(rng.uniform(a.x+20,a.x+a.width-20)),
                    y=float(rng.uniform(a.y+20,a.y+a.height-20)),coordinate_space='image_pixels',
                    canvas_width=1200,canvas_height=720,content_x=0,content_y=0,content_width=1200,content_height=720,
                    duration_ms=duration,fixation_onset_ms=onset,trial_start_ms=0))
                onset+=duration+float(rng.integers(25,81))
            scores.append(dict(study_id=STUDY_ID,diagram_id=DIAGRAM_ID,version=version,participant_id=participant,
                trial_id=trial,data_origin='synthetic_demo',diagram_sha256=diagram.sha256,
                assessment_id='synthetic_quiz',score=int(rng.integers(3,11)),max_score=10))
    return {'study_id':STUDY_ID,'data_origin':'synthetic_demo','diagrams':diagrams,'annotations':annotations,
            'gaze_csv':pd.DataFrame(gaze,columns=GAZE_COLUMNS).to_csv(index=False).encode(),
            'scores_csv':pd.DataFrame(scores,columns=SCORE_COLUMNS).to_csv(index=False).encode()}


def save_demo(destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    demo=demo_study()
    (destination/'synthetic_gaze.csv').write_bytes(demo['gaze_csv'])
    (destination/'synthetic_scores.csv').write_bytes(demo['scores_csv'])
    assets=[]
    for key,diagram in demo['diagrams'].items():
        (destination/diagram.image_name).write_bytes(diagram.content)
        for name,content in annotation_files(diagram,demo['annotations'][key],study_id=STUDY_ID,data_origin='synthetic_demo').items():
            (destination/f'{diagram.version}_{name}').write_bytes(content)
        assets.append({'diagram_id':diagram.diagram_id,'version':diagram.version,'diagram_sha256':diagram.sha256,
                       'image_size':list(diagram.image_size),'file':diagram.image_name})
    (destination/'study_manifest.json').write_text(json.dumps({'study_id':STUDY_ID,'data_origin':'synthetic_demo',
        'notice':'ALL gaze, scores and timings are artificial. No real students; no educational conclusion.',
        'diagrams':assets},indent=2)+'\n')
    (destination/'README.md').write_text('# SYNTHETIC EDUCATIONAL DEMO\n\nEvery fixation, duration, timestamp and score is artificial. These files test the software, not student learning. No COCO data or real participant data is included.\n')
    return demo
