"""Annotation-canvas interactions in diagram pixels, not student gaze samples."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from edugaze.analysis import AOI, validate_aois
from edugaze.datasets import MatchedImage
from edugaze.datasets.alignment import ContentRectangle
from edugaze.dashboard.service import _on_photo


def annotation_canvas(diagram, *, data_origin, aois):
    w,h=diagram.image_size
    matched=MatchedImage(Path(diagram.image_name),diagram.pixels_bgr,pd.DataFrame(),ContentRectangle(0,0,w,h),
                         'synthetic_demo' if data_origin=='synthetic_demo' else 'recorded_student_gaze')
    # Invisible annotation anchors enable Plotly box selection even without gaze.
    # They are UI guides only and never enter a study record or analysis.
    xs,ys=np.meshgrid(np.linspace(0,w,41),np.linspace(0,h,31))
    figure=go.Figure(go.Scatter(x=xs.ravel().tolist(),y=ys.ravel().tolist(),mode='markers',
        marker={'opacity':0},selected={'marker':{'opacity':0}},unselected={'marker':{'opacity':0}},
        hoverinfo='skip',showlegend=False,name='Annotation guides (not gaze)'))
    _on_photo(figure,matched,'Select a rectangle to define an important diagram region')
    for a in aois:
        figure.add_shape(type='rect',x0=a.x,y0=a.y,x1=a.x+a.width,y1=a.y+a.height,
                         line={'color':'#147d83','width':2},fillcolor='rgba(20,125,131,.07)')
        figure.add_annotation(x=a.x,y=a.y,text=a.aoi_id,showarrow=False,xanchor='left',yanchor='bottom',
                              bgcolor='white',font={'color':'#147d83'})
    figure.update_layout(dragmode='select',selectdirection='any')
    return figure


def selected_rectangle(box, *, aoi_id, name, diagram, existing=()):
    if not isinstance(box,dict) or 'x' not in box or 'y' not in box or len(box['x'])!=2 or len(box['y'])!=2:
        raise ValueError('Draw a box on the annotation canvas first')
    x0,x1=sorted(float(v) for v in box['x']);y0,y1=sorted(float(v) for v in box['y'])
    aoi=AOI(aoi_id,name,x0,y0,x1-x0,y1-y0)
    validate_aois(list(existing)+[aoi],image_size=diagram.image_size)
    return aoi
