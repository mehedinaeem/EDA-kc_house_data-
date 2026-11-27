"""Educational diagram studies, isolated from natural-photograph datasets."""
from .study import Diagram, GAZE_COLUMNS, SCORE_COLUMNS, load_diagram, load_student_gaze, load_comprehension, matched_diagram
from .annotations import annotation_files, load_annotations
from .comparison import analyze_study

__all__=['Diagram','GAZE_COLUMNS','SCORE_COLUMNS','load_diagram','load_student_gaze',
         'load_comprehension','matched_diagram','annotation_files','load_annotations','analyze_study']
