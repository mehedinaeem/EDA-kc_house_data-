#!/usr/bin/env python3
"""Analyze the labeled artificial educational study on disk; no real students."""
import argparse
import json
from pathlib import Path
from edugaze.education import load_diagram,load_student_gaze,load_comprehension,load_annotations
from edugaze.education.reports import study_exports,study_zip


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',type=Path,default=Path('data/educational/synthetic/cnn_demo'))
    parser.add_argument('--out',type=Path,default=Path('outputs/educational_synthetic_analysis'))
    parser.add_argument('--dpi',type=int,default=300)
    args=parser.parse_args()
    manifest=json.loads((args.demo/'study_manifest.json').read_text())
    if manifest['data_origin']!='synthetic_demo':raise ValueError('This demonstration command accepts only explicitly synthetic studies')
    diagrams={};annotations={}
    for item in manifest['diagrams']:
        if Path(item['file']).name!=item['file']:raise ValueError('Unsafe demo diagram path')
        asset=load_diagram((args.demo/item['file']).read_bytes(),diagram_id=item['diagram_id'],version=item['version'])
        if asset.sha256!=item['diagram_sha256']:raise ValueError('Demo stimulus differs from its manifest')
        key=(asset.diagram_id,asset.version);diagrams[key]=asset
        annotations[key]=load_annotations((args.demo/f'{asset.version}_annotations.json').read_bytes(),'.json',asset,
            study_id=manifest['study_id'],data_origin='synthetic_demo')
    gaze=load_student_gaze((args.demo/'synthetic_gaze.csv').read_bytes(),diagrams=diagrams,
        study_id=manifest['study_id'],data_origin='synthetic_demo')
    scores=load_comprehension((args.demo/'synthetic_scores.csv').read_bytes(),gaze=gaze,diagrams=diagrams,
        study_id=manifest['study_id'],data_origin='synthetic_demo')
    if args.out.exists():raise FileExistsError('Choose a new output directory to preserve previous results')
    files,report=study_exports(gaze,diagrams,study_id=manifest['study_id'],data_origin='synthetic_demo',
        annotations=annotations,scores=scores,dpi=args.dpi,include_individual_plots=True)
    args.out.mkdir(parents=True)
    for name,content in files.items():
        path=args.out/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
    (args.out/'SYNTHETIC_study_bundle.zip').write_bytes(study_zip(files))
    print(json.dumps({'data_origin':'synthetic_demo','real_students':0,'artificial_participants':4,
        'artificial_fixations':len(gaze),'artificial_assessments':len(scores),'versions':list(gaze.version.unique()),
        'files':len(files),'output_directory':str(args.out),'notice':report['notice']},indent=2))


if __name__=='__main__':main()
