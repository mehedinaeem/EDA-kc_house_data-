"""Analyze a REAL exported session only; never manufacture participant examples."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edugaze.education.study import load_diagram
from edugaze.collection.importer import load_raw_session,sample_density

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('session',type=Path);p.add_argument('diagram',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    payload=a.session.read_bytes();identity=json.loads(payload)['diagram']
    asset=load_diagram(a.diagram.read_bytes(),diagram_id=identity['diagram_id'],version=identity['version'])
    rows=load_raw_session(payload,asset);density=sample_density(rows,asset.image_size)
    a.out.mkdir(parents=True,exist_ok=False)
    rows.to_csv(a.out/'aligned_raw_samples.csv',index=False)
    (a.out/'sampling_quality.json').write_text(json.dumps(rows.attrs['quality'],indent=2,allow_nan=False))
    fig,ax=plt.subplots(figsize=(12,8));ax.imshow(asset.pixels_bgr[:,:,::-1]);relative=density/density.max();ax.imshow(relative,cmap='inferno',alpha=.7*relative);ax.set_title('EXPERIMENTAL webcam estimates · sample occupancy (not fixations)');ax.axis('off');fig.savefig(a.out/'raw_sample_occupancy.png',dpi=300);plt.close(fig)
    print(json.dumps(rows.attrs['quality'],indent=2))
if __name__=='__main__':main()
