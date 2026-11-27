"""Create repository-native explanatory diagrams and measured-results charts.

No illustrative measurements are presented as participant observations. This
script never copies raw COCO photographs or real student records into docs.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
INK='#172b45';TEAL='#087c83';BLUE='#3159a7';AMBER='#a66a13';GRAY='#65758a'

def save(fig,path):
    fig.savefig(path,dpi=180,facecolor='white',bbox_inches='tight',metadata={'Description':'EduGaze research documentation figure; see README caption for evidence type'})
    fig.savefig(path.with_suffix('.svg'),facecolor='white',bbox_inches='tight');plt.close(fig)

def workflow(out):
    fig,ax=plt.subplots(figsize=(14,6));ax.set(xlim=(-.2,14.2),ylim=(0,6));ax.axis('off')
    ax.text(0,5.8,'From diagram viewing to research evidence',fontsize=22,weight='bold',color=INK)
    ax.text(0,5.27,'Research question: which regions are viewed, in what order, and how do measured patterns relate to actual scores?',fontsize=11,color=GRAY)
    cards=[('1  Define the study','Original and redesigned stimuli\nImportant regions (AOIs)\nA counterbalanced task plan'),
           ('2  Collect observations','Consented student fixation events\nMeasured image registration\nIndependent comprehension tests'),
           ('3  Analyze attention','Scanpaths and density maps\nAOI counts and transitions\nMissing-value and timing checks'),
           ('4  Compare and report','Matched participant comparisons\nObserved score associations\nCSV, JSON and PNG reports')]
    for i,(title,body) in enumerate(cards):
        x=i*3.55
        ax.add_patch(FancyBboxPatch((x,2.6),3.2,1.95,boxstyle='round,pad=0.12',facecolor='#eef7f7',edgecolor=TEAL,linewidth=1.2))
        ax.text(x+.13,4.12,title,fontsize=12,color=TEAL,weight='bold')
        ax.text(x+.13,3.67,body,fontsize=10,color=INK,va='top',linespacing=1.7)
        if i<3:ax.add_patch(FancyArrowPatch((x+3.3,3.55),(x+3.51,3.55),arrowstyle='-|>',mutation_scale=18,color=GRAY))
    for y,color,title,text in [(1.55,BLUE,'Real COCO-FreeView data','Natural photographs validate the analysis tools and supply the ML baseline; they do not supply student diagram gaze.'),
                                (.65,AMBER,'Experimental webcam route','Browser model estimates stay raw until accuracy, sampling quality and a fixation detector are independently validated.')]:
        ax.add_patch(FancyBboxPatch((0,y-.17),13.9,.68,boxstyle='round,pad=0.07',facecolor='#f4f6fa',edgecolor='#dce4ec'))
        ax.text(.15,y+.17,title,fontsize=11,color=color,weight='bold');ax.text(.15,y-.04,text,fontsize=9.5,color=INK)
    ax.text(0,-.02,'A synthetic demo explains the software. It is not evidence of learning improvement.',fontsize=10,color=GRAY)
    save(fig,out/'research_workflow.png')

def alignment(out):
    fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.35,1]})
    ax=axes[0];ax.set(xlim=(0,1000),ylim=(700,0),aspect='equal');ax.set_title('Observed display canvas: 1000 × 700 CSS px',color=INK,fontsize=12)
    ax.add_patch(Rectangle((100,100),800,480,facecolor='#e9f5f4',edgecolor=TEAL,linewidth=2))
    ax.text(120,140,'Rendered diagram content\nleft=100, top=100, width=800, height=480',fontsize=10,color=INK,va='top')
    ax.scatter([500],[340],s=100,color=BLUE,zorder=3);ax.annotate('Illustrative coordinate (500, 340)',(500,340),xytext=(175,445),arrowprops={'arrowstyle':'->','color':GRAY},fontsize=10,color=INK)
    ax.set_xlabel('x: right');ax.set_ylabel('y: down');ax.spines[['right','top']].set_visible(False)
    ax=axes[1];ax.set(xlim=(0,1200),ylim=(720,0),aspect='equal');ax.set_title('Natural diagram image: 1200 × 720 px',color=INK,fontsize=12)
    ax.add_patch(Rectangle((0,0),1200,720,facecolor='#e9f5f4',edgecolor=TEAL,linewidth=2));ax.scatter([600],[360],s=100,color=BLUE)
    ax.text(80,155,'x_image = (x_display − left) × 1200 / 800\ny_image = (y_display − top) × 720 / 480',fontsize=10,color=INK,linespacing=1.8)
    ax.text(80,600,'Mapped coordinate: (600, 360)',fontsize=12,color=BLUE,weight='bold');ax.set_xlabel('x: right');ax.set_ylabel('y: down')
    fig.suptitle('Coordinate alignment requires the measured content rectangle',fontsize=17,color=INK,weight='bold')
    fig.text(.5,.025,'Schematic example only, not participant data. Outside points are flagged; padding is never guessed or clipped.',ha='center',fontsize=10,color=GRAY)
    fig.subplots_adjust(top=.8,bottom=.18,wspace=.3);save(fig,out/'coordinate_alignment.png')

def metrics(out):
    measured=json.loads((ROOT/'docs/ml_pilot_results.json').read_text());result=measured['evaluation'];names=['cnn','train_prior','fixed_center','uniform'];labels=['CNN','Training prior','Fixed center','Uniform']
    colors=[TEAL,BLUE,AMBER,GRAY];fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,metric in zip(axes.flat,['CC','NSS','SIM','KL']):
        for i,key in enumerate(names):
            value=result['models'][key][metric]['mean']
            if value is None:ax.text(i,.03,'undefined',ha='center',va='bottom',fontsize=9,color=GRAY,rotation=30,transform=ax.get_xaxis_transform());continue
            ax.bar(i,value,color=colors[i],width=.65);ax.annotate(f'{value:.4f}',(i,value),xytext=(0,5),textcoords='offset points',ha='center',fontsize=10,color=INK)
        ax.set_xticks(range(4),labels,fontsize=9);ax.set_title(f'{metric} — '+('lower is better' if metric=='KL' else 'higher is better'),fontsize=12,color=INK,loc='left')
        ax.spines[['right','top']].set_visible(False);ax.set_ylim(0,ax.get_ylim()[1]*1.22);ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
    fig.suptitle('Measured natural-photo saliency pilot · 96 internal test images',fontsize=17,color=INK,weight='bold')
    fig.text(.5,.025,'One seed · 128 × 80 evaluation maps · not official benchmark scores · no educational learning claim',ha='center',fontsize=10,color=GRAY)
    fig.subplots_adjust(top=.88,bottom=.12,hspace=.5,wspace=.22);save(fig,out/'measured_saliency_metrics.png')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--captures',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'docs/images');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report=json.loads((args.captures/'capture_validation.json').read_text());assert report['passed']
    workflow(args.out);alignment(args.out);metrics(args.out)
    copy=list(report['screenshots'])+['SYNTHETIC_scanpath.png','SYNTHETIC_heatmap.png','model_prediction_SYNTHETIC_input.png']
    for name in copy:shutil.copyfile(args.captures/name,args.out/name)
    for version in ['original','redesigned']:
        shutil.copyfile(ROOT/f'data/educational/synthetic/cnn_demo/cnn_demo__{version}.png',args.out/f'SYNTHETIC_diagram_{version}.png')
    manifest={'captured_on':'2026-11-27','capture_report':report,'files':[]}
    for path in sorted(args.out.glob('*')):
        manifest['files'].append({'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(f'Generated {len(manifest["files"])} documentation assets')
if __name__=='__main__':main()
