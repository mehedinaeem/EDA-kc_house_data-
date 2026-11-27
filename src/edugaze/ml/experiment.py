"""Reproducible training and separately invoked held-out evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,csv,io,json,platform,random,time
from pathlib import Path
import cv2
import numpy as np
from .data import PreparedDataset,prepare,sha256,write_json
from .metrics import evaluate_maps,summarize,probability

def seed_runtime(seed,threads):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False

def resolve_device(requested):
    import torch
    if requested not in {'auto','cpu','cuda'}:raise ValueError('device must be auto, cpu or cuda')
    if requested=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    return 'cuda' if requested=='cuda' or requested=='auto' and torch.cuda.is_available() else 'cpu'

def load_checkpoint(path):
    import torch
    from .model import AttentionCNN
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(bundle,dict) or bundle.get('schema_version')!=1 or bundle.get('architecture')!='AttentionCNN-v1' or bundle.get('data_kind')!='model_predicted_saliency':raise ValueError('Unsupported EduGaze saliency checkpoint')
    model=AttentionCNN();model.load_state_dict(bundle['state_dict'],strict=True);model.eval()
    return model,bundle

def _score(model,loader,device):
    import torch
    values=[]
    model.eval()
    with torch.inference_mode():
        for rgb,target,counts,indices in loader:
            pred=model(rgb.to(device)).exp().cpu().numpy()
            for p,q,c in zip(pred,target.numpy(),counts.numpy()):values.append(evaluate_maps(p,q,c))
    return summarize(values)

def train(root,destination,config):
    import torch
    from .model import AttentionCNN
    from torch.utils.data import DataLoader
    if config['epochs']<1 or config['batch_size']<1:raise ValueError('Positive epochs and batch size required')
    root=Path(root);out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    seed_runtime(config['seed'],config['threads']);device=resolve_device(config['device'])
    training=PreparedDataset(root,'train');validation=PreparedDataset(root,'validation')
    if any(config[k]!=training.manifest['config'][k] for k in ['image_size','seed','sigma_source_pixels','limits']):
        raise ValueError('Training config must match prepared data seed/resolution/smoothing')
    generator=torch.Generator().manual_seed(config['seed'])
    loader=DataLoader(training,batch_size=config['batch_size'],shuffle=True,generator=generator,num_workers=0)
    valid_loader=DataLoader(validation,batch_size=config['batch_size'],shuffle=False,num_workers=0)
    model=AttentionCNN().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    prior=np.zeros(tuple(reversed(config['image_size'])),np.float64)
    for i in range(len(training)):prior+=training[i][1].numpy()
    prior=probability(prior);np.save(out/'train_prior.npy',prior,allow_pickle=False)
    run={'schema_version':1,'architecture':'AttentionCNN-v1','data_kind':'model_predicted_saliency','config':config,
        'manifest_sha256':sha256(root/'manifest.json'),'dataset_root':str(root.resolve()),'device':device,
        'environment':{'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'opencv':cv2.__version__,'platform':platform.platform()},
        'parameter_count':sum(p.numel() for p in model.parameters()),'selection':'minimum mean validation KL only; test labels never read in training',
        'train_images':len(training),'validation_images':len(validation),'history':[]}
    write_json(out/'config.json',config);best=float('inf');started=time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        model.train();total=0;seen=0
        for rgb,target,counts,indices in loader:
            optimizer.zero_grad(set_to_none=True);logp=model(rgb.to(device));target=target.to(device)
            loss=-(target*logp).flatten(1).sum(1).mean();loss.backward();optimizer.step()
            total+=loss.item()*len(rgb);seen+=len(rgb)
        metrics=_score(model,valid_loader,device);record={'epoch':epoch,'train_cross_entropy':total/seen,'validation':metrics};run['history'].append(record)
        checkpoint={k:v for k,v in run.items() if k!='history'}
        checkpoint.update(epoch=epoch,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer_state=optimizer.state_dict())
        torch.save(checkpoint,out/'last.pt')
        value=metrics['KL']['mean']
        if value<best:
            best=value;run['best_epoch']=epoch;run['best_validation_KL']=best;torch.save(checkpoint,out/'best.pt')
        run['elapsed_seconds']=time.perf_counter()-started;write_json(out/'training.json',run)
        print(f'Epoch {epoch}/{config["epochs"]}: train CE={total/seen:.5f}, validation KL={value:.5f}',flush=True)
    run['checkpoint_sha256']=sha256(out/'best.pt');run['prior_sha256']=sha256(out/'train_prior.npy');write_json(out/'training.json',run)
    return run

def render_comparison(rgb,prediction,target,path,title):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(12,4));FigureCanvasAgg(fig)
    for i,(name,pixels) in enumerate([('Photograph',rgb),('MODEL PREDICTION',prediction),('HELD-OUT RECORDED FIXATIONS · density',target)]):
        ax=fig.add_subplot(1,3,i+1);ax.imshow(pixels,cmap='inferno' if i else None);ax.set_title(name,fontsize=9);ax.axis('off')
    fig.suptitle(title,fontsize=10);fig.savefig(path,dpi=300)

def evaluate(root,checkpoint,destination,split='test',examples=3):
    import torch
    root=Path(root);out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    model,bundle=load_checkpoint(checkpoint);seed_runtime(bundle['config']['seed'],bundle['config']['threads'])
    if sha256(root/'manifest.json')!=bundle['manifest_sha256']:raise ValueError('Checkpoint/data manifest mismatch')
    ds=PreparedDataset(root,split);train_info=json.loads((Path(checkpoint).parent/'training.json').read_text())
    prior_file=Path(checkpoint).parent/'train_prior.npy'
    if sha256(prior_file)!=train_info['prior_sha256']:raise ValueError('Training prior hash mismatch')
    prior=np.load(prior_file,allow_pickle=False);h,w=prior.shape;y,x=np.mgrid[:h,:w]
    center=probability(np.exp(-.5*(((x-(w-1)/2)/(.25*w))**2+((y-(h-1)/2)/(.25*h))**2)))
    rows=[]
    with torch.inference_mode():
        for i in range(len(ds)):
            rgb,target,counts,_=ds[i];pred=model(rgb.unsqueeze(0)).exp()[0].numpy();target=target.numpy();counts=counts.numpy();item=ds.items[i]
            for name,p in [('cnn',pred),('train_prior',prior),('fixed_center',center),('uniform',np.ones_like(prior))]:
                rows.append({'model':name,'image_name':item['image_name'],'split':split,**evaluate_maps(p,target,counts)})
            if i<examples:
                stem=Path(item['image_name']).stem;np.save(out/f'{stem}.prediction.npy',pred,allow_pickle=False)
                np.save(out/f'{stem}.ground_truth.npy',target,allow_pickle=False)
                cv2.imwrite(str(out/f'{stem}.prediction.png'),np.round(pred/pred.max()*65535).astype(np.uint16))
                cv2.imwrite(str(out/f'{stem}.ground_truth.png'),np.round(target/target.max()*65535).astype(np.uint16))
                render_comparison(rgb.permute(1,2,0).numpy(),pred,target,out/f'{stem}.comparison.png',f'{split} · {item["image_name"]} · per-map colors; spatial density, not scanpaths')
    with (out/'per_image_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={'data_kind':'model_predicted_saliency','split':split,'checkpoint_sha256':sha256(checkpoint),'manifest_sha256':bundle['manifest_sha256'],
        'map_size':[w,h],'n_images':len(ds),'models':{name:summarize([r for r in rows if r['model']==name]) for name in ['cnn','train_prior','fixed_center','uniform']},
        'metric_notes':'Image-wise macro means; undefined CC/NSS on constant maps are null and excluded with n_defined. NSS uses unsmoothed fixation multiplicities. KL uses epsilon 1e-12. Internal holdout, not official benchmark test.',
        'limitations':'Single seed, limited data, sparse two-participant held-out targets, natural photographs only; no educational or learning-effect validation.'}
    write_json(out/'evaluation.json',result);print(json.dumps(result,indent=2),flush=True);return result

def infer(checkpoint,image,destination):
    from .inference import decode_image,predict,prediction_png
    model,bundle=load_checkpoint(checkpoint)
    seed_runtime(bundle['config']['seed'],bundle['config']['threads'])
    content=Path(image).read_bytes();rgb=decode_image(content);density,metadata=predict(model,bundle,rgb)
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    metadata.update(checkpoint_sha256=sha256(checkpoint),image_sha256=sha256(image),image_name=Path(image).name)
    np.save(out/'model_prediction.npy',density,allow_pickle=False)
    (out/'model_prediction.png').write_bytes(prediction_png(rgb,density))
    write_json(out/'model_prediction.json',metadata)
    print(json.dumps(metadata,indent=2));return metadata

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',type=Path,default=Path('data/raw/coco_freeview'));a.add_argument('--out',type=Path,required=True);a.add_argument('--config',type=Path,default=Path('configs/ml/cpu_pilot.json'))
    a=sub.add_parser('train');a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--config',type=Path,default=Path('configs/ml/cpu_pilot.json'))
    a=sub.add_parser('evaluate');a.add_argument('--data',type=Path,required=True);a.add_argument('--checkpoint',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--split',choices=['validation','test'],default='test')
    a=sub.add_parser('predict');a.add_argument('--checkpoint',type=Path,required=True);a.add_argument('--image',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.command=='prepare':prepare(args.root,args.out,json.loads(args.config.read_text()))
    elif args.command=='train':train(args.data,args.out,json.loads(args.config.read_text()))
    elif args.command=='evaluate':evaluate(args.data,args.checkpoint,args.out,args.split)
    else:infer(args.checkpoint,args.image,args.out)
if __name__=='__main__':main()
