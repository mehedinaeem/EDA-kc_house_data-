"""Image- and participant-disjoint derivatives of verified COCO-FreeView."""
import hashlib,json,random
from pathlib import Path
import cv2
import numpy as np
from edugaze.datasets import CocoFreeView

SPLITS=('train','validation','test')
def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def make_splits(images,participants,seed):
    """images = name/source_split/pixel_sha256. Group aliases before assignment."""
    ids=sorted(set(map(str,participants)))
    if len(ids)<6:raise ValueError('Need >=6 participants for disjoint train/validation/test')
    rng=random.Random(seed);rng.shuffle(ids)
    groups={'train':ids[:-4],'validation':ids[-4:-2],'test':ids[-2:]}
    by_hash={}
    for image in images:by_hash.setdefault(image['pixel_sha256'],[]).append(image)
    train=[];held=[];excluded=[]
    for digest,aliases in sorted(by_hash.items()):
        official={i['source_split'] for i in aliases}
        if official=={'train'}:train.append((digest,aliases))
        elif official=={'valid'}:held.append((digest,aliases))
        else:excluded.extend(aliases) # mixed/unsupported publisher partitions: never cross-use
    rng.shuffle(train);rng.shuffle(held)
    if len(train)<1 or len(held)<2:raise ValueError('Need train images and at least two official validation image groups')
    assigned={}
    for split,items in [('train',train),('validation',held[:len(held)//2]),('test',held[len(held)//2:])]:
        for _,aliases in items:
            # One canonical image per exact decoded-pixel group; aliases recorded separately.
            row=dict(sorted(aliases,key=lambda r:r['image_name'])[0]);row['aliases']=sorted(x['image_name'] for x in aliases);row['split']=split
            assigned[row['image_name']]=row
    return assigned,groups,excluded

def fixation_target(x,y, *, source_size,size,sigma_source=32):
    """Count-weighted pooled fixations; continuous scale, floor, Gaussian, L1 norm."""
    w,h=size;sw,sh=source_size
    if (any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<=0 for v in [w,h,sw,sh])
            or isinstance(sigma_source,bool) or not np.isfinite(sigma_source) or sigma_source<0):
        raise ValueError('Positive integer dimensions and finite nonnegative smoothing are required')
    x=np.asarray(x,float);y=np.asarray(y,float)
    good=np.isfinite(x)&np.isfinite(y)&(x>=0)&(x<sw)&(y>=0)&(y<sh)
    if not good.any():raise ValueError('No valid real fixations for target')
    counts=np.zeros((h,w),np.float32)
    np.add.at(counts,(np.floor(y[good]*h/sh).astype(int),np.floor(x[good]*w/sw).astype(int)),1)
    target=counts.copy();sx=sigma_source*w/sw;sy=sigma_source*h/sh
    if sigma_source:
        rx=int(np.ceil(4*sx));ry=int(np.ceil(4*sy))
        target=cv2.GaussianBlur(target,(2*rx+1,2*ry+1),sigmaX=sx,sigmaY=sy,borderType=cv2.BORDER_CONSTANT)
    target/=target.sum()
    return counts,target

def audit_manifest(manifest):
    rows=manifest['items'];people=manifest['participants'];seen=set();seen_names=set()
    for i,a in enumerate(SPLITS):
        if not people[a] or not any(r['split']==a for r in rows):raise ValueError('Empty split')
        for b in SPLITS[i+1:]:
            if set(people[a])&set(people[b]):raise ValueError('Participant leakage')
    for r in rows:
        if r['split'] not in SPLITS or r['pixel_sha256'] in seen:raise ValueError('Image leakage or invalid partition')
        seen.add(r['pixel_sha256'])
        names=set(r.get('aliases',[r['image_name']]))|{r['image_name']}
        if seen_names&names:raise ValueError('Image identifier leakage')
        seen_names.update(names)
        if not set(r['participant_ids']).issubset(people[r['split']]):raise ValueError('Target participant leakage')
        if not r['participant_ids']:raise ValueError('Empty target participants')
    return True

def prepare(root,destination,config):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    ds=CocoFreeView(Path(root)/'fixations/COCOFreeView_fixations_trainval.json',Path(root)/'images')
    images=[];skipped=[]
    names=sorted(ds.fixations.image_name.unique())
    for i,name in enumerate(names):
        source=ds.select(image=name);splits=set(source.split.dropna())
        if len(splits)!=1:raise ValueError(f'Conflicting publisher partitions: {name}')
        path=ds.image_path(name);pixels=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape[:2]!=(1050,1680):raise ValueError(f'Unverified stimulus geometry: {name}')
        images.append({'image_name':name,'source_split':next(iter(splits)),'image_sha256':sha256(path),'pixel_sha256':hashlib.sha256(pixels.tobytes()).hexdigest()})
        if (i+1)%500==0:print(f'Image identity audit {i+1}/{len(names)}',flush=True)
    assigned,groups,excluded=make_splits(images,ds.fixations.participant_id.unique(),config['seed'])
    items=[];counts={s:0 for s in SPLITS};size=tuple(config['image_size']);excluded_fixations=0
    for name,row in assigned.items():
        split=row['split'];limit=config['limits'][split]
        if limit and counts[split]>=limit:continue
        matched=ds.load_image(name);f=matched.fixations
        f=f[f.participant_id.isin(groups[split])]
        valid=f.inside_image&np.isfinite(f.x_image)&np.isfinite(f.y_image)
        excluded_fixations+=int((~valid).sum());f=f[valid]
        if f.empty:skipped.append(name);continue
        density,target=fixation_target(f.x_image,f.y_image,source_size=(1680,1050),size=size,sigma_source=config['sigma_source_pixels'])
        rgb=cv2.cvtColor(cv2.resize(matched.pixels_bgr,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        file=f'{split}/{Path(name).stem}.npz';path=destination/file;path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path,rgb=rgb,target=target,counts=density)
        items.append({**row,'file':file,'artifact_sha256':sha256(path),'participant_ids':sorted(f.participant_id.unique()),'fixation_count':len(f),'source_record_indices':sorted(int(x) for x in f.record_index.unique())});counts[split]+=1
    manifest={'schema_version':1,'kind':'COCO-FreeView real recorded fixation targets','config':config,'source_json_sha256':ds.source_sha256,
        'source_root':str(Path(root).resolve()),'participants':groups,'items':items,'counts':counts,
        'all_image_assignments':list(assigned.values()),'excluded_mixed_partition_images':excluded,'empty_targets':skipped,'excluded_invalid_coordinates':excluded_fixations,
        'protocol':'official train images for training; official valid images internally split validation/test; participants disjoint; cross-block observations discarded; not official benchmark test',
        'target':'count-weighted pooled recorded fixations, Gaussian sigma in source pixels, zero exterior, L1 normalized; durations unused'}
    audit_manifest(manifest);write_json(destination/'manifest.json',manifest);print(json.dumps(counts),flush=True);return manifest

class PreparedDataset:
    """Duck-typed torch Dataset; preparation itself does not require torch."""
    def __init__(self,root,split,verify=True):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text());audit_manifest(self.manifest)
        self.items=[r for r in self.manifest['items'] if r['split']==split]
        if not self.items:raise ValueError('No items in requested split')
        if verify:
            for row in self.items:
                if sha256(self.root/row['file'])!=row['artifact_sha256']:raise ValueError('Prepared artifact hash mismatch')
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        import torch
        with np.load(self.root/self.items[index]['file'],allow_pickle=False) as data:
            rgb=data['rgb'].transpose(2,0,1).astype(np.float32)/255
            target=data['target'].astype(np.float32);counts=data['counts'].astype(np.float32)
        return torch.from_numpy(rgb),torch.from_numpy(target),torch.from_numpy(counts),index
