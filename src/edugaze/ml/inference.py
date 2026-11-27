"""Checkpoint inference explicitly labeled as model predictions, never fixations."""
import hashlib,io,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .data import sha256
from .metrics import probability

def decode_image(content):
    if len(content)>20*1024*1024:raise ValueError('Image exceeds 20 MB')
    with Image.open(io.BytesIO(content)) as image:
        if image.format not in {'PNG','JPEG'} or image.width*image.height>20_000_000:raise ValueError('Use PNG/JPEG under 20 million pixels')
        if image.getexif().get(274,1)!=1:raise ValueError('Normalize EXIF orientation before prediction')
        rgb=np.asarray(image.convert('RGBA'),dtype=np.float32)
    a=rgb[:,:,3:4]/255;return np.round(rgb[:,:,:3]*a+255*(1-a)).astype(np.uint8)

def predict(model,bundle,rgb):
    import torch
    size=tuple(bundle['config']['image_size'])
    resized=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
    x=torch.from_numpy(resized.transpose(2,0,1).astype(np.float32)/255).unsqueeze(0)
    model.eval()
    with torch.inference_mode():p=model(x).exp()[0].cpu().numpy()
    h,w=rgb.shape[:2];aligned=probability(cv2.resize(p,(w,h),interpolation=cv2.INTER_LINEAR))
    return aligned,{'data_kind':'model_predicted_saliency','architecture':bundle['architecture'],'training_domain':'COCO-FreeView natural photographs','training_manifest_sha256':bundle['manifest_sha256'],
        'selected_epoch':bundle['epoch'],'input_size':[w,h],'network_size':list(size),'output_unit':'spatial probability mass per displayed image pixel',
        'mapping':'resize whole input to network grid; bilinear resize output to image grid then L1 normalize; not recorded gaze',
        'warning':'No educational-domain or learning-effect validation. Spatial saliency, not a chronological scanpath or comprehension score.'}

def prediction_png(rgb,density,*,alpha=.65):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if not np.isfinite(alpha) or not 0<=alpha<=1:raise ValueError('alpha must lie in [0,1]')
    fig=Figure(figsize=(10,7));FigureCanvasAgg(fig);ax=fig.add_subplot(111);ax.imshow(rgb)
    relative=density/density.max();ax.imshow(relative,cmap='inferno',alpha=alpha*relative);ax.axis('off')
    ax.set_title('MODEL-PREDICTED SALIENCY · not recorded human gaze')
    fig.text(.5,.04,'COCO-FreeView natural-photo baseline · no educational effectiveness claim',ha='center',fontsize=9)
    output=io.BytesIO();fig.savefig(output,format='png',dpi=300,metadata={'Description':json.dumps({'data_kind':'model_predicted_saliency'})});return output.getvalue()
