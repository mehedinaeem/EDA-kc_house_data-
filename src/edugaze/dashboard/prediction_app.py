"""A separate prediction workspace: never substitutes predictions for human data."""
import io,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parents[3]

@st.cache_resource(max_entries=2)
def _checkpoint(path,stamp):
    from edugaze.ml.experiment import load_checkpoint
    return load_checkpoint(path)

def main():
    st.header('Model-predicted visual attention')
    st.warning('EXPERIMENTAL MODEL PREDICTIONS · Trained on natural photographs, not students viewing educational diagrams. These maps are not recorded gaze or evidence of learning.')
    try:
        from edugaze.ml.inference import decode_image,predict,prediction_png
        from edugaze.ml.data import sha256
        import torch
    except ImportError:
        st.info('Install optional ML dependencies: python -m pip install -r requirements-ml.txt');return
    checkpoint=Path(st.text_input('Local EduGaze checkpoint',str(ROOT/'outputs/ml_cpu_pilot/best.pt'))).expanduser()
    if not checkpoint.is_file():
        st.info('No trained checkpoint at this path. Run the documented prepare → train → evaluate experiment. No prediction is fabricated.');return
    st.caption('Load only trusted local EduGaze state-dict checkpoints; no uploaded pickle models.')
    try:
        stat=checkpoint.stat();model,bundle=_checkpoint(str(checkpoint.resolve()),(stat.st_mtime_ns,stat.st_size))
        st.caption(f'{bundle["architecture"]} · selected epoch {bundle["epoch"]} · training manifest {bundle["manifest_sha256"][:16]}…')
        upload=st.file_uploader('Photograph for inference',type=['png','jpg','jpeg'],key='prediction_image')
        content=None;name=None
        if upload is not None:content=upload.getvalue();name=upload.name
        else:
            prepared=Path(st.text_input('Prepared experiment directory',str(ROOT/'data/processed/ml_coco_freeview_cpu_pilot')))
            manifest_path=prepared/'manifest.json'
            if manifest_path.is_file():
                manifest=json.loads(manifest_path.read_text())
                if sha256(manifest_path)!=bundle['manifest_sha256']:raise ValueError('Prepared data does not match checkpoint')
                options=[r['image_name'] for r in manifest['items'] if r['split']=='test']
                if options:
                    name=st.selectbox('Internal held-out photograph',options)
                    path=Path(manifest['source_root'])/'images'/name
                    if path.is_file():content=path.read_bytes()
            if content is None:st.info('Upload a photograph or provide the matching local prepared dataset.');return
        rgb=decode_image(content);st.image(rgb,caption=f'Input · {name}',width='stretch')
        alpha=st.slider('Prediction overlay opacity',0.,1.,.65,.05)
        # Derive output from current inputs on every run: no stale image/checkpoint artifact.
        if st.button('Generate model prediction',type='primary'):
            with st.spinner('Running model inference…'):
                density,metadata=predict(model,bundle,rgb);metadata.update(checkpoint_sha256=sha256(checkpoint),image_name=name)
                png=prediction_png(rgb,density,alpha=alpha)
            st.image(png,caption='MODEL PREDICTION · spatial saliency, not recorded fixations')
            st.download_button('Download prediction PNG',png,'model_prediction.png','image/png',on_click='ignore')
            buffer=io.BytesIO();np.save(buffer,density,allow_pickle=False)
            st.download_button('Download probability map NPY',buffer.getvalue(),'model_prediction.npy','application/octet-stream',on_click='ignore')
            st.download_button('Download prediction metadata JSON',json.dumps(metadata,indent=2),'model_prediction.json','application/json',on_click='ignore')
    except (OSError,ValueError,KeyError,RuntimeError,EOFError,pickle.UnpicklingError) as exc:
        st.error(f'Prediction unavailable: {exc}')
