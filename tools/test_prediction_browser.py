"""Actual trained-checkpoint dashboard inference and export test on local COCO."""
import argparse,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from test_dashboard_browser import local_server

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',default='http://127.0.0.1:8513');p.add_argument('--out',type=Path,default=Path('outputs/prediction_browser_validation'));p.add_argument('--start-server',action='store_true');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    with local_server(args):
        with sync_playwright() as p:
            b=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox']);page=b.new_page(viewport={'width':1440,'height':1000},accept_downloads=True);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(args.url);page.get_by_text('Model predictions',exact=True).click();page.get_by_role('button',name='Generate model prediction',exact=True).click(timeout=60000)
            page.get_by_role('button',name='Download prediction PNG',exact=True).wait_for(timeout=60000)
            downloaded={}
            for label,name in [('Download prediction PNG','model_prediction.png'),('Download probability map NPY','model_prediction.npy'),('Download prediction metadata JSON','model_prediction.json')]:
                with page.expect_download() as d:page.get_by_role('button',name=label,exact=True).click()
                d.value.save_as(args.out/name);downloaded[name]=name
            metadata=json.loads((args.out/'model_prediction.json').read_text());assert metadata['data_kind']=='model_predicted_saliency'
            values=np.load(args.out/'model_prediction.npy',allow_pickle=False);assert values.shape==(1050,1680) and np.isclose(values.sum(),1)
            with Image.open(args.out/'model_prediction.png') as im:assert 'model_predicted_saliency' in im.info['Description']
            page.screenshot(path=str(args.out/'prediction_dashboard.png'),full_page=True)
            checkpoint=page.get_by_role('textbox',name='Local EduGaze checkpoint',exact=True);checkpoint.fill('/tmp/edugaze_missing_checkpoint.pt');checkpoint.press('Enter');page.get_by_text('No trained checkpoint at this path.',exact=False).wait_for();assert page.get_by_role('button',name='Download prediction PNG',exact=True).count()==0
            assert not errors,errors
            (args.out/'validation.json').write_text(json.dumps({'passed':True,'data_kind':'model_predicted_saliency','actual_checkpoint_inference':True,'output_shape':list(values.shape),'downloaded':downloaded,'missing_checkpoint_and_stale_output_check':True,'page_errors':errors},indent=2));b.close()
    print('Trained model dashboard inference and PNG/NPY/JSON export: PASS')
if __name__=='__main__':main()
