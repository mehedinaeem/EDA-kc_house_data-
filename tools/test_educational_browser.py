#!/usr/bin/env python3
"""Chrome test of synthetic educational annotation, analysis and downloads."""
import argparse
import io
import json
from pathlib import Path
import shutil
import zipfile

import pandas as pd
from PIL import Image
from playwright.sync_api import sync_playwright
from test_dashboard_browser import local_server


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8510')
    parser.add_argument('--start-server',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('outputs/educational_browser_validation'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    errors=[]
    with local_server(args),sync_playwright() as p:
        chrome=shutil.which('google-chrome') or shutil.which('chromium')
        browser=p.chromium.launch(executable_path=chrome,headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
        page=browser.new_page(viewport={'width':1440,'height':1100},accept_downloads=True);page.set_default_timeout(120000)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(args.url+'/?workspace=education',wait_until='domcontentloaded')
        page.get_by_text('SYNTHETIC DEMO — every gaze point, duration, timestamp and score is artificial. No real students or learning evidence.',exact=True).wait_for()
        page.screenshot(path=str(args.out/'synthetic_study.png'))
        # Draw a new empty-space region using actual browser pointer coordinates.
        page.get_by_role('textbox',name='Region ID',exact=True).fill('browser_region')
        page.get_by_role('textbox',name='Region name',exact=True).fill('Browser annotation fixture')
        plot=page.locator('.js-plotly-plot').filter(has_text='Select a rectangle to define an important diagram region')
        plot.scroll_into_view_if_needed()
        offset=plot.evaluate('(p)=>{const r=p.getBoundingClientRect();return {x:r.left+p._fullLayout.xaxis._offset+p._fullLayout.xaxis.l2p(1050), y:r.top+p._fullLayout.yaxis._offset+p._fullLayout.yaxis.l2p(100), x1:r.left+p._fullLayout.xaxis._offset+p._fullLayout.xaxis.l2p(1150),y1:r.top+p._fullLayout.yaxis._offset+p._fullLayout.yaxis.l2p(140)}}')
        page.mouse.move(offset['x'],offset['y']);page.mouse.down();page.mouse.move(offset['x1'],offset['y1'],steps=12);page.mouse.up()
        button=page.get_by_role('button',name='Add selected region',exact=True)
        button.wait_for();button.click()
        page.get_by_text('5 saved regions for original',exact=True).wait_for()
        save=page.get_by_role('button',name='Save AOIs as JSON',exact=True)
        with page.expect_download() as pending:save.click()
        pending.value.save_as(args.out/'synthetic_annotations.json')
        annotation=json.loads((args.out/'synthetic_annotations.json').read_text())
        assert annotation['data_origin']=='synthetic_demo'
        assert any(a['aoi_id']=='browser_region' for a in annotation['aois'])
        page.get_by_role('tab',name='Student visualizations',exact=True).click()
        page.get_by_role('button',name='Generate student scanpath',exact=True).click()
        download=page.get_by_role('button',name='Save student scanpath PNG',exact=True)
        with page.expect_download() as pending:download.click()
        pending.value.save_as(args.out/'SYNTHETIC_scanpath.png')
        page.get_by_role('button',name='Generate student heatmap',exact=True).click()
        with page.expect_download() as pending:
            page.get_by_role('button',name='Save student heatmap PNG',exact=True).click()
        pending.value.save_as(args.out/'SYNTHETIC_heatmap.png')
        page.screenshot(path=str(args.out/'synthetic_visualizations.png'))
        page.get_by_role('tab',name='Comparisons & scores',exact=True).click()
        page.get_by_role('button',name='Compare participants and versions',exact=True).click()
        page.get_by_text('Matched participant version comparisons',exact=True).wait_for()
        page.screenshot(path=str(args.out/'synthetic_comparisons.png'))
        page.get_by_role('tab',name='Study exports',exact=True).click()
        page.get_by_role('button',name='Prepare educational study report',exact=True).click()
        with page.expect_download(timeout=120000) as pending:
            page.get_by_role('button',name='Download complete educational study',exact=True).click()
        pending.value.save_as(args.out/'SYNTHETIC_educational_study.zip')
        assert not errors,errors
        browser.close()
    with Image.open(args.out/'SYNTHETIC_scanpath.png') as image:
        assert json.loads(image.info['Description'])['data_kind']=='synthetic_demo'
    with zipfile.ZipFile(args.out/'SYNTHETIC_educational_study.zip') as archive:
        report=json.loads(archive.read('study_report.json'))
        assert report['data_origin']=='synthetic_demo' and 'NO MEASURED STUDENTS' in report['notice']
        aligned=pd.read_csv(io.BytesIO(archive.read('aligned_student_fixations.csv')))
        assert len(aligned)==64 and set(aligned.data_origin)=={'synthetic_demo'}
        assert len(report['tables']['paired_version_comparison'])==4
        assert len(report['tables']['comprehension_join'])==8
    result={'passed':True,'data_origin':'synthetic_demo','real_student_data_used':False,
            'synthetic_fixations':64,'synthetic_participants':4,'versions':['original','redesigned'],
            'interactive_rectangle_added_and_saved':True,'comprehension_rows':8,'browser_errors':errors}
    (args.out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
