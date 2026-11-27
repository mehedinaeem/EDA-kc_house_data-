"""Capture the running local app for repository documentation.

Only original synthetic diagram assets and aggregate COCO statistics are saved.
No source photographs, real student records or webcam frames are published.
"""
import argparse,json,shutil,subprocess,sys,time,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
from test_dashboard_browser import local_server

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8514')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start-server',action='store_true')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    errors=[];shots=[]
    with local_server(args),sync_playwright() as driver:
        chrome=shutil.which('google-chrome') or shutil.which('chromium')
        if not chrome:raise RuntimeError('Install Chrome/Chromium for screenshots')
        browser=driver.chromium.launch(executable_path=chrome,headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
        context=browser.new_context(viewport={'width':1500,'height':1100},accept_downloads=True)
        page=context.new_page();page.set_default_timeout(60000)
        page.on('pageerror',lambda e:errors.append(str(e)))
        def screenshot(name,full=False):
            page.wait_for_function('''() => !document.querySelector('[data-testid="stSkeleton"]') && document.querySelector('[data-testid="stApp"]')?.getAttribute('data-test-script-state') !== 'running' ''')
            page.evaluate('''async () => {await document.fonts.ready; await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));}''')
            page.screenshot(path=str(args.out/name),full_page=full,animations='disabled');shots.append(name)
        page.goto(args.url,wait_until='domcontentloaded')
        page.get_by_text('Dataset overview',exact=True).wait_for()
        page.get_by_text('665,005',exact=True).wait_for()
        screenshot('dashboard_overview.png')
        page.get_by_text('Statistics',exact=True).click()
        page.get_by_text('Recorded fixations by participant',exact=False).first.wait_for()
        screenshot('recorded_statistics.png',True)
        # New browser session selects educational workspace without source photos.
        page=context.new_page();page.set_default_timeout(60000);page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(args.url+'/?workspace=education',wait_until='domcontentloaded')
        page.get_by_text('4 saved regions for original',exact=True).wait_for()
        page.locator('.js-plotly-plot').filter(has_text='Select a rectangle to define an important diagram region').scroll_into_view_if_needed()
        screenshot('educational_aoi_dashboard.png',True)
        page.get_by_role('tab',name='Student visualizations',exact=True).click()
        page.get_by_role('button',name='Generate student scanpath',exact=True).click()
        with page.expect_download() as pending:page.get_by_role('button',name='Save student scanpath PNG',exact=True).click()
        pending.value.save_as(args.out/'SYNTHETIC_scanpath.png')
        page.get_by_role('button',name='Generate student heatmap',exact=True).click()
        with page.expect_download() as pending:page.get_by_role('button',name='Save student heatmap PNG',exact=True).click()
        pending.value.save_as(args.out/'SYNTHETIC_heatmap.png')
        screenshot('educational_visualization_dashboard.png',True)
        page.get_by_role('tab',name='Comparisons & scores',exact=True).click()
        page.get_by_role('button',name='Compare participants and versions',exact=True).click()
        page.get_by_text('Matched participant version comparisons',exact=True).wait_for()
        page.locator('.js-plotly-plot').filter(has_text='Mean trial fixation counts by participant/version').scroll_into_view_if_needed()
        screenshot('educational_comparison_dashboard.png')
        # Use our synthetic diagram to demonstrate inference UI, not a source photograph.
        page.get_by_text('Model predictions',exact=True).click()
        page.get_by_role('heading',name='Model-predicted visual attention',exact=True).wait_for()
        uploader=page.get_by_test_id('stFileUploader').filter(has_text='Photograph for inference').locator('input[type=file]');uploader.set_input_files(ROOT/'data/educational/synthetic/cnn_demo/cnn_demo__original.png')
        page.get_by_text('Input · cnn_demo__original.png',exact=True).wait_for()
        page.get_by_role('button',name='Generate model prediction',exact=True).click()
        page.get_by_role('button',name='Download prediction PNG',exact=True).wait_for()
        page.get_by_role('button',name='Download prediction PNG',exact=True).scroll_into_view_if_needed()
        screenshot('model_dashboard_SYNTHETIC_input.png',True)
        with page.expect_download() as pending:page.get_by_role('button',name='Download prediction PNG',exact=True).click()
        pending.value.save_as(args.out/'model_prediction_SYNTHETIC_input.png')
        assert not errors,errors
        browser.close()
    # Static collector landing page; never request camera permission or consent.
    process=subprocess.Popen([sys.executable,'-m','edugaze.collection.server','--port','8523'],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(80):
            try:urllib.request.urlopen('http://localhost:8523',timeout=1);break
            except OSError:time.sleep(.1)
        with sync_playwright() as driver:
            browser=driver.chromium.launch(executable_path=chrome,headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
            page=browser.new_page(viewport={'width':1500,'height':1100});page.goto('http://localhost:8523');page.get_by_role('heading',name='EduGaze experimental collection',exact=True).wait_for()
            assert not page.locator('#consent').is_checked()
            assert page.locator('video').count()==0
            page.screenshot(path=str(args.out/'webcam_consent_dashboard.png'),full_page=True);shots.append('webcam_consent_dashboard.png');browser.close()
    finally:process.terminate();process.wait(timeout=10)
    report={'passed':True,'screenshots':shots,'page_errors':errors,'camera_requested':False,
            'visual_examples':'explicit synthetic educational demo; no real student records',
            'real_data_views':'aggregate COCO-FreeView inventory/statistics only',
            'model_example':'actual trained model on synthetic diagram; unvalidated out-of-domain demonstration'}
    (args.out/'capture_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
