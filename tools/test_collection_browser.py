"""Browser protocol test with an explicit fake estimator; NOT accuracy validation."""
import json,subprocess,time,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
def main():
    out=ROOT/'outputs/webcam_protocol_test';out.mkdir(parents=True,exist_ok=True)
    server=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-m','edugaze.collection.server','--port','8521'],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:urllib.request.urlopen('http://localhost:8521',timeout=1);break
            except OSError:time.sleep(.1)
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
            page=browser.new_page(viewport={'width':1280,'height':900},accept_downloads=True);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            # The production library is NOT substituted except in this isolated test.
            stub="""window.__cameraCalls=0;window.__trainingCalls=0;window.webgazer={saveDataAcrossSessions(){return this},applyKalmanFilter(){return this},setRegression(){return this},setGazeListener(f){this.listener=f;return this},clearData(){},async begin(){window.__cameraCalls++;const v=document.createElement("video");Object.defineProperty(v,"srcObject",{value:{getTracks:()=>[{stop:()=>{window.__tracksStopped=(window.__tracksStopped||0)+1}}]}});document.body.append(v);this.timer=setInterval(()=>{const el=document.getElementById('target'),r=el.getBoundingClientRect();this.listener?.({x:r.width?r.left+r.width/2:640,y:r.height?r.top+r.height/2:450})},25);return this},removeMouseEventListeners(){},showPredictionPoints(){},showVideoPreview(){},recordScreenPosition(){window.__trainingCalls++},clearGazeListener(){this.listener=null},end(){clearInterval(this.timer);document.querySelectorAll("video").forEach(v=>v.remove())}};"""
            page.route('**/vendor/webgazer.js',lambda route:route.fulfill(body=stub,content_type='text/javascript'))
            page.goto('http://localhost:8521');page.locator('#camera').click();assert page.evaluate('window.__cameraCalls||0')==0
            page.locator('#protocol').fill('AUTOMATED_FIXTURE_NOT_A_STUDY');page.locator('#consent').check();page.locator('#camera').click();page.wait_for_function('window.__cameraCalls===1')
            image=next((ROOT/'data/educational/synthetic/cnn_demo').glob('*original*.png'));page.locator('#upload').set_input_files(image);page.wait_for_function("document.getElementById('status').textContent.startsWith('Diagram loaded')")
            page.locator('#calibrate').click()
            for _ in range(45):page.locator('#target').click(force=True)
            assert page.evaluate('window.__trainingCalls')==45
            page.locator('#validate').click();page.wait_for_function("!document.getElementById('start').disabled",timeout=15000)
            assert page.evaluate('window.__trainingCalls')==45 # no validation leakage
            page.locator('#question').fill('Fixture question');page.locator('#start').click();page.wait_for_timeout(500);page.locator('#stop').click()
            assert page.evaluate('window.__tracksStopped')==1
            page.locator('#answer').fill('Artificial test response');page.locator('#saveAnswer').click()
            with page.expect_download() as d:page.locator('#json').click()
            data=json.loads(d.value.path().read_text());assert data['data_kind']=='webcam_raw_estimates' and len(data['samples'])>0 and data['response']['scored'] is False
            from edugaze.education.study import load_diagram
            from edugaze.collection.importer import load_raw_session
            asset=load_diagram(image.read_bytes(),diagram_id='diagram_01',version='original');rows=load_raw_session(json.dumps(data),asset);assert len(rows)>0
            with page.expect_download() as d:page.locator('#csv').click()
            assert 'fixation_index' not in d.value.path().read_text()
            page.screenshot(path=str(out/'collector_protocol_fixture.png'),full_page=True)
            page.locator('#calibrate').click();page.set_viewport_size({'width':1200,'height':850});page.wait_for_timeout(200);assert page.locator('#stage').is_hidden()
            page.locator('#withdraw').click();assert page.locator('#json').is_disabled();assert not errors,errors
            (out/'validation.json').write_text(json.dumps({'test_kind':'FAKE_ESTIMATOR_PROTOCOL_TEST_NOT_ACCURACY','passed':True,'page_errors':errors,'fixture_samples':len(rows),'real_webcam_tested':False,'checks':['consent gate','45 calibration clicks','held-out validation no training','task controls','camera tracks stopped before DOM removal','resize invalidation','question response','CSV/JSON download','Python coordinate importer','withdrawal erasure']},indent=2))
            browser.close()
        print('Protocol browser test passed (fake estimator; no participant data).')
    finally:
        server.terminate();server.wait(timeout=10)
if __name__=='__main__':main()
