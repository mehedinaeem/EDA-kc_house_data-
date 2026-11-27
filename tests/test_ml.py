"""Analytical maps and artificial temporary fixtures, never claimed human data."""
import copy,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from edugaze.ml.data import make_splits,audit_manifest,fixation_target,sha256,write_json
from edugaze.ml.metrics import evaluate_maps
try:
    import torch
except ImportError:torch=None

class SaliencyDataTests(unittest.TestCase):
    def test_joint_disjoint_split_and_aliases(self):
        images=[dict(image_name=str(i)+'.jpg',source_split='train' if i<3 else 'valid',pixel_sha256=str(i)) for i in range(7)]
        images.append(dict(images[0],image_name='alias.jpg'))
        a,groups,excluded=make_splits(images,list('abcdef'),123)
        self.assertEqual((a,groups,excluded),make_splits(images,list('abcdef'),123))
        self.assertEqual(len(a),7);self.assertTrue(any(len(r['aliases'])==2 for r in a.values()))
        self.assertFalse(set(groups['train'])&set(groups['test']))
        for row in a.values():self.assertEqual(row['source_split'],'train' if row['split']=='train' else 'valid')
    def test_cross_source_duplicate_excluded(self):
        images=[dict(image_name=str(i),source_split='train' if i<3 else 'valid',pixel_sha256=str(i)) for i in range(7)]
        images.append(dict(image_name='leaked',source_split='valid',pixel_sha256='0'))
        assigned,_,excluded=make_splits(images,list('abcdef'),1)
        self.assertEqual(len(excluded),2);self.assertNotIn('0',assigned);self.assertNotIn('leaked',assigned)
    def test_coordinate_target_and_missing(self):
        counts,target=fixation_target([0,1679.9,840,np.nan,-1],[0,1049.9,525,1,1],source_size=(1680,1050),size=(128,80),sigma_source=0)
        self.assertEqual(counts[0,0],1);self.assertEqual(counts[-1,-1],1);self.assertEqual(counts[40,64],1)
        self.assertEqual(counts.sum(),3);self.assertAlmostEqual(float(target.sum()),1)
        _,smooth=fixation_target([840],[525],source_size=(1680,1050),size=(128,80),sigma_source=32)
        self.assertEqual(np.unravel_index(smooth.argmax(),smooth.shape),(40,64))
        with self.assertRaises(ValueError):fixation_target([np.nan],[0],source_size=(10,10),size=(2,2))
        with self.assertRaises(ValueError):fixation_target([1],[1],source_size=(10,10),size=(2,2),sigma_source=-1)
    def test_metric_values_and_undefined(self):
        p=np.array([[1.,0],[0,0]]);m=evaluate_maps(p,p,p)
        self.assertAlmostEqual(m['CC'],1);self.assertAlmostEqual(m['NSS'],np.sqrt(3));self.assertEqual(m['SIM'],1);self.assertEqual(m['KL'],0)
        m=evaluate_maps(np.ones((2,2)),p,p);self.assertIsNone(m['CC']);self.assertIsNone(m['NSS']);self.assertEqual(m['SIM'],.25);self.assertAlmostEqual(m['KL'],np.log(4),places=8)
        with self.assertRaises(ValueError):evaluate_maps(-p,p,p)
        with self.assertRaises(ValueError):evaluate_maps(p,p,np.zeros((2,2)))

@unittest.skipIf(torch is None,'Optional PyTorch dependency is not installed')
class TorchBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.data=self.root/'data';self.data.mkdir()
        self.config=dict(seed=7,image_size=[16,12],sigma_source_pixels=0,limits={'train':1,'validation':1,'test':1},epochs=2,batch_size=1,learning_rate=.001,threads=1,device='cpu')
        items=[]
        for i,split in enumerate(['train','validation','test']):
            rgb=np.full((12,16,3),i*40,dtype=np.uint8);counts=np.zeros((12,16),np.float32);counts[5,7]=2;target=counts/counts.sum()
            file=split+'.npz';np.savez(self.data/file,rgb=rgb,target=target,counts=counts)
            items.append(dict(split=split,pixel_sha256=str(i),image_name=split+'.png',file=file,artifact_sha256=sha256(self.data/file),participant_ids=[split]))
        self.manifest={'items':items,'participants':{s:[s] for s in ['train','validation','test']},'config':self.config}
        write_json(self.data/'manifest.json',self.manifest)
    def tearDown(self):self.temp.cleanup()
    def test_manifest_rejects_image_and_participant_leakage(self):
        for corrupt in ['image','participant','name']:
            m=copy.deepcopy(self.manifest)
            if corrupt=='image':m['items'][2]['pixel_sha256']='0'
            elif corrupt=='participant':m['participants']['test']=['train']
            else:m['items'][2]['image_name']='train.png'
            with self.assertRaises(ValueError):audit_manifest(m)
    def test_train_reproducible_and_heldout_evaluation(self):
        from edugaze.ml.data import PreparedDataset
        from edugaze.ml.experiment import train,evaluate,load_checkpoint
        called=[];original=PreparedDataset.__init__
        def tracked(obj,root,split,*a,**kw):called.append(split);original(obj,root,split,*a,**kw)
        with patch.object(PreparedDataset,'__init__',tracked):
            first=train(self.data,self.root/'run1',self.config)
        self.assertNotIn('test',called)
        second=train(self.data,self.root/'run2',self.config)
        one,bundle=load_checkpoint(self.root/'run1/best.pt');two,_=load_checkpoint(self.root/'run2/best.pt')
        for k,v in one.state_dict().items():self.assertTrue(torch.equal(v,two.state_dict()[k]))
        result=evaluate(self.data,self.root/'run1/best.pt',self.root/'evaluation',examples=1)
        self.assertEqual(result['n_images'],1);self.assertTrue((self.root/'evaluation/test.comparison.png').exists())
        self.assertEqual(result['models']['cnn']['KL']['n_defined'],1)
    def test_prediction_dimension_and_explicit_label(self):
        from edugaze.ml.model import AttentionCNN
        from edugaze.ml.inference import predict,prediction_png,decode_image
        model=AttentionCNN();rgb=np.zeros((30,50,3),np.uint8)
        bundle=dict(config=self.config,architecture='AttentionCNN-v1',manifest_sha256='fixture',epoch=0)
        density,metadata=predict(model,bundle,rgb);self.assertEqual(density.shape,(30,50));self.assertAlmostEqual(density.sum(),1)
        self.assertEqual(metadata['data_kind'],'model_predicted_saliency')
        png=prediction_png(rgb,density)
        with Image.open(io.BytesIO(png)) as image:self.assertIn('model_predicted_saliency',image.info['Description']);self.assertEqual(image.width,3000)
        content=io.BytesIO();Image.fromarray(rgb).save(content,format='PNG');self.assertTrue(np.array_equal(decode_image(content.getvalue()),rgb))
    def test_prepared_tampering_rejected(self):
        from edugaze.ml.data import PreparedDataset
        (self.data/'test.npz').write_bytes(b'invalid')
        with self.assertRaises(ValueError):PreparedDataset(self.data,'test')
