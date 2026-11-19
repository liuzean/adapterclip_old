"""CPU synthetic evaluation tests for the new complete-head and five-module routes."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models_test'))
from pqa_common_metrics import FIELDS, binary_metrics
import pqa_training_routes_test as evaluation
from rma_utils import MetricsBuffer


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def toy_finish(buffer,device):
    """Use CPU sklearn in place of the historical GPU metric implementation."""
    masks=torch.stack(buffer.masks).numpy()
    pixels,images=[],[]
    for name in buffer.conditions:
        maps=torch.stack(buffer.maps[name]).numpy()
        scores=torch.stack(buffer.scores[name]).numpy()
        pixel=binary_metrics(masks,maps)
        image=binary_metrics(buffer.labels,scores)
        names=('AUROC','AP','F1max')
        pixels.append(dict(Category=buffer.category,Condition=name,**dict(zip(names,pixel))))
        images.append(dict(Category=buffer.category,Condition=name,**dict(zip(names,image))))
        buffer.maps[name].clear();buffer.scores[name].clear()
    buffer.masks.clear();buffer.labels.clear()
    return pixels,images


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'results/pqa_training_routes_development/20261118/unit_temp'
        base.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        dataset=self.root/'data';dataset.mkdir()
        metadata=dict(train={},test={});paths=[];labels=[];categories=[];masks=[]
        raw=np.array([[0,255],[255,0]],dtype=np.uint8)
        foreground=np.asarray(Image.fromarray(raw).resize((5,5),Image.Resampling.BILINEAR),dtype=np.float32)/255>.5
        for category in ('a','b'):
            folder=dataset/category;folder.mkdir();records=[]
            for index,label in enumerate((0,1,0,1)):
                image=folder/f'image{index}.png';mask=folder/f'mask{index}.png'
                Image.fromarray(np.zeros((2,2,3),dtype=np.uint8)).save(image)
                Image.fromarray(raw).save(mask)
                records.append(dict(img_path=str(image.relative_to(dataset)),mask_path=str(mask.relative_to(dataset)),
                                    cls_name=category,anomaly=label))
                paths.append(str(image));labels.append(label);categories.append(category)
                masks.append(foreground if label else np.zeros_like(foreground))
            metadata['test'][category]=records;metadata['train'][category]=[records[0]]
        (dataset/'meta.json').write_text(json.dumps(metadata),encoding='utf-8')
        self.mask=torch.tensor(np.stack(masks),dtype=torch.float32)
        self.labels=labels;self.paths=paths
        lookup={path:index for index,path in enumerate(paths)}
        outer=self

        class Encoder:
            def __init__(self):self.calls=0
            def encode_image(self,images,layers,DPAM_layer):
                self.calls+=1
                return torch.zeros((len(images),4)),[torch.zeros((len(images),5,4)) for _ in layers]

        class Candidate:
            def __init__(self):self.calls=0;self.probes=0;self.integrity_checks=0
            def set_training(self,value):self.training=value
            def predict(self,features,patches,pf,pp,paths):
                self.calls+=1;indices=[lookup[path] for path in paths]
                return 1-outer.mask[indices],torch.tensor([.9 if not labels[index] else .1 for index in indices])
            def check_integrity(self):self.integrity_checks+=1;return True
            def check_epoch0_outputs(self,*args,actual_map=None,actual_score=None):
                self.probes+=1
                assert actual_map is not None and actual_score is not None
                return True

        class Donor:
            def __init__(self):self.calls=0;self.integrity_checks=0
            def set_training(self,value):self.training=value
            def predict(self,features,patches,pf,pp,paths):
                self.calls+=1;indices=[lookup[path] for path in paths]
                pixel=outer.mask[indices]*.8+.1
                learned=outer.mask[indices]*.6+.2
                k=torch.tensor([.2 if not labels[index] else .8 for index in indices])
                o=torch.tensor([.3 if not labels[index] else .7 for index in indices])
                return dict(K_dual=pixel,O_full=learned),dict(K_dual=k,O_full=o)
            def check_integrity(self):self.integrity_checks+=1;return True

        self.encoder=Encoder();self.candidate=Candidate();self.donor=Donor()
        batch=dict(img=torch.zeros((8,3,5,5)),img_mask=self.mask[:,None],anomaly=torch.tensor(labels),
                   cls_name=categories,img_path=paths)
        self.state=SimpleNamespace(model=self.encoder,memory=({},{}),device='cpu',loader=[batch],
            config=SimpleNamespace(features_list=[6,12,18,24],test_data_path=str(dataset),image_size=5))
        self.expected=[dict(Category=category,**{'Image Path':path},
            **{'Sample Type':'Anomaly' if label else 'Normal'}) for category,path,label in zip(categories,paths,labels)]
        self.history=[dict(Category=category,**{'Image Path':path},Label=label,
            K_dual=float(torch.tensor(.2 if not label else .8)),
            O_full=float(torch.tensor(.3 if not label else .7)),
            O_fresh_dual=float(torch.tensor(.3 if not label else .7))) for category,path,label in zip(categories,paths,labels)]
        self.output=self.root/'output';self.output.mkdir()

    def prompt(self,*args):
        return torch.zeros((8,1,4)),[torch.zeros((8,1,5,4)) for _ in range(4)]

    def test_target_shares_encoder_and_keeps_candidate_score_with_H_map(self):
        import test as original_test
        with patch.object(original_test,'prompt_association',self.prompt),patch.object(MetricsBuffer,'finish',toy_finish):
            rows=evaluation.evaluate_routes(self.state,self.candidate,self.donor,self.state.loader,
                                            self.output,self.expected,self.history)
        assert self.encoder.calls==self.candidate.calls==self.donor.calls==1
        assert self.candidate.integrity_checks==self.donor.integrity_checks==1
        lookup={(row['Category'],row['Condition']):row for row in rows}
        for category in ('a','b','Mean'):
            assert float(lookup[category,'route_full']['I-AUROC'])==0
            assert float(lookup[category,'route_dual']['I-AUROC'])==0
            assert float(lookup[category,'route_full']['P-AUROC'])==0
            assert float(lookup[category,'route_dual']['P-AUROC'])==100
        common=read_csv(self.output/'common_metrics.csv')
        assert len(common)==3*5
        assert len(read_csv(self.output/'score_checks.csv'))==8*3
        assert len(read_csv(self.output/'image_scores.csv'))==8

    def test_source_uses_candidate_only_and_epoch0_probe(self):
        import test as original_test
        with patch.object(original_test,'prompt_association',self.prompt),patch.object(MetricsBuffer,'finish',toy_finish),\
             patch('pqa_common_metrics.CommonMetrics',side_effect=AssertionError('source must retain historical evaluation')):
            rows=evaluation.evaluate_candidate(self.state,self.candidate,self.state.loader,self.output,
                self.expected,epoch0=True)
        assert self.encoder.calls==self.candidate.calls==self.candidate.probes==1
        assert self.donor.calls==0
        assert {row['Condition'] for row in rows}=={'candidate'}
        assert not (self.output/'common_metrics.csv').exists()

    def test_alias_buffer_stores_only_unique_maps_and_rejects_changed_score(self):
        maps=dict(K_dual=self.mask,O_full=1-self.mask,route_full=self.mask*.5)
        maps.update(O_fresh_dual=maps['K_dual'],route_dual=maps['K_dual'])
        scores={name:torch.arange(8,dtype=torch.float32) for name in maps}
        aliases={'O_fresh_dual':('K_dual','O_full'),'route_dual':('K_dual','route_full')}
        buffer=evaluation.AliasMetricsBuffer('a',tuple(maps),aliases)
        buffer.append(self.mask[0],0,maps,scores,0)
        assert set(buffer.maps)=={'K_dual','O_full','route_full'}
        assert sum(len(values) for values in buffer.maps.values())==3
        scores['route_dual']=scores['route_full']+.1
        with self.assertRaisesRegex(ValueError,'actual map/score donors'):
            buffer.append(self.mask[1],1,maps,scores,1)

    def test_historical_score_mismatch_stops_evaluation(self):
        import test as original_test
        self.history[0]['O_full']+=.01
        with patch.object(original_test,'prompt_association',self.prompt),patch.object(MetricsBuffer,'finish',toy_finish):
            with self.assertRaisesRegex(ValueError,'reference image score changed'):
                evaluation.evaluate_routes(self.state,self.candidate,self.donor,self.state.loader,
                                            self.output,self.expected,self.history)
        checks=read_csv(self.output/'score_checks.csv')
        self.assertEqual(checks[-1]['Passed'],'False')

    def test_historical_score_roundoff_is_accepted_and_recorded(self):
        import test as original_test
        for row in self.history:
            for name in ('K_dual','O_full','O_fresh_dual'):
                row[name]+=2e-7
        with patch.object(original_test,'prompt_association',self.prompt),patch.object(MetricsBuffer,'finish',toy_finish):
            evaluation.evaluate_routes(self.state,self.candidate,self.donor,self.state.loader,
                                       self.output,self.expected,self.history)
        checks=read_csv(self.output/'score_checks.csv')
        self.assertEqual(len(checks),24)
        self.assertTrue(all(row['Passed']=='True' for row in checks))
        self.assertTrue(all(0<abs(float(row['Delta']))<1e-6 for row in checks))


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
