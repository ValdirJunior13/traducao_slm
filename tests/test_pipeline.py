import unittest,tempfile,sys,json,contextlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from slm.core import pairs,writej,readj,records,MODELS
from slm.statistics import holm,effects,compare
from slm.evaluate import evaluate

class PipelineTests(unittest.TestCase):
    def test_alignment_nested_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'flores';p.mkdir()
            (p/'eng.devtest').write_text('\n'.join('en'+str(i) for i in range(1012)),encoding='utf-8')
            (p/'por.devtest').write_text('\n'.join('pt'+str(i) for i in range(1012)),encoding='utf-8')
            a,_=pairs(tmp,'flores',20);b,_=pairs(tmp,'flores',100)
            self.assertEqual(a,b[:20])
            self.assertTrue(all(r['source'][2:]==r['reference'][2:] for r in b))
            (p/'por.devtest').write_text('pt\n',encoding='utf-8')
            with self.assertRaises(ValueError):pairs(tmp,'flores')
    def test_holm_and_effect(self):
        self.assertEqual(list(holm([.01,.04,.03])),[.03,.06,.06])
        self.assertEqual(effects([1,2,3])['paired_rank_biserial'],1)
        self.assertEqual(effects([0,0])['paired_rank_biserial'],0)
        self.assertEqual(effects([-1,-2])['paired_rank_biserial'],-1)
    def fixture(self,root,model='135M',q='FP16',mode=0):
        folder=Path(root)/q; ids=[f'flores:{i:05d}' for i in range(20)]
        meta={'model':model,'quantization':q,'fingerprint':q,'data':{'ids':ids,'n_selected':20,'dataset':'flores','total':1012},
              'model_manifest':{'identity':{'origin':'same'}},'prompt':'same','settings':{},'postprocessing':'strip','chat_template':'same','engine':{},'environment':{}}
        writej(folder/'metadata.json',meta)
        for i,sid in enumerate(ids):
            ref='Esta é uma frase longa de teste com várias palavras diferentes.'
            text=ref if mode==0 else ('Esta é uma frase de teste.' if mode==1 else '')
            r={'sentence_id':sid,'source':'source '+str(i),'reference':ref,'translation':text,'status':'ok','seconds':1.,
               'empty':not bool(text),'truncated':False,'suspect_language':False,'extra_explanation':False}
            writej(folder/'records'/(sid.replace(':','_')+'.json'),r)
        evaluate(SimpleNamespace(run=str(folder),bert='none'))
        return next((folder/'evaluations').iterdir())
    def test_real_lexical_statistics_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=self.fixture(tmp,q='FP16',mode=0); b=self.fixture(tmp,q='Q8_0',mode=1); c=self.fixture(tmp,q='Q4_K_M',mode=2)
            self.assertAlmostEqual(readj(a/'summary.json')['bleu_corpus'],100)
            self.assertEqual(readj(c/'summary.json')['bleu_corpus'],0)
            args=SimpleNamespace(evaluations=[str(a),str(b),str(c)],factor='quantization',output=str(Path(tmp)/'stats'),metrics=['sentence_bleu','sentence_chrf'],alpha=.05)
            compare(args)
            self.assertTrue((Path(args.output)/'comparison.png').exists())
            # Corrupt an ID: must refuse, not drop it.
            f=c/'sentence_metrics.csv'; f.write_text(f.read_text(encoding='utf-8-sig').replace('flores:00000','flores:99999'),encoding='utf-8')
            with self.assertRaises(ValueError):compare(args)
    def test_failed_translation_blocks_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            writej(Path(tmp)/'metadata.json',{'data':{'ids':['x'],'n_selected':1}})
            writej(Path(tmp)/'records/x.json',{'status':'error'})
            with self.assertRaises(ValueError):evaluate(SimpleNamespace(run=tmp,bert='none'))
    def test_resume_no_reference_leakage(self):
        from slm.generate import run
        from slm.core import sha
        class Tokenizer:
            chat_template='test';eos_token='</s>'
            def apply_chat_template(self,msgs,**kw):return '<user>'+msgs[0]['content']+'</user>'
        class Auto:
            @staticmethod
            def from_pretrained(*args,**kwargs):return Tokenizer()
        @contextlib.contextmanager
        def fake_server(a,out):yield 'fake',{}
        rows=[{'sentence_id':'flores:00001','source':'English only','reference':'SEGREDO HUMANO','line_number':1}]
        data={'ids':['flores:00001'],'n_selected':1}
        calls=[]
        def fake_post(url,route,payload,timeout):
            calls.append(payload)
            self.assertNotIn('SEGREDO HUMANO',json.dumps(payload))
            return {'tokens':[1,2]} if route=='/tokenize' else {'content':' Português. ','tokens_predicted':3,'stop_type':'eos'}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'models/135M';model.mkdir(parents=True);f=model/'FP16.gguf';f.write_bytes(b'test')
            writej(model/'manifest.json',{'gguf':{'FP16':{'sha256':sha(f)}}})
            binary=root/'server.exe';binary.write_bytes(b'test')
            a=SimpleNamespace(output=str(root/'run'),data='x',dataset='flores',limit=20,seed=42,models=str(root/'models'),model='135M',quant='FP16',max_tokens=512,server=str(binary),context=4096,threads=6,gpu_layers=99,request_timeout=30)
            with patch.dict(sys.modules,{'transformers':SimpleNamespace(AutoTokenizer=Auto)}),patch('slm.generate.pairs',return_value=(rows,data)),patch('slm.generate.server',fake_server),patch('slm.generate.post',fake_post),patch('slm.generate.subprocess.check_output',return_value='test-version'),patch('requests.get',return_value=SimpleNamespace(json=lambda:{})):
                run(a);first=len(calls);run(a);self.assertEqual(len(calls),first)
                self.assertEqual(records(root/'run')[1][0]['raw_output'],' Português. ')
                a.max_tokens=100
                with self.assertRaises(ValueError):run(a)

if __name__=='__main__':unittest.main()
