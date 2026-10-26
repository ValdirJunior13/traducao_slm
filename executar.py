"""Entrada única: python executar.py --help."""
import argparse
from pathlib import Path
from slm.core import *

def main():
    p=argparse.ArgumentParser(description='Replicação parcial En→Pt: SmolLM2 + GGUF + métricas pareadas')
    sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('validate'); v.add_argument('--data',default='data'); v.add_argument('--output',default='outputs/audit')
    d=sub.add_parser('extract'); d.add_argument('--flores-zip',required=True); d.add_argument('--opus-tar',required=True); d.add_argument('--data',default='data')
    q=sub.add_parser('prepare'); q.add_argument('--model',choices=MODELS,required=True); q.add_argument('--models',default='models'); q.add_argument('--revision')
    q.add_argument('--llama-source',default='vendor/llama.cpp'); q.add_argument('--quantizer',default='vendor/llama.cpp/build/bin/Release/llama-quantize.exe'); q.add_argument('--converter-python',default='.venv-convert/Scripts/python.exe')
    g=sub.add_parser('run'); g.add_argument('--model',choices=MODELS,required=True); g.add_argument('--quant',choices=['FP16','Q8_0','Q4_K_M'],required=True)
    g.add_argument('--dataset',choices=DATASETS,required=True); g.add_argument('--limit',type=int,default=20); g.add_argument('--seed',type=int,default=42)
    g.add_argument('--output',required=True); g.add_argument('--data',default='data'); g.add_argument('--models',default='models')
    g.add_argument('--server',default='vendor/llama.cpp/build/bin/Release/llama-server.exe'); g.add_argument('--gpu-layers',type=int,default=99)
    g.add_argument('--threads',type=int,default=6); g.add_argument('--context',type=int,default=4096); g.add_argument('--max-tokens',type=int,default=512)
    g.add_argument('--port',type=int,default=8099); g.add_argument('--startup-timeout',type=float,default=600); g.add_argument('--request-timeout',type=float,default=1800)
    e=sub.add_parser('evaluate'); e.add_argument('--run',required=True); e.add_argument('--models',default='models')
    e.add_argument('--bert',choices=['raw','rescaled','none'],default='raw'); e.add_argument('--layers',type=int,default=24)
    e.add_argument('--batch-size',type=int,default=4); e.add_argument('--threads',type=int,default=6); e.add_argument('--baseline'); e.add_argument('--baseline-metadata'); e.add_argument('--allow-bert-truncation',action='store_true')
    s=sub.add_parser('compare'); s.add_argument('--evaluations',nargs='+',required=True); s.add_argument('--factor',choices=['quantization','size'],required=True)
    s.add_argument('--metrics',nargs='+',choices=['bert_f1','sentence_bleu','sentence_chrf'],default=['bert_f1']); s.add_argument('--alpha',type=float,default=.05); s.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='extract':
        import zipfile,tarfile
        wanted=[('flores101_dataset/devtest/eng.devtest','flores/eng.devtest'),('flores101_dataset/devtest/por.devtest','flores/por.devtest')]
        def save(rel,data):
            path=Path(a.data)/rel; path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() and path.read_bytes()!=data: raise ValueError('Arquivo existente difere: '+str(path))
            path.write_bytes(data)
        with zipfile.ZipFile(a.flores_zip) as z:
            for name,rel in wanted: save(rel,z.read(name))
        with tarfile.open(a.opus_tar,'r:gz') as t:
            for ext in ['en','pt']:
                name=f'opus.en-pt-test.{ext}'; obj=t.extractfile('opus-100-corpus/v1.0/supervised/en-pt/'+name)
                if obj is None: raise ValueError('Arquivo de teste não encontrado.')
                save('opus/'+name,obj.read())
        print('Somente os quatro arquivos de teste foram extraídos.')
    elif a.command=='validate':
        info=[pairs(a.data,k)[1] for k in DATASETS]; writej(Path(a.output)/'datasets.json',info); csvout(Path(a.output)/'datasets.csv',[{k:v for k,v in r.items() if k!='ids'} for r in info]); print(json.dumps(info,ensure_ascii=False,indent=2)[:1400])
    elif a.command=='prepare':
        from slm.prepare import prepare
        prepare(a)
    elif a.command=='run':
        from slm.generate import run
        run(a)
    elif a.command=='evaluate':
        from slm.evaluate import evaluate
        evaluate(a)
    else:
        from slm.statistics import compare
        compare(a)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nInterrompido. Repita o mesmo comando para retomar.'); raise SystemExit(130)
    except Exception as e: print(f'ERRO: {e}'); raise
