"""I/O determinístico, validação e metadados (sem dependências externas)."""
import csv, hashlib, json, os, platform, sys, importlib.metadata
from pathlib import Path

PROMPT = 'Translate the following text from English to Portuguese.\n\nReturn ONLY the translated text with no explanations.\n\nText: {text}\n\nTranslation:'
DATASETS = {'flores': ('flores/eng.devtest', 'flores/por.devtest', 1012),
            'opus': ('opus/opus.en-pt-test.en', 'opus/opus.en-pt-test.pt', 2000)}
MODELS = {s: {'repo': f'HuggingFaceTB/SmolLM2-{s}-Instruct', 'parameters_nominal': n}
          for s,n in [('135M',135000000),('360M',360000000),('1.7B',1700000000)]}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def writej(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def csvout(p,rows):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    if not rows: p.write_text('',encoding='utf-8'); return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)

def environment():
    names=['numpy','scipy','pandas','sacrebleu','bert-score','torch','transformers','huggingface-hub','langdetect','matplotlib','requests','psutil']
    versions={}
    for n in names:
        try: versions[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError: pass
    code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    return {'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'packages':versions,'code_sha256':code}

def pairs(root,dataset,limit=0,seed=42):
    a,b,expected=DATASETS[dataset]; pa,pb=Path(root)/a,Path(root)/b
    # splitlines removes only line separators, never strips source content or filters rows.
    en,pt=pa.read_text(encoding='utf-8').splitlines(),pb.read_text(encoding='utf-8').splitlines()
    if len(en)!=len(pt): raise ValueError(f'Alinhamento inválido: {len(en)} vs {len(pt)}')
    if len(en)!=expected: raise ValueError(f'{dataset}: esperadas {expected} linhas; recebidas {len(en)}')
    if any(not x.strip() for x in en+pt): raise ValueError('Linha vazia: não será descartada automaticamente.')
    if limit<0 or limit>expected: raise ValueError('Limite inválido; use 0 para conjunto completo.')
    # Hash rank: permutation stable across Python versions, nested 20 ⊂ 100 ⊂ full.
    ids=sorted(range(expected),key=lambda i:digest([dataset,seed,i+1]))
    if limit: ids=ids[:limit]
    rows=[{'sentence_id':f'{dataset}:{i+1:05d}','line_number':i+1,'source':en[i],'reference':pt[i]} for i in ids]
    info={'dataset':dataset,'total':expected,'n_selected':len(rows),'seed':seed,'selection':'sha256(dataset,seed,line_number) ascending',
          'source_sha256':sha(pa),'reference_sha256':sha(pb),'selection_sha256':digest(rows),
          'ids':[r['sentence_id'] for r in rows],'empty_lines':0,'duplicate_pairs':expected-len(set(zip(en,pt))),
          'semantic_alignment':'Não verificável automaticamente; correspondência por linha preservada.'}
    return rows,info

def records(run):
    meta=readj(Path(run)/'metadata.json'); rr=[]
    for sid in meta['data']['ids']:
        p=Path(run)/'records'/(sid.replace(':','_')+'.json')
        if p.exists(): rr.append(readj(p))
    return meta,rr

def export(run):
    _,rr=records(run)
    csvout(Path(run)/'translations.csv',[{k:r.get(k,'') for k in ['sentence_id','line_number','source','reference','raw_output','translation','status','seconds','prompt_tokens','generated_tokens','empty','truncated','language','language_probability','suspect_language','extra_explanation','error']} for r in rr])
