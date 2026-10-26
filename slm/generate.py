"""Servidor local gerenciado; commits atômicos por frase e retomada estrita."""
import contextlib, subprocess, threading, time, socket, re
from pathlib import Path
from .core import *

def quality(text,response):
    from langdetect import detect_langs, DetectorFactory
    DetectorFactory.seed=42
    try:
        langs=detect_langs(text); lang=langs[0].lang; prob=langs[0].prob
    except Exception: lang='unknown'; prob=0.0
    return {'empty':not bool(text.strip()),'truncated':bool(response.get('truncated') or response.get('stopped_limit') or response.get('stop_type')=='limit'),
            'language':lang,'language_probability':prob,
            'suspect_language':lang not in ['pt','unknown'],
            'extra_explanation':bool(re.search(r'(?im)(here (?:is|are)|the translation|a tradução|tradução:|translation:|explicação:|explanation:|<think>)',text))}

@contextlib.contextmanager
def server(a,out):
    import requests,psutil
    # Refuse occupied port, preventing accidental requests to an unrelated model.
    with socket.socket() as s: s.bind(('127.0.0.1',a.port))
    cmd=[str(Path(a.server).resolve()),'-m',str((Path(a.models)/a.model/(a.quant+'.gguf')).resolve()),
         '--host','127.0.0.1','--port',str(a.port),'-c',str(a.context),'-ngl',str(a.gpu_layers),'-t',str(a.threads),'-np','1','--no-context-shift']
    metrics={'server_command':cmd,'peak_server_rss_bytes':0,'peak_system_used_bytes':0,'vram':'Medir no Gerenciador de Tarefas; RSS não é VRAM.'}
    stop=threading.Event(); started=time.perf_counter()
    with open(out/'server.log','a',encoding='utf-8') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        def monitor():
            while not stop.wait(.2):
                try:
                    rss=psutil.Process(proc.pid).memory_info().rss
                    metrics['peak_server_rss_bytes']=max(metrics['peak_server_rss_bytes'],rss)
                    metrics['peak_system_used_bytes']=max(metrics['peak_system_used_bytes'],psutil.virtual_memory().used)
                except psutil.Error: pass
        thread=threading.Thread(target=monitor,daemon=True); thread.start()
        try:
            url=f'http://127.0.0.1:{a.port}'
            while True:
                if proc.poll() is not None: raise RuntimeError('Servidor encerrou. Consulte server.log.')
                try:
                    r=requests.get(url+'/health',timeout=2)
                    if r.status_code==200: break
                except requests.RequestException: pass
                if time.perf_counter()-started>a.startup_timeout: raise TimeoutError('Tempo de carga excedido; consulte server.log.')
                time.sleep(.5)
            metrics['load_seconds']=time.perf_counter()-started
            yield url,metrics
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            stop.set(); thread.join(timeout=2)
            metrics['session_seconds']=time.perf_counter()-started
            writej(out/('session_'+str(time.time_ns())+'.json'),metrics)

def post(url,route,payload,timeout):
    import requests
    r=requests.post(url+route,json=payload,timeout=timeout); r.raise_for_status(); return r.json()

def run(a):
    from transformers import AutoTokenizer
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    # Single writer lock. OS unlocks after interruption; no manual stale-lock deletion needed.
    import portalocker
    with portalocker.Lock(str(out/'run.lock'),timeout=0):
        rows,data=pairs(a.data,a.dataset,a.limit,a.seed)
        folder=Path(a.models)/a.model; manifest=readj(folder/'manifest.json')
        if sha(folder/(a.quant+'.gguf'))!=manifest['gguf'][a.quant]['sha256']: raise ValueError('Hash GGUF divergente.')
        for name,expected in manifest.get('identity',{}).get('source_files',{}).items():
            if sha(folder/'hf'/name)!=expected: raise ValueError('Checkpoint/tokenizer alterado: '+name)
        tok=AutoTokenizer.from_pretrained(folder/'hf',local_files_only=True)
        template=tok.chat_template
        if not template: raise ValueError('Checkpoint não contém template de chat.')
        settings={'temperature':0.0,'top_k':1,'top_p':1.0,'min_p':0.0,'typical_p':1.0,'repeat_penalty':1.0,
                  'presence_penalty':0.0,'frequency_penalty':0.0,'seed':a.seed,'n_predict':a.max_tokens,'cache_prompt':False,
                  'stream':False,'stop':[tok.eos_token] if tok.eos_token else []}
        binary=Path(a.server).resolve()
        binary_files={p.name:sha(p) for p in binary.parent.iterdir() if p.is_file() and (p==binary or p.suffix.lower() in ['.dll','.so'])}
        config={'data':data,'model':a.model,'quantization':a.quant,'model_manifest':manifest,'chat_template':template,
                'prompt':PROMPT,'postprocessing':'str.strip somente; raw_output preservado','settings':settings,
                'engine':{'binary_files':binary_files,'version':subprocess.check_output([str(binary),'--version'],stderr=subprocess.STDOUT,text=True),
                          'context':a.context,'threads':a.threads,'gpu_layers':a.gpu_layers},'environment':environment()}
        fingerprint=digest(config); p=out/'metadata.json'
        if p.exists():
            if readj(p)['fingerprint']!=fingerprint: raise ValueError('Execução incompatível. Use outra pasta output; não misture condições.')
        else: writej(p,{**config,'fingerprint':fingerprint})
        pending=[]
        for row in rows:
            f=out/'records'/(row['sentence_id'].replace(':','_')+'.json')
            if f.exists():
                old=readj(f)
                if any(old[k]!=row[k] for k in row): raise ValueError('Registro/alinhamento divergente.')
                if old['status']=='error': pending.append((row,f))
            else: pending.append((row,f))
        if not pending: export(out); print('Completo; nada a gerar.'); return
        try:
            with server(a,out) as (url,resource):
                writej(out/'server_properties.json',__import__('requests').get(url+'/props',timeout=10).json())
                for j,(row,f) in enumerate(pending,1):
                    # reference NEVER enters prompt/tokenizer/request.
                    prompt=tok.apply_chat_template([{'role':'user','content':PROMPT.format(text=row['source'])}],tokenize=False,add_generation_prompt=True)
                    start=time.perf_counter()
                    try:
                        tokens=post(url,'/tokenize',{'content':prompt,'add_special':False,'parse_special':True},a.request_timeout)['tokens']
                        if len(tokens)+a.max_tokens>a.context: raise ValueError('Prompt + limite excede contexto. Nada foi truncado/enviado para geração.')
                        response=post(url,'/completion',{'prompt':tokens,**settings},a.request_timeout)
                        raw=response['content']; text=raw.strip()
                        r={**row,'raw_output':raw,'translation':text,'status':'ok','seconds':time.perf_counter()-start,
                           'rendered_prompt':prompt,'prompt_tokens':len(tokens),'generated_tokens':response.get('tokens_predicted'),
                           'request_settings':settings,'response':response,**quality(text,response)}
                        writej(f,r); export(out)
                        print(f'{j}/{len(pending)} {row["sentence_id"]} {r["seconds"]:.1f}s',flush=True)
                    except Exception as exc:
                        writej(f,{**row,'status':'error','error':str(exc),'seconds':time.perf_counter()-start})
                        export(out); raise  # no silent failure or automatic empty translation substitution
        finally: export(out)
