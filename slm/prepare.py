"""Obtém checkpoints oficiais e deriva três GGUF do mesmo FP16."""
import subprocess,sys
from pathlib import Path
from .core import *

def git(src,*args):
    return subprocess.check_output(['git','-C',str(src),*args],text=True).strip()

def prepare(a):
    from huggingface_hub import HfApi,snapshot_download
    src=Path(a.llama_source).resolve(); converter=src/'convert_hf_to_gguf.py'
    quant=Path(a.quantizer).resolve(); out=Path(a.models)/a.model; out.mkdir(parents=True,exist_ok=True)
    commit=git(src,'rev-parse','HEAD')
    if git(src,'status','--porcelain','--untracked-files=no'): raise ValueError('llama.cpp tem mudanças rastreadas. Use checkout limpo.')
    lock=out/'origin.json'
    if lock.exists():
        origin=readj(lock)
        if a.revision and a.revision!=origin['revision']: raise ValueError('Checkpoint já fixado. Use outra pasta models.')
    else:
        repo=MODELS[a.model]['repo']; revision=HfApi().model_info(repo,revision=a.revision or readj(Path(__file__).resolve().parents[1]/'verified_sources.json')[repo]['revision']).sha
        origin={'repo':repo,'revision':revision,'model':a.model,**MODELS[a.model]}; writej(lock,origin)
    hf=out/'hf'
    snapshot_download(origin['repo'],revision=origin['revision'],local_dir=hf,
        allow_patterns=['config.json','generation_config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','merges.txt','vocab.json','README.md'])
    weights=list(hf.glob('*.safetensors'))
    if not weights: raise ValueError('Nenhum peso safetensors encontrado.')
    identity={'origin':origin,'llama_commit':commit,'converter_sha256':sha(converter),'quantizer_sha256':sha(quant),
              'source_files':{str(p.relative_to(hf)):sha(p) for p in hf.rglob('*') if p.is_file() and '.cache' not in p.parts},
              'conversion_packages':subprocess.check_output([a.converter_python,'-m','pip','freeze'],text=True).splitlines()}
    manifest=out/'manifest.json'
    if manifest.exists():
        old=readj(manifest)
        if old['identity']!=identity: raise ValueError('Conversor/checkpoint/ambiente mudou. Use outra pasta models.')
        for q,x in old['gguf'].items():
            if sha(out/x['file'])!=x['sha256']: raise ValueError('GGUF alterado: '+q)
        print('Modelos já preparados e verificados:',out); return
    # Build temporary files, rename only after successful exit; never quantize a quantized source.
    fp=out/'FP16.gguf'; temp=out/'FP16.partial.gguf'
    cmd=[a.converter_python,str(converter),str(hf),'--outfile',str(temp),'--outtype','f16']
    run_logged(cmd,out/'convert.log'); temp.replace(fp)
    commands=[cmd]
    for q in ['Q8_0','Q4_K_M']:
        temp=out/(q+'.partial.gguf'); cmd=[str(quant),str(fp),str(temp),q]
        run_logged(cmd,out/(q+'.log')); temp.replace(out/(q+'.gguf')); commands.append(cmd)
    inspections={}
    for q,expected in [('FP16',1),('Q8_0',7),('Q4_K_M',15)]:
        raw=subprocess.check_output([a.converter_python,str(Path(__file__).resolve().parents[1]/'inspect_gguf.py'),str(src/'gguf-py'),str(out/(q+'.gguf'))],text=True)
        inspections[q]=__import__('json').loads(raw)
        if inspections[q]['general_file_type']!=expected: raise ValueError('Tipo GGUF inesperado: '+q)
    writej(manifest,{'identity':identity,'commands':commands,'tensor_inspections':inspections,'gguf':{q:{'file':q+'.gguf','sha256':sha(out/(q+'.gguf')),'bytes':(out/(q+'.gguf')).stat().st_size} for q in ['FP16','Q8_0','Q4_K_M']}})
    print('Pronto:',manifest)


def run_logged(cmd,path):
    with open(path,'w',encoding='utf-8') as log:
        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError(f'Conversão/quantização falhou; veja {path}')
    print('Concluído:',path,flush=True)
