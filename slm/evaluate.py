"""Métricas de corpus, BERTScore pareado e cache por lote."""
import time
from pathlib import Path
from .core import *

def evaluate(a):
    import numpy as np
    from sacrebleu.metrics import BLEU,CHRF
    run=Path(a.run); meta,rr=records(run)
    if len(rr)!=meta['data']['n_selected'] or any(r['status']!='ok' for r in rr):
        raise ValueError('Execução incompleta/com erros. Retome geração antes de avaliar; falhas não serão descartadas.')
    hypotheses=[r['translation'] for r in rr]; refs=[r['reference'] for r in rr]
    bleu=BLEU(tokenize='13a',lowercase=False,smooth_method='exp',effective_order=False)
    sent_bleu=BLEU(tokenize='13a',lowercase=False,smooth_method='exp',effective_order=True)
    chrf=CHRF(char_order=6,word_order=0,beta=2,lowercase=False,whitespace=False,eps_smoothing=False)
    corpus_bleu=bleu.corpus_score(hypotheses,[refs]).score
    corpus_chrf=chrf.corpus_score(hypotheses,[refs]).score
    ev={'bleu':str(bleu.get_signature()),'sentence_bleu_effective_order':True,'chrf':str(chrf.get_signature()),
        'bert_mode':a.bert,'environment':environment()}
    scores=[{} for _ in rr]
    if a.bert!='none':
        import torch
        from huggingface_hub import HfApi,snapshot_download
        from transformers import AutoTokenizer,AutoConfig
        from bert_score import BERTScorer
        repo='neuralmind/bert-large-portuguese-cased'
        lock=Path(a.models)/'bertimbau'/'origin.json'
        if lock.exists(): revision=readj(lock)['revision']
        else:
            revision=readj(Path(__file__).resolve().parents[1]/'verified_sources.json')[repo]['revision']; writej(lock,{'repo':repo,'revision':revision})
        directory=snapshot_download(repo,revision=revision,allow_patterns=['config.json','pytorch_model.bin','model.safetensors','tokenizer*','added_tokens.json','vocab.txt','special_tokens_map.json'])
        config=AutoConfig.from_pretrained(directory,local_files_only=True)
        if not 1<=a.layers<=config.num_hidden_layers: raise ValueError('Camada BERT inválida.')
        tokenizer=AutoTokenizer.from_pretrained(directory,use_fast=False,local_files_only=True)
        ev.update({'bert_repo':repo,'bert_revision':revision,'bert_layers':a.layers,'bert_idf':False,
                   'bert_rescaled':a.bert=='rescaled','bert_tokenizer_fast':False,'bert_device':'cpu',
                   'bert_batch_size':a.batch_size,'bert_threads':a.threads,'allow_bert_truncation':a.allow_bert_truncation})
        baseline=None
        if a.bert=='rescaled':
            import pandas as pd
            if not a.baseline or not a.baseline_metadata: raise ValueError('Reescala exige --baseline e --baseline-metadata compatíveis. Consulte METODOLOGIA.md.')
            bm=readj(a.baseline_metadata); baseline=Path(a.baseline).resolve()
            required={'model':repo,'revision':revision,'num_layers':a.layers,'lang':'pt','idf':False,'use_fast_tokenizer':False,'baseline_sha256':sha(baseline)}
            if any(bm.get(k)!=v for k,v in required.items()) or not bm.get('provenance'): raise ValueError('Proveniência/baseline incompatível.')
            table=pd.read_csv(baseline)
            if len(table)<=a.layers or table.shape[1]!=4: raise ValueError('Baseline deve ter 4 colunas: LAYER,P,R,F; linha iloc[num_layers].')
            vals=table.iloc[a.layers].to_numpy(dtype=float)
            if vals[0]!=a.layers or not np.isfinite(vals).all() or np.any(vals[1:]>=1): raise ValueError('Linha de baseline inválida.')
            ev['baseline']=bm
        for i,(h,r) in enumerate(zip(hypotheses,refs)):
            lens=[len(tokenizer.encode(x,add_special_tokens=True,truncation=False)) for x in [h,r]]
            truncated=max(lens)>config.max_position_embeddings
            scores[i].update({'bert_hyp_tokens':lens[0],'bert_ref_tokens':lens[1],'bert_truncated':truncated})
        if any(s['bert_truncated'] for s in scores) and not a.allow_bert_truncation:
            raise ValueError('Texto excede limite BERT. Reavalie com --allow-bert-truncation para aceitar e registrar truncamento, sem excluir frases.')
        torch.set_num_threads(a.threads); torch.manual_seed(42)
        scorer=BERTScorer(model_type=directory,num_layers=a.layers,lang='pt',idf=False,device='cpu',
                         rescale_with_baseline=a.bert=='rescaled',baseline_path=str(baseline) if baseline else None,
                         use_fast_tokenizer=False,batch_size=a.batch_size,nthreads=a.threads)
        scorer._tokenizer.model_max_length = int(config.max_position_embeddings)
        scorer._tokenizer.truncation_side = "right"
        ev["bert_max_length"] = int(config.max_position_embeddings)
        ev["bert_truncation_side"] = "right"
        ev['bert_hash']=scorer.hash
        # hash from scorer includes local path: canonical evaluator signature excludes that path.
    evkey=digest({k:v for k,v in ev.items() if k!='bert_hash'})
    dest=run/'evaluations'/evkey[:12]; dest.mkdir(parents=True,exist_ok=True)
    input_hash=digest([{'id':r['sentence_id'],'h':r['translation'],'r':r['reference']} for r in rr])
    writej(dest/'evaluation.json',{'signature':evkey,'input_sha256':input_hash,**ev})
    started=time.perf_counter()
    if a.bert!='none':
        for start in range(0,len(rr),a.batch_size):
            stop=min(start+a.batch_size,len(rr)); cache=dest/'cache'/f'{start:05d}.json'
            if cache.exists():
                entry=readj(cache)
                if entry['input_sha256']!=input_hash: raise ValueError('Traduções mudaram; remova a pasta evaluations correspondente para recalcular.')
                values=entry['values']
            else:
                P,R,F=scorer.score(hypotheses[start:stop],refs[start:stop],batch_size=a.batch_size)
                values=[{'bert_precision':float(p),'bert_recall':float(r),'bert_f1':float(f)} for p,r,f in zip(P,R,F)]
                writej(cache,{'input_sha256':input_hash,'values':values})
            for i,v in enumerate(values,start): scores[i].update(v)
            print(f'BERTScore {stop}/{len(rr)}',flush=True)
    result=[]
    for row,s,h,r in zip(rr,scores,hypotheses,refs):
        result.append({'sentence_id':row['sentence_id'],'source':row['source'],'reference':r,'translation':h,
                       'sentence_bleu':sent_bleu.sentence_score(h,[r]).score,'sentence_chrf':chrf.sentence_score(h,[r]).score,**s,
                       **{k:row[k] for k in ['empty','truncated','suspect_language','extra_explanation']}})
    csvout(dest/'sentence_metrics.csv',result)
    mean_seconds=float(np.mean([r['seconds'] for r in rr]))
    summary={'dataset':meta['data']['dataset'],'model':meta['model'],'quantization':meta['quantization'],'n':len(rr),
             'bleu_corpus':corpus_bleu,'chrf_corpus':corpus_chrf,'bert_f1_mean':float(np.mean([s['bert_f1'] for s in scores])) if a.bert!='none' else None,
             'bert_mode':a.bert,'mean_generation_seconds':mean_seconds,'estimated_full_generation_seconds':mean_seconds*meta['data']['total'],
             'evaluation_this_call_seconds':time.perf_counter()-started,
             **{k+'_count':sum(bool(r[k]) for r in rr) for k in ['empty','truncated','suspect_language','extra_explanation']},
             'bert_truncated_count':sum(bool(s.get('bert_truncated')) for s in scores),'evaluation_signature':evkey,'run_fingerprint':meta['fingerprint']}
    csvout(dest/'summary.csv',[summary]); writej(dest/'summary.json',summary)
    print('Métricas:',dest)
