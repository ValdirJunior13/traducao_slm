"""Testes por frase; conjuntos estritamente iguais, sem interseção silenciosa."""
from itertools import combinations
from pathlib import Path
from .core import *

def holm(p):
    import numpy as np
    p=np.asarray(p,float); order=np.argsort(p); result=np.empty(len(p)); previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,min(1.,(len(p)-rank)*p[i])); result[i]=previous
    return result

def effects(d):
    import numpy as np
    from scipy.stats import rankdata
    # Round paired differences before both Wilcoxon and ranking; declared numerical tie policy.
    d=np.round(np.asarray(d,float),12); nonzero=d[d!=0]
    ranks=rankdata(abs(nonzero),method='average')
    positive=float(ranks[nonzero>0].sum()); negative=float(ranks[nonzero<0].sum())
    rb=(positive-negative)/(positive+negative) if positive+negative else 0.
    return {'mean_difference':float(d.mean()),'median_difference':float(np.median(d)),
            'wins':int((d>0).sum()),'ties':int((d==0).sum()),'losses':int((d<0).sum()),
            'paired_rank_biserial':rb,'paired_win_difference':float(((d>0).sum()-(d<0).sum())/len(d))}

def compare(a):
    import numpy as np,pandas as pd
    from scipy.stats import friedmanchisquare,wilcoxon,shapiro
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if len(a.evaluations)<2: raise ValueError('Forneça pelo menos 2 avaliações.')
    dirs=[Path(p) for p in a.evaluations]
    metas=[readj(p.parent.parent/'metadata.json') for p in dirs]
    evals=[readj(p/'evaluation.json') for p in dirs]
    tables=[pd.read_csv(p/'sentence_metrics.csv',keep_default_na=False) for p in dirs]
    summaries=[readj(p/'summary.json') for p in dirs]
    for m,e in zip(metas[1:],evals[1:]):
        if m['data']!=metas[0]['data']: raise ValueError('Datasets/seleções diferentes; pareamento recusado.')
        if any(m[k]!=metas[0][k] for k in ['prompt','settings','postprocessing','chat_template','engine','environment']): raise ValueError('Condições de geração diferentes; comparação recusada.')
        if e['signature']!=evals[0]['signature']: raise ValueError('Avaliadores diferentes; comparação recusada.')
    if a.factor=='quantization':
        origin=metas[0]['model_manifest']['identity']
        if any(m['model_manifest']['identity']!=origin for m in metas): raise ValueError('Quantização exige mesmo checkpoint e conversor.')
        if len({m['quantization'] for m in metas})!=len(metas): raise ValueError('Precisões duplicadas.')
    else:
        if len({m['quantization'] for m in metas})!=1 or len({m['model'] for m in metas})!=len(metas): raise ValueError('Tamanho exige mesma precisão e tamanhos distintos.')
        if any(m['model'] not in MODELS for m in metas): raise ValueError('Comparação de tamanho limitada à família SmolLM2.')
    ids=metas[0]['data']['ids']
    for i,t in enumerate(tables):
        if t.sentence_id.duplicated().any() or set(t.sentence_id)!=set(ids): raise ValueError('IDs ausentes/duplicados.')
        tables[i]=t.set_index('sentence_id').loc[ids]
    for t in tables[1:]:
        if not t[['source','reference']].equals(tables[0][['source','reference']]): raise ValueError('Textos desalinhados.')
    labels=[m['model']+' '+m['quantization'] for m in metas]; out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if len(ids)<10: raise ValueError('Menos de 10 pares: use dados suficientes para os testes assintóticos.')
    omnibus=[]; comparisons=[]; normality=[]
    metrics=a.metrics
    for metric in metrics:
        arrays=[pd.to_numeric(t[metric],errors='raise').to_numpy(float) for t in tables]
        if not np.isfinite(arrays).all(): raise ValueError('Métrica não finita.')
        n=len(ids); k=len(arrays); pglobal=None
        if k>=3:
            if np.all(np.ptp(np.array(arrays),axis=0)==0): stat,pglobal=0.,1.
            else: stat,pglobal=map(float,friedmanchisquare(*arrays))
            omnibus.append({'metric':metric,'test':'Friedman','n':n,'k':k,'statistic':stat,'p_value':pglobal,'alpha':a.alpha})
        else: omnibus.append({'metric':metric,'test':'not_applicable_two_conditions','n':n,'k':k})
        for label,x in zip(labels,arrays):
            # Stable diagnostic subset, never changes inferential sample.
            x=x[:5000]
            if np.ptp(x)==0: statistic,pvalue=None,None
            else: statistic,pvalue=map(float,shapiro(x))
            normality.append({'metric':metric,'configuration':label,'n':len(x),'W':statistic,'p_value':pvalue,'constant':bool(np.ptp(x)==0)})
        eligible=k==2 or pglobal<a.alpha
        rows=[]
        for i,j in combinations(range(k),2):
            d=np.round(arrays[i]-arrays[j],12); eff=effects(d)
            if eligible:
                if not np.any(d): statistic,pvalue=0.,1.
                else: statistic,pvalue=map(float,wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='approx',correction=False))
            else: statistic,pvalue=None,None
            rows.append({'metric':metric,'A':labels[i],'B':labels[j],'n':n,'W':statistic,'p_value':pvalue,
                         'posthoc_executed':eligible,'reason':'eligible' if eligible else 'Friedman não significativo',**eff})
        if eligible:
            for r,p in zip(rows,holm([r['p_value'] for r in rows])): r.update({'p_holm':float(p),'reject_holm':bool(p<a.alpha)})
        comparisons+=rows
    csvout(out/'friedman.csv',omnibus); csvout(out/'wilcoxon_holm_effects.csv',comparisons); csvout(out/'shapiro.csv',normality)
    csvout(out/'configurations.csv',summaries)
    writej(out/'analysis.json',{'factor':a.factor,'metrics':metrics,'alpha':a.alpha,'evaluations':[str(p.resolve()) for p in dirs],
            'holm_family':'Todos os pares dentro de cada métrica e desta chamada/dataset; métricas distintas não corrigidas conjuntamente.',
            'primary_metric':'bert_f1; BLEU/chrF por frase são análises secundárias exploratórias.',
            'effect':'rank-biserial pareado e diferença de vitórias; NÃO equivalem ao Cliff delta não definido do artigo.',
            'ties':'Diferenças arredondadas a 12 casas; zeros excluídos de Wilcoxon e rank-biserial; ranks médios.',
            'n':len(ids),'environment':environment(),'pilot_warning':len(ids)<metas[0]['data']['total']})
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    for ax,key,title in zip(axes,['bleu_corpus','chrf_corpus','bert_f1_mean'],['BLEU de corpus','chrF de corpus','BERTScore F1 médio']):
        values=[s.get(key) for s in summaries]
        if all(v is not None for v in values):
            ax.bar(labels,values,color=['#1f6e8c','#2e9c95','#85b89b']*(len(labels)//3+1)); ax.set_ylabel(title)
        else: ax.text(.5,.5,'Não calculado',ha='center')
        ax.set_title(title); ax.tick_params(axis='x',rotation=35); ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'{metas[0]["data"]["dataset"]} | n={len(ids)} | {a.factor}'); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=180); plt.close(fig)
    print('Comparação:',out)
