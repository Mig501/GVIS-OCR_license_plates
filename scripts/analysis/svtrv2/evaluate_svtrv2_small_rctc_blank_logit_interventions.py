#!/usr/bin/env python3
"""SVTRv2-Small: intervenciones de inferencia en los logits blank de RCTC.

Ubicacion: scripts/analysis/svtrv2/evaluate_svtrv2_small_rctc_blank_logit_interventions.py
Ejecucion: task GPU GVIS, sin argumentos.

Usa el checkpoint oficial congelado, las IMAGENES ORIGINALES y la misma
inferencia por lotes que reprodujo las referencias GTC/RCTC. No modifica
pesos, no entrena, no cambia pixels, no usa ground truth en las politicas.
Reutiliza (en esta misma carpeta):
    analyze_svtrv2_small_gtc_decoder.py
    evaluate_svtrv2_small_gtc_rctc_lrlpr26.py
    analyze_svtrv2_small_rctc_blank_alignment.py

Los datasets ELPD V17 y LRLPR-26 val ya han influido en el desarrollo;
los resultados de esta comparacion son EXPLORATORIOS. No se toca el test
reservado de LRLPR-26.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import analyze_svtrv2_small_rctc_blank_alignment as diag
import evaluate_svtrv2_small_gtc_rctc_lrlpr26 as external

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
OUT = PROJECT / 'results/analysis/SVTRv2/intervenciones_rctc_blank'
ZIP = OUT.parent / 'SVTRv2_Small_Intervenciones_Logits_RCTC_Blank.zip'

# Parametros FIJADOS antes de consultar los resultados de esta prueba.
# Los valores son intensidades en unidades de logits, no umbrales de GT.
GLOBAL_BIASES = (0.50, 1.00, 2.00)
ADAPTIVE_BIASES = (2.00, 4.00, 6.00)
VARIANTS = ('original',) + tuple('global_%.2f' % v for v in GLOBAL_BIASES) + tuple('adaptativo_%.2f' % v for v in ADAPTIVE_BIASES)
FIELDNAMES = ('dataset','image_path','track_id','scenario','formato','cohorte_alemana','gt',
              'variante','prediccion','prediccion_original','exact_match','distancia_edicion',
              'tipo_error','tipo_error_original','corregida','perjudicada','mejora_distancia',
              'empeora_distancia','insercion_corregida','insercion_nueva','omision_nueva',
              'pasos_ctc_modificados','max_sesgo_blank')


def pct(a, b):
    return round(100.0*a/b, 5) if b else None


def ctc_decode_logits(logits, characters, torch):
    """CTC greedy: colapsar duplicados contiguos ANTES de retirar blank (id=0)."""
    if logits.ndim != 2 or logits.shape[1] != len(characters):
        raise ValueError(f'Logits [T,V] inconsistentes: {tuple(logits.shape)}')
    ids = torch.argmax(logits, dim=-1).tolist()
    tokens=[]
    last=None
    for x in ids:
        if x != last and x != 0:
            tokens.append(characters[x])
        last=x
    raw=''.join(tokens)
    return raw, base.normalize(raw)


def runs_with_peak(logits, torch):
    """Rachas greedy originales; describe SOLO emisiones, no GT."""
    probs=logits.softmax(-1)
    ids=logits.argmax(-1).tolist()
    runs=[]
    t=0
    while t<len(ids):
        stop=t+1
        while stop<len(ids) and ids[stop]==ids[t]:
            stop+=1
        idx=ids[t]
        if idx != 0:
            peak=max(range(t,stop),key=lambda j:float(probs[j,idx]))
            v=probs[peak]
            conf=float(v[idx])
            pblank=float(v[0])
            h=float(-(v*v.clamp_min(1e-12).log()).sum())
            runs.append((t,stop,conf,pblank,h,idx))
        t=stop
    return runs


def adaptive_gates(logits, torch):
    """Señal por racha basada SOLO en distribuciones CTC originales.

    - Contraste: una emision con menos respaldo que sus vecinas.
    - Blank: evidencia de que podria NO emitirse un caracter.
    - Entropia: incertidumbre sobre la clase elegida.

    Toda la racha recibe el MISMO coeficiente. Se preserva el flujo interno
    del modelo original y no se utiliza ninguna anotacion para decidir.
    """
    if logits.ndim!=2 or not torch.isfinite(logits).all():
        raise ValueError('Logits invalidos')
    weights=torch.zeros((len(logits),),dtype=torch.float32)
    runs=runs_with_peak(logits,torch)
    import math
    entropy_reference=math.log(logits.shape[1])
    for i,(start,stop,conf,pblank,h,idx) in enumerate(runs):
        neighbors=[runs[k][2] for k in (i-1,i+1) if 0<=k<len(runs)]
        if not neighbors:
            continue
        neighbor_conf=sum(neighbors)/len(neighbors)
        weak_relative=max(0.0,min(1.0,(neighbor_conf-conf)/max(neighbor_conf,1e-8)))
        blank_support=max(0.0,min(1.0,pblank/0.20))
        uncertainty=max(0.0,min(1.0,(h/entropy_reference)/0.40))
        gate=weak_relative*blank_support*uncertainty
        weights[start:stop]=gate
    return weights


def get_all_variants(logits,characters,torch):
    """Decodifica 7 variantes sin una nueva inferencia ni consultar el GT."""
    if logits.ndim!=2 or not torch.isfinite(logits).all():
        raise ValueError('Logits RCTC no finitos o de dimensiones invalidas')
    _,ref=ctc_decode_logits(logits,characters,torch)
    gates=adaptive_gates(logits,torch)
    outputs={'original': (ref,0,0.)}
    for strength in GLOBAL_BIASES:
        modified=logits.clone()
        modified[:,0]+=strength
        _,pred=ctc_decode_logits(modified,characters,torch)
        outputs['global_%.2f'%strength]=(pred,int((modified.argmax(-1)!=logits.argmax(-1)).sum()),strength)
    for strength in ADAPTIVE_BIASES:
        modified=logits.clone()
        modified[:,0]+=strength*gates
        _,pred=ctc_decode_logits(modified,characters,torch)
        outputs['adaptativo_%.2f'%strength]=(pred,int((modified.argmax(-1)!=logits.argmax(-1)).sum()),float((strength*gates).max()))
    return outputs, gates


def stats(rows,scope='global'):
    n=len(rows)
    exact=sum(r['exact_match'] for r in rows)
    chars=sum(len(r['gt']) for r in rows)
    edits=sum(r['distancia_edicion'] for r in rows)
    counter=Counter(r['tipo_error'] for r in rows)
    return {'grupo':scope,'imagenes':n,'correctas':exact,'EM_percent':pct(exact,n),
            'CER_percent':pct(edits,chars),'ediciones':edits,'caracteres_gt':chars,
            'inserciones_puras':counter['insercion_pura'],'omisiones_puras':counter['omision_pura'],
            'corregidas':sum(r['corregida'] for r in rows),
            'perjudicadas':sum(r['perjudicada'] for r in rows),
            'inserciones_originales_corregidas':sum(r['insercion_corregida'] for r in rows),
            'inserciones_nuevas':sum(r['insercion_nueva'] for r in rows),
            'omisiones_nuevas':sum(r['omision_nueva'] for r in rows)}


def bootstrap_delta(pairs, seed=42, samples=600):
    """Bootstrap DESCRIPTIVO agrupado por GT, manteniendo las cinco vistas.

    pairs: lista {gt, corrected_baseline, corrected_modified, dist_base, dist_mod}
    GT repeated in different tracks stays in the same group.
    """
    import random
    rng=random.Random(seed)
    groups=defaultdict(list)
    for r in pairs:
        groups[r['gt']].append(r)
    grouped=list(groups.values())
    if len(grouped)<10:
        return {'ci95_em_pp':None,'ci95_cer_pp':None,'grupos_gt':len(grouped)}
    arr=[]
    for group in grouped:
        arr.append((len(group),
                    sum(r['mod_exact']-r['base_exact'] for r in group),
                    sum(r['mod_edits']-r['base_edits'] for r in group),
                    sum(len(r['gt']) for r in group)))
    em=[];cer=[]
    for _ in range(samples):
        take=[arr[rng.randrange(len(arr))] for j in range(len(arr))]
        n=sum(x[0] for x in take);char=sum(x[3] for x in take)
        em.append(100*sum(x[1] for x in take)/n)
        cer.append(100*sum(x[2] for x in take)/char)
    em.sort();cer.sort()
    return {'ci95_em_pp':[round(em[int(.025*(samples-1))],4),round(em[int(.975*(samples-1))],4)],
            'ci95_cer_pp':[round(cer[int(.025*(samples-1))],4),round(cer[int(.975*(samples-1))],4)],
            'grupos_gt':len(grouped),'iteraciones':samples}


def make_figures(summary_rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    for dataset in ('ELPD','LRLPR-26'):
        relevant={(r['variante']):r for r in summary_rows if r['dataset']==dataset and r['grupo']=='global'}
        if set(relevant)!=set(VARIANTS):
            raise RuntimeError(f'Faltan variantes para {dataset}')
        ref=relevant['original']
        fig,ax=plt.subplots(figsize=(11,4.7))
        names=list(VARIANTS[1:]);vals=[relevant[n]['EM_percent']-ref['EM_percent'] for n in names]
        ax.bar(names,vals)
        ax.axhline(0,color='black',linewidth=1)
        ax.set_xticks(range(len(names)),names,rotation=35,ha='right')
        ax.set_title('Cambio de Exact Match frente a RCTC original - '+dataset)
        ax.set_ylabel('Diferencia en puntos porcentuales')
        fig.tight_layout();fig.savefig(out/f'variacion_em_{dataset.replace("-","_")}.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(11,4.7))
        a=[relevant[n]['corregidas'] for n in names]
        b=[relevant[n]['perjudicadas'] for n in names]
        xx=list(range(len(names)))
        ax.bar([i-0.18 for i in xx],a,width=.35,label='Errores corregidos')
        ax.bar([i+0.18 for i in xx],b,width=.35,label='Aciertos perjudicados')
        ax.set_xticks(xx,names,rotation=35,ha='right')
        ax.set_title('Beneficio y riesgo de intervenir logits blank - '+dataset)
        ax.legend();ax.set_ylabel('Imágenes')
        fig.tight_layout();fig.savefig(out/f'corregidas_perjudicadas_{dataset.replace("-","_")}.png',dpi=150);plt.close(fig)


def main():
    started=time.perf_counter()
    print('=== SVTRv2-SMALL / INTERVENCIONES INTERNAS RCTC-BLANK ===',flush=True)
    print('[RESTRICCIONES] Sin entrenamiento, pesos originales, imagenes originales; test reservado NO usado',flush=True)
    print('[VARIANTES]', ', '.join(VARIANTS),flush=True)
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'No sobrescribir salidas anteriores: {OUT}')
    if ZIP.exists():
        raise FileExistsError(f'ZIP existente: {ZIP}')
    import matplotlib
    matplotlib.use('Agg')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Se requiere GPU para inferencia OpenOCR')
    if base.git_commit(base.OPENOCR)!=base.EXPECTED_COMMIT:
        raise RuntimeError('OpenOCR checkout diferente; detener')
    if base.digest(base.WEIGHTS)!=base.EXPECTED_SHA:
        raise RuntimeError('Checkpoint diferente; detener')
    for path in (base.V17,base.BASELINE,diag.ELPD_REFERENCE,diag.LRLPR_REFERENCE):
        if not path.is_file():raise FileNotFoundError(path)
    v17,historical,elpd_ref,lrlpr_manifest,lrlpr_ref=diag.read_references()
    OUT.mkdir(parents=True,exist_ok=True)
    recog,(_smtr_name,smtr),torch=base.load_model()
    gtc,rctc,decoder=diag.load_ctc_decoder_and_modules(recog)
    print('[GPU]',torch.cuda.get_device_name(0),flush=True)
    print('[ELPD] Reproduccion original con 735 imagenes en lotes de 8',flush=True)
    elpd_data=diag.run_elpd(recog,smtr,gtc,rctc,decoder,torch,v17,historical)
    print('[LRLPR] 10000 HR val; recogida de logits originales',flush=True)
    lrlpr_data=diag.run_lrlpr(recog,gtc,rctc,decoder,torch,lrlpr_manifest)
    print('[VALIDACION] Verificando coincidencia GTC/RCTC con las referencias...',flush=True)
    for path,ref in elpd_ref.items():
        raw_gtc,raw_ctc,prob,logit=elpd_data[path]
        if base.normalize(raw_gtc)!=ref['gtc'] or base.normalize(raw_ctc)!=ref['rctc']:
            raise RuntimeError(f'ELPD baseline discrepante: {path}')
        raw,pred=ctc_decode_logits(logit,decoder.character,torch)
        if pred!=ref['rctc']:
            raise RuntimeError(f'ELPD greedy no reproduce OpenOCR: {path}')
    for path,ref in lrlpr_ref.items():
        raw_gtc,raw_ctc,prob,logit=lrlpr_data[path]
        if base.normalize(raw_gtc)!=ref['gtc'] or base.normalize(raw_ctc)!=ref['rctc']:
            raise RuntimeError(f'LRLPR baseline discrepante: {path}')
        raw,pred=ctc_decode_logits(logit,decoder.character,torch)
        if pred!=ref['rctc']:
            raise RuntimeError(f'LRLPR greedy no reproduce OpenOCR: {path}')
    print('[BASELINE] ELPD 733/733; LRLPR 10000/10000; CTC greedy identico',flush=True)
    # Restriccion fuerte: las estrategias SOLO reciben los logits y el diccionario,
    # nunca GT, formato, pais, puntuaciones ni etiquetas de insercion.
    german={base.pathkey(p):grupo for ident,p,grupo,nivel in base.COHORT if nivel=='confirmado'}
    manifest={r['image_path']:r for r in lrlpr_manifest}
    agg=defaultdict(list); pairs=defaultdict(list);examples=[];gate_data=defaultdict(list)
    row_count=0
    with (OUT/'predicciones_intervenidas.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDNAMES);writer.writeheader()
        for dataset,paths,reference,extracted in (
                ('ELPD',sorted(v17),elpd_ref,elpd_data),
                ('LRLPR-26',[r['image_path'] for r in lrlpr_manifest],lrlpr_ref,lrlpr_data)):
            for i,path in enumerate(paths,1):
                ref=reference[path]
                gt=(base.normalize(v17[path]['ground_truth']) if dataset=='ELPD' else ref['gt'])
                _gtc,_ctc,prob,logits=extracted[path]
                baseline=ref['rctc']
                track,scenario,layout=('','','') if dataset=='ELPD' else (manifest[path]['_track'],manifest[path]['_scenario'],manifest[path]['_layout'])
                cohort=german.get(path,'') if dataset=='ELPD' else ''
                predictions,gates=get_all_variants(logits,decoder.character,torch)
                original_dist=base.edit_distance(gt,baseline)
                original_type=base.error_type(gt,baseline)
                if predictions['original'][0]!=baseline:
                    raise RuntimeError('Error de consistencia greedy en '+path)
                if dataset=='ELPD' and cohort:
                    gate_data[cohort].append({'path':path,'peso_maximo':round(float(gates.max()),6),'peso_medio':round(float(gates.mean()),6)})
                for name in VARIANTS:
                    prediction,n_steps,max_bias=predictions[name]
                    dist=base.edit_distance(gt,prediction)
                    kind=base.error_type(gt,prediction)
                    r={'dataset':dataset,'image_path':path,'track_id':track,'scenario':scenario,'formato':layout,
                       'cohorte_alemana':cohort,'gt':gt,'variante':name,
                       'prediccion':prediction,'prediccion_original':baseline,
                       'exact_match':int(prediction==gt),'distancia_edicion':dist,
                       'tipo_error':kind,'tipo_error_original':original_type,
                       'corregida':int(original_dist>0 and dist==0),
                       'perjudicada':int(original_dist==0 and dist>0),
                       'mejora_distancia':int(dist<original_dist),'empeora_distancia':int(dist>original_dist),
                       'insercion_corregida':int(original_type=='insercion_pura' and dist==0),
                       'insercion_nueva':int(original_type!='insercion_pura' and kind=='insercion_pura'),
                       'omision_nueva':int(original_type!='omision_pura' and kind=='omision_pura'),
                       'pasos_ctc_modificados':n_steps,'max_sesgo_blank':round(max_bias,6)}
                    writer.writerow(r);row_count+=1
                    agg[(dataset,name,'global')].append(r)
                    if dataset=='LRLPR-26':
                        agg[(dataset,name,scenario+'/'+layout)].append(r)
                    elif cohort:
                        agg[(dataset,name,'aleman_'+cohort)].append(r)
                        examples.append(r)
                    pairs[(dataset,name)].append({'gt':gt,'base_exact':int(original_dist==0),
                                                  'mod_exact':int(dist==0),'base_edits':original_dist,'mod_edits':dist})
                if i%1000==0 or i==len(paths):
                    f.flush()
                    print(f'[PROGRESO] {dataset} {i}/{len(paths)} · {time.perf_counter()-started:.1f} s',flush=True)
    if row_count!=10733*len(VARIANTS):
        raise RuntimeError('Numero de predicciones incompleto')
    summary_rows=[]
    for (dataset,name,scope),items in sorted(agg.items()):
        summary_rows.append({'dataset':dataset,'variante':name,**stats(items,scope)})
    base.write_csv(OUT/'metricas_por_variante_y_formato.csv',summary_rows,list(summary_rows[0]))
    ordered=[{'dataset':ds,'variante':v,**bootstrap_delta(pairs[(ds,v)])}
             for ds in ('ELPD','LRLPR-26') for v in VARIANTS if v!='original']
    base.write_csv(OUT/'bootstrap_por_gt.csv',ordered,list(ordered[0]))
    base.write_csv(OUT/'cohorte_alemana.csv',examples,list(examples[0]))
    make_figures(summary_rows,OUT/'visuales')
    quick=[]
    for ds in ('ELPD','LRLPR-26'):
        rows={r['variante']:r for r in summary_rows if r['dataset']==ds and r['grupo']=='global'}
        base_row=rows['original']
        for variant in VARIANTS[1:]:
            r=rows[variant]
            quick.append({'dataset':ds,'variante':variant,
                          'EM':r['EM_percent'],'CER':r['CER_percent'],
                          'delta_EM_pp':round(r['EM_percent']-base_row['EM_percent'],4),
                          'delta_CER_pp':round(r['CER_percent']-base_row['CER_percent'],4),
                          'corregidas':r['corregidas'],'perjudicadas':r['perjudicadas'],
                          'inserciones_corregidas':r['inserciones_originales_corregidas'],
                          'inserciones_nuevas':r['inserciones_nuevas'],
                          'omisiones_nuevas':r['omisiones_nuevas']})
    base.write_csv(OUT/'resumen_comparativo.csv',quick,list(quick[0]))
    info={
      'modelo':'SVTRv2-Small RCTC; checkpoint original, eval',
      'experimento':'sesgo global vs adaptativo de logit blank antes de CTC greedy',
      'variantes':list(VARIANTS),
      'formula_adaptativa':{
        'peso': 'contraste_relativo_entre_racha_y_vecinos * min(1,pblank_pico/0.20) * min(1,(entropia_pico/log(V))/0.40)',
        'contraste': 'max(0,(media_confianza_pico_vecinos - confianza_pico)/media_confianza_pico_vecinos)',
        'aplicacion':'sumar lambda*peso al logit blank en todos los pasos de la racha greedy original',
      },
      'comparacion':quick,
      'bootstrap_por_gt':ordered,
      'verificacion_reproduccion':{'ELPD':733,'LRLPR-26':10000},
      'pesos_modificados':False,'imagenes_modificadas':False,'entrenamiento':False,
      'test_reservado_usado':False,
      'limitaciones':[
        'Son intervenciones exploratorias en datasets usados para formular las hipotesis.',
        'Las 5 vistas por track de LRLPR-26 no son observaciones independientes; bootstrap agrupado por GT.',
        'ELPD tiene solo cinco inserciones internas alemanas confirmadas.',
        'Los GT de LRLPR-26 estan sin auditar exhaustivamente.',
        'El sesgo de blank puede eliminar caracteres legitimos y alterar colapsos CTC/repeticiones.',
        'Un cambio de logit no demuestra que la fuente del error sea blank o el clasificador.',
        'Las variantes utilizan solo logits originales, no ground truth ni formato del pais.',
      ],'segundos':round(time.perf_counter()-started,2),
      'fuentes':{'checkpoint_sha256':base.digest(base.WEIGHTS),
                 'openocr_commit':base.git_commit(base.OPENOCR),
                 'v17_sha256':base.digest(base.V17),
                 'elpd_referencia_sha256':base.digest(diag.ELPD_REFERENCE),
                 'lrlpr_referencia_sha256':base.digest(diag.LRLPR_REFERENCE)}
    }
    (OUT/'resumen.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    report=['# SVTRv2-Small | Intervenciones internas RCTC / blank','',
        '## Protocolo','Mismo checkpoint oficial; imágenes originales; sin ajuste de pesos, sin entrenamiento.',
        'Una inferencia por dataset y seis políticas de inferencia de logits con intensidades predefinidas.',
        'La modificación ocurre en logits RCTC antes de decodificación greedy, no sobre imagen o GT.',
        'ELPD y val LRLPR-26 ya usados para hipótesis: **resultado exploratorio**, no test final.','',
        '## Métricas (variación frente a RCTC original)','',
        '| Dataset | Variante | Delta EM (pp) | Delta CER (pp) | Corregidas | Perjudicadas | Inserciones puras corregidas | Omisiones nuevas |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in quick:
        report.append(f"| {r['dataset']} | {r['variante']} | {r['delta_EM_pp']:+.4f} | {r['delta_CER_pp']:+.4f} | "
                      f"{r['corregidas']} | {r['perjudicadas']} | {r['inserciones_corregidas']} | {r['omisiones_nuevas']} |")
    report.extend(['','## Criterio de interpretación',
       'Exigir mejora conjunta de EM y CER en ambos datasets y revisar el coste en omisiones, inserciones nuevas y controles alemanes.',
       'Si las ganancias no se sostienen, no justificar mecanismos más complejos ni seleccionar el resultado por ejemplos favorables.',
       'Los intervalos bootstrap son descriptivos; no acreditan generalización independiente.',
       'El test reservado LRLPR-26 no se ha consultado.',''])
    (OUT/'informe.md').write_text('\n'.join(report),encoding='utf-8')
    hashes=[]
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.name!='SHA256SUMS.txt':
            hashes.append(base.digest(p)+'  '+p.relative_to(OUT).as_posix())
    (OUT/'SHA256SUMS.txt').write_text('\n'.join(hashes)+'\n',encoding='utf-8')
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():archive.write(p,arcname=OUT.name+'/'+p.relative_to(OUT).as_posix())
    print(f'[FIN] Imagenes=10733; predicciones={row_count}; ZIP={ZIP}',flush=True)


if __name__=='__main__':
    main()
