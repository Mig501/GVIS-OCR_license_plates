#!/usr/bin/env python3
"""SVTRv2-Small / atribucion temporal de la intervencion RCTC blank congelada.

Sin argumentos. No entrena, no modifica pesos ni imagenes, no consulta el test reservado.
Compara retrospectivamente 190 inserciones corregidas con 100 aciertos perjudicados
(99 omisiones, 1 insercion) y controles correctos estables, en la nueva validacion.

IMPORTANTE: Los GT se usan solo para etiquetar efectos a posteriori.
NO se ajustan coeficientes, reglas ni umbrales sobre esta validacion.

Reutiliza exactamente:
  analyze_svtrv2_small_gtc_decoder.py
  analyze_svtrv2_small_rctc_blank_alignment.py
  evaluate_svtrv2_small_gtc_rctc_lrlpr26.py
  evaluate_svtrv2_small_rctc_blank_logit_interventions.py
  validate_svtrv2_small_rctc_adaptive_blank_frozen.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import inspect
import json
from pathlib import Path
import random
import statistics
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import analyze_svtrv2_small_rctc_blank_alignment as diag
import evaluate_svtrv2_small_rctc_blank_logit_interventions as previous
import validate_svtrv2_small_rctc_adaptive_blank_frozen as frozen

PROJECT=Path('/home/miguel.sanchez/ocr_matriculas')
OUT=PROJECT/'results/analysis/SVTRv2/LRLPR-26/atribucion_temporal_rctc_blank'
ZIP=OUT.parent/'SVTRv2_Small_LRLPR26_Atribucion_Temporal_Blank.zip'
FROZEN_PRED=frozen.OUT/'predicciones_validacion.csv'
EXPECTED_PRED_SHA256='5bb2dd278bafedfa70246d2382de7e0524b602eaf9cf0a29e63fb142ccc96186'
EXPECTED_GATE_SHA256='310b07de70f558226ede7f5c0c654c1a6a478e793a391daef61c42dc976cfaa3'
LAMBDA=2.0
EXPECTED_N=10000
# Controles no usados para seleccionar ni ajustar la intervencion.
CONTROL_PER_STRATUM=50


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def median(rows,field):
    vals=[float(r[field]) for r in rows if r.get(field) not in ('',None)]
    return round(statistics.median(vals),7) if vals else None


def unique_deleted_index(before,after):
    """Posicion normalizada suprimida si hay EXACTAMENTE una eliminacion posible.

    No presupone que todas las diferencias CTC son eliminaciones: un blank
    puede partir rachas y crear duplicados en la salida. None=ambiguo/no aplica.
    """
    if len(before)!=len(after)+1:
        return None
    possible=[i for i in range(len(before)) if before[:i]+before[i+1:]==after]
    return possible[0] if len(possible)==1 else None


def group_of(row):
    if row['insercion_corregida']=='1':
        return 'insercion_corregida'
    if row['acierto_perjudicado']=='1':
        return ('acierto_a_omision' if row['tipo_adaptativo']=='omision_pura'
                else 'acierto_a_otro_error')
    if row['exacta_original']=='1' and row['exacta_adaptativo']=='1':
        return 'control_correcto_estable'
    return 'otros'


def select_cases(rows):
    selected={}
    for r in rows:
        label=group_of(r)
        if label in ('insercion_corregida','acierto_a_omision','acierto_a_otro_error'):
            selected[r['image_path']]=label
    stable=defaultdict(list)
    for r in rows:
        if group_of(r)=='control_correcto_estable':
            stable[(r['scenario'],r['formato'])].append(r)
    for stratum,items in sorted(stable.items()):
        ordered=sorted(items,key=lambda r:hashlib.sha256(r['image_path'].encode()).hexdigest())
        for row in ordered[:CONTROL_PER_STRATUM]:
            selected[row['image_path']]='control_correcto_estable'
    return selected


def classify_runs(prob,logits,characters,torch):
    """Rachas originales greedy y caracter emitido para cada racha.

    El orden normalizado sirve SOLO para atribucion a posteriori; nunca
    se consulta al aplicar el sesgo congelado.
    """
    runs,_=diag.get_runs(prob,logits,characters,torch)
    normalized_index=0
    for run in runs:
        if run['char_norm']:
            run['indice_normalizado']=normalized_index
            normalized_index+=1
        else:
            run['indice_normalizado']=None
    return runs


def event_for_run(image,case_label,run,run_idx,runs,gate,logits,original_ids,modified_ids,deleted_idx,torch):
    s=int(run['t_inicio']);e=int(run['t_fin'])+1
    vec=logits.softmax(-1)
    cls=int(original_ids[s])
    changed=[t for t in range(s,e) if original_ids[t]!=modified_ids[t]]
    if not changed:
        return None
    neighbors=[float(runs[k]['p_char']) for k in (run_idx-1,run_idx+1) if 0<=k<len(runs)]
    near=sum(neighbors)/len(neighbors) if neighbors else None
    peak=int(run['t_pico']);nsteps=len(original_ids)
    margin=logits[s:e,cls]-logits[s:e,0]
    delta=(LAMBDA*gate[s:e])
    # p_char y p_blank de pico original; para no mezclar con caracter nuevo.
    return {
        'image_path':image['image_path'],'track_id':image['track_id'],
        'scenario':image['scenario'],'formato':image['formato'],
        'grupo':case_label,'gt':image['gt'],
        'rctc_original':image['rctc_original'],
        'rctc_adaptativo':image['rctc_adaptativo'],
        'caracter_racha':run['char_raw'],
        'indice_char_normalizado':run['indice_normalizado'],
        'indice_eliminado_unico':deleted_idx,
        'corresponde_a_eliminacion_unica':int(run['indice_normalizado'] is not None and run['indice_normalizado']==deleted_idx),
        'racha_indice':run_idx,'racha_total':len(runs),
        't_inicio':s,'t_fin_inclusivo':e-1,'t_pico':peak,
        'T':nsteps,'posicion_relativa':round((peak+.5)/nsteps,7),
        'longitud_racha':e-s,'posiciones_a_blank':len(changed),
        'racha_convertida_entera_blank':int(len(changed)==e-s),
        'p_caracter_pico':run['p_char'],'p_blank_pico':run['p_blank'],
        'entropia_pico':run['entropia'],
        'margen_logit_pico':run['logit_char_menos_blank'],
        'confianza_vecinos_media':round(near,7) if near is not None else '',
        'contraste_confianza_vecinos':round(near-float(run['p_char']),7) if near is not None else '',
        'gate_pico':round(float(gate[peak]),7),
        'gate_medio_racha':round(float(gate[s:e].mean()),7),
        'sesgo_blank_max_racha':round(float(delta.max()),7),
        'margen_original_min_racha':round(float(margin.min()),7),
        'margen_original_max_racha':round(float(margin.max()),7),
        'margen_menos_sesgo_min':round(float((margin-delta).min()),7),
        'p_blank_medio_racha':round(float(vec[s:e,0].mean()),7),
    }


def make_figures(rows,events,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    labels=['insercion_corregida','acierto_a_omision']
    candidates=[r for r in events if r['corresponde_a_eliminacion_unica']==1]
    field_labels=[('p_caracter_pico','Confianza del caracter'),
                  ('p_blank_pico','Probabilidad de blank'),
                  ('entropia_pico','Entropia'),
                  ('margen_logit_pico','Margen logit caracter - blank'),
                  ('gate_pico','Intensidad relativa de compuerta'),
                  ('longitud_racha','Longitud de racha temporal')]
    for key,label in field_labels:
        groups=[[float(r[key]) for r in candidates if r['grupo']==grp] for grp in labels]
        if not all(groups):continue
        fig,ax=plt.subplots(figsize=(8,4.8))
        ax.boxplot(groups,tick_labels=['Insercion corregida','Acierto -> omision'],showfliers=False)
        ax.set_ylabel(label)
        ax.set_title('RCTC: atribucion unica de caracteres eliminados')
        ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(out/f'comparativa_{key}.png',dpi=155);plt.close(fig)
    strata=sorted({(r['scenario'],r['formato']) for r in rows})
    labelnames=[f'{s[-1]} / {f}' for s,f in strata]
    fixed=[sum(r['scenario']==s and r['formato']==f and r['grupo']=='insercion_corregida' for r in rows) for s,f in strata]
    harmed=[sum(r['scenario']==s and r['formato']==f and r['grupo'].startswith('acierto_a_') for r in rows) for s,f in strata]
    fig,ax=plt.subplots(figsize=(9,4.4))
    xx=list(range(len(strata)))
    ax.bar([i-.2 for i in xx],fixed,width=.4,label='Inserciones corregidas')
    ax.bar([i+.2 for i in xx],harmed,width=.4,label='Aciertos perjudicados')
    ax.set_xticks(xx,labelnames,rotation=14)
    ax.set_ylabel('Imagenes');ax.legend();ax.set_title('Coste y beneficio por escenario / formato')
    fig.tight_layout();fig.savefig(out/'casos_por_formato.png',dpi=155);plt.close(fig)


def main():
    start=time.perf_counter()
    print('=== SVTRv2-Small | ATRIBUCION TEMPORAL BLANK: INSERCIONES vs OMISIONES ===',flush=True)
    print('[METODO] Solo observacion; adaptativo 2.0 FIJO; sin entrenar ni alterar imagenes/pesos',flush=True)
    print('[LIMITACION] Validacion ya utilizada para confirmar la politica: NO seleccionar parametros aqui',flush=True)
    if (OUT.exists() and any(OUT.iterdir())) or ZIP.exists():
        raise FileExistsError('Existe la salida del diagnostico; conservar antes de repetir: '+str(OUT))
    if digest(FROZEN_PRED)!=EXPECTED_PRED_SHA256:
        raise RuntimeError('CSV congelado distinto al analizado originalmente: '+digest(FROZEN_PRED))
    actual_gate_hash=hashlib.sha256(inspect.getsource(previous.adaptive_gates).encode()).hexdigest()
    if actual_gate_hash!=EXPECTED_GATE_SHA256 or actual_gate_hash!=frozen.EXPECTED_GATE_SOURCE_SHA256:
        raise RuntimeError('La compuerta se ha modificado desde la validacion congelada')
    sha=frozen.verify_new_val_disjoint()  # No lee ni comprueba el test reservado.
    manifest=frozen.load_new_val()
    csvrows=read_csv(FROZEN_PRED)
    if len(manifest)!=EXPECTED_N or len(csvrows)!=EXPECTED_N:
        raise RuntimeError('Manifiesto y predicciones incompletos')
    predmap={r['image_path']:r for r in csvrows}
    if len(predmap)!=EXPECTED_N or set(predmap)!={r['image_path'] for r in manifest}:
        raise RuntimeError('No coinciden imagenes de manifiesto y predicciones')
    selected=select_cases(csvrows)
    cnt=Counter(selected.values())
    print('[SELECCION]',dict(cnt),'| total',len(selected),flush=True)
    if cnt['insercion_corregida']!=190 or cnt['acierto_a_omision']!=99 or cnt['acierto_a_otro_error']!=1:
        raise RuntimeError('Los casos no coinciden con la validacion de referencia')
    if base.git_commit(base.OPENOCR)!=base.EXPECTED_COMMIT or base.digest(base.WEIGHTS)!=base.EXPECTED_SHA:
        raise RuntimeError('Checkpoint o version de OpenOCR diferente a la referencia')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Se requiere una GPU para extraer las trazas RCTC')
    torch.set_num_threads(2)
    import matplotlib
    matplotlib.use('Agg')  # Verificar dependencia ANTES de capturar 10k inferencias
    OUT.mkdir(parents=True,exist_ok=True)
    recog,(_smtr_name,_smtr),torch=base.load_model()
    gtc,rctc,decoder=diag.load_ctc_decoder_and_modules(recog)
    previous_out=diag.OUT
    try:
        diag.OUT=OUT
        captured=diag.run_lrlpr(recog,gtc,rctc,decoder,torch,manifest)
    finally:
        diag.OUT=previous_out
    if len(captured)!=EXPECTED_N:
        raise RuntimeError('No se han capturado todas las inferencias')
    print('[CAPTURA] 10000 logits recuperados con procedimiento de lotes original',flush=True)

    # Cada imagen del conjunto se valida contra el CSV anterior, sin nueva
    # optimizacion. Solo se calculan trazas detalladas de casos seleccionados.
    image_rows=[];run_events=[];steps=[];removed=[]
    all_metrics=Counter()
    for i,source in enumerate(manifest,1):
        key=source['image_path']
        old=predmap[key]
        if (old['gt']!=source['_gt'] or old['track_id']!=source['_track']
                or old['scenario']!=source['_scenario'] or old['formato']!=source['_layout']):
            raise RuntimeError('La fila del manifiesto no coincide con la validacion congelada: '+key)
        _gtc,rc,prob,logit=captured[key]
        if not torch.isfinite(logit).all() or not torch.allclose(logit.softmax(-1),prob,atol=2e-5,rtol=2e-5):
            raise RuntimeError('Logits RCTC incorrectos: '+key)
        _,original=previous.ctc_decode_logits(logit,decoder.character,torch)
        if original!=old['rctc_original'] or original!=base.normalize(rc):
            raise RuntimeError('Prediccion original diferente: '+key)
        gate=previous.adaptive_gates(logit,torch)
        altered=logit.clone();altered[:,0]+=LAMBDA*gate
        _,modified=previous.ctc_decode_logits(altered,decoder.character,torch)
        if modified!=old['rctc_adaptativo']:
            raise RuntimeError('Prediccion adaptativa congelada diferente: '+key)
        original_ids=logit.argmax(-1).tolist();modified_ids=altered.argmax(-1).tolist()
        changed=[t for t,(a,b) in enumerate(zip(original_ids,modified_ids)) if a!=b]
        if any(original_ids[t]==0 or modified_ids[t]!=0 for t in changed):
            raise RuntimeError('Sesgo positivo de blank no deberia crear un nuevo argmax no blank')
        if len(changed)!=int(old['pasos_ctc_cambiados']):
            raise RuntimeError('Numero de pasos cambiados distinto del CSV validado: '+key)
        label=selected.get(key)
        if label:
            deleted_idx=unique_deleted_index(original,modified)
            if label=='insercion_corregida' and deleted_idx is None:
                # Seguir: puede haber mas de una insercion o alineamiento ambiguo.
                all_metrics['insercion_corregida_no_atribuible_unica']+=1
            image_rows.append({**old,'grupo':label,'posicion_borrada_unica':deleted_idx,
                              't_ctc':len(original_ids),'pasos_blank_nuevos':len(changed),
                              'n_emisiones_originales':len(diag.get_runs(prob,logit,decoder.character,torch)[0])})
            if changed:
                v=logit.softmax(-1)
                for t in changed:
                    cls=original_ids[t]
                    ent=float(-(v[t]*v[t].clamp_min(1e-12).log()).sum())
                    steps.append({'image_path':key,'grupo':label,'scenario':old['scenario'],
                                  'formato':old['formato'],'t':t,'T':len(original_ids),
                                  'clase_original':decoder.character[cls],
                                  'p_caracter':round(float(v[t,cls]),8),
                                  'p_blank':round(float(v[t,0]),8),
                                  'entropia':round(ent,7),
                                  'margen_caracter_blank':round(float(logit[t,cls]-logit[t,0]),7),
                                  'gate':round(float(gate[t]),7),
                                  'sesgo_blank':round(float(LAMBDA*gate[t]),7)})
            runs=classify_runs(prob,logit,decoder.character,torch)
            matching_runs=[]
            for k,r in enumerate(runs):
                event=event_for_run(old,label,r,k,runs,gate,logit,original_ids,modified_ids,deleted_idx,torch)
                if event is not None:
                    run_events.append(event)
                    if event['corresponde_a_eliminacion_unica']:
                        matching_runs.append(event)
            if deleted_idx is not None and len(matching_runs)==1:
                removed.append(matching_runs[0])
            elif deleted_idx is not None and len(matching_runs)!=1:
                all_metrics['borrado_unico_no_rachas_unicas']+=1
        if i%1000==0 or i==EXPECTED_N:
            print(f'[PROGRESO] {i}/{EXPECTED_N} · {time.perf_counter()-start:.1f} s',flush=True)
    if len(image_rows)!=len(selected):
        raise RuntimeError('No se han diagnosticado todos los casos seleccionados')
    if not run_events or not steps:
        raise RuntimeError('No se generaron trazas temporales')

    images_fields=list(image_rows[0]);events_fields=list(run_events[0]);steps_fields=list(steps[0]);removed_fields=events_fields
    write_csv(OUT/'casos_seleccionados.csv',image_rows,images_fields)
    write_csv(OUT/'rachas_ctc_afectadas.csv',run_events,events_fields)
    write_csv(OUT/'pasos_ctc_convertidos_a_blank.csv',steps,steps_fields)
    write_csv(OUT/'caracteres_eliminados_atribuibles.csv',removed,removed_fields)

    groups=['insercion_corregida','acierto_a_omision','acierto_a_otro_error','control_correcto_estable']
    summary=[]
    for g in groups:
        im=[r for r in image_rows if r['grupo']==g]
        ev=[r for r in removed if r['grupo']==g]
        anyev=[r for r in run_events if r['grupo']==g]
        item={'grupo':g,'imagenes':len(im),
              'imagenes_con_cambio_temporal':len({r['image_path'] for r in anyev}),
              'imagenes_con_borrado_atribuible':len({r['image_path'] for r in ev}),
              'rachas_afectadas':len(anyev),'rachas_eliminadas_atribuibles':len(ev),
              'mediana_p_caracter_eliminado':median(ev,'p_caracter_pico'),
              'mediana_p_blank_eliminado':median(ev,'p_blank_pico'),
              'mediana_entropia_eliminado':median(ev,'entropia_pico'),
              'mediana_margen_eliminado':median(ev,'margen_logit_pico'),
              'mediana_gate_eliminado':median(ev,'gate_pico'),
              'mediana_longitud_racha':median(ev,'longitud_racha'),
              'mediana_posicion_relativa':median(ev,'posicion_relativa')}
        summary.append(item)
    write_csv(OUT/'estadisticas_por_grupo.csv',summary,list(summary[0]))
    by_format=[]
    for stratum in sorted({(x['scenario'],x['formato']) for x in csvrows}):
        s,f=stratum
        sub=[r for r in image_rows if r['scenario']==s and r['formato']==f]
        by_format.append({'scenario':s,'formato':f,
                          **{g:sum(x['grupo']==g for x in sub) for g in groups}})
    write_csv(OUT/'casos_por_formato.csv',by_format,list(by_format[0]))

    make_figures(image_rows,removed,OUT/'visuales')
    payload={'dataset':'LRLPR-26 val nueva, no test',
             'politica':'RCTC adaptive blank lambda=2.0 (congelada)',
             'manifest_sha256':sha,'csv_congelado_sha256':digest(FROZEN_PRED),
             'funcion_gate_sha256':actual_gate_hash,
             'imagenes_total_validadas':EXPECTED_N,
             'seleccion':dict(cnt),'imagenes_auditadas':len(image_rows),
             'rachas_ctc_afectadas':len(run_events),
             'pasos_convertidos_a_blank':len(steps),
             'rachas_con_eliminacion_univoca':len(removed),
             'limitaciones':['El grupo de comparacion es seleccionado retrospectivamente segun GT; diagnostico, no evaluacion predictiva de un selector',
                             'No se reajustan parametros con esta validacion; no se consulta test reservado',
                             'Una conversion local a blank puede alterar el colapso de rachas de CTC, incluyendo generar duplicados',
                             'Los casos con borrado ambiguo no se atribuyen a una posicion unica',
                             'Anotaciones LRLPR-26 no auditadas exhaustivamente',
                             'Validacion interna de dominio LRLPR-26, no test externo de otro pais'],
             'resumen_grupos':summary,'resumen_formatos':by_format,
             'contadores_control':dict(all_metrics),
             'tiempo_s':round(time.perf_counter()-start,2)}
    (OUT/'resumen.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# SVTRv2-Small / Atribucion temporal de blank','',
           'Analisis retrospectivo, sin cambio de pesos, imagenes o regla adaptativa.',
           '**No se eligen parametros utilizando esta validacion. Test reservado intacto.**','',
           '## Reproduccion',f'- Predicciones originales y adaptativas: {EXPECTED_N}/{EXPECTED_N} iguales al experimento congelado.',
           f'- Casos analizados: {len(image_rows)}, rachas afectadas: {len(run_events)}, pasos que pasan a blank: {len(steps)}.',
           f'- Rachas atribuidas a una eliminacion de caracter no ambigua: {len(removed)}.','',
           '## Comparacion de grupos',
           '| Grupo | N | N borrados univocos | p(char) mediana | p(blank) mediana | Entropia | Gate | Duracion racha |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in summary:
        lines.append(f"| {x['grupo']} | {x['imagenes']} | {x['rachas_eliminadas_atribuibles']} | {x['mediana_p_caracter_eliminado']} | {x['mediana_p_blank_eliminado']} | {x['mediana_entropia_eliminado']} | {x['mediana_gate_eliminado']} | {x['mediana_longitud_racha']} |")
    lines += ['','## Interpretacion y cautelas',
              '- Una eliminacion de caracter puede ayudar o perjudicar. Las diferencias entre grupos son DESCRIPTIVAS: no se dispone de una regla predictiva entrenada o validada.',
              '- El simbolo blank se favorece en los pasos afectados, pero por el colapso CTC el cambio final no siempre equivale a borrar un solo token.',
              '- Un cambio en probabilidades no demuestra causalidad de la representacion visual; interviene la logica de decodificacion.',
              '- El siguiente diseño, si procede, debe realizarse exclusivamente con conjuntos de desarrollo anteriores y quedar fijado antes del test reservado.',
              '']
    (OUT/'informe.md').write_text('\n'.join(lines),encoding='utf-8')
    checks=[]
    for f in sorted(OUT.rglob('*')):
        if f.is_file() and f.name!='SHA256SUMS.txt':
            checks.append(digest(f)+'  '+f.relative_to(OUT).as_posix())
    (OUT/'SHA256SUMS.txt').write_text('\n'.join(checks)+'\n',encoding='utf-8')
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file():
                z.write(f,arcname=OUT.name+'/'+f.relative_to(OUT).as_posix())
    print('[RESULTADOS] Casos:',len(image_rows),'Rachas:',len(run_events),'Borrados atribuibles:',len(removed),flush=True)
    print('[ZIP]',ZIP,flush=True)


if __name__=='__main__':
    main()
