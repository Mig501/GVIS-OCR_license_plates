#!/usr/bin/env python3
"""Validacion congelada de SVTRv2-Small RCTC / adaptativo blank lambda=2.0.

Se ejecuta SIN argumentos en la task GVIS GPU de Legio2.
Solo lee la NUEVA particion de validacion HR (10k) previamente generada:
 results/analysis/PARSeq/LRLPR-26/preparacion_splits_entrenamiento/val_manifest.csv
No lee test_reservado_manifest.csv ni entrena, altera imagenes o pesos.

Reutiliza EXACTAMENTE la regla adaptive_gates definida en el experimento previo:
 evaluate_svtrv2_small_rctc_blank_logit_interventions.py
Y su instrumentacion del checkpoint:
 analyze_svtrv2_small_gtc_decoder.py
 evaluate_svtrv2_small_gtc_rctc_lrlpr26.py
 analyze_svtrv2_small_rctc_blank_alignment.py

Esta es una validacion de la unica politica elegida antes de ejecutarla:
 RCTC original vs RCTC adaptativo con lambda=2.0 (sin ajustar).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import inspect
import json
from pathlib import Path
import random
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import analyze_svtrv2_small_rctc_blank_alignment as diag
import evaluate_svtrv2_small_gtc_rctc_lrlpr26 as external
import evaluate_svtrv2_small_rctc_blank_logit_interventions as previous

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
VALIDATION_MANIFEST = PROJECT / 'results/analysis/PARSeq/LRLPR-26/preparacion_splits_entrenamiento/val_manifest.csv'
HISTORICAL_VAL_MANIFEST = Path('/home/miguel.sanchez/datasets/ocr_matriculas/processed/LRLPR-26_LPO/val_manifest.csv')
# SHA256 fijado del manifiesto 'val' entregado al terminar el particionado del 01-12-2026.
EXPECTED_VALIDATION_SHA256 = '507b29795c79dfe4a0558d5ddf91882243302f31f60dcf1389e12abb08854970'
OUT = PROJECT / 'results/analysis/SVTRv2/LRLPR-26/validacion_congelada_rctc_blank_adaptativo'
ZIP = OUT.parent / 'SVTRv2_Small_LRLPR26_Validacion_Congelada_RCTC_Blank_Adaptativo.zip'
LAMBDA = 2.0
EXPECTED_GATE_SOURCE_SHA256 = '310b07de70f558226ede7f5c0c654c1a6a478e793a391daef61c42dc976cfaa3'
EXPECTED_N = 10000
EXPECTED_TRACKS = 2000
FIELDS = ('image_path','track_id','scenario','formato','gt',
          'rctc_original','rctc_adaptativo','tipo_original','tipo_adaptativo',
          'ediciones_original','ediciones_adaptativo','exacta_original','exacta_adaptativo',
          'insercion_corregida','insercion_nueva','omision_nueva',
          'acierto_perjudicado','error_corregido','pasos_ctc_cambiados','max_sesgo_blank')


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def verify_new_val_disjoint():
    """Excluye GT, tracks y rutas de la val anterior, sin consultar el test reservado."""
    if not VALIDATION_MANIFEST.is_file():
        raise FileNotFoundError(f'No existe la nueva val: {VALIDATION_MANIFEST}')
    sha=digest(VALIDATION_MANIFEST)
    if sha!=EXPECTED_VALIDATION_SHA256:
        raise RuntimeError(f'SHA256 de la nueva val no coincide: {sha}; esperado={EXPECTED_VALIDATION_SHA256}')
    if not HISTORICAL_VAL_MANIFEST.is_file():
        raise FileNotFoundError(HISTORICAL_VAL_MANIFEST)
    newer,older=read_csv(VALIDATION_MANIFEST),read_csv(HISTORICAL_VAL_MANIFEST)
    if len(newer)!=EXPECTED_N or len(older)!=EXPECTED_N:
        raise RuntimeError(f'Cantidad inesperada en manifests: nueva {len(newer)}, original {len(older)}')
    for key in ('text_normalized','track_id','source_path'):
        a={r[key] for r in newer}; b={r[key] for r in older}
        if a & b:
            raise RuntimeError(f'Las validaciones comparten {len(a & b)} valores de {key}; detener.')
    if any(r['partition_role']!='val' or r['split']!='val' or r['original_split']!='train' for r in newer):
        raise RuntimeError('La nueva particion no es exclusivamente validacion.')
    print('[SPLITS] 10000 HR de nueva val; sin GT, track ni imagen compartidos con val anterior',flush=True)
    return sha


def load_new_val():
    # Reutilizar la comprobacion completa de rutas/labels/tracks usada en la evaluacion anterior.
    old=external.MANIFEST
    external.MANIFEST=VALIDATION_MANIFEST
    try:
        return external.load_manifest()
    finally:
        external.MANIFEST=old


def evaluate_row(gt,original,modified):
    e0=base.edit_distance(gt,original)
    e1=base.edit_distance(gt,modified)
    t0=base.error_type(gt,original)
    t1=base.error_type(gt,modified)
    return {'tipo_original':t0,'tipo_adaptativo':t1,
            'ediciones_original':e0,'ediciones_adaptativo':e1,
            'exacta_original':int(e0==0),'exacta_adaptativo':int(e1==0),
            'insercion_corregida':int(t0=='insercion_pura' and e1==0),
            'insercion_nueva':int(t0!='insercion_pura' and t1=='insercion_pura'),
            'omision_nueva':int(t0!='omision_pura' and t1=='omision_pura'),
            'acierto_perjudicado':int(e0==0 and e1>0),
            'error_corregido':int(e0>0 and e1==0)}


def measure(rows,group):
    n=len(rows)
    gchars=sum(len(r['gt']) for r in rows)
    correct0=sum(r['exacta_original'] for r in rows)
    correct1=sum(r['exacta_adaptativo'] for r in rows)
    ed0=sum(r['ediciones_original'] for r in rows)
    ed1=sum(r['ediciones_adaptativo'] for r in rows)
    pct=lambda x,d:round(100*x/d,5) if d else None
    a={'grupo':group,'imagenes':n,'tracks':len({r['track_id'] for r in rows}),
       'rctc_EM_percent':pct(correct0,n),'adaptativo_EM_percent':pct(correct1,n),
       'delta_EM_pp':pct(correct1-correct0,n),
       'rctc_CER_percent':pct(ed0,gchars),'adaptativo_CER_percent':pct(ed1,gchars),
       'delta_CER_pp':pct(ed1-ed0,gchars),
       'rctc_inserciones_puras':sum(r['tipo_original']=='insercion_pura' for r in rows),
       'adaptativo_inserciones_puras':sum(r['tipo_adaptativo']=='insercion_pura' for r in rows),
       'rctc_omisiones_puras':sum(r['tipo_original']=='omision_pura' for r in rows),
       'adaptativo_omisiones_puras':sum(r['tipo_adaptativo']=='omision_pura' for r in rows),
       'inserciones_completamente_corregidas':sum(r['insercion_corregida'] for r in rows),
       'inserciones_nuevas':sum(r['insercion_nueva'] for r in rows),
       'omisiones_nuevas':sum(r['omision_nueva'] for r in rows),
       'errores_corregidos':sum(r['error_corregido'] for r in rows),
       'aciertos_perjudicados':sum(r['acierto_perjudicado'] for r in rows),
       'ediciones_rctc':ed0,'ediciones_adaptativo':ed1}
    return a


def bootstrap_gt(rows, rep=1000, seed=20261204):
    """Bootstrap pareado por GT, manteniendo juntas vistas y tracks de la misma placa."""
    groups=defaultdict(list)
    for r in rows:
        groups[r['gt']].append(r)
    units=[]
    for items in groups.values():
        units.append((len(items),
                      sum(x['exacta_adaptativo']-x['exacta_original'] for x in items),
                      sum(x['ediciones_adaptativo']-x['ediciones_original'] for x in items),
                      sum(len(x['gt']) for x in items)))
    rng=random.Random(seed)
    n=len(units); delta_em=[];delta_cer=[]
    if n<20:
        return {'gt_groups':n,'reason':'Pocos grupos para bootstrap'}
    for _ in range(rep):
        sampled=[units[rng.randrange(n)] for _j in range(n)]
        images=sum(x[0] for x in sampled)
        chars=sum(x[3] for x in sampled)
        delta_em.append(100*sum(x[1] for x in sampled)/images)
        delta_cer.append(100*sum(x[2] for x in sampled)/chars)
    delta_em.sort();delta_cer.sort()
    lo=int((rep-1)*.025);hi=int((rep-1)*.975)
    return {'gt_groups':n,'bootstrap_replicas':rep,'seed':seed,
            'delta_EM_pp_IC95':[round(delta_em[lo],5),round(delta_em[hi],5)],
            'delta_CER_pp_IC95':[round(delta_cer[lo],5),round(delta_cer[hi],5)]}


def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)


def figures(metrics,rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(exist_ok=True,parents=True)
    groups=[r for r in metrics if r['grupo']!='TOTAL']
    xx=range(len(groups))
    labels=[r['grupo'].replace('Scenario-','') for r in groups]
    for key, name, title in [('delta_EM_pp','delta_em_por_formato.png','Variacion EM (pp)'),
                              ('delta_CER_pp','delta_cer_por_formato.png','Variacion CER (pp)')]:
        fig,ax=plt.subplots(figsize=(8,4.4))
        ax.bar(list(xx),[r[key] for r in groups])
        ax.axhline(0,color='black',lw=1)
        ax.set_xticks(list(xx),labels,rotation=20)
        ax.set_ylabel('puntos porcentuales')
        ax.set_title('RCTC: adaptativo 2.0 frente a original | '+title)
        fig.tight_layout();fig.savefig(out/name,dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    m=metrics[0]
    names=['Errores corregidos','Aciertos perjudicados','Inserciones corregidas','Omisiones nuevas']
    values=[m['errores_corregidos'],m['aciertos_perjudicados'],m['inserciones_completamente_corregidas'],m['omisiones_nuevas']]
    ax.bar(names,values)
    ax.set_xticks(range(len(names)),names,rotation=22,ha='right')
    ax.set_ylabel('Imagenes');ax.set_title('Coste y beneficio de la intervencion')
    fig.tight_layout();fig.savefig(out/'coste_beneficio.png',dpi=160);plt.close(fig)


def main():
    began=time.perf_counter()
    print('=== SVTRv2-Small | VALIDACION CONGELADA RCTC blank adaptativo 2.0 ===',flush=True)
    print('[RESTRICCIONES] Sin entrenamiento; pesos e imagenes originales; test reservado no leido',flush=True)
    print('[POLITICA] lambda=2.00; funcion adaptativa identica al experimento previo; NO ajustes',flush=True)
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError('Ya hay resultados en '+str(OUT))
    if ZIP.exists():
        raise FileExistsError('El ZIP ya existe: '+str(ZIP))
    if LAMBDA not in previous.ADAPTIVE_BIASES:
        raise RuntimeError('Se ha cambiado la configuracion anterior de intensidades; detener.')
    actual_function_sha=hashlib.sha256(inspect.getsource(previous.adaptive_gates).encode()).hexdigest()
    if actual_function_sha!=EXPECTED_GATE_SOURCE_SHA256:
        raise RuntimeError('La funcion adaptive_gates difiere de la politica congelada; no evaluar una version distinta: '+actual_function_sha)
    sha=verify_new_val_disjoint()
    rows=load_new_val()
    if len(rows)!=EXPECTED_N or len({r['_track'] for r in rows})!=EXPECTED_TRACKS:
        raise RuntimeError('Nueva validacion incompleta')
    if base.git_commit(base.OPENOCR)!=base.EXPECTED_COMMIT or base.digest(base.WEIGHTS)!=base.EXPECTED_SHA:
        raise RuntimeError('Checkpoint o version de OpenOCR diferente a la referencia')
    OUT.mkdir(parents=True,exist_ok=True)
    recog,(_smtr_name,_smtr),torch=base.load_model()
    gtc,rctc,decoder=diag.load_ctc_decoder_and_modules(recog)
    print('[MODELO]',torch.cuda.get_device_name(0),'| blank=',decoder.character[0],flush=True)
    old_diag_out=diag.OUT
    try:
        diag.OUT=OUT
        captured=diag.run_lrlpr(recog,gtc,rctc,decoder,torch,rows)
    finally:
        diag.OUT=old_diag_out
    if len(captured)!=EXPECTED_N:
        raise RuntimeError('No se han capturado todas las predicciones')
    output=[]
    source={r['image_path']:r for r in rows}
    for idx,row in enumerate(rows,1):
        path=row['image_path']
        original_gtc,original_ctc,prob,logit=captured[path]
        if not torch.allclose(logit.softmax(-1),prob,atol=2e-5,rtol=2e-5):
            raise RuntimeError('Probabilidades y logits no coinciden: '+path)
        _,original=previous.ctc_decode_logits(logit,decoder.character,torch)
        if original != base.normalize(original_ctc):
            raise RuntimeError('La decodificacion CTC no reproduce OpenOCR: '+path)
        gate=previous.adaptive_gates(logit,torch)
        if gate.shape != (len(logit),) or not torch.isfinite(gate).all():
            raise RuntimeError('Señal adaptativa invalida: '+path)
        modified=logit.clone()
        modified[:,0] += LAMBDA * gate
        _,prediction=previous.ctc_decode_logits(modified,decoder.character,torch)
        extra=evaluate_row(row['_gt'],original,prediction)
        output.append({'image_path':path,'track_id':row['_track'],
                       'scenario':row['_scenario'],'formato':row['_layout'],
                       'gt':row['_gt'],'rctc_original':original,'rctc_adaptativo':prediction,
                       **extra,
                       'pasos_ctc_cambiados':int((logit.argmax(-1)!=modified.argmax(-1)).sum()),
                       'max_sesgo_blank':round(float((LAMBDA*gate).max()),7)})
        if idx%1000==0 or idx==EXPECTED_N:
            print(f'[PROGRESO] {idx}/{EXPECTED_N} · {time.perf_counter()-began:.1f} s',flush=True)
    if len(output)!=EXPECTED_N:
        raise RuntimeError('Predicciones incompletas')
    write_csv(OUT/'predicciones_validacion.csv',output,FIELDS)
    metric=[measure(output,'TOTAL')]
    for scenario in ('Scenario-A','Scenario-B'):
        for fmt in ('Brazilian','Mercosur'):
            ss=[r for r in output if r['scenario']==scenario and r['formato']==fmt]
            metric.append(measure(ss,scenario+'/'+fmt))
    write_csv(OUT/'metricas_por_formato.csv',metric,list(metric[0]))
    transitions=Counter((r['tipo_original'],r['tipo_adaptativo']) for r in output)
    write_csv(OUT/'transiciones_errores.csv',[
       {'tipo_original':a,'tipo_adaptativo':b,'imagenes':n} for (a,b),n in sorted(transitions.items())],
       ('tipo_original','tipo_adaptativo','imagenes'))
    cis={'global':bootstrap_gt(output)}
    for m in metric[1:]:
        arr=[r for r in output if r['scenario']+'/'+r['formato']==m['grupo']]
        cis[m['grupo']]=bootstrap_gt(arr,rep=500)
    policy_file=Path(previous.__file__)
    meta={'modelo':'SVTRv2-Small/RCTC checkpoint oficial','experimento':'Nueva validacion congelada adaptativo 2.0',
          'politica':{'lambda':LAMBDA,'nombre':'adaptativo_2.00','funcion':'evaluate_svtrv2_small_rctc_blank_logit_interventions.adaptive_gates',
                      'politica_fuente_sha256':digest(policy_file),
                      'funcion_sha256':hashlib.sha256(inspect.getsource(previous.adaptive_gates).encode()).hexdigest()},
          'manifest_validacion':str(VALIDATION_MANIFEST),'sha256_val':sha,
          'reproducibilidad':{'predicciones_RCTC_originales_capturadas':len(output),'ctc_greedy_vs_OpenOCR_iguales':len(output)},
          'metricas':metric,'intervalos_bootstrap':cis,
          'test_reservado_leido':False,'imagenes_modificadas':False,'pesos_modificados':False,'entrenamiento':False,
          'limitaciones':['Etiquetas LRLPR-26 annotation_unverified',
                          'Es validacion nueva dentro del mismo origen LRLPR-26, no nuevo dominio externo',
                          'El conjunto de val confirma una politica congelada; no reajustar parametros retrospectivamente',
                          'Las cinco vistas de un track estan correlacionadas; intervalos agrupados por GT',
                          'No consultar el test reservado mientras se desarrollan decisiones'],
          'tiempo_s':round(time.perf_counter()-began,2)}
    (OUT/'resumen.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Validacion congelada SVTRv2-Small / RCTC blank adaptativo 2.0','','## Alcance',
           'Politica y coeficiente fijados **antes** de observar esta nueva particion de validacion.',
           'Mismo checkpoint oficial, imagenes originales, sin entrenamiento; **no** se ha consultado el test reservado.',
           'GT de LRLPR-26 no auditado exhaustivamente: metricas provisionales.','','## Resultados',
           '| Grupo | N | EM original | EM adapt. 2.0 | Delta EM pp | CER original | CER adapt. 2.0 | Delta CER pp | Corregidos | Perjudicados | Inserciones corregidas | Omisiones nuevas |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in metric:
        lines.append(f"| {m['grupo']} | {m['imagenes']} | {m['rctc_EM_percent']} | {m['adaptativo_EM_percent']} | {m['delta_EM_pp']:+.5f} | {m['rctc_CER_percent']} | {m['adaptativo_CER_percent']} | {m['delta_CER_pp']:+.5f} | {m['errores_corregidos']} | {m['aciertos_perjudicados']} | {m['inserciones_completamente_corregidas']} | {m['omisiones_nuevas']} |")
    lines.extend(['','## Intervalos agrupados por matricula','',json.dumps(cis['global'],ensure_ascii=False,indent=2),
                  '', '## Decision metodologica','- Mejoran EM y CER globalmente y por formato? Comprobar intervalos y coste en omisiones.',
                  '- Si no mejora, no seleccionar otra lambda con esta nueva validacion.',
                  '- Si mejora, documentar como confirmacion parcial y seguir investigando inserciones internas resistentes.',
                  '- No usar el test reservado para elegir mecanismos ni umbrales.'])
    (OUT/'informe.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    figures(metric,output,OUT/'visuales')
    checksums=[]
    for f in sorted(OUT.rglob('*')):
        if f.is_file() and f.name!='SHA256SUMS.txt':
            checksums.append(digest(f)+'  '+f.relative_to(OUT).as_posix())
    (OUT/'SHA256SUMS.txt').write_text('\n'.join(checksums)+'\n',encoding='utf-8')
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file():z.write(f,arcname=OUT.name+'/'+f.relative_to(OUT).as_posix())
    print('[VALIDACION] RCTC original y adaptativo 2.0, N=10000, 2000 tracks',flush=True)
    print('[RESULTADOS] Delta EM(pp)=',metric[0]['delta_EM_pp'],'Delta CER(pp)=',metric[0]['delta_CER_pp'],flush=True)
    print('[ZIP]',ZIP,flush=True)


if __name__=='__main__':
    main()
