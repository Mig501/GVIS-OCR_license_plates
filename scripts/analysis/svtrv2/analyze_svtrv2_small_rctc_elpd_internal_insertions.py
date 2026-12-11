#!/usr/bin/env python3
"""GVIS: SVTRv2-Small RCTC / diagnostico de inserciones internas ELPD V17.

Ruta destino: scripts/analysis/svtrv2/analyze_svtrv2_small_rctc_elpd_internal_insertions.py
Task: GVIS: Ejecutar en GPU (sin argumentos CLI).
Recursos recomendados: 1 GPU A100, 4 CPU, 16 GB RAM, 01:00:00.

- SOLO ELPD V17: se ejecutan exactamente las 735 imagenes historicas en sus
  lotes de 8 y se analizan las 733 con GT auditado V17.
- RCTC original: sin entrenar, modificar pesos, imagenes, hooks de salida,
  logits, atencion, inferencia ni particiones de test.
- Estudia las inserciones INTERNAS identificables, incluida su coexistencia
  con inserciones iniciales/finales; compara con vecinos alfanumericos
  NO insertados de la MISMA prediccion y controles correctos.
- Una insercion es INTERNA solamente si quedan caracteres ALINEADOS al GT
  a ambos lados: la posicion absoluta en el texto predicho no basta si hay
  dos o mas inserciones consecutivas en los extremos.
- Excluye del estudio por token los alineamientos ambiguos; no interpreta
  tokens omitidos como emisiones presentes. GT solo para diagnostico posthoc.

Dependencias existentes en la MISMA carpeta:
  analyze_svtrv2_small_gtc_decoder.py
  evaluate_svtrv2_small_gtc_rctc_lrlpr26.py  (importado por los helpers)
  analyze_svtrv2_small_rctc_blank_alignment.py
  evaluate_svtrv2_small_rctc_blank_logit_interventions.py (importado por helper)
  analyze_svtrv2_small_rctc_prefix_encoder_frm.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import analyze_svtrv2_small_rctc_blank_alignment as diag
import analyze_svtrv2_small_rctc_prefix_encoder_frm as frm

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
OUT = PROJECT / 'results/analysis/SVTRv2/ELPD/diagnostico_inserciones_internas_rctc'
ZIP = PROJECT / 'results/analysis/SVTRv2/SVTRv2_Small_ELPD_Diagnostico_Inserciones_Internas_RCTC.zip'
EXPECTED_V17 = 733
EXPECTED_BASELINE = 735
EXPECTED_RCTC_INSERTIONS = 157
EXPECTED_ALIGNED_INSERTIONS = 139
EXPECTED_AMBIGUOUS = 18
EXPECTED_ANY_INTERNAL = 18
EXPECTED_ONLY_INTERNAL = 13
EXPECTED_INTERNAL_TOKENS = 18
EXPECTED_EDGE_RECLASSIFICATIONS = 8
FIELDS = (
    'p_char', 'p_blank', 'entropia_ctc', 'margen_char_blank',
    'margen_top2', 'norma_feature_frm', 'dispersion_vertical_encoder',
    'masa_vertical_maxima', 'entropia_vertical_normalizada',
    'coseno_frm_paso_siguiente',
)


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def safe_median(items):
    return round(float(statistics.median(items)), 7) if items else ''


def safe_quantile(items, p):
    if not items:
        return ''
    arr=sorted(float(x) for x in items)
    if len(arr)==1:
        return round(arr[0],7)
    pos=p*(len(arr)-1)
    lo=int(math.floor(pos));hi=int(math.ceil(pos));f=pos-lo
    return round(arr[lo]*(1-f)+arr[hi]*f,7)


def num(x):
    return float(x) if x not in ('', None) else None


def load_elp_references():
    v17 = base.by_path(base.read_csv(
        base.V17, ['image_path','ground_truth','prediction_normalized'], EXPECTED_V17))
    history = base.read_csv(
        base.BASELINE, ['image_path','prediction_normalized'], EXPECTED_BASELINE)
    historical_map = base.by_path(history)
    refs = base.by_path(base.read_csv(
        diag.ELPD_REFERENCE,
        ['image_path','gt_v17','gtc','rctc','rctc_raw','rctc_tipo_error'],
        EXPECTED_V17))
    if set(refs) != set(v17) or not set(v17).issubset(historical_map):
        raise RuntimeError('ELPD V17 / baseline GTC / comparacion RCTC no coinciden en rutas')
    for key,ref in refs.items():
        if base.normalize(v17[key]['ground_truth']) != ref['gt_v17']:
            raise RuntimeError('GT V17 no coincide: '+key)
        if base.normalize(historical_map[key]['prediction_normalized']) != ref['gtc']:
            raise RuntimeError('Baseline GTC no coincide: '+key)
        if base.error_type(ref['gt_v17'],ref['rctc']) != ref['rctc_tipo_error']:
            raise RuntimeError('Taxonomia historica RCTC incompatible: '+key)
    return v17, history, refs


def anchored_insertion_position(i, n, inserted):
    """Posicion relativa al GT ALINEADO, no a los extremos de la prediccion.

    p. ej., GT=AX128FT, RCTC=BAX128FTBZ: indices insertados 0, 8, 9.
    El indice 8 NO es interno: su vecino derecho (9) tambien es insertado.
    """
    if not 0 <= i < n or i not in inserted:
        raise ValueError('Indice de insercion no valido')
    izquierda = any(j not in inserted for j in range(i))
    derecha = any(j not in inserted for j in range(i + 1, n))
    if izquierda and derecha:
        return 'interna'
    if not izquierda and derecha:
        return 'inicial'
    if izquierda and not derecha:
        return 'final'
    raise RuntimeError('Insercion sin caracteres GT alineados; revisar la etiqueta')


def classify_one(ref):
    """Clasificacion retrospectiva; sin decisiones durante inferencia."""
    gt=ref['gt_v17'];pred=ref['rctc']
    typ=base.error_type(gt,pred)
    locations,ways = diag.unique_insertion_positions(gt,pred) if typ=='insercion_pura' else (None,0)
    if typ!='insercion_pura':
        return {'tipo':typ,'categoria':typ,'indices':None,'posiciones':{},
                'num_alineamientos_hasta_2':ways,
                'n_internas':0,'n_iniciales':0,'n_finales':0}
    if locations is None:
        return {'tipo':typ,'categoria':'insercion_ambigua','indices':None,'posiciones':{},
                'num_alineamientos_hasta_2':ways,'n_internas':0,
                'n_iniciales':0,'n_finales':0}
    inserted=set(locations)
    positions={i:anchored_insertion_position(i,len(pred),inserted)
               for i in locations}
    pc=Counter(positions.values())
    if pc['interna']:
        cat=('solo_internas' if pc['interna']==len(locations)
             else 'internas_y_externas')
    elif pc['inicial'] and pc['final']:
        cat='inicial_y_final'
    elif pc['inicial']:
        cat='solo_iniciales'
    elif pc['final']:
        cat='solo_finales'
    else:
        raise AssertionError('Clasificacion de inserciones incompatible')
    return {'tipo':typ,'categoria':cat,'indices':locations,'posiciones':positions,
            'num_alineamientos_hasta_2':ways,'n_internas':pc['interna'],
            'n_iniciales':pc['inicial'],'n_finales':pc['final']}


def assert_expected_cohorts(classified):
    classes=Counter(x['categoria'] for x in classified.values())
    if sum(x['tipo']=='insercion_pura' for x in classified.values())!=EXPECTED_RCTC_INSERTIONS:
        raise RuntimeError('Las 157 inserciones de ELPD V17 no se reproducen')
    unique=sum(x['tipo']=='insercion_pura' and x['indices'] is not None
               for x in classified.values())
    ambiguous=classes['insercion_ambigua']
    internal=classes['solo_internas']+classes['internas_y_externas']
    n_emisiones=sum(x['n_internas'] for x in classified.values())
    if (unique,ambiguous,internal,classes['solo_internas'],n_emisiones) != (
        EXPECTED_ALIGNED_INSERTIONS,EXPECTED_AMBIGUOUS,
        EXPECTED_ANY_INTERNAL,EXPECTED_ONLY_INTERNAL,EXPECTED_INTERNAL_TOKENS):
        raise RuntimeError('Cohortes internas diferentes a auditoria previa: '+str(classes))
    return classes


def reclassified_edge_insertions(refs, classified):
    """Auditar la taxonomia anterior basada solo en la posicion absoluta."""
    rows=[]
    for path in sorted(refs):
        cls=classified[path]
        if cls['indices'] is None:
            continue
        pred=refs[path]['rctc']
        for i in cls['indices']:
            old=diag.insertion_position(i,len(pred))
            new=cls['posiciones'][i]
            if old!=new:
                rows.append({
                    'image_path':path,'gt':refs[path]['gt_v17'],
                    'rctc':pred,'indice_insercion':i,
                    'caracter_insertado':pred[i],
                    'posicion_por_indice_absoluto':old,
                    'posicion_respecto_a_gt':new,
                    'explicacion':'No hay caracter GT alineado a ambos lados',
                })
    if len(rows)!=EXPECTED_EDGE_RECLASSIFICATIONS:
        raise RuntimeError(f'Reclasificaciones de borde: esperadas '
                           f'{EXPECTED_EDGE_RECLASSIFICATIONS}, obtenidas {len(rows)}')
    return rows


def safe_float_features(features):
    return {f: float(features[f]) if features.get(f) not in ('',None) else None
            for f in FIELDS}


def compute_token_rows(path, gt, pred, runs, features, torch, cls):
    """Conservar mapeo raw-run -> posicion NORMALIZADA, ignorando guiones."""
    normalized=[(raw_index,rr) for raw_index,rr in enumerate(runs) if rr['char_norm']]
    if ''.join(rr['char_norm'] for _,rr in normalized)!=pred:
        raise RuntimeError('Normalizacion de runs desalineada: '+path)
    inserted=set(cls['indices'] or ())
    case_kind=cls['categoria']
    result=[]
    for i,(raw_i,r) in enumerate(normalized):
        feat=frm.token_features(torch,runs,features,raw_i,
                                'caracter_principal' if i in inserted else 'caracter_restante')
        if cls['tipo']=='correcta':
            label='control_correcto_interno' if 0<i<len(pred)-1 else 'control_correcto_externo'
        elif cls['tipo']=='insercion_pura' and cls['indices'] is None:
            label='insercion_ambigua_sin_atribucion'
        elif cls['tipo']=='insercion_pura':
            if i in inserted:
                label='insercion_'+cls['posiciones'][i]
            else:
                label=('vecino_de_insercion_interna' if any(abs(i-j)==1 and cls['posiciones'].get(j)=='interna'
                           for j in inserted) else 'caracter_alineado_en_prediccion_con_insercion')
        elif cls['tipo']=='omision_pura':
            label='caracter_emitido_en_prediccion_con_omision'
        else:
            label='otro_error_sin_atribucion'
        # Se mide la similitud con la siguiente emision ALFANUMERICA,
        # excluyendo guiones y otros simbolos eliminados al normalizar.
        t= int(r['t_pico']);f=features['feat']; W=f.shape[0]
        if i+1<len(normalized):
            future=int(normalized[i+1][1]['t_pico'])
            cos=frm.cosine(torch,f[t],f[future])
            dt=future-t
        else:
            cos='';dt=''
        rec={**feat,'image_path':path,'gt':gt,'rctc':pred,
             'categoria_imagen':case_kind,'tipo_error':cls['tipo'],
             'indice_alfanumerico':i,'indice_racha_cruda':raw_i,
             'clase_emision':label,'es_insercion_atribuible':int(i in inserted),
             'distancia_siguiente_alfanumerica':dt,
             'coseno_frm_siguiente_alfanumerica':cos}
        result.append(rec)
    return result


def make_pairs(paths, tokens_by_path, classes, features, torch):
    pairs=[]; internal=[]
    for path in paths:
        cls=classes[path]
        if cls['tipo']!='insercion_pura' or cls['indices'] is None:
            continue
        tokens=tokens_by_path[path]
        inserted=set(cls['indices']);n=len(tokens)
        for i in sorted(inserted):
            if cls['posiciones'][i]!='interna':
                continue
            # Buscar el caracter correcto mas cercano a CADA LADO, aunque
            # haya otras inserciones entre medias (sin atribuir GT a omisiones).
            left=max((j for j in range(i) if j not in inserted),default=None)
            right=next((j for j in range(i+1,n) if j not in inserted),None)
            if left is None or right is None:
                raise RuntimeError('Invariante de insercion interna sin vecinos GT: '+path)
            src=tokens[i];a=tokens[left];b=tokens[right]
            rec={'image_path':path,'gt':src['gt'],'rctc':src['rctc'],
                 'categoria_imagen':cls['categoria'],'indice_insercion':i,
                 'caracter_insertado':src['caracter'],
                 'caracter_izquierdo':a['caracter'],'caracter_derecho':b['caracter'],
                 'indice_izquierdo':left,'indice_derecho':right,
                 't_insertado':src['t_pico'],'t_izquierdo':a['t_pico'],
                 't_derecho':b['t_pico'],
                 'distancia_t_izquierda':src['t_pico']-a['t_pico'],
                 'distancia_t_derecha':b['t_pico']-src['t_pico']}
            vectors=features[path]['feat']
            x=vectors[int(src['t_pico'])];x_l=vectors[int(a['t_pico'])];x_r=vectors[int(b['t_pico'])]
            rec['coseno_frm_izquierdo']=frm.cosine(torch,x,x_l)
            rec['coseno_frm_derecho']=frm.cosine(torch,x,x_r)
            rec['coseno_frm_vecinos']=frm.cosine(torch,x_l,x_r)
            for field in FIELDS:
                p=num(src.get(field));l=num(a.get(field));r=num(b.get(field))
                rec['insercion_'+field]=p if p is not None else ''
                rec['vecinos_'+field]=(l+r)/2 if l is not None and r is not None else ''
                rec['delta_'+field]=(round(p-(l+r)/2,7) if None not in (p,l,r) else '')
            internal.append(rec)
            pairs.append(rec)
    if len(internal)!=EXPECTED_INTERNAL_TOKENS:
        raise RuntimeError(f'Esperadas {EXPECTED_INTERNAL_TOKENS} emisiones INTERNAS atribuibles, obtenidas {len(internal)}')
    if len({r['image_path'] for r in internal})!=EXPECTED_ANY_INTERNAL:
        raise RuntimeError(f'Se esperaban {EXPECTED_ANY_INTERNAL} imagenes con inserciones internas inequívocas')
    return pairs


def trace_internal(paths, all_data, tokens_by_path, classes, char_to_id, features, torch):
    traces=[]
    for path in paths:
        cls=classes[path]
        if cls['tipo']!='insercion_pura' or cls['indices'] is None:
            continue
        _,_,prob,logits=all_data[path]
        tokens=tokens_by_path[path]; f=features[path]['feat']; W=len(logits)
        ins=set(cls['indices'])
        for i in sorted(ins):
            if cls['posiciones'][i]!='interna':continue
            source=tokens[i];t_peak=int(source['t_pico'])
            raw=source['caracter']
            if raw not in char_to_id:
                raise RuntimeError('Caracter insertado ausente del diccionario RCTC: '+repr(raw))
            char_id=char_to_id[raw]
            for t in range(max(0,t_peak-6),min(W,t_peak+7)):
                p=prob[t];arg=int(p.argmax().item());vec=f[t]
                traces.append({
                    'image_path':path,'gt':source['gt'],'rctc':source['rctc'],
                    'indice_insercion':i,'caracter_insertado':raw,
                    't':t,'t_pico':t_peak,'delta_t':t-t_peak,'T':W,
                    'clase_argmax':arg,
                    'p_caracter_insertado':round(float(p[char_id]),8),
                    'p_blank':round(float(p[0]),8),
                    'logit_caracter_menos_blank':round(float(logits[t,char_id]-logits[t,0]),8),
                    'entropia':round(float(-(p*p.clamp_min(1e-12).log()).sum()),8),
                    'coseno_frm_con_pico':frm.cosine(torch,vec,f[t_peak]),
                    'norma_frm':round(float(vec.norm()),8),
                    'masa_vertical_maxima':round(float(features[path]['attn_vertical'][t].max()),8),
                })
    return traces


def stats_tokens(rows):
    groups={
        'insercion_interna':[r for r in rows if r['clase_emision']=='insercion_interna'],
        'vecinos_de_insercion_interna':[r for r in rows if r['clase_emision']=='vecino_de_insercion_interna'],
        'control_correcto_interno':[r for r in rows if r['clase_emision']=='control_correcto_interno'],
        'insercion_inicial':[r for r in rows if r['clase_emision']=='insercion_inicial'],
        'insercion_final':[r for r in rows if r['clase_emision']=='insercion_final'],
    }
    stats=[]
    for name,group in groups.items():
        for key in FIELDS:
            vals=[num(r.get(key)) for r in group]
            vals=[v for v in vals if v is not None and math.isfinite(v)]
            stats.append({'grupo':name,'metrica':key,'n_emisiones':len(group),
                          'n_mediciones':len(vals),'mediana':safe_median(vals),
                          'q1':safe_quantile(vals,.25),'q3':safe_quantile(vals,.75)})
    return stats


def stats_pairs(rows):
    out=[]
    for category in ('solo_internas','internas_y_externas','todas'):
        subset=[r for r in rows if category=='todas' or r['categoria_imagen']==category]
        for key in FIELDS:
            vals=[num(r.get('delta_'+key)) for r in subset]
            vals=[v for v in vals if v is not None and math.isfinite(v)]
            out.append({'categoria':category,'metrica':'delta_'+key,
                        'n_pares':len(vals),'mediana':safe_median(vals),
                        'q1':safe_quantile(vals,.25),'q3':safe_quantile(vals,.75)})
    return out


def make_figures(token_rows,pairs,traces,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    categories=(('insercion_interna','Interna'),
                ('vecinos_de_insercion_interna','Vecinos'),
                ('control_correcto_interno','Controles correctos'))
    for metric,title in (
        ('p_char','Probabilidad del caracter'),
        ('p_blank','Probabilidad de blank'),
        ('entropia_ctc','Entropia CTC'),
        ('dispersion_vertical_encoder','Dispersion vertical del encoder'),
        ('masa_vertical_maxima','Atencion vertical maxima del FRM'),
        ('margen_char_blank','Margen logit frente a blank')):
        groups=[];names=[]
        for kind,n in categories:
            vals=[num(r[metric]) for r in token_rows if r['clase_emision']==kind]
            vals=[v for v in vals if v is not None]
            if vals:
                groups.append(vals);names.append(f'{n}\n(n={len(vals)})')
        if len(groups)<2:continue
        fig,ax=plt.subplots(figsize=(8,4.7))
        ax.boxplot(groups,showfliers=False)
        ax.set_xticks(range(1,len(names)+1),names)
        ax.set_title(title+' (descriptivo, ELPD V17)')
        ax.grid(axis='y',alpha=.25)
        fig.tight_layout();fig.savefig(folder/('comparacion_'+metric+'.png'),dpi=165)
        plt.close(fig)
    keys=('p_char','p_blank','entropia_ctc','margen_char_blank',
          'dispersion_vertical_encoder','masa_vertical_maxima')
    fig,ax=plt.subplots(figsize=(10,5.2))
    series=[[num(row.get('delta_'+key)) for row in pairs] for key in keys]
    series=[[v for v in s if v is not None] for s in series]
    if all(series):
        ax.boxplot(series,showfliers=False)
        ax.axhline(0,linewidth=.8,linestyle='--')
        ax.set_xticks(range(1,len(keys)+1),
                      [k.replace('_','\n') for k in keys],fontsize=7.5)
        ax.set_title('Insercion interna - media de vecinos legitimos')
        ax.grid(axis='y',alpha=.25)
        fig.tight_layout()
        fig.savefig(folder/'diferencias_emisiones_vecinas.png',dpi=165)
    plt.close(fig)
    for gt in ('GAJ169','SUFF170'):
        matched=[r for r in pairs if r['gt']==gt]
        if not matched:continue
        rec=matched[0]
        pts=[r for r in traces if r['image_path']==rec['image_path']
             and r['indice_insercion']==rec['indice_insercion']]
        if not pts:continue
        fig,ax=plt.subplots(figsize=(8,4))
        t=[int(r['t']) for r in pts]
        ax.plot(t,[float(r['p_caracter_insertado']) for r in pts],'-o',label='p(caracter insertado)',markersize=3)
        ax.plot(t,[float(r['p_blank']) for r in pts],'-o',label='p(blank)',markersize=3)
        ax.axvline(rec['t_insertado'],linestyle='--',linewidth=.9)
        ax.set_title(f'{gt} -> {rec["rctc"]}: insercion {rec["caracter_insertado"]}')
        ax.set_xlabel('Paso temporal CTC');ax.set_ylabel('Probabilidad')
        ax.set_ylim(0,1.02);ax.legend(fontsize=8);ax.grid(alpha=.22)
        fig.tight_layout();fig.savefig(folder/('traza_'+gt+'.png'),dpi=175)
        plt.close(fig)


def cohort_german(refs,classes,pairs):
    paths={p:(code,group,status) for code,p,group,status in base.COHORT}
    internal_paths={r['image_path'] for r in pairs}
    result=[]
    for path,(code,group,status) in paths.items():
        ref=refs.get(path)
        if ref is None:raise RuntimeError('Caso aleman no encontrado en V17: '+path)
        cl=classes[path]
        result.append({'id':code,'image_path':path,'tipo_auditado_parseq':group,
                       'estado_auditoria':status,'gt':ref['gt_v17'],
                       'rctc':ref['rctc'],'tipo_error_rctc':cl['tipo'],
                       'categoria_rctc':cl['categoria'],
                       'tiene_insercion_interna_atribuible':int(path in internal_paths)})
    return result


def write_report(summary, classes, stats, pair_stats, german_rows, duration):
    c=Counter(x['tipo'] for x in classes.values())
    internal=[r for r in pair_stats if r['categoria']=='todas']
    look={r['metrica']:r['mediana'] for r in internal}
    doc=[
        '# SVTRv2-Small / RCTC — Diagnostico de inserciones internas ELPD V17',
        '',
        '## Reproduccion y datos',
        '- 735 imagenes historicas inferidas en los mismos lotes de 8; 733 GT V17 analizados.',
        '- Reproduccion completa del baseline GTC y RCTC contra sus CSV previos.',
        f'- Distribucion de errores RCTC: {dict(c)}.',
        '- 157 inserciones puras: 139 con alineamiento unico y 18 ambiguas.',
        '- 18 imagenes con inserciones realmente INTERNAS: 13 solo internas y 5 combinadas con externas.',
        '- La clasificacion antigua basada en la posicion absoluta contabilizaba 26: se reclasificaron 8 emisiones de borde (5 de prefijo y 3 de sufijo).',
        '- Las cifras son de DESARROLLO, no un test independiente.',
        '',
        '## Interpretacion de las cohortes',
        '- La posicion de insercion se determina POSTHOC mediante el GT para diagnosticar.',
        '- Las inserciones ambiguas se mantienen en el recuento por imagen, pero NO se asignan a tokens concretos.',
        '- La posicion interna exige caracteres alineados al GT a AMBOS lados; no basta con que el indice sea interior en la prediccion.',
        '- Los vecinos izquierdo y derecho se seleccionan en la MISMA prediccion, excluyendo otras inserciones.',
        '- Los controles correctos se observan pero no se consideran equivalentes por pais, longitud o dificultad.',
        '- Los tokens emitidos en matriculas con omisiones NO representan caracteres ausentes.',
        '- Las diferencias son descriptivas; NO establecen causalidad ni habilitan una regla de correccion.',
        '',
        '## Diferencias medianas, insercion interna menos vecinos correctos',
    ]
    for key in FIELDS:
        value=look.get('delta_'+key,'')
        doc.append(f'- {key}: {value if value != "" else "sin dato"}')
    doc.extend(['','## Casos alemanes de control',''])
    for r in german_rows:
        if r['tipo_auditado_parseq']=='insercion_interna' and r['estado_auditoria']=='confirmado':
            doc.append(f'- {r["id"]}: {r["gt"]} -> {r["rctc"]}, {r["categoria_rctc"]}.')
    doc.extend(['','## Limitaciones y siguiente decision',
                '- No inferir causalidad a partir de las caracteristicas seleccionadas por el GT.',
                '- El numero de errores internos es reducido (18 imagenes); no optimizar una regla exclusivamente sobre ellos.',
                '- Investigar un mecanismo local solo si hay diferencias robustas y controlar sus efectos en aciertos europeos.',
                '- Para seleccionar parametros usar solo desarrollo; no acceder al test LRLPR-26 reservado.',
                f'- Tiempo de ejecucion: {duration:.1f} segundos.', ''])
    (OUT/'informe.md').write_text('\n'.join(doc),encoding='utf-8')


def main():
    started=time.perf_counter()
    print('=== GVIS / SVTRv2-Small / RCTC / ELPD V17: INSERCIONES INTERNAS ===',flush=True)
    print('[RESTRICCIONES] Observacion: checkpoint e imagenes intactos, sin intervenciones',flush=True)
    print('[DATOS] Solo ELPD: NO LRLPR-26, NO validacion congelada, NO test reservado',flush=True)
    if (OUT.exists() and any(OUT.iterdir())) or ZIP.exists():
        raise FileExistsError('Salidas existentes, no sobrescribir: '+str(OUT)+' / '+str(ZIP))
    import matplotlib
    matplotlib.use('Agg')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU requerida para inferencia OpenOCR')
    if base.git_commit(base.OPENOCR)!=base.EXPECTED_COMMIT:
        raise RuntimeError('La version OpenOCR difiere de la usada en las pruebas anteriores')
    if base.digest(base.WEIGHTS)!=base.EXPECTED_SHA:
        raise RuntimeError('Los pesos SVTRv2-Small no coinciden con el checkpoint validado')
    v17,historical,refs=load_elp_references()
    classes={path:classify_one(ref) for path,ref in refs.items()}
    counts=assert_expected_cohorts(classes)
    reclassified=reclassified_edge_insertions(refs,classes)
    print('[COHORTES]',dict(counts),flush=True)
    print('[TAXONOMIA] 18 inserciones realmente internas; '
          '8 emisiones reclasificadas de internas a borde',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    recog,(_,smtr),torch=base.load_model()
    gtc,rctc,decoder=diag.load_ctc_decoder_and_modules(recog)
    print('[MODELO]',torch.cuda.get_device_name(0),'| blank id=0',flush=True)
    # Capturar todas las muestras V17 sin filtrar ni reordenar antes de la
    # inferencia: el padding OpenOCR depende de la composicion del lote.
    labels={('ELPD',path):'analizar' for path in refs}
    original_frm_out=frm.OUT
    try:
        frm.OUT=OUT
        predictions,features=frm.infer_elpd(
            recog,smtr,gtc,rctc,decoder,torch,v17,historical,labels)
    finally:
        frm.OUT=original_frm_out
    if len(predictions)!=EXPECTED_V17 or len(features)!=EXPECTED_V17:
        raise RuntimeError('No se han capturado las 733 predicciones y FRM completos')
    for path,(gtc_raw,rctc_raw,prob,logits) in predictions.items():
        ref=refs[path]
        if base.normalize(gtc_raw)!=ref['gtc'] or base.normalize(rctc_raw)!=ref['rctc']:
            raise RuntimeError('Prediccion GTC/RCTC distinta del baseline: '+path)
        if prob.shape!=logits.shape or not torch.isfinite(logits).all():
            raise RuntimeError('Logits RCTC invalidos: '+path)
    print('[REPRODUCCION] GTC+RCTC ELPD 733/733; FRM reconstructible 733/733',flush=True)

    index_to_char={c:i for i,c in enumerate(decoder.character)}
    if len(index_to_char)!=len(decoder.character):
        raise RuntimeError('Diccionario RCTC ambiguo')
    image_rows=[];token_rows=[];tokens_by_path={};trace_lookup={}
    for ix,path in enumerate(sorted(predictions),1):
        gtc_raw,rctc_raw,prob,logits=predictions[path]
        ref=refs[path];gt=ref['gt_v17'];pred=ref['rctc'];cls=classes[path]
        runs,reconstructed=diag.get_runs(prob,logits,decoder.character,torch)
        if base.normalize(reconstructed)!=pred:
            raise RuntimeError('Alineamiento CTC incompatible: '+path)
        rows=compute_token_rows(path,gt,pred,runs,features[path],torch,cls)
        if len(rows)!=len(pred):
            raise RuntimeError('Numero de emisiones distinto a caracteres RCTC: '+path)
        tokens_by_path[path]=rows;token_rows.extend(rows)
        image_rows.append({
            'image_path':path,'gt_v17':gt,'gtc':ref['gtc'],'rctc':pred,
            'rctc_raw':rctc_raw,'tipo_error':cls['tipo'],
            'categoria':cls['categoria'],'alineamiento_unico':int(cls['indices'] is not None),
            'indices_inserciones':';'.join(map(str,cls['indices'] or [])),
            'n_inserciones_internas':cls['n_internas'],
            'n_inserciones_iniciales':cls['n_iniciales'],
            'n_inserciones_finales':cls['n_finales'],
            'T_ctc':int(prob.shape[0]),'n_rachas_crudas':len(runs),
            'n_caracteres_alfanumericos':len(rows),
        })
        if cls['n_internas']:
            trace_lookup[path]=predictions[path]
        if ix%100==0 or ix==EXPECTED_V17:
            print(f'[ANALISIS] {ix}/{EXPECTED_V17} · {time.perf_counter()-started:.1f}s',flush=True)
    pairs=make_pairs(sorted(predictions),tokens_by_path,classes,features,torch)
    traces=trace_internal(sorted(trace_lookup),trace_lookup,tokens_by_path,
                          classes,index_to_char,features,torch)
    # Aplicar nombres de clase de verdad, no texto construido por heuristicas.
    for tr in traces:
        tr['caracter_argmax']=decoder.character[tr['clase_argmax']]
    german=cohort_german(refs,classes,pairs)
    tstats=stats_tokens(token_rows)
    pstats=stats_pairs(pairs)
    image_rows.sort(key=lambda r:r['image_path'])
    pair_columns=list(pairs[0])
    trace_columns=list(traces[0])
    write_csv(OUT/'predicciones_clasificadas_v17.csv',image_rows,list(image_rows[0]))
    write_csv(OUT/'emisiones_ctc_encoder_frm.csv',token_rows,list(token_rows[0]))
    write_csv(OUT/'inserciones_internas_atribuibles.csv',pairs,pair_columns)
    write_csv(OUT/'reclasificaciones_borde.csv',reclassified,list(reclassified[0]))
    write_csv(OUT/'trazas_ctc_internas.csv',traces,trace_columns)
    write_csv(OUT/'estadisticas_por_clase.csv',tstats,list(tstats[0]))
    write_csv(OUT/'comparaciones_con_vecinos.csv',pstats,list(pstats[0]))
    write_csv(OUT/'cohorte_alemana.csv',german,list(german[0]))
    make_figures(token_rows,pairs,traces,OUT/'visuales')
    elapsed=time.perf_counter()-started
    summary={'modelo':'SVTRv2-Small','decoder':'RCTC','dataset':'ELPD V17',
             'checkpoint_sha256':base.EXPECTED_SHA,
             'openocr_commit':base.EXPECTED_COMMIT,
             'n_inferidas_historicas':EXPECTED_BASELINE,
             'n_auditadas_v17':EXPECTED_V17,
             'errores':dict(Counter(r['tipo_error'] for r in image_rows)),
             'categorias':dict(counts),
             'imagenes_inserciones_internas':EXPECTED_ANY_INTERNAL,
             'imagenes_solo_internas':EXPECTED_ONLY_INTERNAL,
             'imagenes_internas_y_externas':counts['internas_y_externas'],
             'reclasificaciones_de_interna_a_borde':len(reclassified),
             'n_emisiones_internas_atribuibles':len(pairs),
             'n_emisiones_ctc':len(token_rows),
             'n_tiempos_traza':len(traces),
             'cohorte_alemana':len(german),'tiempo_s':round(elapsed,2),
             'restricciones':'sin entrenamiento; pesos e imagenes originales; solo observacion',
             'limitacion':'GT y alineamientos usados solo en analisis retrospectivo'}
    (OUT/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_report(summary,classes,tstats,pstats,german,elapsed)
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    lines=[f'{base.digest(p)}  {p.relative_to(OUT).as_posix()}' for p in files]
    (OUT/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in sorted(x for x in OUT.rglob('*') if x.is_file()):
            z.write(p,arcname=(OUT.name+'/'+p.relative_to(OUT).as_posix()))
    print('[RESULTADOS] Reproduccion GTC+RCTC 733/733',flush=True)
    print('[INSERCIONES] 157 puras; 139 alineadas, 18 ambiguas; '
          '18 con insercion realmente interna (13 solo internas + 5 mixtas)',flush=True)
    print('[SALIDA]',OUT,flush=True)
    print('[ZIP]',ZIP,flush=True)
    print('[TIEMPO]',round(time.perf_counter()-started,1),'s',flush=True)


if __name__=='__main__':
    main()
