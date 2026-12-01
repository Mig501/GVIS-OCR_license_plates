#!/usr/bin/env python3
"""Comparacion multi-arquitectura sobre ELPD V17, sin inferencia ni CLI.

Ubicacion en Legio2:
  scripts/analysis/parseq/compare_parseq_svtrv2_mdiff4str_german_insertions.py

Lee 733 GT V17 verificados de PARSeq y las predicciones originales 735 de
PARSeq, SVTRv2-Small y MDiff4STR-Small. Recalcula siempre EM/CER frente al MISMO
GT V17. El GT antiguo de los CSV de modelos NO se usa para la evaluacion.

Incluye la cohorte visual de matrículas alemanas con dos sellos (27 imagenes),
con controles provisionales separados. No modifica imagenes, GT ni modelos.

Salida:
 results/analysis/PARSeq/ELPD/comparacion_arquitecturas_inserciones_alemanas/
 results/analysis/PARSeq/ELPD/PARSeq_ELPD_Comparacion_Arquitecturas_Inserciones_Alemanas.zip

Requisitos: Python >=3.10, Pillow, matplotlib; no necesita GPU ni pytorch.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import zipfile

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
GT_V17 = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
BASELINES = {
    'PARSeq': PROJECT / 'results/baselines/ELPD/parseq_pretrained_full_735/predictions.csv',
    'SVTRv2-Small': PROJECT / 'results/baselines/ELPD/svtrv2_small_full_735/predictions.csv',
    'MDiff4STR-Small': PROJECT / 'results/baselines/ELPD/mdiff4str_small_full_735/predictions.csv',
}
ELPD_ROOT = DATASETS / 'processed/ELPD_LPO'
OUT = PROJECT / 'results/analysis/PARSeq/ELPD/comparacion_arquitecturas_inserciones_alemanas'
ZIP = OUT.parent / 'PARSeq_ELPD_Comparacion_Arquitecturas_Inserciones_Alemanas.zip'
EXPECTED_V17 = 733
EXPECTED_BASE = 735
MODELS = tuple(BASELINES)

# Cohorte revisada visualmente en noviembre de 2026. Se integra como datos
# verificados por el investigador para no depender de subir otro CSV al cluster.
# Identificador, ruta exacta, grupo y nivel de confirmacion.
COHORT = [
    ('V17-033', 'images/test__DANKE82.png', 'insercion_interna', 'confirmado'),
    ('V17-049', 'images/test__HDNE8880.png', 'control', 'confirmado'),
    ('V17-068', 'images/test__WANNE685.JPG', 'insercion_interna', 'confirmado'),
    ('V17-167', 'images/train__ABGAP33.png', 'control', 'confirmado'),
    ('V17-180', 'images/train__ANCL550.png', 'control', 'confirmado'),
    ('V17-269', 'images/train__BLAM414.png', 'control', 'confirmado'),
    ('V17-331', 'images/train__CRX110.png', 'control', 'provisional'),
    ('V17-372', 'images/train__DUS170.png', 'insercion_interna', 'confirmado'),
    ('V17-435', 'images/train__FOW653.png', 'control', 'confirmado'),
    ('V17-469', 'images/train__GAJ169.JPG', 'insercion_interna', 'confirmado'),
    ('V17-479', 'images/train__HGAA7034.JPG', 'control', 'confirmado'),
    ('V17-482', 'images/train__HHSE457H.png', 'control', 'confirmado'),
    ('V17-483', 'images/train__HKH2245.png', 'control', 'provisional'),
    ('V17-494', 'images/train__INA6310.JPG', 'control', 'confirmado'),
    ('V17-507', 'images/train__KSC124.png', 'control', 'confirmado'),
    ('V17-512', 'images/train__LA5079.JPG', 'control', 'confirmado'),
    ('V17-524', 'images/train__MAP7563.JPG', 'control', 'confirmado'),
    ('V17-526', 'images/train__MBCL600.JPG', 'control', 'confirmado'),
    ('V17-533', 'images/train__MGX1234.JPG', 'control', 'confirmado'),
    ('V17-554', 'images/train__PELN212.JPG', 'control', 'confirmado'),
    ('V17-596', 'images/train__SLSC56.JPG', 'control', 'confirmado'),
    ('V17-597', 'images/train__SMB2062.JPG', 'control', 'confirmado'),
    ('V17-598', 'images/train__SMB2078.JPG', 'control', 'confirmado'),
    ('V17-599', 'images/train__SMC1735.JPG', 'control', 'confirmado'),
    ('V17-606', 'images/train__SUFF170.JPG', 'insercion_interna', 'confirmado'),
    ('V17-645', 'images/train__WOBAV151.JPG', 'control', 'confirmado'),
    ('V17-646', 'images/train__WOBNP301.JPG', 'control', 'confirmado'),
]
ALNUM = re.compile(r'^[A-Z0-9]+$')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path, required, expected=None):
    if not path.is_file():
        raise FileNotFoundError(f'No existe el CSV requerido: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'Columnas ausentes en {path}: {sorted(missing)}')
        rows = list(reader)
    if expected is not None and len(rows) != expected:
        raise ValueError(f'{path}: filas {len(rows)}, esperadas {expected}')
    return rows


def normalize(text):
    return ''.join(ch for ch in str(text).upper() if ('A' <= ch <= 'Z') or ('0' <= ch <= '9'))


def pathkey(s):
    value = str(s).strip().replace('\\', '/')
    p = Path(value)
    if p.is_absolute() or '..' in p.parts or len(p.parts) != 2 or p.parts[0] != 'images':
        raise ValueError(f'Ruta ELPD relativa no valida: {s!r}')
    return p.as_posix()


def by_image(rows, label):
    result = {}
    for r in rows:
        key = pathkey(r['image_path'])
        if key in result:
            raise ValueError(f'Ruta duplicada {label}: {key}')
        result[key] = r
    return result


def edit_distance(a, b):
    prior = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prior[j] + 1, prior[j - 1] + (ca != cb)))
        prior = cur
    return prior[-1]


def is_subseq(short, long):
    it = iter(long)
    return all(any(c == target for c in it) for target in short)


def insertion_position_class(gt, pred):
    """Classes validas para TODAS las alineaciones posibles de una subsecuencia.

    No infiere una localizacion concreta con caracteres repetidos si hay
    multiples alineaciones. 'interna' exige que la insercion sea un unico
    bloque interior en todas las alineaciones compatibles.
    """
    if len(pred) <= len(gt) or not is_subseq(gt, pred):
        return ''
    classes = set()
    seen = 0

    def recurse(i, start, used):
        nonlocal seen
        if i == len(gt):
            seen += 1
            retained = set(used)
            extra = [j for j in range(len(pred)) if j not in retained]
            runs = []
            for k in extra:
                if not runs or k != runs[-1][-1] + 1:
                    runs.append([k])
                else:
                    runs[-1].append(k)
            if len(runs) != 1:
                classes.add('mixta_multibloque')
            elif runs[0][0] == 0:
                classes.add('inicial')
            elif runs[0][-1] == len(pred) - 1:
                classes.add('final')
            else:
                classes.add('interna')
            return
        for j in range(start, len(pred)):
            if pred[j] == gt[i]:
                recurse(i + 1, j + 1, used + [j])

    recurse(0, 0, [])
    return next(iter(classes)) if len(classes) == 1 else 'posicion_ambigua'


def classify(gt, pred):
    if gt == pred:
        return 'correcta', ''
    if len(pred) > len(gt) and is_subseq(gt, pred):
        return 'insercion_pura', insertion_position_class(gt, pred)
    if len(pred) < len(gt) and is_subseq(pred, gt):
        return 'omision_pura', ''
    if len(pred) == len(gt):
        return 'otro_igual_longitud', ''
    return 'mixto_o_distinta_longitud', ''


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    v = read_csv(GT_V17, ['image_path', 'ground_truth', 'prediction_normalized', 'exact_match'], EXPECTED_V17)
    v_by = by_image(v, 'V17')
    if sum(r['ground_truth'].strip() == r['prediction_normalized'].strip() for r in v) != 517:
        raise ValueError('ELPD V17 no reproduce los 517 aciertos esperados de PARSeq')
    for path, r in v_by.items():
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if not ALNUM.fullmatch(gt) or (pred and not ALNUM.fullmatch(pred)):
            raise ValueError(f'GT o prediccion V17 no normalizados: {path}')
        em = r['exact_match'].strip().lower() in {'1', 'true', 'yes'}
        if em != (gt == pred):
            raise ValueError(f'Exact Match V17 inconsistente: {path}')

    preds = {}
    for model, p in BASELINES.items():
        rows = read_csv(p, ['image_path', 'prediction_normalized'], EXPECTED_BASE)
        mp = by_image(rows, model)
        if not set(v_by).issubset(mp):
            raise ValueError(f'{model}: faltan {len(set(v_by) - set(mp))} imagenes V17')
        for key in v_by:
            if normalize(mp[key]['prediction_normalized']) != mp[key]['prediction_normalized'].strip():
                raise ValueError(f'{model}: prediccion no normalizada en {key}')
        preds[model] = mp
    discrepancies = [key for key, r in v_by.items() if preds['PARSeq'][key]['prediction_normalized'].strip() != r['prediction_normalized'].strip()]
    if discrepancies:
        raise RuntimeError('Las predicciones PARSeq V17 y PARSeq full_735 difieren: '
                           + ', '.join(discrepancies[:8]) + '. Revisar versiones antes de comparar.')
    cohort = {path: {'id': sid, 'grupo': group, 'nivel': level} for sid, path, group, level in COHORT}
    if len(cohort) != 27 or len({sid for sid, *_ in COHORT}) != 27 or not set(cohort).issubset(v_by):
        raise ValueError('La cohorte alemana visual de 27 imagenes no coincide con V17')
    for key, c in cohort.items():
        gt, pred = v_by[key]['ground_truth'].strip(), v_by[key]['prediction_normalized'].strip()
        if c['grupo'] == 'insercion_interna' and not (len(pred) > len(gt) and is_subseq(gt, pred)
                                                        and insertion_position_class(gt, pred) in {'interna', 'posicion_ambigua'}):
            raise ValueError(f'No corresponde a insercion interna visual confirmada: {key}: {gt} -> {pred}')
        if c['grupo'] == 'control' and gt != pred:
            raise ValueError(f'Control aleman ya no coincide con GT: {key}')
    return v_by, preds, cohort


def compute(v_by, preds, cohort):
    details = []
    wide = []
    for path in sorted(v_by):
        gt = v_by[path]['ground_truth'].strip()
        c = cohort.get(path, {})
        rec = {'image_path': path, 'gt_v17': gt,
               'id_auditoria': c.get('id', ''), 'grupo_cohorte': c.get('grupo', 'fuera_cohorte'),
               'nivel_validacion': c.get('nivel', '')}
        for model in MODELS:
            prediction = preds[model][path]['prediction_normalized'].strip()
            category, position = classify(gt, prediction)
            dist = edit_distance(gt, prediction)
            fields = {'image_path': path, 'gt_v17': gt, 'modelo': model,
                      'prediccion': prediction, 'EM': int(gt == prediction),
                      'CER_ediciones': dist, 'longitud_gt': len(gt),
                      'categoria_error': category, 'posicion_insercion': position,
                      'grupo_cohorte': c.get('grupo', 'fuera_cohorte'),
                      'nivel_validacion': c.get('nivel', ''), 'id_auditoria': c.get('id', '')}
            details.append(fields)
            rec['pred_' + model] = prediction
            rec['categoria_' + model] = category
            rec['posicion_' + model] = position
            rec['ediciones_' + model] = dist
        wide.append(rec)
    return details, wide


def aggregate(details, cohort):
    categories = [
        ('ELPD V17, completo', lambda r: True),
        ('Alemana, 5 inserciones internas PARSeq', lambda r: r['grupo_cohorte']=='insercion_interna'),
        ('Alemana, 20 controles confirmados', lambda r: r['grupo_cohorte']=='control' and r['nivel_validacion']=='confirmado'),
        ('Alemana, 2 controles provisionales', lambda r: r['grupo_cohorte']=='control' and r['nivel_validacion']=='provisional'),
        ('Alemana, cohorte principal 25', lambda r: r['nivel_validacion']=='confirmado'),
    ]
    result=[]
    for name, filt in categories:
        for model in MODELS:
            group = [r for r in details if r['modelo']==model and filt(r)]
            if not group:
                continue
            n=len(group)
            ok=sum(r['EM'] for r in group)
            edits=sum(r['CER_ediciones'] for r in group)
            chars=sum(r['longitud_gt'] for r in group)
            types=Counter(r['categoria_error'] for r in group)
            positions=Counter(r['posicion_insercion'] for r in group if r['categoria_error']=='insercion_pura')
            result.append({'cohorte':name,'modelo':model,'imagenes':n,'aciertos_EM':ok,
                           'EM_pct':round(100*ok/n,3),'CER_pct':round(100*edits/chars,3),
                           'inserciones_puras':types['insercion_pura'],
                           'inserciones_internas_inequivocas':positions['interna'],
                           'inserciones_ambiguedad_posicion':positions['posicion_ambigua'],
                           'omisiones_puras':types['omision_pura'],
                           'otros_errores':n-ok-types['insercion_pura']-types['omision_pura']})
    return result


def cases(wide):
    out=[]
    for r in wide:
        if r['grupo_cohorte'] == 'insercion_interna':
            out.append(dict(r, **{'SVTR_acierta': int(r['pred_SVTRv2-Small']==r['gt_v17']),
                                  'MDiff_acierta': int(r['pred_MDiff4STR-Small']==r['gt_v17']),
                                  'ambos_aciertan': int(r['pred_SVTRv2-Small']==r['gt_v17'] and r['pred_MDiff4STR-Small']==r['gt_v17'])}))
    if len(out)!=5:
        raise RuntimeError(f'No se han localizado las cinco inserciones alemanas: {len(out)}')
    return out


def make_charts(agg, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=['ELPD V17, completo','Alemana, 5 inserciones internas PARSeq',
            'Alemana, 20 controles confirmados']
    fig,ax=plt.subplots(figsize=(11,4.4))
    xs=range(len(groups))
    for i,model in enumerate(MODELS):
        vals=[next(r['EM_pct'] for r in agg if r['cohorte']==g and r['modelo']==model) for g in groups]
        ax.bar([j+(i-1)*0.25 for j in xs],vals,width=.23,label=model)
    ax.set_xticks(list(xs),['ELPD V17 (733)','5 inserciones alemanas','20 controles alemanes'])
    ax.set_ylim(0,105)
    ax.set_ylabel('Exact Match (%)')
    ax.set_title('Comparacion con GT ELPD V17 comun')
    ax.legend(loc='lower left')
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(outdir/'comparacion_em.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.1))
    groups=['ELPD V17, completo','Alemana, 5 inserciones internas PARSeq',
            'Alemana, 20 controles confirmados']
    xs=range(len(groups))
    for i,model in enumerate(MODELS):
        vals=[next(r['inserciones_puras'] for r in agg if r['cohorte']==g and r['modelo']==model) for g in groups]
        ax.bar([j+(i-1)*.25 for j in xs], vals,width=.23,label=model)
    ax.set_xticks(list(xs),['ELPD V17 (733)','5 inserciones alemanas','20 controles alemanes'])
    ax.set_ylabel('Errores de insercion pura (casos)')
    ax.set_title('Inserciones puras por arquitectura y cohorte')
    ax.legend()
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(outdir/'comparacion_inserciones.png',dpi=180)
    plt.close(fig)


def contact_sheet(wide, root, filename, title):
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    items=sorted(wide,key=lambda r:r['id_auditoria'])
    cell_w, cell_h, cols=510,174,3
    rows=(len(items)+cols-1)//cols
    page=Image.new('RGB',(cols*cell_w,54+rows*cell_h),(246,247,249))
    dr=ImageDraw.Draw(page)
    font=ImageFont.load_default()
    dr.text((18,20), title,fill=(10,35,65),font=font)
    for i,r in enumerate(items):
        x= (i%cols)*cell_w+12
        y= (i//cols)*cell_h+54
        dr.rounded_rectangle((x,y,x+cell_w-18,y+cell_h-12),radius=8,fill=(255,255,255),outline=(185,190,195),width=1)
        rel=Path(r['image_path'])
        pic=(root/rel).resolve()
        if not pic.is_relative_to(root.resolve()) or not pic.is_file():
            raise FileNotFoundError(f'Falta imagen original para hoja de contacto: {pic}')
        with Image.open(pic) as im:
            img=ImageOps.contain(im.convert('RGB'),(220,82))
        page.paste(img,(x+8,y+8))
        dr.text((x+238,y+12),r['id_auditoria']+'  GT: '+r['gt_v17'],fill=(10,35,65),font=font)
        dr.text((x+238,y+30),r['grupo_cohorte']+' / '+r['nivel_validacion'],fill=(85,85,85),font=font)
        for j,model in enumerate(MODELS):
            p=r['pred_'+model]
            good=p==r['gt_v17']
            dr.text((x+10,y+98+j*18),model+': '+(p if p else '[VACIA]'),
                    fill=(5,110,60) if good else (155,45,33),font=font)
    page.save(filename,optimize=True)


def report(agg, case_rows, wide, outdir, input_hashes):
    rows={ (r['cohorte'],r['modelo']):r for r in agg }
    lines=['# Comparacion de arquitecturas OCR en ELPD V17', '',
           '## Protocolo',
           '- Predicciones preentrenadas (zero-shot) previamente calculadas: PARSeq, SVTRv2-Small y MDiff4STR-Small.',
           '- Se recalculan EM y CER sobre **el mismo GT V17 verificado** para 733 imagenes. No se reutiliza el GT candidato de las baselines 735.',
           '- Se comparan por `image_path`, no por orden de filas ni por texto de matricula.',
           '- Las 5 inserciones internas alemanas, 20 controles confirmados y 2 provisionales se obtuvieron por auditoria visual previa.',
           '- La cohorte alemana se selecciono a partir de errores PARSeq. No es muestra aleatoria ni test independiente.',
           '- La posicion de insercion puede ser ambigua; la clase automatica nunca sustituye a la auditoria visual.',
           '', '## Metricas por cohorte', '',
           '| Cohorte | Modelo | N | EM (%) | CER (%) | Inserciones puras |',
           '|---|---|---:|---:|---:|---:|']
    for r in agg:
        lines.append(f"| {r['cohorte']} | {r['modelo']} | {r['imagenes']} | {r['EM_pct']:.2f} | {r['CER_pct']:.2f} | {r['inserciones_puras']} |")
    lines.extend(['','## Cinco inserciones alemanas de PARSeq','',
                  '| ID | GT | PARSeq | SVTRv2-Small | MDiff4STR-Small |',
                  '|---|---|---|---|---|'])
    for r in case_rows:
        lines.append(f"| {r['id_auditoria']} | {r['gt_v17']} | {r['pred_PARSeq']} | {r['pred_SVTRv2-Small']} | {r['pred_MDiff4STR-Small']} |")
    solved_svtr=sum(r['SVTR_acierta'] for r in case_rows)
    solved_mdiff=sum(r['MDiff_acierta'] for r in case_rows)
    lines.extend(['', f'- SVTRv2-Small reconoce exactamente {solved_svtr}/5 casos donde PARSeq inserta.',
                  f'- MDiff4STR-Small reconoce exactamente {solved_mdiff}/5 casos donde PARSeq inserta.',
                  '- Un modelo puede evitar la insercion y aun cometer sustituciones u omisiones. Comparar EM, CER y categoria.',
                  '', '## Interpretacion y proximo experimento',
                  '- Si otro OCR reconoce un caso concreto, demuestra una diferencia de comportamiento, no identifica por si solo la causa interna de PARSeq.',
                  '- Si los otros modelos tambien insertan en el mismo lugar, estudiar elementos visuales compartidos, alineamiento y representaciones.',
                  '- Si los otros modelos no insertan pero fallan por otros motivos, no presentar el resultado como solucion al OCR completo.',
                  '- Si la diferencia por arquitectura es prometedora, inspeccionar pares de imagen y prediccion sin modificar la imagen.',
                  '- **No** seleccionar hiperparametros ni arquitectura final usando un test reservado.',
                  '', '## Procedencia (SHA-256)', ''])
    for key,h in input_hashes.items():
        lines.append(f'- `{key}`: `{h}`')
    (outdir/'informe_comparativo.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'SVTRv2-Small_5_correct':solved_svtr,'MDiff4STR-Small_5_correct':solved_mdiff}


def main():
    print('=== GVIS / PARSEQ ELPD / COMPARACION INTER-ARQUITECTURAS ===',flush=True)
    v_by,preds,cohort=inputs()
    print('[VALIDADO] 733 GT V17, 735 predicciones por modelo, 27 casos alemanes auditados.',flush=True)
    if OUT.exists() or ZIP.exists():
        raise FileExistsError(f'La salida ya existe; se evita sobrescribir: {OUT} / {ZIP}')
    details,wide=compute(v_by,preds,cohort)
    aggregate_rows=aggregate(details,cohort)
    special=cases(wide)
    images=[r for r in wide if r['grupo_cohorte']!='fuera_cohorte']
    images_confirmed=[r for r in images if r['nivel_validacion']=='confirmado']
    assert len(images)==27 and len(images_confirmed)==25
    hashes={'GT_V17':sha256(GT_V17),**{m:sha256(p) for m,p in BASELINES.items()}}

    OUT.mkdir(parents=True,exist_ok=False)
    dcols=['image_path','gt_v17','modelo','prediccion','EM','CER_ediciones','longitud_gt',
           'categoria_error','posicion_insercion','grupo_cohorte','nivel_validacion','id_auditoria']
    wcols=['image_path','gt_v17','id_auditoria','grupo_cohorte','nivel_validacion']
    for m in MODELS:
        wcols.extend(['pred_'+m,'categoria_'+m,'posicion_'+m,'ediciones_'+m])
    acols=['cohorte','modelo','imagenes','aciertos_EM','EM_pct','CER_pct','inserciones_puras',
           'inserciones_internas_inequivocas','inserciones_ambiguedad_posicion','omisiones_puras','otros_errores']
    write_csv(OUT/'predicciones_comparadas_v17.csv', details,dcols)
    write_csv(OUT/'comparacion_por_imagen_v17.csv',wide,wcols)
    write_csv(OUT/'metricas_por_cohorte.csv',aggregate_rows,acols)
    write_csv(OUT/'cohorte_alemana_27_casos.csv',images,wcols)
    write_csv(OUT/'cinco_inserciones_alemanas.csv',special,wcols+['SVTR_acierta','MDiff_acierta','ambos_aciertan'])
    (OUT/'visuales').mkdir()
    make_charts(aggregate_rows,OUT/'visuales')
    contact_sheet(images_confirmed,ELPD_ROOT,OUT/'visuales'/'cohorte_alemana_confirmada.png',
                  'PARSeq / SVTRv2-Small / MDiff4STR-Small - 25 casos confirmados')
    contact_sheet(special,ELPD_ROOT,OUT/'visuales'/'cinco_inserciones_alemanas.png',
                  '5 inserciones internas alemanas: comparacion de modelos')
    checks=report(aggregate_rows,special,wide,OUT,hashes)
    summary={'images_gt_v17':733,'images_original_baseline':735,
             'models':list(MODELS),'german_confirmed_insertions':5,
             'german_confirmed_controls':20,'german_provisional_controls':2,
             'GT_from':'ELPD V17 corrected verified (733)', 'input_sha256':hashes,
             'comparison':checks, 'metrics':aggregate_rows,
             'limitations':['Selection of German cohort based on PARSeq errors',
                            'Predictions from original 735-image baselines; original GT ignored',
                            'Classification of pure insertions may have ambiguous alignment',
                            'No inference, no weights changed, no causal architectural conclusion']}
    (OUT/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    (OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha256(f)}  {f.relative_to(OUT).as_posix()}\n' for f in files),encoding='utf-8')
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            z.write(p,arcname=OUT.name+'/'+p.relative_to(OUT).as_posix())
    for model in MODELS:
        r=next(r for r in aggregate_rows if r['cohorte']=='ELPD V17, completo' and r['modelo']==model)
        print(f"[GLOBAL] {model}: {r['aciertos_EM']}/733 EM={r['EM_pct']:.2f}% CER={r['CER_pct']:.2f}% inserciones={r['inserciones_puras']}",flush=True)
    for row in special:
        print(f"[ALEMANA] {row['id_auditoria']} GT={row['gt_v17']} PARSeq={row['pred_PARSeq']} SVTR={row['pred_SVTRv2-Small']} MDiff={row['pred_MDiff4STR-Small']}",flush=True)
    print('[SALIDA]',OUT,flush=True)
    print('[ZIP]',ZIP,flush=True)
    print('=== COMPARACION COMPLETADA ===',flush=True)


if __name__ == '__main__':
    main()
