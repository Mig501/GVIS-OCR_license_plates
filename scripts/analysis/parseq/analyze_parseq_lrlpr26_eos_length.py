#!/usr/bin/env python3
"""Diagnostico de EOS y longitud de PARSeq en LRLPR-26 (HR val 10k).

Ruta: scripts/analysis/parseq/analyze_parseq_lrlpr26_eos_length.py
Task: GVIS: Ejecutar en GPU. Sin argumentos CLI.

Compara decodificacion autorregresiva AR (refine_iters=0) y salida refinada
REF (refine_iters=1). Extrae p(EOS), logit/margen EOS, primer EOS, longitudes,
clases de error y vistas originales. Reproduce estrictamente las predicciones
REF del baseline existente ANTES de escribir resultados.

No modifica pesos, imagenes, etiquetas ni politica del corrector previo.
ADVERTENCIA: etiquetas de LRLPR-26 con estado annotation_unverified.
Todos los GT de este conjunto tienen 7 caracteres: p(EOS)@7 utiliza la longitud
conocida a efectos de diagnostico, NO es un metodo desplegable por si solo.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import zipfile

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
MANIFEST = DATASETS / 'processed/LRLPR-26_LPO/val_manifest.csv'
BASELINE = PROJECT / 'results/baselines/LRLPR-26/parseq_pretrained_val10k/predictions.csv'
IMAGE_ROOT = DATASETS / 'raw/LRLPR-26/selected_hr/train'
OUTPUT = PROJECT / 'results/analysis/PARSeq/LRLPR-26/diagnostico_eos_longitud'
OUTPUT_ZIP = OUTPUT.parent / 'PARSeq_LRLPR26_Diagnostico_EOS_Longitud.zip'
TORCH_HOME = DATASETS / 'models/torch_hub'
EXPECTED_IMAGES, EXPECTED_TRACKS = 10000, 2000
BATCH_SIZE = 8
SEED = 42
TARGET_LENGTH = 7
MAX_PLOT_STEP = 12
STAGES = ('AR', 'REF')
GROUPS = ('correcta', 'insercion_pura', 'omision_pura', 'sustitucion_o_longitud_igual', 'mixto')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def normalize(x):
    return re.sub('[^A-Z0-9]', '', str(x).upper())


def load_csv(path, cols):
    if not path.is_file():
        raise FileNotFoundError(f'No existe: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(cols) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'Columnas que faltan en {path}: {sorted(missing)}')
        return list(reader)


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def is_subsequence(shorter, longer):
    pos = 0
    for c in longer:
        if pos < len(shorter) and c == shorter[pos]:
            pos += 1
    return pos == len(shorter)


def edit_class(gt, pred):
    if pred == gt:
        return 'correcta'
    if len(pred) > len(gt) and is_subsequence(gt, pred):
        return 'insercion_pura'
    if len(pred) < len(gt) and is_subsequence(pred, gt):
        return 'omision_pura'
    if len(pred) == len(gt):
        return 'sustitucion_o_longitud_igual'
    return 'mixto'


def load_inputs():
    fields_m = {'image_path', 'source_path', 'track_id', 'view_id', 'text_normalized',
                'label_status', 'split', 'scenario', 'plate_layout'}
    fields_b = {'image_path', 'track_id', 'source_path', 'ground_truth',
                'prediction_normalized', 'scenario', 'plate_layout'}
    manifest = load_csv(MANIFEST, fields_m)
    baseline = load_csv(BASELINE, fields_b)
    if len(manifest) != EXPECTED_IMAGES or len(baseline) != EXPECTED_IMAGES:
        raise ValueError(f'Esperadas {EXPECTED_IMAGES} filas; manifest={len(manifest)} baseline={len(baseline)}')
    lookup = {r['image_path']: r for r in baseline}
    if len(lookup) != EXPECTED_IMAGES:
        raise ValueError('Imagenes duplicadas en baseline')
    seen = set()
    tracks = defaultdict(list)
    by_group = Counter()
    for row in manifest:
        key = row['image_path']
        if key in seen or key not in lookup:
            raise ValueError(f'Ruta repetida o sin baseline: {key}')
        seen.add(key)
        ref = lookup[key]
        for mk, bk in [('source_path','source_path'), ('track_id','track_id'),
                       ('scenario','scenario'), ('plate_layout','plate_layout'),
                       ('text_normalized','ground_truth')]:
            if row[mk] != ref[bk]:
                raise ValueError(f'Diferencia baseline-manifest en {mk}: {key}')
        if (row['label_status'] != 'annotation_unverified' or row['split'] != 'val'
                or row['scenario'] not in ('Scenario-A', 'Scenario-B')
                or row['plate_layout'] not in ('Brazilian', 'Mercosur')):
            raise ValueError(f'Etiqueta, split o clase inesperados: {key}')
        gt = row['text_normalized'].strip()
        if len(gt) != TARGET_LENGTH or normalize(gt) != gt:
            raise ValueError(f'GT longitud inesperada: {key}: {gt}')
        src = Path(row['source_path'])
        ext = '.png' if row['scenario'] == 'Scenario-A' else '.jpg'
        expected = f'train/{row["track_id"]}/hr-{row["view_id"]}{ext}'
        if src.is_absolute() or '..' in src.parts or src.as_posix() != expected:
            raise ValueError(f'Ruta fuente inesperada: {src}')
        path = (IMAGE_ROOT / src.relative_to('train')).resolve()
        if not path.is_relative_to(IMAGE_ROOT.resolve()) or not path.is_file():
            raise FileNotFoundError(f'Imagen no encontrada o ruta no permitida: {path}')
        row['_image'] = path
        row['_gt'] = gt
        row['_ref'] = ref['prediction_normalized']
        if row['_ref'] != normalize(row['_ref']):
            raise ValueError(f'Prediccion baseline no normalizada: {key}')
        tracks[row['track_id']].append(row)
        by_group[(row['scenario'], row['plate_layout'])] += 1
    if len(tracks) != EXPECTED_TRACKS:
        raise ValueError(f'Esperados {EXPECTED_TRACKS} tracks, hay {len(tracks)}')
    for track, images in tracks.items():
        if (len(images) != 5 or len({r['_gt'] for r in images}) != 1
                or {r['view_id'] for r in images} != {'001','002','003','004','005'}):
            raise ValueError(f'Track no contiene cinco vistas coherentes: {track}')
    return manifest, dict(sorted(by_group.items()))


def round_or_none(x, n=7):
    return None if x is None else round(float(x), n)


def stage_info(raw, probs_i, logits_i, eos_id):
    """p(EOS) para pasos disponibles; 0-based t: t=7 es fin tras 7 chars."""
    import torch
    steps, vocabulary = probs_i.shape
    if not 0 <= eos_id < vocabulary:
        raise ValueError(f'ID de EOS fuera del vocabulario: {eos_id}/{vocabulary}')
    eos_values = probs_i[:, eos_id].tolist()
    token_ids = probs_i.argmax(dim=-1).tolist()
    eos_argmax = next((j for j, token in enumerate(token_ids) if token == eos_id), None)
    raw_length = len(raw)

    def at(pos, values):
        return float(values[pos]) if 0 <= pos < len(values) else None

    pos_gt = TARGET_LENGTH
    rank_gt = None
    delta_logit_gt = None
    is_eos_gt = None
    if pos_gt < steps:
        p = probs_i[pos_gt]
        pr = float(p[eos_id])
        rank_gt = int((p > pr).sum().item()) + 1
        mask = torch.ones(vocabulary, dtype=torch.bool)
        mask[eos_id] = False
        others = float(logits_i[pos_gt][mask].max().item())
        delta_logit_gt = float(logits_i[pos_gt][eos_id]) - others
        is_eos_gt = int(token_ids[pos_gt] == eos_id)
    return {
        'raw': raw,
        'normalized': normalize(raw),
        'raw_length': raw_length,
        'norm_length': len(normalize(raw)),
        'steps': steps,
        'first_eos': eos_argmax,
        'eos_at_raw_length': at(raw_length, eos_values),
        'eos_at_6': at(TARGET_LENGTH - 1, eos_values),
        'eos_at_7': at(pos_gt, eos_values),
        'eos_at_8': at(TARGET_LENGTH + 1, eos_values),
        'eos_rank_at_7': rank_gt,
        'eos_logit_margin_at_7': delta_logit_gt,
        'is_eos_argmax_at_7': is_eos_gt,
        'eos_probs': eos_values,
        'argmax_ids': token_ids,
    }


def median_or_none(values):
    nonmissing = [float(x) for x in values if x is not None]
    return round(float(statistics.median(nonmissing)), 7) if nonmissing else None


def aggregate(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[('GLOBAL', r['tipo_error_REF'])].append(r)
        grouped[(r['plate_layout'], r['tipo_error_REF'])].append(r)
        grouped[(r['scenario'], r['tipo_error_REF'])].append(r)
    groups = []
    for (scope, error), items in sorted(grouped.items()):
        entry = {'grupo':scope, 'tipo_error':error, 'n_imagenes':len(items),
                 'len_REF_7':sum(x['REF_norm_length']==7 for x in items),
                 'longitud_REF_menor_7':sum(x['REF_norm_length']<7 for x in items),
                 'longitud_REF_mayor_7':sum(x['REF_norm_length']>7 for x in items)}
        for s in STAGES:
            vals = [x[f'{s}_pEOS_7'] for x in items]
            entry[f'{s}_mediana_pEOS_7'] = median_or_none(vals)
            entry[f'{s}_n_disponibles_pEOS_7'] = sum(x is not None for x in vals)
            entry[f'{s}_argmax_EOS_7'] = sum(x[f'{s}_argmax_EOS_7']==1 for x in items)
            entry[f'{s}_first_eos_7'] = sum(x[f'{s}_first_eos']==7 for x in items)
            entry[f'{s}_mediana_margen_logit_EOS_7'] = median_or_none(
                [x[f'{s}_margen_logit_EOS_7'] for x in items])
        groups.append(entry)
    return groups


def curve_summary(records):
    summaries=[]
    for stage in STAGES:
        for error in GROUPS:
            subset=[r for r in records if r['tipo_error_REF']==error]
            for step in range(MAX_PLOT_STEP+1):
                vals=[r['_stages'][stage]['eos_probs'][step]
                      for r in subset if len(r['_stages'][stage]['eos_probs']) > step]
                summaries.append({'etapa':stage,'tipo_error_REF':error,'paso':step,
                                  'n_disponibles':len(vals),'mediana_pEOS':median_or_none(vals)})
    return summaries


def fnt(size=18, bold=False):
    from PIL import ImageFont
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/' + name, size)
    except OSError:
        return ImageFont.load_default()


def legend_color(error):
    return {'correcta':'#0d9488','insercion_pura':'#c2410c','omision_pura':'#2563eb',
            'sustitucion_o_longitud_igual':'#64748b','mixto':'#7c3aed'}[error]


def plot_curves(path, curves):
    from PIL import Image, ImageDraw
    w,h=1420,820
    img=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(img)
    d.text((45,24),'PARSeq / LRLPR-26: probabilidad de EOS por paso',fill='#0f172a',font=fnt(29,True))
    d.text((45,67),'Medianas por tipo de error de REF. AR y REF se miden sobre las mismas imagenes.',
           fill='#475569',font=fnt(17))
    labels={'correcta':'Correcta','insercion_pura':'Insercion pura','omision_pura':'Omision pura',
            'sustitucion_o_longitud_igual':'Longitud igual, error','mixto':'Mixto'}
    for col,stage in enumerate(STAGES):
        left=74+col*690;top=163;cw=585;ch=460
        d.text((left,111),('Autorregresiva (AR)' if stage=='AR' else 'Refinada (REF)'),
               fill='#0f172a',font=fnt(22,True))
        d.line((left,top,left,top+ch),fill='#64748b',width=2)
        d.line((left,top+ch,left+cw,top+ch),fill='#64748b',width=2)
        for fraction in (0,.25,.5,.75,1):
            y=int(top+ch-fraction*ch)
            d.line((left,y,left+cw,y),fill='#e2e8f0',width=1)
            d.text((left-53,y-10),f'{fraction:.2f}',fill='#475569',font=fnt(14))
        for step in range(MAX_PLOT_STEP+1):
            x=int(left+cw*step/MAX_PLOT_STEP)
            d.text((x-8,top+ch+12),str(step),fill='#475569',font=fnt(14))
        markx=int(left+cw*TARGET_LENGTH/MAX_PLOT_STEP)
        d.line((markx,top,markx,top+ch),fill='#94a3b8',width=3)
        d.text((markx-45,top-27),'GT = 7',fill='#475569',font=fnt(15,True))
        for error in GROUPS:
            pts=[]
            for r in curves:
                if (r['etapa']==stage and r['tipo_error_REF']==error
                        and r['mediana_pEOS'] is not None):
                    pts.append((int(left+cw*r['paso']/MAX_PLOT_STEP),
                                int(top+ch-r['mediana_pEOS']*ch)))
            if len(pts)>=2:
                d.line(pts,fill=legend_color(error),width=4)
        for i,error in enumerate(GROUPS):
            x=left+(i%3)*196;y=top+ch+65+(i//3)*39
            d.line((x,y+8,x+26,y+8),fill=legend_color(error),width=5)
            d.text((x+34,y),labels[error],fill='#334155',font=fnt(13))
    d.text((45,765),'Atencion: la probabilidad de EOS se calcula sobre el prefijo generado, NO con teacher forcing.',
           fill='#475569',font=fnt(16))
    img.save(path,optimize=True)


def plot_length_distribution(path, records):
    from PIL import Image, ImageDraw
    counts=Counter(r['REF_norm_length'] for r in records)
    img=Image.new('RGB',(1240,720),'white');d=ImageDraw.Draw(img)
    d.text((45,26),'Longitud predicha por PARSeq (REF) — LRLPR-26',fill='#0f172a',font=fnt(29,True))
    d.text((45,69),'Las 10.000 etiquetas de referencia tienen 7 caracteres.',fill='#475569',font=fnt(18))
    left,right,top,bottom=85,1170,160,590
    d.line((left,bottom,right,bottom),fill='#334155',width=2)
    maximum=max(counts.values()) if counts else 1
    display=sorted(set(range(0,12)) | set(counts))
    if len(display)>18:display=display[:18]
    bw=(right-left)/len(display)
    for i,n in enumerate(display):
        count=counts.get(n,0)
        bh=int((bottom-top)*count/maximum)
        x=int(left+i*bw);width=int(bw*.67)
        col='#0d9488' if n==TARGET_LENGTH else '#c2410c'
        d.rounded_rectangle((x,bottom-bh,x+width,bottom),radius=4,fill=col)
        d.text((x+width//3,bottom+12),str(n),fill='#334155',font=fnt(16,True))
        if count:d.text((x,max(top+8,bottom-bh-25)),str(count),fill='#0f172a',font=fnt(15))
    d.text((85,660),'Longitud de cadena normalizada. Los errores de sustitucion pueden mantener longitud 7.',
           fill='#475569',font=fnt(16))
    img.save(path,optimize=True)


def plot_eos_at_gt(path, records):
    from PIL import Image, ImageDraw
    img=Image.new('RGB',(1330,740),'white');d=ImageDraw.Draw(img)
    d.text((45,24),'EOS en posicion de longitud real (t=7)',fill='#0f172a',font=fnt(29,True))
    d.text((45,67),'Distribucion de p(EOS) de la salida refinada. Barras normalizadas por grupo.',
           fill='#475569',font=fnt(17))
    hist={}
    for group in ('correcta','insercion_pura','omision_pura','mixto'):
        vals=[r['REF_pEOS_7'] for r in records if r['tipo_error_REF']==group and r['REF_pEOS_7'] is not None]
        bins=[0]*10
        for p in vals:bins[min(9,int(p*10))]+=1
        hist[group]=[x/len(vals) if vals else 0 for x in bins]
    left,top=100,156
    for i,(group,values) in enumerate(hist.items()):
        y=top+i*125
        d.text((left,y),f"{group.replace('_',' ')}",font=fnt(17,True),fill=legend_color(group))
        d.line((left,y+95,1230,y+95),fill='#cbd5e1',width=2)
        for j,v in enumerate(values):
            bh=int(v*76)
            x=left+20+j*110
            d.rectangle((x,y+89-bh,x+70,y+89),fill=legend_color(group))
            if i==3:d.text((x+8,y+103),f'{j/10:.1f}',font=fnt(14),fill='#334155')
    d.text((96,695),'X: comienzo del intervalo de probabilidad [x, x+0.1). Y: frecuencia relativa en cada grupo.',
           font=fnt(15),fill='#475569')
    img.save(path,optimize=True)


def sample_distinct_tracks(records, category, max_n=8):
    selected=[];seen=set()
    for r in sorted(records, key=lambda x:(x['scenario'],x['plate_layout'],x['track_id'],x['view_id'])):
        if category != 'cambio_AR_REF':
            if r['tipo_error_REF'] != category: continue
        elif r['AR_prediction'] == r['REF_prediction']:continue
        if r['track_id'] in seen: continue
        selected.append(r);seen.add(r['track_id'])
        if len(selected)>=max_n: break
    return selected


def plot_examples(path, title, items):
    from PIL import Image, ImageDraw, ImageOps
    width,row_height=1250,169
    img=Image.new('RGB',(width,85+row_height*max(1,len(items))+16),'#f8fafc')
    draw=ImageDraw.Draw(img)
    draw.text((25,22),title,font=fnt(25,True),fill='#0f172a')
    for j,r in enumerate(items):
        y=80+j*row_height
        draw.rounded_rectangle((22,y,1228,y+row_height-10),radius=10,fill='white',outline='#e2e8f0')
        with Image.open(r['_image']) as original:
            thumb=ImageOps.contain(original.convert('RGB'),(365,112))
        img.paste(thumb,(35+(365-thumb.width)//2,y+22+(112-thumb.height)//2))
        draw.text((435,y+9),f"{r['scenario']}/{r['plate_layout']} | {r['track_id'].split('/')[-1]} | vista {r['view_id']}",
                  font=fnt(16,True),fill='#334155')
        draw.text((435,y+43),f"GT: {r['_gt']}    AR: {r['AR_prediction']}    REF: {r['REF_prediction']}",
                  font=fnt(20,True),fill='#0f172a')
        def fmt(x):return '--' if x is None else f'{x:.3f}'
        draw.text((435,y+76),f"p(EOS) @ t=7   AR: {fmt(r['AR_pEOS_7'])}    REF: {fmt(r['REF_pEOS_7'])}",
                  font=fnt(18),fill='#475569')
        draw.text((435,y+108),f"1er EOS   AR: {r['AR_first_eos']}    REF: {r['REF_first_eos']}  "
                  f"| Longitud REF: {r['REF_norm_length']} | {r['tipo_error_REF']}",
                  font=fnt(16),fill=legend_color(r['tipo_error_REF']))
    img.save(path,optimize=True)


def make_outputs(records, eos_rows, output):
    output.mkdir(parents=True,exist_ok=False)
    detail=[]
    for r in records:
        detail.append({k:v for k,v in r.items() if not k.startswith('_')})
    write_csv(output/'diagnostico_por_imagen.csv',detail,list(detail[0]))
    write_csv(output/'eos_por_posicion.csv',eos_rows,list(eos_rows[0]))
    comparison=[r for r in detail if r['AR_prediction']!=r['REF_prediction']]
    write_csv(output/'cambios_ar_ref.csv',comparison,list(detail[0]))
    aggregates=aggregate(records)
    write_csv(output/'estadisticas_por_tipo.csv',aggregates,list(aggregates[0]))
    curves=curve_summary(records)
    write_csv(output/'curvas_eos.csv',curves,list(curves[0]))
    vis=output/'visuales';vis.mkdir()
    plot_curves(vis/'curvas_eos_ar_ref.png',curves)
    plot_length_distribution(vis/'distribucion_longitudes.png',records)
    plot_eos_at_gt(vis/'distribucion_eos_en_longitud_gt.png',records)
    for cls,name in [('correcta','ejemplos_correctos.png'),('insercion_pura','ejemplos_inserciones.png'),
                     ('omision_pura','ejemplos_omisiones.png'),('cambio_AR_REF','ejemplos_cambios_refinamiento.png')]:
        title={'correcta':'Ejemplos: PARSeq correcto','insercion_pura':'Ejemplos: inserciones puras',
               'omision_pura':'Ejemplos: omisiones puras','cambio_AR_REF':'Ejemplos: cambios AR vs REF'}[cls]
        plot_examples(vis/name,title,sample_distinct_tracks(records,cls))
    counter=Counter(r['tipo_error_REF'] for r in records)
    length_counts=Counter(r['REF_norm_length'] for r in records)
    n=len(records)
    summary={
        'dataset':'LRLPR-26 HR val 10k',
        'GT_estado':'annotation_unverified',
        'n_imagenes':n,
        'n_tracks':len(set(r['track_id'] for r in records)),
        'longitud_GT':TARGET_LENGTH,
        'n_predicciones_REF_exactas':counter['correcta'],
        'distribucion_tipos_error_REF':dict(counter),
        'distribucion_longitudes_REF':dict(sorted(length_counts.items())),
        'refinement_changes':len(comparison),
        'n_pEOS7_no_disponible_AR':sum(r['AR_pEOS_7'] is None for r in records),
        'n_pEOS7_no_disponible_REF':sum(r['REF_pEOS_7'] is None for r in records),
        'EOS_en_longitud_GT_por_grupo':[
            {'tipo_error':r['tipo_error'],'n_imagenes':r['n_imagenes'],
             'mediana_AR':r['AR_mediana_pEOS_7'], 'mediana_REF':r['REF_mediana_pEOS_7'],
             'n_REF_pEOS7_disponible':r['REF_n_disponibles_pEOS_7']}
            for r in aggregates if r['grupo']=='GLOBAL'],
        'modelo':'baudm/parseq:main, pretrained, decode_ar=True',
        'manifest_sha256':sha256(MANIFEST),
        'baseline_sha256':sha256(BASELINE),
        'metodologia':[
            'Se alterna refine_iters=0 (AR) y refine_iters=1 (REF) sobre la MISMA imagen.',
            'Se exige reproduccion EXACTA de las 10.000 predicciones REF del baseline.',
            'Las probabilidades/logits EOS se calculan sobre los prefijos generados, sin teacher forcing.',
            't=7 corresponde a EOS tras los 7 caracteres del GT, valor exclusivo del diagnostico.',
            'La longitud predicha por el OCR no es una estimacion independiente de longitud visual.',
            'Si la inferencia se detiene antes de t=7, pEOS7 se informa como ausente; no se imputa.',
            'Los errores se clasifican mediante comparacion del GT con la salida normalizada REF.',
            'Los 5 recortes HR de un track no son observaciones independientes.',
            'Esta fase no entrena, optimiza, interviene sobre la imagen ni demuestra causalidad del EOS.',
        ]}
    (output/'resumen.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (output/'LEEME.txt').write_text(
        'DIAGNOSTICO INTERNO DE EOS EN PARSEQ SOBRE LRLPR-26 VAL HR.\n'
        'Comparacion AR vs REF, sin modificaciones ni entrenamiento.\n'
        'GT no auditados individualmente: resultados provisionales.\n'
        'pEOS@7 usa longitud real conocida SOLO para analisis, no es un predictor independiente.\n'
        'Los 5 frames de cada track estan correlacionados.\n',encoding='utf-8')
    with zipfile.ZipFile(OUTPUT_ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(output.parent))
    return summary


def main():
    print('=== PARSeq | DIAGNOSTICO EOS Y LONGITUD | LRLPR-26 HR VAL ===',flush=True)
    start=time.perf_counter()
    if OUTPUT.exists() or OUTPUT_ZIP.exists():
        raise FileExistsError(f'No sobrescribir resultados existentes: {OUTPUT} o {OUTPUT_ZIP}')
    manifest, groups=load_inputs()
    print('[OK] Entradas: 10000 imagenes | 2000 tracks |',groups,flush=True)
    import torch
    from PIL import Image
    from torchvision import transforms as T
    if not torch.cuda.is_available():
        raise RuntimeError('Se necesita GPU. Task: GVIS: Ejecutar en GPU')
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    os.environ.setdefault('TORCH_HOME',str(TORCH_HOME))
    model=torch.hub.load('baudm/parseq:main','parseq',pretrained=True,trust_repo=True).eval().cuda()
    core=model.model
    if not bool(core.decode_ar) or int(core.refine_iters)!=1:
        raise RuntimeError('Checkpoint PARSeq inesperado: decode_ar=True y refine_iters=1 requeridos')
    if tuple(int(x) for x in model.hparams.img_size)!=(32,128):
        raise RuntimeError('Tamaño de checkpoint incompatible: se requiere 32x128')
    eos_id=getattr(model.tokenizer,'eos_id',None)
    if eos_id is None:
        raise RuntimeError('Tokenizer PARSeq sin atributo eos_id: no inferir identificador')
    eos_id=int(eos_id)
    transform=T.Compose([T.Resize((32,128),T.InterpolationMode.BICUBIC),
                         T.ToTensor(),T.Normalize(.5,.5)])
    print('[OK] GPU:',torch.cuda.get_device_name(0),'| EOS token ID:',eos_id,flush=True)
    result=[];positions=[];mismatches=[]
    try:
        with torch.inference_mode():
            for offset in range(0,len(manifest),BATCH_SIZE):
                chunk=manifest[offset:offset+BATCH_SIZE]
                images=[]
                for r in chunk:
                    with Image.open(r['_image']) as im:
                        images.append(transform(im.convert('RGB')))
                x=torch.stack(images).cuda()
                stage_data={}
                for stage,refinements in (('AR',0),('REF',1)):
                    core.refine_iters=refinements
                    logits=model(x)
                    probabilities=logits.softmax(-1)
                    raw_texts,_=model.tokenizer.decode(probabilities)
                    p_cpu=probabilities.cpu()
                    logits_cpu=logits.cpu()
                    stage_data[stage]=[
                        stage_info(str(raw_texts[i]),p_cpu[i],logits_cpu[i],eos_id)
                        for i in range(len(chunk))]
                for j,r in enumerate(chunk):
                    ar=stage_data['AR'][j];ref=stage_data['REF'][j]
                    if ref['normalized']!=r['_ref']:
                        mismatches.append((r['image_path'],r['_ref'],ref['normalized']))
                        if len(mismatches)>=10:break
                        continue
                    t=edit_class(r['_gt'],ref['normalized'])
                    record={'image_path':r['image_path'],'source_path':r['source_path'],
                        'track_id':r['track_id'],'view_id':r['view_id'],
                        'scenario':r['scenario'],'plate_layout':r['plate_layout'],
                        'GT':r['_gt'],'tipo_error_REF':t,
                        'AR_prediction':ar['normalized'],'REF_prediction':ref['normalized'],
                        'AR_vs_REF_distinta':int(ar['normalized']!=ref['normalized'])}
                    for stage,info in (('AR',ar),('REF',ref)):
                        record.update({
                            f'{stage}_raw':info['raw'],f'{stage}_raw_length':info['raw_length'],
                            f'{stage}_norm_length':info['norm_length'],
                            f'{stage}_n_steps':info['steps'],
                            f'{stage}_first_eos':info['first_eos'],
                            f'{stage}_pEOS_en_longitud_raw':round_or_none(info['eos_at_raw_length']),
                            f'{stage}_pEOS_6':round_or_none(info['eos_at_6']),
                            f'{stage}_pEOS_7':round_or_none(info['eos_at_7']),
                            f'{stage}_pEOS_8':round_or_none(info['eos_at_8']),
                            f'{stage}_ranking_EOS_7':info['eos_rank_at_7'],
                            f'{stage}_margen_logit_EOS_7':round_or_none(info['eos_logit_margin_at_7']),
                            f'{stage}_argmax_EOS_7':info['is_eos_argmax_at_7'],
                        })
                    record['_image']=r['_image']
                    record['_gt']=r['_gt']
                    record['_stages']={'AR':ar,'REF':ref}
                    result.append(record)
                    for stage,info in (('AR',ar),('REF',ref)):
                        for pos,(p,topid) in enumerate(zip(info['eos_probs'],info['argmax_ids'])):
                            positions.append({'image_path':r['image_path'],'track_id':r['track_id'],
                                'scenario':r['scenario'],'plate_layout':r['plate_layout'],
                                'etapa':stage,'tipo_error_REF':t,'paso':pos,
                                'prob_EOS':round(p,8),'token_argmax_id':topid,
                                'argmax_es_EOS':int(topid==eos_id),
                                'paso_longitud_GT':int(pos==TARGET_LENGTH)})
                if mismatches:break
                if (offset+BATCH_SIZE)%1000==0 or offset+BATCH_SIZE>=len(manifest):
                    print(f'[OK] Analizadas {min(offset+BATCH_SIZE,len(manifest))}/{len(manifest)}',flush=True)
    finally:
        core.refine_iters=1
    if mismatches:
        print('[ERROR] Predicciones incompatibles con baseline:',mismatches,flush=True)
        raise RuntimeError('Abortado: no se generaran conclusiones a partir de una inferencia incompatible')
    if len(result)!=EXPECTED_IMAGES:
        raise RuntimeError(f'Faltan filas: {len(result)}/{EXPECTED_IMAGES}')
    summary=make_outputs(result,positions,OUTPUT)
    print('[OK] REF reproduce exactamente las 10.000 predicciones de baseline',flush=True)
    print('[OK] Tipos de error:',summary['distribucion_tipos_error_REF'],flush=True)
    print('[OK] Longitudes:',summary['distribucion_longitudes_REF'],flush=True)
    print('[OK] Cambios AR/REF:',summary['refinement_changes'],flush=True)
    print('[OK] Tiempo total:',round(time.perf_counter()-start,2),'s',flush=True)
    print('SALIDA:',OUTPUT,flush=True)
    print('ZIP:',OUTPUT_ZIP,flush=True)
    print('RESULTADO: DIAGNOSTICO EOS/LONGITUD COMPLETADO, SIN ENTRENAMIENTO.',flush=True)


if __name__=='__main__':
    main()
