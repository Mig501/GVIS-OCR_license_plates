#!/usr/bin/env python3
"""Validacion externa en LRLPR-26 HR del corrector contextual PARSeq entrenado en ELPD.

Ruta: scripts/analysis/parseq/evaluate_parseq_lrlpr26_external_correction.py
Task: GVIS: Ejecutar en GPU. Ejecutar SIN argumentos de linea de comandos.

- Se utilizan SOLO las 10.000 imagenes HR de val_manifest.csv (2.000 tracks).
- Se recuperan los pesos y la politica del corrector de la ejecucion ELPD,
  SIN reentrenamiento ni busqueda de umbrales en LRLPR-26.
- Se reproducen y verifican las 10.000 predicciones del baseline PARSeq.
- Se calculan EM/CER globales, por formato/escenario y a nivel de track.
- Se generan hojas visuales con mejoras, empeoramientos y modificaciones neutras.
- No modifica imagenes, GT, pesos de PARSeq ni modelo corrector.

AVISO: GT 'annotation_unverified': las metricas son provisionales. LRLPR-26 val
es una particion de validacion interna del dataset, pero externa respecto al
entrenamiento ELPD del corrector. Las cinco vistas de un track NO son independientes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time
import zipfile

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
MANIFEST = DATASETS / 'processed/LRLPR-26_LPO/val_manifest.csv'
IMAGE_ROOT = DATASETS / 'raw/LRLPR-26/selected_hr/train'
BASELINE = PROJECT / 'results/baselines/LRLPR-26/parseq_pretrained_val10k/predictions.csv'
CORRECTOR_DIR = PROJECT / 'results/analysis/PARSeq/ELPD/correccion_contextual_tokens'
MODEL_FILE = CORRECTOR_DIR / 'modelo_contextual.json'
POLICY_FILE = CORRECTOR_DIR / 'resumen.json'
OUTPUT = PROJECT / 'results/analysis/PARSeq/LRLPR-26/evaluacion_externa_corrector_contextual'
OUTPUT_ZIP = OUTPUT.parent / 'PARSeq_LRLPR26_Evaluacion_Externa_Corrector.zip'
MODEL_CACHE = DATASETS / 'models/torch_hub'
EXPECTED_N = 10_000
EXPECTED_TRACKS = 2_000
BATCH_SIZE = 8  # mismo batch size que el baseline HR original
SEED = 42
FROZEN_CONTEXT_THR = 0.98
FROZEN_CONTEXT_MAX_REMOVE = 1
FROZEN_CONF_THR = 0.55
FROZEN_CONF_MAX_REMOVE = 2
FEATURE_NAMES = ('conf_neglog', 'margen_inverso', 'entropia', 'contraste_vecinal',
                 'incertidumbre_vecinos', 'posicion_relativa', 'repeticion_adyacente')
SCENARIOS = {'Scenario-A', 'Scenario-B'}
LAYOUTS = {'Brazilian', 'Mercosur'}


def normalize(s):
    return re.sub(r'[^A-Z0-9]', '', str(s).upper())


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'Falta archivo: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, records, cols):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(records)


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        row = [i]
        for j, ch in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + int(c != ch)))
        prev = row
    return prev[-1]


def is_subsequence(a, b):
    k = 0
    for ch in b:
        if k < len(a) and ch == a[k]:
            k += 1
    return k == len(a)


def error_type(gt, pred):
    if gt == pred:
        return 'correcta'
    if len(pred) > len(gt) and is_subsequence(gt, pred):
        return 'insercion_pura'
    return 'otro_error'


def load_inputs():
    manifest = read_csv(MANIFEST)
    baseline = read_csv(BASELINE)
    if len(manifest) != EXPECTED_N or len(baseline) != EXPECTED_N:
        raise RuntimeError(f'Esperadas 10.000 filas: manifest={len(manifest)}, baseline={len(baseline)}')
    required_m = {'image_path','source_path','text_normalized','track_id',
                  'scenario','plate_layout','view_id','split','label_status'}
    required_b = {'image_path','source_path','track_id','scenario','plate_layout',
                  'ground_truth','prediction_normalized'}
    if required_m - set(manifest[0]):
        raise RuntimeError(f'Faltan columnas en manifest: {required_m - set(manifest[0])}')
    if required_b - set(baseline[0]):
        raise RuntimeError(f'Faltan columnas en baseline: {required_b - set(baseline[0])}')
    base_by_path = {r['image_path']: r for r in baseline}
    if len(base_by_path) != EXPECTED_N:
        raise RuntimeError('Rutas repetidas en el baseline')
    seen = set()
    track_views = defaultdict(set)
    track_gt = defaultdict(set)
    for r in manifest:
        key = r['image_path']
        if key in seen or key not in base_by_path:
            raise RuntimeError(f'Imagen duplicada o sin baseline: {key}')
        seen.add(key)
        b = base_by_path[key]
        gt = r['text_normalized'].strip()
        if not gt or len(gt) != 7 or normalize(gt) != gt:
            raise RuntimeError(f'GT inesperado en {key}: {gt}')
        if r['scenario'] not in SCENARIOS or r['plate_layout'] not in LAYOUTS:
            raise RuntimeError(f'Formato o escenario fuera de lo previsto: {key}')
        if r['label_status'] != 'annotation_unverified' or r['split'] != 'val':
            raise RuntimeError(f'Estado/split inesperado: {key}')
        for mk, bk in [('image_path','image_path'),('source_path','source_path'),
                       ('track_id','track_id'),('scenario','scenario'),
                       ('plate_layout','plate_layout'),('text_normalized','ground_truth')]:
            if r[mk] != b[bk]:
                raise RuntimeError(f'Manifest y baseline discrepan en {mk}: {key}')
        source = Path(r['source_path'])
        extension = '.png' if r['scenario'] == 'Scenario-A' else '.jpg'
        expected_source = f'train/{r["track_id"]}/hr-{r["view_id"]}{extension}'
        if (source.is_absolute() or '..' in source.parts or source.as_posix() != expected_source
                or len(source.parts) != 5):
            raise RuntimeError(f'Ruta fuente invalida: {source}')
        p = IMAGE_ROOT / source.relative_to('train')
        if not p.is_file():
            raise FileNotFoundError(f'Imagen HR ausente: {p}')
        r['_image_file'] = p
        r['_gt'] = gt
        r['_baseline'] = normalize(b['prediction_normalized'])
        if r['_baseline'] != b['prediction_normalized']:
            raise RuntimeError(f'Baseline no normalizado: {key}')
        track_views[r['track_id']].add(r['view_id'])
        track_gt[r['track_id']].add(gt)
    if len(track_views) != EXPECTED_TRACKS:
        raise RuntimeError(f'Tracks esperados {EXPECTED_TRACKS}, encontrados {len(track_views)}')
    if any(v != {'001','002','003','004','005'} for v in track_views.values()):
        raise RuntimeError('Track con vistas ausentes o repetidas')
    if any(len(v) != 1 for v in track_gt.values()):
        raise RuntimeError('GT inconsistente dentro de track')
    return manifest


def load_frozen_model():
    if not MODEL_FILE.is_file() or not POLICY_FILE.is_file():
        raise FileNotFoundError('Faltan modelo_contextual.json o resumen.json de ELPD. No ejecutar entrenamiento.')
    model = json.loads(MODEL_FILE.read_text(encoding='utf-8-sig'))
    summary = json.loads(POLICY_FILE.read_text(encoding='utf-8-sig'))
    selected = summary.get('politica_final_validacion')
    conf = summary.get('umbrales_elegidos_solo_validacion', {}).get('confianza')
    if selected != {'metodo':'contexto','umbral':FROZEN_CONTEXT_THR,'max_eliminaciones':FROZEN_CONTEXT_MAX_REMOVE}:
        raise RuntimeError(f'Politica congelada inesperada en ELPD: {selected}')
    if conf != {'metodo':'confianza','umbral':FROZEN_CONF_THR,'max_eliminaciones':FROZEN_CONF_MAX_REMOVE}:
        raise RuntimeError(f'Politica de confianza congelada inesperada: {conf}')
    if (tuple(model.get('features', ())) != FEATURE_NAMES
            or len(model.get('means', [])) != 7 or len(model.get('stds', [])) != 7
            or len(model.get('weights', [])) != 8):
        raise RuntimeError('El fichero del corrector no contiene las 7 caracteristicas esperadas')
    if any(not isinstance(x,(float,int)) or not math.isfinite(x) for k in ('means','stds','weights') for x in model[k]):
        raise RuntimeError('Modelo contiene valores no finitos')
    if any(s <= 0 for s in model['stds']):
        raise RuntimeError('Desviaciones del corrector deben ser positivas')
    return model


def features(tokens, i):
    t = tokens[i]
    n = len(tokens)
    p = t['p']
    margin = t['margin']
    entropy = t['entropy']
    neighbors = [tokens[j] for j in (i-1, i+1) if 0 <= j < n]
    pneigh = statistics.fmean(x['p'] for x in neighbors) if neighbors else p
    en_neigh = statistics.fmean(x['entropy'] for x in neighbors) if neighbors else entropy
    repeated = int(any(x['char'] == t['char'] for x in neighbors))
    return [-math.log(max(p, 1e-9)), 1-margin, entropy,
            max(0, pneigh-p), en_neigh, i/max(n-1,1), repeated]


def sigmoid(z):
    if z >= 0:
        return 1/(1+math.exp(-min(z,700)))
    e = math.exp(max(z,-700))
    return e/(1+e)


def contextual_score(model, tokens, pos):
    vals = features(tokens, pos)
    z = model['weights'][0]
    for j,v in enumerate(vals):
        z += model['weights'][j+1] * (v-model['means'][j]) / model['stds'][j]
    return sigmoid(z)


def correct(tokens, method):
    if method == 'contexto':
        candidates = sorted(((t['score'],i) for i,t in enumerate(tokens)
                            if t['score'] >= FROZEN_CONTEXT_THR), key=lambda x:(-x[0],x[1]))
        keep = {i for _,i in candidates[:FROZEN_CONTEXT_MAX_REMOVE]}
    elif method == 'confianza':
        candidates = sorted(((1-t['p'],i) for i,t in enumerate(tokens)
                            if t['p'] < FROZEN_CONF_THR), key=lambda x:(-x[0],x[1]))
        keep = {i for _,i in candidates[:FROZEN_CONF_MAX_REMOVE]}
    else:
        raise ValueError(method)
    return ''.join(t['char'] for i,t in enumerate(tokens) if i not in keep), sorted(keep)


def token_evidence(raw, top2, entropy):
    if len(raw) > len(top2):
        raise RuntimeError('Raw token mas largo que secuencia de logits')
    tokens = []
    for j,ch in enumerate(raw):
        c = normalize(ch)
        if not c:
            continue
        if len(c) != 1:
            raise RuntimeError(f'Caracter no representable: {ch!r}')
        tokens.append({'pos':len(tokens),'char':c,'p':float(top2[j][0]),
                       'margin':float(top2[j][0]-top2[j][1]),'entropy':float(entropy[j])})
    return tokens


def metrics(records, key):
    n=len(records)
    edits=sum(levenshtein(r['_gt'],r[key]) for r in records)
    chars=sum(len(r['_gt']) for r in records)
    exact=sum(r['_gt']==r[key] for r in records)
    return {'n_imagenes':n,'aciertos':exact,'EM_pct':round(100*exact/n,4) if n else 0,
            'ediciones':edits,'caracteres_gt':chars,'CER_pct':round(100*edits/chars,4) if chars else 0}


def track_level(records, method):
    groups=defaultdict(list)
    for r in records:
        groups[r['track_id']].append(r)
    total=len(groups)
    all5=sum(all(r['_gt']==r[method] for r in x) for x in groups.values())
    any5=sum(any(r['_gt']==r[method] for r in x) for x in groups.values())
    majority=sum(sum(r['_gt']==r[method] for r in x)>=3 for x in groups.values())
    return {'n_tracks':total,'todas_5_correctas':all5,'al_menos_1_correcta':any5,
            'al_menos_3_correctas':majority,
            'tasa_tracks_5_de_5_pct':round(100*all5/total,4) if total else 0,
            'tasa_tracks_3_de_5_pct':round(100*majority/total,4) if total else 0}


def bootstrap_em_by_track(records, n_boot=600):
    grouped=defaultdict(list)
    for r in records:
        grouped[r['track_id']].append(r)
    g=list(grouped.values())
    per=[(sum(x['_gt']==x['_baseline'] for x in rr),
          sum(x['_gt']==x['_contextual'] for x in rr), len(rr)) for rr in g]
    if len(per)!=EXPECTED_TRACKS:
        raise RuntimeError('No hay 2000 tracks en bootstrap')
    rng=random.Random(SEED)
    deltas=[]
    for _ in range(n_boot):
        before=after=total=0
        for __ in range(len(per)):
            b,a,n=per[rng.randrange(len(per))]
            before+=b;after+=a;total+=n
        deltas.append(100*(after-before)/total)
    deltas.sort()
    return {'metodo':'bootstrap por track, 600 remuestras, seed=42',
            'delta_EM_pp':round(100*(sum(x[1]-x[0] for x in per))/sum(x[2] for x in per),4),
            'IC95_pp':[round(deltas[int(.025*n_boot)],4), round(deltas[min(n_boot-1, int(.975*n_boot))],4)],
            'aviso':'Las matrículas iguales en tracks distintos podrían estar correlacionadas.'}


def build_summary(records, model_sha, policy_sha, manifest_sha, baseline_sha, duration):
    global_stats = {}
    groups={'total':records}
    for layout in sorted(LAYOUTS):
        groups[f'formato/{layout}']=[r for r in records if r['plate_layout']==layout]
    for scenario in sorted(SCENARIOS):
        groups[f'escenario/{scenario}']=[r for r in records if r['scenario']==scenario]
        for layout in sorted(LAYOUTS):
            groups[f'{scenario}/{layout}']=[r for r in records if r['scenario']==scenario and r['plate_layout']==layout]
    detailed=[]
    for name,subset in groups.items():
        baseline=metrics(subset,'_baseline')
        conf=metrics(subset,'_confidence')
        context=metrics(subset,'_contextual')
        detail={'grupo':name,'n':len(subset),
                'EM_original_pct':baseline['EM_pct'],'EM_confianza_pct':conf['EM_pct'],'EM_contextual_pct':context['EM_pct'],
                'CER_original_pct':baseline['CER_pct'],'CER_confianza_pct':conf['CER_pct'],'CER_contextual_pct':context['CER_pct'],
                'delta_EM_contextual_pp':round(context['EM_pct']-baseline['EM_pct'],4),
                'delta_CER_contextual_pp':round(context['CER_pct']-baseline['CER_pct'],4)}
        detailed.append(detail)
        global_stats[name]={'original':baseline,'confianza':conf,'contexto':context}
    altered=sum(r['_contextual']!=r['_baseline'] for r in records)
    improved=sum(r['_after_edits']<r['_before_edits'] for r in records)
    worsened=sum(r['_after_edits']>r['_before_edits'] for r in records)
    neutral=sum(r['_contextual']!=r['_baseline'] and r['_after_edits']==r['_before_edits'] for r in records)
    initially_correct_worsened=sum(r['_baseline']==r['_gt'] and r['_contextual']!=r['_gt'] for r in records)
    pure_count=sum(r['_base_type']=='insercion_pura' for r in records)
    pure_fixed=sum(r['_base_type']=='insercion_pura' and r['_contextual']==r['_gt'] for r in records)
    change_by_track=Counter()
    for track,rr in _group_by_track(records).items():
        if any(r['_after_edits'] < r['_before_edits'] for r in rr):change_by_track['al_menos_una_mejora']+=1
        if any(r['_after_edits'] > r['_before_edits'] for r in rr):change_by_track['al_menos_un_empeoramiento']+=1
    return {'dataset':'LRLPR-26 (HR val 10k)','origen_GT':'annotation_unverified',
            'validacion_externa_respecto_a':'ELPD V17; SIN ajustar ni reentrenar con LRLPR-26',
            'n_imagenes':len(records),'n_tracks':len(_group_by_track(records)),
            'checkpoint':'baudm/parseq:main (sin fine-tuning)',
            'modelo_corrector_SHA256':model_sha,'politica_ELPD_SHA256':policy_sha,
            'manifest_SHA256':manifest_sha,'baseline_SHA256':baseline_sha,
            'politica_contexto':{'umbral':FROZEN_CONTEXT_THR,'max_eliminaciones':FROZEN_CONTEXT_MAX_REMOVE},
            'politica_confianza':{'umbral':FROZEN_CONF_THR,'max_eliminaciones':FROZEN_CONF_MAX_REMOVE},
            'total_imagenes_modificadas':altered,'mejoran_ediciones':improved,
            'empeoran_ediciones':worsened,'modificadas_sin_cambio_ediciones':neutral,
            'correctas_originales_empeoradas':initially_correct_worsened,
            'inserciones_puras_originales':pure_count,'inserciones_puras_corregidas':pure_fixed,
            'tracks_con_cambios':dict(change_by_track),
            'metricas':global_stats,'metricas_por_grupo':detailed,
            'metricas_por_track':{'original':track_level(records,'_baseline'),
                                  'confianza':track_level(records,'_confidence'),
                                  'contexto':track_level(records,'_contextual')},
            'intervalo_confianza_delta_EM':bootstrap_em_by_track(records),
            'duracion_s':round(duration,2),
            'limitaciones':[
                'El GT de LRLPR-26 no ha sido auditado individualmente (annotation_unverified).',
                'Conjunto externo respecto al entrenamiento ELPD, pero val es split del propio LRLPR-26.',
                'Cinco vistas del mismo track no son observaciones independientes.',
                'Un mismo GT en tracks distintos puede representar identidad o caracteristicas correlacionadas.',
                'El corrector elimina tokens en texto; no identifica la region del sello y no modifica encoder/decoder.',
                'No se ajustan hiperparametros, umbrales, pesos ni politica usando LRLPR-26.',
            ]}


def _group_by_track(records):
    d=defaultdict(list)
    for r in records:d[r['track_id']].append(r)
    return d


def font(size, bold=False):
    from PIL import ImageFont
    p='/usr/share/fonts/truetype/dejavu/' + ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    try:return ImageFont.truetype(p,size)
    except OSError:return ImageFont.load_default()


def chart_bar(path, summary):
    from PIL import Image, ImageDraw
    w,h=1190,720
    im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im)
    d.text((36,22),'LRLPR-26 | Corrector congelado (sin reentrenamiento)',font=font(28,True),fill='#0f172a')
    d.text((36,64),'10.000 imagenes HR, 2.000 tracks, GT pendiente de auditoria',font=font(17),fill='#475569')
    vals=summary['metricas']['total']
    for k,(group,label) in enumerate([('original','PARSeq original'),('confianza','Umbral de confianza'),('contexto','Corrector contextual')]):
        row=135+k*165
        metric=vals[group]
        d.text((60,row),label,font=font(21,True),fill='#172b4d')
        d.text((60,row+37),f"EM {metric['EM_pct']:.2f}%   CER {metric['CER_pct']:.2f}%",font=font(18),fill='#475569')
        d.rounded_rectangle((60,row+75,1000,row+110),radius=7,fill='#e2e8f0')
        width=max(2,int(940*metric['EM_pct']/100))
        d.rounded_rectangle((60,row+75,60+width,row+110),radius=7,
                            fill=['#64748b','#2563eb','#0d9488'][k])
    ci=summary['intervalo_confianza_delta_EM']
    d.text((60,645),f"Diferencia contextual - PARSeq: {ci['delta_EM_pp']:+.2f} pp (IC 95% por track: {ci['IC95_pp'][0]:+.2f} a {ci['IC95_pp'][1]:+.2f} pp)",
           font=font(17),fill='#334155')
    im.save(path,optimize=True)


def image_card(path, records, title):
    from PIL import Image, ImageDraw, ImageOps
    width=1120;rowh=170
    view=records[:8]
    canvas=Image.new('RGB',(width,90+len(view)*rowh+25),'#f8fafc')
    d=ImageDraw.Draw(canvas)
    d.text((27,20),title,font=font(24,True),fill='#0f172a')
    if not view:
        d.text((27,112),'No hay casos de esta clase.',font=font(20),fill='#64748b')
    for j,r in enumerate(view):
        y=82+j*rowh
        d.rounded_rectangle((24,y,width-24,y+rowh-9),radius=8,fill='white',outline='#e2e8f0')
        with Image.open(r['_image_file']) as original:
            thumb=ImageOps.contain(original.convert('RGB'),(385,116))
        canvas.paste(thumb,(37+(385-thumb.width)//2,y+20+(116-thumb.height)//2))
        d.text((460,y+9),f"{r['scenario']}/{r['plate_layout']} | {r['track_id'].split('/')[-1]} | vista {r['view_id']}",
               font=font(15,True),fill='#0f172a')
        d.text((460,y+42),f"GT: {r['_gt']}",font=font(18),fill='#334155')
        d.text((460,y+68),f"PARSeq: {r['_baseline']}",font=font(18),fill='#334155')
        d.text((460,y+94),f"Corregida: {r['_contextual']}",font=font(18,True),
               fill=('#047857' if r['_after_edits']<r['_before_edits'] else '#be123c' if r['_after_edits']>r['_before_edits'] else '#334155'))
        deleted=', '.join(f"{r['_baseline'][p]}@{p} ({r['_tokens'][p]['score']:.3f})" for p in r['_removed'])
        d.text((460,y+124),'Eliminados: '+(deleted if deleted else 'ninguno'),font=font(15),fill='#64748b')
    path.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path,optimize=True)


def make_visuals(out, records, summary):
    vis=out/'visuales';vis.mkdir(exist_ok=True)
    chart_bar(vis/'comparativa_metricas.png',summary)
    changed=[r for r in records if r['_removed']]
    improved=sorted((r for r in changed if r['_after_edits']<r['_before_edits']),
                    key=lambda r:(-(r['_before_edits']-r['_after_edits']),r['image_path']))
    worsened=sorted((r for r in changed if r['_after_edits']>r['_before_edits']),
                    key=lambda r:(-(r['_after_edits']-r['_before_edits']),r['image_path']))
    neutral=sorted((r for r in changed if r['_after_edits']==r['_before_edits']),
                   key=lambda r:r['image_path'])
    for key, items, title in [('mejoras',improved,'Ejemplos de correcciones acertadas'),
                              ('empeoramientos',worsened,'Ejemplos de nuevas equivocaciones'),
                              ('cambios_neutros',neutral,'Cambios sin mejora de la distancia de edicion')]:
        for start in range(0,min(len(items),24),8):
            image_card(vis/f'{key}_{start//8+1:02d}.png',items[start:start+8],title)
        if not items:
            image_card(vis/f'{key}_01.png',[],title)
    # Ejemplos adicionales por formato; primeras 8 mejoras de cada uno
    for layout in sorted(LAYOUTS):
        rows=[r for r in improved if r['plate_layout']==layout]
        image_card(vis/f'mejoras_{layout.lower()}.png',rows,f'Mejoras - formato {layout}')


def main():
    start=time.perf_counter()
    print('=== VALIDACION EXTERNA CORRECTOR CONTEXTUAL | LRLPR-26 HR 10K ===',flush=True)
    if OUTPUT.exists() or OUTPUT_ZIP.exists():
        raise FileExistsError(f'Ya existe salida ({OUTPUT} o {OUTPUT_ZIP}); no sobrescribir resultados')
    rows=load_inputs()
    model_frozen=load_frozen_model()
    print('[OK] Entradas: 10.000 HR | 2.000 tracks | GT annotation_unverified',flush=True)
    print('[OK] Corrector ELPD congelado: contextual >=0.98, max 1 eliminacion',flush=True)
    print('[OK] Baseline: ',BASELINE,flush=True)
    import torch
    from PIL import Image
    from torchvision import transforms as T
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no visible; ejecutar con GVIS: Ejecutar en GPU')
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    os.environ.setdefault('TORCH_HOME',str(MODEL_CACHE))
    mdl=torch.hub.load('baudm/parseq:main','parseq',pretrained=True,trust_repo=True).eval().cuda()
    core=mdl.model
    if not bool(core.decode_ar) or int(core.refine_iters)!=1:
        raise RuntimeError('Checkpoint PARSeq distinto: se espera decode_ar=True y refine_iters=1')
    if tuple(mdl.hparams.img_size)!=(32,128):
        raise RuntimeError('Tamaño de entrada PARSeq distinto de 32x128')
    transform=T.Compose([T.Resize((32,128),T.InterpolationMode.BICUBIC),
                         T.ToTensor(),T.Normalize(0.5,0.5)])
    print('[OK] GPU:',torch.cuda.get_device_name(0),flush=True)
    # La inferencia usa batch=8, igual que el baseline original. Si cambia una
    # prediccion, se cancela antes de publicar resultados agregados.
    all_results=[]
    all_tokens=[]
    mismatches=[]
    with torch.inference_mode():
        for offset in range(0,len(rows),BATCH_SIZE):
            group=rows[offset:offset+BATCH_SIZE]
            stack=[]
            for r in group:
                with Image.open(r['_image_file']) as im:
                    stack.append(transform(im.convert('RGB')))
            x=torch.stack(stack).cuda()
            logits=mdl(x)
            probs=logits.softmax(-1)
            labels,_=mdl.tokenizer.decode(probs)
            top=probs.topk(2,dim=-1).values.cpu().tolist()
            ent=(-(probs*probs.clamp_min(1e-12).log()).sum(-1)).cpu().tolist()
            for j,r in enumerate(group):
                raw=str(labels[j]);tokens=token_evidence(raw,top[j],ent[j])
                pred=''.join(t['char'] for t in tokens)
                if pred!=r['_baseline']:
                    mismatches.append((r['image_path'],r['_baseline'],pred))
                    if len(mismatches)>=12:
                        break
                    continue
                for i,t in enumerate(tokens):t['score']=contextual_score(model_frozen,tokens,i)
                contextual,removed=correct(tokens,'contexto')
                confidence,removed_conf=correct(tokens,'confianza')
                gt=r['_gt'];before=levenshtein(gt,pred);after=levenshtein(gt,contextual)
                r['_baseline']=pred
                r['_contextual']=contextual
                r['_confidence']=confidence
                r['_tokens']=tokens
                r['_removed']=removed
                r['_removed_conf']=removed_conf
                r['_before_edits']=before
                r['_after_edits']=after
                r['_base_type']=error_type(gt,pred)
                all_results.append(r)
                for t in tokens:
                    all_tokens.append({'image_path':r['image_path'],'track_id':r['track_id'],
                      'posicion':t['pos'],'caracter':t['char'],
                      'confianza':round(t['p'],7),'margen':round(t['margin'],7),
                      'entropia':round(t['entropy'],7),'puntuacion_contextual':round(t['score'],7),
                      'eliminado_contextual':int(t['pos'] in removed),
                      'eliminado_confianza':int(t['pos'] in removed_conf)})
            if mismatches:
                break
            if (offset+BATCH_SIZE)%1000==0 or offset+BATCH_SIZE>=len(rows):
                print(f'Procesadas {min(len(rows),offset+BATCH_SIZE)}/{len(rows)}',flush=True)
    if mismatches:
        print('[ERROR] PARSeq no reproduce predicciones guardadas. Primeras discrepancias:',flush=True)
        for m in mismatches: print('  ',m,flush=True)
        raise RuntimeError('Abortado sin generar metricas: baseline incompatible con inferencia actual')
    if len(all_results)!=EXPECTED_N:
        raise RuntimeError(f'Esperadas {EXPECTED_N} filas; obtenidas {len(all_results)}')
    # La evaluacion GT se efectua despues de aplicar la politica congelada.
    duration=time.perf_counter()-start
    summary=build_summary(all_results,sha256(MODEL_FILE),sha256(POLICY_FILE),
                          sha256(MANIFEST),sha256(BASELINE),duration)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    pred=[]
    for r in all_results:
        pred.append({'image_path':r['image_path'],'source_path':r['source_path'],'track_id':r['track_id'],
          'view_id':r['view_id'],'scenario':r['scenario'],'plate_layout':r['plate_layout'],
          'GT':r['_gt'],'PARSeq_original':r['_baseline'],
          'umbral_confianza':r['_confidence'],'correccion_contextual':r['_contextual'],
          'n_eliminados_contextual':len(r['_removed']),
          'posiciones_eliminadas_contextual':';'.join(str(x) for x in r['_removed']),
          'EM_antes':int(r['_baseline']==r['_gt']),'EM_despues':int(r['_contextual']==r['_gt']),
          'ediciones_antes':r['_before_edits'],'ediciones_despues':r['_after_edits'],
          'tipo_error_base':r['_base_type'],
          'estado':('mejora' if r['_after_edits']<r['_before_edits'] else 'empeora' if r['_after_edits']>r['_before_edits'] else 'igual')})
    write_csv(OUTPUT/'predicciones_comparadas.csv',pred,list(pred[0]))
    write_csv(OUTPUT/'tokens_diagnostico.csv',all_tokens,list(all_tokens[0]))
    write_csv(OUTPUT/'metricas_por_grupo.csv',summary['metricas_por_grupo'],list(summary['metricas_por_grupo'][0]))
    track_rows=[]
    for track,rr in sorted(_group_by_track(all_results).items()):
        track_rows.append({'track_id':track,'scenario':rr[0]['scenario'],'plate_layout':rr[0]['plate_layout'],
            'GT':rr[0]['_gt'],'vistas':len(rr),
            'aciertos_original':sum(r['_gt']==r['_baseline'] for r in rr),
            'aciertos_contextual':sum(r['_gt']==r['_contextual'] for r in rr),
            'modificadas':sum(r['_baseline']!=r['_contextual'] for r in rr)})
    write_csv(OUTPUT/'metricas_por_track.csv',track_rows,list(track_rows[0]))
    (OUTPUT/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUTPUT/'LEEME.txt').write_text(
        'VALIDACION EXTERNA - CORRECTOR PARSEQ ENTRENADO EN ELPD, APLICADO EN LRLPR-26.\n'
        'No se entrena, no se modifican umbrales ni pesos, no hay mascaras ni intervenciones de imagen.\n'
        'ParSeq se reproduce al 100% frente a la baseline val10k.\n'
        'ATENCION: GT annotation_unverified, cinco vistas correlacionadas por track.\n'
        'Las metricas por track y el bootstrap se incluyen para evitar tratar 10.000 vistas como independientes.\n'
        'Las hojas visuales ilustran casos; no sustituyen las metricas agregadas.\n',encoding='utf-8')
    make_visuals(OUTPUT,all_results,summary)
    OUTPUT_ZIP.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(OUTPUT_ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUTPUT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(OUTPUT.parent))
    print('GLOBAL:', {m:{'EM_pct':x['EM_pct'],'CER_pct':x['CER_pct']}
                     for m,x in summary['metricas']['total'].items()},flush=True)
    print('Inserciones puras corregidas:',summary['inserciones_puras_corregidas'],
          '| Correctas originalmente que empeoran:',summary['correctas_originales_empeoradas'],flush=True)
    print('SALIDA:',OUTPUT,flush=True)
    print('ZIP:',OUTPUT_ZIP,flush=True)
    print('RESULTADO: EVALUACION EXTERNA FINALIZADA SIN REENTRENAMIENTO.',flush=True)


if __name__=='__main__':
    main()
