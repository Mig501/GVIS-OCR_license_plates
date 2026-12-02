#!/usr/bin/env python3
"""Evaluacion externa GTC/SMTR frente a RCTC, SVTRv2-Small, LRLPR-26 HR.

Ejecutar SIN argumentos desde la task GPU de Legio2:
  scripts/analysis/svtrv2/evaluate_svtrv2_small_gtc_rctc_lrlpr26.py

Requiere, en la misma carpeta, el script ya validado:
  analyze_svtrv2_small_gtc_decoder.py

Checkpoint original, modo eval(), imagenes originales; NO fine-tuning, NO masks,
NO modificaciones de parametros ni de entradas. El GTC del baseline se mantiene
como modo de inferencia; un forward hook *observacional* lee sus mapas visuales
y calcula despues la rama RCTC sobre esas mismas caracteristicas.

La validacion LRLPR-26 de 10.000 HR ya fue examinada durante el proyecto: es un
experimento de transferencia exploratorio, no un test independiente definitivo.
Las etiquetas originales siguen siendo annotation_unverified.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re
import tempfile
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
MANIFEST = DATASETS / 'processed/LRLPR-26_LPO/val_manifest.csv'
IMAGE_ROOT = DATASETS / 'raw/LRLPR-26/selected_hr/train'
OUT = PROJECT / 'results/analysis/SVTRv2/LRLPR-26/evaluacion_externa_gtc_rctc'
ZIP = OUT.parent / 'SVTRv2_Small_LRLPR26_Evaluacion_GTC_RCTC.zip'
BATCH_SIZE = 8
EXPECTED_IMAGES = 10000
EXPECTED_TRACKS = 2000
EXPECTED_COMMIT = '1ccfc6ee6161f7133b192e16af3a9265273997ba'
GT_PATTERNS = {
    'Brazilian': re.compile(r'[A-Z]{3}[0-9]{4}\Z'),
    'Mercosur': re.compile(r'[A-Z]{3}[0-9][A-Z][0-9]{2}\Z'),
}
REQUIRED = ('image_path', 'source_path', 'text_normalized', 'scenario',
            'plate_layout', 'track_id', 'view_id', 'label_status', 'source_split', 'split')


def pct(a, b):
    return round(100.0 * a / b, 4) if b else 0.0


def load_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(IMAGE_ROOT)
    with MANIFEST.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Columnas ausentes en val_manifest: {sorted(missing)}')
        rows = list(reader)
    if len(rows) != EXPECTED_IMAGES:
        raise ValueError(f'Val esperado={EXPECTED_IMAGES}; real={len(rows)}')
    tracks = defaultdict(list)
    image_keys = set()
    root = IMAGE_ROOT.resolve()
    for i, row in enumerate(rows):
        gt = row['text_normalized'].strip().upper()
        scenario, layout = row['scenario'].strip(), row['plate_layout'].strip()
        track, view = row['track_id'].strip(), row['view_id'].strip()
        if scenario not in ('Scenario-A', 'Scenario-B') or layout not in GT_PATTERNS:
            raise ValueError(f'Escenario o layout inesperados en fila {i+2}')
        if not GT_PATTERNS[layout].fullmatch(gt):
            raise ValueError(f'GT invalido en fila {i+2}: {gt}')
        if (row['split'].strip() != 'val' or row['source_split'].strip() != 'train'
                or row['label_status'].strip() != 'annotation_unverified'):
            raise ValueError(f'Split/estado GT inesperado en fila {i+2}')
        if not track.startswith(scenario + '/' + layout + '/track_'):
            raise ValueError(f'Track incompatible con escenario y formato: {track}')
        if view not in ('001', '002', '003', '004', '005'):
            raise ValueError(f'Vista incorrecta: {view}')
        source = Path(row['source_path'].strip())
        if source.is_absolute() or '..' in source.parts or len(source.parts) != 5:
            raise ValueError(f'Source path inseguro: {source}')
        ext = '.png' if scenario == 'Scenario-A' else '.jpg'
        expected_source = Path('train') / track / f'hr-{view}{ext}'
        if source != expected_source:
            raise ValueError(f'Ruta incompatible: {source}; esperada={expected_source}')
        actual = (MANIFEST.parent / row['image_path']).resolve()
        expected_actual = root / source.relative_to('train')
        if actual != expected_actual or not actual.is_file():
            raise FileNotFoundError(f'Ruta/imagen incorrecta: {actual} (esperada {expected_actual})')
        if actual in image_keys:
            raise ValueError(f'Imagen duplicada: {actual}')
        image_keys.add(actual)
        row['_gt'] = gt
        row['_absolute'] = actual
        row['_track'] = track
        row['_scenario'] = scenario
        row['_layout'] = layout
        tracks[track].append(row)
    if len(tracks) != EXPECTED_TRACKS:
        raise ValueError(f'Tracks esperados={EXPECTED_TRACKS}; reales={len(tracks)}')
    for track, batch in tracks.items():
        if (len(batch) != 5 or len({r['_gt'] for r in batch}) != 1 or
                {r['view_id'] for r in batch} != {'001','002','003','004','005'}):
            raise ValueError(f'Grupo de track incorrecto: {track}')
    return rows


def score(rows, key):
    n = len(rows)
    correct = sum(r[f'{key}_correcta'] for r in rows)
    edits = sum(r[f'{key}_distancia'] for r in rows)
    chars = sum(len(r['gt']) for r in rows)
    counts = Counter(r[f'{key}_error'] for r in rows)
    return {'imagenes': n, 'exactas': correct, 'EM_pct': pct(correct,n),
            'CER_pct': pct(edits,chars), 'ediciones': edits,
            'caracteres_gt': chars, 'tipos_error': dict(counts)}


def summaries(rows):
    outputs = []
    groups = {('TOTAL','TOTAL'): rows}
    for scenario in ('Scenario-A','Scenario-B'):
        for layout in ('Brazilian','Mercosur'):
            groups[(scenario,layout)] = [r for r in rows
                if r['scenario']==scenario and r['plate_layout']==layout]
    for (scenario,layout), subset in groups.items():
        gtc, rctc = score(subset,'gtc'), score(subset,'rctc')
        outputs.append({
          'scenario':scenario,'plate_layout':layout,'imagenes':len(subset),
          'gtc_EM_pct':gtc['EM_pct'],'rctc_EM_pct':rctc['EM_pct'],
          'delta_EM_pp':round(rctc['EM_pct']-gtc['EM_pct'],4),
          'gtc_CER_pct':gtc['CER_pct'],'rctc_CER_pct':rctc['CER_pct'],
          'delta_CER_pp':round(rctc['CER_pct']-gtc['CER_pct'],4),
          'gtc_inserciones_puras':gtc['tipos_error'].get('insercion_pura',0),
          'rctc_inserciones_puras':rctc['tipos_error'].get('insercion_pura',0),
          'gtc_errores_corregidos_por_rctc':sum(not r['gtc_correcta'] and r['rctc_correcta'] for r in subset),
          'gtc_aciertos_perjudicados_por_rctc':sum(r['gtc_correcta'] and not r['rctc_correcta'] for r in subset),
          'inserciones_gtc_totalmente_corregidas':sum(r['gtc_error']=='insercion_pura' and r['rctc_correcta'] for r in subset),
          'nuevas_inserciones_en_aciertos_gtc':sum(r['gtc_correcta'] and r['rctc_error']=='insercion_pura' for r in subset),
        })
    return outputs


def track_summary(rows):
    by_track = defaultdict(list)
    for r in rows:
        by_track[r['track_id']].append(r)
    out = []
    for track, rr in sorted(by_track.items()):
        assert len(rr)==5
        out.append({
            'track_id':track,'gt':rr[0]['gt'],'scenario':rr[0]['scenario'],
            'plate_layout':rr[0]['plate_layout'],
            'gtc_correctas':sum(r['gtc_correcta'] for r in rr),
            'rctc_correctas':sum(r['rctc_correcta'] for r in rr),
            'gtc_ediciones':sum(r['gtc_distancia'] for r in rr),
            'rctc_ediciones':sum(r['rctc_distancia'] for r in rr),
        })
    return out


def bootstrap_gt(rows, repetitions=1200, seed=42):
    """Paired bootstrap over normalized plate GT, not correlated images/views."""
    by_gt=defaultdict(list)
    for r in rows:
        by_gt[r['gt']].append(r)
    units=[]
    for group in by_gt.values():
        units.append((len(group), sum(r['gtc_correcta'] for r in group),
                      sum(r['rctc_correcta'] for r in group),
                      sum(r['gtc_distancia'] for r in group),
                      sum(r['rctc_distancia'] for r in group),
                      sum(len(r['gt']) for r in group)))
    rng=random.Random(seed)
    n=len(units); values_em=[]; values_cer=[]
    for _ in range(repetitions):
        sampled=[units[rng.randrange(n)] for _j in range(n)]
        length=sum(u[0] for u in sampled)
        chars=sum(u[5] for u in sampled)
        values_em.append(100*sum(u[2]-u[1] for u in sampled)/length)
        values_cer.append(100*sum(u[4]-u[3] for u in sampled)/chars)
    values_em.sort(); values_cer.sort()
    low=int(.025*(repetitions-1)); high=int(.975*(repetitions-1))
    return {'unidad':'GT normalizado (todas las vistas y tracks de la misma placa juntos)',
            'grupos':n,'replicas':repetitions,'seed':seed,
            'delta_EM_pp_CI95':[round(values_em[low],4), round(values_em[high],4)],
            'delta_CER_pp_CI95':[round(values_cer[low],4), round(values_cer[high],4)]}


def make_figures(group_stats, images, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    names=[f'{r["scenario"].replace("Scenario-","")}/{r["plate_layout"]}' for r in group_stats if r['scenario']!='TOTAL']
    grp=[r for r in group_stats if r['scenario']!='TOTAL']
    for key, filename, ylabel in (
        ('EM_pct','exact_match_por_formato.png','Exact Match (%)'),
        ('CER_pct','cer_por_formato.png','Character Error Rate (%)'),
    ):
        xs=list(range(len(grp)))
        fig, ax=plt.subplots(figsize=(8,4.6))
        ax.bar([x-.20 for x in xs],[r['gtc_'+key] for r in grp],.40,label='GTC / SMTR')
        ax.bar([x+.20 for x in xs],[r['rctc_'+key] for r in grp],.40,label='RCTC')
        ax.set_xticks(xs,names);ax.set_ylabel(ylabel);ax.legend()
        ax.set_title('SVTRv2-Small | LRLPR-26 HR (GT sin auditoria exhaustiva)')
        fig.tight_layout();fig.savefig(out/filename,dpi=150);plt.close(fig)
    from PIL import Image,ImageDraw,ImageFont
    picks=[]
    groups=(
        ('GTC insercion corregida', lambda r:r['gtc_error']=='insercion_pura' and r['rctc_correcta']),
        ('GTC acierto perjudicado',lambda r:r['gtc_correcta'] and not r['rctc_correcta']),
        ('RCTC insercion pura',lambda r:r['rctc_error']=='insercion_pura'),
        ('Correcta en ambas',lambda r:r['gtc_correcta'] and r['rctc_correcta']),
    )
    for name,predicate in groups:
        sub=[r for r in images if predicate(r)]
        # Representacion balanceada por formato y track; seleccion reproducible.
        take=[];tracks=set()
        for layout in ('Brazilian','Mercosur'):
            for row in sub:
                if row['plate_layout']==layout and row['track_id'] not in tracks:
                    take.append((name,row));tracks.add(row['track_id'])
                if sum(t[1]['plate_layout']==layout for t in take)>=4:break
        picks.extend(take[:8])
    if not picks:return
    font=ImageFont.load_default();h=112;w=1060
    canvas=Image.new('RGB',(w,40+len(picks)*h),'white');draw=ImageDraw.Draw(canvas)
    draw.text((12,10),'SVTRv2-Small | Comparacion GTC vs RCTC | originales HR',font=font,fill=(20,42,70))
    for j,(tag,row) in enumerate(picks):
        yy=40+j*h
        # Las imagenes NO se alteran para la inferencia; este thumbnail es solo para visualizar.
        with Image.open(Path(row['_absolute'])) as original:
            im=original.convert('RGB');im.thumbnail((340,94))
        canvas.paste(im,(12,yy+(h-im.height)//2))
        draw.text((365,yy+9),tag+' · '+row['plate_layout'],font=font,fill=(20,42,70))
        draw.text((365,yy+31),'GT: '+row['gt'],font=font,fill=(20,20,20))
        draw.text((365,yy+54),'GTC: '+row['gtc'],font=font,fill=(12,105,68) if row['gtc_correcta'] else (160,44,40))
        draw.text((365,yy+77),'RCTC: '+row['rctc'],font=font,fill=(12,105,68) if row['rctc_correcta'] else (160,44,40))
    canvas.save(out/'ejemplos_gtc_rctc.png')


def main():
    started=time.perf_counter()
    print('=== GVIS / SVTRv2-Small / EVALUACION GTC vs RCTC / LRLPR-26 HR ===',flush=True)
    print('[RESTRICCIONES] Sin entrenamiento; sin modificar imagenes, GT, pesos ni arquitectura',flush=True)
    print('[AVISO] LRLPR-26 annotation_unverified y validacion ya usada en la investigacion',flush=True)
    if OUT.is_dir() and any(OUT.iterdir()):
        raise FileExistsError(f'La salida ya contiene archivos: {OUT}')
    if ZIP.exists():
        raise FileExistsError(f'El ZIP ya existe: {ZIP}')
    if not base.OPENOCR.is_dir():raise FileNotFoundError(base.OPENOCR)
    if base.git_commit(base.OPENOCR)!=EXPECTED_COMMIT:
        raise RuntimeError('OpenOCR ha cambiado de commit')
    if not base.CONFIG.is_file() or not base.WEIGHTS.is_file():
        raise FileNotFoundError('Faltan checkpoint y config de SVTRv2-Small')
    if base.digest(base.WEIGHTS)!=base.EXPECTED_SHA:
        raise RuntimeError('Checkpoint distinto del SHA256 auditado')
    # Evitar el error de matplotlib al final de una inferencia costosa.
    import matplotlib
    matplotlib.use('Agg')
    from PIL import Image
    import torch
    if not torch.cuda.is_available():raise RuntimeError('GPU CUDA no disponible')
    rows=load_manifest()
    print(f'[DATOS] {len(rows)} imagenes HR; {EXPECTED_TRACKS} tracks; {len(set(r["_gt"] for r in rows))} GT',flush=True)
    print('[SHA256 MANIFEST] '+base.digest(MANIFEST),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    recog, (_smtr_name,_smtr), torch = base.load_model()
    gtc_mods=[(n,m) for n,m in recog.model.named_modules() if m.__class__.__name__=='GTCDecoder']
    ctc_mods=[(n,m) for n,m in recog.model.named_modules() if m.__class__.__name__=='RCTCDecoder']
    if len(gtc_mods)!=1 or len(ctc_mods)!=1:
        raise RuntimeError(f'GTC y RCTC inesperados: {[n for n,_ in gtc_mods]}, {[n for n,_ in ctc_mods]}')
    gtc_name,gtc=gtc_mods[0]
    ctc_name,rctc=ctc_mods[0]
    from openrec.postprocess.ctc_postprocess import CTCLabelDecode
    from tools.engine.config import Config
    cfg=Config(str(base.CONFIG)).cfg
    dictionary=Path(cfg['Global']['character_dict_path'])
    if not dictionary.is_absolute():dictionary=(base.OPENOCR/dictionary).resolve()
    decoder=CTCLabelDecode(character_dict_path=str(dictionary),
                           use_space_char=bool(cfg['Global'].get('use_space_char',False)))
    if decoder.character[0]!='blank':raise RuntimeError('La primera clase RCTC no es blank')
    print(f'[MODELO] {torch.cuda.get_device_name(0)} | GTC={gtc_name} | RCTC={ctc_name} | blank id=0',flush=True)
    # Salidas RCTC obtenidas de los mismos mapas [B,C,H,W] que recibe GTC.
    ctc_records=[];probabilities=[];processed=[0]
    rctc.eval()
    def analyze_rctc(_mod,inputs,_output):
        if not inputs or not torch.is_tensor(inputs[0]) or inputs[0].ndim!=4:
            raise RuntimeError('GTCDecoder no recibe mapa visual [B,C,H,W]')
        x=inputs[0]
        if not torch.isfinite(x).all():raise RuntimeError('Activaciones visuales invalidas')
        prob=rctc(x)
        if not torch.is_tensor(prob) or prob.ndim!=3 or prob.shape[0]!=x.shape[0]:
            raise RuntimeError('RCTC no devolvio matriz de probabilidades [B,T,V]')
        if prob.shape[-1]!=len(decoder.character):
            raise RuntimeError(f'Clases RCTC={prob.shape[-1]} difieren de diccionario={len(decoder.character)}')
        if not torch.isfinite(prob).all() or float(prob.min()) < -1e-5 or float(prob.max()) > 1+1e-5:
            raise RuntimeError('Probabilidades RCTC invalidas')
        if float((prob.sum(-1)-1).abs().max())>1e-3:
            raise RuntimeError('La salida RCTC no esta normalizada como softmax')
        decoded=decoder(prob)
        if len(decoded)!=x.shape[0]:raise RuntimeError('Decodificacion RCTC incompleta')
        ctc_records.extend((str(text),float(conf)) for text,conf in decoded)
        probabilities.extend(prob.detach().float().cpu().unbind(0))
        processed[0]+=x.shape[0]
        if processed[0] % 400 == 0 or processed[0]==EXPECTED_IMAGES:
            print(f'[PROGRESO] {processed[0]}/{EXPECTED_IMAGES} · {time.perf_counter()-started:.1f} s',flush=True)
        # Este hook no modifica la salida GTC: no devuelve nada.
    with tempfile.TemporaryDirectory(prefix='svtrv2_lrlpr26_gtc_rctc_',dir=OUT) as td:
        stage=Path(td)/'all';stage.mkdir()
        warm=Path(td)/'warmup';warm.mkdir()
        for i,row in enumerate(rows):
            name=f'{i:05d}{row["_absolute"].suffix.lower()}'
            (stage/name).symlink_to(row['_absolute'])
            if i<BATCH_SIZE:(warm/name).symlink_to(row['_absolute'])
        print('[WARMUP] Dos pases GTC sobre el primer lote antes de capturar RCTC',flush=True)
        with torch.inference_mode():
            for _ in range(2):
                w=recog(img_path=str(warm),batch_num=BATCH_SIZE)
                if len(w)!=BATCH_SIZE:raise RuntimeError('Warmup GTC incompleto')
            torch.cuda.synchronize()
        handle=gtc.register_forward_hook(analyze_rctc)
        try:
            with torch.inference_mode():
                gtc_outputs=recog(img_path=str(stage),batch_num=BATCH_SIZE)
                torch.cuda.synchronize()
        finally:
            handle.remove()
    if len(gtc_outputs)!=EXPECTED_IMAGES or len(ctc_records)!=EXPECTED_IMAGES or len(probabilities)!=EXPECTED_IMAGES:
        raise RuntimeError(f'Inferencia incompleta: GTC {len(gtc_outputs)}, RCTC {len(ctc_records)}')
    records=[]
    for i,(row,rec,(raw_ctc,conf)) in enumerate(zip(rows,gtc_outputs,ctc_records)):
        file=rec.get('file') if isinstance(rec,dict) else None
        if not file or not Path(str(file)).stem.isdecimal() or int(Path(str(file)).stem)!=i:
            raise RuntimeError(f'Orden de archivos diferente al orden de capturas en indice {i}: {file}')
        raw_gtc=base.get_text(rec)
        gtc=base.normalize(raw_gtc);rctc=base.normalize(raw_ctc);gt=row['_gt']
        kind_gtc=base.error_type(gt,gtc);kind_rctc=base.error_type(gt,rctc)
        records.append({
            'image_path':row['image_path'],'source_path':row['source_path'],
            'track_id':row['_track'],'view_id':row['view_id'],
            'scenario':row['_scenario'],'plate_layout':row['_layout'],
            'label_status':row['label_status'],'gt':gt,
            'gtc_raw':raw_gtc,'gtc':gtc,'rctc_raw':raw_ctc,'rctc':rctc,
            'rctc_confianza':round(conf,6),
            'gtc_correcta':int(gtc==gt),'rctc_correcta':int(rctc==gt),
            'gtc_distancia':base.edit_distance(gt,gtc),
            'rctc_distancia':base.edit_distance(gt,rctc),
            'gtc_error':kind_gtc,'rctc_error':kind_rctc,
            'gtc_insercion_pura_resuelta':int(kind_gtc=='insercion_pura' and rctc==gt),
            '_absolute':str(row['_absolute']),
        })
    print('[COMPLETADO] 10000 predicciones GTC y RCTC; calculando metricas',flush=True)
    cols=[key for key in records[0] if not key.startswith('_')]
    base.write_csv(OUT/'predicciones_gtc_rctc.csv',records,cols)
    group_stats=summaries(records)
    base.write_csv(OUT/'metricas_por_formato.csv',group_stats,list(group_stats[0]))
    by_tracks=track_summary(records)
    base.write_csv(OUT/'metricas_por_track.csv',by_tracks,list(by_tracks[0]))
    improved=[r for r in records if not r['gtc_correcta'] and r['rctc_correcta']]
    damaged=[r for r in records if r['gtc_correcta'] and not r['rctc_correcta']]
    fixed=[r for r in records if r['gtc_error']=='insercion_pura' and r['rctc_correcta']]
    remaining=[r for r in records if r['rctc_error']=='insercion_pura']
    for filename,collection in (
        ('errores_gtc_corregidos_por_rctc.csv',improved),
        ('aciertos_gtc_perjudicados_por_rctc.csv',damaged),
        ('inserciones_gtc_corregidas.csv',fixed),
        ('inserciones_rctc_restantes.csv',remaining),
    ):
        base.write_csv(OUT/filename,collection,cols)
    selection=[];used_tracks=set()
    for tag,predicate in (
        ('insercion_gtc_corregida',lambda r:r['gtc_error']=='insercion_pura' and r['rctc_correcta']),
        ('insercion_rctc',lambda r:r['rctc_error']=='insercion_pura'),
        ('omision_rctc',lambda r:r['rctc_error']=='omision_pura'),
        ('acierto_gtc_perjudicado',lambda r:r['gtc_correcta'] and not r['rctc_correcta']),
        ('ambas_correctas',lambda r:r['gtc_correcta'] and r['rctc_correcta']),
    ):
        for layout in ('Brazilian','Mercosur'):
            matches=[(i,r) for i,r in enumerate(records) if predicate(r) and r['plate_layout']==layout and r['track_id'] not in used_tracks]
            for i,r in matches[:5]:
                selection.append((tag,i));used_tracks.add(r['track_id'])
    token_rows=[]
    for tag,i in selection:
        p=probabilities[i]
        ids=p.argmax(-1).tolist()
        counter=0
        for t,vec in enumerate(p):
            top_p, top_ids=torch.topk(vec,2)
            idx=ids[t]
            emitted=idx!=0 and (t==0 or idx!=ids[t-1])
            if emitted:counter+=1
            token_rows.append({
                'categoria':tag,'image_path':records[i]['image_path'],
                'track_id':records[i]['track_id'],'gt':records[i]['gt'],
                'gtc':records[i]['gtc'],'rctc':records[i]['rctc'],
                't':t,'top_char':decoder.character[idx],
                'top_p':round(float(top_p[0]),7),
                'second_char':decoder.character[int(top_ids[1])],
                'margin':round(float(top_p[0]-top_p[1]),7),
                'p_blank':round(float(vec[0]),7),
                'entropy':round(float(-(vec*vec.clamp_min(1e-12).log()).sum()),7),
                'emite_ctc':int(emitted),
                'caracter_posicion':counter-1 if emitted else '',
            })
    token_cols=['categoria','image_path','track_id','gt','gtc','rctc','t','top_char','top_p','second_char','margin','p_blank','entropy','emite_ctc','caracter_posicion']
    base.write_csv(OUT/'alineamientos_rctc_ejemplos.csv',token_rows,token_cols)
    gtc_all=score(records,'gtc');ctc_all=score(records,'rctc')
    boot=bootstrap_gt(records)
    summary={
        'dataset':'LRLPR-26 10k HR val, GT annotation_unverified',
        'tamano':len(records),'tracks':len(by_tracks),
        'GT_distintos':len(set(r['gt'] for r in records)),
        'metodo':'SVTRv2-Small; GTC como inferencia oficial; RCTC sobre las mismas caracteristicas via hook',
        'checkpoint_sha256':base.digest(base.WEIGHTS),
        'openocr_commit':base.git_commit(base.OPENOCR),
        'config_sha256':base.digest(base.CONFIG),
        'manifest_sha256':base.digest(MANIFEST),
        'gtc':gtc_all,'rctc':ctc_all,
        'delta_EM_pp':round(ctc_all['EM_pct']-gtc_all['EM_pct'],4),
        'delta_CER_pp':round(ctc_all['CER_pct']-gtc_all['CER_pct'],4),
        'errores_gtc_corregidos_por_rctc':len(improved),
        'aciertos_gtc_perjudicados_por_rctc':len(damaged),
        'inserciones_gtc_corregidas':len(fixed),
        'inserciones_rctc_restantes':len(remaining),
        'bootstrap_por_gt':boot,
        'sin_cambio_de_imagenes':True,'sin_entrenamiento':True,'sin_cambio_de_pesos':True,
        'test_reservado_intacto':True,
        'limitacion':'Validation LRLPR-26 reutilizada durante investigacion; GT no verificado exhaustivamente; padding por batch',
        'segundos':round(time.perf_counter()-started,2),
    }
    (OUT/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    report=[
        '# SVTRv2-Small: evaluacion de GTC/SMTR y RCTC en LRLPR-26 HR', '',
        '## Protocolo','',
        '- 10.000 imagenes HR del val_manifest existente: 2.000 tracks, cinco vistas por track.',
        '- GTC y RCTC del mismo checkpoint sobre identicas caracteristicas del encoder.',
        '- Imagenes originales por enlaces simbolicos; sin cambios de pixeles ni pesos.',
        '- GTC mantiene infer_gtc=True. RCTC se ejecuta en modo eval durante un hook de observacion.',
        '- RCTC greedy, blank id=0; se preserva el orden del manifiesto y batch=8.',
        '- Comparacion exploratoria de transferencia, no test independiente. GT annotation_unverified.', '',
        '## Metricas globales','',
        '| Rama | EM | CER | Inserciones puras |','|---|---:|---:|---:|',
        f'| GTC | {gtc_all["EM_pct"]:.2f} % | {gtc_all["CER_pct"]:.2f} % | {gtc_all["tipos_error"].get("insercion_pura",0)} |',
        f'| RCTC | {ctc_all["EM_pct"]:.2f} % | {ctc_all["CER_pct"]:.2f} % | {ctc_all["tipos_error"].get("insercion_pura",0)} |', '',
        f'- Variacion RCTC vs GTC: EM {summary["delta_EM_pp"]:+.2f} pp; CER {summary["delta_CER_pp"]:+.2f} pp.',
        f'- GTC errores corregidos por RCTC: {len(improved)}; aciertos perjudicados: {len(damaged)}.',
        f'- Inserciones puras GTC totalmente corregidas: {len(fixed)}; inserciones restantes en RCTC: {len(remaining)}.',
        f'- IC95 de delta EM agrupado por GT: {boot["delta_EM_pp_CI95"]} pp.', '',
        '## Por escenario y formato','',
        '| Grupo | N | EM GTC | EM RCTC | delta EM (pp) | Inserciones GTC / RCTC |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for x in group_stats[1:]:
        report.append(f'| {x["scenario"]}/{x["plate_layout"]} | {x["imagenes"]} | {x["gtc_EM_pct"]:.2f}% | {x["rctc_EM_pct"]:.2f}% | {x["delta_EM_pp"]:+.2f} | {x["gtc_inserciones_puras"]} / {x["rctc_inserciones_puras"]} |')
    report += ['', '## Interpretacion y limites', '',
        'Las cifras permiten comprobar si la ventaja de RCTC frente a GTC, observada en ELPD, se mantiene en LRLPR-26.',
        'Los logits y las probabilidades RCTC solo se usan para diagnostico: no se aplican reglas adicionales con GT en inferencia.',
        'Las cinco vistas de un track son dependientes; el bootstrap agrupa ademas por texto GT para evitar duplicados de placa.',
        'Esta validacion se utilizo para formular hipotesis y NO reemplaza el test reservado.',
        'No se ha entrenado una nueva arquitectura ni desarrollado aun una mejora original de RCTC.',
        'Si RCTC reduce inserciones con balances globales positivos, el proximo paso sera analizar los errores remanentes',
        'para formular intervenciones adaptativas internas en logits y alineamientos CTC.', '',
    ]
    (OUT/'informe.md').write_text('\n'.join(report),encoding='utf-8')
    # Las predicciones, resumen y alineamientos ya estan guardados antes de graficos/ZIP.
    make_figures(group_stats,records,OUT/'visuales')
    with (OUT/'SHA256SUMS.txt').open('w',encoding='utf-8') as f:
        for file in sorted(OUT.rglob('*')):
            if file.is_file() and file.name!='SHA256SUMS.txt':
                f.write(base.digest(file)+'  '+str(file.relative_to(OUT))+'\n')
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in sorted(OUT.rglob('*')):
            if file.is_file():
                z.write(file,arcname=OUT.name+'/'+str(file.relative_to(OUT)))
    print(f'[METRICAS] GTC EM={gtc_all["EM_pct"]:.2f}% CER={gtc_all["CER_pct"]:.2f}% | '
          f'RCTC EM={ctc_all["EM_pct"]:.2f}% CER={ctc_all["CER_pct"]:.2f}%',flush=True)
    print(f'[TRANSICIONES] {len(improved)} errores GTC corregidos | {len(damaged)} aciertos GTC perjudicados',flush=True)
    print(f'[ZIP] {ZIP}',flush=True)
    print('=== FINALIZADO ===',flush=True)


if __name__=='__main__':
    main()
