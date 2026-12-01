#!/usr/bin/env python3
"""GVIS / PARSeq: evaluacion exploratoria de cabezas MHA2 H4 y H11.

Ruta: scripts/analysis/parseq/evaluate_parseq_mha2_heads_full_datasets.py
Task: GVIS: Ejecutar en GPU (1 GPU, 4 CPU, 16 GB, 03:00:00).
Sin argumentos. Requiere el script previo
scripts/analysis/parseq/analyze_parseq_mha2_head_ablation.py junto a este.

Evalua las 733 imagenes ELPD V17 y las 10.000 HR de validacion LRLPR-26.
Se atenua (0.5) o anula (0.0) una sola cabeza de la ultima capa MHA2
antes de out_proj, durante AR y REF. No modifica imagenes, GT ni pesos.
Las cabezas se eligieron exploratoriamente usando estas mismas fuentes:
esta no es una evaluacion independiente, ni autoriza entrenar una compuerta.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import analyze_parseq_mha2_head_ablation as prev

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
ELPD_CSV = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
LRLPR_CSV = PROJECT / 'results/baselines/LRLPR-26/parseq_pretrained_val10k/predictions.csv'
ELPD_ROOT = DATASETS / 'processed/ELPD_LPO'
LRLPR_ROOT = DATASETS / 'raw/LRLPR-26/selected_hr/train'
MODEL_CACHE = DATASETS / 'models/torch_hub'
OUT = PROJECT / 'results/analysis/PARSeq/evaluacion_global_cabezas_mha2'
OUT_ZIP = OUT.parent / 'PARSeq_Evaluacion_Global_Cabezas_MHA2.zip'
HEADS = (4, 11)  # 0-indexados; elegidos en experimento previo
FACTORS = (0.5, 0.0)
SETTINGS = tuple((h, f) for h in HEADS for f in FACTORS)
EXPECTED = {'ELPD': 733, 'LRLPR-26': 10000}
GERMAN_PRIORITY = {'DANKE82', 'WANNE685', 'DUS170', 'GAJ169', 'SUFF170'}
SEED = 42

BASE_COLS = ['dataset', 'id', 'track', 'formato', 'gt', 'pred_referencia',
             'pred_reproducida', 'raw_original', 'categoria_original', 'ediciones_originales']
INTERV_COLS = ['dataset', 'id', 'track', 'formato', 'gt', 'cabeza', 'factor',
               'pred_base', 'pred_intervenida', 'raw_intervenida',
               'categoria_base', 'categoria_intervenida', 'ediciones_base',
               'ediciones_intervenida', 'cambio_ediciones', 'EM_base',
               'EM_intervenida', 'resultado']
AGG_COLS = ['dataset', 'formato', 'cabeza', 'factor', 'imagenes', 'correctas_base',
            'correctas_interv', 'EM_base_pct', 'EM_interv_pct', 'delta_EM_pp',
            'CER_base_pct', 'CER_interv_pct', 'delta_CER_pp', 'ediciones_base',
            'ediciones_interv', 'inserciones_puras_base', 'inserciones_puras_interv',
            'inserciones_puras_corregidas_EM', 'inserciones_puras_resueltas_categoria',
            'inserciones_puras_nuevas', 'omisiones_puras_base', 'omisiones_puras_interv',
            'errores_corregidos_EM', 'aciertos_perdidos', 'mejor_edicion',
            'peor_edicion', 'predicciones_cambiadas']


def category(gt: str, pred: str) -> str:
    if gt == pred:
        return 'correcta'
    if len(pred) > len(gt) and prev.is_subseq(gt, pred):
        return 'insercion_pura'
    if len(pred) < len(gt) and prev.is_subseq(pred, gt):
        return 'omision_pura'
    if len(pred) == len(gt):
        return 'otro_igual_longitud'
    return 'otro_distinta_longitud'


def hashes(path: Path) -> str:
    return prev.sha256(path)


def read_data():
    erows = prev.read_csv(ELPD_CSV, ['image_path', 'ground_truth', 'prediction_normalized', 'exact_match'])
    lrows = prev.read_csv(LRLPR_CSV, ['source_path', 'track_id', 'scenario', 'plate_layout',
                                     'ground_truth', 'prediction_normalized'])
    if len(erows) != EXPECTED['ELPD'] or len(lrows) != EXPECTED['LRLPR-26']:
        raise ValueError(f'Tamanos no esperados: ELPD={len(erows)}, LRLPR={len(lrows)}')
    data = []
    for r in erows:
        rel = Path(r['image_path'])
        if rel.is_absolute() or len(rel.parts) != 2 or rel.parts[0] != 'images':
            raise ValueError(f'Ruta ELPD inesperada: {rel}')
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if not gt or gt != prev.normalize(gt) or pred != prev.normalize(pred):
            raise ValueError(f'GT/pred no normalizados en ELPD: {rel}')
        if (r['exact_match'].strip().lower() in ('true', 'yes', '1')) != (gt == pred):
            raise ValueError(f'EM ELPD no coincide con referencia: {rel}')
        data.append(dict(dataset='ELPD', id=rel.as_posix(), track='', formato='europeo_mixto',
                         gt=gt, pred_ref=pred, path=prev.safe_img(ELPD_ROOT, rel)))
    for r in lrows:
        src = Path(r['source_path'])
        if src.is_absolute() or len(src.parts) < 5 or src.parts[0] != 'train':
            raise ValueError(f'Ruta LRLPR inesperada: {src}')
        if r['track_id'] != '/'.join(src.parts[1:-1]):
            raise ValueError(f'Track incompatible con ruta: {src}')
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if len(gt) != 7 or gt != prev.normalize(gt) or pred != prev.normalize(pred):
            raise ValueError(f'GT/pred no normalizados en LRLPR: {src}')
        data.append(dict(dataset='LRLPR-26', id=src.as_posix(), track=r['track_id'],
                         formato=f'{r["scenario"]}/{r["plate_layout"]}', gt=gt,
                         pred_ref=pred, path=prev.safe_img(LRLPR_ROOT, src.relative_to('train'))))
    counts = Counter(r['dataset'] for r in data)
    if any(counts[d] != n for d, n in EXPECTED.items()):
        raise RuntimeError(f'Recuentos incorrectos: {counts}')
    if len({(r['dataset'], r['id']) for r in data}) != len(data):
        raise RuntimeError('Imagen repetida')
    em_ref = {ds:sum(r['gt'] == r['pred_ref'] for r in data if r['dataset'] == ds) for ds in EXPECTED}
    if em_ref != {'ELPD': 517, 'LRLPR-26': 6220}:
        raise RuntimeError(f'Las referencias no coinciden con los baselines conocidos: {em_ref}')
    tracks = defaultdict(list)
    for r in data:
        if r['dataset'] == 'LRLPR-26':
            tracks[r['track']].append(r)
    if len(tracks) != 2000 or any(len(v) != 5 or len({x['gt'] for x in v}) != 1 for v in tracks.values()):
        raise RuntimeError('LRLPR no contiene 2000 tracks con cinco vistas y GT constante')
    print(f'[DATOS] ELPD=733, LRLPR=10000, tracks LRLPR={len(tracks)}, EM referencia={em_ref}', flush=True)
    return data


def aggregate_dataset(baselines, interventions):
    """Agrega una unica configuracion; tambien desglosa por layout."""
    bmap = {(r['dataset'], r['id']): r for r in baselines}
    groups = defaultdict(list)
    for r in interventions:
        for fmt in ('TODOS', r['formato']):
            groups[(r['dataset'], fmt, int(r['cabeza']), float(r['factor']))].append(r)
    summary = []
    for (ds, fmt, head, factor), rows in sorted(groups.items()):
        gt_total = sum(len(r['gt']) for r in rows)
        cm_base = Counter(); cm_new = Counter(); e0=e1=c0=c1=0
        ch = Counter()
        for r in rows:
            base = bmap[(r['dataset'], r['id'])]
            gt, before, after = r['gt'], base['pred_reproducida'], r['pred_intervenida']
            cm_base[category(gt, before)] += 1
            cm_new[category(gt, after)] += 1
            x = prev.edit_distance(gt, before)
            y = prev.edit_distance(gt, after)
            e0 += x; e1 += y
            c0 += gt == before; c1 += gt == after
            ch['changed'] += before != after
            ch['better'] += y < x
            ch['worse'] += y > x
            ch['corrected'] += before != gt and after == gt
            ch['damaged'] += before == gt and after != gt
            ch['ins_fix_em'] += category(gt, before) == 'insercion_pura' and after == gt
            ch['ins_fix_cat'] += category(gt, before) == 'insercion_pura' and category(gt, after) != 'insercion_pura'
            ch['new_ins'] += category(gt, before) != 'insercion_pura' and category(gt, after) == 'insercion_pura'
        n = len(rows)
        summary.append(dict(dataset=ds, formato=fmt, cabeza=head, factor=factor, imagenes=n,
                            correctas_base=c0, correctas_interv=c1,
                            EM_base_pct=round(100*c0/n, 4), EM_interv_pct=round(100*c1/n, 4),
                            delta_EM_pp=round(100*(c1-c0)/n, 4),
                            CER_base_pct=round(100*e0/gt_total, 4),
                            CER_interv_pct=round(100*e1/gt_total, 4),
                            delta_CER_pp=round(100*(e1-e0)/gt_total, 4),
                            ediciones_base=e0, ediciones_interv=e1,
                            inserciones_puras_base=cm_base['insercion_pura'],
                            inserciones_puras_interv=cm_new['insercion_pura'],
                            inserciones_puras_corregidas_EM=ch['ins_fix_em'],
                            inserciones_puras_resueltas_categoria=ch['ins_fix_cat'],
                            inserciones_puras_nuevas=ch['new_ins'],
                            omisiones_puras_base=cm_base['omision_pura'],
                            omisiones_puras_interv=cm_new['omision_pura'],
                            errores_corregidos_EM=ch['corrected'],
                            aciertos_perdidos=ch['damaged'], mejor_edicion=ch['better'],
                            peor_edicion=ch['worse'], predicciones_cambiadas=ch['changed']))
    return summary


def group_bootstrap(interventions, bmap, repeats=1200):
    """Bootstrap descriptivo por agrupacion de GT (conserva vistas correlacionadas)."""
    import numpy as np
    rng = np.random.default_rng(SEED)
    results = []
    for ds in ('ELPD', 'LRLPR-26'):
        for head, factor in SETTINGS:
            rows = [r for r in interventions if r['dataset']==ds and int(r['cabeza'])==head and float(r['factor'])==factor]
            grouped = defaultdict(lambda: [0,0,0,0])
            for r in rows:
                base = bmap[(ds,r['id'])]
                # Agrupar por placa GT en ambos datasets para mantener repetidos juntos
                g = grouped[r['gt']]
                g[0] += int(r['pred_intervenida'] == r['gt']) - int(base['pred_reproducida']==r['gt'])
                g[1] += 1
                g[2] += prev.edit_distance(r['gt'],r['pred_intervenida'])-prev.edit_distance(r['gt'],base['pred_reproducida'])
                g[3] += len(r['gt'])
            vals = np.array(list(grouped.values()), dtype=np.float64)
            n = len(vals)
            if n < 2: raise RuntimeError('No hay grupos para bootstrap')
            em = []; cer = []
            # Bloques pequenos para no crear una matriz excesiva en memoria
            for i in range(0,repeats,100):
                k = min(100, repeats-i)
                idx = rng.integers(0,n,size=(k,n))
                summ = vals[idx].sum(axis=1)
                em.extend((100*summ[:,0]/summ[:,1]).tolist())
                cer.extend((100*summ[:,2]/summ[:,3]).tolist())
            results.append(dict(dataset=ds,cabeza=head,factor=factor,unidad_bootstrap='GT_placa',
                                grupos=n,repeticiones=repeats,
                                delta_EM_pp_p025=round(float(np.quantile(em,.025)),4),
                                delta_EM_pp_p975=round(float(np.quantile(em,.975)),4),
                                delta_CER_pp_p025=round(float(np.quantile(cer,.025)),4),
                                delta_CER_pp_p975=round(float(np.quantile(cer,.975)),4)))
    return results


def write_csv(path, rows, cols):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer=csv.DictWriter(file,fieldnames=cols,extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def render_visuals(summary, interventions, bmap, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont
    viz = OUT/'visuales'; viz.mkdir(exist_ok=True)
    for ds in ('ELPD', 'LRLPR-26'):
        rows = [r for r in summary if r['dataset'] == ds and r['formato'] == 'TODOS']
        labels = [f'H{h}, factor={f:g}' for h,f in SETTINGS]
        results = {(int(r['cabeza']),float(r['factor'])):r for r in rows}
        x = list(range(4))
        fig, ax = plt.subplots(figsize=(11,4.7))
        values = [results[(h,f)]['delta_EM_pp'] for h,f in SETTINGS]
        ax.bar(x,values)
        ax.axhline(0,color='gray',linestyle='--',linewidth=1)
        ax.set_xticks(x,labels)
        ax.set_ylabel('Cambio EM (puntos porcentuales)')
        ax.set_title(f'{ds}: impacto global de la ablación MHA2')
        ax.grid(axis='y',alpha=.2); fig.tight_layout()
        fig.savefig(viz/f'delta_em_{ds.lower().replace("-","_")}.png',dpi=180); plt.close(fig)
        fig, ax = plt.subplots(figsize=(11,4.7))
        v1 = [results[(h,f)]['inserciones_puras_corregidas_EM'] for h,f in SETTINGS]
        v2 = [results[(h,f)]['aciertos_perdidos'] for h,f in SETTINGS]
        ax.bar([z-.18 for z in x],v1,width=.36,label='Inserciones corregidas hasta GT')
        ax.bar([z+.18 for z in x],v2,width=.36,label='Aciertos anteriormente correctos perdidos')
        ax.set_xticks(x,labels); ax.set_ylabel('Imágenes')
        ax.set_title(f'{ds}: balance de correcciones y daños')
        ax.legend(); fig.tight_layout()
        fig.savefig(viz/f'balance_{ds.lower().replace("-","_")}.png',dpi=180); plt.close(fig)
    # Cuatro hojas de contacto: ejemplos de correccion y perjuicio por dataset.
    source={(r['dataset'],r['id']):r for r in data}
    try:
        normal=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
        small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    except OSError:
        normal=ImageFont.load_default(); small=normal
    for ds in ('ELPD','LRLPR-26'):
        for typ in ('corregida','perjudicada'):
            candidates = []
            for r in interventions:
                if r['dataset'] != ds:continue
                base=bmap[(ds,r['id'])]
                if typ=='corregida' and r['pred_intervenida']==r['gt'] and base['pred_reproducida']!=r['gt']:
                    candidates.append(r)
                if typ=='perjudicada' and base['pred_reproducida']==r['gt'] and r['pred_intervenida']!=r['gt']:
                    candidates.append(r)
            candidates.sort(key=lambda r:(-abs(int(r['cambio_ediciones'])),int(r['cabeza']),-float(r['factor']),r['id']))
            unique=[];seen=set()
            for r in candidates:
                if r['id'] in seen:continue
                unique.append(r); seen.add(r['id'])
                if len(unique)==10:break
            canvas=Image.new('RGB',(1020,max(150,len(unique)*140+55)),'white')
            draw=ImageDraw.Draw(canvas)
            draw.text((15,10),f'{ds}: ejemplos de ablacion MHA2 ({typ})',fill='black',font=normal)
            if not unique:draw.text((15,70),'No se encontraron ejemplos de esta categoria.',fill='black',font=small)
            for i,r in enumerate(unique):
                y=50+140*i
                with Image.open(source[(ds,r['id'])]['path']) as im:
                    im=im.convert('RGB'); im.thumbnail((400,100))
                    canvas.paste(im,(15,y+5))
                draw.text((445,y+5),f'H{r["cabeza"]} factor={r["factor"]} GT: {r["gt"]}',fill='black',font=small)
                draw.text((445,y+30),f'Original: {r["pred_base"]}',fill='black',font=small)
                draw.text((445,y+55),f'Intervenida: {r["pred_intervenida"]}',fill='black',font=small)
                draw.text((445,y+80),f'Ediciones: {r["ediciones_base"]} -> {r["ediciones_intervenida"]}',fill='black',font=small)
            canvas.save(viz/f'ejemplos_{typ}_{ds.lower().replace("-","_")}.png')


def make_report(summary, intervals, interventions, baselines, data):
    bmap={(r['dataset'],r['id']):r for r in baselines}
    by_conf={(r['dataset'],int(r['cabeza']),float(r['factor'])):r for r in summary if r['formato']=='TODOS'}
    report=[]
    report.append('# PARSeq: evaluacion global exploratoria de las cabezas 4 y 11 de MHA2')
    report.append('')
    report.append('## Protocolo')
    report.append('- ELPD V17: 733 GT revisados; LRLPR-26: 10000 HR de validacion, 2000 tracks (GT no auditado individualmente).')
    report.append('- Se escala una sola cabeza en la **ultima** MHA2, factor 0.5 o 0.0, antes de out_proj, en AR y REF.')
    report.append('- No se alteran pixeles, GT ni pesos. Se exige reproducir exactamente las 10733 predicciones del baseline.')
    report.append('- Las cabezas se seleccionaron tras observar resultados de ELPD y LRLPR. Estas pruebas sobre las mismas fuentes **NO son un test independiente**; cualquier mejora es exploratoria.')
    report.append('- Agrupacion bootstrap por texto GT para conservar vistas correlacionadas; intervalos descriptivos, no validacion independiente.')
    report.append('')
    report.append('## Resultados globales')
    report.append('')
    report.append('| Dataset | Cabeza | Factor | EM base | EM interv | ΔEM pp | CER base | CER interv | ΔCER pp | Inserciones puras corregidas EM | Aciertos perdidos |')
    report.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for ds in ('ELPD','LRLPR-26'):
        for h,f in SETTINGS:
            r=by_conf[(ds,h,f)]
            report.append(f'| {ds} | {h} | {f:g} | {r["EM_base_pct"]:.2f}% | {r["EM_interv_pct"]:.2f}% | {r["delta_EM_pp"]:+.2f} | {r["CER_base_pct"]:.2f}% | {r["CER_interv_pct"]:.2f}% | {r["delta_CER_pp"]:+.2f} | {r["inserciones_puras_corregidas_EM"]} | {r["aciertos_perdidos"]} |')
    report.append('')
    report.append('## Limitaciones y criterio de decision')
    report.append('- En el análisis anterior se escogieron estas cabezas a partir de cohortes enriquecidas en errores: los beneficios iniciales no reflejaban la prevalencia real de inserciones.')
    report.append('- No consideraremos una compuerta justificada si la mejora global no compensa la perdida de aciertos o aumenta excesivamente CER/omisiones.')
    report.append('- La evaluacion repetida de LRLPR-26 para generar/seleccionar hipotesis invalida usarla como test final no sesgado.')
    report.append('- Aunque una intervencion mejore, desactivar una cabeza es una perturbacion fija, no demuestra que un gating dinamico entrenado vaya a generalizar.')
    report.append('- Antes de entrenar una mejora: definir splits disjuntos por vehiculo/placa, entrenamiento y validacion, y un test externo intacto.')
    report.append('')
    report.append('## Cohorte alemana estricta de cinco inserciones internas')
    relevant = [r for r in data if r['dataset']=='ELPD' and r['gt'] in GERMAN_PRIORITY and r['pred_ref']!=r['gt']]
    for datum in relevant:
        report.append(f'- **{datum["gt"]}** ({datum["pred_ref"]}): ' + '; '.join(
            f'H{h}/f{f:g}: '+next((r['pred_intervenida'] for r in interventions if r['dataset']=='ELPD' and r['id']==datum['id'] and int(r['cabeza'])==h and float(r['factor'])==f),'SIN RESULTADO')
            for h,f in SETTINGS))
    report.append('')
    report.append('Consultar `metricas_por_formato.csv`, `intervalos_bootstrap_placa.csv` y las hojas de contacto para evaluar las diferencias por formato y los efectos secundarios.')
    (OUT/'informe_breve.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    return relevant


def main():
    import torch
    from PIL import Image
    from torchvision import transforms as T

    print('=== PARSEQ · EVALUACION GLOBAL MHA2 H4 Y H11 ===', flush=True)
    if OUT.exists() or OUT_ZIP.exists():
        raise FileExistsError(f'No sobrescribir: {OUT} / {OUT_ZIP}')
    prev.test_head_gate_cpu()
    print('[PREFLIGHT] Validacion del HeadGate completa', flush=True)
    data=read_data()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible. Ejecutar mediante GVIS: Ejecutar en GPU')
    torch.manual_seed(SEED); torch.set_num_threads(2)
    os.environ.setdefault('TORCH_HOME',str(MODEL_CACHE))
    model=torch.hub.load('baudm/parseq:main','parseq',pretrained=True,trust_repo=True).eval().cuda()
    core=model.model
    if not bool(core.decode_ar) or int(core.refine_iters)!=1:
        raise RuntimeError('PARSeq debe estar configurado con AR y 1 REF')
    if tuple(int(x) for x in model.hparams.img_size)!=(32,128):
        raise RuntimeError('Tamano de entrada inesperado')
    mha=core.decoder.layers[-1].cross_attn
    if mha.num_heads!=12:
        raise RuntimeError(f'Se esperaban 12 cabezas, hay {mha.num_heads}')
    transform=T.Compose([T.Resize((32,128),T.InterpolationMode.BICUBIC),T.ToTensor(),T.Normalize(.5,.5)])
    gate=prev.HeadGate(mha)
    # Guardado progresivo: los CSV sobreviven a fallos posteriores en graficos/ZIP.
    OUT.mkdir(parents=True,exist_ok=False)
    base_file=(OUT/'predicciones_baseline.csv').open('w',newline='',encoding='utf-8-sig')
    interventions_file=(OUT/'predicciones_intervenidas.csv').open('w',newline='',encoding='utf-8-sig')
    wb=csv.DictWriter(base_file,fieldnames=BASE_COLS); wb.writeheader()
    wi=csv.DictWriter(interventions_file,fieldnames=INTERV_COLS); wi.writeheader()
    begin=time.monotonic()
    try:
        for i,item in enumerate(data,1):
            with Image.open(item['path']) as im:
                x=transform(im.convert('RGB')).unsqueeze(0).cuda()
            gate.set(None,1)
            raw, before=prev.infer(model,x)
            if before!=item['pred_ref']:
                raise RuntimeError(f'No se reproduce baseline en imagen {i}/{len(data)} ({item["dataset"]} {item["id"]}): {before} != {item["pred_ref"]}')
            gt=item['gt']; d0=prev.edit_distance(gt,before)
            wb.writerow(dict(dataset=item['dataset'],id=item['id'],track=item['track'],formato=item['formato'],
                             gt=gt,pred_referencia=item['pred_ref'],pred_reproducida=before,
                             raw_original=raw,categoria_original=category(gt,before),ediciones_originales=d0))
            for h,f in SETTINGS:
                gate.set(h,f)
                raw_mod, after=prev.infer(model,x)
                d1=prev.edit_distance(gt,after)
                wi.writerow(dict(dataset=item['dataset'],id=item['id'],track=item['track'],formato=item['formato'],
                                 gt=gt,cabeza=h,factor=f,pred_base=before,pred_intervenida=after,
                                 raw_intervenida=raw_mod,categoria_base=category(gt,before),
                                 categoria_intervenida=category(gt,after),ediciones_base=d0,
                                 ediciones_intervenida=d1,cambio_ediciones=d1-d0,
                                 EM_base=int(before==gt),EM_intervenida=int(after==gt),
                                 resultado='mejora' if d1<d0 else 'empeora' if d1>d0 else 'igual'))
            if i%100==0 or i==len(data):
                base_file.flush(); interventions_file.flush()
                print(f'[PROGRESO] {i}/{len(data)} · {(time.monotonic()-begin):.0f} s',flush=True)
    finally:
        gate.close()
        base_file.close(); interventions_file.close()
    print('[INFERENCIA] Terminada; CSV originales y modificados guardados',flush=True)
    baseline=prev.read_csv(OUT/'predicciones_baseline.csv',BASE_COLS)
    intervention=prev.read_csv(OUT/'predicciones_intervenidas.csv',INTERV_COLS)
    if len(baseline)!=len(data) or len(intervention)!=len(data)*len(SETTINGS):
        raise RuntimeError('Cantidad de predicciones incompleta')
    aggregates=aggregate_dataset(baseline,intervention)
    write_csv(OUT/'metricas_por_formato.csv',aggregates,AGG_COLS)
    intervals=group_bootstrap(intervention,{(r['dataset'],r['id']):r for r in baseline})
    CI_COLS=['dataset','cabeza','factor','unidad_bootstrap','grupos','repeticiones',
             'delta_EM_pp_p025','delta_EM_pp_p975','delta_CER_pp_p025','delta_CER_pp_p975']
    write_csv(OUT/'intervalos_bootstrap_placa.csv',intervals,CI_COLS)
    priority=[r for r in intervention if r['dataset']=='ELPD' and r['gt'] in GERMAN_PRIORITY and
              r['categoria_base']=='insercion_pura']
    write_csv(OUT/'cohorte_alemana_5_inserciones.csv',priority,INTERV_COLS)
    render_visuals(aggregates,intervention,{(r['dataset'],r['id']):r for r in baseline},data)
    german=make_report(aggregates,intervals,intervention,baseline,data)
    info={'experimento':'Evaluacion completa exploratoria de dos cabezas previamente seleccionadas',
          'modelo':'PARSeq oficial preentrenado; AR + 1 refinamiento; decoder ultimo bloque MHA2',
          'imagen_sin_modificar':True,'parametros_entrenados_sin_modificar':True,
          'cabezas_seleccionadas':list(HEADS),'factores':list(FACTORS),
          'imagenes':EXPECTED,'tracks_val_lrlpr':2000,
          'baseline_EM':{'ELPD':517,'LRLPR-26':6220},
          'resultados_intervenidos':len(intervention),
          'csv_hashes':{'ELPD':hashes(ELPD_CSV),'LRLPR-26':hashes(LRLPR_CSV)},
          'cinco_casos_alemanes_confirmados_en_dataset':len(german),
          'advertencias':['Las cabezas 4 y 11 se eligieron usando observaciones previas de estos datasets.',
                          'Este experimento no es un test independiente ni demuestra generalizacion de una compuerta entrenable.',
                          'LRLPR-26 contiene anotaciones no verificadas caso por caso.',
                          'Los intervalos se calculan agrupando por GT para evitar tratar vistas correlacionadas como independientes.']}
    (OUT/'resumen.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'LEEME.txt').write_text(
        'PARSeq · evaluacion global de MHA2 H4/H11\n\n'
        'Ver informe_breve.md y metricas_por_formato.csv, filas formato=TODOS.\n'
        'Intervalos bootstrap agrupados por GT; son descriptivos.\n'
        'No modifica imagenes, pesos ni GT. Sin argumentos.\n'
        'Se han utilizado las mismas fuentes para seleccionar las cabezas: resultados exploratorios, no confirmatorios independientes.\n',
        encoding='utf-8')
    with zipfile.ZipFile(OUT_ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,arcname=p.relative_to(OUT.parent))
    print('[RESULTADO] EVALUACION GLOBAL COMPLETADA',flush=True)
    for row in aggregates:
        if row['formato']=='TODOS':
            print(f'[GLOBAL] {row["dataset"]} H{row["cabeza"]} factor={row["factor"]}: EM {row["EM_base_pct"]}% -> {row["EM_interv_pct"]}%, CER {row["CER_base_pct"]}% -> {row["CER_interv_pct"]}%, inserciones corregidas={row["inserciones_puras_corregidas_EM"]}, aciertos perdidos={row["aciertos_perdidos"]}',flush=True)
    print('[SALIDA]',OUT,flush=True)
    print('[ZIP]',OUT_ZIP,flush=True)


if __name__=='__main__':
    main()
