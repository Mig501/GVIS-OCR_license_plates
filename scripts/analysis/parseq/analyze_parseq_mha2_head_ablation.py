#!/usr/bin/env python3
"""GVIS / PARSeq — Ablación automática de cabezas de atención cruzada MHA2.

Ubicación en el proyecto:
    scripts/analysis/parseq/analyze_parseq_mha2_head_ablation.py

Ejecución SIN argumentos, con la task 'GVIS: Ejecutar en GPU'.

Objetivo: medir qué ocurre al reducir (gamma=0.5) o anular (gamma=0.0)
UNA cabeza de la atención cruzada MHA2 de la última capa del decoder,
para TODAS las posiciones, tanto en generación AR como en refinamiento.

No se modifican imágenes, regiones, parches, etiquetas o pesos entrenados.
La máscara no se aplica a la imagen ni a las posiciones espaciales: el factor
multiplica exclusivamente la salida de una cabeza, antes de out_proj.
Los resultados describen esta muestra estratificada, no una mejora final.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
ELPD_CSV = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
ELPD_IMAGES = DATASETS / 'processed/ELPD_LPO'
LRLPR_CSV = PROJECT / 'results/baselines/LRLPR-26/parseq_pretrained_val10k/predictions.csv'
LRLPR_IMAGES = DATASETS / 'raw/LRLPR-26/selected_hr/train'
MODEL_CACHE = DATASETS / 'models/torch_hub'
OUT = PROJECT / 'results/analysis/PARSeq/ablacion_cabezas_mha2'
OUT_ZIP = OUT.parent / 'PARSeq_Ablacion_Cabezas_MHA2.zip'
SEED = 42
EXPECTED_ELPD, EXPECTED_LRLPR = 733, 10000
# Cohorte enriquecida en inserciones, seleccionada ANTES de las intervenciones.
ELPD_LIMITS = {'insercion_pura': 127, 'correcta': 100, 'otro_error': 40}
LRLPR_LIMITS = {'insercion_pura': 55, 'correcta': 90, 'otro_error': 35}
FACTORS = (0.5, 0.0)
VISUAL_PER_GROUP = 8


def normalize(text):
    return re.sub(r'[^A-Z0-9]', '', str(text).upper())


def read_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(f'No existe el CSV: {path}')
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = sorted(set(required) - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f'Columnas ausentes en {path}: {missing}')
        return list(reader)


def write_csv(path, data, columns):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(data)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def is_subseq(small, large):
    it = iter(large)
    return all(any(c == x for x in it) for c in small)


def classify(gt, pred):
    if gt == pred:
        return 'correcta'
    if len(pred) > len(gt) and is_subseq(gt, pred):
        return 'insercion_pura'
    return 'otro_error'


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j-1] + (ca != cb)))
        prev = curr
    return prev[-1]


def safe_img(root, rel):
    rel = Path(rel)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'Ruta insegura: {rel}')
    root = root.resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f'No encontrada: {path}')
    return path


def sample_elpd():
    rows = read_csv(ELPD_CSV, ['image_path', 'ground_truth', 'prediction_normalized', 'exact_match'])
    if len(rows) != EXPECTED_ELPD:
        raise RuntimeError(f'ELPD: se esperaban {EXPECTED_ELPD}, hay {len(rows)}')
    if len({r['image_path'] for r in rows}) != len(rows):
        raise RuntimeError('Rutas repetidas en ELPD')
    groups = defaultdict(list)
    for r in rows:
        rel = Path(r['image_path'])
        if len(rel.parts) != 2 or rel.parts[0] != 'images':
            raise ValueError(f'Ruta ELPD incorrecta: {rel}')
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if not gt or normalize(gt) != gt or normalize(pred) != pred:
            raise ValueError(f'GT/pred inválidos ELPD: {rel}')
        stored = r['exact_match'].strip().lower() in ('true','yes','1')
        if stored != (gt == pred):
            raise RuntimeError(f'ELPD EM inconsistente: {rel}')
        cat = classify(gt, pred)
        groups[cat].append({'dataset':'ELPD', 'id':rel.as_posix(),
                            'path':safe_img(ELPD_IMAGES, rel), 'gt':gt,
                            'pred_ref':pred, 'categoria':cat, 'track':'',
                            'formato':'europeo_mixto'})
    if len(groups['correcta']) != 517 or len(groups['insercion_pura']) != 127:
        raise RuntimeError(f'ELPD: recuentos de referencia inesperados: {dict((k,len(v)) for k,v in groups.items())}')
    rng = random.Random(SEED)
    chosen = []
    for category, n in ELPD_LIMITS.items():
        ordered = sorted(groups[category], key=lambda x:x['id'])
        rng.shuffle(ordered)
        chosen.extend(ordered[:n])
        print(f'[ELPD] {category}: {min(n,len(ordered))}', flush=True)
    return chosen


def sample_lrlpr():
    rows = read_csv(LRLPR_CSV, ['source_path', 'track_id', 'scenario', 'plate_layout',
                                'ground_truth','prediction_normalized'])
    if len(rows) != EXPECTED_LRLPR:
        raise RuntimeError(f'LRLPR: se esperaban {EXPECTED_LRLPR}, hay {len(rows)}')
    if len({r['source_path'] for r in rows}) != len(rows):
        raise RuntimeError('Rutas repetidas en LRLPR')
    groups = defaultdict(list)
    for r in rows:
        src = Path(r['source_path'])
        if len(src.parts) < 5 or src.parts[0] != 'train':
            raise ValueError(f'source_path LRLPR incorrecta: {src}')
        if r['track_id'] != '/'.join(src.parts[1:-1]):
            raise RuntimeError(f'Track incompatible con ruta: {src}')
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if len(gt) != 7 or normalize(gt) != gt or normalize(pred) != pred:
            raise ValueError(f'GT/pred inválidos LRLPR: {src}')
        cat = classify(gt, pred)
        groups[cat].append({'dataset':'LRLPR-26','id':src.as_posix(),
                            'path':safe_img(LRLPR_IMAGES, src.relative_to('train')),
                            'gt':gt, 'pred_ref':pred,'categoria':cat,
                            'track':r['track_id'],
                            'formato':f'{r["scenario"]}/{r["plate_layout"]}'})
    rng = random.Random(SEED)
    chosen, used_tracks, used_gt = [], set(), set()
    for cat, n in LRLPR_LIMITS.items():
        ordered = sorted(groups[cat], key=lambda r:r['id'])
        rng.shuffle(ordered)
        count = 0
        for r in ordered:
            if r['track'] in used_tracks or r['gt'] in used_gt:
                continue
            chosen.append(r)
            used_tracks.add(r['track'])
            used_gt.add(r['gt'])
            count += 1
            if count == n:
                break
        print(f'[LRLPR-26] {cat}: {count}/{n}', flush=True)
    return chosen


class HeadGate:
    """Interviene la SALIDA de una cabeza antes de out_proj (no la matriz espacial).

    La MHA oficial se ejecuta primero, y un forward hook sustituye su salida
    al reconstruir Q,K,V + atención. La exactitud de la reconstrucción sin
    intervención se comprueba frente a PyTorch en las primeras llamadas.
    """
    def __init__(self, module):
        import torch
        if not isinstance(module, torch.nn.MultiheadAttention):
            raise TypeError('Se esperaba nn.MultiheadAttention en cross_attn')
        if (not module.batch_first or module.training or module.in_proj_weight is None
            or not module._qkv_same_embed_dim or module.bias_k is not None
            or module.bias_v is not None or module.add_zero_attn):
            raise RuntimeError('Configuración MHA2 no compatible; no aplicar ablation')
        self.module = module
        self.head = None
        self.factor = 1.0
        self.checked = 0
        self.handle = module.register_forward_hook(self._hook)

    def set(self, head=None, factor=1.0):
        if head is not None and not 0 <= head < self.module.num_heads:
            raise ValueError('Índice de cabeza fuera de rango')
        if factor not in (0.0, 0.5, 1.0):
            raise ValueError('Factor de atenuación no autorizado')
        self.head = head
        self.factor = factor

    def _hook(self, module, args, output):
        import torch
        import torch.nn.functional as F
        if self.head is None and self.checked >= 4:
            return None
        if len(args) != 3 or not isinstance(output, tuple) or len(output) != 2:
            raise RuntimeError('Firma cross_attn inesperada; no intervenir')
        query, key, value = args
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise RuntimeError('Dimensiones QKV inesperadas')
        if query.size(0) != 1 or key.size(0) != 1 or value.size(0) != 1:
            raise RuntimeError('La ablación requiere batch=1')
        d = module.embed_dim
        h = module.num_heads
        if d % h:
            raise RuntimeError('Dimensión no divisible por cabezas')
        w, bias = module.in_proj_weight, module.in_proj_bias
        q = F.linear(query, w[:d], bias[:d] if bias is not None else None)
        k = F.linear(key, w[d:2*d], bias[d:2*d] if bias is not None else None)
        v = F.linear(value, w[2*d:], bias[2*d:] if bias is not None else None)
        q = q.reshape(1, -1, h, d//h).transpose(1, 2)
        k = k.reshape(1, -1, h, d//h).transpose(1, 2)
        v = v.reshape(1, -1, h, d//h).transpose(1, 2)
        att = torch.matmul(q.float(), k.float().transpose(-1,-2)) / math.sqrt(d//h)
        att = att.softmax(-1).to(v.dtype)
        head_values = torch.matmul(att, v)
        merged = head_values.transpose(1,2).reshape(1,-1,d)
        reconstructed = F.linear(merged, module.out_proj.weight, module.out_proj.bias)
        if self.checked < 4:
            err = float((reconstructed.float()-output[0].float()).abs().max().item())
            if err > 2e-3:
                raise RuntimeError(f'Reconstrucción MHA2 ≠ original (error máximo {err:.6g})')
            if output[1] is not None:
                weight_err=float((att.mean(1)-output[1].float()).abs().max().item())
                if weight_err>1e-3:
                    raise RuntimeError(f'Pesos MHA2 no coinciden (error {weight_err:.6g})')
            self.checked += 1
        if self.head is None or self.factor == 1:
            return None
        # Los vectores de la cabeza se escalan ANTES de concatenar y proyectar.
        scales = torch.ones((1,h,1,1),device=head_values.device,dtype=head_values.dtype)
        scales[:,self.head,:,:] = self.factor
        changed = (head_values*scales).transpose(1,2).reshape(1,-1,d)
        gated = F.linear(changed, module.out_proj.weight, module.out_proj.bias)
        return (gated, output[1])

    def close(self):
        self.handle.remove()


def infer(model, tensor):
    import torch
    with torch.inference_mode():
        probs = model(tensor).softmax(-1)
        raw, _ = model.tokenizer.decode(probs)
    return str(raw[0]), normalize(raw[0])


def metrics(rows):
    n = len(rows)
    total_gt = sum(len(r['gt']) for r in rows)
    correct = sum(r['pred']==r['gt'] for r in rows)
    edits = sum(edit_distance(r['gt'],r['pred']) for r in rows)
    return {'n':n,'correctas':correct,
            'EM_pct':round(100*correct/n,4) if n else None,
            'CER_pct':round(100*edits/total_gt,4) if total_gt else None,
            'ediciones':edits,'caracteres_gt':total_gt}


def aggregate(predictions, reference, nheads):
    grouped = defaultdict(list)
    baseline = {(r['dataset'],r['id']):r for r in reference}
    for r in predictions:
        grouped[(r['dataset'],r['formato'],r['cabeza'],r['factor'])].append(r)
        grouped[(r['dataset'],'TODOS',r['cabeza'],r['factor'])].append(r)
    aggregates = []
    for (ds,fmt,head,factor),rows in sorted(grouped.items()):
        base_rows=[]; new_rows=[]
        changes=Counter()
        for r in rows:
            origin=baseline[(ds,r['id'])]
            base_rows.append({'gt':r['gt'],'pred':origin['pred']})
            new_rows.append({'gt':r['gt'],'pred':r['pred']})
            if r['pred'] != origin['pred']:
                changes['text_changed']+=1
            before=edit_distance(r['gt'],origin['pred'])
            after=edit_distance(r['gt'],r['pred'])
            if after<before:changes['better']+=1
            elif after>before:changes['worse']+=1
            if origin['pred']==r['gt'] and r['pred']!=r['gt']:
                changes['correct_lost']+=1
            if origin['pred']!=r['gt'] and r['pred']==r['gt']:
                changes['error_corrected']+=1
                if classify(r['gt'],origin['pred'])=='insercion_pura':
                    changes['pure_insertion_corrected']+=1
            if classify(r['gt'],r['pred'])=='insercion_pura' and classify(r['gt'],origin['pred'])!='insercion_pura':
                changes['new_pure_insertion']+=1
        bm=metrics(base_rows);mm=metrics(new_rows)
        aggregates.append({'dataset':ds,'formato':fmt,'cabeza':head,'factor':factor,
                           'imagenes':len(rows),'EM_base':bm['EM_pct'],'EM_interv':mm['EM_pct'],
                           'delta_EM_pp':round(mm['EM_pct']-bm['EM_pct'],4),
                           'CER_base':bm['CER_pct'],'CER_interv':mm['CER_pct'],
                           'delta_CER_pp':round(mm['CER_pct']-bm['CER_pct'],4),
                           'inserciones_puras_corregidas':changes['pure_insertion_corrected'],
                           'errores_corregidos_EM':changes['error_corrected'],
                           'controles_empeorados':changes['correct_lost'],
                           'inserciones_puras_nuevas':changes['new_pure_insertion'],
                           'imagenes_mejor_edicion':changes['better'],
                           'imagenes_peor_edicion':changes['worse'],
                           'predicciones_modificadas':changes['text_changed']})
    return aggregates


def plots_and_sheets(out, agg, interventions, baseline, sampled):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    viz=out/'visuales';viz.mkdir()
    for factor in FACTORS:
        fig, ax=plt.subplots(figsize=(11,5))
        for ds in ('ELPD','LRLPR-26'):
            rows=sorted((r for r in agg if r['dataset']==ds and r['formato']=='TODOS'
                         and r['factor']==factor),key=lambda r:r['cabeza'])
            if rows:
                ax.plot([int(r['cabeza']) for r in rows],
                        [float(r['delta_EM_pp']) for r in rows],marker='o',label=ds)
        ax.axhline(0,color='gray',linestyle='--',linewidth=1)
        ax.set_title(f'Ablación de cabezas MHA2 · factor {factor} · muestra enriquecida')
        ax.set_xlabel('Cabeza de MHA2 de última capa')
        ax.set_ylabel('Cambio de Exact Match (puntos porcentuales)')
        ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(viz/f'delta_em_factor_{str(factor).replace(".","_")}.png',dpi=180)
        plt.close(fig)
    # Gráfico de beneficios/costes de desactivar la cabeza, por dataset.
    for ds in ('ELPD','LRLPR-26'):
        rows=sorted((r for r in agg if r['dataset']==ds and r['formato']=='TODOS'
                     and r['factor']==0.0),key=lambda r:r['cabeza'])
        if not rows: continue
        x=np.arange(len(rows));w=.37
        fig,ax=plt.subplots(figsize=(11,5))
        ax.bar(x-w/2,[r['inserciones_puras_corregidas'] for r in rows],w,label='Inserciones corregidas')
        ax.bar(x+w/2,[r['controles_empeorados'] for r in rows],w,label='Controles empeorados')
        ax.set_xticks(x,[f'H{int(r["cabeza"])}' for r in rows]);ax.set_ylabel('Matrículas')
        ax.set_title(f'{ds} · desactivación de una cabeza MHA2')
        ax.legend();fig.tight_layout()
        fig.savefig(viz/f'balance_cabezas_{ds.lower().replace("-","_")}.png',dpi=180)
        plt.close(fig)
    # Selección automática por mayor reducción real de distancia de edición.
    by_id={(r['dataset'],r['id']):r for r in sampled}
    for ds in ('ELPD','LRLPR-26'):
        relevant=[r for r in interventions if r['dataset']==ds and r['factor']==0.0 and r['efecto'] in ('mejora','empeora')]
        for effect in ('mejora','empeora'):
            recs=[r for r in relevant if r['efecto']==effect]
            # Mostrar una misma imagen a lo sumo una vez; preferir cambios netos mayores.
            recs.sort(key=lambda r:(-abs(int(r['delta_ediciones'])),int(r['cabeza']),r['id']))
            unique=[];seen=set()
            for r in recs:
                if r['id'] in seen:continue
                unique.append(r);seen.add(r['id'])
                if len(unique)>=VISUAL_PER_GROUP:break
            canvas=Image.new('RGB',(960,max(130,len(unique)*155+48)),'white')
            dr=ImageDraw.Draw(canvas)
            try:
                font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
                small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
            except OSError:
                font=ImageFont.load_default(); small=font
            dr.text((18,10),f'{ds} / {effect}: ablación MHA2, factor=0',fill='black',font=font)
            if not unique:dr.text((18,60),'Sin casos de esta categoría en la muestra.',fill='black',font=small)
            for i,r in enumerate(unique):
                item=by_id[(ds,r['id'])]
                with Image.open(item['path']) as im:
                    im=im.convert('RGB')
                    im.thumbnail((400,100))
                    x=18;y=48+155*i
                    canvas.paste(im,(x,y+8))
                dr.text((445,y+4),f'CABEZA {r["cabeza"]} | GT: {r["gt"]}',fill='black',font=small)
                dr.text((445,y+30),f'PARSeq: {r["pred_base"]}',fill='black',font=small)
                dr.text((445,y+56),f'Ablación: {r["pred"]}',fill=(0,120,75) if effect=='mejora' else (170,35,40),font=small)
                dr.text((445,y+82),f'Ediciones: {r["ediciones_base"]} -> {r["ediciones_interv"]}',fill='black',font=small)
            canvas.save(viz/f'ejemplos_{effect}_{ds.lower().replace("-","_")}.png')


def test_head_gate_cpu():
    """Prueba matemática mínima: gamma 1 preserva MHA2 y gamma 0 interviene."""
    import torch
    torch.manual_seed(9)
    m = torch.nn.MultiheadAttention(48,6,batch_first=True,dropout=0.1).eval()
    q = torch.randn(1,3,48)
    kv = torch.randn(1,8,48)
    with torch.inference_mode():
        expected = m(q,kv,kv)[0]
        gate=HeadGate(m)
        try:
            gate.set(None,1)
            unchanged=m(q,kv,kv)[0]
            if not torch.allclose(unchanged,expected,rtol=0,atol=1e-6):
                raise RuntimeError('Preflight: base alterada al instalar hook')
            gate.set(0,0.5)
            atten=m(q,kv,kv)[0]
            gate.set(0,0)
            disabled=m(q,kv,kv)[0]
            if torch.allclose(atten,expected,rtol=0,atol=1e-7):
                raise RuntimeError('Preflight: la atenuación no surte efecto')
            if torch.allclose(disabled,expected,rtol=0,atol=1e-7):
                raise RuntimeError('Preflight: la desactivación no surte efecto')
            if not (torch.linalg.vector_norm(disabled-expected) > torch.linalg.vector_norm(atten-expected)):
                raise RuntimeError('Preflight: gamma no escala linealmente la contribución')
        finally:
            gate.close()
    return True


def main():
    import torch
    from PIL import Image
    from torchvision import transforms as T

    print('=== PARSEQ · ABLACIÓN AUTOMÁTICA DE CABEZAS MHA2 ===',flush=True)
    if OUT.exists() or OUT_ZIP.exists():
        raise FileExistsError(f'No sobrescribir experimento existente: {OUT} / {OUT_ZIP}')
    test_head_gate_cpu()
    print('[PREFLIGHT] Proyección por cabezas y escalado verificados en CPU',flush=True)
    sampled=sample_elpd()+sample_lrlpr()
    print('[MUESTRA]',len(sampled),'imagenes; selección fija por CSV; no población completa',flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible. Ejecutar mediante GVIS: Ejecutar en GPU.')
    torch.manual_seed(SEED);torch.set_num_threads(2)
    os.environ.setdefault('TORCH_HOME',str(MODEL_CACHE))
    model=torch.hub.load('baudm/parseq:main','parseq',pretrained=True,trust_repo=True).eval().cuda()
    core=model.model
    if not bool(core.decode_ar) or int(core.refine_iters)!=1:
        raise RuntimeError('Se requiere PARSeq AR=True con 1 refinamiento')
    if tuple(int(x) for x in model.hparams.img_size)!=(32,128):
        raise RuntimeError('Preprocesado incompatible con checkpoint: img_size != (32,128)')
    mha=core.decoder.layers[-1].cross_attn
    gate=HeadGate(mha)
    nheads=mha.num_heads
    print(f'[MODELO] {nheads} cabezas MHA2; última capa de decoder',flush=True)
    transform=T.Compose([T.Resize((32,128),T.InterpolationMode.BICUBIC),T.ToTensor(),T.Normalize(0.5,0.5)])
    original=[];records=[]
    begin=time.monotonic()
    try:
        for idx,r in enumerate(sampled,1):
            with Image.open(r['path']) as im:
                x=transform(im.convert('RGB')).unsqueeze(0).cuda()
            gate.set(None,1)
            raw_base,pred_base=infer(model,x)
            if pred_base!=r['pred_ref']:
                raise RuntimeError(f'PARSeq baseline no reproducida: {r["id"]}: {pred_base} != {r["pred_ref"]}')
            original.append({'dataset':r['dataset'],'id':r['id'],'track':r['track'],'formato':r['formato'],
                             'categoria_base':classify(r['gt'],pred_base),'gt':r['gt'],
                             'raw':raw_base,'pred':pred_base,'EM':int(pred_base==r['gt']),
                             'ediciones':edit_distance(r['gt'],pred_base)})
            for factor in FACTORS:
                for head in range(nheads):
                    gate.set(head,factor)
                    raw,pred=infer(model,x)
                    before=edit_distance(r['gt'],pred_base)
                    after=edit_distance(r['gt'],pred)
                    records.append({'dataset':r['dataset'],'id':r['id'],'track':r['track'],
                                    'formato':r['formato'],'gt':r['gt'],
                                    'categoria_base':classify(r['gt'],pred_base),
                                    'cabeza':head,'factor':factor,'pred_base':pred_base,
                                    'pred':pred,'raw_interv':raw,
                                    'categoria_interv':classify(r['gt'],pred),
                                    'ediciones_base':before,'ediciones_interv':after,
                                    'delta_ediciones':after-before,
                                    'EM_base':int(pred_base==r['gt']),'EM_interv':int(pred==r['gt']),
                                    'efecto':'mejora' if after<before else 'empeora' if after>before else 'igual',
                                    'salida_cambia':int(pred!=pred_base)})
            if idx%20==0 or idx==len(sampled):
                print(f'[PROGRESO] {idx}/{len(sampled)} · {time.monotonic()-begin:.0f} s',flush=True)
    finally:
        gate.close()
    expected=len(sampled)*(2*nheads)
    if len(records)!=expected or len(original)!=len(sampled):
        raise RuntimeError(f'Número de resultados incoherente: {len(records)}, esperado {expected}')
    summary_rows=aggregate(records,original,nheads)
    OUT.mkdir(parents=True,exist_ok=False)
    csv_cols=['dataset','id','track','formato','gt','categoria_base','cabeza','factor',
              'pred_base','pred','raw_interv','categoria_interv','ediciones_base','ediciones_interv',
              'delta_ediciones','EM_base','EM_interv','efecto','salida_cambia']
    agg_cols=['dataset','formato','cabeza','factor','imagenes','EM_base','EM_interv','delta_EM_pp',
              'CER_base','CER_interv','delta_CER_pp','inserciones_puras_corregidas',
              'errores_corregidos_EM','controles_empeorados','inserciones_puras_nuevas',
              'imagenes_mejor_edicion','imagenes_peor_edicion','predicciones_modificadas']
    write_csv(OUT/'predicciones_intervenidas.csv',records,csv_cols)
    write_csv(OUT/'metricas_por_cabeza.csv',summary_rows,agg_cols)
    write_csv(OUT/'predicciones_originales.csv',original,
              ['dataset','id','track','formato','categoria_base','gt','raw','pred','EM','ediciones'])
    write_csv(OUT/'seleccion_muestras.csv',
              [{k:str(v) for k,v in r.items() if k!='path'} for r in sampled],
              ['dataset','id','gt','pred_ref','categoria','track','formato'])
    plots_and_sheets(OUT,summary_rows,records,original,sampled)
    brief={
        'experimento':'Ablación uniforme de la contribución de UNA cabeza de MHA2 final',
        'tipo':'Diagnóstico causal perturbativo; no modificación entrenable ni solución final',
        'modelo':'PARSeq oficial preentrenado; AR + un refinamiento',
        'intervencion':'Se escala output de cada cabeza ANTES de out_proj, en todas las posiciones de AR y REF',
        'factores':list(FACTORS),'cabezas':nheads,
        'imagenes':dict(Counter(r['dataset'] for r in sampled)),
        'categorias_por_dataset':{ds:dict(Counter(r['categoria'] for r in sampled if r['dataset']==ds)) for ds in ('ELPD','LRLPR-26')},
        'resultados_totales':len(records),
        'csv_sha256':{'ELPD':sha256(ELPD_CSV),'LRLPR-26':sha256(LRLPR_CSV)},
        'comprobacion':'Se reproduce exactamente la predicción base individual, fallo explícito si no coincide',
        'advertencias':[
            'Muestra deliberadamente enriquecida en errores: no refleja EM ni CER de toda la población.',
            'Ablación en el último bloque MHA2; no se seleccionan parches, ROI ni posiciones manuales.',
            'Los efectos son funcionales de una perturbación fuera de distribución, no causalidad exclusiva de una cabeza.',
            'Comparar ELPD y LRLPR sin escoger cabezas según los dos a la vez; LRLPR tiene etiquetas sin auditoría visual individual.',
            'Aunque el factor 0.5 puede ser menos agresivo que 0, no se ajusta usando GT en inferencia.',
            'No sustituye una evaluación independiente ni un método entrenable.'
        ]
    }
    (OUT/'resumen.json').write_text(json.dumps(brief,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (OUT/'LEEME.txt').write_text(
        'Ablación automática MHA2 — PARSeq\n\n'
        'No se manipulan imágenes ni pesos; se reduce una cabeza de atención cruzada\n'
        'uniformemente en AR y REF. No son resultados de fine-tuning.\n'
        'Consultar metricas_por_cabeza.csv (filas formato=TODOS) para comparar efectos.\n'
        'Leer también visuales/ejemplos_mejora_*.png y ejemplos_empeora_*.png.\n'
        'La muestra es estratificada y deliberadamente enriquecida en inserciones.\n',encoding='utf-8')
    with zipfile.ZipFile(OUT_ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,arcname=p.relative_to(OUT.parent))
    print('[RESULTADO] ABLACIÓN TERMINADA; MODELO Y DATOS ORIGINALES INTACTOS',flush=True)
    print('[SALIDA]',OUT,flush=True)
    print('[ZIP]',OUT_ZIP,flush=True)
    print('[RECUENTOS]',dict(Counter(r['dataset'] for r in sampled)),flush=True)


if __name__=='__main__':
    main()
