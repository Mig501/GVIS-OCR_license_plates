#!/usr/bin/env python3
"""PARSeq: diagnóstico automático de patrones de atención cruzada MHA2.

Ruta en el proyecto: scripts/analysis/parseq/analyze_parseq_mha2_attention_patterns.py
Task: GVIS: Ejecutar en GPU (1 GPU, 4 CPU, 16 GB RAM, 01:00:00).
SIN argumentos de línea de comandos.

Analiza ELPD V17 verificado (733 imágenes) y una muestra estratificada de
LRLPR-26 HR val, sin compartir tracks entre los grupos de la muestra externa.
Compara la atención MHA2 de la ÚLTIMA capa del decoder, por cabeza, entre:
  - token insertado con alineación ÚNICA frente a sus vecinos en la misma imagen;
  - caracteres de matrículas correctas;
  - otras categorías de error, de modo descriptivo.

No cambia imágenes, máscaras, pesos, inferencia ni Ground Truth. Las categorías
se asignan DESPUÉS de inferir y no intervienen en el modelo.
La atención no es causalidad; el experimento es exploratorio, no test final.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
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
OUT = PROJECT / 'results/analysis/PARSeq/diagnostico_atencion_mha2'
OUT_ZIP = OUT.parent / 'PARSeq_Diagnostico_Atencion_MHA2.zip'
EXPECTED_ELPD, EXPECTED_LRLPR = 733, 10000
SEED = 42
# Es una muestra deliberadamente enriquecida en errores, NO refleja prevalencias.
LRLPR_LIMITS = {
    'insercion_pura_unica': 140,
    'correcta': 160,
    'insercion_ambigua_o_multiple': 45,
    'omision_pura': 30,
    'otro_error': 50,
}
ELPD_GERMAN_PRIORITY = {'DANKE82', 'WANNE685', 'DUS170', 'GAJ169', 'SUFF170'}


def normalize(text):
    return re.sub(r'[^A-Z0-9]', '', str(text).upper())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda: f.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def csv_load(path, required):
    if not path.is_file():
        raise FileNotFoundError(f'No existe el CSV: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        miss = set(required) - set(reader.fieldnames or [])
        if miss:
            raise ValueError(f'Columnas ausentes en {path}: {sorted(miss)}')
        return list(reader)


def csv_write(path, records, cols):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def subseq(a, b):
    it = iter(b)
    return all(any(x == c for c in it) for x in a)


def deletion_positions(gt, pred):
    """Posiciones únicas que al borrar un carácter dejan exactamente el GT."""
    if len(pred) != len(gt) + 1:
        return []
    return [i for i in range(len(pred)) if pred[:i] + pred[i+1:] == gt]


def group(gt, pred):
    if gt == pred:
        return 'correcta', None
    if len(pred) > len(gt) and subseq(gt, pred):
        positions = deletion_positions(gt, pred)
        if len(positions) == 1:
            return 'insercion_pura_unica', positions[0]
        return 'insercion_ambigua_o_multiple', None
    if len(pred) < len(gt) and subseq(pred, gt):
        return 'omision_pura', None
    return 'otro_error', None


def select_data():
    elpd = csv_load(ELPD_CSV, ['image_path', 'ground_truth', 'prediction_normalized', 'exact_match'])
    lr = csv_load(LRLPR_CSV, ['image_path', 'source_path', 'track_id', 'scenario',
                              'plate_layout', 'ground_truth', 'prediction_normalized'])
    if len(elpd) != EXPECTED_ELPD or len(lr) != EXPECTED_LRLPR:
        raise RuntimeError(f'Tamaños inesperados: ELPD={len(elpd)}, LRLPR={len(lr)}')
    if len({r['image_path'] for r in elpd}) != len(elpd):
        raise RuntimeError('ELPD contiene rutas repetidas')
    if len({r['image_path'] for r in lr}) != len(lr):
        raise RuntimeError('LRLPR contiene rutas repetidas')

    elpd_result = []
    for r in elpd:
        rel = Path(r['image_path'])
        if rel.is_absolute() or len(rel.parts) != 2 or rel.parts[0] != 'images' or '..' in rel.parts:
            raise ValueError(f'Ruta ELPD insegura: {rel}')
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if not gt or normalize(gt) != gt or normalize(pred) != pred:
            raise ValueError(f'GT/pred inválidos ELPD: {rel}')
        if (r['exact_match'].lower() in ('true','yes','1')) != (gt == pred):
            raise ValueError(f'EM ELPD no coincide con GT: {rel}')
        typ, ins = group(gt, pred)
        path = (ELPD_IMAGES / rel).resolve()
        if not path.is_relative_to(ELPD_IMAGES.resolve()) or not path.is_file():
            raise FileNotFoundError(f'Falta imagen ELPD: {path}')
        elpd_result.append({'dataset':'ELPD', 'id':rel.as_posix(), 'path':path, 'gt':gt,
                            'pred_ref':pred, 'grupo_ref':typ, 'insercion_ref':ins,
                            'track':'', 'formato':'europeo_mixto'})
    if len(elpd_result) == 733 and sum(r['pred_ref'] == r['gt'] for r in elpd_result) != 517:
        raise RuntimeError('La referencia ELPD no reproduce 517 correctas')

    candidates = defaultdict(list)
    for r in lr:
        src = Path(r['source_path'])
        if src.is_absolute() or '..' in src.parts or len(src.parts) < 5 or src.parts[0] != 'train':
            raise ValueError(f'Ruta LRLPR insegura: {src}')
        if r['track_id'] != '/'.join(src.parts[1:-1]):
            raise ValueError(f'Track incompatible con ruta LRLPR: {src}')
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if not gt or len(gt) != 7 or normalize(gt) != gt or normalize(pred) != pred:
            raise ValueError(f'GT/pred inválidos LRLPR: {src}')
        typ, ins = group(gt, pred)
        path = (LRLPR_IMAGES / src.relative_to('train')).resolve()
        if not path.is_relative_to(LRLPR_IMAGES.resolve()) or not path.is_file():
            raise FileNotFoundError(f'Falta imagen LRLPR: {path}')
        candidates[typ].append({'dataset':'LRLPR-26', 'id':r['source_path'],
                                'path':path, 'gt':gt, 'pred_ref':pred,
                                'grupo_ref':typ, 'insercion_ref':ins,
                                'track':r['track_id'],
                                'formato':f'{r["scenario"]}/{r["plate_layout"]}'})
    rng = random.Random(SEED)
    lr_result, seen_tracks = [], set()
    for cat in LRLPR_LIMITS:
        choices = sorted(candidates[cat], key=lambda r:r['id'])
        rng.shuffle(choices)
        added = 0
        for r in choices:
            if r['track'] in seen_tracks:
                continue
            seen_tracks.add(r['track'])
            lr_result.append(r)
            added += 1
            if added >= LRLPR_LIMITS[cat]:
                break
        print(f'[SELECCION] LRLPR {cat}: {added}/{LRLPR_LIMITS[cat]}', flush=True)
    return elpd_result, lr_result, {'ELPD':sha256(ELPD_CSV), 'LRLPR-26':sha256(LRLPR_CSV)}


class MHA2Recorder:
    """Captura atención *por cabeza* de la MHA2 final sin cambiar su forward.

    PyTorch MHA devuelve atención media por defecto; reconstruimos las cabezas
    desde Q y K antes del forward y verificamos que su media concuerda.
    En la última capa decoder, sólo se calcula el stream de consulta (query).
    """
    def __init__(self, layer):
        self.layer = layer
        self.ar = []
        self.ref = None
        self._w = None
        self._count = 0
        self.handle_pre = layer.register_forward_pre_hook(self._pre)
        self.handle_post = layer.register_forward_hook(self._post)

    def clear(self):
        self.ar = []
        self.ref = None
        self._w = None
        self._count = 0

    def _pre(self, module, args):
        import torch
        import torch.nn.functional as F
        if len(args) < 3:
            raise RuntimeError('Firma cross_attn diferente a la esperada')
        q, k, v = args[:3]
        if q.ndim != 3 or k.ndim != 3 or q.shape[0] != 1 or k.shape[0] != 1:
            raise RuntimeError(f'Esperado batch=1 y MHA batch_first: {q.shape}, {k.shape}')
        d = q.shape[-1]
        h = module.num_heads
        if d % h or module.in_proj_weight is None:
            raise RuntimeError('MHA2 no usa proyecciones QKV combinadas compatibles')
        w, bias = module.in_proj_weight, module.in_proj_bias
        qbias = bias[:d] if bias is not None else None
        kbias = bias[d:2*d] if bias is not None else None
        Q = F.linear(q, w[:d], qbias).view(1, q.shape[1], h, d//h).transpose(1, 2)
        K = F.linear(k, w[d:2*d], kbias).view(1, k.shape[1], h, d//h).transpose(1, 2)
        weights = torch.matmul(Q.float(), K.float().transpose(-2, -1)) / math.sqrt(d//h)
        self._w = weights.softmax(-1).detach()

    def _post(self, module, args, output):
        import torch
        self._count += 1
        if self._w is None or not isinstance(output, (tuple,list)):
            raise RuntimeError('No se pudo recuperar el resultado de MHA2')
        ref = output[1]
        if ref is None:
            raise RuntimeError('MHA2 no devolvió pesos medios para validar la reconstrucción')
        # En eval el dropout de MHA es cero, salvo cambio no esperado.
        difference = (self._w.mean(dim=1) - ref.float()).abs().max().item()
        if difference > 5e-4:
            raise RuntimeError(f'Reconstrucción por cabeza no coincide con PyTorch: {difference:.5g}')
        weights = self._w[0].cpu().numpy()  # [H, T, S]
        if weights.shape[1] == 1:
            self.ar.append(weights[:,0,:])  # un paso de AR por llamada
        else:
            if self.ref is not None:
                raise RuntimeError('Se recibió más de una pasada REF, revise refine_iters')
            self.ref = weights
        self._w = None

    def get(self):
        import numpy as np
        if not self.ar or self.ref is None:
            raise RuntimeError('No se capturaron ambas etapas AR y REF')
        ar = np.stack(self.ar, axis=0)  # [T,H,S]
        ref = self.ref.transpose(1,0,2)  # [T,H,S]
        return {'AR':ar, 'REF':ref}

    def close(self):
        self.handle_pre.remove()
        self.handle_post.remove()


def patch_grid(model, n_tokens):
    core = model.model
    g = getattr(core.encoder.patch_embed, 'grid_size', None)
    if g is None:
        patch = tuple(int(v) for v in model.hparams.patch_size)
        im = tuple(int(v) for v in model.hparams.img_size)
        g = (im[0]//patch[0], im[1]//patch[1])
    shape = tuple(int(x) for x in g)
    if math.prod(shape) != n_tokens:
        raise RuntimeError(f'Grid del encoder {shape} incompatible con {n_tokens} tokens')
    return shape


def token_metrics(attn, grid):
    """attn: [heads, patches], sum=1 por cabeza."""
    import numpy as np
    h, p = attn.shape
    if p != math.prod(grid):
        raise RuntimeError('Attention tokens != grid')
    a = np.clip(attn.astype('float64'), 1e-12, None)
    a = a / a.sum(axis=1, keepdims=True)
    rows, cols = grid
    xs = np.tile(np.arange(cols,dtype='float64') / max(1, cols-1), rows)
    ent = -(a * np.log(a)).sum(axis=1) / math.log(p)
    peak = a.max(axis=1)
    top5 = np.sort(a, axis=1)[:, -5:].sum(axis=1)
    centroid = (a * xs).sum(axis=1)
    spread = np.sqrt((a * (xs[None,:] - centroid[:,None])**2).sum(axis=1))
    means = {'entropia':float(ent.mean()), 'pico':float(peak.mean()),
             'top5':float(top5.mean()), 'centro_x':float(centroid.mean()),
             'dispersion_x':float(spread.mean())}
    heads = [{'cabeza':j, 'entropia':float(ent[j]), 'pico':float(peak[j]),
              'top5':float(top5[j]), 'centro_x':float(centroid[j]),
              'dispersion_x':float(spread[j])} for j in range(h)]
    return means, heads


def js_divergence(p, q):
    import numpy as np
    eps=1e-12
    p=np.clip(p,eps,None).astype('float64')
    q=np.clip(q,eps,None).astype('float64')
    p=p/p.sum(); q=q/q.sum(); m=(p+q)/2
    return float((np.sum(p*np.log(p/m))+np.sum(q*np.log(q/m)))/2)


def read_pred(model, logits):
    import torch
    with torch.inference_mode():
        texts, _ = model.tokenizer.decode(logits.softmax(-1))
    return str(texts[0])


def match_raw_positions(raw):
    return [i for i, c in enumerate(raw) if re.fullmatch('[A-Z0-9]', c.upper())]


def analyze_image(row, model, recorder, transform, device, grid):
    from PIL import Image
    import torch
    import numpy as np
    with Image.open(row['path']) as im:
        pil = im.convert('RGB')
        image = pil.resize((128,32), Image.Resampling.BICUBIC)
        tensor = transform(pil).unsqueeze(0).to(device)
    recorder.clear()
    with torch.inference_mode():
        original_refines = int(model.model.refine_iters)
        if original_refines != 1:
            raise RuntimeError('Se espera PARSeq refine_iters=1')
        logits_ref = model(tensor)
    captured = recorder.get()
    raw_ref = read_pred(model, logits_ref)
    pred_ref = normalize(raw_ref)
    if pred_ref != row['pred_ref']:
        raise RuntimeError(f'No coincide la predicción baseline: {row["id"]}: {pred_ref} != {row["pred_ref"]}')
    raw_to_norm_ref = match_raw_positions(raw_ref)
    if len(raw_to_norm_ref) != len(pred_ref):
        raise RuntimeError(f'Mapeo raw->norm incompleto: {row["id"]} {raw_ref}')
    # Recuperamos AR con una segunda inferencia, sin registrar atención, para
    # determinar a qué token corresponde cada query de AR. No alteramos el modelo.
    recorder.close()
    try:
        model.model.refine_iters = 0
        with torch.inference_mode():
            logits_ar = model(tensor)
        raw_ar = read_pred(model, logits_ar)
    finally:
        model.model.refine_iters = original_refines
        recorder.handle_pre = recorder.layer.register_forward_pre_hook(recorder._pre)
        recorder.handle_post = recorder.layer.register_forward_hook(recorder._post)
    pred_ar = normalize(raw_ar)
    raw_positions = {'AR':match_raw_positions(raw_ar), 'REF':raw_to_norm_ref}
    if len(raw_positions['AR']) != len(pred_ar):
        raise RuntimeError('Mapa raw AR incoherente')
    output = []
    heads_output = []
    paired = []
    vis = None
    for stage, pred in [('AR',pred_ar),('REF',pred_ref)]:
        typ, ins = group(row['gt'], pred)
        w = captured[stage]  # [raw_positions, nheads, npatches]
        pos_map = raw_positions[stage]
        if pos_map and max(pos_map) >= w.shape[0]:
            raise RuntimeError(f'Atención incompleta {stage} {row["id"]} {w.shape}, {raw_ar!r}')
        stats=[]
        for i, step in enumerate(pos_map):
            measures, heads = token_metrics(w[step], grid)
            label = ('insertado_inequivoco' if typ == 'insercion_pura_unica' and i == ins else
                     'caracter_control' if typ == 'correcta' else
                     'vecino_de_insercion' if typ == 'insercion_pura_unica' else 'otro_error')
            stats.append({'pos':i,'raw_step':step, 'char':pred[i], 'label':label,
                          'attention':w[step], **measures})
            for hm in heads:
                heads_output.append({'dataset':row['dataset'], 'id':row['id'], 'track':row['track'],
                                     'formato':row['formato'], 'etapa':stage,'grupo':typ,
                                     'etiqueta_token':label,'posicion':i,'caracter':pred[i], **hm})
        for i, token in enumerate(stats):
            neigh=[x for j,x in enumerate(stats) if abs(j-i)==1]
            d = {'entropia_vecinos_delta':None, 'pico_vecinos_delta':None,
                 'salto_centro_x':None, 'divergencia_atencion_vecinos':None}
            if neigh:
                mean_map = np.mean([x['attention'].mean(axis=0) for x in neigh],axis=0)
                d = {
                    'entropia_vecinos_delta':token['entropia']-float(np.mean([x['entropia'] for x in neigh])),
                    'pico_vecinos_delta':token['pico']-float(np.mean([x['pico'] for x in neigh])),
                    'salto_centro_x':abs(token['centro_x']-float(np.mean([x['centro_x'] for x in neigh]))),
                    'divergencia_atencion_vecinos':js_divergence(token['attention'].mean(axis=0), mean_map),
                }
            output.append({'dataset':row['dataset'],'id':row['id'],'track':row['track'],'formato':row['formato'],
                           'etapa':stage,'grupo':typ,'etiqueta_token':token['label'],'gt':row['gt'],
                           'prediccion':pred, 'posicion':i, 'caracter':token['char'],
                           'paso_raw':token['raw_step'],
                           **{key:token[key] for key in ('entropia','pico','top5','centro_x','dispersion_x')},**d})
        if typ == 'insercion_pura_unica' and ins is not None and ins < len(stats):
            target=stats[ins]
            adj=[stats[j] for j in (ins-1, ins+1) if 0 <= j < len(stats)]
            if adj:
                paired.append({'dataset':row['dataset'],'id':row['id'],'track':row['track'],
                               'formato':row['formato'],'etapa':stage,'grupo':typ,
                               'posicion':ins,'caracter':target['char'],
                               'delta_entropia':target['entropia']-float(np.mean([x['entropia'] for x in adj])),
                               'delta_pico':target['pico']-float(np.mean([x['pico'] for x in adj])),
                               'delta_dispersion_x':target['dispersion_x']-float(np.mean([x['dispersion_x'] for x in adj])),
                               'desplazamiento_centro_x':abs(target['centro_x']-float(np.mean([x['centro_x'] for x in adj]))),
                               'js_vecinos':js_divergence(target['attention'].mean(axis=0),
                                                          np.mean([x['attention'].mean(axis=0) for x in adj],axis=0))})
                if stage == 'REF':
                    vis={'dataset':row['dataset'],'id':row['id'], 'gt':row['gt'],
                         'pred':pred,'pos':ins,'char':target['char'],
                         'image':image, 'map':target['attention'].mean(axis=0).reshape(grid),
                         'grupo':typ, 'formato':row['formato']}
    return output, heads_output, paired, {'dataset':row['dataset'],'id':row['id'],
           'track':row['track'],'formato':row['formato'],'gt':row['gt'],
           'pred_REF':pred_ref,'pred_AR':pred_ar,'grupo_REF':group(row['gt'],pred_ref)[0],
           'grupo_AR':group(row['gt'],pred_ar)[0],
           'reproduce_baseline':int(pred_ref==row['pred_ref'])}, vis


def summaries(tokens, heads, pairs):
    from collections import defaultdict
    import numpy as np
    out=[]
    grouped=defaultdict(list)
    for r in tokens:
        grouped[(r['dataset'],r['etapa'],r['etiqueta_token'])].append(r)
    vars_=['entropia','pico','top5','dispersion_x','salto_centro_x','divergencia_atencion_vecinos']
    for (dataset,stage,grp), rows in sorted(grouped.items()):
        summary={'dataset':dataset,'etapa':stage,'etiqueta_token':grp,'n_tokens':len(rows),
                 'n_imagenes':len({r['id'] for r in rows})}
        for key in vars_:
            values=[float(r[key]) for r in rows if r[key] is not None]
            summary[f'{key}_mediana']=round(statistics.median(values),6) if values else ''
            summary[f'{key}_media']=round(statistics.mean(values),6) if values else ''
        out.append(summary)
    return out


def make_figures(out, pairs, head_rows, visuals, grid):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    viz_dir=out/'visuales'; viz_dir.mkdir()
    datasets=['ELPD','LRLPR-26']
    stages=['AR','REF']
    # Fig1: paired delta entropy by dataset and stage.
    fig,ax=plt.subplots(figsize=(9,5))
    positions=[]; vals=[]; labels=[]
    for ds in datasets:
        for st in stages:
            arr=[float(r['delta_entropia']) for r in pairs if r['dataset']==ds and r['etapa']==st]
            if arr:
                positions.append(len(positions)+1); vals.append(arr); labels.append(f'{ds}\n{st} (n={len(arr)})')
    if vals:
        ax.boxplot(vals,tick_labels=labels,showfliers=False)
        ax.axhline(0,linewidth=1,linestyle='--')
    ax.set_ylabel('Δ entropía MHA2 insertado − vecinos (normalizada)')
    ax.set_title('¿La inserción atiende de forma distinta a sus vecinos?')
    fig.tight_layout(); fig.savefig(viz_dir/'comparativa_entropia_pareada.png',dpi=180); plt.close(fig)

    # Fig2: head-level contrast for REF. Note pooling within image only.
    fig,ax=plt.subplots(figsize=(10,5))
    colors=None
    for ds in datasets:
        v=[]
        for h in sorted({int(r['cabeza']) for r in head_rows}):
            r_ins=[r['entropia'] for r in head_rows if r['dataset']==ds and r['etapa']=='REF' and r['etiqueta_token']=='insertado_inequivoco' and r['cabeza']==h]
            r_other=[r['entropia'] for r in head_rows if r['dataset']==ds and r['etapa']=='REF' and r['etiqueta_token']=='vecino_de_insercion' and r['cabeza']==h]
            v.append(float(np.median(r_ins))-float(np.median(r_other)) if r_ins and r_other else float('nan'))
        ax.plot(range(len(v)),v,marker='o',label=ds)
    ax.axhline(0,linewidth=1,linestyle='--')
    ax.set_xlabel('Cabeza de MHA2 (última capa del decoder)')
    ax.set_ylabel('Δ medianas de entropía (insertado − otros tokens del error)')
    ax.set_title('Comparación descriptiva de cabezas; no implica causalidad')
    ax.legend(); fig.tight_layout(); fig.savefig(viz_dir/'perfil_cabezas_mha2.png',dpi=180); plt.close(fig)

    # Fig3/4: automatic heatmaps from intact images, with inserted token marked.
    for ds in datasets:
        chosen=visuals[ds]
        if not chosen: continue
        n=min(len(chosen),9)
        fig, axes=plt.subplots(n,2,figsize=(11,max(3,n*1.65)),squeeze=False)
        for i,r in enumerate(chosen[:n]):
            im=np.asarray(r['image'])
            left,right=axes[i]
            left.imshow(im);left.set_title(f'{r["id"].split("/")[-1][:34]} · GT {r["gt"]}',fontsize=9)
            right.imshow(im);right.imshow(r['map'],cmap='inferno',alpha=.68,
                                          extent=(0,im.shape[1],im.shape[0],0),interpolation='nearest')
            right.set_title(f'{r["pred"]}  [inserción {r["char"]}, pos {r["pos"]}]',fontsize=9)
            for a in (left,right):a.set_axis_off()
        fig.suptitle(f'{ds}: mapas promedio MHA2 para inserciones únicas, imagen intacta',fontsize=12)
        fig.tight_layout(); fig.savefig(viz_dir/f'ejemplos_mha2_{ds.replace("-", "_").lower()}.png',dpi=170);plt.close(fig)


def main():
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms as T

    if OUT.exists() or OUT_ZIP.exists():
        raise FileExistsError(f'No se sobrescriben resultados anteriores: {OUT}, {OUT_ZIP}')
    print('=== PARSEQ · DIAGNÓSTICO AUTOMÁTICO DE ATENCIÓN MHA2 ===',flush=True)
    elpd, lr, shas=select_data()
    selection=elpd+lr
    print(f'[DATOS] ELPD: {len(elpd)}, LRLPR: {len(lr)}, total={len(selection)}',flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible. Ejecutar mediante GVIS: Ejecutar en GPU.')
    torch.manual_seed(SEED);torch.set_num_threads(2)
    os.environ.setdefault('TORCH_HOME',str(MODEL_CACHE))
    print('[GPU]',torch.cuda.get_device_name(0),flush=True)
    model=torch.hub.load('baudm/parseq:main','parseq',pretrained=True,trust_repo=True).eval().cuda()
    if not bool(model.model.decode_ar) or int(model.model.refine_iters)!=1:
        raise RuntimeError('Se requiere modelo con AR=True y 1 refinamiento')
    if tuple(int(x) for x in model.hparams.img_size)!=(32,128):
        raise RuntimeError('El tamaño del checkpoint no es 32x128')
    attn_module=model.model.decoder.layers[-1].cross_attn
    if attn_module.training or float(attn_module.dropout)!=0.0:
        # Dropout configured is not applied in eval() but parameter might be >0.
        if attn_module.training:
            raise RuntimeError('MHA2 está en modo entrenamiento')
    recorder=MHA2Recorder(attn_module)
    transform=T.Compose([T.Resize((32,128),T.InterpolationMode.BICUBIC),T.ToTensor(),T.Normalize(0.5,0.5)])
    grid=patch_grid(model,model.model.encoder.patch_embed.num_patches)
    print(f'[ATENCIÓN] capa final decoder; {attn_module.num_heads} cabezas; grid={grid}; sin máscaras',flush=True)
    all_tokens=[];all_heads=[];all_pairs=[];images=[]
    vis=defaultdict(list)
    began=time.monotonic()
    try:
        for i,r in enumerate(selection,1):
            ts,hs,ps,im,example=analyze_image(r,model,recorder,transform,torch.device('cuda:0'),grid)
            all_tokens.extend(ts);all_heads.extend(hs);all_pairs.extend(ps);images.append(im)
            if example:
                # Seleccionar casos ELPD alemanes para la primera hoja visual.
                if r['dataset']=='ELPD' and r['gt'] in ELPD_GERMAN_PRIORITY:
                    vis['ELPD'].insert(0,example)
                elif len(vis[r['dataset']])<24:
                    vis[r['dataset']].append(example)
            if i%50==0 or i==len(selection):
                print(f'[PROGRESO] {i}/{len(selection)} · {time.monotonic()-began:.1f} s',flush=True)
    finally:
        recorder.close()
    if len(images)!=len(selection) or any(row['reproduce_baseline'] != 1 for row in images):
        raise RuntimeError('No se reprodujeron todas las predicciones de referencia')
    by_dataset=defaultdict(list)
    for r in images:by_dataset[r['dataset']].append(r)
    selected_stats=summaries(all_tokens,all_heads,all_pairs)
    OUT.mkdir(parents=True)
    token_cols=['dataset','id','track','formato','etapa','grupo','etiqueta_token','gt','prediccion','posicion',
                'caracter','paso_raw','entropia','pico','top5','centro_x','dispersion_x',
                'entropia_vecinos_delta','pico_vecinos_delta','salto_centro_x','divergencia_atencion_vecinos']
    head_cols=['dataset','id','track','formato','etapa','grupo','etiqueta_token','posicion','caracter',
               'cabeza','entropia','pico','top5','centro_x','dispersion_x']
    pair_cols=['dataset','id','track','formato','etapa','grupo','posicion','caracter',
               'delta_entropia','delta_pico','delta_dispersion_x','desplazamiento_centro_x','js_vecinos']
    summary_cols=['dataset','etapa','etiqueta_token','n_tokens','n_imagenes'] + [f'{f}_{s}' for f in ('entropia','pico','top5','dispersion_x','salto_centro_x','divergencia_atencion_vecinos') for s in ('mediana','media')]
    image_cols=['dataset','id','track','formato','gt','pred_REF','pred_AR','grupo_REF','grupo_AR','reproduce_baseline']
    csv_write(OUT/'atencion_por_token.csv',all_tokens,token_cols)
    csv_write(OUT/'atencion_por_cabeza.csv',all_heads,head_cols)
    csv_write(OUT/'comparacion_inserciones_vecinos.csv',all_pairs,pair_cols)
    csv_write(OUT/'estadisticas_por_grupo.csv',selected_stats,summary_cols)
    csv_write(OUT/'predicciones_reproducidas.csv',images,image_cols)
    # Selección realizada a posteriori, con grupos estratificados por etiqueta.
    csv_write(OUT/'seleccion_muestras.csv',
              [{k:str(v) if not isinstance(v,Path) else str(v) for k,v in r.items() if k!='path'} for r in selection],
              ['dataset','id','gt','pred_ref','grupo_ref','insercion_ref','track','formato'])
    make_figures(OUT,all_pairs,all_heads,vis,grid)
    summary={
        'modelo':'PARSeq oficial preentrenado; weights y forward inalterados',
        'fase':'diagnostico descriptivo de MHA2, NO mejora implementada',
        'datasets':{ds:{'n_imagenes':len(subset),'grupos_REF':dict(Counter(r['grupo_REF'] for r in subset))}
                    for ds,subset in by_dataset.items()},
        'muestra_LRLPR':'estratificada por clase sobre val10k; máximo una vista por track, no estimar prevalencia',
        'n_tokens':len(all_tokens),'n_registros_cabeza':len(all_heads),'n_pares':len(all_pairs),
        'patch_grid':list(grid),'cabezas':attn_module.num_heads,
        'etapas':['AR','REF'],'semilla':SEED,'sha256_csv_entrada':shas,
        'config':{'cap_por_grupo_LRLPR':LRLPR_LIMITS,'preprocesado':'RGB 32x128 bicubico; (x-.5)/.5'},
        'advertencias':[
            'La distribución de atención no demuestra que una región cause una inserción.',
            'Los alineamientos de inserciones repetidas o múltiples no se etiquetan como insertado inequívoco.',
            'La muestra LRLPR está seleccionada deliberadamente por clase y las etiquetas annotation_unverified no fueron auditadas individualmente.',
            'Las 5 vistas de un track pueden diferir; se escoge máximo una para evitar dependencia intratrack en LRLPR.',
            'Las posiciones raw de símbolos (guiones/puntos) se respetan para indexar la atención; las métricas se asignan a tokens alfanuméricos normalizados.',
            'El diagnóstico se usa para formular hipótesis, no para elegir parámetros y anunciar mejoras de generalización.',
        ]
    }
    (OUT/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'LEEME.txt').write_text(
        'DIAGNÓSTICO MHA2 — SIN CAMBIO DE PESOS NI IMÁGENES\n\n'
        'Primero revisar estadisticas_por_grupo.csv y comparacion_inserciones_vecinos.csv.\n'
        'La matriz de atención es descriptiva; una compuerta interna sólo se justificaría\n'
        'si los patrones se mantienen en ELPD y LRLPR-26 y entre grupos de control.\n'
        'Solo las inserciones de un carácter con una única alineación se marcan.\n'
        'La posición de tokens crudos se respeta aunque haya guiones o puntos.\n'
        'Las salidas no fueron utilizadas para actualizar el modelo.\n',encoding='utf-8')
    with zipfile.ZipFile(OUT_ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file():z.write(path,arcname=path.relative_to(OUT.parent))
    print('[RESULTADO] DIAGNÓSTICO FINALIZADO; NO HAY CAMBIOS EN PARSEQ',flush=True)
    print('[SALIDA]',OUT,flush=True)
    print('[ZIP]',OUT_ZIP,flush=True)
    print('[RECUENTOS]',{ds:len(rows) for ds,rows in by_dataset.items()},flush=True)

if __name__=='__main__':
    main()
