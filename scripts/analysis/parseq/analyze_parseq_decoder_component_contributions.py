#!/usr/bin/env python3
"""GVIS — contribución de MHA1, MHA2 y MLP a inserciones de PARSeq.

Ruta en Legio2:
  scripts/analysis/parseq/analyze_parseq_decoder_component_contributions.py

Task: GVIS: Ejecutar en GPU (sin argumentos)

Estudio de ablación FUNCIONAL de las ramas residuales de la ÚLTIMA capa del
DecoderLayer oficial (no se cambian pesos, imágenes, GT ni formato).
  MHA1 = salida de self_attn (antes de su conexión residual)
  MHA2 = salida de cross_attn (antes de su conexión residual)
  MLP  = salida de linear2 (antes de su conexión residual)

Factores 0.75 y 0.50 aplicados por separado y por igual a TODAS las posiciones.
Se compara contra 733 ELPD V17 verificados y 10.000 LRLPR-26 (GT sin auditoría
visual exhaustiva). Se comprueba que la salida sin intervención coincide con el
baseline guardado en cada imagen. Se evalúan EM, CER, inserciones corregidas,
omisiones y aciertos dañados. No se optimizan parámetros con estos datasets.

Diagnóstico adicional: para inserciones interiores únicas en ELPD visibles en
AR, se mantiene FIJO el prefijo autoregresivo original al repetir únicamente
el paso de decodificación del token insertado, y se mide el cambio de margen
logit entre el carácter insertado y el siguiente carácter del GT.

IMPORTANTE: las diferencias ante ablaciones miden dependencia funcional de una
rama, no atribución causal única de la inserción ni una mejora generalizable.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
ELPD_CSV = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
LRLPR_CSV = PROJECT / 'results/baselines/LRLPR-26/parseq_pretrained_val10k/predictions.csv'
ELPD_ROOT = DATASETS / 'processed/ELPD_LPO'
LRLPR_ROOT = DATASETS / 'raw/LRLPR-26/selected_hr/train'
TORCH_HUB = DATASETS / 'models/torch_hub'
OUT = PROJECT / 'results/analysis/PARSeq/diagnostico_componentes_decoder'
OUT_ZIP = OUT.parent / 'PARSeq_Diagnostico_Componentes_Decoder_MHA1_MHA2_MLP.zip'

# Cohorte verificada previamente de matrículas alemanas convencionales con sellos.
GERMAN_INSERTION = {
    'images/test__DANKE82.png', 'images/test__WANNE685.JPG',
    'images/train__DUS170.png', 'images/train__GAJ169.JPG',
    'images/train__SUFF170.JPG',
}
GERMAN_CONTROL = {
    'images/test__HDNE8880.png', 'images/train__ABGAP33.png',
    'images/train__ANCL550.png', 'images/train__BLAM414.png',
    'images/train__FOW653.png', 'images/train__HGAA7034.JPG',
    'images/train__HHSE457H.png', 'images/train__INA6310.JPG',
    'images/train__KSC124.png', 'images/train__LA5079.JPG',
    'images/train__MAP7563.JPG', 'images/train__MBCL600.JPG',
    'images/train__MGX1234.JPG', 'images/train__PELN212.JPG',
    'images/train__SLSC56.JPG', 'images/train__SMB2062.JPG',
    'images/train__SMB2078.JPG', 'images/train__SMC1735.JPG',
    'images/train__WOBAV151.JPG', 'images/train__WOBNP301.JPG',
}
GERMAN_PROVISIONAL = {'images/train__CRX110.png', 'images/train__HKH2245.png'}
FACTORS = (0.75, 0.50)
COMPONENTS = ('MHA1', 'MHA2', 'MLP')
EXPECTED_ELPD, EXPECTED_LRLPR = 733, 10000
BASE_FIELDS = ('dataset', 'image_id', 'formato', 'track', 'cohorte', 'gt',
               'pred_ref', 'pred_base', 'raw_base', 'categoria_base',
               'ediciones_base', 'em_base')
RUN_FIELDS = ('dataset', 'image_id', 'formato', 'track', 'cohorte', 'gt',
              'componente', 'factor', 'pred_base', 'pred', 'raw', 'categoria_base',
              'categoria_interv', 'ediciones_base', 'ediciones_interv', 'em_base',
              'em_interv', 'insercion_corregida_em', 'acierto_perdido', 'cambia')
TOKEN_FIELDS = ('image_id', 'gt', 'pred_ar', 'posicion_normalizada',
                'posicion_token_ar', 'token_insertado', 'siguiente_gt',
                'componente', 'factor', 'p_insertado_base', 'p_insertado_interv',
                'p_siguiente_base', 'p_siguiente_interv', 'margen_base',
                'margen_interv', 'delta_margen', 'categoria')


def normalize(x):
    return re.sub(r'[^A-Z0-9]', '', str(x).upper())


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as f:
        for blob in iter(lambda: f.read(1024 * 1024), b''):
            hasher.update(blob)
    return hasher.hexdigest()


def csv_load(path, required):
    if not path.is_file():
        raise FileNotFoundError(f'No existe el CSV: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        miss = set(required) - set(reader.fieldnames or ())
        if miss:
            raise RuntimeError(f'Faltan columnas de {path}: {sorted(miss)}')
        return list(reader)


def safe_path(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise RuntimeError(f'Ruta relativa insegura: {rel}')
    result = (root / rel).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise FileNotFoundError(f'No existe la imagen: {result}')
    return result


def is_subseq(short, long):
    it = iter(long)
    return all(any(x == c for x in it) for c in short)


def category(gt, pred):
    if gt == pred:
        return 'correcta'
    if len(pred) > len(gt) and is_subseq(gt, pred):
        return 'insercion_pura'
    if len(pred) < len(gt) and is_subseq(pred, gt):
        return 'omision_pura'
    return 'otro_error'


def one_internal_insert(gt, pred):
    """Devuelve la posición solo para 1 inserción única e interior."""
    if len(pred) != len(gt) + 1:
        return None
    indexes = [i for i in range(len(pred)) if gt == pred[:i] + pred[i+1:]]
    if len(indexes) != 1 or indexes[0] in (0, len(pred)-1):
        return None
    return indexes[0]


def edit_distance(a, b):
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1]+1, prev[j]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]


def load_images():
    elpd = csv_load(ELPD_CSV, ['image_path', 'ground_truth', 'prediction_normalized'])
    lrlpr = csv_load(LRLPR_CSV, ['source_path', 'ground_truth', 'prediction_normalized',
                                 'scenario', 'plate_layout', 'track_id'])
    if len(elpd) != EXPECTED_ELPD or len(lrlpr) != EXPECTED_LRLPR:
        raise RuntimeError(f'Tamaños inesperados ELPD={len(elpd)} / LRLPR={len(lrlpr)}')
    if len({r['image_path'] for r in elpd}) != EXPECTED_ELPD:
        raise RuntimeError('Rutas ELPD duplicadas')
    if len({r['source_path'] for r in lrlpr}) != EXPECTED_LRLPR:
        raise RuntimeError('Rutas LRLPR duplicadas')
    result = []
    for r in elpd:
        ip = r['image_path']
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        if normalize(gt) != gt or not gt or normalize(pred) != pred:
            raise ValueError(f'GT/pred inválido: {ip}')
        cohort = ('alemana_insercion' if ip in GERMAN_INSERTION else
                  'alemana_control' if ip in GERMAN_CONTROL else
                  'alemana_provisional' if ip in GERMAN_PROVISIONAL else 'resto')
        result.append({'dataset':'ELPD','id':ip,'path':safe_path(ELPD_ROOT,ip),
                       'gt':gt,'pred_ref':pred,'formato':'europeo_mixto',
                       'track':'','cohorte':cohort})
    german_insertions = [r for r in result if r['cohorte']=='alemana_insercion']
    german_controls = [r for r in result if r['cohorte']=='alemana_control']
    if len(german_insertions) != 5 or len(german_controls) != 20:
        raise RuntimeError('Faltan casos alemanes auditados en ELPD V17')
    if any(category(r['gt'],r['pred_ref'])!='insercion_pura' for r in german_insertions):
        raise RuntimeError('Algún caso alemán ya no figura como inserción pura')
    if any(category(r['gt'],r['pred_ref'])!='correcta' for r in german_controls):
        raise RuntimeError('Algún control alemán confirmado ya no es correcto')
    for r in lrlpr:
        src = Path(r['source_path'])
        gt, pred = r['ground_truth'].strip(), r['prediction_normalized'].strip()
        scenario, layout = r['scenario'].strip(), r['plate_layout'].strip()
        track = r['track_id'].strip()
        if src.parts[0] != 'train' or track != '/'.join(src.parts[1:-1]):
            raise RuntimeError(f'Ruta y track incompatibles: {src}')
        if len(gt)!=7 or normalize(gt)!=gt or normalize(pred)!=pred:
            raise RuntimeError(f'GT/pred inválido LRLPR: {src}')
        result.append({'dataset':'LRLPR-26','id':src.as_posix(),
                       'path':safe_path(LRLPR_ROOT,src.relative_to('train')),
                       'gt':gt,'pred_ref':pred,'formato':f'{scenario}/{layout}',
                       'track':track,'cohorte':'resto'})
    return result


class BranchAblation:
    """Escala la salida de una rama ANTES de sumar la conexión residual.

    Todos los hooks se instalan permanentemente, pero solo uno puede estar
    activo. Sin intervención retornan None, conservando el forward original.
    """
    def __init__(self, last_layer):
        import torch
        if not isinstance(last_layer.self_attn, torch.nn.MultiheadAttention):
            raise RuntimeError('MHA1 no es nn.MultiheadAttention')
        if not isinstance(last_layer.cross_attn, torch.nn.MultiheadAttention):
            raise RuntimeError('MHA2 no es nn.MultiheadAttention')
        if not isinstance(last_layer.linear2, torch.nn.Linear):
            raise RuntimeError('MLP linear2 no es nn.Linear')
        self.component = None
        self.factor = 1.0
        self.calls = Counter()
        self.handles = []
        for name, module in [('MHA1',last_layer.self_attn),
                             ('MHA2',last_layer.cross_attn), ('MLP',last_layer.linear2)]:
            self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name):
        def hook(module, args, output):
            if self.component != name:
                return None
            self.calls[name] += 1
            if name in ('MHA1','MHA2'):
                if not isinstance(output, tuple) or len(output)!=2:
                    raise RuntimeError(f'Salida inesperada de {name}')
                return (output[0] * self.factor, output[1])
            return output * self.factor
        return hook

    def set(self, component=None, factor=1.0):
        if component is not None and component not in COMPONENTS:
            raise ValueError(f'Componente inválido: {component}')
        if factor not in (*FACTORS, 1.0):
            raise ValueError(f'Factor inválido: {factor}')
        self.component, self.factor = component, factor
        self.calls.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


class CaptureHead:
    def __init__(self, head):
        self.active = False
        self.outputs = []
        self.handle = head.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        if self.active:
            self.outputs.append(output.detach().clone())

    def close(self):
        self.handle.remove()


def infer(model, tensor):
    probs = model(tensor).softmax(-1)
    raws, _ = model.tokenizer.decode(probs)
    raw = str(raws[0])
    return raw, normalize(raw)


def fixed_ar_logit(core, tokenizer, memory, ar_ids, position):
    """Repite un único paso AR con el prefijo ORIGINAL congelado."""
    import torch
    j = position + 1
    bos = torch.full((1,j), tokenizer.pad_id,device=memory.device,dtype=torch.long)
    bos[:,0] = tokenizer.bos_id
    for pos in range(position):
        bos[0,pos+1] = ar_ids[pos]
    mask = torch.triu(torch.ones((j,j),device=memory.device,dtype=torch.bool), diagonal=1)
    tgt_query = core.pos_queries[:,position:position+1]
    out = core.decode(bos,memory,mask,tgt_query=tgt_query,
                      tgt_query_mask=mask[position:position+1,:j])
    return core.head(out)[0,0]


def fixed_context_rows(model, gate, row, tensor, captured):
    """Diagnóstico del logit del carácter espurio, condicionado a AR fijo."""
    import torch
    core, tok = model.model, model.tokenizer
    if len(captured)<3:  # al menos 1 AR, 1 REF; carácter interior requiere más
        return [], 'captura_insuficiente'
    ar_logits = captured[:-1]
    if any(x.shape[1]!=1 for x in ar_logits) or captured[-1].shape[1]<=1:
        return [], 'firma_ar_ref_inesperada'
    ar_ids = [int(x[0,0].argmax().item()) for x in ar_logits]
    out_ar, _ = tok.decode(torch.cat(ar_logits,dim=1).softmax(-1))
    pred_ar = normalize(out_ar[0])
    pos = one_internal_insert(row['gt'], pred_ar)
    if pos is None:
        return [], 'sin_insercion_unica_interior_en_ar'
    raw_idxs = []
    for k,i in enumerate(ar_ids):
        if i==tok.eos_id:
            break
        value=tok._itos[i]
        if len(value)==1 and normalize(value):
            raw_idxs.append(k)
    if pos>=len(raw_idxs) or len(raw_idxs)!=len(pred_ar):
        return [], 'desalineacion_crudo_normalizado'
    ar_position=raw_idxs[pos]
    inserted=pred_ar[pos]
    expected=row['gt'][pos]
    if inserted==expected or inserted not in tok._stoi or expected not in tok._stoi:
        return [], 'token_fuera_alfabeto'
    id_i,id_gt=tok._stoi[inserted],tok._stoi[expected]
    if id_i >= model.model.head.out_features or id_gt >= model.model.head.out_features:
        return [], 'token_fuera_salida'
    memory=core.encode(tensor)
    gate.set(None,1)
    original=fixed_ar_logit(core,tok,memory,ar_ids,ar_position)
    err=float((original-ar_logits[ar_position][0,0]).abs().max().item())
    if err>3e-3:
        raise RuntimeError(f'AR condicional no reproduce logit de {row["id"]}, err={err:.5f}')
    p_base=original.softmax(-1)
    out=[]
    for component in COMPONENTS:
        for factor in FACTORS:
            gate.set(component, factor)
            inter=fixed_ar_logit(core,tok,memory,ar_ids,ar_position)
            if not gate.calls[component]:
                raise RuntimeError(f'No se llamó a {component} durante paso AR fijo')
            probs=inter.softmax(-1)
            base_margin=float((original[id_i]-original[id_gt]).item())
            new_margin=float((inter[id_i]-inter[id_gt]).item())
            out.append({'image_id':row['id'],'gt':row['gt'],'pred_ar':pred_ar,
                        'posicion_normalizada':pos,'posicion_token_ar':ar_position,
                        'token_insertado':inserted,'siguiente_gt':expected,
                        'componente':component,'factor':factor,
                        'p_insertado_base':round(float(p_base[id_i].item()),7),
                        'p_insertado_interv':round(float(probs[id_i].item()),7),
                        'p_siguiente_base':round(float(p_base[id_gt].item()),7),
                        'p_siguiente_interv':round(float(probs[id_gt].item()),7),
                        'margen_base':round(base_margin,7),
                        'margen_interv':round(new_margin,7),
                        'delta_margen':round(new_margin-base_margin,7),
                        'categoria':row['cohorte']})
    gate.set(None,1)
    return out, 'evaluado'


def comparison_rows(base, interventions):
    grouped = defaultdict(list)
    base_map = {(r['dataset'],r['image_id']):r for r in base}
    for r in interventions:
        for key in [(r['dataset'],'TODOS',r['componente'],r['factor']),
                    (r['dataset'],r['formato'],r['componente'],r['factor'])]:
            grouped[key].append(r)
        if r['dataset']=='ELPD' and r['cohorte'].startswith('alemana_'):
            grouped[(r['dataset'],r['cohorte'],r['componente'],r['factor'])].append(r)
        if r['dataset']=='ELPD' and one_internal_insert(r['gt'], r['pred_base']) is not None:
            grouped[(r['dataset'],'insercion_interna_unica',r['componente'],r['factor'])].append(r)
    results=[]
    for (dataset,group,component,factor),records in sorted(grouped.items()):
        total=sum(len(r['gt']) for r in records)
        correct_before=sum(r['em_base'] for r in records)
        correct_after=sum(r['em_interv'] for r in records)
        edits_before=sum(r['ediciones_base'] for r in records)
        edits_after=sum(r['ediciones_interv'] for r in records)
        fixes=sum(r['em_interv']==1 and r['em_base']==0 for r in records)
        losses=sum(r['em_base']==1 and r['em_interv']==0 for r in records)
        pure_fixes=sum(r['insercion_corregida_em'] for r in records)
        new_pure=sum(r['categoria_base']!='insercion_pura' and r['categoria_interv']=='insercion_pura' for r in records)
        n=len(records)
        results.append({'dataset':dataset,'grupo':group,'componente':component,'factor':factor,
                        'imagenes':n,'EM_base_pct':round(100*correct_before/n,4),
                        'EM_interv_pct':round(100*correct_after/n,4),
                        'delta_EM_pp':round(100*(correct_after-correct_before)/n,4),
                        'CER_base_pct':round(100*edits_before/total,4),
                        'CER_interv_pct':round(100*edits_after/total,4),
                        'delta_CER_pp':round(100*(edits_after-edits_before)/total,4),
                        'errores_corregidos_EM':fixes,'aciertos_perdidos':losses,
                        'balance_neto_EM':fixes-losses,
                        'inserciones_puras_corregidas_EM':pure_fixes,
                        'inserciones_puras_nuevas':new_pure,
                        'predicciones_cambiadas':sum(r['cambia'] for r in records)})
    return results


def plots(out, metric_rows, token_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    viz=out/'visuales';viz.mkdir(exist_ok=True)
    for ds in ('ELPD','LRLPR-26'):
        records=[r for r in metric_rows if r['dataset']==ds and r['grupo']=='TODOS']
        if not records: continue
        labels=[f'{cmp}\n×{factor:.2f}' for cmp in COMPONENTS for factor in FACTORS]
        lookup={(r['componente'],r['factor']):r for r in records}
        y_em=[lookup[(cmp,factor)]['delta_EM_pp'] for cmp in COMPONENTS for factor in FACTORS]
        y_cer=[lookup[(cmp,factor)]['delta_CER_pp'] for cmp in COMPONENTS for factor in FACTORS]
        fig,ax=plt.subplots(figsize=(11,4.7))
        ax.bar(range(len(labels)),y_em)
        ax.axhline(0,color='gray',linestyle='--',linewidth=1)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_ylabel('Cambio EM (puntos porcentuales)')
        ax.set_title(f'PARSeq {ds}: ablaciones MHA1 / MHA2 / MLP')
        fig.tight_layout();fig.savefig(viz/f'delta_EM_{ds.replace("-","_")}.png',dpi=180)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(11,4.7))
        ax.bar(range(len(labels)),y_cer)
        ax.axhline(0,color='gray',linestyle='--',linewidth=1)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_ylabel('Cambio CER (puntos porcentuales)')
        ax.set_title(f'PARSeq {ds}: errores por carácter')
        fig.tight_layout();fig.savefig(viz/f'delta_CER_{ds.replace("-","_")}.png',dpi=180)
        plt.close(fig)
    if token_rows:
        data=defaultdict(list)
        for r in token_rows:
            data[(r['componente'],r['factor'])].append(float(r['delta_margen']))
        x=[];y=[]
        for cmp in COMPONENTS:
            for f in FACTORS:
                v=data.get((cmp,f),[])
                if not v: continue
                x.append(f'{cmp} ×{f:.2f}')
                y.append(sum(v)/len(v))
        fig,ax=plt.subplots(figsize=(10,4.5))
        ax.bar(range(len(x)),y)
        ax.axhline(0,color='gray',linestyle='--')
        ax.set_xticks(range(len(x)),x,rotation=15)
        ax.set_ylabel('Cambio medio en margen inserción vs. siguiente GT')
        ax.set_title('Evidencia local: prefijo AR congelado (ELPD)')
        fig.tight_layout();fig.savefig(viz/'margen_token_insertado_AR_fijo.png',dpi=180)
        plt.close(fig)


def write_report(out, metrics, token_rows, skipped, n, duration):
    lines=['# PARSeq — atribución funcional de MHA1, MHA2 y MLP', '',
           f'- Imágenes procesadas: **{n}** (ELPD 733, LRLPR-26 10.000).',
           f'- Tiempo de procesamiento: **{duration:.1f} segundos**.',
           '- Ningún peso, imagen ni anotación se modificó.',
           '- Intervenciones sobre las ramas residuales de la **última** capa del decoder.',
           '- Factores predefinidos: 0.75 y 0.50; sin búsqueda de hiperparámetros.',
           '- El test reservado nuevo de LRLPR-26 NO se usó.', '',
           '## Resultados globales', '',
           '| Dataset | Componente | Factor | ΔEM pp | ΔCER pp | Inserciones corregidas | Aciertos perdidos |',
           '|---|---|---:|---:|---:|---:|---:|']
    for ds in ('ELPD','LRLPR-26'):
        for cmp in COMPONENTS:
            for factor in FACTORS:
                r=next(r for r in metrics if r['dataset']==ds and r['grupo']=='TODOS' and r['componente']==cmp and r['factor']==factor)
                lines.append(f'| {ds} | {cmp} | {factor:.2f} | {r["delta_EM_pp"]:+.3f} | '
                             f'{r["delta_CER_pp"]:+.3f} | {r["inserciones_puras_corregidas_EM"]} | '
                             f'{r["aciertos_perdidos"]} |')
    lines += ['', '## Inserciones alemanas y controles', '',
              'Consultar `casos_alemanes.csv` y `metricas_componentes.csv`.',
              'Los dos controles provisionales se contabilizan aparte.', '',
              '## Contrafactual con prefijo AR fijado', '',
              f'- Comparaciones token-componente-factor: {len(token_rows)}.',
              '- Solo inserciones de un carácter con posición interior inequívoca que ya aparecen en AR.',
              '- Se mantiene el MISMO prefijo AR y la MISMA representación del encoder al comparar componentes.',
              '- Δmargen < 0: la intervención reduce la preferencia del token insertado respecto al siguiente carácter del GT.',
              '- Estas mediciones no suponen que la cadena resultante sea correcta.',
              f'- Razones de exclusión: {dict(skipped)}.', '',
              '## Limitaciones y criterio de continuidad', '',
              '- Un cambio por ablación indica **dependencia funcional**, no identifica una causa única.',
              '- Los efectos de intervención en la inferencia completa pueden propagarse en AR.',
              '- Los grupos ELPD y LRLPR-26 ya se emplearon en la selección de hipótesis:',
              '  no son evidencia final independiente de generalización.',
              '- Los GT de LRLPR-26 siguen sin verificación humana exhaustiva.',
              '- Ninguna intervención debe seleccionarse a posteriori solo por corregir cinco casos.',
              '- Se recomienda seguir en PARSeq solo ante mejora de EM y CER consistente en',
              '  ambos conjuntos y sin daño desproporcionado de controles; de lo contrario,',
              '  documentar el resultado y pasar a SVTRv2-Small.', '']
    (out/'informe_breve.md').write_text('\n'.join(lines),encoding='utf-8')


def test_hooks_cpu():
    """Preflight de hooks, sin instanciar PARSeq, para evitar dependencias GPU."""
    import torch
    torch.manual_seed(42)
    class Mock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn=torch.nn.MultiheadAttention(32,4,batch_first=True)
            self.cross_attn=torch.nn.MultiheadAttention(32,4,batch_first=True)
            self.linear2=torch.nn.Linear(32,32)
        def forward(self,x):
            x=x+self.self_attn(x,x,x)[0]
            x=x+self.cross_attn(x,x,x)[0]
            return x+self.linear2(x)
    mock=Mock().eval()
    inp=torch.randn(1,4,32)
    with torch.inference_mode():
        before=mock(inp)
        g=BranchAblation(mock)
        try:
            g.set(None,1)
            after=mock(inp)
            if not torch.allclose(before,after,rtol=0,atol=1e-7):
                raise RuntimeError('Hooks pasivos han alterado la salida del modelo')
            for name in COMPONENTS:
                g.set(name,.75)
                ablated=mock(inp)
                if not g.calls[name] or torch.allclose(ablated,before,atol=1e-7,rtol=0):
                    raise RuntimeError(f'Preflight de intervención inválida: {name}')
                g.set(None,1)
                if not torch.allclose(mock(inp),before,rtol=0,atol=1e-7):
                    raise RuntimeError(f'No se restauró salida original tras {name}')
        finally:
            g.close()
    return True


def main():
    import torch
    from PIL import Image
    from torchvision import transforms as T

    print('=== PARSEQ · CONTRIBUCIÓN FUNCIONAL MHA1 / MHA2 / MLP ===',flush=True)
    if OUT.exists() or OUT_ZIP.exists():
        raise FileExistsError(f'Ya existe la salida; no sobrescribir: {OUT} / {OUT_ZIP}')
    test_hooks_cpu()
    rows=load_images()
    print(f'[PREFLIGHT] Hooks correctos · {len(rows)} imágenes · 5 inserciones alemanas · 20 controles',flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible: usar la task GPU')
    torch.manual_seed(42); torch.set_num_threads(2)
    os.environ.setdefault('TORCH_HOME',str(TORCH_HUB))
    model=torch.hub.load('baudm/parseq:main','parseq',pretrained=True,trust_repo=True).eval().cuda()
    core=model.model
    if not core.decode_ar or core.refine_iters!=1:
        raise RuntimeError('Se requiere PARSeq AR=True, REF=1')
    if tuple(model.hparams.img_size)!=(32,128):
        raise RuntimeError('Dimensiones de entrada no coinciden con baseline')
    if len(core.decoder.layers)<1:
        raise RuntimeError('El decoder no tiene capas')
    last=core.decoder.layers[-1]
    gate=BranchAblation(last)
    capture=CaptureHead(core.head)
    transform=T.Compose([T.Resize((32,128),T.InterpolationMode.BICUBIC),
                         T.ToTensor(), T.Normalize(0.5,0.5)])
    OUT.mkdir(parents=True,exist_ok=False)
    original=[];interventions=[];token_data=[];skipped=Counter()
    begin=time.monotonic()
    try:
        with (OUT/'predicciones_originales.csv').open('w',newline='',encoding='utf-8') as fb, \
             (OUT/'predicciones_intervenidas.csv').open('w',newline='',encoding='utf-8') as fi, \
             (OUT/'contribucion_token_AR_prefijo_fijo.csv').open('w',newline='',encoding='utf-8') as ft:
            wb=csv.DictWriter(fb,fieldnames=BASE_FIELDS); wb.writeheader()
            wi=csv.DictWriter(fi,fieldnames=RUN_FIELDS); wi.writeheader()
            wt=csv.DictWriter(ft,fieldnames=TOKEN_FIELDS); wt.writeheader()
            with torch.inference_mode():
                for n,r in enumerate(rows,1):
                    with Image.open(r['path']) as im:
                        tensor=transform(im.convert('RGB')).unsqueeze(0).cuda()
                    gate.set(None,1)
                    should_capture=(r['dataset']=='ELPD' and one_internal_insert(r['gt'],r['pred_ref']) is not None)
                    capture.outputs.clear();capture.active=should_capture
                    raw_base,pred=infer(model,tensor)
                    capture.active=False
                    if pred!=r['pred_ref']:
                        raise RuntimeError(f'No se reproduce baseline {r["id"]}: {pred!r} != {r["pred_ref"]!r}')
                    gt=r['gt'];ed0=edit_distance(gt,pred)
                    base={'dataset':r['dataset'],'image_id':r['id'],'formato':r['formato'],
                          'track':r['track'],'cohorte':r['cohorte'],'gt':gt,'pred_ref':r['pred_ref'],
                          'pred_base':pred,'raw_base':raw_base,'categoria_base':category(gt,pred),
                          'ediciones_base':ed0,'em_base':int(gt==pred)}
                    original.append(base);wb.writerow(base)
                    fb.flush()
                    # En ELPD, analiza la contribución local sin variar prefijos AR.
                    if should_capture:
                        local,status=fixed_context_rows(model,gate,r,tensor,capture.outputs)
                        skipped[status]+=1
                        token_data.extend(local)
                        wt.writerows(local);ft.flush()
                    # Comprobación funcional en toda la población: no se altera imagen ni GT.
                    for component in COMPONENTS:
                        for factor in FACTORS:
                            gate.set(component,factor)
                            raw,new=infer(model,tensor)
                            if gate.calls[component] == 0:
                                raise RuntimeError(f'No se intervino {component} para {r["id"]}')
                            ed1=edit_distance(gt,new)
                            d={'dataset':r['dataset'],'image_id':r['id'],'formato':r['formato'],
                               'track':r['track'],'cohorte':r['cohorte'],'gt':gt,
                               'componente':component,'factor':factor,'pred_base':pred,'pred':new,
                               'raw':raw,'categoria_base':category(gt,pred),
                               'categoria_interv':category(gt,new),
                               'ediciones_base':ed0,'ediciones_interv':ed1,
                               'em_base':int(gt==pred),'em_interv':int(gt==new),
                               'insercion_corregida_em':int(category(gt,pred)=='insercion_pura' and gt==new),
                               'acierto_perdido':int(gt==pred and gt!=new),'cambia':int(pred!=new)}
                            interventions.append(d);wi.writerow(d)
                    fi.flush()
                    if n%250==0 or n==len(rows):
                        print(f'[PROGRESO] {n}/{len(rows)} · {time.monotonic()-begin:.0f} s',flush=True)
    finally:
        capture.close();gate.close()
    if len(original)!=len(rows) or len(interventions)!=len(rows)*len(COMPONENTS)*len(FACTORS):
        raise RuntimeError('Cantidad de predicciones incorrecta')
    metrics=comparison_rows(original,interventions)
    with (OUT/'metricas_componentes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    with (OUT/'casos_alemanes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        items=[r for r in interventions if r['cohorte'].startswith('alemana_')]
        writer=csv.DictWriter(f,fieldnames=RUN_FIELDS);writer.writeheader();writer.writerows(items)
    duration=time.monotonic()-begin
    summary={'images':len(rows),'ELPD':EXPECTED_ELPD,'LRLPR-26':EXPECTED_LRLPR,
             'interventions':len(interventions),
             'factors':FACTORS,'components':COMPONENTS,
             'conditional_token_rows':len(token_data),
             'conditional_images_evaluated':len({r['image_id'] for r in token_data}),
             'conditional_statuses':dict(skipped),'seconds':round(duration,2),
             'sha256_inputs':{'ELPD_V17':sha256(ELPD_CSV),'LRLPR26_val':sha256(LRLPR_CSV)},
             'pretrained_weights_modified':False,'images_modified':False,
             'not_independent_external_evaluation':True}
    (OUT/'resumen.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    write_report(OUT,metrics,token_data,skipped,len(rows),duration)
    plots(OUT,metrics,token_data)
    with zipfile.ZipFile(OUT_ZIP,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(OUT.parent))
    print('[RESULTADOS]',OUT,flush=True)
    print('[ZIP]',OUT_ZIP,flush=True)
    print('[RESUMEN]',json.dumps(summary,ensure_ascii=False),flush=True)
    print('=== FINALIZADO ===',flush=True)


if __name__=='__main__':
    main()
