#!/usr/bin/env python3
"""Diagnostico inicial del decoder GTC/SMTR de SVTRv2-Small, ELPD V17.

Ejecutar SIN argumentos mediante task GVIS: Ejecutar en GPU (Legio2).
  scripts/analysis/svtrv2/analyze_svtrv2_small_gtc_decoder.py

No altera imagenes, GT, checkpoints ni parametros preentrenados. Usa SOLO la rama
GTC que se utilizo para el baseline de SVTRv2-Small. No interpreta sus tokens
como CTC ni la clase EOS como blank. Compara 733 predicciones con GT V17 y
traza probabilidades internas en 27 matriculas alemanas auditadas.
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
import sys
import tempfile
import time
import zipfile

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
OPENOCR = PROJECT / 'third_party/OpenOCR'
MODEL_DIR = DATASETS / 'weights/SVTRv2/small'
CONFIG = MODEL_DIR / 'config.yml'
WEIGHTS = MODEL_DIR / 'best.pth'
IMAGE_ROOT = DATASETS / 'processed/ELPD_LPO'
V17 = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
BASELINE = PROJECT / 'results/baselines/ELPD/svtrv2_small_full_735/predictions.csv'
OUT = PROJECT / 'results/analysis/SVTRv2/ELPD/diagnostico_decoder_gtc_reproduccion'
ZIP = OUT.parent / 'SVTRv2_Small_ELPD_Diagnostico_GTC_Reproduccion.zip'
EXPECTED_SHA = '4c4e21c8eabd7a38519d9f10d6ffa286d470a07b1a8976109fe2b995a9414970'
EXPECTED_COMMIT = '1ccfc6ee6161f7133b192e16af3a9265273997ba'
BATCH_SIZE = 8

# La cohorte revisada visualmente en la investigacion de PARSeq; identificadores
# y rutas exactas del CSV V17. Incluye 5 fallos, 20 controles y 2 provisionales.
COHORT = [
 ('V17-033','images/test__DANKE82.png','insercion_interna','confirmado'),
 ('V17-049','images/test__HDNE8880.png','control','confirmado'),
 ('V17-068','images/test__WANNE685.JPG','insercion_interna','confirmado'),
 ('V17-167','images/train__ABGAP33.png','control','confirmado'),
 ('V17-180','images/train__ANCL550.png','control','confirmado'),
 ('V17-269','images/train__BLAM414.png','control','confirmado'),
 ('V17-331','images/train__CRX110.png','control','provisional'),
 ('V17-372','images/train__DUS170.png','insercion_interna','confirmado'),
 ('V17-435','images/train__FOW653.png','control','confirmado'),
 ('V17-469','images/train__GAJ169.JPG','insercion_interna','confirmado'),
 ('V17-479','images/train__HGAA7034.JPG','control','confirmado'),
 ('V17-482','images/train__HHSE457H.png','control','confirmado'),
 ('V17-483','images/train__HKH2245.png','control','provisional'),
 ('V17-494','images/train__INA6310.JPG','control','confirmado'),
 ('V17-507','images/train__KSC124.png','control','confirmado'),
 ('V17-512','images/train__LA5079.JPG','control','confirmado'),
 ('V17-524','images/train__MAP7563.JPG','control','confirmado'),
 ('V17-526','images/train__MBCL600.JPG','control','confirmado'),
 ('V17-533','images/train__MGX1234.JPG','control','confirmado'),
 ('V17-554','images/train__PELN212.JPG','control','confirmado'),
 ('V17-596','images/train__SLSC56.JPG','control','confirmado'),
 ('V17-597','images/train__SMB2062.JPG','control','confirmado'),
 ('V17-598','images/train__SMB2078.JPG','control','confirmado'),
 ('V17-599','images/train__SMC1735.JPG','control','confirmado'),
 ('V17-606','images/train__SUFF170.JPG','insercion_interna','confirmado'),
 ('V17-645','images/train__WOBAV151.JPG','control','confirmado'),
 ('V17-646','images/train__WOBNP301.JPG','control','confirmado'),
]


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def normalize(t):
    return ''.join(c for c in str(t).upper() if 'A'<=c<='Z' or '0'<=c<='9')


def pathkey(s):
    s=str(s).strip().replace('\\','/')
    p=Path(s)
    if p.is_absolute() or '..' in p.parts or len(p.parts)!=2 or p.parts[0]!='images':
        raise ValueError(f'Ruta relativa insegura: {s}')
    return p.as_posix()


def read_csv(path,columns,expected):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        miss=set(columns)-set(r.fieldnames or [])
        if miss: raise ValueError(f'{path}: columnas ausentes {miss}')
        a=list(r)
    if len(a)!=expected: raise ValueError(f'{path}: filas {len(a)}, esperadas {expected}')
    return a


def by_path(rows):
    d={}
    for r in rows:
        k=pathkey(r['image_path'])
        if k in d: raise ValueError(f'Ruta duplicada {k}')
        d[k]=r
    return d


def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        cur=[i]
        for j,d in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(c!=d)))
        prev=cur
    return prev[-1]


def subseq(a,b):
    it=iter(b)
    return all(any(c==x for c in it) for x in a)


def error_type(gt,p):
    if gt==p: return 'correcta'
    if len(p)>len(gt) and subseq(gt,p): return 'insercion_pura'
    if len(p)<len(gt) and subseq(p,gt): return 'omision_pura'
    if len(p)==len(gt): return 'otro_error_igual_longitud'
    return 'otro_error_mixto'


def insertion_index(gt,p):
    """Posicion unica de un caracter extra; None si ambigua o multi-insercion."""
    if len(p)!=len(gt)+1: return None
    loc=[i for i in range(len(p)) if p[:i]+p[i+1:]==gt]
    return loc[0] if len(loc)==1 else None


def write_csv(path,rows,cols):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)


def git_commit(repo):
    gd=repo/'.git'
    if gd.is_file():
        ref=gd.read_text().strip()
        gd=Path(ref.split('gitdir: ',1)[1]);gd=gd if gd.is_absolute() else (repo/gd).resolve()
    head=(gd/'HEAD').read_text().strip()
    if not head.startswith('ref: '):return head.lower()
    name=head[5:]
    if (gd/name).is_file():return (gd/name).read_text().strip().lower()
    for line in (gd/'packed-refs').read_text().splitlines():
        p=line.split()
        if len(p)==2 and p[1]==name:return p[0].lower()
    raise RuntimeError('No se pudo determinar commit OpenOCR')


def load_checkpoint(torch,path,expected):
    if digest(path)!=expected:raise RuntimeError('SHA del checkpoint diferente del oficial auditado')
    try: blob=torch.load(path,map_location='cpu',weights_only=True)
    except Exception:
        # Only unpickle after verifying exact pinned official SHA256.
        blob=torch.load(path,map_location='cpu',weights_only=False)
    state=blob.get('state_dict',blob)
    if not isinstance(state,dict):raise TypeError('Checkpoint sin state_dict')
    return state


def load_model():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA no disponible')
    torch.manual_seed(42);torch.set_num_threads(2)
    os.chdir(OPENOCR);sys.path.insert(0,str(OPENOCR))
    from tools.engine.config import Config
    from tools.infer_rec import OpenRecognizer
    config=Config(str(CONFIG)).cfg
    arch=config['Architecture']
    dec=arch['Decoder']
    assert arch['algorithm']=='BGPD' and arch['Encoder']['name']=='SVTRv2LNConvTwo33'
    assert arch['Encoder']['dims']==[96,192,384]
    assert dec['name']=='GTCDecoder' and dec['infer_gtc'] is True
    assert dec['gtc_decoder']['name']=='SMTRDecoder' and dec['ctc_decoder']['name']=='RCTCDecoder'
    assert config['PostProcess']['name']=='GTCLabelDecode'
    dictionary=Path(config['Global']['character_dict_path'])
    if not dictionary.is_absolute():dictionary=(OPENOCR/dictionary).resolve()
    if not dictionary.is_file():raise FileNotFoundError(dictionary)
    config['Global']['character_dict_path']=str(dictionary)
    config['PostProcess']['only_gtc']=True
    config['Global']['pretrained_model']=None
    config['Global']['checkpoints']=None
    config['Global']['device']='gpu'
    recog=OpenRecognizer(config=config,mode='server',backend='torch',use_gpu='true')
    recog.model.load_state_dict(load_checkpoint(torch,WEIGHTS,EXPECTED_SHA),strict=True)
    recog.model.eval()
    matches=[(n,m) for n,m in recog.model.named_modules() if m.__class__.__name__=='SMTRDecoder']
    if len(matches)!=1:raise RuntimeError(f'Se esperaba 1 SMTRDecoder, encontrado: {[m[0] for m in matches]}')
    return recog, matches[0], torch


def get_text(result):
    if not isinstance(result,dict) or 'text' not in result:
        raise RuntimeError(f'Salida OpenOCR inesperada: {type(result)}, {str(result)[:200]}')
    return str(result['text'])


def full_inference(recog, smtr, torch, baseline_rows, v17):
    """Reproduce los 735 ejemplos y sus lotes historicos.

    La inferencia OpenOCR depende del maximo ancho de cada lote, porque
    aplica padding hasta el maximo. Por eso no podemos filtrar y reordenar
    antes de inferir: el GT V17 se aplica DESPUES.

    Las salidas SMTR se capturan en la misma llamada/batch usada para predecir;
    una segunda inferencia con batch_num=1 podria cambiar las probabilidades.
    """
    if len(baseline_rows) != 735:
        raise ValueError('Se requieren los 735 registros completos del baseline')
    paths = [pathkey(r['image_path']) for r in baseline_rows]
    if len(set(paths)) != 735 or not set(v17).issubset(paths):
        raise ValueError('El orden historico contiene duplicados o falta GT V17')
    captured = []
    def hook(_module, _inp, output):
        if not torch.is_tensor(output) or output.ndim != 3:
            raise RuntimeError('SMTRDecoder no devuelve probabilidades [B,T,V]')
        captured.append(output.detach().float().cpu())
    with tempfile.TemporaryDirectory(prefix='svtrv2_gtc_original_735_',dir=OUT) as td:
        root=Path(td)
        staged=root/'all';staged.mkdir()
        warm=root/'warmup';warm.mkdir()
        filename_to_path={}
        for idx,rel in enumerate(paths):
            original=IMAGE_ROOT/rel
            if not original.is_file():raise FileNotFoundError(original)
            # Mismo esquema de staging que los scripts de baseline previos.
            filename=f'{idx:04d}{original.suffix.lower()}'
            (staged/filename).symlink_to(original)
            filename_to_path[idx]=rel
            if idx<BATCH_SIZE:(warm/filename).symlink_to(original)
        # El baseline oficial realizaba dos calentamientos antes de registrar.
        with torch.inference_mode():
            for _ in range(2):
                warm_outputs=recog(img_path=str(warm),batch_num=BATCH_SIZE)
                if len(warm_outputs)!=BATCH_SIZE:
                    raise RuntimeError('Calentamiento incompleto')
            torch.cuda.synchronize()
        handle=smtr.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                output=recog(img_path=str(staged),batch_num=BATCH_SIZE)
                torch.cuda.synchronize()
        finally:
            handle.remove()
    if len(output)!=735:
        raise RuntimeError(f'Predicciones incompletas: {len(output)}/735')
    if len(captured)!=(735+BATCH_SIZE-1)//BATCH_SIZE:
        raise RuntimeError(f'Capturas SMTR: {len(captured)}, se esperaban {(735+BATCH_SIZE-1)//BATCH_SIZE}')
    flattened=[]
    for i,batch in enumerate(captured):
        expected=min(BATCH_SIZE,735-i*BATCH_SIZE)
        if batch.shape[0]!=expected:
            raise RuntimeError(f'Captura de batch {i}: {batch.shape[0]} frente a {expected}')
        if not torch.isfinite(batch).all():
            raise RuntimeError('Probabilidades GTC no finitas')
        if batch.min().item()< -1e-5 or batch.max().item()>1.00001:
            raise RuntimeError('Salida GTC fuera de [0,1]')
        if (batch.sum(-1)-1).abs().max().item()>1e-3:
            raise RuntimeError('Salida SMTR no normalizada como probabilidades')
        flattened.extend(batch[j] for j in range(batch.shape[0]))
    mapped={}; traces={}; seen=set()
    for index,(rec,prob) in enumerate(zip(output,flattened)):
        if not rec.get('file'):
            raise RuntimeError('OpenRecognizer no devuelve ruta por imagen; no se puede validar correspondencia')
        stem=Path(str(rec['file'])).stem
        if not stem.isdecimal():
            raise RuntimeError(f'Archivo de salida no identificable: {rec["file"]}')
        idx=int(stem)
        if idx!=index:
            raise RuntimeError(f'Orden de salidas inesperado: indice {idx} en posicion {index}')
        if idx in seen: raise RuntimeError('Prediccion duplicada')
        seen.add(idx)
        rel=filename_to_path[idx]
        if rel in v17:
            mapped[rel]=rec
            traces[rel]=prob
    if set(mapped)!=set(v17) or set(traces)!=set(v17):
        raise RuntimeError('Predicciones y capturas no cubren ELPD V17')
    return mapped, traces


def tokens_from_probabilities(torch, a):
    """Extrae tokens sin ejecutar otra vez el modelo ni cambiar la composicion de batch."""
    if a.ndim!=2:raise ValueError(f'Probabilidades [T,V] requeridas: {tuple(a.shape)}')
    toks=[]
    for t,p in enumerate(a):
        top_p, ids=torch.topk(p,2)
        entropy=float(-(p*p.clamp_min(1e-12).log()).sum())
        toks.append(dict(step=t,top_id=int(ids[0]),top_p=float(top_p[0]),
                         top2_id=int(ids[1]),margin=float(top_p[0]-top_p[1]),
                         p_eos=float(p[0]),entropia=entropy,is_eos=int(ids[0]==0)))
    return toks


def make_contact(rows,path):
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.load_default()
    W,H=1000,118
    canvas=Image.new('RGB',(W,len(rows)*H+40),'white');d=ImageDraw.Draw(canvas)
    d.text((16,12),'SVTRv2-Small - GTC / ELPD V17 (imagenes originales)',fill=(18,44,74),font=font)
    for i,r in enumerate(rows):
        y=i*H+40
        with Image.open(IMAGE_ROOT/r['image_path']) as im:
            im=im.convert('RGB')
            im.thumbnail((400,100))
            canvas.paste(im,(12,y+5+(100-im.height)//2))
        correct=r['pred']==r['gt']
        d.text((435,y+12),r['id']+' | '+r['grupo']+' | '+r['nivel'],fill=(18,44,74),font=font)
        d.text((435,y+37),'GT: '+r['gt'],fill=(20,20,20),font=font)
        d.text((435,y+62),'GTC: '+r['pred'],fill=(23,125,65) if correct else (180,50,45),font=font)
    path.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path,optimize=True)


def main():
    t0=time.perf_counter()
    print('=== GVIS / SVTRv2-Small / DIAGNOSTICO GTC/SMTR ===',flush=True)
    if OUT.exists() and any(OUT.iterdir()):raise FileExistsError(f'Carpeta salida ya contiene datos: {OUT}')
    if ZIP.exists():raise FileExistsError(f'ZIP de salida ya existe: {ZIP}')
    if not OPENOCR.is_dir():raise FileNotFoundError(OPENOCR)
    if git_commit(OPENOCR)!=EXPECTED_COMMIT:raise RuntimeError('Version de OpenOCR diferente a la usada en baselines')
    for p in (CONFIG,WEIGHTS,V17,BASELINE):
        if not p.is_file():raise FileNotFoundError(p)
    v17=by_path(read_csv(V17,['image_path','ground_truth','prediction_normalized'],733))
    base_rows=read_csv(BASELINE,['image_path','prediction_normalized'],735)
    base=by_path(base_rows)
    if len([r for r in v17.values() if normalize(r['ground_truth'])==normalize(r['prediction_normalized'])])!=517:
        raise ValueError('La fuente V17 no reproduce los 517 aciertos PARSeq esperados')
    if any(not (IMAGE_ROOT/k).is_file() for k in v17):raise FileNotFoundError('Faltan imagenes ELPD')
    if not set(v17).issubset(base):raise ValueError('Las 733 rutas V17 no estan en la baseline de SVTRv2')
    if not set(p for _,p,_,_ in COHORT).issubset(v17):raise ValueError('Cohorte alemana fuera de V17')
    OUT.mkdir(parents=True,exist_ok=True)
    print('[DATOS] 733 GT V17; 27 casos alemanes auditados, incluyendo provisionales',flush=True)
    recog,(module_name,smtr),torch=load_model()
    print('[MODELO] '+str(torch.cuda.get_device_name(0))+' | modulo GTC: '+module_name,flush=True)
    print('[CONFIG] GTCDecoder infer_gtc=True; SMTRDecoder; EOS id=0; NO CTC blank',flush=True)
    print('[REPRODUCCION] Reutilizando las 735 imagenes y los lotes del baseline original',flush=True)
    full, trace_map=full_inference(recog,smtr,torch,base_rows,v17)
    rows=[];counts=Counter();mismatch=[]
    for path in sorted(v17):
        gt=normalize(v17[path]['ground_truth'])
        raw=get_text(full[path]); pred=normalize(raw)
        original=normalize(base[path]['prediction_normalized'])
        if pred!=original:mismatch.append(dict(image_path=path,baseline=original,reproducida=pred))
        typ=error_type(gt,pred)
        counts[typ]+=1
        rows.append(dict(image_path=path,gt_v17=gt,prediccion_raw=raw,prediccion_gtc=pred,
                         prediccion_historica=original,coincide_baseline=int(pred==original),
                         error_tipo=typ,exact_match=int(pred==gt),distancia_edicion=edit_distance(gt,pred),
                         gt_length=len(gt),pred_length=len(pred),
                         insercion_indice_unico=insertion_index(gt,pred)))
    write_csv(OUT/'predicciones_gtc_v17.csv',rows,
              ['image_path','gt_v17','prediccion_raw','prediccion_gtc','prediccion_historica',
               'coincide_baseline','error_tipo','exact_match','distancia_edicion','gt_length',
               'pred_length','insercion_indice_unico'])
    write_csv(OUT/'discrepancias_baseline.csv',mismatch,['image_path','baseline','reproducida'])
    print('[BASELINE] Coincidencia predicciones originales: '+str(733-len(mismatch))+'/733',flush=True)
    if mismatch:
        raise RuntimeError('El baseline GTC no se reproduce completamente: revisar discrepancias_baseline.csv antes de interpretar.')
    print('[ERRORES] '+str(dict(counts)),flush=True)
    print('[TRAZAS] Extrayendo probabilidades de los 27 casos alemanes',flush=True)
    traces=[];cohort=[]
    for id_,path,grupo,nivel in COHORT:
        raw=get_text(full[path]); pred=normalize(raw)
        tokens=tokens_from_probabilities(torch,trace_map[path])
        gt=normalize(v17[path]['ground_truth'])
        first_eos=next((x['step'] for x in tokens if x['is_eos']),None)
        pre_eos=[x for x in tokens if first_eos is None or x['step']<first_eos]
        coh=dict(id=id_,image_path=path,grupo=grupo,nivel=nivel,gt=gt,pred=pred,
                 error_tipo=error_type(gt,pred),pasos_logit=len(tokens),first_eos=first_eos,
                 confianza_mediana_pre_eos=round(__import__('statistics').median(x['top_p'] for x in pre_eos),6) if pre_eos else None,
                 exact_match=int(gt==pred))
        cohort.append(coh)
        ix=insertion_index(gt,pred)
        for tok in tokens:
            traces.append(dict(id=id_,image_path=path,grupo=grupo,nivel=nivel,
                              gt=gt,pred=pred,insercion_indice_unico=ix,
                              es_posicion_insercion=int(ix is not None and tok['step']==ix),**tok))
        print(f'[ALEMANIA] {id_} GT={gt} GTC={pred} tipo={coh["error_tipo"]}',flush=True)
    write_csv(OUT/'cohorte_alemana_gtc.csv',cohort,['id','image_path','grupo','nivel','gt','pred','error_tipo',
              'pasos_logit','first_eos','confianza_mediana_pre_eos','exact_match'])
    write_csv(OUT/'tokens_gtc_alemania.csv',traces,['id','image_path','grupo','nivel','gt','pred',
              'insercion_indice_unico','es_posicion_insercion','step','top_id','top_p','top2_id',
              'margin','p_eos','entropia','is_eos'])
    make_contact([r for r in cohort if r['nivel']=='confirmado'],OUT/'visuales'/'cohorte_alemana_gtc.png')
    totalchars=sum(r['gt_length'] for r in rows)
    edits=sum(r['distancia_edicion'] for r in rows)
    em=sum(r['exact_match'] for r in rows)
    stats={
      'dataset':'ELPD V17, GT verificado','n_imagenes':733,
      'correctas':em,'EM_pct':round(100*em/733,4),'CER_pct':round(100*edits/totalchars,4),
      'tipos_error':dict(counts),'reproduccion_baseline':733-len(mismatch),
      'cohorte_alemana_confirmada':{
         'inserciones':sum(r['grupo']=='insercion_interna' and r['nivel']=='confirmado' for r in cohort),
         'controles':sum(r['grupo']=='control' and r['nivel']=='confirmado' for r in cohort)},
      'gtc_decoder':'SMTRDecoder; decoder GTC, NO alineamiento CTC',
      'siguiente_hipotesis':'Comparar rama GTC con RCTCDecoder sin nuevos pesos ni cambios de imagen',
      'pesos_modificados':False,'imagenes_modificadas':False,'reentrenamiento':False,
      'sha256':{'weights':EXPECTED_SHA,'config':digest(CONFIG),'V17':digest(V17),'baseline':digest(BASELINE)},
      'openocr_commit':EXPECTED_COMMIT,'runtime_seconds':round(time.perf_counter()-t0,2)
    }
    (OUT/'resumen.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    doc=[
      '# SVTRv2-Small: diagnostico inicial del decoder GTC en ELPD V17','',
      '## Protocolo','',
      '- Modelo y pesos originales, checkpoint oficial fijado por SHA256.',
      '- Arquitectura utilizada por el baseline: **GTCDecoder(infer_gtc=True) + SMTRDecoder**.',
      '- La salida GTC no se interpreta como alineamiento CTC ni su token EOS como blank.',
      '- Se reproducen las 735 imagenes completas y los mismos lotes del baseline original; luego se filtran 733 GT V17.',
      '- Trazas GTC capturadas de la misma inferencia y con la misma composicion de lotes, sin segundas inferencias individuales.',
      '- Trazas en 5 casos de insercion alemana + 20 controles confirmados + 2 provisionales.',
      '- Sin entrenamiento ni modificacion de pesos, imagenes o anotaciones.','',
      '## Resultados','',
      f'- EM GTC: {stats["EM_pct"]:.2f} % ({em}/733).',
      f'- CER GTC: {stats["CER_pct"]:.2f} % ({edits}/{totalchars}).',
      f'- Predicciones identicas al baseline: {stats["reproduccion_baseline"]}/733.',
      '- Tipos de resultado (definicion por subsecuencia exacta, despues de normalizar):',
    ]
    doc += [f'  - {k}: {v}' for k,v in sorted(counts.items())]
    doc+=['','## Casos alemanes','', '| ID | GT | GTC | Tipo de resultado |','|---|---|---|---|']
    doc +=[f'| {r["id"]} | {r["gt"]} | {r["pred"]} | {r["error_tipo"]} |' for r in cohort if r['grupo']=='insercion_interna']
    doc +=['','## Limitaciones','',
         '- En los casos con letras repetidas, la posicion de insercion puede ser ambigua.',
         '- Las probabilidades del decoder son observaciones, no evidencia causal.',
         '- La rama CTC/RCTC aun NO se ha evaluado en este experimento: no inferir resultados sobre blank.',
         '- Cohorte alemana pequena; no usarla para demostrar generalizacion.',
         '- ELPD V17 se ha utilizado repetidamente durante el desarrollo; el estudio es exploratorio.',
         '','## Proximo paso','',
         'Comparar las ramas GTC (SMTR) y CTC (RCTC) del mismo checkpoint con el mismo conjunto.',
         'Si la rama CTC evita inserciones que GTC introduce, diagnosticar los alineamientos y probabilidades de blank.',
         'Si no, investigar intervenciones internas de la decodificacion GTC.',
         ]
    (OUT/'informe.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')
    with (OUT/'SHA256SUMS.txt').open('w',encoding='utf-8') as f:
        for x in sorted(OUT.rglob('*')):
            if x.is_file() and x.name!='SHA256SUMS.txt':
                f.write(digest(x)+'  '+str(x.relative_to(OUT))+'\n')
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,arcname=str(OUT.name+'/'+str(p.relative_to(OUT))))
    print('[FIN] EM %.2f%% · CER %.2f%%'%(stats['EM_pct'],stats['CER_pct']),flush=True)
    print('[ZIP] '+str(ZIP),flush=True)

if __name__=='__main__':
    main()
