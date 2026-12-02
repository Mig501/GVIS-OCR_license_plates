#!/usr/bin/env python3
"""SVTRv2-Small: diagnostico de logits, blank y alineamientos RCTC.

Ruta: scripts/analysis/svtrv2/analyze_svtrv2_small_rctc_blank_alignment.py
Task: GVIS: Ejecutar en GPU (sin argumentos).

El checkpoint oficial, las imagenes, GT, pesos y predicciones NO se modifican.
Se reproduce el baseline GTC historico en ELPD con sus 735 entradas y lotes de 8;
se captura RCTC desde la misma memoria del encoder. En LRLPR-26 se usa el
manifiesto val de 10k HR. Se verifican AMBAS predicciones contra los informes
anteriores, antes de atribuir emisiones CTC a inserciones.

Dependencias locales (misma carpeta):
  analyze_svtrv2_small_gtc_decoder.py
  evaluate_svtrv2_small_gtc_rctc_lrlpr26.py
No usa datos del test reservado de LRLPR-26.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import statistics
import tempfile
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import evaluate_svtrv2_small_gtc_rctc_lrlpr26 as external

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
OUT = PROJECT / 'results/analysis/SVTRv2/diagnostico_rctc_blank_inserciones'
ZIP = OUT.parent / 'SVTRv2_Small_Diagnostico_RCTC_Blank_Inserciones.zip'
ELPD_REFERENCE = PROJECT / 'results/analysis/SVTRv2/ELPD/comparacion_ramas_gtc_rctc/predicciones_gtc_rctc_v17.csv'
LRLPR_REFERENCE = PROJECT / 'results/analysis/SVTRv2/LRLPR-26/evaluacion_externa_gtc_rctc/predicciones_gtc_rctc.csv'
EXPECTED_ELPD = 733
EXPECTED_LRLPR = 10000
BATCH = 8


def pct(n, d):
    return round(100.0 * n / d, 4) if d else 0.0


def med(values):
    return round(statistics.median(values), 6) if values else None


def safe_ascii(ch):
    return len(ch) == 1 and (('A' <= ch <= 'Z') or ('0' <= ch <= '9'))


def unique_insertion_positions(gt, pred):
    """Inserciones respecto al GT, solo si existe UNA alineacion de subsecuencia.

    Devuelve (indices insertados, num_alineaciones_truncado_a_2).
    NO es un modelo de atribucion causal visual.
    """
    if len(pred) <= len(gt):
        return None, 0

    @lru_cache(None)
    def suffix(i, j):
        if i == len(gt):
            return 1
        if j == len(pred):
            return 0
        count = suffix(i, j+1)
        if gt[i] == pred[j]:
            count += suffix(i+1, j+1)
        return min(2, count)

    count = suffix(0, 0)
    if count != 1:
        return None, count
    i = j = 0
    matched = set()
    while i < len(gt):
        if j >= len(pred):
            raise AssertionError('Alineamiento unico inconsistente')
        if gt[i] == pred[j] and suffix(i+1, j+1):
            # Como hay un unico camino, saltar pred[j] no puede ser valido.
            if suffix(i, j+1):
                raise AssertionError('Multiples alineamientos detectados indebidamente')
            matched.add(j)
            i += 1
        j += 1
    insertions = sorted(set(range(len(pred))) - matched)
    if not insertions:
        raise AssertionError('Alineamiento con longitud positiva sin inserciones')
    return insertions, 1


def insertion_position(i, n):
    if i == 0:
        return 'inicial'
    if i == n - 1:
        return 'final'
    return 'interna'


def read_references():
    v17 = base.by_path(base.read_csv(base.V17,
                                    ['image_path', 'ground_truth', 'prediction_normalized'], EXPECTED_ELPD))
    historical = base.read_csv(base.BASELINE, ['image_path', 'prediction_normalized'], 735)
    historical_map = base.by_path(historical)
    elpd_ref = base.by_path(base.read_csv(ELPD_REFERENCE,
        ['image_path', 'gt_v17', 'gtc', 'rctc', 'rctc_raw'], EXPECTED_ELPD))
    if set(elpd_ref) != set(v17) or not set(v17).issubset(historical_map):
        raise RuntimeError('ELPD: referencias completas V17/baseline GTC/RCTC no coinciden')
    for key, r in elpd_ref.items():
        if base.normalize(r['gt_v17']) != base.normalize(v17[key]['ground_truth']):
            raise RuntimeError(f'GT ELPD V17 diferente: {key}')
        if base.normalize(historical_map[key]['prediction_normalized']) != r['gtc']:
            raise RuntimeError(f'GTC historico diferente: {key}')
    lrlpr_rows = external.load_manifest()  # 10000 HR val, 2000 tracks validados
    lrlpr_ref_rows = base.read_csv(LRLPR_REFERENCE,
        ['image_path', 'gt', 'gtc', 'rctc', 'rctc_raw', 'track_id'], EXPECTED_LRLPR)
    lrlpr_ref = {r['image_path']: r for r in lrlpr_ref_rows}
    if len(lrlpr_ref) != EXPECTED_LRLPR:
        raise RuntimeError('LRLPR: rutas duplicadas en referencia RCTC')
    for r in lrlpr_rows:
        old = lrlpr_ref.get(r['image_path'])
        if old is None or old['gt'] != r['_gt'] or old['track_id'] != r['_track']:
            raise RuntimeError(f'LRLPR: fuente GT/track distinta de la evaluacion anterior: {r["image_path"]}')
    return v17, historical, elpd_ref, lrlpr_rows, lrlpr_ref


def load_ctc_decoder_and_modules(recog):
    from tools.engine.config import Config
    from openrec.postprocess.ctc_postprocess import CTCLabelDecode
    config = Config(str(base.CONFIG)).cfg
    charpath = Path(config['Global']['character_dict_path'])
    if not charpath.is_absolute():
        charpath = (base.OPENOCR / charpath).resolve()
    if not charpath.is_file():
        raise FileNotFoundError(charpath)
    decoder = CTCLabelDecode(character_dict_path=str(charpath),
                             use_space_char=bool(config['Global'].get('use_space_char', False)))
    if decoder.character[0] != 'blank':
        raise RuntimeError('La clase 0 no es blank; no se puede analizar')
    gtc_mods = [(n,m) for n,m in recog.model.named_modules() if m.__class__.__name__=='GTCDecoder']
    ctc_mods = [(n,m) for n,m in recog.model.named_modules() if m.__class__.__name__=='RCTCDecoder']
    if len(gtc_mods)!=1 or len(ctc_mods)!=1:
        raise RuntimeError('Modulos GTC/RCTC ambiguos')
    _,gtc = gtc_mods[0]
    _,rctc = ctc_mods[0]
    if not hasattr(rctc, 'fc'):
        raise RuntimeError('RCTCDecoder.fc ausente; no se pueden captar logits originales')
    return gtc, rctc, decoder


class CTCCapture:
    """Hook observacional sobre GTC; RCTC lee su misma entrada, sin alterarla.

    Captura directamente el tensor pre-softmax de RCTC.fc y el resultado softmax.
    """
    def __init__(self, gtc, rctc, decoder, torch):
        self.gtc=gtc;self.rctc=rctc;self.decoder=decoder;self.torch=torch
        self.prob_batches=[];self.logit_batches=[];self.texts=[]
        self._active_logits=[]
        # GTCDecoder puede ejecutar RCTC.fc durante su forward normal ANTES
        # de que se invoque el hook observacional de GTC. Ese forward ya es
        # parte del baseline y no debe dejar logits sin asociar a nuestra
        # invocacion explicita de RCTC.
        self._capture_active=False
        self._ignored_original_fc=0
        self._handle_gtc=None;self._handle_fc=None

    def _fc(self, _module, _inputs, logits):
        if not self._capture_active:
            # Forward original de GTC/RCTC: no pertenece a la captura dirigida.
            self._ignored_original_fc+=1
            return
        if not self.torch.is_tensor(logits) or logits.ndim != 3:
            raise RuntimeError('RCTC.fc no devuelve logits [B,T,V]')
        self._active_logits.append(logits.detach().float().cpu())

    def _capture(self, _module, args, _output):
        if not args or not self.torch.is_tensor(args[0]) or args[0].ndim != 4:
            raise RuntimeError('GTCDecoder no recibe mapa visual [B,C,H,W]')
        if self._capture_active or self._active_logits:
            raise RuntimeError('Captura RCTC reentrante o con logits pendientes')
        visual=args[0]
        if not bool(self.torch.isfinite(visual).all()):
            raise RuntimeError('Mapa visual con NaN/Inf')
        # Capturar SOLO los logits de esta llamada a RCTC, y restablecer
        # el estado aunque el decoder lance una excepcion.
        self._capture_active=True
        try:
            p=self.rctc(visual)
        finally:
            self._capture_active=False
        if not self.torch.is_tensor(p) or p.ndim!=3 or p.shape[0]!=visual.shape[0]:
            raise RuntimeError('Salida RCTC invalida')
        if len(self._active_logits)!=1:
            raise RuntimeError('El clasificador RCTC.fc no se ejecuto exactamente una vez en la captura')
        logits=self._active_logits.pop()
        probs=p.detach().float().cpu()
        if probs.shape!=logits.shape or probs.shape[-1]!=len(self.decoder.character):
            raise RuntimeError('Dimensiones logits/probabilidad/diccionario diferentes')
        if not bool(self.torch.isfinite(probs).all()) or not bool(self.torch.isfinite(logits).all()):
            raise RuntimeError('Logits o probabilidades no finitos')
        if float((self.torch.softmax(logits,-1)-probs).abs().max())>2e-4:
            raise RuntimeError('RCTC softmax no reproduce los logits capturados')
        d=self.decoder(p)
        if len(d)!=p.shape[0]:
            raise RuntimeError('Decodificacion RCTC incompleta')
        self.prob_batches.append(probs)
        self.logit_batches.append(logits)
        self.texts.extend(str(t) for t,_conf in d)

    def __enter__(self):
        self.rctc.eval()
        self._handle_fc=self.rctc.fc.register_forward_hook(self._fc)
        self._handle_gtc=self.gtc.register_forward_hook(self._capture)
        return self

    def __exit__(self, *_):
        self._handle_gtc.remove();self._handle_fc.remove()
        if self._capture_active or self._active_logits:
            raise RuntimeError('Captura RCTC finalizada con logits pendientes')

    def flatten(self, n, batch_size):
        expected_batches=(n+batch_size-1)//batch_size
        if len(self.prob_batches)!=expected_batches or len(self.logit_batches)!=expected_batches or len(self.texts)!=n:
            raise RuntimeError(f'Capturas insuficientes: {len(self.prob_batches)}/{expected_batches} lotes; textos {len(self.texts)}/{n}')
        pp=[];ll=[]
        for i,(p,l) in enumerate(zip(self.prob_batches,self.logit_batches)):
            target=min(batch_size,n-i*batch_size)
            if p.shape[0]!=target or l.shape[0]!=target:
                raise RuntimeError(f'Lote RCTC {i} diferente: {p.shape[0]} y {l.shape[0]}; esperado {target}')
            pp.extend(p.unbind(0));ll.extend(l.unbind(0))
        return pp,ll,self.texts


def run_elpd(recog, smtr, gtc, rctc, decoder, torch, v17, historical):
    prev_out=base.OUT
    base.OUT=OUT
    try:
        with CTCCapture(gtc,rctc,decoder,torch) as capture:
            # El helper hace warmup ANTES de instalar su hook SMTR; nuestro hook
            # de GTC SI recibe los warmups. Excluirlos despues.
            gtc_map,_smtr_traces=base.full_inference(recog,smtr,torch,historical,v17)
        if len(capture.prob_batches)!=2+(735+BATCH-1)//BATCH:
            raise RuntimeError('ELPD: no se reconocen exactamente los dos lotes warmup')
        # Se excluyen dos calentamientos de 8 imagenes.
        if capture.prob_batches[0].shape[0]!=BATCH or capture.prob_batches[1].shape[0]!=BATCH:
            raise RuntimeError('ELPD: tamaño inesperado de calentamiento')
        del capture.prob_batches[:2];del capture.logit_batches[:2];del capture.texts[:2*BATCH]
        probs,logits,texts=capture.flatten(735,BATCH)
        mapped={}
        for i,row in enumerate(historical):
            key=base.pathkey(row['image_path'])
            if key not in v17:
                continue
            mapped[key]=(base.get_text(gtc_map[key]), texts[i], probs[i], logits[i])
        if len(mapped)!=EXPECTED_ELPD:
            raise RuntimeError('ELPD: faltan trazas RCTC verificadas')
        return mapped
    finally:
        base.OUT=prev_out


def run_lrlpr(recog, gtc, rctc, decoder, torch, manifest):
    with tempfile.TemporaryDirectory(prefix='svtrv2_rctc_diag_lrlpr_',dir=OUT) as tmp:
        root=Path(tmp)
        stage=root/'all';stage.mkdir()
        warm=root/'warmup';warm.mkdir()
        for i,row in enumerate(manifest):
            source=Path(row['_absolute'])
            name=f'{i:05d}{source.suffix.lower()}'
            (stage/name).symlink_to(source)
            if i<BATCH:
                (warm/name).symlink_to(source)
        with torch.inference_mode():
            for _ in range(2):
                out=recog(img_path=str(warm),batch_num=BATCH)
                if len(out)!=BATCH:
                    raise RuntimeError('LRLPR: calentamiento GTC incompleto')
            torch.cuda.synchronize()
        start=time.perf_counter()
        with CTCCapture(gtc,rctc,decoder,torch) as capture:
            with torch.inference_mode():
                gtc_outputs=recog(img_path=str(stage),batch_num=BATCH)
                torch.cuda.synchronize()
        probs,logits,texts=capture.flatten(EXPECTED_LRLPR,BATCH)
        if len(gtc_outputs)!=EXPECTED_LRLPR:
            raise RuntimeError('LRLPR: no se procesaron 10000 imagenes')
        mapped={}
        for i,row in enumerate(manifest):
            record=gtc_outputs[i]
            source=record.get('file') if isinstance(record,dict) else None
            if source is None or not Path(str(source)).stem.isdecimal() or int(Path(str(source)).stem)!=i:
                raise RuntimeError(f'LRLPR: orden de inferencia diferente en imagen {i}: {source}')
            mapped[row['image_path']]=(base.get_text(record),texts[i],probs[i],logits[i])
        print(f'[LRLPR] 10000 pares GTC/RCTC reproducidos en {time.perf_counter()-start:.1f} s',flush=True)
        return mapped


def get_runs(prob, logits, characters, torch):
    """Cada racha argmax no-blank emite UN token CTC en greedy decoding."""
    if prob.ndim!=2 or prob.shape!=logits.shape:
        raise ValueError('Matriz RCTC [T,V] y logits no coinciden')
    ids=prob.argmax(-1).tolist()
    runs=[]
    j=0
    while j<len(ids):
        k=j+1
        while k<len(ids) and ids[k]==ids[j]:
            k+=1
        idx=ids[j]
        if idx!=0:
            peak=max(range(j,k),key=lambda t:float(prob[t,idx]))
            vec=prob[peak];z=logits[peak]
            top_p, top_ids=torch.topk(vec,2)
            char=characters[idx]
            norm=base.normalize(char)
            if len(norm)>1:
                raise ValueError('Clase del diccionario genera varios caracteres normalizados')
            runs.append({
                'char_raw':char,'char_norm':norm,
                't_inicio':j,'t_fin':k-1,'t_pico':peak,
                'longitud_racha':k-j,'T':len(ids),'t_relativo':round((peak+.5)/len(ids),6),
                'p_char':round(float(vec[idx]),8),
                'p_blank':round(float(vec[0]),8),
                'logit_char_menos_blank':round(float(z[idx]-z[0]),7),
                'margen_top2':round(float(top_p[0]-top_p[1]),8),
                'segundo_char':characters[int(top_ids[1])],
                'entropia':round(float(-(vec*vec.clamp_min(1e-12).log()).sum()),7),
            })
        j=k
    raw=''.join(r['char_raw'] for r in runs)
    if base.normalize(raw)!=''.join(r['char_norm'] for r in runs):
        raise RuntimeError('Colapso CTC normalizado inconsistente')
    return runs,raw


def summarize_tokens(emissions, pairs, dataset):
    groups={
        'insercion_atribuible':[r for r in emissions if r['clase']=='insercion_atribuible'],
        'correcto_en_matricula_exacta':[r for r in emissions if r['clase']=='correcto_en_matricula_exacta'],
        'token_de_omision':[r for r in emissions if r['clase']=='token_de_omision'],
    }
    rows=[]
    for group, items in groups.items():
        d={'dataset':dataset,'grupo':group,'n_emisiones':len(items), 'n_imagenes':len(set(r['image_path'] for r in items))}
        for field in ('p_char','p_blank','logit_char_menos_blank','entropia','margen_top2','longitud_racha'):
            d['mediana_'+field]=med([float(r[field]) for r in items])
        rows.append(d)
    d={'dataset':dataset,'grupo':'diferencia_insercion_menos_vecinos',
       'n_emisiones':len(pairs),'n_imagenes':len(set(r['image_path'] for r in pairs))}
    for field in ('p_char','p_blank','logit_char_menos_blank','entropia','margen_top2'):
        d['mediana_'+field]=med([float(r['delta_'+field]) for r in pairs])
    d['mediana_longitud_racha']=None
    rows.append(d)
    return rows


def plot_reports(summary_rows, paired_rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    for dataset in ('ELPD','LRLPR-26'):
        rows=[r for r in summary_rows if r['dataset']==dataset and r['grupo'] in ('insercion_atribuible','correcto_en_matricula_exacta','token_de_omision')]
        labels={'insercion_atribuible':'Inserción (única)',
                'correcto_en_matricula_exacta':'Token correcto',
                'token_de_omision':'Sec. con omisión'}
        fig,ax=plt.subplots(figsize=(8,4.2))
        for xkey, label in [('mediana_p_blank','p(blank)'),('mediana_p_char','p(carácter)')]:
            vals=[r.get(xkey) or 0.0 for r in rows]
            offset=-.19 if xkey=='mediana_p_blank' else .19
            ax.bar([i+offset for i in range(len(rows))],vals,width=.37,label=label)
        ax.set_xticks(range(len(rows)),[labels[r['grupo']] + f'\n(n={r["n_emisiones"]})' for r in rows])
        ax.set_ylim(0,1.05);ax.set_ylabel('Mediana de probabilidad en el pico CTC')
        ax.set_title('SVTRv2-Small · '+dataset+' · diagnóstico de tokens RCTC')
        ax.legend();fig.tight_layout();fig.savefig(out/('probabilidades_'+dataset.replace('-','_')+'.png'),dpi=165);plt.close(fig)
    for dataset in ('ELPD','LRLPR-26'):
        rows=[r for r in paired_rows if r['dataset']==dataset]
        if not rows:continue
        fig,ax=plt.subplots(figsize=(7,4.3))
        ys=[r['delta_logit_char_menos_blank'] for r in rows]
        ax.hist(ys,bins=min(35,max(6,int(len(ys)**.5))),edgecolor='white')
        ax.axvline(0,linestyle='--',linewidth=1)
        ax.set_title('Diferencia entre inserción y vecinos · '+dataset)
        ax.set_xlabel('Delta margen logit carácter − blank (insertado − vecinos)')
        ax.set_ylabel('Inserciones inequívocas')
        fig.tight_layout();fig.savefig(out/('deltas_vecinos_'+dataset.replace('-','_')+'.png'),dpi=165);plt.close(fig)


def plot_german_curves(examples, characters, dest):
    """Curvas de p(blank) y p(token greedy) en las 5 imagenes alemanas.

    Son graficos de analisis, no alteran las imagenes de entrada.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    german={p:ident for ident,p,group,nivel in base.COHORT
            if group=='insercion_interna' and nivel=='confirmado'}
    for ds,path,gt,pred,prob,kind in examples:
        if ds!='ELPD' or path not in german:continue
        idx=prob.argmax(-1)
        peak=prob.gather(1,idx[:,None]).squeeze(1)
        blank=prob[:,0]
        xs=list(range(prob.shape[0]))
        fig,ax=plt.subplots(figsize=(11,3.8))
        ax.plot(xs,blank.numpy(),label='p(blank)')
        ax.plot(xs,peak.numpy(),label='p(clase más probable)')
        for t,token_id in enumerate(idx.tolist()):
            c=characters[token_id]
            if token_id!=0 and (t==0 or token_id!=idx[t-1].item()):
                ax.annotate(c,(t,float(peak[t])),xytext=(0,8),
                            textcoords='offset points',ha='center',fontsize=8)
        ax.set_ylim(-.05,1.08);ax.set_xlabel('Paso temporal RCTC')
        ax.set_ylabel('Probabilidad')
        ax.set_title(f'{german[path]} | GT {gt} | RCTC {pred} | {kind}')
        ax.legend();fig.tight_layout()
        fig.savefig(dest/f'curva_{german[path].replace("-","_")}.png',dpi=150)
        plt.close(fig)


def main():
    started=time.perf_counter()
    print('=== GVIS / SVTRv2-Small / DIAGNOSTICO RCTC: BLANK Y ALINEAMIENTOS ===',flush=True)
    print('[RESTRICCIONES] Sin entrenamiento, pesos fijos, imagenes originales; solo observacion',flush=True)
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'La carpeta ya contiene resultados: {OUT}')
    if ZIP.exists():
        raise FileExistsError(f'ZIP existente: {ZIP}')
    # Comprobar paquetes ANTES de iniciar una inferencia costosa.
    import matplotlib
    matplotlib.use('Agg')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU requerida para reproducir los experimentos originales')
    if base.git_commit(base.OPENOCR)!=base.EXPECTED_COMMIT:
        raise RuntimeError('OpenOCR ha cambiado de commit')
    if base.digest(base.WEIGHTS)!=base.EXPECTED_SHA:
        raise RuntimeError('Checkpoint diferente del oficial auditado')
    for p in (base.CONFIG,base.V17,base.BASELINE,ELPD_REFERENCE,LRLPR_REFERENCE):
        if not p.is_file():raise FileNotFoundError(p)
    v17,historical,elpd_ref,lrlpr_manifest,lrlpr_ref=read_references()
    OUT.mkdir(parents=True,exist_ok=True)
    recog,(_smtr_name,smtr),torch=base.load_model()
    gtc,rctc,decoder=load_ctc_decoder_and_modules(recog)
    print(f'[MODELO] GPU={torch.cuda.get_device_name(0)} | GTC/SMTR y RCTC; blank id=0',flush=True)
    print('[ELPD] Reproduccion 735/735 en lotes historicos, analisis V17 733',flush=True)
    elpd_map=run_elpd(recog,smtr,gtc,rctc,decoder,torch,v17,historical)
    print('[LRLPR] Reproduccion 10000 HR / 2000 tracks',flush=True)
    lrlpr_map=run_lrlpr(recog,gtc,rctc,decoder,torch,lrlpr_manifest)
    print('[VALIDACION] Comparando predicciones con los dos informes anteriores',flush=True)
    # No interpretar trazas si el mismo checkpoint/preprocesamiento no reproduce las salidas.
    datasets=[]
    elpd_paths=sorted(v17)
    for path in elpd_paths:
        raw_gtc,raw_ctc,p,l=elpd_map[path]
        ref=elpd_ref[path]
        gt=base.normalize(v17[path]['ground_truth'])
        if base.normalize(raw_gtc)!=ref['gtc'] or base.normalize(raw_ctc)!=ref['rctc']:
            raise RuntimeError(f'ELPD: GTC o RCTC no coincide con referencia en {path}')
        datasets.append(('ELPD',path,gt,ref['gtc'],ref['rctc'],raw_ctc,p,l,'','',''))
    for row in lrlpr_manifest:
        path=row['image_path']
        raw_gtc,raw_ctc,p,l=lrlpr_map[path]
        ref=lrlpr_ref[path]
        if base.normalize(raw_gtc)!=ref['gtc'] or base.normalize(raw_ctc)!=ref['rctc']:
            raise RuntimeError(f'LRLPR: GTC o RCTC no coincide con referencia en {path}')
        datasets.append(('LRLPR-26',path,row['_gt'],ref['gtc'],ref['rctc'],raw_ctc,p,l,
                         row['_track'],row['_layout'],row['_scenario']))
    print('[BASELINE] Coincidencia exacta GTC+RCTC: ELPD 733/733; LRLPR 10000/10000',flush=True)
    emissions=[];image_rows=[];paired=[];ambiguity=Counter();error_counts=defaultdict(Counter)
    example_probs=[];sample_count=Counter();sample_tracks=set()
    german_paths={p for _,p,_,_ in base.COHORT}
    for i,(dataset,path,gt,gtc,pred,raw_ctc,p,l,track,layout,scenario) in enumerate(datasets,1):
        runs,reconstructed_raw=get_runs(p,l,decoder.character,torch)
        normalized=''.join(r['char_norm'] for r in runs)
        if normalized!=pred or base.normalize(reconstructed_raw)!=pred:
            raise RuntimeError(f'El greedy CTC no reproduce la salida normalizada: {dataset}/{path}: {normalized!r} != {pred!r}')
        kind=base.error_type(gt,pred)
        error_counts[dataset][kind]+=1
        positions,ways=unique_insertion_positions(gt,pred) if kind=='insercion_pura' else (None,0)
        if kind=='insercion_pura':
            ambiguity[(dataset,'unico' if positions is not None else 'ambiguo')]+=1
        image_rows.append({
            'dataset':dataset,'image_path':path,'track_id':track,'scenario':scenario,'formato':layout,
            'gt':gt,'gtc':gtc,'rctc':pred,'rctc_raw':raw_ctc,'tipo_error':kind,
            'longitud_gt':len(gt),'longitud_predicha':len(pred),'pasos_ctc':int(p.shape[0]),
            'emisiones_crudas':len(runs),'emisiones_alfanumericas':sum(bool(r['char_norm']) for r in runs),
            'n_tokens_no_alfanumericos':sum(not r['char_norm'] for r in runs),
            'alineamiento_atribuible':int(positions is not None),
            'indices_insercion_unicos':';'.join(map(str,positions or [])),
        })
        normalized_runs=[]
        for raw_i,r in enumerate(runs):
            rec=dict(r)
            rec.update({'dataset':dataset,'image_path':path,'track_id':track,
                        'scenario':scenario,'formato':layout,'gt':gt,'rctc':pred,
                        'tipo_error':kind,'indice_emision_cruda':raw_i})
            if rec['char_norm']:
                rec['indice_caracter_normalizado']=len(normalized_runs)
                if kind=='correcta':clase='correcto_en_matricula_exacta'
                elif kind=='insercion_pura' and positions is not None:
                    clase=('insercion_atribuible' if len(normalized_runs) in positions
                           else 'vecino_no_insertado')
                elif kind=='insercion_pura':clase='insercion_ambigua'
                elif kind=='omision_pura':clase='token_de_omision'
                else:clase='otro_error'
                normalized_runs.append(rec)
            else:
                rec['indice_caracter_normalizado']=''
                clase='simbolo_ignorado_normalizacion'
            rec['clase']=clase
            emissions.append(rec)
        if len(normalized_runs)!=len(pred):
            raise AssertionError('Emisiones CTC no coinciden con la longitud normalizada')
        if positions is not None:
            for pos in positions:
                src=normalized_runs[pos]
                neighbors=[normalized_runs[j] for j in (pos-1,pos+1) if 0<=j<len(pred) and j not in positions]
                if not neighbors:continue
                entry={'dataset':dataset,'image_path':path,'track_id':track,
                       'gt':gt,'pred':pred,'indice':pos,'posicion':insertion_position(pos,len(pred)),
                       'char_insertado':src['char_norm'],'vecinos':';'.join(r['char_norm'] for r in neighbors)}
                for key in ('p_char','p_blank','logit_char_menos_blank','entropia','margen_top2'):
                    entry['delta_'+key]=round(float(src[key])-statistics.mean(float(r[key]) for r in neighbors),7)
                paired.append(entry)
        # Per-step forensic traces: all 27 German examples and small deterministic
        # one-per-track control selections from LRLPR. No manual spatial ROI.
        take=dataset=='ELPD' and path in german_paths
        if dataset=='LRLPR-26':
            category='insercion' if kind=='insercion_pura' else 'correcta' if kind=='correcta' else 'omision' if kind=='omision_pura' else 'otro'
            sk=(scenario,layout,category)
            if sample_count[sk]<4 and track and track not in sample_tracks:
                take=True;sample_count[sk]+=1;sample_tracks.add(track)
        if take:
            example_probs.append((dataset,path,gt,pred,p,kind))
        if i%1000==0 or i==len(datasets):
            print(f'[ALINEAMIENTO] {i}/{len(datasets)} · {time.perf_counter()-started:.1f}s',flush=True)
    expected={'ELPD':{'correcta':494,'insercion_pura':157,'omision_pura':19},
              'LRLPR-26':{'correcta':6362,'insercion_pura':418,'omision_pura':115}}
    for dataset,expected_types in expected.items():
        if any(error_counts[dataset][k]!=v for k,v in expected_types.items()):
            raise RuntimeError(f'Taxonomia {dataset} distinta de la validada: {dict(error_counts[dataset])}')
    print('[GRUPOS] ELPD:',dict(error_counts['ELPD']),'LRLPR:',dict(error_counts['LRLPR-26']),flush=True)
    print('[INSERCIONES] Alineamientos inequívocos/ambiguos:',dict(ambiguity),flush=True)
    # Agregar por separado para no mezclar los dos dominios.
    summary_rows=(summarize_tokens([r for r in emissions if r['dataset']=='ELPD'],
                                   [r for r in paired if r['dataset']=='ELPD'],'ELPD')+
                  summarize_tokens([r for r in emissions if r['dataset']=='LRLPR-26'],
                                   [r for r in paired if r['dataset']=='LRLPR-26'],'LRLPR-26'))
    base.write_csv(OUT/'predicciones_y_alineamientos.csv',image_rows,list(image_rows[0]))
    base.write_csv(OUT/'emisiones_rctc.csv',emissions,list(emissions[0]))
    base.write_csv(OUT/'inserciones_comparadas_con_vecinos.csv',paired,
                   ['dataset','image_path','track_id','gt','pred','indice','posicion','char_insertado','vecinos',
                    'delta_p_char','delta_p_blank','delta_logit_char_menos_blank','delta_entropia','delta_margen_top2'])
    base.write_csv(OUT/'estadisticas_tokens.csv',summary_rows,list(summary_rows[0]))
    example_rows=[]
    for dataset,path,gt,pred,prob,kind in example_probs:
        idxs=prob.argmax(-1).tolist()
        for t,vec in enumerate(prob):
            vals,ids=torch.topk(vec,2)
            example_rows.append({'dataset':dataset,'image_path':path,'gt':gt,'rctc':pred,
                'tipo_error':kind,'t':t,'t_total':len(prob),'argmax':decoder.character[idxs[t]],
                'p_argmax':round(float(vals[0]),8),'segundo':decoder.character[int(ids[1])],
                'p_blank':round(float(vec[0]),8),'entropia':round(float(-(vec*vec.clamp_min(1e-12).log()).sum()),7)})
    base.write_csv(OUT/'posiciones_ctc_ejemplos.csv',example_rows,list(example_rows[0]))
    plot_reports(summary_rows,paired,OUT/'visuales')
    plot_german_curves(example_probs,decoder.character,OUT/'visuales')
    # Nunca convertir en politica de inferencia un umbral derivado del GT de estos conjuntos.
    summary={
      'modelo':'SVTRv2-Small con checkpoint oficial y rama RCTC en eval',
      'datasets':{'ELPD':{'imagenes':EXPECTED_ELPD,'tipos_error':dict(error_counts['ELPD'])},
                  'LRLPR-26':{'imagenes':EXPECTED_LRLPR,'tipos_error':dict(error_counts['LRLPR-26'])}},
      'alineamientos':{f'{ds}:{cl}':int(n) for (ds,cl),n in ambiguity.items()},
      'emisiones_analizadas':len(emissions),'comparaciones_con_vecinos':len(paired),
      'estadisticas_por_grupo':summary_rows,
      'checkpoint_sha256':base.digest(base.WEIGHTS),
      'config_sha256':base.digest(base.CONFIG),
      'openocr_commit':base.git_commit(base.OPENOCR),
      'elpd_referencia_sha256':base.digest(ELPD_REFERENCE),
      'lrlpr_referencia_sha256':base.digest(LRLPR_REFERENCE),
      'reproduccion_exacta_gtc_y_rctc':True,
      'sin_finetuning':True,'sin_modificacion_de_imagenes':True,
      'sin_modificacion_de_pesos':True,'test_reservado_usado':False,
      'limitaciones':[
        'Los GT de LRLPR-26 siguen sin auditoria humana exhaustiva.',
        'Se usa el alineamiento greedy del argmax CTC; no es una atribucion causal.',
        'Las emisiones repetidas tienen alineamientos ambiguos excluidos de comparaciones por token.',
        'Se comparan posiciones pico de rachas, no probabilidades calibradas de exactitud.',
        'ELPD y val LRLPR han influido en el desarrollo; analisis exploratorio, no test independiente.',
        'El token no alfanumerico puede emitirse en bruto sin generar caracter normalizado.',
      ],'segundos':round(time.perf_counter()-started,2),
    }
    (OUT/'resumen.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    report=[
        '# SVTRv2-Small | Diagnóstico de RCTC: blank y alineamientos', '',
        '## Objetivo',
        'Investigar si las inserciones CTC presentan señales internas (probabilidad de blank, logits, duración temporal) diferentes de tokens correctos.',
        'No se ha entrenado, alterado imágenes, modificado pesos ni aplicado política correctora.', '',
        '## Reproducción del checkpoint',
        '- ELPD V17: 733/733 predicciones GTC y RCTC iguales a la comparación anterior.',
        '- LRLPR-26: 10000/10000 predicciones GTC y RCTC iguales a la comparación anterior.',
        '- ELPD: procesamiento de 735 entradas con los lotes históricos de ocho.', '',
        '## Error original de RCTC',
        '- ELPD V17: 494/733 correctas, 157 inserciones puras.',
        '- LRLPR-26 val HR: 6362/10000 correctas, 418 inserciones puras.', '',
        '## Alineamientos puros',
    ]
    for ds in ('ELPD','LRLPR-26'):
        report.append(f'- {ds}: {ambiguity[(ds,"unico")]} inserciones puras atribuibles de manera unica; '
                      f'{ambiguity[(ds,"ambiguo")]} ambiguas (excluidas del análisis posicional).')
    report += ['', '## Comparación de emisiones (medianas)', '',
               '| Dataset | Grupo | N emisiones | p(carácter) | p(blank) | Logit carácter−blank | Entropía |',
               '|---|---|---:|---:|---:|---:|---:|']
    for r in summary_rows:
        if r['grupo']=='diferencia_insercion_menos_vecinos':continue
        report.append(f'| {r["dataset"]} | {r["grupo"]} | {r["n_emisiones"]} | {r["mediana_p_char"]} | '
                      f'{r["mediana_p_blank"]} | {r["mediana_logit_char_menos_blank"]} | {r["mediana_entropia"]} |')
    report += ['', '## Interpretación y límites',
               '- Se compara descriptivamente la emisión pico de cada racha CTC con controles; diferencias no prueban causalidad.',
               '- Las comparaciones pareadas incluyen los caracteres vecinos de la misma matrícula, reduciendo algunos factores de confusión.',
               '- Una inserción con p(blank) baja puede seguir mostrando confianza alta; elevar blank globalmente podría causar omisiones.',
               '- En matrículas brasileñas el guion puede emitirse en crudo y desaparecer en el GT normalizado.',
               '- Los alineamientos ambiguos se excluyen antes de atribuir un token concreto.',
               '- NO se implementa todavía ningún umbral ni modificación de logits; el siguiente diseño dependerá de estas mediciones.', '']
    (OUT/'informe.md').write_text('\n'.join(report),encoding='utf-8')
    hashes=[]
    for f in sorted(OUT.rglob('*')):
        if f.is_file() and f.name!='SHA256SUMS.txt':
            hashes.append(f'{base.digest(f)}  {f.relative_to(OUT).as_posix()}')
    (OUT/'SHA256SUMS.txt').write_text('\n'.join(hashes)+'\n',encoding='utf-8')
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file():z.write(f,arcname=str(f.relative_to(OUT.parent)))
    print(f'[FIN] Emisiones={len(emissions)}, pares={len(paired)}; salida={ZIP}',flush=True)


if __name__=='__main__':
    main()
