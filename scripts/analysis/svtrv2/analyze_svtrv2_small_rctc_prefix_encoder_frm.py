#!/usr/bin/env python3
"""GVIS: atribucion interna de prefijos espurios en SVTRv2-Small/RCTC.

Ruta: scripts/analysis/svtrv2/analyze_svtrv2_small_rctc_prefix_encoder_frm.py
Task VS Code: GVIS: Ejecutar en GPU (sin argumentos).

DATOS DE DESARROLLO: ELPD V17 y val_manifest de LRLPR-26_LPO (primera
validacion). NO accede a la validacion congelada posterior ni al test reservado.

Compara retrospectivamente predicciones con 'C' inicial espuria, 'C' real,
otras inserciones iniciales, aciertos perjudicados y controles estables.
Recupera exclusivamente mediante hooks las caracteristicas del encoder,
los vectores reordenados FRM, la atencion vertical de RCTC y los logits.
No cambia imagenes, modelo, pesos, inferencia ni salida de ningun modulo.
No entrena ni ajusta reglas/umbrales. Todos los grupos usan GT a posteriori.

Dependencias (misma carpeta):
  analyze_svtrv2_small_gtc_decoder.py
  evaluate_svtrv2_small_gtc_rctc_lrlpr26.py
  analyze_svtrv2_small_rctc_blank_alignment.py
  evaluate_svtrv2_small_rctc_blank_logit_interventions.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import analyze_svtrv2_small_rctc_blank_alignment as diag
import evaluate_svtrv2_small_gtc_rctc_lrlpr26 as ext
import evaluate_svtrv2_small_rctc_blank_logit_interventions as interv

PROJECT=Path('/home/miguel.sanchez/ocr_matriculas')
OUT=PROJECT/'results/analysis/SVTRv2/diagnostico_prefijos_encoder_frm'
ZIP=OUT.parent/'SVTRv2_Small_Diagnostico_Prefijos_RCTC_Encoder_FRM.zip'
PREV=interv.OUT/'predicciones_intervenidas.csv'
EXPECTED_ELPD=733
EXPECTED_LRLPR=10000
# Controles seleccionados con hash estable, estratificados por escenario y formato.
CONTROLS_PER_STRATUM=70
OTHER_PREFIX_PER_STRATUM=70
INTERNAL_INSERTIONS_PER_STRATUM=40
ELPD_CONTROLS=90
ELPD_INSERTIONS=100


def hkey(x):
    return hashlib.sha256(x.encode('utf-8')).hexdigest()


def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def meanmed(items,field):
    values=[float(v[field]) for v in items if v.get(field) not in (None,'')]
    return round(statistics.median(values),7) if values else ''


def load_previous_predictions(elpd_ref,lrlpr_ref):
    if not PREV.is_file():raise FileNotFoundError(PREV)
    rows=read_csv(PREV)
    selected={}
    for r in rows:
        if r['variante'] not in ('original','adaptativo_2.00'):
            continue
        key=(r['dataset'],r['image_path'])
        if key not in selected:selected[key]={}
        if r['variante'] in selected[key]:raise RuntimeError('Fila duplicada en historial: '+str(key))
        selected[key][r['variante']]=r
    if len(selected)!=EXPECTED_ELPD+EXPECTED_LRLPR:
        raise RuntimeError(f'Numero de parejas historicas incorrecto: {len(selected)}')
    for (ds,p), pair in selected.items():
        if set(pair)!={'original','adaptativo_2.00'}:
            raise RuntimeError('Falta original o adaptativo para '+str((ds,p)))
        o=pair['original'];a=pair['adaptativo_2.00']
        ref=(elpd_ref if ds=='ELPD' else lrlpr_ref)[p]
        if o['prediccion']!=ref['rctc'] or a['prediccion_original']!=o['prediccion']:
            raise RuntimeError('Referencia incompatible con intervencion previa: '+str((ds,p)))
        if (o['gt']!=(ref['gt_v17'] if ds=='ELPD' else ref['gt'])):
            raise RuntimeError('GT incompatible en '+str((ds,p)))
    return selected


def select_cases(pairs):
    """Selecciones POSTHOC (etiquetas), nunca decisiones de inferencia."""
    labels={}; reservoirs=defaultdict(list)
    for (ds,path),pair in pairs.items():
        o=pair['original'];a=pair['adaptativo_2.00']
        gt=o['gt'];p=o['prediccion'];q=a['prediccion']
        st=(o['scenario'],o['formato'])
        label=None
        if ds=='LRLPR-26':
            if p=='C'+gt:
                label='C_espuria_corregida' if q==gt else 'C_espuria_resistente'
            elif p==gt and gt.startswith('C'):
                label='C_inicial_legitima'
            elif p==gt and q!=gt:
                label='acierto_perjudicado'
            elif len(p)==len(gt)+1 and p[1:]==gt:
                reservoirs[('otros_prefijos',st)].append((ds,path))
            elif base.error_type(gt,p)=='insercion_pura' and len(p)>len(gt) and p[1:]!=gt:
                indices,count=diag.unique_insertion_positions(gt,p)
                if indices is not None and 0 not in indices:
                    reservoirs[('insercion_interna',st)].append((ds,path))
            elif p==gt and q==gt:
                reservoirs[('control_estable',st)].append((ds,path))
        else:
            groups={base.pathkey(k):g for _,k,g,status in base.COHORT if status=='confirmado'}
            if path in groups:
                label='ELPD_alemana_'+groups[path]
            elif base.error_type(gt,p)=='insercion_pura':
                reservoirs[('ELPD_insercion',('',''))].append((ds,path))
            elif p==gt and q==gt:
                reservoirs[('ELPD_control',('',''))].append((ds,path))
        if label:labels[(ds,path)]=label
    for (kind,stratum),entries in sorted(reservoirs.items()):
        cap=({'otros_prefijos':OTHER_PREFIX_PER_STRATUM,
              'insercion_interna':INTERNAL_INSERTIONS_PER_STRATUM,
              'control_estable':CONTROLS_PER_STRATUM,
              'ELPD_insercion':ELPD_INSERTIONS,
              'ELPD_control':ELPD_CONTROLS})[kind]
        for ds,path in sorted(entries,key=lambda x:hkey('|'.join(x)))[:cap]:
            labels.setdefault((ds,path),kind)
    c=Counter(labels.values())
    if c['C_espuria_corregida']!=119 or c['C_espuria_resistente']!=121:
        raise RuntimeError('Cohorte C espuria historica distinta de 119 corregidas y 121 resistentes: '+str(c))
    if c['C_inicial_legitima']!=29:
        raise RuntimeError('Controles de C inicial legitima inesperados: '+str(c))
    return labels


class FeatureCTCCapture(diag.CTCCapture):
    """Capture pre-softmax, entrada al clasificador RCTC y FRM sin editar tensores.

    La activacion solo esta habilitada en la invocacion explicita del RCTC,
    nunca durante las llamadas originales dentro de GTCDecoder.
    """
    def __init__(self,gtc,rctc,decoder,torch,wanted):
        super().__init__(gtc,rctc,decoder,torch)
        self.wanted=set(wanted)
        self.n_seen=0
        self.extra={}
        self._active_start=None
        self._visual=None
        self._kv_tensor=None
        self._hkv=None

    def _kv(self,_m,_inputs,output):
        if self._capture_active:
            if self._kv_tensor is not None:raise RuntimeError('Multiples fc_kv en un forward')
            self._kv_tensor=output

    def _fc(self,_m,inputs,logits):
        if self._capture_active:
            if self._visual is None or self._active_start is None or self._kv_tensor is None:
                raise RuntimeError('RCTC.fc sin encoder/fc_kv sincronizados')
            feat=inputs[0]
            kv=self._kv_tensor
            v=self._visual
            if feat.ndim!=3 or v.ndim!=4 or kv.ndim!=3:
                raise RuntimeError('Dimensiones FRM inesperadas')
            B,C,H,W=v.shape
            if (feat.shape!=(B,W,C) or kv.shape!=(B,H*W,2*C) or
                    logits.shape[:2]!=(B,W)):
                raise RuntimeError(f'FRM incompatible: encoder={tuple(v.shape)}, fc={tuple(feat.shape)}, kv={tuple(kv.shape)}')
            if not hasattr(self.rctc,'char_token') or self.rctc.char_token.shape[-1]!=C:
                raise RuntimeError('char_token ausente/incompatible')
            # Reconstruccion EXACTA del reordenamiento vertical de RCTC/FRM:
            # softmax sobre H, no sobre T, y ponderacion de valores del mapa.
            q=self.rctc.char_token.expand(B,-1,-1)
            kv_view=kv.reshape(B,H*W,2,C)
            key=kv_view[:,:,0,:].transpose(1,2)
            weights=(q@key).reshape(B,1,H,W).softmax(dim=2)[:,0].transpose(1,2)
            values=kv_view[:,:,1,:].transpose(1,2).reshape(B,C,H,W).permute(0,3,2,1)
            reconstructed=(weights.unsqueeze(-1)*values).sum(dim=2)
            maxerr=float((reconstructed.float()-feat.float()).abs().max().item())
            if maxerr>0.001:
                raise RuntimeError(f'El FRM reconstruido difiere del original: {maxerr:.7f}')
            for i in range(B):
                index=self._active_start+i
                if index not in self.wanted:continue
                if index in self.extra:raise RuntimeError('Captura duplicada de '+str(index))
                self.extra[index]={
                    'feat':feat[i].detach().float().cpu(),
                    'attn_vertical':weights[i].detach().float().cpu(),
                    'encoder':v[i].detach().float().cpu(),
                    'error_reconstruccion':maxerr,
                }
        super()._fc(_m,inputs,logits)

    def _capture(self,module,args,output):
        if self._active_start is not None:raise RuntimeError('Reentrada en FeatureCTCCapture')
        self._active_start=self.n_seen
        self._visual=args[0]
        self._kv_tensor=None
        try:
            super()._capture(module,args,output)
            self.n_seen+=args[0].shape[0]
        finally:
            self._active_start=None
            self._visual=None
            self._kv_tensor=None

    def __enter__(self):
        super().__enter__()
        if not hasattr(self.rctc,'fc_kv'):
            raise RuntimeError('El RCTC actual no presenta fc_kv; no se puede analizar FRM')
        self._hkv=self.rctc.fc_kv.register_forward_hook(self._kv)
        return self

    def __exit__(self,*args):
        try:
            if self._hkv is not None:self._hkv.remove()
        finally:
            super().__exit__(*args)


def infer_elpd(recog,smtr,gtc,rctc,decoder,torch,v17,historical,labels):
    wanted={i+2*base.BATCH_SIZE for i,r in enumerate(historical)
            if ('ELPD',base.pathkey(r['image_path'])) in labels}
    original_out=base.OUT
    base.OUT=OUT
    try:
        with FeatureCTCCapture(gtc,rctc,decoder,torch,wanted) as cap:
            gtc_results,_=base.full_inference(recog,smtr,torch,historical,v17)
        if len(cap.prob_batches)!=2+(735+7)//8 or cap.n_seen!=735+16:
            raise RuntimeError('ELPD: lotes warmup o historicos no reproducidos')
        del cap.prob_batches[:2];del cap.logit_batches[:2];del cap.texts[:16]
        probs,logits,texts=cap.flatten(735,8)
        output={};features={}
        for i,r in enumerate(historical):
            path=base.pathkey(r['image_path'])
            if path not in v17:continue
            output[path]=(base.get_text(gtc_results[path]),texts[i],probs[i],logits[i])
            if ('ELPD',path) in labels:
                features[path]=cap.extra[i+16]
        if len(output)!=733 or len(features)!=len(wanted):
            raise RuntimeError('ELPD: trazas incompletas')
        return output,features
    finally:
        base.OUT=original_out


def infer_lrlpr(recog,gtc,rctc,decoder,torch,manifest,labels):
    wanted={i for i,r in enumerate(manifest) if ('LRLPR-26',r['image_path']) in labels}
    with tempfile.TemporaryDirectory(prefix='svtrv2_frm_original_val_',dir=OUT) as td:
        root=Path(td);stage=root/'all';stage.mkdir();warm=root/'warmup';warm.mkdir()
        for i,r in enumerate(manifest):
            source=Path(r['_absolute'])
            name=f'{i:05d}{source.suffix.lower()}'
            (stage/name).symlink_to(source)
            if i<8:(warm/name).symlink_to(source)
        with torch.inference_mode():
            for _ in range(2):
                got=recog(img_path=str(warm),batch_num=8)
                if len(got)!=8:raise RuntimeError('LRLPR: calentamiento incompleto')
            torch.cuda.synchronize()
        with FeatureCTCCapture(gtc,rctc,decoder,torch,wanted) as cap:
            with torch.inference_mode():
                gtc_results=recog(img_path=str(stage),batch_num=8)
                torch.cuda.synchronize()
        probs,logits,texts=cap.flatten(10000,8)
        if len(gtc_results)!=10000 or cap.n_seen!=10000 or len(cap.extra)!=len(wanted):
            raise RuntimeError('LRLPR: no se han inferido exactamente las 10000 imagenes HR')
        output={};features={}
        for i,r in enumerate(manifest):
            path=r['image_path'];record=gtc_results[i]
            if int(Path(str(record['file'])).stem)!=i:
                raise RuntimeError('LRLPR: el orden de OpenRecognizer no coincide con el manifiesto')
            output[path]=(base.get_text(record),texts[i],probs[i],logits[i])
            if i in wanted:features[path]=cap.extra[i]
        return output,features


def cosine(torch,a,b):
    if a.numel()!=b.numel():return ''
    den=float(a.norm()*b.norm())
    return round(float(torch.dot(a,b))/den,7) if den>1e-10 else ''


def token_features(torch,runs,features,index,kind):
    r=runs[index]
    t=r['t_pico'];feats=features['feat'];attn=features['attn_vertical'];enc=features['encoder']
    C,H,W=enc.shape
    if not (feats.shape==(W,C) and attn.shape==(W,H) and 0<=t<W):
        raise RuntimeError('Caracter y caracteristicas encoder FRM desalineados')
    f=feats[t];e=enc[:,:,t].mean(dim=1)
    p=attn[t]
    next_t=runs[index+1]['t_pico'] if index+1<len(runs) else None
    if next_t is not None and not 0<=next_t<W:raise RuntimeError('Siguiente emision fuera de tiempo')
    Hentropy=float(-(p*p.clamp_min(1e-12).log()).sum())
    encoder_rows=enc[:,:,t].transpose(0,1)
    return {
        'tipo_emision':kind,'indice_emision':index,'caracter':r['char_norm'],
        't_pico':t,'t_inicio':r['t_inicio'],'t_fin':r['t_fin'],'T':W,
        't_relativo':r['t_relativo'],'longitud_racha':r['longitud_racha'],
        'p_char':r['p_char'],'p_blank':r['p_blank'],
        'entropia_ctc':r['entropia'],'margen_char_blank':r['logit_char_menos_blank'],
        'margen_top2':r['margen_top2'],
        'norma_feature_frm':round(float(f.norm()),7),
        'norma_encoder_columna':round(float(e.norm()),7),
        'dispersion_vertical_encoder':round(float((encoder_rows-encoder_rows.mean(0)).square().mean()),7),
        'coseno_frm_encoder_columna':cosine(torch,f,e),
        'coseno_frm_siguiente_emision':cosine(torch,f,feats[next_t]) if next_t is not None else '',
        'distancia_temporal_siguiente':(next_t-t if next_t is not None else ''),
        'coseno_frm_paso_siguiente':cosine(torch,f,feats[min(t+1,W-1)]) if t+1<W else '',
        'masa_vertical_maxima':round(float(p.max()),7),
        'entropia_vertical_normalizada':round(Hentropy/math.log(H),7) if H>1 else '',
        'altura_pico':int(p.argmax()),
        'altura_centro_ponderado':round(float((p*torch.arange(H,dtype=p.dtype)).sum())/max(H-1,1),7),
        'H_encoder':H,'error_reconstruccion_FRM':round(features['error_reconstruccion'],8),
    }


def make_figures(rows,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root.mkdir(exist_ok=True,parents=True)
    groups=['C_espuria_corregida','C_espuria_resistente','C_inicial_legitima',
            'otros_prefijos','control_estable','acierto_perjudicado']
    for field,title in (
        ('t_relativo','Posicion temporal relativa de primera emision'),
        ('entropia_ctc','Entropia del primer caracter'),
        ('masa_vertical_maxima','Atencion vertical maxima FRM'),
        ('coseno_frm_siguiente_emision','Similitud FRM con siguiente caracter'),
        ('dispersion_vertical_encoder','Variacion vertical del encoder')):
        labels=[];values=[]
        for group in groups:
            arr=[float(r[field]) for r in rows if r['dataset']=='LRLPR-26'
                 and r['grupo']==group and r['indice_caracter']==0 and r[field] not in ('',None)]
            if arr:labels.append(group.replace('_','\n'));values.append(arr)
        if len(values)<2:continue
        fig,ax=plt.subplots(figsize=(11,4.7))
        ax.boxplot(values,showfliers=False)
        ax.set_xticks(range(1,len(labels)+1),labels,fontsize=7.5)
        ax.set_title(title+' (descriptivo; varias vistas por track)')
        ax.grid(axis='y',alpha=.25)
        fig.tight_layout();fig.savefig(root/(field+'.png'),dpi=165);plt.close(fig)


def save_sum(path,files):
    root=path.parent
    lines=[f'{base.digest(f)}  {f.relative_to(root).as_posix()}' for f in sorted(files)]
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    start=time.perf_counter()
    print('=== SVTRv2-SMALL / PREFIJOS ESPURIOS / ENCODER Y RCTC-FRM ===',flush=True)
    print('[RESTRICCIONES] Solo observacion; pesos e imagenes originales; sin ajuste de parametros',flush=True)
    print('[DATOS] Solo ELPD V17 y LRLPR-26 val ORIGINAL; NO validacion congelada ni test',flush=True)
    if (OUT.exists() and any(OUT.iterdir())) or ZIP.exists():
        raise FileExistsError('Salidas existentes, no sobrescribir: '+str(OUT)+' / '+str(ZIP))
    import matplotlib
    matplotlib.use('Agg')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('GPU requerida para inferencia OpenOCR')
    if base.git_commit(base.OPENOCR)!=base.EXPECTED_COMMIT:
        raise RuntimeError('El checkout OpenOCR es distinto del previamente validado')
    if base.digest(base.WEIGHTS)!=base.EXPECTED_SHA:
        raise RuntimeError('Checkpoint distinto del validado')
    v17,historical,elpd_ref,lrlpr_manifest,lrlpr_ref=diag.read_references()
    pairs=load_previous_predictions(elpd_ref,lrlpr_ref)
    labels=select_cases(pairs)
    print('[COHORTES]',dict(Counter(labels.values())),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    recog,(_name,smtr),torch=base.load_model()
    gtc,rctc,decoder=diag.load_ctc_decoder_and_modules(recog)
    if not hasattr(rctc,'fc_kv') or not hasattr(rctc,'char_token'):
        raise RuntimeError('El decoder RCTC local no contiene los modulos FRM esperados')
    print('[GPU]',torch.cuda.get_device_name(0),flush=True)
    print('[ELPD] Reproduciendo 735 historicas en lotes de 8 (V17 733)',flush=True)
    elpd_data,elpd_feats=infer_elpd(recog,smtr,gtc,rctc,decoder,torch,v17,historical,labels)
    print('[LRLPR] Reproduciendo las 10000 HR de desarrollo ORIGINAL',flush=True)
    lrlpr_data,lrlpr_feats=infer_lrlpr(recog,gtc,rctc,decoder,torch,lrlpr_manifest,labels)
    # Comprobar todas las predicciones basales antes de emitir resultados.
    for ds,data,ref in (('ELPD',elpd_data,elpd_ref),('LRLPR-26',lrlpr_data,lrlpr_ref)):
        for path, (g,c,p,l) in data.items():
            if base.normalize(g)!=ref[path]['gtc'] or base.normalize(c)!=ref[path]['rctc']:
                raise RuntimeError('No reproduce baseline: '+ds+' / '+path)
            _,decoded=interv.ctc_decode_logits(l,decoder.character,torch)
            if decoded!=ref[path]['rctc']:
                raise RuntimeError('No reproduce greedy RCTC: '+ds+' / '+path)
    print('[BASELINE] ELPD 733/733; LRLPR 10000/10000; logits RCTC verificables',flush=True)
    stratum={r['image_path']:r for r in lrlpr_manifest}
    image_rows=[];token_rows=[];first_rows=[];trace_rows=[]
    for (ds,path),group in sorted(labels.items()):
        pair=pairs[(ds,path)]
        original=pair['original'];adapt=pair['adaptativo_2.00']
        raw_gtc,raw_rctc,p,l=(elpd_data if ds=='ELPD' else lrlpr_data)[path]
        feat=(elpd_feats if ds=='ELPD' else lrlpr_feats)[path]
        gt=original['gt'];pred=original['prediccion'];q=adapt['prediccion']
        runs,reconstructed=diag.get_runs(p,l,decoder.character,torch)
        if base.normalize(reconstructed)!=pred:
            raise RuntimeError('Rachas CTC incompatibles: '+ds+'/'+path)
        modified,_=interv.get_all_variants(l,decoder.character,torch)
        if modified['adaptativo_2.00'][0]!=q:
            raise RuntimeError('La regla adaptativa anterior ha cambiado: '+ds+'/'+path)
        usable=[(i,r) for i,r in enumerate(runs) if r['char_norm']]
        if not usable:
            raise RuntimeError('Prediccion seleccionada sin caracteres alfanumericos')
        m=stratum.get(path,{}) if ds=='LRLPR-26' else {}
        info={'dataset':ds,'image_path':path,'grupo':group,'track_id':m.get('_track',''),
              'escenario':m.get('_scenario',''),'formato':m.get('_layout',''),
              'gt':gt,'rctc':pred,'adaptativo_2':q,'t_ctc':len(l),
              'n_emisiones':len(runs),'n_caracteres':len(usable)}
        image_rows.append(info)
        for norm_i,(raw_i,r) in enumerate(usable):
            tr=token_features(torch,runs,feat,raw_i,'primer_caracter' if norm_i==0 else 'otros_caracteres')
            tr.update(info);tr['indice_caracter']=norm_i
            token_rows.append(tr)
            if norm_i==0:
                first_rows.append(tr)
                peak=r['t_pico'];pblank=p[:,0]
                for t in range(max(0,peak-4),min(len(l),peak+5)):
                    probs=p[t]
                    maxid=int(probs.argmax())
                    att=feat['attn_vertical'][t]
                    trace_rows.append({**info,'t':t,'t_relativo':round((t+.5)/len(l),6),
                         'p_blank':round(float(pblank[t]),7),
                         'p_c':round(float(probs[decoder.character.index('C')]),7) if 'C' in decoder.character else '',
                         'p_max':round(float(probs[maxid]),7),'token_max':decoder.character[maxid],
                         'entropia':round(float(-(probs*probs.clamp_min(1e-12).log()).sum()),7),
                         'masa_vertical_maxima':round(float(att.max()),7),
                         'altura_pico':int(att.argmax())})
    if len(first_rows)!=len(labels):raise RuntimeError('Faltan primeras emisiones de la cohorte')
    write_csv(OUT/'casos_seleccionados.csv',image_rows,list(image_rows[0]))
    write_csv(OUT/'caracteristicas_por_emision.csv',token_rows,list(token_rows[0]))
    write_csv(OUT/'primer_caracter_encoder_frm.csv',first_rows,list(first_rows[0]))
    write_csv(OUT/'trazas_primer_caracter.csv',trace_rows,list(trace_rows[0]))
    metrics=[]
    fields=('t_relativo','p_char','p_blank','entropia_ctc','margen_char_blank',
            'norma_feature_frm','norma_encoder_columna','dispersion_vertical_encoder',
            'coseno_frm_encoder_columna','coseno_frm_siguiente_emision',
            'masa_vertical_maxima','entropia_vertical_normalizada',
            'altura_centro_ponderado','longitud_racha')
    for (ds,group,scenario,layout),cohort in sorted(
          ((key,items) for key,items in groupby_keys(first_rows).items()),key=lambda x:x[0]):
        metrics.append({'dataset':ds,'grupo':group,'escenario':scenario,'formato':layout,
                        'n_imagenes':len(cohort),
                        'n_tracks':len(set(x['track_id'] for x in cohort if x['track_id'])),
                        **{'mediana_'+k:meanmed(cohort,k) for k in fields}})
    write_csv(OUT/'estadisticas_por_cohorte_y_formato.csv',metrics,list(metrics[0]))
    make_figures(first_rows,OUT/'visuales')
    info={
      'objetivo':'Atribuir visual y temporalmente prefijos RCTC, especialmente C espurias en Mercosur',
      'seleccion':'Retrospectiva por GT/prediccion; cohortes no independientes por track; ningun clasificador entrenado',
      'modelo':'SVTRv2-Small checkpoint congelado original',
      'modulos_observados':['mapa del encoder entregado a GTCDecoder',
                            'RCTCDecoder.fc_kv', 'RCTCDecoder.char_token',
                            'atencion vertical FRM reconstruida','entrada de RCTCDecoder.fc',
                            'logits RCTC pre-softmax'],
      'n_muestras':len(image_rows),'n_emisiones':len(token_rows),
      'cohortes':dict(Counter(r['grupo'] for r in image_rows)),
      'reproduccion':{'ELPD':733,'LRLPR-26':10000},
      'fuente_LRLPR':'processed/LRLPR-26_LPO/val_manifest.csv (desarrollo antiguo)',
      'fuente_intervencion':'predicciones_intervenidas.csv (experimento anterior, adaptativo 2.0)',
      'validacion_congelada_analizada':False,
      'test_reservado_analizado':False,
      'cambios_pesos':False,'cambios_imagenes':False,'entrenamiento':False,
      'advertencias':['Caracteristicas agregadas descriptivas: NO implican causalidad',
        'Los grupos definidos con GT son solo para interpretar las activaciones, nunca entradas de inferencia',
        'Las 5 vistas de cada track son dependientes; comparar tracks antes de extraer reglas',
        '29 imagenes con C inicial legitima frente a 240 C iniciales espurias; cohortes desequilibradas',
        'Se conserva la particion congelada posterior solo como evidencia anterior; no se usa para ajustar nada',
        'ELPD V17 es un conjunto auditado pero parcialmente reutilizado en investigacion'],
      'tiempo_s':round(time.perf_counter()-start,1),
    }
    (OUT/'resumen.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# SVTRv2-Small / atribucion de prefijos con encoder y FRM','',
      'Experimento descriptivo; sin entrenar, editar pesos o imagenes.','',
      f'- ELPD: 733/733; LRLPR-26 original: 10000/10000 predicciones reproducidas.',
      '- Se usan solo las validaciones de desarrollo anteriores. El test reservado y la validacion congelada no se leen.',
      f'- Caracteres iniciales C espurios corregidos (desarrollo): {sum(x["grupo"]=="C_espuria_corregida" for x in first_rows)}.',
      f'- Caracteres iniciales C espurios resistentes (desarrollo): {sum(x["grupo"]=="C_espuria_resistente" for x in first_rows)}.',
      f'- Primeras C legitimas correctas: {sum(x["grupo"]=="C_inicial_legitima" for x in first_rows)}.',
      '', '## Interpretacion cautelosa',
      'Estas tablas permiten buscar patrones espaciales y temporales de FRM sin asumir que una',
      'diferencia descriptiva permite identificar errores durante inferencia. Las etiquetas',
      'de grupo usan GT retrospectivo y no se introducen en ninguna regla.',
      '', 'La reconstruccion FRM se verifica contra las entradas originales de fc.',
      'No se ha ajustado ningun umbral ni entrenado clasificador.',
      '', '## Proximos pasos',
      'Comprobar distribuciones por track y formato, y estudiar intervenciones causales',
      'especificas de las representaciones internas en los conjuntos de desarrollo,',
      'sin reutilizar la validacion congelada como validacion independiente.', '']
    (OUT/'informe.md').write_text('\n'.join(lines),encoding='utf-8')
    allfiles=[p for p in OUT.rglob('*') if p.is_file()]
    save_sum(OUT/'SHA256SUMS.txt',allfiles)
    ZIP.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file():z.write(path,arcname=(OUT.name+'/'+path.relative_to(OUT).as_posix()))
    print('[RESULTADOS]',len(first_rows),'imagenes;',len(token_rows),'emisiones; ZIP',ZIP,flush=True)
    print('[TIEMPO]',round(time.perf_counter()-start,1),'s',flush=True)


def groupby_keys(rows):
    groups=defaultdict(list)
    for r in rows:
        key=(r['dataset'],r['grupo'],r['escenario'],r['formato'])
        groups[key].append(r)
    return groups


if __name__=='__main__':
    main()
