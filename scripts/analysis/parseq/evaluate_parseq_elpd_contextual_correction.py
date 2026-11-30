#!/usr/bin/env python3
"""PARSeq / ELPD V17: evaluacion de correccion contextual sin modificar imagenes.

Ruta del proyecto:
  scripts/analysis/parseq/evaluate_parseq_elpd_contextual_correction.py

Task: GVIS: Ejecutar en CPU. SIN ARGUMENTOS.
Reutiliza los resultados del diagnostico de tokens anterior (no ejecuta PARSeq).

Procedimiento:
  - divide por GT (misma matricula no aparece en dos particiones);
  - reserva toda la cohorte alemana para una evaluacion separada;
  - entrena una regresion logistica con rasgos no supervisados por imagen/ROI;
  - selecciona politica y umbrales SOLO con validacion;
  - compara modelos de correccion en test y en cohorte alemana;
  - genera CSV, graficos PNG y laminas con ejemplos originales.

Precaucion: dividir por GT no verifica identidad de vehiculo; el test es
interno, NO equivale a generalizacion en un dataset externo. El GT nunca
interviene en la decision por token durante inferencia, solo en entrenamiento
supervisado y evaluacion posterior. No se hace masking, ROI ni fine-tuning.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
import zipfile

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
INPUT = PROJECT / 'results/analysis/PARSeq/ELPD/diagnostico_confiabilidad_tokens'
IMAGE_ROOT = DATASETS / 'processed/ELPD_LPO'
OUTPUT = PROJECT / 'results/analysis/PARSeq/ELPD/correccion_contextual_tokens'
OUTPUT_ZIP = OUTPUT.parent / 'PARSeq_ELPD_Correccion_Contextual_Tokens.zip'
EXPECTED = 733
SEED = 42
TRAIN_FRAC, VALID_FRAC = .55, .20  # El resto se reserva para test interno
# Grilla predefinida. Nunca se ajusta sobre test ni sobre la cohorte alemana.
P_THRESHOLDS = (.25,.35,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95)
S_THRESHOLDS = (.40,.50,.60,.65,.70,.75,.80,.85,.90,.93,.95,.97,.98,.99)
MAX_DELETE = (1, 2)
FEATURE_NAMES = ('conf_neglog','margen_inverso','entropia','contraste_vecinal',
                 'incertidumbre_vecinos','posicion_relativa','repeticion_adyacente')


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'Falta archivo de entrada: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, data, keys):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(data)


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def levenshtein(a,b):
    previous=list(range(len(b)+1))
    for i,ac in enumerate(a,1):
        current=[i]
        for j,bc in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+int(ac!=bc)))
        previous=current
    return previous[-1]


def load_data():
    preds=read_csv(INPUT/'predicciones_comparadas.csv')
    toks=read_csv(INPUT/'diagnostico_por_token.csv')
    if len(preds)!=EXPECTED or len({x['image_path'] for x in preds})!=EXPECTED:
        raise RuntimeError('Las predicciones no contienen exactamente 733 imagenes distintas')
    grouped=defaultdict(list)
    for t in toks:
        if t['image_path'] not in {r['image_path'] for r in preds}:  # only ~5k rows
            raise RuntimeError('Token de una imagen desconocida')
        for k in ('probabilidad_top1','margen_top2','entropia'):
            t[k]=float(t[k])
        t['posicion_normalizada']=int(t['posicion_normalizada'])
        t['alineacion_ambigua']=int(t['alineacion_ambigua'])
        grouped[t['image_path']].append(t)
    by_gt=defaultdict(list)
    for r in preds:
        if r['pred_REF']!=r['pred_ref_guardada'] or r['reproducida']!='1':
            raise RuntimeError(f'Inconsistencia de reproduccion V17: {r["image_path"]}')
        if r['grupo_cohorte']!='fuera_cohorte' and r['tipo_ref']=='otro_error' and r['grupo_cohorte']=='A_insercion':
            raise RuntimeError('Cohorte A mal categorizada')
        ts=sorted(grouped[r['image_path']], key=lambda t:t['posicion_normalizada'])
        if len(ts)!=len(r['pred_REF']) or any(t['caracter']!=c or t['posicion_normalizada']!=i for i,(t,c) in enumerate(zip(ts,r['pred_REF']))):
            raise RuntimeError(f'Inconsistencia en posiciones/tokenizador: {r["image_path"]}')
        r['_tokens']=ts
        by_gt[r['gt']].append(r)
    if Counter(r['tipo_ref'] for r in preds)!=Counter({'correcta':517,'insercion_pura':127,'otro_error':89}):
        raise RuntimeError('Se esperaban 517 aciertos, 127 inserciones puras y 89 otros errores')
    if Counter(r['grupo_cohorte'] for r in preds)!=Counter({'fuera_cohorte':706,'A_insercion':5,'B_control':20,'B_provisional':2}):
        raise RuntimeError('No coincide la cohorte alemana con el diagnostico anterior')
    return preds,by_gt


def split_groups(preds,by_gt):
    protected={r['gt'] for r in preds if r['grupo_cohorte']!='fuera_cohorte'}
    # Evita que GT identicos a la cohorte entren siquiera indirectamente.
    buckets=defaultdict(list)
    for gt,rr in by_gt.items():
        if gt in protected:
            for r in rr:r['_split']='alemania_auditada'
            continue
        types={r['tipo_ref'] for r in rr}
        key='insercion_pura' if 'insercion_pura' in types else ('otro_error' if 'otro_error' in types else 'correcta')
        buckets[key].append(gt)
    rng=random.Random(SEED)
    for key in sorted(buckets):
        gts=sorted(buckets[key]); rng.shuffle(gts)
        n=len(gts); n_train=int(n*TRAIN_FRAC); n_valid=int(n*VALID_FRAC)
        for i,gt in enumerate(gts):
            split='entrenamiento' if i<n_train else ('validacion' if i<n_train+n_valid else 'prueba')
            for r in by_gt[gt]:r['_split']=split
    if len({r['image_path'] for r in preds})!=sum(1 for r in preds):
        raise RuntimeError('Ruta duplicada')
    partitions=defaultdict(set)
    for r in preds:partitions[r['_split']].add(r['gt'])
    for a in partitions:
        for b in partitions:
            if a!=b and partitions[a]&partitions[b]:
                raise RuntimeError(f'Fuga de GT entre {a} y {b}')
    return {k:sorted(v) for k,v in partitions.items()}


def features(tokens,i):
    t=tokens[i]; n=len(tokens)
    p=t['probabilidad_top1']; margin=t['margen_top2']; entropy=t['entropia']
    neighbors=[tokens[j] for j in (i-1,i+1) if 0<=j<n]
    pneigh=statistics.fmean(x['probabilidad_top1'] for x in neighbors) if neighbors else p
    en_neigh=statistics.fmean(x['entropia'] for x in neighbors) if neighbors else entropy
    repeated=int(any(x['caracter']==t['caracter'] for x in neighbors))
    return [-math.log(max(p,1e-9)),1-margin,entropy,max(0,pneigh-p),
            en_neigh,i/max(n-1,1),repeated]


def sigmoid(z):
    if z>=0: return 1/(1+math.exp(-min(z,700)))
    e=math.exp(max(z,-700))
    return e/(1+e)


def train_logistic(rows):
    x=[]; y=[]
    for r in rows:
        if r['tipo_ref'] not in ('correcta','insercion_pura') or r['alineacion_ambigua']=='1':
            continue
        for i,t in enumerate(r['_tokens']):
            if t['etiqueta_token'] not in ('token_correcto','insertado','conservado'):
                continue
            x.append(features(r['_tokens'],i)); y.append(int(t['etiqueta_token']=='insertado'))
    npos=sum(y); nneg=len(y)-npos
    if npos<10 or nneg<100:raise RuntimeError(f'Muy pocos tokens de entrenamiento: {npos}+ y {nneg}-')
    m=[statistics.fmean(row[j] for row in x) for j in range(len(FEATURE_NAMES))]
    s=[max(.001,(statistics.fmean((row[j]-m[j])**2 for row in x))**.5) for j in range(len(m))]
    z=[[1.0]+[(v-m[j])/s[j] for j,v in enumerate(row)] for row in x]
    w=[0.0]*len(z[0]); ma=[0.0]*len(w); va=[0.0]*len(w)
    wpos=len(y)/(2*npos); wneg=len(y)/(2*nneg)
    regularization=.08; lr=.06
    for epoch in range(1,401):
        grads=[0.0]*len(w)
        for vec,label in zip(z,y):
            pred=sigmoid(sum(a*b for a,b in zip(w,vec)))
            residual=(pred-label)*(wpos if label else wneg)
            for j,v in enumerate(vec):grads[j]+=residual*v
        for j in range(len(w)):
            g=grads[j]/len(y)+(regularization*w[j] if j else 0)
            ma[j]=.9*ma[j]+.1*g; va[j]=.999*va[j]+.001*g*g
            w[j]-=lr*(ma[j]/(1-.9**epoch))/(math.sqrt(va[j]/(1-.999**epoch))+1e-8)
    return {'features':FEATURE_NAMES,'means':m,'stds':s,'weights':w,
            'positive_training_tokens':npos,'negative_training_tokens':nneg,
            'training_rows':len(rows),'seed':SEED,'algorithm':'logistic regression weighted, L2=0.08, Adam 400 epochs'}


def score_logistic(model,feat):
    z=model['weights'][0]
    for j,v in enumerate(feat):z+=model['weights'][j+1]*(v-model['means'][j])/model['stds'][j]
    return sigmoid(z)


def annotate_scores(rows,model):
    for r in rows:
        for i,t in enumerate(r['_tokens']):
            f=features(r['_tokens'],i)
            t['_score']=score_logistic(model,f)
            t['_feat']=f


def correct(r,method,threshold,max_delete):
    toks=r['_tokens']
    if method=='contexto':
        candidates=[(t['_score'],i) for i,t in enumerate(toks) if t['_score']>=threshold]
        candidates.sort(key=lambda x:(-x[0],x[1]))
    else:
        candidates=[(1-t['probabilidad_top1'],i) for i,t in enumerate(toks) if t['probabilidad_top1']<threshold]
        candidates.sort(key=lambda x:(-x[0],x[1]))
    removed=sorted(i for _,i in candidates[:max_delete])
    remove_set=set(removed)
    pred=''.join(t['caracter'] for i,t in enumerate(toks) if i not in remove_set)
    return pred,removed


def score_partition(rows,method,thr,max_delete):
    n=len(rows); matched=0; edits=0; totalgt=0; improve=0; worsen=0; previous_correct_worsened=0
    modified=0; fixed_insertions=0; originally_correct=0
    for r in rows:
        gt=r['gt']; baseline=r['pred_REF']; pred,removed=correct(r,method,thr,max_delete)
        before=levenshtein(gt,baseline); after=levenshtein(gt,pred)
        matched+=int(gt==pred); edits+=after; totalgt+=len(gt)
        improve+=int(after<before); worsen+=int(after>before)
        originally_correct+=int(gt==baseline)
        previous_correct_worsened+=int(gt==baseline and gt!=pred)
        modified+=bool(removed)
        fixed_insertions+=int(r['tipo_ref']=='insercion_pura' and gt==pred)
    return {'n':n,'aciertos':matched,'EM_pct':round(100*matched/n,4) if n else 0,
            'ediciones':edits,'GT_chars':totalgt,'CER_pct':round(100*edits/totalgt,4) if totalgt else 0,
            'mejoran_CER':improve,'empeoran_CER':worsen,'correctas_base':originally_correct,
            'correctas_base_empeoradas':previous_correct_worsened,'predicciones_modificadas':modified,
            'inserciones_puras_corregidas':fixed_insertions}


def baseline_metrics(rows):
    return score_partition(rows,'confianza',0.0,1)


def tune(rows,method):
    grid=P_THRESHOLDS if method=='confianza' else S_THRESHOLDS
    base=baseline_metrics(rows)
    candidates=[]
    for limit in MAX_DELETE:
        for t in grid:
            d=score_partition(rows,method,t,limit)
            d.update({'metodo':method,'umbral':t,'max_eliminaciones':limit})
            candidates.append(d)
    # Maximo 3% de errores nuevos sobre las matrículas ya correctas en validación;
    # si no existe mejora que respete esa restriccion, mantener prediccion original.
    tolerance=max(1,int(.03*base['correctas_base']))
    accepted=[x for x in candidates if x['correctas_base_empeoradas']<=tolerance
              and x['aciertos']>=base['aciertos']]
    if not accepted:
        return None,candidates,base,tolerance
    # Mejor EM, luego CER, luego menos daños/menos intervenciones.
    chosen=sorted(accepted,key=lambda x:(-x['aciertos'],x['ediciones'],
                 x['correctas_base_empeoradas'],x['predicciones_modificadas'],
                 x['max_eliminaciones'],x['umbral']))[0]
    return {'metodo':method,'umbral':chosen['umbral'],'max_eliminaciones':chosen['max_eliminaciones']}, candidates,base,tolerance


def format_pct(number):return f'{number:.2f}%'


def visual_setup():
    from PIL import ImageFont
    def font(size,bold=False):
        path=('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold
              else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
        try: return ImageFont.truetype(path,size)
        except OSError:return ImageFont.load_default()
    return font


def draw_bar_chart(path,comparisons):
    from PIL import Image,ImageDraw
    font=visual_setup(); w,h=1250,730
    im=Image.new('RGB',(w,h),'#f8fafc'); d=ImageDraw.Draw(im)
    d.text((48,24),'PARSeq | Evaluación sin máscaras ni ajustes de imagen',font=font(29,True),fill='#12263a')
    d.text((48,67),'Cohorte alemana reservada y prueba interna separada por GT',font=font(17),fill='#475569')
    partitions=[('prueba','Prueba interna'),('alemania_auditada','Cohorte alemana')]
    methods=[('original','Sin corrección','#64748b'),('confianza','Confianza','#2563eb'),('contexto','Contextual','#059669')]
    max_y=100
    for idx,(split,label) in enumerate(partitions):
        x=75+idx*585
        d.text((x,130),label,font=font(24,True),fill='#1e293b')
        for mi,(method,name,color) in enumerate(methods):
            v=comparisons[(split,method)]
            y=192+mi*135
            d.text((x,y),name,font=font(18,True),fill='#334155')
            d.rounded_rectangle((x,y+32,x+430,y+61),10,fill='#e2e8f0')
            d.rounded_rectangle((x,y+32,x+max(2,int(430*v['EM_pct']/max_y)),y+61),10,fill=color)
            d.text((x+445,y+33),f"{v['EM_pct']:.2f}%",font=font(18,True),fill=color)
            d.text((x,y+70),f"CER: {v['CER_pct']:.2f}% | aciertos: {v['aciertos']}/{v['n']}",font=font(15),fill='#475569')
    d.text((48,h-62),'Gráficos descriptivos: las métricas se calculan utilizando GT solo después de corregir.',
           font=font(15),fill='#64748b')
    im.save(path,optimize=True)


def draw_validation(path, candidates_by_method,chosen):
    from PIL import Image,ImageDraw
    font=visual_setup(); w,h=1170,650
    im=Image.new('RGB',(w,h),'white'); d=ImageDraw.Draw(im)
    d.text((45,22),'Búsqueda de umbral | Solo validación',font=font(29,True),fill='#12263a')
    d.text((45,65),'Se reserva completamente la prueba y la cohorte alemana durante esta selección.',font=font(16),fill='#64748b')
    left,top,right,bottom=95,140,1095,535
    d.line((left,top,left,bottom,right,bottom),fill='#94a3b8',width=2)
    by_method=[('confianza','#2563eb'),('contexto','#059669')]
    values=[r['EM_pct'] for rows in candidates_by_method.values() for r in rows]
    floor=max(0,min(values)-3);ceil=min(100,max(values)+3)
    if ceil<=floor:ceil=floor+1
    for method,color in by_method:
        rr={r['umbral']:r for r in candidates_by_method[method] if r['max_eliminaciones']==1}
        pts=[]
        for x,threshold in enumerate(sorted(rr)):
            xx=left+((threshold-.2)/(.99-.2))*(right-left)
            yy=bottom-(rr[threshold]['EM_pct']-floor)/(ceil-floor)*(bottom-top)
            pts.append((xx,yy))
        if len(pts)>1:d.line(pts,fill=color,width=4)
        for pt in pts:d.ellipse((pt[0]-4,pt[1]-4,pt[0]+4,pt[1]+4),fill=color)
    for v in range(6):
        val=floor+(ceil-floor)*v/5; yy=bottom-(val-floor)/(ceil-floor)*(bottom-top)
        d.text((22,yy-9),f'{val:.1f}%',font=font(13),fill='#475569')
        d.line((left,yy,right,yy),fill='#e2e8f0')
    for t in (.3,.5,.7,.9):
        xx=left+(t-.2)/(.99-.2)*(right-left)
        d.text((xx-20,bottom+14),f'{t:.1f}',font=font(14),fill='#475569')
    d.text((left,bottom+58),'Umbral de decisión (solo 1 eliminación por matrícula)',font=font(15),fill='#475569')
    d.text((790,65),'Confianza',font=font(16,True),fill='#2563eb')
    d.text((930,65),'Contextual',font=font(16,True),fill='#059669')
    if chosen:d.text((left,610),f"Política seleccionada: {chosen['metodo']} | umbral {chosen['umbral']:.2f} | máx. {chosen['max_eliminaciones']} token(s)",font=font(16,True),fill='#1e293b')
    im.save(path,optimize=True)


def img_for_case(rel):
    from PIL import Image
    p=Path(rel)
    if p.is_absolute() or len(p.parts)!=2 or p.parts[0]!='images' or '..' in p.parts:
        raise RuntimeError(f'Ruta insegura: {rel}')
    fp=IMAGE_ROOT/p
    if not fp.is_file():
        raise FileNotFoundError(f'Falta recorte original: {fp}')
    with Image.open(fp) as img:return img.convert('RGB')


def render_cases(path,records,title,max_per_sheet=8):
    from PIL import Image,ImageDraw,ImageOps
    font=visual_setup(); records=records[:max_per_sheet]
    w=1160;rowheight=164;h=90+rowheight*max(1,len(records))+32
    im=Image.new('RGB',(w,h),'#f8fafc');d=ImageDraw.Draw(im)
    d.text((35,20),title,font=font(25,True),fill='#0f172a')
    if not records:
        d.text((35,105),'No se encontraron casos de esta categoría.',font=font(19),fill='#475569')
    for j,rec in enumerate(records):
        y=90+j*rowheight
        d.rounded_rectangle((25,y-4,w-25,y+rowheight-11),radius=9,fill='white',outline='#e2e8f0')
        picture=img_for_case(rec['image_path'])
        thumb=ImageOps.contain(picture,(395,112))
        px=35+(395-thumb.width)//2;py=y+18+(112-thumb.height)//2
        im.paste(thumb,(px,py))
        d.text((460,y+13),f"{rec['id_auditoria']}   [{rec['_split']}]",font=font(17,True),fill='#0f172a')
        d.text((460,y+45),f"GT:       {rec['gt']}",font=font(18),fill='#334155')
        d.text((460,y+74),f"PARSeq:   {rec['pred_REF']}",font=font(18),fill='#334155')
        d.text((460,y+104),f"Corregida: {rec['_final_pred']}",font=font(18,True),fill=('#047857' if rec['_after']<rec['_before'] else '#be123c' if rec['_after']>rec['_before'] else '#334155'))
        removed=rec['_removed']
        desc=','.join(f"{rec['pred_REF'][pos]}@{pos} ({rec['_tokens'][pos]['_score']:.2f})" for pos in removed) if removed else 'ninguno'
        d.text((460,y+134),f"Tokens eliminados: {desc}",font=font(14),fill='#64748b')
    path.parent.mkdir(parents=True,exist_ok=True)
    im.save(path,optimize=True)


def plot_histogram(path,rows):
    from PIL import Image,ImageDraw
    font=visual_setup(); w,h=1120,590
    positives=[];negatives=[]
    for r in rows:
        if r['tipo_ref'] not in ('correcta','insercion_pura') or r['alineacion_ambigua']=='1':continue
        for t in r['_tokens']:
            if t['etiqueta_token']=='insertado':positives.append(t['_score'])
            elif t['etiqueta_token'] in ('token_correcto','conservado'):negatives.append(t['_score'])
    bins=20
    hist1=[sum(i/bins<=p<((i+1)/bins if i<bins-1 else 1.001) for p in positives) for i in range(bins)]
    hist0=[sum(i/bins<=p<((i+1)/bins if i<bins-1 else 1.001) for p in negatives) for i in range(bins)]
    hist1=[x/max(1,len(positives)) for x in hist1]
    hist0=[x/max(1,len(negatives)) for x in hist0]
    maxv=max(hist1+hist0+[.01])
    im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im)
    d.text((45,22),'Puntuación de inserción por token | Prueba interna',font=font(26,True),fill='#12263a')
    d.text((45,65),f"Positivos no ambiguos: {len(positives)}  |  Negativos: {len(negatives)}",font=font(16),fill='#475569')
    x0,y0,wc,hc=88,500,985,350
    d.line((x0,y0-hc,x0,y0,x0+wc,y0),fill='#94a3b8',width=2)
    for i in range(bins):
        x=x0+wc*i/bins
        barw=wc/bins
        d.rectangle((x,y0-hc*hist0[i]/maxv,x+barw*.45,y0),fill='#2563eb')
        d.rectangle((x+barw*.45,y0-hc*hist1[i]/maxv,x+barw*.9,y0),fill='#f97316')
    for t in (0,.25,.5,.75,1):
        x=x0+wc*t
        d.text((x-12,y0+13),f'{t:.2f}',font=font(13),fill='#475569')
    d.text((92,113),'Azul: tokens legítimos',font=font(16,True),fill='#2563eb')
    d.text((347,113),'Naranja: tokens insertados',font=font(16,True),fill='#ea580c')
    d.text((x0,555),'Distribución normalizada dentro de cada clase; etiquetas solo para evaluar.',font=font(14),fill='#475569')
    im.save(path,optimize=True)


def main():
    start=time.perf_counter()
    print('=== PARSeq ELPD V17 | CORRECCION CONTEXTUAL SIN MASCARAS ===',flush=True)
    if OUTPUT.exists() or OUTPUT_ZIP.exists():
        raise FileExistsError(f'Ya existe salida: {OUTPUT} o {OUTPUT_ZIP}. No se sobrescribe.')
    preds,by_gt=load_data()
    splits=split_groups(preds,by_gt)
    groups={k:[r for r in preds if r['_split']==k] for k in ('entrenamiento','validacion','prueba','alemania_auditada')}
    for name,g in groups.items():
        print(f'{name}: {len(g)} imagenes, {len({r["gt"] for r in g})} GT distintos; tipos {dict(Counter(r["tipo_ref"] for r in g))}',flush=True)
    if min(len(groups[x]) for x in groups)<20:
        raise RuntimeError('Una de las particiones está vacía o es demasiado pequeña')
    model=train_logistic(groups['entrenamiento'])
    annotate_scores(preds,model)
    policies={}; grids={};base_valid=None
    for method in ('confianza','contexto'):
        p,grid,base,tolerance=tune(groups['validacion'],method)
        policies[method]=p;grids[method]=grid;base_valid=base
        print(f'Política {method}: {p} | tolerancia correctas que empeoran (val): {tolerance}',flush=True)
    # Elección global sobre validación, nunca sobre test.
    options=[]
    for method,pol in policies.items():
        if pol is None: continue
        options.append((method,pol,score_partition(groups['validacion'],method,pol['umbral'],pol['max_eliminaciones'])))
    chosen=None
    if options:
        best=sorted(options,key=lambda r:(-r[2]['aciertos'],r[2]['ediciones'],
                    r[2]['correctas_base_empeoradas'],r[2]['predicciones_modificadas'],
                    r[0]!='confianza'))[0]
        if best[2]['aciertos']>base_valid['aciertos'] or (best[2]['aciertos']==base_valid['aciertos'] and best[2]['ediciones']<base_valid['ediciones']):
            chosen=best[1]
    print(f'Política seleccionada con validación: {chosen or "sin corrección"}',flush=True)
    comparisons={};metrics=[]
    for split,subset in groups.items():
        base=baseline_metrics(subset)
        for method in ('original','confianza','contexto','seleccionado'):
            pol=chosen if method=='seleccionado' else policies.get(method)
            if method=='original' or pol is None:
                s=base.copy()
            else:s=score_partition(subset,pol['metodo'],pol['umbral'],pol['max_eliminaciones'])
            s.update({'particion':split,'metodo':method,'umbral':(pol['umbral'] if pol else ''),
                      'max_eliminaciones':(pol['max_eliminaciones'] if pol else 0),
                      'delta_EM_pp':round(s['EM_pct']-base['EM_pct'],4),'delta_CER_pp':round(s['CER_pct']-base['CER_pct'],4)})
            metrics.append(s);comparisons[(split,method)]=s
    print('TEST INTERNO:',{m:comparisons[('prueba',m)]['EM_pct'] for m in ('original','confianza','contexto','seleccionado')},flush=True)
    print('COHORTE ALEMANA:',{m:comparisons[('alemania_auditada',m)]['EM_pct'] for m in ('original','confianza','contexto','seleccionado')},flush=True)

    for r in preds:
        if chosen:r['_final_pred'],r['_removed']=correct(r,chosen['metodo'],chosen['umbral'],chosen['max_eliminaciones'])
        else:r['_final_pred'],r['_removed']=r['pred_REF'],[]
        r['_before']=levenshtein(r['gt'],r['pred_REF']);r['_after']=levenshtein(r['gt'],r['_final_pred'])
    out_pred=[];out_tokens=[]
    for r in preds:
        out_pred.append({'id':r['id_auditoria'],'particion':r['_split'],'image_path':r['image_path'],
            'cohorte':r['grupo_cohorte'],'GT':r['gt'],'PARSeq_REF':r['pred_REF'],
            'corregida':r['_final_pred'],'n_eliminados':len(r['_removed']),
            'indices_eliminados':';'.join(map(str,r['_removed'])),
            'EM_antes':int(r['_before']==0),'EM_despues':int(r['_after']==0),
            'ediciones_antes':r['_before'],'ediciones_despues':r['_after'],
            'estado':('mejora' if r['_after']<r['_before'] else ('empeora' if r['_after']>r['_before'] else 'igual'))})
        for t in r['_tokens']:
            out_tokens.append({'image_path':r['image_path'],'particion':r['_split'],
                'caracter':t['caracter'],'posicion':t['posicion_normalizada'],
                'confianza':round(t['probabilidad_top1'],6),'margen':round(t['margen_top2'],6),
                'entropia':round(t['entropia'],6),'puntuacion_contextual':round(t['_score'],6),
                'se_elimina':int(t['posicion_normalizada'] in r['_removed']),
                'etiqueta_posthoc':t['etiqueta_token'],'alineacion_ambigua':t['alineacion_ambigua']})
    OUTPUT.mkdir(parents=True)
    (OUTPUT/'visuales').mkdir()
    write_csv(OUTPUT/'predicciones_corregidas.csv',out_pred,list(out_pred[0]))
    write_csv(OUTPUT/'puntuaciones_por_token.csv',out_tokens,list(out_tokens[0]))
    write_csv(OUTPUT/'metricas_por_particion.csv',metrics,list(metrics[0]))
    gridall=[dict(r, **{'seleccionado':int(policies[method] is not None and
             r['umbral']==policies[method]['umbral'] and r['max_eliminaciones']==policies[method]['max_eliminaciones'])})
             for method in ('confianza','contexto') for r in grids[method]]
    write_csv(OUTPUT/'busqueda_validacion.csv',gridall,list(gridall[0]))
    (OUTPUT/'modelo_contextual.json').write_text(json.dumps(model,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    summary={'dataset':'ELPD V17','script':'evaluate_parseq_elpd_contextual_correction.py',
             'imagen_original_modificada':False,'masking_manual':False,'inferencias_GPU':0,
             'GT_utilizado_para_correccion':False,'semilla':SEED,
             'particiones':{k:{'n':len(v),'categorias':dict(Counter(r['tipo_ref'] for r in v))} for k,v in groups.items()},
             'umbrales_elegidos_solo_validacion':policies,'politica_final_validacion':chosen,
             'metricas':metrics,'training':{'positivos':model['positive_training_tokens'],
             'negativos':model['negative_training_tokens']},
             'limites':['El dataset es pequeño para afirmar generalizacion',
                       'Split agrupado por GT, pero GT no asegura identidad de vehiculo',
                       'Cohorte alemana de 5 errores y 22 controles, 2 provisionales',
                       'El umbral 0.70 visto en el analisis previo no es test independiente',
                       'Alineamientos ambiguos excluidos del entrenamiento supervisado',
                       'Ajuste de umbral solo en validacion, test no usado para seleccionar',
                       'Se modifica solo el texto producido; la imagen original no se altera']}
    (OUTPUT/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    draw_bar_chart(OUTPUT/'visuales'/'comparativa_metricas.png',comparisons)
    draw_validation(OUTPUT/'visuales'/'curvas_validacion.png',grids,chosen)
    plot_histogram(OUTPUT/'visuales'/'distribucion_puntuaciones.png',groups['prueba'])
    selection=lambda subset:[r for r in preds if r['_split'] in subset]
    changed=selection({'prueba','alemania_auditada'})
    improved=sorted([r for r in changed if r['_after']<r['_before']],key=lambda r:(r['_split']!='alemania_auditada',-(r['_before']-r['_after']),r['id_auditoria']))
    worsened=sorted([r for r in changed if r['_after']>r['_before']],key=lambda r:(r['_split']!='alemania_auditada',-(r['_after']-r['_before']),r['id_auditoria']))
    same=sorted([r for r in changed if r['_removed'] and r['_after']==r['_before']],key=lambda r:(r['_split']!='alemania_auditada',r['id_auditoria']))
    render_cases(OUTPUT/'visuales'/'ejemplos_mejoras.png',improved,'Ejemplos de mejora | Prueba y cohorte alemana')
    render_cases(OUTPUT/'visuales'/'ejemplos_empeoramientos.png',worsened,'Errores introducidos | Prueba y cohorte alemana')
    render_cases(OUTPUT/'visuales'/'cambios_sin_mejora.png',same,'Predicciones modificadas sin mejora en CER')
    german=sorted(groups['alemania_auditada'],key=lambda r:(r['grupo_cohorte']!='A_insercion',r['id_auditoria']))
    for start_index in range(0,len(german),8):
        render_cases(OUTPUT/'visuales'/f'cohorte_alemana_{start_index//8+1:02d}.png',german[start_index:start_index+8],
                     f'Cohorte alemana | hoja {start_index//8+1} / {(len(german)+7)//8}')
    (OUTPUT/'LEEME.txt').write_text('Analisis automatico sin mascaras de ELPD V17.\n'
      'Para interpretar el rendimiento use EXCLUSIVAMENTE las filas particion=prueba de metricas_por_particion.csv y,\n'
      'por separado, particion=alemania_auditada para el subconjunto focalizado.\n'
      'Las filas de validacion fueron utilizadas para seleccionar los parametros.\n'
      'El metodo seleccionado se muestra como seleccionado; sus filas de original/confianza/contexto son comparativas.\n'
      'Visuales: comparativa_metricas.png, curvas_validacion.png, distribucion_puntuaciones.png,\n'
      'ejemplos_mejoras.png, ejemplos_empeoramientos.png y cohorte_alemana_XX.png.\n'
      'GT y etiquetas post-hoc solo se usan para entrenamiento supervisado y evaluacion, NUNCA para decidir\n'
      'sobre una imagen nueva. El test interno no sustituye un dataset externo de generalizacion.\n',encoding='utf-8')
    OUTPUT_ZIP.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(OUTPUT_ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUTPUT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(OUTPUT.parent))
    print('SALIDA:',OUTPUT,flush=True)
    print('ZIP:',OUTPUT_ZIP,flush=True)
    print('Gráficos y hojas visuales:',len(list((OUTPUT/'visuales').glob('*.png'))),flush=True)
    print('Tiempo transcurrido (s):',round(time.perf_counter()-start,1),flush=True)
    print('RESULTADO: VALIDACION CONTEXTUAL COMPLETADA SIN GPU.',flush=True)


if __name__=='__main__':main()
