#!/usr/bin/env python3
"""GVIS / SVTRv2-Small / RCTC: diagnóstico de los fallos del promedio FRM selectivo.

Ubicación en Legio2:
  scripts/analysis/svtrv2/analyze_svtrv2_small_rctc_selective_frm_failure_modes.py
Task: GVIS: Ejecutar en CPU. Sin argumentos CLI.

Análisis EXCLUSIVAMENTE descriptivo, a partir de dos ZIP preexistentes
sobre ELPD V17 y el primer LRLPR-26 de desarrollo:
  results/analysis/SVTRv2/SVTRv2_Small_RCTC_Suavizado_FRM_Selectivo_Offline.zip
  results/analysis/SVTRv2/SVTRv2_Small_Intervencion_Causal_Prefijos_FRM_CTC.zip
No carga datos originales, imágenes, checkpoint, la validación congelada
posterior ni el test reservado. No entrena, ajusta ni selecciona una regla.
La política blank_ge_0_20 está FIJA y se verifica, no se modifica.

Separa efectos por IMAGEN y por MATRÍCULA; cinco vistas del mismo GT NO
son cinco evidencias independientes. Las comparaciones de grupos usan GT
SOLO para análisis retrospectivo, nunca para inferencia.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
import zipfile

ROOT = Path('/home/miguel.sanchez/ocr_matriculas')
BASE = Path('results/analysis/SVTRv2')
SELECTIVE = BASE / 'SVTRv2_Small_RCTC_Suavizado_FRM_Selectivo_Offline.zip'
CAUSAL = BASE / 'SVTRv2_Small_Intervencion_Causal_Prefijos_FRM_CTC.zip'
OUT = BASE / 'diagnostico_riesgos_frm_selectivo'
ZIP_NAME = 'SVTRv2_Small_RCTC_Diagnostico_Riesgos_FRM_Selectivo.zip'
SELECTIVE_FILE = 'predicciones_politica_seleccionada.csv'
CAUSAL_FILE = 'trazas_primera_posicion.csv'
EXPECTED = {'ELPD': 733, 'LRLPR-26': 10000}
FEATURES = {
    'pblank_t0': 'P(blank), t=0',
    'pmax_t0': 'P(caracter max.), t=0',
    'entropia_t0': 'Entropia, t=0',
    'distancia_frm_t0_t1': 'Distancia FRM(t0,t1)',
    'norma_frm_t0': 'Norma FRM(t0)',
    'distancia_relativa_frm': 'Distancia relativa FRM',
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_verified_zip(path: Path, names: tuple[str, ...]):
    if not path.is_file():
        raise FileNotFoundError(f'No encontrado: {path}')
    with zipfile.ZipFile(path) as archive:
        contained = archive.namelist()
        checksum_names = [n for n in contained if n.endswith('/SHA256SUMS.txt')]
        if len(checksum_names) != 1:
            raise RuntimeError(f'SHA256SUMS ausente/duplicado en {path}')
        prefix = checksum_names[0].removesuffix('SHA256SUMS.txt')
        checks = {}
        for line in archive.read(checksum_names[0]).decode('utf-8').splitlines():
            if line.strip():
                digest, filename = line.split('  ', 1)
                checks[filename] = digest
        # Verificar todo el manifiesto, incluidas figuras, no solo el CSV.
        for filename, digest in checks.items():
            if sha(archive.read(prefix + filename)) != digest:
                raise RuntimeError(f'Hash incorrecto: {path.name}::{filename}')
        outputs = {}
        for filename in names:
            if filename not in checks:
                raise RuntimeError(f'{filename} no está en el manifiesto de {path}')
            raw = archive.read(prefix + filename)
            outputs[filename] = (list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))), sha(raw))
            if not outputs[filename][0]:
                raise RuntimeError(f'{filename} vacío')
    return outputs


def number(record, name):
    return float(record[name])


def quantile(values, q):
    xs = sorted(values)
    if not xs:
        return None
    loc = (len(xs)-1)*q
    lo = int(loc)
    hi = min(lo+1, len(xs)-1)
    return xs[lo] + (xs[hi]-xs[lo])*(loc-lo)


def clean_r(x):
    return round(x, 6) if x is not None else ''


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        raise RuntimeError(f'Archivo sin filas: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def build_records(selected, causal):
    tr = {}
    for r in causal:
        key = (r['dataset'], r['image_path'])
        if key in tr:
            raise RuntimeError('Traza duplicada: ' + str(key))
        tr[key] = r
    data = []
    keys = set()
    for s in selected:
        key = (s['dataset'], s['image_path'])
        if key in keys or key not in tr:
            raise RuntimeError('Fila duplicada/sin traza: ' + str(key))
        keys.add(key)
        t = tr[key]
        if (s['gt'] != t['gt'] or s['prediccion_original'] != t['original'] or
            abs(number(s,'pblank_t0')-number(t,'pblank_t0')) > 1e-5 or
            abs(number(s,'pmax_t0')-number(t,'pmax_t0')) > 1e-5):
            raise RuntimeError('Inconsistencia entre artefactos: ' + str(key))
        if s['politica_seleccionada'] != 'blank_ge_0_20':
            raise RuntimeError('La política congelada no es blank_ge_0_20')
        eligible = (s['caracter_inicial_ctc'] != 'blank' and number(s,'pblank_t0') >= 0.20)
        activated = s['politica_activada'] == '1'
        if activated != eligible:
            raise RuntimeError('Activación incoherente con la política fija: '+str(key))
        target = s['prediccion_frm_promedio'] if eligible else s['prediccion_original']
        if s['prediccion_seleccionada'] != target:
            raise RuntimeError('Predicción incoherente con el promedio FRM: '+str(key))
        orig_correct = s['prediccion_original'] == s['gt']
        new_correct = s['prediccion_seleccionada'] == s['gt']
        if int(s['corregida']) != int(not orig_correct and new_correct) or int(s['perjudicada']) != int(orig_correct and not new_correct):
            raise RuntimeError('Transición de Exact Match incoherente: '+str(key))
        changed = s['prediccion_seleccionada'] != s['prediccion_original']
        if not activated:
            outcome = 'no_activada'
        elif not changed:
            outcome = 'activada_sin_cambio'
        elif not orig_correct and new_correct:
            outcome = 'error_corregido'
        elif orig_correct and not new_correct:
            outcome = 'acierto_perjudicado'
        else:
            outcome = 'error_modificado_no_corregido'
        r = dict(s)
        r['resultado'] = outcome
        r['distancia_relativa_frm'] = number(r,'distancia_frm_t0_t1')/max(1e-12,number(r,'norma_frm_t0'))
        data.append(r)
    if keys != set(tr):
        raise RuntimeError('Número de trazas y predicciones discordante')
    if dict(Counter(r['dataset'] for r in data)) != EXPECTED:
        raise RuntimeError('Número de imágenes inesperado')
    l = [r for r in data if r['dataset']=='LRLPR-26']
    checks = {
        'activadas_LRLPR': sum(r['politica_activada']=='1' for r in l),
        'cambiadas_LRLPR': sum(r['prediccion_seleccionada'] != r['prediccion_original'] for r in l),
        'corregidas_LRLPR': sum(r['resultado']=='error_corregido' for r in l),
        'perjudicadas_LRLPR': sum(r['resultado']=='acierto_perjudicado' for r in l),
        'perjudicadas_Brazilian': sum(r['formato']=='Brazilian' and r['resultado']=='acierto_perjudicado' for r in l),
        'corregidas_Mercosur': sum(r['formato']=='Mercosur' and r['resultado']=='error_corregido' for r in l),
    }
    expected = {'activadas_LRLPR':671,'cambiadas_LRLPR':385,'corregidas_LRLPR':206,
                'perjudicadas_LRLPR':27,'perjudicadas_Brazilian':22,'corregidas_Mercosur':193}
    if checks != expected:
        raise RuntimeError(f'Las métricas anteriores no se reproducen: {checks}')
    return data, checks


def cohort(r):
    if r['dataset'] != 'LRLPR-26':
        return 'ELPD_control'
    if r['formato']=='Brazilian' and r['resultado']=='acierto_perjudicado':
        return 'brazilian_acierto_perjudicado'
    if r['formato']=='Mercosur' and r['resultado']=='error_corregido':
        return 'mercosur_error_corregido'
    if r['formato']=='Brazilian' and r['resultado']=='error_corregido':
        return 'brazilian_error_corregido'
    if r['formato']=='Mercosur' and r['resultado']=='acierto_perjudicado':
        return 'mercosur_acierto_perjudicado'
    return f"{r['formato'].lower()}_{r['resultado']}"


def main(project=ROOT, output: Path | None=None):
    start = time.perf_counter()
    root = Path(project)
    out = Path(output) if output is not None else root / OUT
    zip_out = out.parent / ZIP_NAME
    print('=== GVIS / RCTC / ATRIBUCION DE FALLOS DEL SUAVIZADO FRM SELECTIVO ===',flush=True)
    print('[SEGURIDAD] Solo CSV de desarrollo, parámetros congelados; sin GPU, GT para análisis únicamente',flush=True)
    if out.exists() or zip_out.exists():
        raise FileExistsError(f'No sobrescribir salidas existentes: {out} o {zip_out}')
    sel = read_verified_zip(root/SELECTIVE,(SELECTIVE_FILE,))
    causal = read_verified_zip(root/CAUSAL,(CAUSAL_FILE,))
    records, checks = build_records(sel[SELECTIVE_FILE][0], causal[CAUSAL_FILE][0])
    for r in records:
        r['grupo_analisis'] = cohort(r)
    groups = defaultdict(list)
    for r in records:
        groups[r['grupo_analisis']].append(r)
    positive = groups['mercosur_error_corregido']
    negative = groups['brazilian_acierto_perjudicado']
    print('[REPRODUCCION] '+str(checks),flush=True)
    print(f'[COHORTES] Mercosur corregidas {len(positive)} / {len(set(r["gt"] for r in positive))} matriculas; '
          f'Brazilian perjudicadas {len(negative)} / {len(set(r["gt"] for r in negative))} matriculas',flush=True)
    print('[ALERTA] Las clases se etiquetan a posteriori con GT. NO utilizarlas como política de inferencia.',flush=True)
    out.mkdir(parents=True, exist_ok=False)
    fields = ['dataset','image_path','track_id','escenario','formato','particion','gt',
              'prediccion_original','prediccion_seleccionada','resultado','grupo_analisis',
              'caracter_inicial_ctc','pblank_t0','pmax_t0','entropia_t0',
              'distancia_frm_t0_t1','norma_frm_t0','distancia_relativa_frm']
    rows_altered = [{k: r.get(k,'') for k in fields} for r in records
                    if r['dataset']=='LRLPR-26' and r['prediccion_seleccionada'] != r['prediccion_original']]
    save_csv(out/'predicciones_alteradas.csv',rows_altered)
    save_csv(out/'aciertos_brazilian_perjudicados.csv',
             [{k:r.get(k,'') for k in fields} for r in sorted(negative,key=lambda x:(x['gt'],x['image_path']))])
    save_csv(out/'prefijos_mercosur_corregidos.csv',
             [{k:r.get(k,'') for k in fields} for r in sorted(positive,key=lambda x:(x['gt'],x['image_path']))])

    count_rows=[]
    for format_name in ['Brazilian','Mercosur']:
        part = [r for r in records if r['dataset']=='LRLPR-26' and r['formato']==format_name]
        for status in ['no_activada','activada_sin_cambio','error_corregido','acierto_perjudicado','error_modificado_no_corregido']:
            block = [r for r in part if r['resultado']==status]
            count_rows.append({'formato':format_name,'resultado':status,'imagenes':len(block),
                 'matriculas_distintas':len(set(r['gt'] for r in block)),
                 'tracks_distintos':len(set(r['track_id'] for r in block))})
    save_csv(out/'transiciones_por_formato.csv',count_rows)

    stats=[]
    display_groups = ['mercosur_error_corregido','brazilian_acierto_perjudicado',
        'brazilian_error_corregido','mercosur_acierto_perjudicado',
        'brazilian_activada_sin_cambio','mercosur_activada_sin_cambio',
        'brazilian_error_modificado_no_corregido','mercosur_error_modificado_no_corregido']
    for group in display_groups:
        rr=groups.get(group,[])
        if not rr:
            continue
        for f in FEATURES:
            values=[number(r,f) for r in rr]
            stats.append({'cohorte':group,'caracteristica':f,'imagenes':len(rr),
                          'matriculas_distintas':len(set(r['gt'] for r in rr)),
                          'q05':clean_r(quantile(values,.05)),
                          'q25':clean_r(quantile(values,.25)),
                          'mediana':clean_r(quantile(values,.5)),
                          'q75':clean_r(quantile(values,.75)),
                          'q95':clean_r(quantile(values,.95))})
    save_csv(out/'distribuciones_senales.csv',stats)

    overlap=[]
    for f in FEATURES:
        pos=[number(r,f) for r in positive]
        neg=[number(r,f) for r in negative]
        qpos=(quantile(pos,.25),quantile(pos,.75))
        qneg=(quantile(neg,.25),quantile(neg,.75))
        overlap.append({'caracteristica':f,'n_mercosur_corregidas':len(pos),
            'n_brazilian_perjudicadas':len(neg),
            'mediana_mercosur_corregida':clean_r(quantile(pos,.5)),
            'mediana_brazilian_perjudicada':clean_r(quantile(neg,.5)),
            'porcentaje_corregidas_dentro_IQR_perjudicadas':round(100*sum(qneg[0]<=v<=qneg[1] for v in pos)/len(pos),2),
            'porcentaje_perjudicadas_dentro_IQR_corregidas':round(100*sum(qpos[0]<=v<=qpos[1] for v in neg)/len(neg),2),
            'rango_q25_q75_mercosur':f'{qpos[0]:.4f}..{qpos[1]:.4f}',
            'rango_q25_q75_brazilian':f'{qneg[0]:.4f}..{qneg[1]:.4f}'})
    save_csv(out/'solapamiento_senales.csv',overlap)

    char_rows=[]
    for group in display_groups:
        rr=groups.get(group,[])
        if not rr:continue
        counter=Counter(r['caracter_inicial_ctc'] for r in rr)
        for char,n in counter.most_common():
            subs=[r for r in rr if r['caracter_inicial_ctc']==char]
            char_rows.append({'cohorte':group,'caracter_inicial_ctc':char,
                              'imagenes':n,'matriculas_distintas':len(set(r['gt'] for r in subs))})
    save_csv(out/'primer_simbolo_ctc_por_cohorte.csv',char_rows)

    cluster_rows=[]
    clusters=defaultdict(list)
    for r in records:
        if r['dataset']=='LRLPR-26' and r['resultado']!='no_activada':
            clusters[(r['formato'],r['escenario'],r['gt'])].append(r)
    for (fmt,scenario,gt),rr in sorted(clusters.items()):
        cluster_rows.append({'formato':fmt,'escenario':scenario,'matricula':gt,
                             'imagenes_activadas':len(rr),
                             'corregidas':sum(r['resultado']=='error_corregido' for r in rr),
                             'perjudicadas':sum(r['resultado']=='acierto_perjudicado' for r in rr),
                             'sin_cambio':sum(r['resultado']=='activada_sin_cambio' for r in rr),
                             'error_cambiado_no_corregido':sum(r['resultado']=='error_modificado_no_corregido' for r in rr)})
    save_csv(out/'impacto_por_matricula.csv',cluster_rows)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        pdir=out/'visuales'
        pdir.mkdir(exist_ok=True)
        for feature,short in [('pblank_t0','probabilidad_blank_t0'),
                              ('entropia_t0','entropia_t0'),
                              ('distancia_relativa_frm','distancia_frm_relativa')]:
            fig,ax=plt.subplots(figsize=(8,4.7))
            values=[[number(r,feature) for r in positive],
                    [number(r,feature) for r in negative]]
            ax.boxplot(values,tick_labels=['Mercosur corregida\n(n=193)','Brazilian perjudicada\n(n=22)'],showfliers=False)
            ax.set_title('Señales internas: efecto retrospectivo del suavizado FRM')
            ax.set_ylabel(FEATURES[feature]);ax.grid(axis='y',alpha=.15)
            fig.tight_layout();fig.savefig(pdir/(short+'.png'),dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4.8))
        categories=['error_corregido','acierto_perjudicado','error_modificado_no_corregido']
        x=range(len(categories)); width=.32
        for idx,fmt in enumerate(['Brazilian','Mercosur']):
            counts=[next(r['imagenes'] for r in count_rows if r['formato']==fmt and r['resultado']==c) for c in categories]
            ax.bar([i+(idx-.5)*width for i in x],counts,width,label=fmt)
        ax.set_xticks(list(x),['Corregidas','Aciertos perjudicados','Error aún incorrecto'])
        ax.set_ylabel('Imágenes con predicción modificada');ax.legend()
        ax.set_title('Consecuencias de la política fija blank_ge_0_20')
        fig.tight_layout();fig.savefig(pdir/'efectos_por_formato.png',dpi=160);plt.close(fig)
    except ImportError:
        print('[AVISO] matplotlib no instalado: resultados numéricos disponibles, sin gráficos',flush=True)

    c_counts=Counter(r['caracter_inicial_ctc'] for r in positive)
    affected_gt_b = len(set(r['gt'] for r in negative))
    affected_gt_m = len(set(r['gt'] for r in positive))
    report=f'''# Diagnóstico de riesgos del suavizado temporal selectivo en RCTC

## Datos analizados y verificaciones
- Solo **ELPD V17 (733)** y **primera validación de desarrollo LRLPR-26 (10.000)**.
- Política inalterada: `blank_ge_0_20`. Se cotejaron 10.733 registros y predicciones con los CSV originales y las trazas causales.
- LRLPR-26: **671 activaciones**, **385 cambios de predicción**, **206 errores corregidos** y **27 aciertos perjudicados**.
- En Brazilian: **22 aciertos perjudicados** procedentes de **{affected_gt_b} matrículas**.
- En Mercosur: **193 errores corregidos** procedentes de **{affected_gt_m} matrículas**.
- De las correcciones Mercosur, **{c_counts.get('C',0)} de 193** tenían `C` como símbolo inicial CTC.

## Comparación descriptiva (medianas)
| Señal | Mercosur corregida (193) | Brazilian perjudicada (22) |
|---|---:|---:|
'''
    for r in overlap:
        report+=f"| {r['caracteristica']} | {r['mediana_mercosur_corregida']} | {r['mediana_brazilian_perjudicada']} |\n"
    report+='''
## Interpretación y límites
1. La mayoría de correcciones Mercosur corresponde a prefijos `C`, mientras que las omisiones Brazilian afectan a letras iniciales auténticas. La identidad del símbolo **no** constituye una regla independiente del formato ni una prueba de espuriedad.
2. Las distribuciones de confianza, entropía y características FRM **se solapan**. Se cuantifica ese solapamiento en `solapamiento_senales.csv`. Comparar dos cohortes etiquetadas con GT y formato puede exagerar cualquier aparente separación.
3. Muchas imágenes corresponden a vistas repetidas de una misma matrícula: para la generalización, las unidades de análisis pertinentes son las matrículas/tracks, no las 193 o 22 imágenes como observaciones independientes.
4. **No se ha entrenado un clasificador ni se han buscado umbrales nuevos**. Esta validación no es independiente, pues las hipótesis ya surgieron de los mismos datos de desarrollo.

## Decisión metodológica
Mantener `blank_ge_0_20` como candidata exploratoria, **sin afirmar que elimina el daño Brazilian**. El siguiente experimento, si se quiere diseñar otra regla, debe utilizar únicamente desarrollo y evaluar la nueva hipótesis con un conjunto que no haya influido en su selección, sin usar el test reservado antes de fijar la solución. Conviene estudiar por separado las inserciones internas resistentes.
'''
    (out/'informe.md').write_text(report,encoding='utf-8')
    result={'experimento':'Diagnostico descriptivo de los riesgos del suavizado FRM t0/t1 selectivo',
            'politica_congelada':'blank_ge_0_20',
            'verificacion_predicciones':checks,
            'cantidad_mercosur_corregidas_con_prefijo_C':c_counts.get('C',0),
            'matriculas_brazilian_perjudicadas_distintas':affected_gt_b,
            'matriculas_mercosur_corregidas_distintas':affected_gt_m,
            'fuentes':{SELECTIVE_FILE:sel[SELECTIVE_FILE][1],CAUSAL_FILE:causal[CAUSAL_FILE][1]},
            'limites':['uso retrospectivo de GT exclusivamente para etiquetar cohortes',
                       'múltiples vistas por matrícula',
                       'no test ni validacion congelada posterior',
                       'sin calibracion de una nueva regla'],
            'segundos':round(time.perf_counter()-start,2)}
    (out/'resumen.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sha_rows=[]
    for p in sorted(out.rglob('*')):
        if p.is_file():
            sha_rows.append(f'{sha(p.read_bytes())}  {p.relative_to(out).as_posix()}')
    (out/'SHA256SUMS.txt').write_text('\n'.join(sha_rows)+'\n',encoding='utf-8')
    with zipfile.ZipFile(zip_out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,arcname=(out.name+'/'+p.relative_to(out).as_posix()))
    print('[RESULTADO] '+str(out),flush=True)
    print('[ZIP] '+str(zip_out),flush=True)
    print('[SIN AJUSTES] No se ha modificado la política de inferencia ni consultado el test',flush=True)
    return result


if __name__ == '__main__':
    main()
