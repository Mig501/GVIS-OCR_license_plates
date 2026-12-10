#!/usr/bin/env python3
"""GVIS / SVTRv2-Small: seleccion conservadora del suavizado temporal FRM.

Ruta en cluster:
  scripts/analysis/svtrv2/evaluate_svtrv2_small_rctc_selective_frm_offline.py
Task: GVIS: Ejecutar en CPU. Sin argumentos CLI ni GPU ni nueva inferencia.

Reutiliza SOLO artefactos previamente calculados sobre DESARROLLO:
  results/analysis/SVTRv2/intervencion_causal_prefijos_frm_ctc/
      predicciones_contrafactuales.csv, trazas_primera_posicion.csv
  results/analysis/SVTRv2/intervenciones_rctc_blank/
      predicciones_intervenidas.csv  (referencia adaptativo 2.0)
Los mismos datos pueden leerse de los ZIP archivados.

No se cargan imagenes ni checkpoints, no se consultan los manifiestos, la
validacion congelada posterior, el test reservado o ficheros de GT adicionales.
La decision de cada muestra usa SOLO logits/caracteristicas guardadas de RCTC;
los GT se usan EXCLUSIVAMENTE para separar clusters y evaluar resultados.

Precaucion: la particion interna de desarrollo NO es un test independiente;
las hipotesis y los umbrales ya se inspiraron en este conjunto. El objetivo
es descartar reglas fragiles y escoger, si existe, una politica candidata.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
import time
import zipfile

ROOT = Path('/home/miguel.sanchez/ocr_matriculas')
OUT_REL = Path('results/analysis/SVTRv2/seleccion_selectiva_frm_t0')
ZIP_NAME = 'SVTRv2_Small_RCTC_Suavizado_FRM_Selectivo_Offline.zip'

CAUSAL_REL = Path('results/analysis/SVTRv2/intervencion_causal_prefijos_frm_ctc')
CAUSAL_ZIP = Path('results/analysis/SVTRv2/SVTRv2_Small_Intervencion_Causal_Prefijos_FRM_CTC.zip')
ADAPT_REL = Path('results/analysis/SVTRv2/intervenciones_rctc_blank')
ADAPT_ZIP = Path('results/analysis/SVTRv2/SVTRv2_Small_Intervenciones_Logits_RCTC_Blank.zip')

EXPECTED = {'ELPD': 733, 'LRLPR-26': 10000}
EXPECTED_BASE_CORRECT = {'ELPD': 494, 'LRLPR-26': 6362}
EXPECTED_FRM_CORRECT = {'ELPD': 557, 'LRLPR-26': 6447}
EXPECTED_ADAPT_CORRECT = {'ELPD': 539, 'LRLPR-26': 6479}
SPLIT_SALT = 'GVIS-SVTRv2-RCTC-FRM-selectivo-desarrollo-2026-v1'
POLICIES = (
    ('original', 'sin_cambio'),
    ('frm_todas', 'control_todas'),
    ('frm_t0_no_blank', 'solo_no_blank'),
    ('blank_ge_0_05', 'blank_ge_0_05'),
    ('blank_ge_0_10', 'blank_ge_0_10'),
    ('blank_ge_0_20', 'blank_ge_0_20'),
    ('blank_ge_0_30', 'blank_ge_0_30'),
    ('pmax_le_0_50', 'pmax_le_0_50'),
    ('pmax_le_0_65', 'pmax_le_0_65'),
    ('pmax_le_0_80', 'pmax_le_0_80'),
    ('entropia_ge_1_2', 'entropia_ge_1_2'),
    ('entropia_ge_1_6', 'entropia_ge_1_6'),
    ('blank_0_10_pmax_0_70', 'blank_0_10_pmax_0_70'),
    ('blank_0_20_pmax_0_70', 'blank_0_20_pmax_0_70'),
    ('blank_0_10_ent_1_2', 'blank_0_10_ent_1_2'),
    ('blank_0_20_ent_1_2', 'blank_0_20_ent_1_2'),
    ('blank_0_10_distrel_0_8', 'blank_0_10_distrel_0_8'),
    # Control exploratorio basado en un simbolo reconocido, NO elegible
    # para seleccion automatica por riesgo de sobreajuste al prefijo C.
    ('control_solo_C_blank_0_10', 'solo_C_control'),
)
NON_SELECTABLE = {'original', 'frm_todas', 'frm_t0_no_blank', 'control_solo_C_blank_0_10'}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class Source:
    """Lee archivos del directorio previo o del ZIP, verificando SHA256SUMS."""
    def __init__(self, project: Path, folder: Path, zip_rel: Path):
        self.folder = project / folder
        self.archive = project / zip_rel
        self.prefix = folder.name + '/'
        self.use_dir = self.folder.is_dir() and (self.folder / 'SHA256SUMS.txt').exists()
        if not self.use_dir and not self.archive.exists():
            raise FileNotFoundError(f'No existe ni {self.folder} ni {self.archive}')
        checksum_bytes = self.raw('SHA256SUMS.txt')
        self.checks = {}
        for line in checksum_bytes.decode('utf-8').splitlines():
            if not line.strip():
                continue
            try:
                h, filename = line.split('  ', 1)
            except ValueError as exc:
                raise RuntimeError('SHA256SUMS.txt malformado') from exc
            self.checks[filename.strip()] = h.strip()
        if not self.checks:
            raise RuntimeError('Manifiesto SHA256 vacio')

    def raw(self, name: str) -> bytes:
        if self.use_dir:
            return (self.folder / name).read_bytes()
        with zipfile.ZipFile(self.archive) as z:
            return z.read(self.prefix + name)

    def csv(self, name: str):
        data = self.raw(name)
        if self.checks.get(name) != digest(data):
            raise RuntimeError(f'SHA256 no coincide para {name}')
        rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
        if not rows:
            raise RuntimeError(f'{name} sin filas')
        return rows, digest(data)


def fnum(r, key):
    return float(r[key])


def is_activated(name, r):
    """No accede a GT, formato, escenario, track o cohorte."""
    if name == 'original':
        return False
    if name == 'frm_todas':
        return True
    if name == 'frm_t0_no_blank':
        return int(r['id_inicial_original']) != 0
    if int(r['id_inicial_original']) == 0:
        return False
    blank = fnum(r, 'pblank_t0')
    confidence = fnum(r, 'pmax_t0')
    entropy = fnum(r, 'entropia_t0')
    ratio = fnum(r, 'distancia_frm_t0_t1') / max(1e-8, fnum(r, 'norma_frm_t0'))
    rules = {
        'blank_ge_0_05': blank >= 0.05,
        'blank_ge_0_10': blank >= 0.10,
        'blank_ge_0_20': blank >= 0.20,
        'blank_ge_0_30': blank >= 0.30,
        'pmax_le_0_50': confidence <= 0.50,
        'pmax_le_0_65': confidence <= 0.65,
        'pmax_le_0_80': confidence <= 0.80,
        'entropia_ge_1_2': entropy >= 1.20,
        'entropia_ge_1_6': entropy >= 1.60,
        'blank_0_10_pmax_0_70': blank >= 0.10 and confidence <= 0.70,
        'blank_0_20_pmax_0_70': blank >= 0.20 and confidence <= 0.70,
        'blank_0_10_ent_1_2': blank >= 0.10 and entropy >= 1.20,
        'blank_0_20_ent_1_2': blank >= 0.20 and entropy >= 1.20,
        'blank_0_10_distrel_0_8': blank >= 0.10 and ratio <= 0.80,
        'control_solo_C_blank_0_10': r['caracter_inicial_original'] == 'C' and blank >= 0.10,
    }
    return rules[name]


def split_for_gt(gt: str) -> str:
    """75/25 por matricula normalizada: 5 HR y tracks repetidos inseparables."""
    value = hashlib.sha256((SPLIT_SALT + '|' + gt).encode('utf-8')).digest()
    return 'calibracion' if int.from_bytes(value[:8], 'big') % 100 < 75 else 'comprobacion_interna'


def load_records(causal: Source, adaptive: Source):
    causal_rows, hash_causal = causal.csv('predicciones_contrafactuales.csv')
    trace_rows, hash_traces = causal.csv('trazas_primera_posicion.csv')
    adaptive_rows, hash_adaptive = adaptive.csv('predicciones_intervenidas.csv')
    records = {}
    for r in trace_rows:
        key = (r['dataset'], r['image_path'])
        if key in records or not key[0] or not key[1]:
            raise RuntimeError(f'Traza repetida o incompleta: {key}')
        records[key] = {'trace': r, 'variants': {}, 'adaptive': None}
    for r in causal_rows:
        key = (r['dataset'], r['image_path'])
        if key not in records:
            raise RuntimeError(f'Prediccion sin traza: {key}')
        v = r['variante']
        if v in records[key]['variants']:
            raise RuntimeError(f'Variante causal duplicada: {key} {v}')
        records[key]['variants'][v] = r
    for r in adaptive_rows:
        if r['variante'] != 'adaptativo_2.00':
            continue
        key = (r['dataset'], r['image_path'])
        if key not in records or records[key]['adaptive'] is not None:
            raise RuntimeError(f'Adaptativo duplicado/sin original: {key}')
        records[key]['adaptive'] = r
    counts = Counter(k[0] for k in records)
    if dict(counts) != EXPECTED:
        raise RuntimeError(f'Numero de muestras inesperado: {counts}')
    base_counts, frm_counts, adapt_counts = Counter(), Counter(), Counter()
    split_clusters = defaultdict(set)
    for (ds, path), record in records.items():
        trace = record['trace']
        variants = record['variants']
        if set(variants) != {'original','ctc_blank_t0','frm_media_t0_t1',
                            'frm_sustituir_t0_t1','frm_cero_t0',
                            'ctc_blank_tfinal_control',
                            'frm_sustituir_tfinal_anterior_control'}:
            raise RuntimeError(f'No hay 7 variantes causales: {ds} {path}')
        a = record['adaptive']
        orig = variants['original']
        frm = variants['frm_media_t0_t1']
        if a is None or any(orig[k] != trace[k] for k in ('gt', 'original')):
            raise RuntimeError(f'Inconsistencia traza/prediccion: {ds} {path}')
        if (orig['prediccion'] != orig['original'] or
            a['gt'] != orig['gt'] or a['prediccion_original'] != orig['original']):
            raise RuntimeError(f'Baseline adaptativo/causal inconsistente: {ds} {path}')
        gt = orig['gt']
        if not gt or int(orig['ed_original']) != int(orig['ed']):
            raise RuntimeError(f'GT, prediccion o distancia incoherente {ds} {path}')
        if (int(orig['exacta']) != int(orig['original'] == gt) or
            int(frm['exacta']) != int(frm['prediccion'] == gt) or
            int(a['exact_match']) != int(a['prediccion'] == gt)):
            raise RuntimeError(f'Exact Match incoherente {ds} {path}')
        for metric in ('ed_original','caracteres_gt'):
            if orig[metric] != frm[metric]:
                raise RuntimeError('Denominador o distancia original difiere')
        record['split'] = split_for_gt(gt)
        split_clusters[gt].add(record['split'])
        record['meta'] = {'dataset': ds, 'path': path, 'gt': gt,
                           'escenario': orig['escenario'], 'formato': orig['formato'],
                           'track': orig['track_id'], 'cluster': gt,
                           'cohorte': orig['cohorte'], 'split': record['split']}
        record['orig_pred'] = orig['prediccion']
        record['frm_pred'] = frm['prediccion']
        record['adaptive_pred'] = a['prediccion']
        record['orig_ed'] = int(orig['ed'])
        record['frm_ed'] = int(frm['ed'])
        record['adapt_ed'] = int(a['distancia_edicion'])
        record['n_gt'] = int(orig['caracteres_gt'])
        record['orig_type'] = orig['error']
        record['frm_type'] = frm['error']
        record['adapt_type'] = a['tipo_error']
        base_counts[ds] += int(orig['exacta'])
        frm_counts[ds] += int(frm['exacta'])
        adapt_counts[ds] += int(a['exact_match'])
    if any(len(s) != 1 for s in split_clusters.values()):
        raise RuntimeError('Fuga de matricula en particion interna')
    if dict(base_counts) != EXPECTED_BASE_CORRECT or dict(frm_counts) != EXPECTED_FRM_CORRECT:
        raise RuntimeError(f'Baselines previos no reproducidos: {base_counts} {frm_counts}')
    if dict(adapt_counts) != EXPECTED_ADAPT_CORRECT:
        raise RuntimeError(f'Adaptativo 2.00 previo no reproducido: {adapt_counts}')
    return list(records.values()), {
        'predicciones_causales': hash_causal,
        'trazas_primera_posicion': hash_traces,
        'predicciones_adaptativo_2': hash_adaptive,
    }


def selected(r, policy):
    if policy == 'adaptativo_2_referencia':
        return r['adaptive_pred'], r['adapt_ed'], r['adapt_type'], 0
    act = bool(is_activated(policy, r['trace']))
    if act:
        return r['frm_pred'], r['frm_ed'], r['frm_type'], 1
    return r['orig_pred'], r['orig_ed'], r['orig_type'], 0


def summary(records, policy, subset, scope):
    selection = []
    for r in records:
        m = r['meta']
        if subset != 'todos' and m['split'] != subset:
            continue
        if scope == 'ELPD' and m['dataset'] != 'ELPD':
            continue
        if scope == 'LRLPR-26' and m['dataset'] != 'LRLPR-26':
            continue
        if scope == 'Brazilian' and m['formato'] != 'Brazilian':
            continue
        if scope == 'Mercosur' and m['formato'] != 'Mercosur':
            continue
        selection.append(r)
    if not selection:
        raise RuntimeError(f'Subconjunto vacio {subset}/{scope}')
    n = len(selection)
    gtchars = sum(r['n_gt'] for r in selection)
    orig_ok = sum(r['orig_pred'] == r['meta']['gt'] for r in selection)
    orig_dist = sum(r['orig_ed'] for r in selection)
    correct = 0; distance = 0; activated = 0; changed = 0
    fixed = 0; harmed = 0; pure_inserts_fixed = 0; new_omissions = 0
    for r in selection:
        pred, ed, etype, act = selected(r, policy)
        correct += pred == r['meta']['gt']
        distance += ed
        activated += act
        changed += (pred != r['orig_pred'])
        fixed += (r['orig_pred'] != r['meta']['gt'] and pred == r['meta']['gt'])
        harmed += (r['orig_pred'] == r['meta']['gt'] and pred != r['meta']['gt'])
        pure_inserts_fixed += (r['orig_type'] == 'insercion_pura' and pred == r['meta']['gt'])
        new_omissions += (r['orig_type'] != 'omision_pura' and etype == 'omision_pura')
    return {'particion': subset, 'ambito': scope, 'politica': policy,
            'n': n, 'activadas': activated, 'predicciones_cambiadas': changed,
            'correctas_original': orig_ok, 'correctas_politica': correct,
            'EM_original_pct': round(100*orig_ok/n, 5),
            'EM_politica_pct': round(100*correct/n, 5),
            'delta_EM_pp': round(100*(correct-orig_ok)/n, 5),
            'CER_original_pct': round(100*orig_dist/gtchars, 5),
            'CER_politica_pct': round(100*distance/gtchars, 5),
            'delta_CER_pp': round(100*(distance-orig_dist)/gtchars, 5),
            'correcciones_completas': fixed, 'aciertos_perjudicados': harmed,
            'inserciones_puras_corregidas': pure_inserts_fixed,
            'omisiones_puras_nuevas': new_omissions}


def select_from_calibration(rows):
    """Regla de seleccion FIJA; NO mira comprobacion interna ni test externo.

    Criterios conservadores sobre calibracion:
      - EM no peor en ELPD y LRLPR; CER no peor en ambos.
      - Brazilian pierde como maximo 0.5 puntos de EM.
      - Mercosur mejora estrictamente.
      - Elegir mayor ganancia minimax entre ELPD/LRLPR;
        desempate: mayor LRLPR, menor danio Brazilian, nombre.
    Si ninguna regla supera filtros, conservar RCTC original.
    """
    by_policy = defaultdict(dict)
    for r in rows:
        if r['particion'] == 'calibracion':
            by_policy[r['politica']][r['ambito']] = r
    candidates = []
    for name, _ in POLICIES:
        if name in NON_SELECTABLE:
            continue
        e = by_policy[name]['ELPD']; l = by_policy[name]['LRLPR-26']
        b = by_policy[name]['Brazilian']; m = by_policy[name]['Mercosur']
        eligible = (e['delta_EM_pp'] >= 0 and l['delta_EM_pp'] >= 0 and
                    e['delta_CER_pp'] <= 0 and l['delta_CER_pp'] <= 0 and
                    b['delta_EM_pp'] >= -0.50 and m['delta_EM_pp'] > 0)
        key = (min(e['delta_EM_pp'], l['delta_EM_pp']),
               l['delta_EM_pp'], b['delta_EM_pp'])
        candidates.append({'politica': name, 'elegible': eligible,
                           'min_delta_em': key[0], 'delta_em_lrlpr': key[1],
                           'delta_em_brazilian': key[2],
                           'motivo': ('cumple_restricciones' if eligible else
                                      'no_cumple_restricciones')})
    allowed = [r for r in candidates if r['elegible']]
    if allowed:
        winner = max(allowed, key=lambda x: (x['min_delta_em'], x['delta_em_lrlpr'],
                                             x['delta_em_brazilian'], x['politica']))['politica']
    else:
        winner = 'original'
    return winner, candidates


def paired_bootstrap(records, policy, scope, split='comprobacion_interna', reps=500):
    # Agrupar por placa para no tratar las cinco HR como independientes.
    per_gt = defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in records:
        if r['meta']['split'] != split:
            continue
        if scope != 'ELPD' and scope != 'LRLPR-26':
            raise ValueError('Solo datasets para bootstrap')
        if r['meta']['dataset'] != scope:
            continue
        _pred, ed, _type, _active = selected(r, policy)
        v = per_gt[r['meta']['gt']]
        v[0] += 1
        v[1] += r['n_gt']
        v[2] += int(_pred == r['meta']['gt']) - int(r['orig_pred'] == r['meta']['gt'])
        v[3] += ed - r['orig_ed']
        v[4] += 1
    vals = [per_gt[key] for key in sorted(per_gt)]
    if not vals:
        raise RuntimeError('Sin grupos para bootstrap')
    rand = random.Random(4630)
    de, dc = [], []
    for _ in range(reps):
        sampled = [vals[rand.randrange(len(vals))] for _ in range(len(vals))]
        n = sum(v[0] for v in sampled)
        chars = sum(v[1] for v in sampled)
        de.append(100*sum(v[2] for v in sampled)/n)
        dc.append(100*sum(v[3] for v in sampled)/chars)
    de.sort(); dc.sort()
    low = int(reps*0.025); high = min(reps-1, int(reps*.975))
    return {'politica': policy, 'dataset': scope, 'n_clusters': len(vals),
            'repeticiones': reps, 'delta_em_pp_p025': round(de[low],5),
            'delta_em_pp_p975': round(de[high],5),
            'delta_cer_pp_p025': round(dc[low],5),
            'delta_cer_pp_p975': round(dc[high],5)}


def save_csv(path, rows):
    if not rows:
        raise RuntimeError(f'No hay filas para {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def plots(all_metrics, winner, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    calib = [r for r in all_metrics if r['particion'] == 'calibracion']
    candidates = [p for p, _ in POLICIES if p not in {'original'}]
    x=[]; y=[]; labels=[]
    for name in candidates:
        l = next(r for r in calib if r['politica'] == name and r['ambito'] == 'LRLPR-26')
        b = next(r for r in calib if r['politica'] == name and r['ambito'] == 'Brazilian')
        x.append(b['delta_EM_pp']); y.append(l['delta_EM_pp']); labels.append(name)
    fig,ax=plt.subplots(figsize=(11,6))
    ax.scatter(x,y)
    for x0,y0,lab in zip(x,y,labels):
        ax.annotate(lab,(x0,y0),fontsize=7,xytext=(4,4),textcoords='offset points')
    ax.axvline(-.5,ls='--',linewidth=.8)
    ax.axhline(0,ls='--',linewidth=.8)
    ax.set_xlabel('Delta EM Brazilian (pp) - calibracion')
    ax.set_ylabel('Delta EM LRLPR-26 global (pp) - calibracion')
    ax.set_title('Compromiso entre mejora global y preservacion de Brazilian')
    fig.tight_layout(); fig.savefig(out/'frontera_brazilian_lrlpr.png',dpi=150); plt.close(fig)
    names = ['original','frm_todas','adaptativo_2_referencia',winner]
    names = list(dict.fromkeys(names))
    labels2=[]; vals=[]
    for s in ['ELPD','LRLPR-26','Brazilian','Mercosur']:
        labels2.append(s)
        vals.append([next(r for r in all_metrics if r['politica']==n and r['particion']=='comprobacion_interna' and r['ambito']==s)['delta_EM_pp'] for n in names])
    fig,ax=plt.subplots(figsize=(10,4.5))
    barwidth=.75/len(names)
    for j,n in enumerate(names):
        ax.bar([i-0.375+(j+.5)*barwidth for i in range(len(labels2))],
               [v[j] for v in vals],barwidth,label=n)
    ax.set_xticks(range(len(labels2)),labels2)
    ax.axhline(0,linewidth=.7)
    ax.set_ylabel('Delta EM (pp), comprobacion interna')
    ax.set_title('Politica elegida en calibracion: ' + winner)
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out/'comprobacion_interna.png',dpi=150);plt.close(fig)


def run(project=ROOT, out=None):
    t0=time.perf_counter()
    print('=== GVIS / RCTC / SUAVIZADO FRM SELECTIVO / SOLO DATOS PRECOMPUTADOS ===',flush=True)
    print('[SEGURIDAD] Sin GPU, sin OpenOCR, sin imagenes, sin entrenamiento; NO test ni validacion congelada',flush=True)
    output = Path(out) if out is not None else project / OUT_REL
    zip_out = output.parent / ZIP_NAME
    if output.exists() and any(output.iterdir()) or zip_out.exists():
        raise FileExistsError(f'No sobrescribir salidas existentes: {output} / {zip_out}')
    causal = Source(project, CAUSAL_REL, CAUSAL_ZIP)
    adapt = Source(project, ADAPT_REL, ADAPT_ZIP)
    records, input_sha = load_records(causal, adapt)
    print(f'[BASELINE] Reproduccion comprobada ELPD={EXPECTED_BASE_CORRECT["ELPD"]}/733 '
          f'LRLPR={EXPECTED_BASE_CORRECT["LRLPR-26"]}/10000; '
          f'promedio FRM y adaptativo 2.0 comprobados',flush=True)
    counters=Counter((r['meta']['split'],r['meta']['dataset']) for r in records)
    print('[SPLIT] Por GT con SHA256: ' + str(dict(counters)), flush=True)
    if min(counters.values()) < 50:
        raise RuntimeError('Particion con menos de 50 ejemplos en un dataset')
    policy_names = [p for p,_ in POLICIES] + ['adaptativo_2_referencia']
    metrics = []
    # SOLO CALIBRACION es utilizada para seleccionar la regla.
    for policy in policy_names:
        for scope in ('ELPD','LRLPR-26','Brazilian','Mercosur'):
            metrics.append(summary(records,policy,'calibracion',scope))
    winner, candidates = select_from_calibration(metrics)
    print('[SELECCION EN CALIBRACION] '+winner,flush=True)
    # Una vez fijada la regla, abrimos la comprobacion interna, sin reseleccion.
    for policy in policy_names:
        for scope in ('ELPD','LRLPR-26','Brazilian','Mercosur'):
            metrics.append(summary(records,policy,'comprobacion_interna',scope))
            metrics.append(summary(records,policy,'todos',scope))
    winner_rows=[]
    for r in records:
        pred, ed, etype, activated = selected(r,winner)
        m=r['meta']; trace=r['trace']
        winner_rows.append({'dataset':m['dataset'],'image_path':m['path'],
            'track_id':m['track'],'escenario':m['escenario'],'formato':m['formato'],
            'particion':m['split'],'gt':m['gt'],'prediccion_original':r['orig_pred'],
            'prediccion_frm_promedio':r['frm_pred'],
            'prediccion_adaptativo_2':r['adaptive_pred'],
            'politica_seleccionada':winner,'politica_activada':activated,
            'prediccion_seleccionada':pred,'tipo_error_seleccionado':etype,
            'ed_original':r['orig_ed'],'ed_seleccionada':ed,
            'corregida':int(r['orig_pred'] != m['gt'] and pred == m['gt']),
            'perjudicada':int(r['orig_pred'] == m['gt'] and pred != m['gt']),
            'caracter_inicial_ctc':trace['caracter_inicial_original'],
            'pblank_t0':trace['pblank_t0'],'pmax_t0':trace['pmax_t0'],
            'entropia_t0':trace['entropia_t0'],
            'distancia_frm_t0_t1':trace['distancia_frm_t0_t1'],
            'norma_frm_t0':trace['norma_frm_t0']})
    boot = []
    for p in list(dict.fromkeys([winner,'frm_todas','adaptativo_2_referencia'])):
        for ds in ('ELPD','LRLPR-26'):
            boot.append(paired_bootstrap(records,p,ds))
    output.mkdir(parents=True,exist_ok=True)
    save_csv(output/'metricas_por_politica.csv',metrics)
    save_csv(output/'predicciones_politica_seleccionada.csv',winner_rows)
    save_csv(output/'elegibilidad_calibracion.csv',candidates)
    save_csv(output/'bootstrap_comprobacion_interna.csv',boot)
    plots(metrics,winner,output/'visuales')
    full={scope:next(r for r in metrics if r['particion']=='todos' and r['ambito']==scope and r['politica']==winner)
          for scope in ('ELPD','LRLPR-26','Brazilian','Mercosur')}
    checked={scope:next(r for r in metrics if r['particion']=='comprobacion_interna' and r['ambito']==scope and r['politica']==winner)
          for scope in ('ELPD','LRLPR-26','Brazilian','Mercosur')}
    metadata={'experimento':'Seleccion offline del suavizado t0/t1 de representacion post-FRM',
              'regla_seleccionada_en_calibracion':winner,
              'criterio':'Delta EM y CER no negativos ELPD/LRLPR; Brazilian >= -0.5 pp; Mercosur mejora; maximizar minima mejora ELPD/LRLPR',
              'algoritmo_split':'SHA256 sobre GT normalizado, 75/25, mismo GT siempre misma particion',
              'salvaguardas':{'GT_en_inferencia':False,'formato_en_inferencia':False,
                             'entrenamiento':False,'modificar_pesos':False,
                             'modificar_imagenes':False,'nueva_inferencia_gpu':False,
                             'validacion_congelada_posterior':False,'test_reservado':False},
              'limitacion':'Hipotesis ya inspiradas por este mismo dataset. La comprobacion interna NO constituye un test blindado.',
              'politicas':policy_names,'politicas_no_elegibles':sorted(NON_SELECTABLE),
              'hashes_csv_entrada':input_sha,
              'resumen_comprobacion_interna':checked,'resumen_total_desarrollo':full,
              'segundos':round(time.perf_counter()-t0,2)}
    (output/'resumen.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# SVTRv2-Small / Seleccion de suavizado temporal FRM selectivo','',
        '**Experimento offline**: no se han vuelto a inferir imagenes ni usado la GPU. Se reusan los contrafactuales exactos de los mismos logits originales.','',
        '## Politica seleccionada en calibracion','',f'`{winner}`','',
        'Elegida por regla prefijada: EM/CER sin empeorar ELPD/LRLPR, caida EM Brazilian <=0,5 pp, mejora EM Mercosur, y mayor minimo de mejora EM entre ELPD y LRLPR. Si no habia candidatas, se mantenia el original.','',
        '## Comprobacion interna (no blindada)','',
        '| Ambito | N | Δ EM (pp) | Δ CER (pp) | Corregidas | Perjudicadas | Activaciones |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for scope,r in checked.items():
        lines.append(f"| {scope} | {r['n']} | {r['delta_EM_pp']:+.3f} | {r['delta_CER_pp']:+.3f} | {r['correcciones_completas']} | {r['aciertos_perjudicados']} | {r['activadas']} |")
    lines+=['','## Desarrollo completo (DESCRIPTIVO)','',
        '| Ambito | N | Δ EM (pp) | Δ CER (pp) | Corregidas | Perjudicadas |',
        '|---|---:|---:|---:|---:|---:|']
    for scope,r in full.items():
        lines.append(f"| {scope} | {r['n']} | {r['delta_EM_pp']:+.3f} | {r['delta_CER_pp']:+.3f} | {r['correcciones_completas']} | {r['aciertos_perjudicados']} |")
    lines+=['','## Interpretacion y restricciones','',
        '- La politica se activa con p(blank), p(max), entropia y caracter predicho; sin GT ni etiqueta de formato.','- No es necesario conocer el pais ni el formato durante la inferencia.',
        '- El clasificador RCTC es lineal: promediar vectores FRM t0/t1 equivale a promediar sus logits. No se modifica la atencion FRM.',
        '- Comparar con `adaptativo_2_referencia` como baseline congelado; no mezclar sus parametros con la nueva regla.',
        '- El 25% interno se reserva para una comprobacion despues de seleccionar, pero no es independiente de la investigacion: datos ya inspeccionados.',
        '- No reutilizar la validacion congelada posterior como test ciego; NO se consulta el test reservado.',
        '- No promover la politica a resultado final sin confirmacion posterior verdaderamente independiente.', '']
    (output/'informe.md').write_text('\n'.join(lines),encoding='utf-8')
    files=sorted(p for p in output.rglob('*') if p.is_file())
    (output/'SHA256SUMS.txt').write_text(''.join(f'{sha_file(p)}  {p.relative_to(output).as_posix()}\n' for p in files),encoding='utf-8')
    with zipfile.ZipFile(zip_out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():
                z.write(p,arcname=output.name+'/'+p.relative_to(output).as_posix())
    print('[COMPROBACION INTERNA]',flush=True)
    for scope, r in checked.items():
        print(f"  {scope:9s} n={r['n']:5d} dEM={r['delta_EM_pp']:+7.3f}pp dCER={r['delta_CER_pp']:+7.3f}pp corrige={r['correcciones_completas']} perjudica={r['aciertos_perjudicados']}",flush=True)
    print('[ZIP] '+str(zip_out),flush=True)
    print('[TIEMPO] '+str(round(time.perf_counter()-t0,1))+' s',flush=True)
    return metadata


if __name__ == '__main__':
    run()
