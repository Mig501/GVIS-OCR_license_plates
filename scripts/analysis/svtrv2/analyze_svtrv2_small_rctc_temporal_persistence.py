#!/usr/bin/env python3
"""GVIS / SVTRv2-Small: persistencia temporal del primer caracter en RCTC.

Ubicacion en cluster:
  scripts/analysis/svtrv2/analyze_svtrv2_small_rctc_temporal_persistence.py
Task VS Code: GVIS: Ejecutar en GPU (sin argumentos CLI).

Descripcion: comparar las trayectorias temporales completas de las emisiones
iniciales entre las inserciones Mercosur corregidas por la politica FRM selectiva,
los caracteres Brazilian correctos perjudicados y controles retrospectivos.

SOLO DIAGNOSTICO: sin entrenamiento, cambios en checkpoint, imagenes, tensores
originales, salidas ni logits en inferencia. Las etiquetas GT se usan solamente
para formar las cohortes e interpretar las observaciones, NUNCA para modificar
la inferencia. No lee la validacion congelada posterior ni el test reservado.

Dependencias en la misma carpeta:
  analyze_svtrv2_small_gtc_decoder.py
  evaluate_svtrv2_small_gtc_rctc_lrlpr26.py
  analyze_svtrv2_small_rctc_blank_alignment.py

Fuentes requeridas del desarrollo ORIGINAL (directorio o ZIP):
  results/analysis/SVTRv2/seleccion_selectiva_frm_t0/
  results/analysis/SVTRv2/SVTRv2_Small_RCTC_Suavizado_FRM_Selectivo_Offline.zip
  results/analysis/SVTRv2/LRLPR-26/evaluacion_externa_gtc_rctc/
  processed/LRLPR-26_LPO/val_manifest.csv

NO se leen otros manifiestos, incluyendo test y validacion congelada.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import tempfile
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import analyze_svtrv2_small_rctc_blank_alignment as diag
import evaluate_svtrv2_small_gtc_rctc_lrlpr26 as ext

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
OUT = PROJECT / 'results/analysis/SVTRv2/LRLPR-26/diagnostico_persistencia_temporal_rctc'
ZIP = OUT.parent / 'SVTRv2_Small_LRLPR26_Persistencia_Temporal_RCTC.zip'
PREV_DIR = PROJECT / 'results/analysis/SVTRv2/seleccion_selectiva_frm_t0'
PREV_ZIP = PROJECT / 'results/analysis/SVTRv2/SVTRv2_Small_RCTC_Suavizado_FRM_Selectivo_Offline.zip'
PREV_CSV = 'predicciones_politica_seleccionada.csv'
EXPECTED_N = 10000
BATCH = 8
POLICY = 'blank_ge_0_20'
WINDOW = 6  # t_ancla .. t_ancla+5; ventana fija para diagnostico, sin ajuste
CONTROL_PER_STRATUM = 50
PERSISTENT_ERROR_PER_STRATUM = 40


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def csv_out(path: Path, rows: list[dict], columns: list[str] | None = None):
    if columns is None:
        if not rows:
            raise RuntimeError(f'Se intento guardar CSV vacio: {path}')
        columns = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def read_verified_history():
    """Fuente original verificada por SHA256SUMS; ZIP o carpeta del cluster."""
    if (PREV_DIR / 'SHA256SUMS.txt').is_file():
        source = 'directorio'
        manifest = (PREV_DIR / 'SHA256SUMS.txt').read_bytes()
        data = (PREV_DIR / PREV_CSV).read_bytes()
    elif PREV_ZIP.is_file():
        source = 'ZIP'
        with zipfile.ZipFile(PREV_ZIP) as z:
            prefix = PREV_DIR.name + '/'
            manifest = z.read(prefix + 'SHA256SUMS.txt')
            data = z.read(prefix + PREV_CSV)
    else:
        raise FileNotFoundError(f'No existe el resultado del suavizado selectivo: {PREV_DIR} o {PREV_ZIP}')
    checks = {}
    for line in manifest.decode('utf-8').splitlines():
        if not line.strip():
            continue
        value = line.split('  ', 1)
        if len(value) != 2 or len(value[0]) != 64:
            raise RuntimeError('SHA256SUMS.txt previo malformado')
        checks[value[1].strip()] = value[0]
    if checks.get(PREV_CSV) != sha256_bytes(data):
        raise RuntimeError('El CSV previo no coincide con su SHA256')
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    counts = Counter(r['dataset'] for r in rows)
    if counts != {'LRLPR-26': 10000, 'ELPD': 733}:
        raise RuntimeError(f'El historial tiene datasets inesperados: {counts}')
    if any(r['politica_seleccionada'] != POLICY for r in rows):
        raise RuntimeError('La politica congelada ha cambiado')
    selected = {}
    for r in rows:
        if r['dataset'] != 'LRLPR-26':
            continue
        if r['image_path'] in selected:
            raise RuntimeError('Imagen repetida en historial de desarrollo')
        if r['formato'] not in {'Brazilian', 'Mercosur'}:
            raise RuntimeError('Formato LRLPR no reconocido')
        if r['politica_activada'] not in {'0', '1'}:
            raise RuntimeError('Bandera de activacion invalida')
        selected[r['image_path']] = r
    return selected, {'csv_sha256': sha256_bytes(data), 'origen': source,
                      'politica': POLICY, 'imagenes_en_historial': len(selected)}


def sample_independent_gt(entries: list[dict], limit: int, salt: str) -> list[dict]:
    """Un ejemplo por GT para los controles; hash estable, no usa predicciones."""
    by_gt = defaultdict(list)
    for row in entries:
        by_gt[row['gt']].append(row)
    picks = []
    for gt, views in by_gt.items():
        view = min(views, key=lambda x: sha256_bytes((salt + '|vista|' + x['image_path']).encode()))
        picks.append(view)
    picks.sort(key=lambda x: sha256_bytes((salt + '|GT|' + x['gt']).encode()))
    return picks[:limit]


def select_cohorts(history, manifest, references):
    """Cohortes RETROSPECTIVAS, no se usan para elegir intervenciones."""
    labels = {}
    reservoirs = defaultdict(list)
    if len(manifest) != EXPECTED_N or len(history) != EXPECTED_N:
        raise RuntimeError('El desarrollo no tiene 10000 HR')
    for m in manifest:
        key = m['image_path']
        if key not in history or key not in references:
            raise RuntimeError('Una imagen no coincide entre manifiesto e informes: ' + key)
        r = history[key]
        ref = references[key]
        gt, p, q = r['gt'], r['prediccion_original'], r['prediccion_seleccionada']
        if (gt != m['_gt'] or gt != ref['gt'] or p != ref['rctc'] or
                m['_track'] != r['track_id'] or m['_layout'] != r['formato'] or
                m['_scenario'] != r['escenario']):
            raise RuntimeError('GT, track, prediccion o formato diferentes: ' + key)
        if int(r['corregida']) != int(p != gt and q == gt):
            raise RuntimeError('Bandera corregida incoherente: ' + key)
        if int(r['perjudicada']) != int(p == gt and q != gt):
            raise RuntimeError('Bandera perjudicada incoherente: ' + key)
        active = int(r['politica_activada'])
        if active != int(r['caracter_inicial_ctc'] != 'blank' and float(r['pblank_t0']) >= 0.20):
            raise RuntimeError('Regla congelada no se reproduce: ' + key)
        kind = None
        if active and q == gt and p != gt:
            kind = ('mercosur_corregido' if r['formato'] == 'Mercosur' else 'brazilian_corregido')
        elif active and p == gt and q != gt:
            kind = ('brazilian_perjudicado' if r['formato'] == 'Brazilian' else 'mercosur_perjudicado')
        elif p == gt and q == gt and gt.startswith('C'):
            kind = 'control_C_inicial_legitima'
        elif active and p == gt and q == gt:
            kind = 'control_correcto_activado'
        elif not active and p == gt and q == gt:
            reservoirs[('control_correcto_no_activado', r['escenario'], r['formato'])].append(r)
        elif active and p != gt and q != gt:
            reservoirs[('error_activado_persistente', r['escenario'], r['formato'])].append(r)
        if kind:
            labels[key] = kind
    for (kind, scenario, layout), entries in sorted(reservoirs.items()):
        cap = CONTROL_PER_STRATUM if kind == 'control_correcto_no_activado' else PERSISTENT_ERROR_PER_STRATUM
        for row in sample_independent_gt(entries, cap, f'GVIS_RCTC_PERSISTENCE_2026|{kind}|{scenario}|{layout}'):
            labels[row['image_path']] = kind
    counts = Counter(labels.values())
    if counts['mercosur_corregido'] != 193 or counts['brazilian_perjudicado'] != 22:
        raise RuntimeError('Cohortes criticas distintas de 193 Mercosur y 22 Brazilian: ' + str(counts))
    if counts['brazilian_corregido'] != 13 or counts['mercosur_perjudicado'] != 5:
        raise RuntimeError('Cohortes menores distintas del historial: ' + str(counts))
    if len(labels) != sum(counts.values()):
        raise RuntimeError('Seleccion con claves repetidas')
    return labels, counts


def ctc_decode_ids(ids: list[int], characters: list[str]):
    prev = None
    emitted = []
    for idx in ids:
        idx = int(idx)
        if idx != prev and idx != 0:
            emitted.append(characters[idx])
        prev = idx
    return base.normalize(''.join(emitted))


class TemporalCapture(diag.CTCCapture):
    """La invocacion explicita RCTC permanece INALTERADA; hooks solo lectura."""
    def __init__(self, gtc, rctc, decoder, torch, wanted):
        super().__init__(gtc, rctc, decoder, torch)
        self.wanted = set(wanted)
        self.offset = 0
        self.active_offset = None
        self.features = {}
        self.avg_texts = []
        self.max_fc_error = 0.0

    def _capture(self, module, args, output):
        if self.active_offset is not None:
            raise RuntimeError('Invocaciones RCTC reentrantes')
        self.active_offset = self.offset
        try:
            super()._capture(module, args, output)
            self.offset += args[0].shape[0]
        finally:
            self.active_offset = None

    def _fc(self, module, inputs, logits):
        if self._capture_active:
            if self.active_offset is None or len(inputs) != 1:
                raise RuntimeError('No puede asociarse el clasificador a una imagen')
            feat = inputs[0]
            if feat.ndim != 3 or logits.ndim != 3 or feat.shape[:2] != logits.shape[:2]:
                raise RuntimeError('Dimensiones FRM/logits incorrectas')
            if logits.shape[1] < 2:
                raise RuntimeError('RCTC tiene menos de dos pasos temporales')
            # Comprobar la equivalencia matematica de la proyeccion lineal
            # SOLO sobre el primer vector: sin cambiar pesos ni salidas.
            if not hasattr(self.rctc.fc, 'weight'):
                raise RuntimeError('fc no es una capa lineal')
            first = self.torch.nn.functional.linear(feat[:, 0], self.rctc.fc.weight, self.rctc.fc.bias)
            err = float((first.float() - logits[:, 0].float()).abs().max().item())
            self.max_fc_error = max(self.max_fc_error, err)
            if err > 0.001:
                raise RuntimeError(f'No se reconstruye RCTC.fc (error={err})')
            ids = logits.argmax(-1).detach().cpu().tolist()
            avg_ids = [row.copy() for row in ids]
            # Repetir EXACTAMENTE la operacion del experimento causal:
            # proyectar la media de vectores FRM, no promediar los logits
            # redondeados (equivalentes matematicamente, pero no bit a bit).
            mean_features = (feat[:, 0] + feat[:, 1]) * 0.5
            avg_first = self.torch.nn.functional.linear(
                mean_features, self.rctc.fc.weight, self.rctc.fc.bias)
            avg_first_ids = avg_first.argmax(-1).tolist()
            for i, index in enumerate(range(self.active_offset, self.active_offset + logits.shape[0])):
                avg_ids[i][0] = int(avg_first_ids[i])
                self.avg_texts.append(ctc_decode_ids(avg_ids[i], self.decoder.character))
                if index in self.wanted:
                    if index in self.features:
                        raise RuntimeError('Captura duplicada: ' + str(index))
                    self.features[index] = feat[i].detach().float().cpu()
        super()._fc(module, inputs, logits)


def infer_original_10k(recog, gtc, rctc, decoder, torch, manifest, labels):
    wanted = {i for i, row in enumerate(manifest) if row['image_path'] in labels}
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='gvis_rctc_persistence_dev_', dir=OUT) as td:
        root = Path(td)
        stage = root / 'all'; stage.mkdir()
        warm = root / 'warmup'; warm.mkdir()
        for i, r in enumerate(manifest):
            source = Path(r['_absolute'])
            name = f'{i:05d}{source.suffix.lower()}'
            (stage / name).symlink_to(source)
            if i < BATCH:
                (warm / name).symlink_to(source)
        with torch.inference_mode():
            for _ in range(2):
                old = recog(img_path=str(warm), batch_num=BATCH)
                if len(old) != BATCH:
                    raise RuntimeError('Warmup OpenOCR incompleto')
            torch.cuda.synchronize()
        start = time.perf_counter()
        with TemporalCapture(gtc, rctc, decoder, torch, wanted) as cap:
            with torch.inference_mode():
                gtc_results = recog(img_path=str(stage), batch_num=BATCH)
                torch.cuda.synchronize()
        probs, logits, texts = cap.flatten(EXPECTED_N, BATCH)
        if len(gtc_results) != EXPECTED_N or len(cap.avg_texts) != EXPECTED_N or cap.offset != EXPECTED_N:
            raise RuntimeError('No se han procesado exactamente las 10000 imagenes')
        if set(cap.features) != wanted:
            raise RuntimeError('Faltan capturas FRM para las cohortes seleccionadas')
        result = {}
        features = {}
        for i, r in enumerate(manifest):
            file = gtc_results[i]['file']
            if not Path(str(file)).stem.isdecimal() or int(Path(str(file)).stem) != i:
                raise RuntimeError('Orden de OpenOCR diferente del manifest original en ' + str(i))
            key = r['image_path']
            result[key] = (base.get_text(gtc_results[i]), texts[i], probs[i], logits[i], cap.avg_texts[i])
            if i in wanted:
                features[key] = cap.features[i]
        print(f'[INFERENCIA] 10000 HR originales en {time.perf_counter()-start:.1f} s', flush=True)
        return result, features, cap.max_fc_error


def cosine(torch, a, b):
    aa = a.float()
    bb = b.float()
    den = float(aa.norm().item() * bb.norm().item())
    return float((aa * bb).sum().item()) / den if den > 1e-12 else None


def rounded(value):
    return round(float(value), 7) if value is not None else ''


def first_emission_metrics(torch, path, group, row, p, logits, feat, chars):
    """Describir la primera emision CTC y su respaldo POSTERIOR; no usar GT."""
    runs, raw = diag.get_runs(p, logits, chars, torch)
    usable = [r for r in runs if r['char_norm']]
    if not usable:
        raise RuntimeError(f'Imagen seleccionada sin emision alfanumerica: {path}')
    r = usable[0]
    anchor = int(r['t_inicio'])
    ids = p.argmax(-1).tolist()
    cid = int(ids[anchor])
    if cid == 0 or chars[cid] != r['char_raw']:
        raise RuntimeError('No se puede localizar la primera emision CTC')
    tmax = len(ids)
    if feat.shape[0] != tmax:
        raise RuntimeError('Features y logits no alineados temporalmente')
    window_idx = list(range(anchor, min(tmax, anchor + WINDOW)))
    follow = window_idx[1:]
    first_prob = float(p[anchor, cid])
    pvals = [float(p[t, cid]) for t in follow]
    pbvals = [float(p[t, 0]) for t in follow]
    cos_list = [cosine(torch, feat[anchor], feat[t]) for t in follow]
    argmax_run = 0
    for t in range(anchor, tmax):
        if ids[t] != cid:
            break
        argmax_run += 1
    emitted_t = [int(a['t_inicio']) for a in runs if a['char_norm']]
    second_t = emitted_t[1] if len(emitted_t) > 1 else None
    max_follow = max(pvals) if pvals else None
    metrics = {
        'dataset': 'LRLPR-26', 'image_path': path, 'grupo': group,
        'track_id': row['track_id'], 'escenario': row['escenario'], 'formato': row['formato'],
        'gt': row['gt'], 'pred_original': row['prediccion_original'],
        'pred_frm_promedio': row['prediccion_frm_promedio'],
        'pred_selectivo': row['prediccion_seleccionada'],
        'particion_desarrollo': row['particion'],
        'politica_activada': row['politica_activada'],
        'T_ctc': tmax, 't_ancla': anchor,
        'caracter_primera_emision': chars[cid],
        'longitud_racha_argmax': argmax_run,
        't_segunda_emision': second_t if second_t is not None else '',
        'p_caracter_ancla': rounded(first_prob),
        'p_blank_ancla': rounded(p[anchor, 0]),
        'p_caracter_ancla_mas_1': rounded(pvals[0]) if pvals else '',
        'p_caracter_ancla_mas_2': rounded(pvals[1]) if len(pvals) > 1 else '',
        'p_caracter_ancla_mas_3': rounded(pvals[2]) if len(pvals) > 2 else '',
        'max_p_caracter_siguientes_5': rounded(max_follow),
        'media_p_caracter_siguientes_5': rounded(statistics.mean(pvals)) if pvals else '',
        'media_p_blank_siguientes_5': rounded(statistics.mean(pbvals)) if pbvals else '',
        'cociente_p_caracter_t1_t0': rounded(pvals[0] / max(1e-9, first_prob)) if pvals else '',
        'soporte_acumulado_6': rounded(first_prob + sum(pvals)),
        'coseno_frm_ancla_siguiente': rounded(cos_list[0]) if cos_list else '',
        'media_coseno_frm_siguientes_5': rounded(statistics.mean(v for v in cos_list if v is not None))
            if any(v is not None for v in cos_list) else '',
        'norma_frm_ancla': rounded(float(feat[anchor].norm())),
    }
    trace = []
    for t in range(tmax):
        vec = p[t]
        top = int(ids[t])
        cosp = cosine(torch, feat[anchor], feat[t])
        cosprev = cosine(torch, feat[t - 1], feat[t]) if t > 0 else None
        trace.append({
            'image_path': path, 'grupo': group, 'track_id': row['track_id'],
            'escenario': row['escenario'], 'formato': row['formato'],
            'caracter_ancla': chars[cid], 't_ancla': anchor,
            't': t, 'delta_t': t-anchor,
            'p_caracter_ancla': rounded(vec[cid]),
            'p_blank': rounded(vec[0]),
            'p_max': rounded(vec[top]),
            'argmax': chars[top],
            'margen_logit_caracter_blank': rounded(logits[t, cid] - logits[t, 0]),
            'entropia': rounded(float(-(vec * vec.clamp_min(1e-12).log()).sum())),
            'coseno_frm_ancla': rounded(cosp),
            'coseno_frm_anterior': rounded(cosprev),
        })
    if base.normalize(raw) != row['prediccion_original']:
        raise RuntimeError('Emisiones CTC y prediccion anterior no coinciden: ' + path)
    return metrics, trace


def median(vals):
    return rounded(statistics.median(vals)) if vals else ''


def quantile(vals, frac):
    if not vals:
        return ''
    vals = sorted(vals)
    pos = (len(vals)-1) * frac
    lo = int(pos)
    hi = min(len(vals)-1, lo+1)
    return rounded(vals[lo] + (pos-lo) * (vals[hi]-vals[lo]))


def summarize_groups(rows):
    keys = ('p_caracter_ancla', 'p_blank_ancla', 'p_caracter_ancla_mas_1',
            'p_caracter_ancla_mas_2', 'max_p_caracter_siguientes_5',
            'media_p_caracter_siguientes_5', 'media_p_blank_siguientes_5',
            'cociente_p_caracter_t1_t0', 'soporte_acumulado_6',
            'coseno_frm_ancla_siguiente', 'media_coseno_frm_siguientes_5',
            'longitud_racha_argmax', 't_ancla')
    groups = defaultdict(list)
    for r in rows:
        groups[(r['grupo'], r['escenario'], r['formato'])].append(r)
        groups[(r['grupo'], 'TODOS', r['formato'])].append(r)
    summaries = []
    for (group, scene, layout), items in sorted(groups.items()):
        out = {'grupo': group, 'escenario': scene, 'formato': layout,
               'n_imagenes': len(items),
               'n_tracks': len({r['track_id'] for r in items}),
               'n_matriculas': len({r['gt'] for r in items})}
        for key in keys:
            values = [float(r[key]) for r in items if r[key] != '']
            out['mediana_' + key] = median(values)
            out['q25_' + key] = quantile(values, .25)
            out['q75_' + key] = quantile(values, .75)
        summaries.append(out)
    return summaries


def summarize_by_plate(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['grupo'], r['formato'], r['gt'])].append(r)
    data = []
    for (g, fmt, gt), items in sorted(grouped.items()):
        data.append({
            'grupo': g, 'formato': fmt, 'matricula': gt,
            'n_vistas': len(items), 'n_tracks': len(set(r['track_id'] for r in items)),
            'mediana_p_ancla': median([float(r['p_caracter_ancla']) for r in items]),
            'mediana_p_siguiente': median([float(r['p_caracter_ancla_mas_1']) for r in items if r['p_caracter_ancla_mas_1'] != '']),
            'mediana_soporte_posterior': median([float(r['media_p_caracter_siguientes_5']) for r in items if r['media_p_caracter_siguientes_5'] != '']),
            'mediana_coseno_frm_siguiente': median([float(r['coseno_frm_ancla_siguiente']) for r in items if r['coseno_frm_ancla_siguiente'] != '']),
            'mediana_longitud_racha': median([float(r['longitud_racha_argmax']) for r in items]),
        })
    return data


def visualizations(rows, traces, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    groups = ('mercosur_corregido', 'brazilian_perjudicado',
              'brazilian_corregido', 'control_correcto_activado')
    descriptions = {'mercosur_corregido': 'Mercosur corregido',
                    'brazilian_perjudicado': 'Brazilian perjudicado',
                    'brazilian_corregido': 'Brazilian corregido',
                    'control_correcto_activado': 'Controles activados'}
    cols = ('p_caracter_ancla_mas_1', 'media_p_caracter_siguientes_5',
            'coseno_frm_ancla_siguiente')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col, title in zip(axes, cols,
               ('p del caracter en t+1', 'Soporte posterior medio (5 pasos)', 'Coseno FRM t/t+1')):
        data = [[float(r[col]) for r in rows if r['grupo'] == group and r[col] != ''] for group in groups]
        if any(data):
            ax.boxplot(data, tick_labels=[descriptions[g] for g in groups], showfliers=False)
        ax.tick_params(axis='x', labelrotation=25)
        ax.set_title(title)
    fig.suptitle('Persistencia temporal RCTC · cohortes retrospectivas')
    fig.tight_layout()
    fig.savefig(folder/'distribuciones_persistencia.png', dpi=165)
    plt.close(fig)

    profiles = defaultdict(list)
    for r in traces:
        if r['grupo'] in groups and 0 <= int(r['delta_t']) < WINDOW:
            profiles[(r['grupo'], int(r['delta_t']))].append(float(r['p_caracter_ancla']))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for g in groups:
        x = []
        y = []
        for t in range(WINDOW):
            values = profiles[(g,t)]
            if values:
                x.append(t)
                y.append(statistics.median(values))
        if x:
            ax.plot(x, y, marker='o', label=f'{descriptions[g]} (n={sum(r["grupo"] == g for r in rows)})')
    ax.set_xlabel('Pasos CTC desde la primera emision alfanumerica')
    ax.set_ylabel('Mediana p(primer caracter)')
    ax.set_ylim(0, 1.02)
    ax.set_title('Evolucion temporal de la primera emision · descriptivo')
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder/'trayectorias_primer_caracter.png', dpi=165)
    plt.close(fig)


def main():
    start = time.perf_counter()
    print('=== GVIS / SVTRv2-SMALL / PERSISTENCIA TEMPORAL RCTC ===', flush=True)
    print('[SEGURIDAD] Sin entrenamiento, pesos fijos, imagenes originales; solo observacion', flush=True)
    print('[DATOS] 10000 HR LRLPR-26 desarrollo ORIGINAL; NO validacion posterior ni test', flush=True)
    if (OUT.exists() and any(OUT.iterdir())) or ZIP.exists():
        raise FileExistsError('Las salidas ya existen. No se sobrescribiran: ' + str(OUT))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('La tarea necesita GPU CUDA')
    if base.git_commit(base.OPENOCR) != base.EXPECTED_COMMIT:
        raise RuntimeError('El checkout OpenOCR es distinto del previamente validado')
    if base.digest(base.WEIGHTS) != base.EXPECTED_SHA:
        raise RuntimeError('El checkpoint preentrenado ha cambiado')
    history, meta = read_verified_history()
    manifest = ext.load_manifest()  # solo primera validacion, nunca test
    reference_rows = base.read_csv(diag.LRLPR_REFERENCE,
        ['image_path','gt','gtc','rctc','rctc_raw','track_id'], EXPECTED_N)
    references = {r['image_path']:r for r in reference_rows}
    if len(references) != EXPECTED_N:
        raise RuntimeError('Referencia con imagenes duplicadas')
    labels, counts = select_cohorts(history, manifest, references)
    print('[COHORTES]', dict(counts), 'total=',len(labels),flush=True)
    recog, _, torch = base.load_model()
    gtc, rctc, decoder = diag.load_ctc_decoder_and_modules(recog)
    print('[MODELO]', torch.cuda.get_device_name(0), 'RCTC blank=0; checkpoint SHA256 validado',flush=True)
    print('[INFERENCIA] Reproduciendo 10000 HR en los mismos lotes de 8',flush=True)
    result, features, max_fc_err = infer_original_10k(recog, gtc, rctc, decoder, torch, manifest, labels)
    print('[VALIDACION] Comparando GTC, RCTC y promedio FRM con las referencias',flush=True)
    for path, (g, c, probs, logits, avg) in result.items():
        ref = references[path]
        row = history[path]
        if base.normalize(g) != ref['gtc'] or base.normalize(c) != ref['rctc']:
            raise RuntimeError('No reproduce GTC/RCTC: ' + path)
        if avg != row['prediccion_frm_promedio']:
            raise RuntimeError('No reproduce el promedio FRM: ' + path)
        if base.normalize(c) != row['prediccion_original']:
            raise RuntimeError('Prediccion de historial diferente: ' + path)
    print('[BASELINE] Reproduccion exacta GTC+RCTC+promedio FRM: 10000/10000',flush=True)
    metrics, traces = [], []
    for i, (path, group) in enumerate(sorted(labels.items())):
        row = history[path]
        gtc_text, rctc_text, probs, logits, avg = result[path]
        measurement, seq = first_emission_metrics(torch, path, group, row, probs, logits, features[path],decoder.character)
        metrics.append(measurement)
        traces.extend(seq)
        if (i+1) % 200 == 0:
            print(f'[ANALISIS] {i+1}/{len(labels)} imagenes', flush=True)
    if len(metrics) != len(labels):
        raise RuntimeError('No se analizaron todas las cohortes')
    group_summary = summarize_groups(metrics)
    plate_summary = summarize_by_plate(metrics)
    OUT.mkdir(parents=True, exist_ok=True)
    cohort_rows = [{
        'dataset':'LRLPR-26','image_path':path,'grupo':labels[path],
        'escenario':history[path]['escenario'],'formato':history[path]['formato'],
        'track_id':history[path]['track_id'],'gt':history[path]['gt'],
        'pred_original':history[path]['prediccion_original'],
        'pred_selectivo':history[path]['prediccion_seleccionada'],
        'corregida':history[path]['corregida'],
        'perjudicada':history[path]['perjudicada'],
    } for path in sorted(labels)]
    csv_out(OUT/'casos_seleccionados.csv',cohort_rows)
    csv_out(OUT/'trayectorias_ctc_completas.csv',traces)
    csv_out(OUT/'metricas_persistencia_por_imagen.csv',metrics)
    csv_out(OUT/'estadisticas_por_cohorte_y_formato.csv',group_summary)
    csv_out(OUT/'estadisticas_por_matricula.csv',plate_summary)
    visualizations(metrics, traces, OUT/'visuales')
    metadata = {
        'experimento':'Persistencia temporal del primer caracter en SVTRv2-Small RCTC',
        'hipotesis':'El apoyo temporal posterior podria ser distinto para prefijos espurios y caracteres legitimos',
        'tipo':'Diagnostico descriptivo RETROSPECTIVO, ninguna regla o umbral entrenado',
        'modelo':'SVTRv2-Small pesos congelados, GTC y RCTC originales',
        'dataset':'LRLPR-26 primera validacion HR (desarrollo; 10000 imagenes)',
        'cohortes':dict(counts), 'n_analizadas':len(metrics),
        'n_trazas_temporales':len(traces),'n_matriculas_unicas':len(set(r['gt'] for r in metrics)),
        'reproduccion':{'GTC':EXPECTED_N,'RCTC':EXPECTED_N,'promedio_FRM':EXPECTED_N},
        'error_max_reconstruccion_fc':max_fc_err,
        'fichero_previo':meta,
        'sha256_manifest':sha256_file(ext.MANIFEST),
        'sha256_referencia_rctc':sha256_file(diag.LRLPR_REFERENCE),
        'sha256_checkpoint':base.EXPECTED_SHA,
        'restricciones':{
            'finetuning':False,'cambiar_pesos':False,'editar_imagenes':False,
            'editar_inferencia':False,'etiqueta_de_formato_para_inferencia':False,
            'gt_para_inferencia':False,'validacion_congelada_posterior':False,
            'test_reservado':False},
        'advertencias':[
          'Cohortes seleccionadas con el GT a posteriori; no sirven como identificador de errores en inferencia.',
          'Las cinco vistas de un track son dependientes: consultar tambien estadisticas por matricula.',
          'Comparar Mercosur corregidas con Brazilian perjudicadas esta confundido por el formato.',
          'Una mayor persistencia de un caracter no demuestra que sea verdadero.',
          'El muestreo de controles es determinista por SHA256 y usa una imagen por matricula y estrato.',
          'La validacion posterior ya examinada no puede reutilizarse como test independiente.',
        ],
        'duracion_s':round(time.perf_counter()-start,1),
    }
    (OUT/'resumen.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines = [
        '# GVIS / SVTRv2-Small / Persistencia temporal del primer caracter RCTC', '',
        '**Diagnostico observacional** sobre las 10000 HR de desarrollo LRLPR-26.',
        'Sin modificar modelo, pesos, imagenes ni predicciones.', '',
        '## Reproduccion',
        '- GTC: 10000/10000; RCTC: 10000/10000; promedio FRM: 10000/10000.',
        f'- Error maximo de reconstruccion del clasificador fc: {max_fc_err:.8f}.', '',
        '## Cohortes', '',
        '| Cohorte | Imagenes |', '|---|---:|',
    ]
    for group,n in sorted(counts.items()):
        lines.append(f'| {group} | {n} |')
    lines += ['', '## Resultados descriptivos (medianas por imagen)', '',
              '| Cohorte | N | p(caracter ancla) | p(caracter t+1) | Soporte posterior medio | Coseno FRM siguiente |',
              '|---|---:|---:|---:|---:|---:|']
    for r in group_summary:
        if r['escenario'] == 'TODOS':
            lines.append(f'| {r["grupo"]} ({r["formato"]}) | {r["n_imagenes"]} | '
                         f'{r["mediana_p_caracter_ancla"]} | {r["mediana_p_caracter_ancla_mas_1"]} | '
                         f'{r["mediana_media_p_caracter_siguientes_5"]} | '
                         f'{r["mediana_coseno_frm_ancla_siguiente"]} |')
    lines += ['', '## Interpretacion cautelosa',
              'Estas metricas NO constituyen por si solas una regla de correccion.',
              'La primera emision CTC puede ocupar un solo paso aun si es legitima.',
              'Los resultados por formato y matricula permiten evaluar solapamientos y dependencia entre vistas.',
              'No se han usado imagenes del test ni de la validacion congelada posterior.', '',
              '## Proxima decision',
              'Buscar evidencia consistente dentro de cada formato y entre matriculas.',
              'Si no existe separacion robusta, conservar la politica FRM actual y priorizar inserciones internas.', '']
    (OUT/'informe.md').write_text('\n'.join(lines),encoding='utf-8')
    files = sorted(p for p in OUT.rglob('*') if p.is_file())
    (OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha256_file(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf-8')
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():
                z.write(p, arcname=OUT.name + '/' + p.relative_to(OUT).as_posix())
    print('[RESULTADOS]',len(metrics),'imagenes,',len(traces),'posiciones temporales',flush=True)
    print('[ZIP]',ZIP,flush=True)
    print('[DURACION]',round(time.perf_counter()-start,1),'segundos',flush=True)


if __name__ == '__main__':
    main()
