#!/usr/bin/env python3
"""GVIS: intervenciones contrafactuales sobre la primera posicion RCTC/FRM.

Ruta en cluster:
  scripts/analysis/svtrv2/evaluate_svtrv2_small_rctc_frm_ctc_prefix_causal.py
Task: GVIS: Ejecutar en GPU (sin argumentos de linea de comandos).

DATOS DE DESARROLLO: ELPD V17 (733 ejemplos, reproducidos en los lotes
historicos de 735) y LRLPR-26_LPO/val_manifest.csv (10.000 HR originales).
NO se consulta la validacion congelada posterior ni el test reservado.

Diseno causal, exploratorio y CONGELADO antes de ejecutar:
- RCTC greedy original, como control.
- Fuerza CTC blank en el paso temporal t=0 (solo esa posicion).
- Reemplaza el vector FRM post-reordenamiento en t=0 por la media con t=1.
- Reemplaza ese vector por el de t=1.
- Ablacion de ese vector a ceros (antes de RCTC.fc).
- Controles de posicion al final de la secuencia: fuerza blank en t=T-1
  y sustituye su vector FRM por el de t=T-2.

Los vectores contrafactuales pasan por el clasificador ORIGINAL congelado
RCTC.fc; no se alteran los tensores de la inferencia original, el modelo,
los pesos, el encoder, las imagenes ni los lotes. La politica no utiliza
GT ni formato para decidir la intervencion: se aplica a TODAS las muestras.
El GT solo sirve para analizar los resultados retrospectivamente.

No se debe interpretar el efecto como una identificacion causal del modulo
FRM en su conjunto: se interviene en la representacion salida de FRM,
antes del clasificador, no en la atencion FRM ni en sus pesos.

Dependencias en la misma carpeta:
  analyze_svtrv2_small_gtc_decoder.py
  evaluate_svtrv2_small_gtc_rctc_lrlpr26.py
  analyze_svtrv2_small_rctc_blank_alignment.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
import tempfile
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as base
import analyze_svtrv2_small_rctc_blank_alignment as diag
import evaluate_svtrv2_small_gtc_rctc_lrlpr26 as ext

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
OUT = PROJECT / 'results/analysis/SVTRv2/intervencion_causal_prefijos_frm_ctc'
ZIP = OUT.parent / 'SVTRv2_Small_Intervencion_Causal_Prefijos_FRM_CTC.zip'
BATCH = 8
EXPECTED_ELPD = 733
EXPECTED_LRLPR = 10000
VARIANTS = (
    'original',
    'ctc_blank_t0',
    'frm_media_t0_t1',
    'frm_sustituir_t0_t1',
    'frm_cero_t0',
    'ctc_blank_tfinal_control',
    'frm_sustituir_tfinal_anterior_control',
)


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def decode_ids(ids, characters):
    """CTC greedy: contraer repeticiones ANTES de eliminar blank=0."""
    previous = None
    emitted = []
    for value in ids:
        idx = int(value)
        if idx != previous and idx != 0:
            emitted.append(characters[idx])
        previous = idx
    raw = ''.join(emitted)
    return raw, base.normalize(raw)


def classifier_projection(torch, x, fc):
    """Reutiliza exactamente fc.weight y fc.bias, sin ejecutar otro hook."""
    return torch.nn.functional.linear(x, fc.weight, fc.bias)


def counterfactual_ids(logits, features, fc, torch):
    """Solo cambia el ID greedy en t=0 o t=T-1.

    Calcular logits contrafactuales para UNA posicion temporal es exactamente
    equivalente a reemplazar el vector FRM antes de fc y decodificar la
    secuencia completa, ya que RCTC.fc actua independientemente por posicion.
    No es una modificacion del forward original.
    """
    if logits.ndim != 3 or features.ndim != 3 or logits.shape[:2] != features.shape[:2]:
        raise RuntimeError(f'Dimensiones incompatibles: fc={tuple(logits.shape)}, FRM={tuple(features.shape)}')
    b, t, vocab = logits.shape
    if t < 2 or vocab < 2:
        raise RuntimeError('RCTC necesita >=2 posiciones y >=2 clases')
    if getattr(fc, 'weight', None) is None or features.shape[-1] != fc.weight.shape[1] or vocab != fc.weight.shape[0]:
        raise RuntimeError('RCTC.fc no presenta una proyeccion lineal esperada')
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(features).all()):
        raise RuntimeError('RCTC tiene activaciones no finitas')
    # Comprobacion operacional: la proyeccion de la misma caracteristica debe
    # reproducir los logits reales antes de aplicar intervenciones.
    first_reconstructed = classifier_projection(torch, features[:, 0], fc)
    last_reconstructed = classifier_projection(torch, features[:, -1], fc)
    reconstruction_error = max(
        float((first_reconstructed.float() - logits[:, 0].float()).abs().max()),
        float((last_reconstructed.float() - logits[:, -1].float()).abs().max()),
    )
    if reconstruction_error > 1e-3:
        raise RuntimeError(f'fc(weight,bias) no reproduce logits originales: {reconstruction_error:.6f}')
    original_ids = logits.argmax(dim=-1)
    if not torch.equal(first_reconstructed.argmax(-1), original_ids[:, 0]) or not torch.equal(last_reconstructed.argmax(-1), original_ids[:, -1]):
        raise RuntimeError('Inconsistencia argmax fc original / captura')
    first = features[:, 0]
    second = features[:, 1]
    penultimate = features[:, -2]
    masks = {
        'original': original_ids,
        'ctc_blank_t0': original_ids.clone(),
        'frm_media_t0_t1': original_ids.clone(),
        'frm_sustituir_t0_t1': original_ids.clone(),
        'frm_cero_t0': original_ids.clone(),
        'ctc_blank_tfinal_control': original_ids.clone(),
        'frm_sustituir_tfinal_anterior_control': original_ids.clone(),
    }
    masks['ctc_blank_t0'][:, 0] = 0
    masks['frm_media_t0_t1'][:, 0] = classifier_projection(torch, (first + second) * 0.5, fc).argmax(-1)
    masks['frm_sustituir_t0_t1'][:, 0] = classifier_projection(torch, second, fc).argmax(-1)
    masks['frm_cero_t0'][:, 0] = classifier_projection(torch, torch.zeros_like(first), fc).argmax(-1)
    masks['ctc_blank_tfinal_control'][:, -1] = 0
    masks['frm_sustituir_tfinal_anterior_control'][:, -1] = classifier_projection(torch, penultimate, fc).argmax(-1)
    if set(masks) != set(VARIANTS):
        raise RuntimeError('Variantes CTC incompletas')
    return {k: v.detach().cpu().tolist() for k, v in masks.items()}, reconstruction_error


class CausalCapture(diag.CTCCapture):
    """Hooks pasivos; todas las intervenciones se calculan sobre copias."""
    def __init__(self, gtc, rctc, decoder, torch):
        super().__init__(gtc, rctc, decoder, torch)
        self.variants_batches = []
        self.trace_batches = []
        self.max_fc_reconstruction_error = 0.0

    def _fc(self, _module, inputs, logits):
        if self._capture_active:
            if not inputs or not self.torch.is_tensor(inputs[0]):
                raise RuntimeError('Sin representacion FRM en entrada de RCTC.fc')
            features = inputs[0]
            ids_by_variant, err = counterfactual_ids(logits, features, self.rctc.fc, self.torch)
            self.max_fc_reconstruction_error = max(self.max_fc_reconstruction_error, err)
            b = logits.shape[0]
            decoded = []
            original_ids = ids_by_variant['original']
            p0 = logits[:, 0].float().softmax(-1)
            p_end = logits[:, -1].float().softmax(-1)
            for i in range(b):
                sample = {}
                for name in VARIANTS:
                    raw, normalized = decode_ids(ids_by_variant[name][i], self.decoder.character)
                    sample[name] = {
                        'raw': raw,
                        'pred': normalized,
                        'pasos_alterados': sum(x != y for x, y in zip(original_ids[i], ids_by_variant[name][i])),
                        'primer_id': ids_by_variant[name][i][0],
                        'ultimo_id': ids_by_variant[name][i][-1],
                    }
                decoded.append(sample)
            traces = []
            with self.torch.no_grad():
                diff_norm = (features[:, 0].float() - features[:, 1].float()).norm(dim=-1)
                original_norm = features[:, 0].float().norm(dim=-1)
                for i in range(b):
                    row0 = p0[i]
                    maxid = int(logits[i, 0].argmax())
                    traces.append({
                        't_ctc': logits.shape[1],
                        'id_inicial_original': maxid,
                        'caracter_inicial_original': self.decoder.character[maxid],
                        'pblank_t0': round(float(row0[0]), 7),
                        'pmax_t0': round(float(row0[maxid]), 7),
                        'margen_max_blank_t0': round(float(logits[i, 0, maxid] - logits[i, 0, 0]), 7),
                        'entropia_t0': round(float(-(row0 * row0.clamp_min(1e-12).log()).sum()), 7),
                        'distancia_frm_t0_t1': round(float(diff_norm[i]), 7),
                        'norma_frm_t0': round(float(original_norm[i]), 7),
                        'pblank_tfinal': round(float(p_end[i, 0]), 7),
                    })
            self.variants_batches.append(decoded)
            self.trace_batches.append(traces)
        # La clase base sigue verificando la captura exacta de logits y
        # probabilidades y NO modifica el resultado original de RCTC.fc.
        super()._fc(_module, inputs, logits)

    def flat_variants(self, n, batch_size):
        expected = (n + batch_size - 1) // batch_size
        if len(self.variants_batches) != expected or len(self.trace_batches) != expected:
            raise RuntimeError('Lotes de contrafactuales incompletos')
        variants, traces = [], []
        for i, (a, b) in enumerate(zip(self.variants_batches, self.trace_batches)):
            target = min(batch_size, n - i * batch_size)
            if len(a) != target or len(b) != target:
                raise RuntimeError(f'Lote causal {i} inesperado')
            variants.extend(a)
            traces.extend(b)
        return variants, traces


def infer_elpd(recog, smtr, gtc, rctc, decoder, torch, v17, historical):
    previous_out = base.OUT
    base.OUT = OUT
    try:
        with CausalCapture(gtc, rctc, decoder, torch) as capture:
            gtc_results, _ = base.full_inference(recog, smtr, torch, historical, v17)
        expected_batches = 2 + (735 + BATCH - 1) // BATCH
        if len(capture.prob_batches) != expected_batches or len(capture.variants_batches) != expected_batches:
            raise RuntimeError('ELPD: warmup/batches diferentes del baseline historico')
        if any(capture.prob_batches[i].shape[0] != BATCH for i in range(2)):
            raise RuntimeError('ELPD: warmup incorrecto')
        # base.full_inference ejecuta 2 calentamientos de 8 muestras con los hooks activos.
        for attr in ('prob_batches', 'logit_batches', 'variants_batches', 'trace_batches'):
            del getattr(capture, attr)[:2]
        del capture.texts[:2 * BATCH]
        _probs, logits, texts = capture.flatten(735, BATCH)
        variants, traces = capture.flat_variants(735, BATCH)
        output = {}
        for i, r in enumerate(historical):
            key = base.pathkey(r['image_path'])
            if key not in v17:
                continue
            output[key] = (base.get_text(gtc_results[key]), texts[i], logits[i], variants[i], traces[i])
        if len(output) != EXPECTED_ELPD:
            raise RuntimeError('ELPD: no hay 733 predicciones V17')
        return output, capture.max_fc_reconstruction_error
    finally:
        base.OUT = previous_out


def infer_lrlpr(recog, gtc, rctc, decoder, torch, manifest):
    with tempfile.TemporaryDirectory(prefix='svtrv2_causal_development_', dir=OUT) as td:
        root = Path(td)
        staged, warm = root / 'all', root / 'warmup'
        staged.mkdir(); warm.mkdir()
        for i, r in enumerate(manifest):
            source = Path(r['_absolute'])
            filename = f'{i:05d}{source.suffix.lower()}'
            (staged / filename).symlink_to(source)
            if i < BATCH:
                (warm / filename).symlink_to(source)
        with torch.inference_mode():
            for _ in range(2):
                if len(recog(img_path=str(warm), batch_num=BATCH)) != BATCH:
                    raise RuntimeError('LRLPR: fallo de warmup')
            torch.cuda.synchronize()
        start = time.perf_counter()
        with CausalCapture(gtc, rctc, decoder, torch) as capture:
            with torch.inference_mode():
                gtc_results = recog(img_path=str(staged), batch_num=BATCH)
                torch.cuda.synchronize()
        _probs, logits, texts = capture.flatten(EXPECTED_LRLPR, BATCH)
        variants, traces = capture.flat_variants(EXPECTED_LRLPR, BATCH)
        if len(gtc_results) != EXPECTED_LRLPR:
            raise RuntimeError('LRLPR: 10000 imagenes requeridas')
        output = {}
        for i, r in enumerate(manifest):
            record = gtc_results[i]
            if not isinstance(record, dict) or not record.get('file') or not Path(str(record['file'])).stem.isdecimal() or int(Path(str(record['file'])).stem) != i:
                raise RuntimeError('Orden OpenOCR diferente del manifest original en ' + str(i))
            output[r['image_path']] = (base.get_text(record), texts[i], logits[i], variants[i], traces[i])
        print(f'[LRLPR] 10000 HR de desarrollo; {time.perf_counter()-start:.1f} segundos', flush=True)
        return output, capture.max_fc_reconstruction_error


def cohort_label(gt, pred):
    """SOLO etiquetado retrospectivo para informe, nunca selecciona intervencion."""
    if pred == 'C' + gt:
        return 'C_espuria_inicial'
    if pred == gt and gt.startswith('C'):
        return 'C_inicial_legitima'
    if len(pred) == len(gt) + 1 and pred[1:] == gt:
        return 'otro_prefijo_espurio'
    if pred == gt:
        return 'original_correcta'
    if base.error_type(gt, pred) == 'insercion_pura':
        return 'otras_inserciones'
    if base.error_type(gt, pred) == 'omision_pura':
        return 'omisiones_originales'
    return 'otros_errores'


def evaluate_predictions(elpd, lrlpr, elpd_ref, lrlpr_ref, manifest, characters, torch):
    rows = []
    firstrows = []
    german_rows = []
    track_map = {r['image_path']: r for r in manifest}
    german = {base.pathkey(path): (label, kind) for label, path, kind, status in base.COHORT if status == 'confirmado'}
    for ds, samples, refs in (('ELPD', elpd, elpd_ref), ('LRLPR-26', lrlpr, lrlpr_ref)):
        if set(samples) != set(refs):
            raise RuntimeError(f'{ds}: no coinciden muestras de inferencia y baseline')
        for i, (path, record) in enumerate(sorted(samples.items())):
            gtc_raw, ctc_raw, logits, variants, trace = record
            reference = refs[path]
            gt = reference['gt_v17'] if ds == 'ELPD' else reference['gt']
            if base.normalize(gtc_raw) != reference['gtc'] or base.normalize(ctc_raw) != reference['rctc']:
                raise RuntimeError(f'Baseline GTC/RCTC NO reproduce {ds} {path}')
            if variants['original']['pred'] != reference['rctc']:
                raise RuntimeError(f'CTC greed original distinto en {ds} {path}')
            # Comparacion independiente de decoding sobre todos los logits originales.
            _raw, independently_decoded = decode_ids(logits.argmax(-1).tolist(), characters)
            if independently_decoded != reference['rctc']:
                raise RuntimeError(f'Logits capturados no reproducen {ds} {path}')
            if ds == 'LRLPR-26':
                r = track_map[path]
                scenario, layout, track = r['_scenario'], r['_layout'], r['_track']
            else:
                scenario, layout, track = '', '', ''
            original = variants['original']['pred']
            base_distance = base.edit_distance(gt, original)
            base_error = base.error_type(gt, original)
            group = cohort_label(gt, original)
            common = {'dataset': ds, 'image_path': path, 'track_id': track,
                      'escenario': scenario, 'formato': layout, 'gt': gt,
                      'cohorte': group, 'original': original,
                      'error_original': base_error, 'ed_original': base_distance,
                      'cluster_id': (gt if ds == 'ELPD' else track)}
            firstrows.append({**common, **trace,
                              'primer_id_ctc_original': variants['original']['primer_id'],
                              'ultimo_id_ctc_original': variants['original']['ultimo_id']})
            for name in VARIANTS:
                result = variants[name]
                pred = result['pred']
                distance = base.edit_distance(gt, pred)
                error = base.error_type(gt, pred)
                row = {**common, 'variante': name, 'prediccion': pred,
                       'prediccion_raw': result['raw'],
                       'error': error, 'ed': distance, 'exacta': int(distance == 0),
                       'corregida': int(base_distance > 0 and distance == 0),
                       'perjudicada': int(base_distance == 0 and distance > 0),
                       'insercion_corregida': int(base_error == 'insercion_pura' and distance == 0),
                       'omision_nueva': int(base_error != 'omision_pura' and error == 'omision_pura'),
                       'insercion_nueva': int(base_error != 'insercion_pura' and error == 'insercion_pura'),
                       'pasos_ctc_alterados': result['pasos_alterados'],
                       'id_inicial_nuevo': result['primer_id'],
                       'id_final_nuevo': result['ultimo_id'],
                       'caracteres_gt': len(gt)}
                rows.append(row)
                if ds == 'ELPD' and path in german:
                    label, kind = german[path]
                    german_rows.append({**row, 'id_caso': label, 'tipo_cohorte_alemana': kind})
        print(f'[VERIFICACION] {ds}: {len(samples)}/{len(refs)} predicciones GTC y RCTC reproducidas', flush=True)
    if len(rows) != (EXPECTED_ELPD + EXPECTED_LRLPR) * len(VARIANTS):
        raise RuntimeError('Tabla de variantes incompleta')
    return rows, firstrows, german_rows


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for key, batch in sorted(groups.items()):
        count = len(batch)
        correct = sum(r['exacta'] for r in batch)
        dist = sum(r['ed'] for r in batch)
        denominator = sum(r['caracteres_gt'] for r in batch)
        output.append({**dict(zip(keys, key)),
            'n': count, 'correctas': correct,
            'EM_pct': round(100 * correct / count, 5),
            'CER_pct': round(100 * dist / denominator, 5),
            'corregidas': sum(r['corregida'] for r in batch),
            'perjudicadas': sum(r['perjudicada'] for r in batch),
            'inserciones_puras_corregidas': sum(r['insercion_corregida'] for r in batch),
            'omisiones_puras_nuevas': sum(r['omision_nueva'] for r in batch),
            'inserciones_puras_nuevas': sum(r['insercion_nueva'] for r in batch),
            'predicciones_cambiadas': sum(r['prediccion'] != r['original'] for r in batch),
            'pasos_ctc_alterados': sum(r['pasos_ctc_alterados'] for r in batch),
        })
    return output


def bootstrap_paired(rows, repetitions=600, seed=1942):
    """Bootstrap descriptivo por cluster, pareado contra original.

    En LRLPR un cluster es el track completo (cinco HR). En ELPD se agrupa
    por GT para reducir dependencia entre ejemplares con la misma matricula.
    """
    out = []
    rng = random.Random(seed)
    for ds in ('ELPD', 'LRLPR-26'):
        grouped = defaultdict(dict)
        for r in rows:
            if r['dataset'] != ds:
                continue
            key = r['cluster_id']
            v = r['variante']
            item = grouped[key].setdefault(v, [0, 0, 0, 0, 0])
            item[0] += 1
            item[1] += r['exacta']
            item[2] += r['ed']
            item[3] += r['caracteres_gt']
            item[4] += r['corregida'] - r['perjudicada']
        ids = sorted(grouped)
        if not ids:
            raise RuntimeError('Bootstrap sin grupos')
        original = 'original'
        for group in grouped.values():
            if set(group) != set(VARIANTS) or len({group[v][0] for v in VARIANTS}) != 1:
                raise RuntimeError('Bootstrap pareado inconsistente')
        for variant in VARIANTS:
            if variant == original:
                continue
            em_deltas, cer_deltas = [], []
            for _ in range(repetitions):
                sampled = [grouped[ids[rng.randrange(len(ids))]] for _ in range(len(ids))]
                n = sum(g[variant][0] for g in sampled)
                length = sum(g[variant][3] for g in sampled)
                d_em = sum(g[variant][1] - g[original][1] for g in sampled)
                d_cer = sum(g[variant][2] - g[original][2] for g in sampled)
                em_deltas.append(100 * d_em / n)
                cer_deltas.append(100 * d_cer / length)
            em_deltas.sort(); cer_deltas.sort()
            lo = max(0, int(0.025 * repetitions))
            hi = min(repetitions - 1, int(0.975 * repetitions))
            out.append({'dataset': ds, 'variante': variant, 'n_clusters': len(ids),
                        'bootstrap_repeticiones': repetitions,
                        'delta_em_pp_p025': round(em_deltas[lo], 5),
                        'delta_em_pp_p975': round(em_deltas[hi], 5),
                        'delta_cer_pp_p025': round(cer_deltas[lo], 5),
                        'delta_cer_pp_p975': round(cer_deltas[hi], 5)})
    return out


def make_figures(global_summary, cohort_summary, root):
    import matplotlib.pyplot as plt
    root.mkdir(parents=True, exist_ok=True)
    for dataset in ('ELPD', 'LRLPR-26'):
        data = {r['variante']: r for r in global_summary if r['dataset'] == dataset}
        if set(data) != set(VARIANTS):
            raise RuntimeError('Metricas sin todas las variantes')
        names = [name.replace('_', '\n', 1) for name in VARIANTS]
        deltas = [data[k]['EM_pct'] - data['original']['EM_pct'] for k in VARIANTS]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.bar(range(len(VARIANTS)), deltas)
        ax.set_xticks(range(len(VARIANTS)), names, rotation=22, ha='right', fontsize=8)
        ax.axhline(0, color='gray', linewidth=0.8)
        ax.set_ylabel('Cambio EM respecto a RCTC (puntos porcentuales)')
        ax.set_title(f'SVTRv2-Small RCTC — intervenciones contrafactuales, {dataset}')
        fig.tight_layout()
        fig.savefig(root / f'delta_em_{dataset.replace("-", "_")}.png', dpi=160)
        plt.close(fig)
    data = [r for r in cohort_summary if r['dataset'] == 'LRLPR-26' and r['cohorte'] in ('C_espuria_inicial', 'C_inicial_legitima') and r['variante'] != 'original']
    if data:
        names = [x for x in VARIANTS if x != 'original']
        a = {r['variante']: r for r in data if r['cohorte'] == 'C_espuria_inicial'}
        b = {r['variante']: r for r in data if r['cohorte'] == 'C_inicial_legitima'}
        fig, ax = plt.subplots(figsize=(12, 4.5))
        xx = list(range(len(names)))
        ax.bar([i - 0.2 for i in xx], [a[k]['corregidas'] if k in a else 0 for k in names], width=0.4, label='C espurias corregidas')
        ax.bar([i + 0.2 for i in xx], [b[k]['perjudicadas'] if k in b else 0 for k in names], width=0.4, label='C iniciales legitimas perjudicadas')
        ax.set_xticks(xx, [k.replace('_', '\n', 1) for k in names], rotation=22, ha='right', fontsize=8)
        ax.set_ylabel('Imagenes (cohortes retrospectivas)')
        ax.legend()
        ax.set_title('Efectos sobre prefijos C en LRLPR-26 (desarrollo)')
        fig.tight_layout()
        fig.savefig(root / 'cohortes_c_prefijos.png', dpi=160)
        plt.close(fig)


def write_reports(global_rows, format_rows, cohort_rows, bootstrap_rows, first_rows, elapsed):
    byds = defaultdict(dict)
    for r in global_rows:
        byds[r['dataset']][r['variante']] = r
    report = [
        '# SVTRv2-Small / Intervencion causal en primer paso FRM y CTC', '',
        'Estudio EXPLORATORIO sobre ELPD V17 y primera validacion LRLPR-26.',
        'Checkpoint, pesos, imagenes y preprocesado originales. Sin entrenamiento.',
        'Las 7 intervenciones se aplicaron a todas las imagenes sin etiquetas o metadatos de formato.',
        'Se modifica una representacion FRM POST-reordenamiento, inmediatamente antes de fc;',
        'no se interviene en el modulo de atencion FRM ni se atribuye causalidad a ese modulo completo.',
        'NO se consulta el test reservado ni la validacion congelada posterior.', '',
        '## Comparacion EM / CER (porcentaje)', '',
        '| Dataset | Variante | EM | CER | Corregidas | Perjudicadas | Inserciones puras corregidas | Nuevas omisiones puras |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for dataset in ('ELPD', 'LRLPR-26'):
        for name in VARIANTS:
            r = byds[dataset][name]
            report.append(f"| {dataset} | `{name}` | {r['EM_pct']:.2f} | {r['CER_pct']:.2f} | {r['corregidas']} | {r['perjudicadas']} | {r['inserciones_puras_corregidas']} | {r['omisiones_puras_nuevas']} |")
    report += ['', '## Advertencias metodologicas', '',
        '- Este es un experimento de ablation/counterfactual con parametros prefijados; las comparaciones incluyen resultados posthoc definidos por GT.',
        '- Las diferencias EM/CER en desarrollo no constituyen una validacion independiente ni evidencian generalizacion.',
        '- Forzar blank en t=0 no equivale necesariamente a borrar un token debido al colapso CTC.',
        '- Un cambio en la representacion FRM antes de fc altera todos los logits del paso t=0, no solo el blank.',
        '- Las 5 vistas HR por track son dependientes; los intervalos bootstrap son descriptivos por grupo.',
        '- No usar GT, escenarios ni formatos para seleccionar las intervenciones durante inferencia.',
        '', '## Proxima decision', '',
        'Comparar los efectos especificos de t=0 contra los controles de final de secuencia,',
        'revisar las matriculas Brazilian perjudicadas y los prefijos C de Mercosur;',
        'solo si aparece una ventaja consistente, definir otra politica sin usar',
        'la validacion congelada previa ni el test reservado para ajustarla.',
        '', f'Tiempo de procesamiento: {elapsed:.1f} s.', '']
    (OUT / 'informe.md').write_text('\n'.join(report), encoding='utf-8')
    summary = {
        'objetivo': 'Causalidad local de intervenciones sobre vector FRM post-reordenamiento y decisiones CTC en t=0',
        'experiment': 'intervenciones contrafactuales fijas aplicadas a todas las imagenes de desarrollo',
        'variantes': list(VARIANTS),
        'n_elpd': EXPECTED_ELPD, 'n_lrlpr': EXPECTED_LRLPR,
        'baseline_reproducido': {'ELPD': 733, 'LRLPR-26': 10000},
        'seguridad': {'entrenamiento': False, 'modificacion_imagenes': False,
                      'modificacion_pesos': False, 'uso_gt_en_politica': False,
                      'uso_formato_en_politica': False,
                      'uso_validacion_congelada_posterior': False,
                      'uso_test_reservado': False},
        'limitacion': 'FRM post-reordenamiento antes de fc, no cambio de atencion FRM; correlacion de errores por track',
        'resultados_globales': global_rows,
        'bootstrap_descriptivo': bootstrap_rows,
        'n_casos_ctc_blank_original_t0': sum(r['primer_id_ctc_original'] == 0 for r in first_rows),
        'n_casos_ctc_nonblank_original_t0': sum(r['primer_id_ctc_original'] != 0 for r in first_rows),
        'n_C_espuria_LRLPR': sum(r['dataset'] == 'LRLPR-26' and r['cohorte'] == 'C_espuria_inicial' for r in first_rows),
        'tiempo_s': round(elapsed, 2),
    }
    (OUT / 'resumen.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def main():
    start = time.perf_counter()
    print('=== GVIS / SVTRv2-SMALL / INTERVENCION CAUSAL EN RCTC-FRM Y CTC ===', flush=True)
    print('[RESTRICCIONES] Pesos fijos, imagenes originales, sin entrenamiento ni etiquetas en las intervenciones', flush=True)
    print('[DATOS] Solo ELPD V17 y LRLPR-26 primera validacion; no se lee validacion posterior ni test', flush=True)
    if (OUT.exists() and any(OUT.iterdir())) or ZIP.exists():
        raise FileExistsError('Las salidas ya existen. No se sobrescribiran: ' + str(OUT))
    import matplotlib
    matplotlib.use('Agg')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU CUDA necesaria para inferencia OpenOCR')
    if base.git_commit(base.OPENOCR) != base.EXPECTED_COMMIT:
        raise RuntimeError('Checkout OpenOCR distinto del validado')
    if base.digest(base.WEIGHTS) != base.EXPECTED_SHA:
        raise RuntimeError('Checkpoint distinto del validado')
    v17, historical, elpd_ref, lrlpr_manifest, lrlpr_ref = diag.read_references()
    OUT.mkdir(parents=True, exist_ok=True)
    recog, (_name, smtr), torch = base.load_model()
    gtc, rctc, decoder = diag.load_ctc_decoder_and_modules(recog)
    if not hasattr(rctc, 'fc_kv') or not hasattr(rctc, 'char_token') or not hasattr(rctc, 'fc'):
        raise RuntimeError('Checkpoint RCTC carece de FRM/fc esperados')
    print(f'[MODELO] {torch.cuda.get_device_name(0)}; blank=0; checkpoint SHA256 validado', flush=True)
    print('[ELPD] 735 imagenes en lotes historicos (733 GT V17)', flush=True)
    elpd_data, elpd_err = infer_elpd(recog, smtr, gtc, rctc, decoder, torch, v17, historical)
    print('[LRLPR] Primera validacion 10000 HR, 2000 tracks; NO validacion posterior', flush=True)
    lrlpr_data, lrlpr_err = infer_lrlpr(recog, gtc, rctc, decoder, torch, lrlpr_manifest)
    rows, firstrows, german = evaluate_predictions(elpd_data, lrlpr_data, elpd_ref, lrlpr_ref, lrlpr_manifest, decoder.character, torch)
    print('[BASELINE] ELPD 733/733; LRLPR 10000/10000; logits reproduciendo greedy', flush=True)
    global_summary = aggregate(rows, ('dataset', 'variante'))
    format_summary = aggregate(rows, ('dataset', 'escenario', 'formato', 'variante'))
    cohort_summary = aggregate(rows, ('dataset', 'cohorte', 'variante'))
    bootstrap = bootstrap_paired(rows)
    write_csv(OUT / 'predicciones_contrafactuales.csv', rows, list(rows[0]))
    write_csv(OUT / 'trazas_primera_posicion.csv', firstrows, list(firstrows[0]))
    write_csv(OUT / 'metricas_globales.csv', global_summary, list(global_summary[0]))
    write_csv(OUT / 'metricas_por_formato.csv', format_summary, list(format_summary[0]))
    write_csv(OUT / 'metricas_por_cohorte.csv', cohort_summary, list(cohort_summary[0]))
    write_csv(OUT / 'bootstrap_por_cluster.csv', bootstrap, list(bootstrap[0]))
    write_csv(OUT / 'cohorte_alemana.csv', german, list(german[0]))
    make_figures(global_summary, cohort_summary, OUT / 'visuales')
    elapsed = time.perf_counter() - start
    write_reports(global_summary, format_summary, cohort_summary, bootstrap, firstrows, elapsed)
    # Metadata de integridad; no se leen particiones adicionales.
    inputs = {'script': Path(__file__), 'checkpoint': base.WEIGHTS,
              'manifest_LRLPR_desarrollo': ext.MANIFEST,
              'GT_ELPD_V17': base.V17}
    integrity = {name: sha256(Path(path)) for name, path in inputs.items()}
    integrity['reconstruccion_max_error_fc'] = max(elpd_err, lrlpr_err)
    (OUT / 'integridad_entradas.json').write_text(json.dumps(integrity, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    files = sorted(path for path in OUT.rglob('*') if path.is_file())
    (OUT / 'SHA256SUMS.txt').write_text(''.join(f'{sha256(path)}  {path.relative_to(OUT).as_posix()}\n' for path in files), encoding='utf-8')
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file():
                z.write(path, arcname=OUT.name + '/' + path.relative_to(OUT).as_posix())
    print('[METRICAS] Resumen principal:', flush=True)
    for r in global_summary:
        print(f"  {r['dataset']:8s} {r['variante']:37s} EM={r['EM_pct']:7.3f}% CER={r['CER_pct']:7.3f}% "
              f"corrige={r['corregidas']:4d} perjudica={r['perjudicadas']:4d}", flush=True)
    print('[FRM] Error maximo de reconstruccion fc:', integrity['reconstruccion_max_error_fc'], flush=True)
    print('[SALIDA]', ZIP, flush=True)
    print('[DURACION]', round(time.perf_counter() - start, 1), 's', flush=True)


if __name__ == '__main__':
    main()
