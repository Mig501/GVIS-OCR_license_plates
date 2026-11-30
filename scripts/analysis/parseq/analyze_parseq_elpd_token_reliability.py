#!/usr/bin/env python3
"""PARSeq / ELPD V17: diagnostico de confiabilidad por token sin mascaras.

Ruta: scripts/analysis/parseq/analyze_parseq_elpd_token_reliability.py
Ejecucion: mediante la task GPU de VS Code, SIN argumentos CLI.

Objetivo: contrastar si la confianza, el margen top-2 y la entropia de
los tokens insertados difieren de los tokens correctamente reconocidos,
en las 733 matriculas verificadas y una cohorte alemana auditada.

Solo lectura: imagenes ORIGINALES, ground truth y checkpoint.
Sin mascaras, ROI, umbrales correctores, fine-tuning ni alteracion de GT.
Las etiquetas de insercion se calculan DESPUES de la inferencia y solo
se usan para la evaluacion, nunca para modificar las predicciones.
"""
from __future__ import annotations

import csv
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import zipfile

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
PREDICTIONS_CSV = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
IMAGE_ROOT = DATASETS / 'processed/ELPD_LPO'
MODEL_CACHE = DATASETS / 'models/torch_hub'
OUTPUT_DIR = PROJECT / 'results/analysis/PARSeq/ELPD/diagnostico_confiabilidad_tokens'
OUTPUT_ZIP = OUTPUT_DIR.parent / 'PARSeq_ELPD_Confiabilidad_Tokens.zip'

EXPECTED_IMAGES = 733
EXPECTED_CORRECT = 517
EXPECTED_PURE_INSERTIONS = 127
PRESET_THRESHOLDS = (0.50, 0.70, 0.90, 0.95)

# Cohorte auditada: ID, ruta, grupo, GT y prediccion base.
# Es una seleccion de EVALUACION; no contiene ni define mascaras o coordenadas.
COHORT = [
    ('V17-033', 'images/test__DANKE82.png', 'A_insercion', 'DANKE82', 'DANSKE82'),
    ('V17-049', 'images/test__HDNE8880.png', 'B_control', 'HDNE8880', 'HDNE8880'),
    ('V17-068', 'images/test__WANNE685.JPG', 'A_insercion', 'WANNE685', 'WANSNE685'),
    ('V17-167', 'images/train__ABGAP33.png', 'B_control', 'ABGAP33', 'ABGAP33'),
    ('V17-180', 'images/train__ANCL550.png', 'B_control', 'ANCL550', 'ANCL550'),
    ('V17-269', 'images/train__BLAM414.png', 'B_control', 'BLAM414', 'BLAM414'),
    ('V17-331', 'images/train__CRX110.png', 'B_provisional', 'CRX110', 'CRX110'),
    ('V17-372', 'images/train__DUS170.png', 'A_insercion', 'DUS170', 'DOUS170'),
    ('V17-435', 'images/train__FOW653.png', 'B_control', 'FOW653', 'FOW653'),
    ('V17-469', 'images/train__GAJ169.JPG', 'A_insercion', 'GAJ169', 'GBAJ169'),
    ('V17-479', 'images/train__HGAA7034.JPG', 'B_control', 'HGAA7034', 'HGAA7034'),
    ('V17-482', 'images/train__HHSE457H.png', 'B_control', 'HHSE457H', 'HHSE457H'),
    ('V17-483', 'images/train__HKH2245.png', 'B_provisional', 'HKH2245', 'HKH2245'),
    ('V17-494', 'images/train__INA6310.JPG', 'B_control', 'INA6310', 'INA6310'),
    ('V17-507', 'images/train__KSC124.png', 'B_control', 'KSC124', 'KSC124'),
    ('V17-512', 'images/train__LA5079.JPG', 'B_control', 'LA5079', 'LA5079'),
    ('V17-524', 'images/train__MAP7563.JPG', 'B_control', 'MAP7563', 'MAP7563'),
    ('V17-526', 'images/train__MBCL600.JPG', 'B_control', 'MBCL600', 'MBCL600'),
    ('V17-533', 'images/train__MGX1234.JPG', 'B_control', 'MGX1234', 'MGX1234'),
    ('V17-554', 'images/train__PELN212.JPG', 'B_control', 'PELN212', 'PELN212'),
    ('V17-596', 'images/train__SLSC56.JPG', 'B_control', 'SLSC56', 'SLSC56'),
    ('V17-597', 'images/train__SMB2062.JPG', 'B_control', 'SMB2062', 'SMB2062'),
    ('V17-598', 'images/train__SMB2078.JPG', 'B_control', 'SMB2078', 'SMB2078'),
    ('V17-599', 'images/train__SMC1735.JPG', 'B_control', 'SMC1735', 'SMC1735'),
    ('V17-606', 'images/train__SUFF170.JPG', 'A_insercion', 'SUFF170', 'SUSFF170'),
    ('V17-645', 'images/train__WOBAV151.JPG', 'B_control', 'WOBAV151', 'WOBAV151'),
    ('V17-646', 'images/train__WOBNP301.JPG', 'B_control', 'WOBNP301', 'WOBNP301'),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def normalize(text: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def read_predictions() -> list[dict[str, str]]:
    if not PREDICTIONS_CSV.is_file():
        raise FileNotFoundError(f'No se encuentra el CSV V17: {PREDICTIONS_CSV}')
    with PREDICTIONS_CSV.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'image_path', 'ground_truth', 'prediction_normalized', 'exact_match'}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Columnas ausentes: {sorted(missing)}')
        rows = list(reader)
    if len(rows) != EXPECTED_IMAGES:
        raise RuntimeError(f'ELPD V17 debe tener 733 imagenes, encontrado: {len(rows)}')
    if len({r['image_path'] for r in rows}) != len(rows):
        raise RuntimeError('Hay rutas de imagenes repetidas')
    correct = 0
    for row in rows:
        gt = row['ground_truth'].strip()
        pred = row['prediction_normalized'].strip()
        if not gt or normalize(gt) != gt or normalize(pred) != pred:
            raise RuntimeError(f'GT o prediccion no normalizados: {row["image_path"]}')
        em = row['exact_match'].strip().lower() in {'1', 'true', 'yes'}
        if em != (gt == pred):
            raise RuntimeError(f'Exact match inconsistente: {row["image_path"]}')
        correct += int(em)
        row['ground_truth'] = gt
        row['prediction_normalized'] = pred
    if correct != EXPECTED_CORRECT:
        raise RuntimeError(f'La fuente no reproduce los {EXPECTED_CORRECT} aciertos V17: {correct}')
    return rows


def preflight(rows: list[dict[str, str]]) -> dict[str, tuple]:
    by_path = {r['image_path']: r for r in rows}
    group_counts = Counter()
    for identifier, rel, group, gt, pred in COHORT:
        if rel not in by_path:
            raise RuntimeError(f'Caso auditado ausente del CSV: {rel}')
        r = by_path[rel]
        if (r['ground_truth'], r['prediction_normalized']) != (gt, pred):
            raise RuntimeError(f'Inconsistencia con auditoria: {identifier}, {rel}')
        group_counts[group] += 1
    if group_counts != Counter({'A_insercion': 5, 'B_control': 20, 'B_provisional': 2}):
        raise RuntimeError(f'Grupos de auditoria inesperados: {dict(group_counts)}')
    if OUTPUT_DIR.exists() or OUTPUT_ZIP.exists():
        raise FileExistsError('Salida existente; se preserva la ejecucion previa. '
                              f'Carpeta: {OUTPUT_DIR}; ZIP: {OUTPUT_ZIP}')
    for row in rows:
        rel = Path(row['image_path'])
        if (rel.is_absolute() or len(rel.parts) != 2 or rel.parts[0] != 'images'
                or '..' in rel.parts):
            raise RuntimeError(f'Ruta de imagen insegura: {rel}')
        if not (IMAGE_ROOT / rel).is_file():
            raise FileNotFoundError(f'Imagen ausente: {IMAGE_ROOT / rel}')
    return {rel: (ident, group) for ident, rel, group, _, _ in COHORT}


def pure_insertion_positions(gt: str, pred: str) -> tuple[set[int], bool] | None:
    """Clasificacion post-hoc. None si no es una insercion pura.

    La ambiguedad en caracteres repetidos se detecta comparando el
    emparejamiento subsecuencia mas a la izquierda y mas a la derecha.
    """
    if len(pred) <= len(gt):
        return None
    ops = SequenceMatcher(None, gt, pred, autojunk=False).get_opcodes()
    if not any(tag == 'insert' for tag, *_ in ops):
        return None
    if any(tag not in {'equal', 'insert'} for tag, *_ in ops):
        return None
    canonical = set()
    for tag, _, _, j1, j2 in ops:
        if tag == 'insert':
            canonical.update(range(j1, j2))
    # Posiciones del GT con diferentes alineamientos plausibles.
    left = []
    start = 0
    for c in gt:
        k = pred.find(c, start)
        if k == -1:
            return None
        left.append(k)
        start = k + 1
    right = []
    stop = len(pred)
    for c in reversed(gt):
        k = pred.rfind(c, 0, stop)
        if k == -1:
            return None
        right.append(k)
        stop = k
    right.reverse()
    left_extra = set(range(len(pred))) - set(left)
    right_extra = set(range(len(pred))) - set(right)
    ambiguous = left_extra != right_extra
    if canonical != left_extra and canonical != right_extra:
        ambiguous = True
    return canonical, ambiguous


def token_evidence(raw: str, probabilities) -> tuple[str, list[dict]]:
    """Confianza del token argmax decodificado (construccion automatica)."""
    import torch
    if len(raw) > probabilities.size(1):
        raise RuntimeError('Mas caracteres decodificados que posiciones de logits')
    p = probabilities[0, :len(raw)]
    if p.numel() == 0:
        return '', []
    top2 = torch.topk(p, k=2, dim=-1).values.cpu().tolist()
    entropy = (-(p * p.clamp_min(1e-12).log()).sum(dim=-1)).cpu().tolist()
    chars = []
    records = []
    for rawpos, ch in enumerate(raw):
        normalized = normalize(ch)
        if not normalized:
            continue
        if len(normalized) != 1:
            raise RuntimeError(f'Token no normalizable a un caracter: {ch!r}')
        chars.append(normalized)
        records.append({
            'posicion_raw': rawpos,
            'posicion_normalizada': len(chars) - 1,
            'caracter': normalized,
            'probabilidad_top1': top2[rawpos][0],
            'margen_top2': top2[rawpos][0] - top2[rawpos][1],
            'entropia': entropy[rawpos],
        })
    return ''.join(chars), records


def infer_stage(model, core, image_tensor, refine_iters: int) -> dict:
    import torch
    core.refine_iters = refine_iters
    with torch.inference_mode():
        logits = model(image_tensor)
        probs = logits.softmax(-1)
        labels, _ = model.tokenizer.decode(probs)
        raw = str(labels[0])
        pred, tokens = token_evidence(raw, probs)
    return {'raw': raw, 'pred': pred, 'tokens': tokens}


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def median(values: list[float]):
    return round(statistics.median(values), 5) if values else None


def stats(values: list[float]):
    return {'n': len(values), 'mediana': median(values),
            'media': round(statistics.fmean(values), 5) if values else None}


def main():
    begin = time.perf_counter()
    print('=== PARSeq ELPD V17 | CONFIABILIDAD DE TOKENS SIN MASCARAS ===', flush=True)
    records = read_predictions()
    cohort = preflight(records)
    print('Dataset: 733 | cohorte alemana: 5 errores, 20 controles, 2 provisionales', flush=True)
    print('Imagenes: originales sin mascaras ni regiones predeterminadas', flush=True)

    import torch
    from PIL import Image
    from torchvision import transforms as T
    if not torch.cuda.is_available():
        raise RuntimeError('GPU CUDA no disponible. Usar la task GVIS: Ejecutar en GPU')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    os.environ.setdefault('TORCH_HOME', str(MODEL_CACHE))
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    model = torch.hub.load('baudm/parseq:main', 'parseq', pretrained=True,
                           trust_repo=True).eval().cuda()
    core = model.model
    if not bool(core.decode_ar) or int(core.refine_iters) != 1:
        raise RuntimeError('Checkpoint no corresponde al decodificador AR + 1 refinamiento')
    if tuple(int(v) for v in model.hparams.img_size) != (32, 128):
        raise RuntimeError('Checkpoint con img_size distinto de (32,128)')
    transform = T.Compose([
        T.Resize((32, 128), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(), T.Normalize(0.5, 0.5),
    ])
    sample_rows = []
    token_rows = []
    nonreproduced = []
    all_inserted = []
    all_legit = []
    cohort_inserted = []
    cohort_legit = []
    ambiguities = []
    for i, row in enumerate(records, 1):
        rel = row['image_path']
        gt = row['ground_truth']
        expected = row['prediction_normalized']
        with Image.open(IMAGE_ROOT / rel) as im:
            tensor = transform(im.convert('RGB')).unsqueeze(0).cuda()
        ar = infer_stage(model, core, tensor, 0)
        ref = infer_stage(model, core, tensor, 1)
        if ref['pred'] != expected:
            nonreproduced.append({'image_path': rel, 'pred_guardada': expected,
                                  'pred_reproducida': ref['pred']})
        identifier, group = cohort.get(rel, ('', 'fuera_cohorte'))
        insertion_info = pure_insertion_positions(gt, ref['pred'])
        ambiguous = bool(insertion_info and insertion_info[1])
        if ambiguous:
            ambiguities.append(rel)
        inserted_positions = insertion_info[0] if insertion_info else set()
        if gt == ref['pred']:
            kind = 'correcta'
        elif insertion_info:
            kind = 'insercion_pura'
        else:
            kind = 'otro_error'
        sample_rows.append({
            'id_auditoria': identifier or f'V17-{i:03d}',
            'image_path': rel,
            'grupo_cohorte': group,
            'gt': gt, 'pred_ref_guardada': expected,
            'pred_AR': ar['pred'], 'pred_REF': ref['pred'],
            'raw_AR': ar['raw'], 'raw_REF': ref['raw'],
            'reproducida': int(ref['pred'] == expected),
            'tipo_ref': kind,
            'n_tokens_predichos': len(ref['tokens']),
            'n_insertados_canonicos': len(inserted_positions),
            'alineacion_ambigua': int(ambiguous),
        })
        for t in ref['tokens']:
            pos = t['posicion_normalizada']
            if kind == 'correcta':
                label = 'token_correcto'
            elif kind == 'insercion_pura':
                label = 'insertado' if pos in inserted_positions else 'conservado'
            else:
                label = 'otro_error'
            item = {'id_auditoria': identifier or f'V17-{i:03d}',
                    'image_path': rel, 'grupo_cohorte': group,
                    'GT': gt, 'pred_REF': ref['pred'],
                    'tipo_ref': kind, 'etiqueta_token': label,
                    'alineacion_ambigua': int(ambiguous), **t}
            token_rows.append(item)
            if ref['pred'] == expected:
                if label == 'token_correcto':
                    all_legit.append(t['probabilidad_top1'])
                    if group == 'B_control':
                        cohort_legit.append(t['probabilidad_top1'])
                elif label == 'insertado' and not ambiguous:
                    all_inserted.append(t['probabilidad_top1'])
                    if group == 'A_insercion':
                        cohort_inserted.append(t['probabilidad_top1'])
        if i % 100 == 0 or i == len(records):
            print(f'Procesadas: {i}/{len(records)}', flush=True)
    core.refine_iters = 1
    print('Predicciones REF reproducidas:', len(records) - len(nonreproduced),
          '/', len(records), flush=True)

    threshold_results = []
    for t in PRESET_THRESHOLDS:
        for subset, positives, negatives in (
            ('todas_las_matriculas', all_inserted, all_legit),
            ('cohorte_alemana_confirmada', cohort_inserted, cohort_legit),
        ):
            tp = sum(p < t for p in positives)
            fp = sum(p < t for p in negatives)
            threshold_results.append({
                'grupo': subset, 'umbral_solo_diagnostico': t,
                'n_insertados': len(positives), 'n_correctos': len(negatives),
                'insertados_bajo_umbral': tp,
                'tasa_deteccion_insertados': round(tp / len(positives), 4) if positives else '',
                'correctos_bajo_umbral': fp,
                'tasa_falsas_alarmas_token_correcto': round(fp / len(negatives), 4) if negatives else '',
            })

    # Para conservar la auditoria completa, el informe solo se guarda si
    # se reproducen TODAS las predicciones base (no se mezclan versiones).
    summary = {
        'dataset': 'ELPD V17 verificado',
        'imagen_original_sin_enmascarar': True,
        'pesos_modificados': False, 'GT_modificado': False,
        'n_imagenes': len(records),
        'predicciones_ref_reproducidas': len(records) - len(nonreproduced),
        'no_reproducidas': nonreproduced,
        'errores_y_controles_auditados': dict(Counter(group for _, _, group, _, _ in COHORT)),
        'categoria_reproducida': dict(Counter(r['tipo_ref'] for r in sample_rows)),
        'inserciones_con_alineacion_ambigua': len(ambiguities),
        'lista_alineacion_ambigua': ambiguities,
        'comparacion_global': {
            'confianza_insertados_no_ambiguos': stats(all_inserted),
            'confianza_tokens_correctos': stats(all_legit),
        },
        'comparacion_cohorte_alemana': {
            'confianza_insertados_no_ambiguos': stats(cohort_inserted),
            'confianza_tokens_correctos': stats(cohort_legit),
        },
        'umbrales_exploratorios': threshold_results,
        'predicciones_guardadas_sha256': sha256(PREDICTIONS_CSV),
        'tiempo_total_segundos': round(time.perf_counter() - begin, 2),
        'limitaciones': [
            'Las etiquetas de insercion usan GT solo en el analisis posterior, nunca en inferencia.',
            'Los tokenizadores pueden descartar signos; la confianza se alinea a los caracteres de salida raw.',
            'Los alineamientos ambiguos por repeticion se excluyen de las tasas de insercion.',
            'Comparacion descriptiva, sin ajuste ni seleccion de umbral optimizado sobre la cohorte.',
            'Los umbrales NO corrigen predicciones ni constituyen una solucion desplegable.',
            'La cohorte alemana tiene solo cinco inserciones confirmadas: no demuestra generalizacion.',
            'Los tokens dentro de una matricula estan correlacionados; no son muestras independientes.',
        ],
    }
    if nonreproduced:
        print('ERROR: no se reproduce baseline V17; NO se generan resultados agregados.', flush=True)
        for row in nonreproduced[:10]:
            print(row, flush=True)
        raise RuntimeError('Predicciones no coincidentes con la linea base; revisar entorno/checkpoint.')
    if Counter(r['tipo_ref'] for r in sample_rows).get('insercion_pura', 0) != EXPECTED_PURE_INSERTIONS:
        raise RuntimeError('No se reproducen 127 inserciones puras segun la clasificacion prevista.')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    write_csv(OUTPUT_DIR / 'predicciones_comparadas.csv', sample_rows, list(sample_rows[0]))
    write_csv(OUTPUT_DIR / 'diagnostico_por_token.csv', token_rows, list(token_rows[0]))
    write_csv(OUTPUT_DIR / 'comparacion_umbrales.csv', threshold_results, list(threshold_results[0]))
    selected = [r for r in sample_rows if r['grupo_cohorte'] != 'fuera_cohorte']
    write_csv(OUTPUT_DIR / 'cohorte_alemana.csv', selected, list(selected[0]))
    (OUTPUT_DIR / 'resumen.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUTPUT_DIR.iterdir()):
            z.write(path, arcname=f'{OUTPUT_DIR.name}/{path.name}')
    print('Inserciones sin ambiguedad (tokens):', len(all_inserted), flush=True)
    print('Tokens correctos de imagenes correctas:', len(all_legit), flush=True)
    print('Cohorte: tokens insertados:', len(cohort_inserted),
          '| tokens correctos:', len(cohort_legit), flush=True)
    print('Mediana confianza insertados / correctos:', median(all_inserted),
          '/', median(all_legit), flush=True)
    print('SALIDA:', OUTPUT_DIR, flush=True)
    print('ZIP:', OUTPUT_ZIP, flush=True)
    print('RESULTADO: DIAGNOSTICO SIN MASCARAS COMPLETADO.', flush=True)


if __name__ == '__main__':
    main()
