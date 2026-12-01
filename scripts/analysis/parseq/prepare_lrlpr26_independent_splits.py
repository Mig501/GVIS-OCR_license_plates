#!/usr/bin/env python3
"""Prepara splits HR de LRLPR-26 para entrenar/evaluar un futuro PARSeq.

No necesita argumentos, GPU ni dependencias externas.
- Usa UNICAMENTE el train_manifest.csv anterior (90.000 HR).
- Separa por texto de matricula (y en consecuencia por track de cinco vistas).
- Deja intacto el val_manifest.csv anterior (10.000 HR), usado en la investigacion.
- Comprueba que no hay textos ni tracks compartidos entre las cuatro particiones.
- No copia ni modifica imagenes, GT ni los manifests originales.
- Salidas en results/analysis/PARSeq/LRLPR-26/preparacion_splits_entrenamiento/.

IMPORTANTE: el test reservado no se debe usar para seleccionar modelos, cabezas,
hiperparametros ni umbrales; realizar la prueba final solo al congelar el modelo.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
TRAIN_MANIFEST = DATASETS / 'processed/LRLPR-26_LPO/train_manifest.csv'
EXISTING_VAL_MANIFEST = DATASETS / 'processed/LRLPR-26_LPO/val_manifest.csv'
IMAGE_ROOT = DATASETS / 'raw/LRLPR-26/selected_hr/train'
OUT = PROJECT / 'results/analysis/PARSeq/LRLPR-26/preparacion_splits_entrenamiento'
ZIP_PATH = OUT.parent / 'PARSeq_LRLPR26_Particiones_Entrenamiento_Validacion_Test.zip'
SEED = 20261201
EXPECTED_TRAIN = 90000
EXPECTED_EXISTING_VAL = 10000
TARGET_TRACKS = {'train': 14000, 'val': 2000, 'test': 2000}
PARTITIONS = ('train', 'val', 'test')
SUBSET_FILES = {
    'train': 'train_manifest.csv',
    'val': 'val_manifest.csv',
    'test': 'test_reservado_manifest.csv',
}
MANDATORY = (
    'image_path', 'source_path', 'text_normalized', 'scenario',
    'plate_layout', 'track_id', 'view_id', 'label_status', 'source_split', 'split',
)
PATTERNS = {
    'Brazilian': re.compile(r'[A-Z]{3}[0-9]{4}\Z'),
    'Mercosur': re.compile(r'[A-Z]{3}[0-9][A-Z][0-9]{2}\Z'),
}
SCENARIOS = ('Scenario-A', 'Scenario-B')
VIEWS = {'001', '002', '003', '004', '005'}


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Path, expected: int, expected_split: str):
    if not path.is_file():
        raise FileNotFoundError(f'No existe el manifiesto: {path}')
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        cols = list(reader.fieldnames or [])
        missing = sorted(set(MANDATORY) - set(cols))
        if missing:
            raise ValueError(f'Columnas ausentes en {path}: {missing}')
        rows = list(reader)
    if len(rows) != expected:
        raise ValueError(f'{path.name}: se esperaban {expected} filas y hay {len(rows)}')
    print(f'[INPUT] {path.name}: {len(rows)} imagenes · SHA256 {digest_file(path)}', flush=True)
    tracks = defaultdict(list)
    images = set()
    plate_to_track = defaultdict(set)
    strata = Counter()
    for i, row in enumerate(rows, 2):
        plate = row['text_normalized'].strip()
        scenario = row['scenario'].strip()
        layout = row['plate_layout'].strip()
        track = row['track_id'].strip()
        view = row['view_id'].strip()
        source_split = row['source_split'].strip()
        split = row['split'].strip()
        if scenario not in SCENARIOS or layout not in PATTERNS:
            raise ValueError(f'Escenario o layout inesperado en {path.name}:{i}')
        if not PATTERNS[layout].fullmatch(plate):
            raise ValueError(f'Etiqueta GT invalida en {path.name}:{i}: {plate!r}')
        if split != expected_split or source_split != 'train':
            raise ValueError(f'Split inesperado en {path.name}:{i}: {split}, {source_split}')
        if row['label_status'].strip() != 'annotation_unverified':
            raise ValueError(f'Estado GT inesperado en {path.name}:{i}')
        if not track.startswith(f'{scenario}/{layout}/track_'):
            raise ValueError(f'Track incompatible con escenario en {path.name}:{i}')
        source = Path(row['source_path'].strip())
        suffix = '.png' if scenario == 'Scenario-A' else '.jpg'
        correct_source = Path('train') / track / f'hr-{view}{suffix}'
        if source.is_absolute() or '..' in source.parts or source.as_posix() != correct_source.as_posix():
            raise ValueError(f'Ruta fuente inesperada en {path.name}:{i}: {source}')
        resolved = (path.parent / row['image_path'].strip()).resolve()
        expected_image = IMAGE_ROOT.resolve() / source.relative_to('train')
        if resolved != expected_image:
            raise ValueError(f'image_path no apunta al HR esperado en {path.name}:{i}: {resolved}')
        if not resolved.is_file():
            raise FileNotFoundError(f'Falta imagen en {path.name}:{i}: {resolved}')
        if resolved in images:
            raise ValueError(f'Imagen duplicada en {path.name}:{i}: {resolved}')
        images.add(resolved)
        row['_image_abs'] = resolved
        tracks[track].append(row)
        plate_to_track[plate].add(track)
        strata[(scenario, layout)] += 1
    for track, group in tracks.items():
        if len(group) != 5 or {r['view_id'] for r in group} != VIEWS:
            raise ValueError(f'Track incompleto o vistas repetidas: {track}')
        if len({r['text_normalized'] for r in group}) != 1:
            raise ValueError(f'GT diferentes dentro del track: {track}')
    if len(tracks) * 5 != len(rows):
        raise AssertionError('Track/images 5:1 no coincide')
    return rows, tracks, plate_to_track, strata, cols, images


def group_features(tracks):
    """Una unidad indivisible por texto GT; contiene uno o mas tracks de 5 HR."""
    groups = defaultdict(list)
    for track, rows in tracks.items():
        gt = rows[0]['text_normalized']
        groups[gt].append((track, rows))
    result = []
    for gt, trs in groups.items():
        n_by_stratum = Counter((rows[0]['scenario'], rows[0]['plate_layout']) for _, rows in trs)
        result.append((gt, trs, n_by_stratum))
    return result


def assign_groups(groups, stratum_tracks, target_tracks, seed):
    """Greedy reproducible minimizando error de cuota global y de cada estrato.

    La unidad es una matricula GT completa, nunca una imagen ni un track.
    Agrupa tambien las matriculas repetidas en escenarios/tracks distintos.
    """
    total_tracks = sum(len(trs) for _, trs, _ in groups)
    if sum(target_tracks.values()) != total_tracks:
        raise ValueError(f'Objetivo {sum(target_tracks.values())} tracks, disponibles {total_tracks}')
    fractions = {p: target_tracks[p] / total_tracks for p in PARTITIONS}
    target_strata = {
        p: {k: v * fractions[p] for k, v in stratum_tracks.items()}
        for p in PARTITIONS
    }
    count = Counter()
    by_stratum = {p: Counter() for p in PARTITIONS}
    assignments = {}
    ordered = sorted(groups, key=lambda g: (-len(g[1]), hashlib.sha256(f'{seed}|{g[0]}'.encode()).hexdigest()))
    randomizer = random.Random(seed)
    tie_order = list(PARTITIONS)
    randomizer.shuffle(tie_order)
    for plate, trs, vector in ordered:
        n = len(trs)
        scores = []
        for p in PARTITIONS:
            t = target_tracks[p]
            c = count[p]
            # Cambio de perdida de cuadrados normalizada por el objetivo.
            delta = 2.0 * (2 * (c - t) * n + n * n) / max(1, t)
            for k, nk in vector.items():
                tk = target_strata[p][k]
                ck = by_stratum[p][k]
                delta += (2 * (ck - tk) * nk + nk * nk) / max(1.0, tk)
            scores.append((delta, tie_order.index(p), p))
        chosen = min(scores)[2]
        assignments[plate] = chosen
        count[chosen] += n
        by_stratum[chosen].update(vector)
    if len(assignments) != len(groups):
        raise AssertionError('Asignacion incompleta')
    if sum(count.values()) != total_tracks:
        raise AssertionError('Se han perdido tracks')
    return assignments, count, by_stratum


def row_order(row):
    return (row['track_id'], row['view_id'])


def split_rows(groups, assignments):
    out = {p: [] for p in PARTITIONS}
    for plate, trs, _ in groups:
        p = assignments[plate]
        for _, five in trs:
            out[p].extend(five)
    for part in PARTITIONS:
        out[part].sort(key=row_order)
    return out


def write_manifest(path: Path, rows, columns, final_dir: Path):
    cols = list(columns)
    for extra in ('original_split', 'partition_role', 'plate_group_sha256'):
        if extra not in cols:
            cols.append(extra)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for original in rows:
            row = {k: original.get(k, '') for k in columns}
            row['image_path'] = os.path.relpath(original['_image_abs'], final_dir)
            row['original_split'] = original['split']
            row['split'] = original.get('_new_split', '')
            row['partition_role'] = 'reserved_do_not_use' if row['split'] == 'test' else row['split']
            row['plate_group_sha256'] = hashlib.sha256(original['text_normalized'].encode()).hexdigest()
            writer.writerow(row)
    return cols


def create_csv(path, rows, columns, split_name, final_dir):
    for row in rows:
        row['_new_split'] = split_name
    write_manifest(path, rows, columns, final_dir)


def verify_outputs(paths, desired, original_val, original_val_images, source_train_images, final_dir):
    gt_sets = {}
    track_sets = {}
    im_sets = {}
    stats = {}
    for part in PARTITIONS:
        path = paths[part]
        with path.open(encoding='utf-8', newline='') as f:
            rd = csv.DictReader(f)
            rows = list(rd)
        if len(rows) != len(desired[part]):
            raise AssertionError(f'Filas incorrectas en {part}')
        gt_sets[part] = {r['text_normalized'] for r in rows}
        track_sets[part] = {r['track_id'] for r in rows}
        im_sets[part] = set()
        for r in rows:
            if r['split'] != part or r['partition_role'] != ('reserved_do_not_use' if part == 'test' else part):
                raise AssertionError(f'Split o rol incorrecto {part}')
            absolute = (final_dir / r['image_path']).resolve()
            if not absolute.is_file() or absolute not in source_train_images:
                raise AssertionError(f'Ruta de imagen no valida en {part}: {absolute}')
            im_sets[part].add(absolute)
        if len(im_sets[part]) != len(rows):
            raise AssertionError(f'Rutas duplicadas en {part}')
        if len(rows) != len(track_sets[part]) * 5:
            raise AssertionError(f'Vista/track incoherente en {part}')
        stats[part] = {'images': len(rows), 'tracks': len(track_sets[part]), 'unique_plates': len(gt_sets[part]),
                       'scenario_layout_images': dict(sorted(Counter(f'{r["scenario"]}/{r["plate_layout"]}' for r in rows).items())),
                       'image_manifest_sha256': digest_file(path)}
    old_gt = {r['text_normalized'] for r in original_val}
    old_tracks = {r['track_id'] for r in original_val}
    for i, a in enumerate(PARTITIONS):
        if gt_sets[a] & old_gt or track_sets[a] & old_tracks or im_sets[a] & original_val_images:
            raise AssertionError(f'Solapamiento con la validacion original ({a})')
        for b in PARTITIONS[i+1:]:
            if gt_sets[a] & gt_sets[b] or track_sets[a] & track_sets[b] or im_sets[a] & im_sets[b]:
                raise AssertionError(f'Solapamiento entre particiones {a}/{b}')
    if set.union(*(im_sets[p] for p in PARTITIONS)) != source_train_images:
        raise AssertionError('Particiones no cubren la totalidad del train antiguo')
    return stats


def main():
    print('=== LRLPR-26 HR · PARTICIONES PARA PARSEQ (SOLO CPU) ===', flush=True)
    print(f'[CONFIG] Seed={SEED} · targets tracks={TARGET_TRACKS}', flush=True)
    print('[IMPORTANTE] Test reservado; no usar durante el desarrollo', flush=True)
    if OUT.exists() or ZIP_PATH.exists():
        raise FileExistsError('Las salidas ya existen. No se sobrescriben particiones existentes: '
                              f'{OUT} / {ZIP_PATH}')
    rows, tracks, plates, strata, cols, train_images = read_manifest(TRAIN_MANIFEST, EXPECTED_TRAIN, 'train')
    old_val, old_val_tracks, old_val_plates, old_val_strata, val_cols, old_val_images = read_manifest(
        EXISTING_VAL_MANIFEST, EXPECTED_EXISTING_VAL, 'val')
    if set(tracks) & set(old_val_tracks) or set(plates) & set(old_val_plates) or train_images & old_val_images:
        raise AssertionError('Solapamiento con la validacion original: abortando sin generar splits')
    if len(tracks) != sum(TARGET_TRACKS.values()):
        raise AssertionError(f'Tracks train: {len(tracks)}, esperados {sum(TARGET_TRACKS.values())}')
    units = group_features(tracks)
    if sum(len(g[1]) for g in units) != len(tracks):
        raise AssertionError('Unidades por GT incompletas')
    total_strata = Counter((r[0]['scenario'], r[0]['plate_layout']) for r in tracks.values())
    assign, n_tracks, group_counts = assign_groups(units, total_strata, TARGET_TRACKS, SEED)
    print(f'[GROUPS] {len(units)} GT distintos; {len(tracks)} tracks', flush=True)
    print(f'[SPLIT] tracks {dict(n_tracks)}', flush=True)
    for p in PARTITIONS:
        print(f'[SPLIT] {p}: {n_tracks[p]*5} imagenes, {n_tracks[p]} tracks', flush=True)
    prepared = split_rows(units, assign)
    if sum(len(x) for x in prepared.values()) != EXPECTED_TRAIN:
        raise AssertionError('Numero de imagenes total incorrecto')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    staging = OUT.parent / f'.preparacion_splits_entrenamiento_tmp_{os.getpid()}'
    if staging.exists():
        raise FileExistsError(f'Carpeta temporal existente: {staging}')
    staging.mkdir()
    try:
        paths = {p: staging / filename for p, filename in SUBSET_FILES.items()}
        for p in PARTITIONS:
            create_csv(paths[p], prepared[p], cols, p, OUT)
        stats = verify_outputs(paths, prepared, old_val, old_val_images, train_images, OUT)
        all_images = []
        for p in PARTITIONS:
            all_images.extend(prepared[p])
        all_images.sort(key=lambda r: (r['_new_split'], row_order(r)))
        # Conserva la particion individual de cada fila en el manifest combinado.
        write_manifest(staging / 'manifest_completo.csv', all_images, cols, OUT)
        stratum_distribution = {
            p: {f'{k[0]}/{k[1]}': int(v) for k, v in sorted(group_counts[p].items())}
            for p in PARTITIONS
        }
        summary = {
            'creation_utc': datetime.now(timezone.utc).isoformat(),
            'experiment': 'LRLPR-26 HR / future PARSeq architecture research',
            'seed': SEED,
            'source_train_manifest': str(TRAIN_MANIFEST),
            'source_train_manifest_sha256': digest_file(TRAIN_MANIFEST),
            'excluded_previous_validation_manifest': str(EXISTING_VAL_MANIFEST),
            'excluded_previous_validation_manifest_sha256': digest_file(EXISTING_VAL_MANIFEST),
            'expected_train_images': EXPECTED_TRAIN,
            'original_validation_images_excluded': len(old_val),
            'expected_target_tracks': TARGET_TRACKS,
            'partitions': stats,
            'strata_tracks': stratum_distribution,
            'validation': {'all_five_views_same_split': True, 'same_gt_all_tracks_same_split': True,
                           'zero_plate_track_image_overlap': True, 'preserved_original_validation': True,
                           'images_not_modified_or_copied': True},
            'limitations': [
                'El test reservado es nuevo frente a las investigaciones previas, pero procede del MISMO dataset LRLPR-26.',
                'No hay validacion de generalizacion a matriculas alemanas ni a longitudes distintas de siete.',
                'Los GT se conservan como annotation_unverified: resultados posteriores provisionales.',
                'Agrupar por GT evita texto repetido, no demuestra ausencia de vehiculos repetidos con otras placas.',
                'No entrenar ni ajustar usando el test reservado; no examinar sus predicciones antes de congelar el modelo.',
                'El anterior val10k ya se uso para seleccionar hipotesis y NO es test externo independiente.'
            ]
        }
        (staging / 'resumen.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        report = [
            '# Protocolo de particiones HR LRLPR-26 para PARSeq', '',
            f'- Fecha (UTC): {summary["creation_utc"]}',
            f'- Semilla: {SEED}',
            f'- SHA256 train_manifest original: `{summary["source_train_manifest_sha256"]}`',
            f'- SHA256 val_manifest original: `{summary["excluded_previous_validation_manifest_sha256"]}`',
            '- Las 10.000 HR del val_manifest original **quedan fuera** de estas nuevas particiones.',
            '- No se copian imagenes ni se corrigen las etiquetas.',
            '', '## Particiones nuevas', '',
            '| Split | Imágenes | Tracks | GT únicos | Rol |',
            '|---|---:|---:|---:|---|',
        ]
        for p in PARTITIONS:
            role = {'train': 'Entrenar la modificacion', 'val': 'Elegir hiperparametros',
                    'test': 'Reservado; una sola evaluacion final'}[p]
            report.append(f'| {p} | {stats[p]["images"]} | {stats[p]["tracks"]} | {stats[p]["unique_plates"]} | {role} |')
        report += ['', '## Reglas', '',
            '- Unidades indivisibles: matriculas GT; todos sus tracks y cinco vistas HR juntos.',
            '- Particiones sin GT, track ni imagen duplicados, incluido frente al val10k previo.',
            '- Rutas `image_path` relativas al directorio FINAL de estos CSV; no al origen.',
            '- La columna `original_split` mantiene el split previo y `split` indica el nuevo.',
            '- La clase `partition_role=reserved_do_not_use` marca el test.',
            '- No elegir cabezas, arquitectura, umbrales o checkpoints mirando el test.',
            '- Para evaluacion se priorizan EM/CER y bootstrap agrupado por matricula/track.',
            '', '## Limitaciones', '']
        report.extend('- ' + item for item in summary['limitations'])
        (staging / 'protocolo.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
        names = [SUBSET_FILES[p] for p in PARTITIONS] + ['manifest_completo.csv', 'resumen.json', 'protocolo.md']
        with (staging / 'SHA256SUMS.txt').open('w', encoding='utf-8') as f:
            for name in names:
                f.write(f'{digest_file(staging / name)}  {name}\n')
        if OUT.exists():
            raise FileExistsError(f'La carpeta ha aparecido durante la ejecucion: {OUT}')
        staging.rename(OUT)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    with ZipFile(ZIP_PATH, 'x', compression=ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file():
                z.write(p, arcname=f'{OUT.name}/{p.name}')
    print(f'[OK] Grupos por GT: {len(units)} / sin solapamientos', flush=True)
    print(f'[OK] Salidas: {OUT}', flush=True)
    print(f'[OK] ZIP: {ZIP_PATH}', flush=True)
    print('[FIN] Particiones creadas; NO se ha usado el test reservado', flush=True)


if __name__ == '__main__':
    main()
