#!/usr/bin/env python3
"""Auditoría de datos para un posible cabezal VISUAL de longitud en PARSeq.

Ruta en el repositorio:
  scripts/analysis/parseq/audit_parseq_length_training_data.py

Task: GVIS: Ejecutar en CPU. SIN ARGUMENTOS. NO entrena ni ejecuta PARSeq.

Fuentes inmutables:
  - ELPD V17, 733 GT verificados (predictions_verified_v17.csv).
  - LRLPR-26 HR, 90 000 train y 10 000 val (GT annotation_unverified).

Crea un inventario, controles de fuga textual entre splits, histogramas y
contact sheets de ejemplos ORIGINALES. No genera un train/val/test nuevo ni
considera 'test' ciego a datos ya usados en las investigaciones previas.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import zipfile

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
ELPD_CSV = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
ELPD_IMAGES = DATASETS / 'processed/ELPD_LPO'
LRLPR_MANIFEST_TRAIN = DATASETS / 'processed/LRLPR-26_LPO/train_manifest.csv'
LRLPR_MANIFEST_VAL = DATASETS / 'processed/LRLPR-26_LPO/val_manifest.csv'
LRLPR_IMAGES = DATASETS / 'raw/LRLPR-26/selected_hr/train'
OUT_ROOT = PROJECT / 'results/analysis/PARSeq/estimacion_longitud'
OUT = OUT_ROOT / 'auditoria_datos'
OUT_ZIP = OUT_ROOT / 'PARSeq_Auditoria_Datos_Longitud.zip'

EXPECTED_ELPD = 733
EXPECTED_LRLPR_TRAIN = 90000
EXPECTED_LRLPR_VAL = 10000
SEED = 42
PATTERNS = {
    'Brazilian': re.compile(r'[A-Z]{3}[0-9]{4}\Z'),
    'Mercosur': re.compile(r'[A-Z]{3}[0-9][A-Z][0-9]{2}\Z'),
}
ALNUM = re.compile(r'[A-Z0-9]+\Z')
SPLITS_ELPD = ('train', 'val', 'test')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def csv_input(path: Path, fields: set[str], expected: int) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f'No existe el CSV: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        miss = fields - set(reader.fieldnames or [])
        if miss:
            raise ValueError(f'Faltan columnas en {path}: {sorted(miss)}')
        rows = list(reader)
    if len(rows) != expected:
        raise ValueError(f'{path.name}: {len(rows)} filas, esperadas {expected}')
    return rows


def csv_output(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def gt_valid(gt: str) -> bool:
    return bool(gt and ALNUM.fullmatch(gt))


def load_elp() -> tuple[list[dict], dict]:
    rows = csv_input(ELPD_CSV, {'image_path', 'ground_truth', 'prediction_normalized', 'exact_match'}, EXPECTED_ELPD)
    by_gt: dict[str, set[str]] = defaultdict(set)
    seen = set()
    processed = []
    prefix = ELPD_IMAGES.resolve()
    for i, row in enumerate(rows, start=2):
        rel = row['image_path'].strip().replace('\\', '/')
        m = re.fullmatch(r'images/(train|val|test)__(.+)', rel)
        if not m or '..' in Path(rel).parts:
            raise ValueError(f'ELPD ruta no permitida, fila {i}: {rel}')
        split = m.group(1)
        gt = row['ground_truth'].strip()
        if not gt_valid(gt):
            raise ValueError(f'ELPD GT no normalizado, fila {i}: {gt!r}')
        if rel in seen:
            raise ValueError(f'ELPD ruta duplicada: {rel}')
        seen.add(rel)
        path = (prefix / rel).resolve()
        if not path.is_relative_to(prefix) or not path.is_file():
            raise FileNotFoundError(f'No existe el original ELPD: {path}')
        processed.append({'dataset': 'ELPD_V17', 'split_origen': split,
                          'grupo_visual': '', 'image_path': rel,
                          'gt': gt, 'longitud': len(gt),
                          'estado_gt': 'verified_v17', 'identificador_grupo': gt,
                          'ruta_absoluta': str(path)})
        by_gt[gt].add(split)
    crossings = {gt: sorted(splits) for gt, splits in by_gt.items() if len(splits) > 1}
    for record in processed:
        overlap = record['gt'] in crossings
        record['solapamiento_gt_splits'] = 'si' if overlap else 'no'
        if record['split_origen'] != 'train':
            record['uso_propuesto'] = 'reservar_no_entrenar'
        elif overlap:
            record['uso_propuesto'] = 'excluir_por_solapamiento_gt'
        else:
            record['uso_propuesto'] = 'entrenamiento_candidato'
    info = {
        'filas': len(processed),
        'splits': dict(Counter(r['split_origen'] for r in processed)),
        'distribucion_longitud': dict(sorted(Counter(r['longitud'] for r in processed).items())),
        'gt_repetidos_entre_splits': len(crossings),
        'filas_afectadas_por_cruce_gt': sum(r['solapamiento_gt_splits'] == 'si' for r in processed),
        'train_sin_cruce_gt': sum(r['uso_propuesto'] == 'entrenamiento_candidato' for r in processed),
        'gt_cruces_muestra': [{'gt': gt, 'splits': splits} for gt, splits in list(sorted(crossings.items()))[:30]],
        'sha256_fuente': digest(ELPD_CSV),
    }
    return processed, info


def load_lrlpr(path: Path, split: str, expected: int) -> tuple[list[dict], dict]:
    fields = {'image_path', 'source_path', 'text_normalized', 'scenario', 'plate_layout',
              'track_id', 'view_id', 'label_status', 'source_split', 'split'}
    rows = csv_input(path, fields, expected)
    by_track: dict[str, list[dict]] = defaultdict(list)
    by_gt: set[str] = set()
    seen_paths: set[str] = set()
    parsed = []
    for i, row in enumerate(rows, start=2):
        gt = row['text_normalized'].strip()
        layout = row['plate_layout'].strip()
        scenario = row['scenario'].strip()
        track = row['track_id'].strip()
        view = row['view_id'].strip()
        src = row['source_path'].strip().replace('\\', '/')
        rel = row['image_path'].strip().replace('\\', '/')
        if layout not in PATTERNS or not PATTERNS[layout].fullmatch(gt):
            raise ValueError(f'GT y formato incoherentes, fila {i}: {layout}: {gt}')
        if scenario not in ('Scenario-A', 'Scenario-B') or not track.startswith(scenario + '/' + layout + '/track_'):
            raise ValueError(f'Scenario/track inconsistente, fila {i}: {track}')
        if view not in ('001', '002', '003', '004', '005'):
            raise ValueError(f'Vista invalida, fila {i}: {view}')
        if row['source_split'] != 'train' or row['split'] != split or row['label_status'] != 'annotation_unverified':
            raise ValueError(f'Estado/split inesperado, fila {i}: {row}')
        ext = '.png' if scenario == 'Scenario-A' else '.jpg'
        expected_src = f'train/{track}/hr-{view}{ext}'
        if src != expected_src:
            raise ValueError(f'source_path inesperado: {src} != {expected_src}')
        if Path(rel).is_absolute():
            raise ValueError(f'image_path absoluto no permitido: {rel}')
        resolved = (path.parent / rel).resolve()
        absolute_expected = (LRLPR_IMAGES / src.removeprefix('train/')).resolve()
        if resolved != absolute_expected:
            raise ValueError(f'Ruta HR incoherente, fila {i}: {resolved} != {absolute_expected}')
        if src in seen_paths:
            raise ValueError(f'LRLPR imagen repetida: {src}')
        seen_paths.add(src)
        by_gt.add(gt)
        record = {'dataset': 'LRLPR26_HR', 'split_origen': split,
                  'grupo_visual': scenario + '/' + layout, 'image_path': src,
                  'gt': gt, 'longitud': len(gt),
                  'estado_gt': 'annotation_unverified', 'identificador_grupo': track,
                  'ruta_absoluta': str(resolved), 'solapamiento_gt_splits': 'pendiente_comprobacion',
                  'uso_propuesto': 'entrenamiento_solo_longitud_7' if split == 'train' else 'reservar_no_entrenar'}
        parsed.append(record)
        by_track[track].append({'view': view, 'gt': gt})
    for track, items in by_track.items():
        if len(items) != 5 or {r['view'] for r in items} != {'001','002','003','004','005'} or len({r['gt'] for r in items}) != 1:
            raise ValueError(f'Track inconsistente: {track}')
    info = {
        'filas': len(parsed), 'tracks': len(by_track),
        'longitudes': dict(sorted(Counter(r['longitud'] for r in parsed).items())),
        'grupos': dict(Counter(r['grupo_visual'] for r in parsed)),
        'gt_distintos': len(by_gt), 'sha256_fuente': digest(path),
    }
    return parsed, info


def make_charts(elp: list[dict], train: list[dict], folder: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    dist_elp = Counter(r['longitud'] for r in elp)
    dist_tr = Counter(r['longitud'] for r in train)
    lengths = sorted(set(dist_elp) | set(dist_tr))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([i - .18 for i in lengths], [dist_elp[i] for i in lengths], width=.36, label='ELPD V17 (733)')
    ax.bar([i + .18 for i in lengths], [dist_tr[i] for i in lengths], width=.36, label='LRLPR-26 HR train (90k)')
    ax.set_xticks(lengths)
    ax.set_yscale('symlog', linthresh=1)
    ax.set_xlabel('Longitud del GT (caracteres normalizados)')
    ax.set_ylabel('Numero de imagenes (escala simetrica log)')
    ax.set_title('Desequilibrio de longitud por dataset')
    ax.grid(axis='y', alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'distribucion_por_dataset.png', dpi=160)
    plt.close(fig)

    splits = ('train','val','test')
    fig, ax = plt.subplots(figsize=(9, 5))
    from collections import Counter as _Counter
    bottom = [0]*len(lengths)
    for split in splits:
        hist = _Counter(r['longitud'] for r in elp if r['split_origen'] == split)
        values = [hist[length] for length in lengths]
        ax.bar(lengths, values, bottom=bottom, label='ELPD '+split)
        bottom = [a + b for a,b in zip(bottom, values)]
    ax.set_xticks(lengths)
    ax.set_xlabel('Longitud del GT')
    ax.set_ylabel('Imagenes ELPD')
    ax.set_title('Longitudes ELPD V17 por split de origen')
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'longitudes_elp_por_split.png', dpi=160)
    plt.close(fig)


def draw_samples(records: list[dict], path: Path, label: str, *, key, nper=3) -> int:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    rand = random.Random(SEED)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[str(key(r))].append(r)
    selected = []
    for group in sorted(groups):
        choices = groups[group]
        selected.extend([(group, r) for r in rand.sample(choices, min(nper,len(choices)))])
    if not selected:
        return 0
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    cellw, cellh, ncols = 410, 148, 3
    nrows = (len(selected)+ncols-1)//ncols
    page = Image.new('RGB',(ncols*cellw, nrows*cellh+50),'white')
    draw = ImageDraw.Draw(page)
    draw.text((12,10), label, font=font, fill='black')
    for i, (group,r) in enumerate(selected):
        x,y = (i%ncols)*cellw, 50+(i//ncols)*cellh
        draw.rectangle((x+5,y+5,x+cellw-5,y+cellh-5), outline=(175,180,185), width=1)
        draw.text((x+12,y+10), f'{group} | GT: {r["gt"]}',font=font,fill='black')
        draw.text((x+12,y+32),f'{r["dataset"]} | {r["split_origen"]}',font=font,fill='black')
        file=Path(r['ruta_absoluta'])
        if not file.is_file():
            raise FileNotFoundError(f'No se puede hacer la hoja de contacto, falta {file}')
        with Image.open(file) as im:
            original = ImageOps.exif_transpose(im).convert('RGB')
            thumb = ImageOps.contain(original, (cellw-28,83), Image.Resampling.LANCZOS)
            page.paste(thumb,(x+(cellw-thumb.width)//2,y+57+(83-thumb.height)//2))
    path.parent.mkdir(parents=True,exist_ok=True)
    page.save(path,quality=90)
    return len(selected)


def main() -> None:
    if OUT.exists() or OUT_ZIP.exists():
        raise FileExistsError(f'No sobrescribir salidas existentes: {OUT} / {OUT_ZIP}')
    print('=== PARSeq | AUDITORIA DE DATOS PARA ESTIMACION DE LONGITUD ===', flush=True)
    elp, elp_info = load_elp()
    print(f'[OK] ELPD V17: {len(elp)} GT verificados, longitudes {elp_info["distribucion_longitud"]}',flush=True)
    ltrain, ltrain_info = load_lrlpr(LRLPR_MANIFEST_TRAIN, 'train', EXPECTED_LRLPR_TRAIN)
    print(f'[OK] LRLPR HR train: {len(ltrain)} imagenes / {ltrain_info["tracks"]} tracks',flush=True)
    lval, lval_info = load_lrlpr(LRLPR_MANIFEST_VAL, 'val', EXPECTED_LRLPR_VAL)
    print(f'[OK] LRLPR HR val: {len(lval)} imagenes / {lval_info["tracks"]} tracks',flush=True)
    ltr_gt={r['gt'] for r in ltrain}; lv_gt={r['gt'] for r in lval}
    ltr_track={r['identificador_grupo'] for r in ltrain}; lv_track={r['identificador_grupo'] for r in lval}
    leak_gt = ltr_gt & lv_gt
    leak_track = ltr_track & lv_track
    if leak_gt or leak_track:
        raise RuntimeError(f'Fuga train/val LRLPR: {len(leak_gt)} GT y {len(leak_track)} tracks compartidos')
    for r in ltrain + lval:
        r['solapamiento_gt_splits'] = 'no'
    lengths = sorted(set(r['longitud'] for r in elp+ltrain+lval))
    result = {
        'objetivo': 'auditar datos antes de disenar cabezal de longitud interno en PARSeq',
        'elp': elp_info,
        'lrlpr_train': ltrain_info,
        'lrlpr_val': lval_info,
        'lrlpr_train_val_gt_compartidos': len(leak_gt),
        'lrlpr_train_val_tracks_compartidos': len(leak_track),
        'longitudes_observadas': lengths,
        'warning': [
          'ELPD V17 ya se ha utilizado durante el desarrollo y auditoria; sus splits originales no son un test ciego.',
          'ELPD no tiene identificador fiable de vehiculo: agrupar por GT mitiga fugas textuales pero no garantiza independencia por vehiculo.',
          'LRLPR tiene 5 vistas por track y una unica longitud en GT: 7. No permite aprender por si solo longitudes variables.',
          'Las anotaciones LRLPR se consideran annotation_unverified.',
          'Este programa solo audita; no entrena ni usa etiquetas de evaluacion para ajustar modelos.',
          'La evaluacion final de la arquitectura debe usar datos independientes, reservados antes del ajuste.',
        ],
    }
    OUT.mkdir(parents=True, exist_ok=False)
    fields=['dataset','split_origen','grupo_visual','image_path','gt','longitud','estado_gt',
            'identificador_grupo','solapamiento_gt_splits','uso_propuesto']
    allrecords=elp+ltrain+lval
    csv_output(OUT/'inventario_longitudes.csv',allrecords,fields)
    dist=Counter((r['dataset'],r['split_origen'],r['grupo_visual'],r['longitud']) for r in allrecords)
    distrows=[{'dataset':a,'split_origen':b,'grupo_visual':c,'longitud':d,'imagenes':n}
              for (a,b,c,d),n in sorted(dist.items())]
    csv_output(OUT/'distribucion_longitudes.csv',distrows,['dataset','split_origen','grupo_visual','longitud','imagenes'])
    crosses=[{'gt':x['gt'],'split_origen':x['split_origen'],'image_path':x['image_path']}
             for x in elp if x['solapamiento_gt_splits']=='si']
    csv_output(OUT/'solapamientos_elp.csv',crosses,['gt','split_origen','image_path'])
    make_charts(elp,ltrain,OUT/'graficos')
    vis_elp=draw_samples(elp,OUT/'visuales'/'ejemplos_elp_por_longitud.jpg',
                         'ELPD V17 | Ejemplos ORIGINALES por longitud',key=lambda r: r['longitud'])
    # sample LRLPR only; not all 90k files are opened
    vis_lr=draw_samples(ltrain,OUT/'visuales'/'ejemplos_lrlpr_por_formato.jpg',
                        'LRLPR HR train | 7 caracteres en todos los grupos',key=lambda r: r['grupo_visual'],nper=2)
    result['originales_abiertos_para_visuales']={'ELPD':vis_elp,'LRLPR_HR_train':vis_lr}
    (OUT/'resumen.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    notes=[
        '# Inventario para un cabezal visual de longitud (PARSeq)',
        '',
        f'- ELPD V17: {len(elp)} imagenes verificadas; {len(set(r["longitud"] for r in elp))} longitudes.',
        f'- ELPD train sin cruce textual con otros splits: {elp_info["train_sin_cruce_gt"]} imagenes candidatas, no necesariamente vehiculos independientes.',
        f'- ELPD: {elp_info["gt_repetidos_entre_splits"]} etiquetas GT diferentes aparecen en varios splits.',
        f'- LRLPR-26 HR train: {len(ltrain)} imagenes / {ltrain_info["tracks"]} tracks; longitud = 7.',
        f'- LRLPR-26 HR val: {len(lval)} imagenes / {lval_info["tracks"]} tracks; no usar para entrenar.',
        '- No usar todos los ejemplos de longitud 7 junto con los pocos ejemplos de otras longitudes sin equilibrado.',
        '- No afirmar generalizacion a longitudes infrecuentes (3 y 9) sin mas datos o evaluacion especifica.',
        '- No entrenar el cabezal antes de decidir particiones por vehiculo y una prueba externa nunca usada en desarrollo.',
        '- No hay etiquetado de pais ni correccion de imagenes en este script.',
        '',
        '**Decision pendiente:** ampliar la diversidad de longitudes y fijar una evaluacion independiente antes del entrenamiento.',
        ''
    ]
    (OUT/'recomendaciones.md').write_text('\n'.join(notes),encoding='utf-8')
    OUT_ZIP.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for item in sorted(OUT.rglob('*')):
            if item.is_file():
                z.write(item,item.relative_to(OUT_ROOT))
    print('=== RESULTADOS ===',flush=True)
    print('ELPD longitudes:',elp_info['distribucion_longitud'],flush=True)
    print(f'ELPD GT compartidos entre splits: {elp_info["gt_repetidos_entre_splits"]}',flush=True)
    print(f'ELPD candidatos train sin cruce GT: {elp_info["train_sin_cruce_gt"]}',flush=True)
    print('LRLPR train/val GT/track compartidos: 0/0',flush=True)
    print(f'Visuales: {vis_elp} ELPD y {vis_lr} LRLPR',flush=True)
    print('SALIDA:',OUT,flush=True)
    print('ZIP:',OUT_ZIP,flush=True)
    print('RESULTADO: AUDITORIA COMPLETADA, SIN ENTRENAMIENTO NI GPU',flush=True)

if __name__ == '__main__':
    main()
