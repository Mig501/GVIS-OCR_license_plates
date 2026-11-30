#!/usr/bin/env python3
"""PASO 16A | PARSeq ELPD V17 | auditoría VISUAL de formatos (sin GPU).

Colocar en: scripts/analysis/parseq/prepare_parseq_elpd_format_audit.py

Usa las 733 predicciones VERIFICADAS de PARSeq V17. NO infiere, NO modifica
imágenes/GT, NO atribuye país o escudo automáticamente. Genera hojas de contacto
y plantillas de revisión que un investigador cumplimenta visualmente.

Salida: results/audit/ELPD/ELPD_V17_Auditoria_Formatos_Paso16A/
        results/audit/ELPD/PARSeq_ELPD_Paso16A_Auditoria_Formatos.zip

Requisitos: Python >=3.10, Pillow. No necesita torch ni CUDA.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
DEFAULT_CSV = PROJECT / 'results/audit/ELPD/gt_corrections_v17/parseq/predictions_verified_v17.csv'
DEFAULT_IMAGES = DATASETS / 'processed/ELPD_LPO'
DEFAULT_OUT = PROJECT / 'results/audit/ELPD/ELPD_V17_Auditoria_Formatos_Paso16A'
DEFAULT_ZIP = PROJECT / 'results/audit/ELPD/PARSeq_ELPD_Paso16A_Auditoria_Formatos.zip'

EXPECTED = 733
EXPECTED_CORRECT = 517
EXPECTED_PURE_INSERT = 127
ALNUM = re.compile(r'^[A-Z0-9]+$')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_predictions(path: Path) -> list[dict[str, str]]:
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'image_path', 'ground_truth', 'prediction_normalized', 'exact_match'}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f'Columnas no presentes en {path}: {sorted(missing)}')
        rows = list(reader)
    if len(rows) != EXPECTED:
        raise ValueError(f'No es la cohorte ELPD V17 verificada: {len(rows)} filas, esperadas {EXPECTED}')
    paths = [r['image_path'].strip().replace('\\', '/') for r in rows]
    if len(set(paths)) != EXPECTED:
        raise ValueError('Hay imágenes repetidas en el CSV de predicciones')
    for idx, (r, rel) in enumerate(zip(rows, paths), 2):
        gt = r['ground_truth'].strip()
        pred = r['prediction_normalized'].strip()
        if not gt or not ALNUM.fullmatch(gt) or (pred and not ALNUM.fullmatch(pred)):
            raise ValueError(f'GT o predicción no normalizados, fila {idx}: {gt!r}, {pred!r}')
        if r['exact_match'].strip().lower() in ('1', 'true', 'yes'):
            em = True
        elif r['exact_match'].strip().lower() in ('0', 'false', 'no'):
            em = False
        else:
            raise ValueError(f'exact_match no es booleano en fila {idx}')
        if em != (gt == pred):
            raise ValueError(f'exact_match inconsistente en fila {idx}, {rel}')
        r['image_path'] = rel
    return rows


def image_file(root: Path, rel: str) -> Path:
    relative = Path(rel)
    if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'images':
        raise ValueError(f'Ruta inesperada/insegura en dataset ELPD: {rel}')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise FileNotFoundError(f'No existe imagen ELPD: {path}')
    return path


def analyze(gt: str, pred: str) -> dict[str, str | int]:
    if gt == pred:
        return {'grupo_automatico': 'correcta', 'tipo_insercion': '',
                'caracteres_insertados': '', 'numero_caracteres_insertados': 0,
                'bloques_insercion': 0}

    # Detecta inserciones puras con alineación determinista; en secuencias
    # repetidas la posición NO es inequívoca. La revisión humana prevalece.
    ops = SequenceMatcher(None, gt, pred, autojunk=False).get_opcodes()
    extras = [(a1, pred[b1:b2]) for tag, a1, a2, b1, b2 in ops if tag == 'insert']
    pure = bool(extras) and all(tag in ('equal', 'insert') for tag, *_ in ops)
    if not pure:
        return {'grupo_automatico': 'otro_error', 'tipo_insercion': '',
                'caracteres_insertados': '', 'numero_caracteres_insertados': 0,
                'bloques_insercion': 0}

    positions = set()
    for pos, _ in extras:
        positions.add('inicial' if pos == 0 else 'final' if pos == len(gt) else 'interna')
    kind = next(iter(positions)) if len(positions) == 1 else 'mixta'
    inserted = ''.join(x for _, x in extras)
    return {'grupo_automatico': 'insercion_pura', 'tipo_insercion': kind,
            'caracteres_insertados': inserted,
            'numero_caracteres_insertados': len(inserted),
            'bloques_insercion': len(extras)}


def font(size: int):
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def make_sheets(rows: list[dict], root: Path, folder: Path, per_page: int) -> int:
    folder.mkdir(parents=True)
    cols, card_w, card_h, pad = 2, 540, 197, 16
    rows_per_page = (per_page + cols - 1) // cols
    f_title, f_meta = font(18), font(15)
    page_count = 0
    for offset in range(0, len(rows), per_page):
        page_count += 1
        subset = rows[offset:offset + per_page]
        page = Image.new('RGB', (cols * card_w + 2 * pad,
                                 rows_per_page * card_h + 64), 'white')
        draw = ImageDraw.Draw(page)
        draw.text((pad, 14), f'ELPD V17 | Paso 16A | {folder.name} | pagina {page_count}',
                  fill='#1A2D3A', font=f_title)
        for j, r in enumerate(subset):
            col, row_n = j % cols, j // cols
            x, y = pad + col * card_w, 50 + row_n * card_h
            draw.rounded_rectangle((x, y, x + card_w - 12, y + card_h - 7),
                                   radius=7, outline='#CBD5E1', width=1)
            tag = r['id_auditoria']
            draw.text((x + 12, y + 7),
                      f'{tag}  |  {r["grupo_automatico"]}  |  {r["tipo_insercion"]}',
                      fill='#102A43', font=f_meta)
            draw.text((x + 12, y + 31), f'GT: {r["ground_truth"]}    PARSeq: {r["prediction_normalized"]}',
                      fill='#152C42', font=f_meta)
            with Image.open(image_file(root, r['image_path'])) as source:
                im = ImageOps.contain(source.convert('RGB'), (card_w - 28, 101), Image.Resampling.LANCZOS)
            # Cuanto más pequeña sea la original, más importante es conservar
            # también el archivo original para la auditoría detallada.
            xx = x + (card_w - 12 - im.width) // 2
            page.paste(im, (xx, y + 61 + (101 - im.height) // 2))
            draw.text((x + 12, y + 164), r['image_path'][:58], fill='#56697B', font=f_meta)
        page.save(folder / f'hoja_{page_count:02d}.jpg', quality=90, optimize=True)
    return page_count


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path, default=DEFAULT_CSV)
    p.add_argument('--image-root', type=Path, default=DEFAULT_IMAGES)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--zip', dest='zip_path', type=Path, default=DEFAULT_ZIP)
    a = p.parse_args()

    if a.out.exists() or a.zip_path.exists():
        raise FileExistsError('Salida existente; no se sobrescribe para no perder una auditoria manual. '
                              f'Carpeta: {a.out} | ZIP: {a.zip_path}')
    if not a.predictions.is_file():
        raise FileNotFoundError(f'CSV V17 no localizado: {a.predictions}')
    records = read_predictions(a.predictions)
    for r in records:  # Prefight completo ANTES de crear archivos
        image_file(a.image_root, r['image_path'])

    audit_rows = []
    for idx, row in enumerate(records, 1):
        data = analyze(row['ground_truth'], row['prediction_normalized'])
        audit_rows.append({
            'id_auditoria': f'V17-{idx:03d}',
            'image_path': row['image_path'],
            'ground_truth': row['ground_truth'],
            'prediction_normalized': row['prediction_normalized'],
            'exact_match': row['exact_match'],
            **data,
            'pais': '',
            'formato_matricula': '',
            'escudos_centrales': '',  # si/no/dudoso
            'numero_escudos': '',
            'insercion_en_zona_escudo': '',  # si/no/dudoso/no_aplica
            'grupo_estudio': '',  # A_insercion / B_control / C_otro_error / D_fuera
            'estado_revision': 'pendiente',
            'observaciones': '',
        })
    counts = Counter(r['grupo_automatico'] for r in audit_rows)
    pure_insert = [r for r in audit_rows if r['grupo_automatico'] == 'insercion_pura']
    internal = [r for r in pure_insert if r['tipo_insercion'] == 'interna']
    if counts['correcta'] != EXPECTED_CORRECT or len(pure_insert) != EXPECTED_PURE_INSERT:
        raise RuntimeError('La fuente CSV no reproduce los recuentos V17 previstos: '
                           f'correctas={counts["correcta"]} (esperado 517), '
                           f'inserciones_puras={len(pure_insert)} (esperado 127). '
                           'Comprobar version y criterios antes de auditar.')

    a.out.mkdir(parents=True, exist_ok=False)
    keys = list(audit_rows[0])
    write_csv(a.out / 'revision_733_matriculas.csv', audit_rows, keys)
    write_csv(a.out / 'revision_127_inserciones.csv', pure_insert, keys)
    write_csv(a.out / 'revision_inserciones_internas.csv', internal, keys)

    pages_all = make_sheets(audit_rows, a.image_root, a.out / 'hojas_todas_733', per_page=12)
    pages_ins = make_sheets(pure_insert, a.image_root, a.out / 'hojas_inserciones_127', per_page=11)
    pages_int = make_sheets(internal, a.image_root, a.out / 'hojas_inserciones_internas', per_page=12)

    summary = {
        'paso': '16A', 'modelo': 'PARSeq', 'dataset': 'ELPD V17 verificado',
        'imagenes': len(audit_rows), 'grupo_automatico': dict(counts),
        'inserciones_puras': len(pure_insert),
        'tipo_insercion': dict(Counter(r['tipo_insercion'] for r in pure_insert)),
        'inserciones_internas_segun_alineacion': len(internal),
        'paginas': {'todas': pages_all, 'inserciones': pages_ins, 'internas': pages_int},
        'predicciones_csv': str(a.predictions),
        'sha256_predicciones_csv': sha256(a.predictions),
        'metodologia': 'La clasificación automática es preliminar; el país, formato, escudos y relación con la inserción se anotan manualmente.',
        'no_modifica': ['GT', 'checkpoint', 'imagenes_originales'],
        'no_hay_inferencia': True,
    }
    (a.out / 'resumen.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (a.out / 'LEEME.txt').write_text(
        'PASO 16A | AUDITORIA VISUAL ELPD V17\n\n'
        '1. Inspeccionar hojas_todas_733/ para localizar TODAS las matrículas alemanas con escudos centrales.\n'
        '2. Completar las columnas manuales de revision_733_matriculas.csv.\n'
        '3. Consultar hojas_inserciones_127/ y hojas_inserciones_internas/ para priorizar errores.\n'
        '4. Definir grupo A (alemanias/escudos + inserción interna), B (alemanias/escudos correctas),\n'
        '   C (otros errores mismo formato) y D (fuera), siempre visualmente.\n'
        '5. No deducir origen alemán solo de la estructura del GT ni asumir causalidad por coexistencia con escudos.\n'
        '6. Revisar especialmente casos con caracteres repetidos porque la alineación de inserciones puede ser ambigua.\n'
        'El ZIP es una copia inicial; si se edita el CSV hay que volver a comprimir la carpeta para compartir cambios.\n',
        encoding='utf-8')

    a.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip_path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(a.out.rglob('*')):
            if path.is_file():
                z.write(path, arcname=str(Path(a.out.name) / path.relative_to(a.out)))

    print('=== PASO 16A | AUDITORIA DE FORMATOS ELPD V17 ===', flush=True)
    print(f'Imagenes validadas: {len(audit_rows)}', flush=True)
    print(f'Correctas: {counts["correcta"]} | Inserciones puras: {len(pure_insert)} '
          f'| Otros errores: {counts["otro_error"]}', flush=True)
    print(f'Tipos de insercion (alineacion preliminar): {summary["tipo_insercion"]}', flush=True)
    print(f'Hojas generadas: {pages_all} de todas; {pages_ins} de inserciones; '
          f'{pages_int} de inserciones internas', flush=True)
    print(f'SALIDA: {a.out}', flush=True)
    print(f'ZIP: {a.zip_path}', flush=True)
    print('RESULTADO: PREPARACION FINALIZADA SIN GPU. PENDIENTE REVISION VISUAL.', flush=True)


if __name__ == '__main__':
    main()
