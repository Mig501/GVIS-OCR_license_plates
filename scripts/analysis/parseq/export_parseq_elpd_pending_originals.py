#!/usr/bin/env python3
"""Exporta SOLO los originales ELPD V17 pendientes de auditoria visual.

Ruta de instalacion:
  scripts/analysis/parseq/export_parseq_elpd_pending_originals.py

Ejecucion: sin argumentos, con la task de CPU de VS Code/SLURM.

Entradas ya generadas en el cluster:
  results/audit/ELPD/ELPD_V17_Auditoria_Formatos_Paso16A/revision_733_matriculas.csv
  results/audit/ELPD/PARSeq_ELPD_Originales_Revision_Prioritaria.zip
  /home/miguel.sanchez/datasets/ocr_matriculas/processed/ELPD_LPO/images/

El CSV contenido en el ZIP prioritario identifica los 66 originales revisados.
El programa exporta los 667 restantes, distribuidos en cuatro ZIP independientes,
con recortes ORIGINALES intactos, hojas de contacto y CSV de revision por lote.
No ejecuta PARSeq, no usa GPU y no modifica datos de entrada ni GT.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
AUDIT = PROJECT / 'results/audit/ELPD'
CATALOG_CSV = AUDIT / 'ELPD_V17_Auditoria_Formatos_Paso16A/revision_733_matriculas.csv'
PRIORITY_ZIP = AUDIT / 'PARSeq_ELPD_Originales_Revision_Prioritaria.zip'
ORIGINALS_ROOT = DATASETS / 'processed/ELPD_LPO'
OUT_DIR = AUDIT / 'ELPD_Originales_Pendientes'

EXPECTED_TOTAL = 733
EXPECTED_DONE = 66
EXPECTED_PENDING = EXPECTED_TOTAL - EXPECTED_DONE
NUM_BATCHES = 4
PER_SHEET = 8


def csv_rows(text: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(text, newline=''))
    fields = list(reader.fieldnames or [])
    return fields, list(reader)


def csv_bytes(rows: list[dict[str, str]], fields: list[str]) -> bytes:
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return ('\ufeff' + buffer.getvalue()).encode('utf-8')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_catalog() -> tuple[list[str], list[dict[str, str]]]:
    if not CATALOG_CSV.is_file():
        raise FileNotFoundError(f'No existe el catalogo V17: {CATALOG_CSV}')
    fields, rows = csv_rows(CATALOG_CSV.read_text(encoding='utf-8-sig'))
    required = {'id_auditoria', 'image_path', 'ground_truth', 'prediction_normalized',
                'grupo_automatico', 'tipo_insercion', 'exact_match'}
    if not required.issubset(fields):
        raise ValueError(f'Catalogo incompatible: faltan {sorted(required - set(fields))}')
    if len(rows) != EXPECTED_TOTAL:
        raise ValueError(f'Catalogo V17: {len(rows)} filas; esperadas {EXPECTED_TOTAL}')
    if len({r['id_auditoria'] for r in rows}) != EXPECTED_TOTAL:
        raise ValueError('Hay ID de auditoria repetidos')
    if len({r['image_path'] for r in rows}) != EXPECTED_TOTAL:
        raise ValueError('Hay rutas de imagen repetidas')
    if Counter(r['grupo_automatico'] for r in rows) != Counter(
            {'correcta': 517, 'insercion_pura': 127, 'otro_error': 89}):
        raise ValueError('El catalogo no tiene los recuentos validados V17')
    return fields, rows


def load_reviewed_priority() -> dict[str, dict[str, str]]:
    if not PRIORITY_ZIP.is_file():
        raise FileNotFoundError(f'No existe el ZIP prioritario previo: {PRIORITY_ZIP}')
    with zipfile.ZipFile(PRIORITY_ZIP) as arc:
        bad = arc.testzip()
        if bad:
            raise ValueError(f'ZIP prioritario corrupto: {bad}')
        if 'revision_originales.csv' not in arc.namelist():
            raise ValueError('ZIP prioritario sin revision_originales.csv')
        _, rows = csv_rows(arc.read('revision_originales.csv').decode('utf-8-sig'))
    if len(rows) != EXPECTED_DONE:
        raise ValueError(f'ZIP prioritario contiene {len(rows)} casos; esperados {EXPECTED_DONE}')
    by_id = {r['id_auditoria']: r for r in rows}
    if len(by_id) != EXPECTED_DONE:
        raise ValueError('ZIP prioritario tiene IDs repetidos')
    return by_id


def safe_original(relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or len(rel.parts) != 2 or rel.parts[0] != 'images' or '..' in rel.parts:
        raise ValueError(f'Ruta insegura: {relative}')
    root = ORIGINALS_ROOT.resolve()
    file = (root / rel).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise FileNotFoundError(f'Falta imagen original: {file}')
    return file


def get_font(size: int) -> ImageFont.ImageFont:
    for name in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def view(im: Image.Image, size: tuple[int, int], *, contrast: bool) -> Image.Image:
    image = ImageOps.exif_transpose(im).convert('RGB')
    if contrast:
        image = ImageOps.autocontrast(image, cutoff=1)
    scaled = ImageOps.contain(image, size, method=Image.Resampling.NEAREST)
    canvas = Image.new('RGB', size, (238, 239, 241))
    canvas.paste(scaled, ((size[0] - scaled.width) // 2,
                          (size[1] - scaled.height) // 2))
    return canvas


def contact_sheet(rows: list[dict[str, str]], number: int, letter: str) -> bytes:
    width, height = 1560, 1350
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    title, label, caption = get_font(27), get_font(20), get_font(16)
    draw.text((22, 18), f'ELPD V17 | Originales pendientes | Lote {letter} | hoja {number:02d}',
              font=title, fill=(20, 39, 60))
    draw.text((22, 61),
              'Izquierda: ampliacion del original | Derecha: autocontraste (solo inspeccion)',
              font=caption, fill=(80, 80, 80))
    for index, row in enumerate(rows):
        column, line = index % 2, index // 2
        x = 22 + column * 775
        y = 103 + line * 307
        draw.rectangle((x, y, x + 756, y + 292), outline=(193, 197, 203), width=2)
        draw.text((x + 12, y + 9),
                  f'{row["id_auditoria"]} | {row["grupo_automatico"]} | {row["tipo_insercion"]}',
                  fill=(23, 46, 67), font=label)
        draw.text((x + 12, y + 45),
                  f'GT: {row["ground_truth"]} | PARSeq: {row["prediction_normalized"]}',
                  fill=(25, 34, 42), font=caption)
        original = safe_original(row['image_path'])
        with Image.open(original) as im:
            dims = im.size
            canvas.paste(view(im, (350, 155), contrast=False), (x + 12, y + 90))
            canvas.paste(view(im, (350, 155), contrast=True), (x + 391, y + 90))
        draw.text((x + 12, y + 257),
                  f'Original: {dims[0]}x{dims[1]} px | {row["image_path"][:46]}',
                  fill=(78, 78, 78), font=caption)
    out = io.BytesIO()
    canvas.save(out, format='JPEG', quality=92, subsampling=0)
    return out.getvalue()


def audit_columns(fields: list[str]) -> list[str]:
    additions = ('pais_confirmado', 'formato_confirmado', 'sellos_centrales',
                 'numero_sellos', 'legibilidad_original', 'grupo_final',
                 'confianza_revision', 'estado_revision_original', 'observaciones_original')
    return list(dict.fromkeys([*fields, *additions]))


def audit_row(row: dict[str, str]) -> dict[str, str]:
    result = row.copy()
    result.update({'pais_confirmado': '', 'formato_confirmado': '',
                   'sellos_centrales': '', 'numero_sellos': '',
                   'legibilidad_original': '', 'grupo_final': '',
                   'confianza_revision': '', 'estado_revision_original': 'pendiente',
                   'observaciones_original': ''})
    return result


def main() -> None:
    fields, all_rows = load_catalog()
    reviewed = load_reviewed_priority()
    mapped = {row['id_auditoria']: row for row in all_rows}
    for key, old in reviewed.items():
        if key not in mapped:
            raise ValueError(f'ID revisado no presente en V17: {key}')
        row = mapped[key]
        if any(row[col] != old[col] for col in ('image_path', 'ground_truth', 'prediction_normalized')):
            raise ValueError(f'Datos distintos para caso revisado {key}')
    pending = [r for r in all_rows if r['id_auditoria'] not in reviewed]
    if len(pending) != EXPECTED_PENDING:
        raise ValueError(f'Pendientes {len(pending)}, esperados {EXPECTED_PENDING}')
    for row in pending:
        safe_original(row['image_path'])

    letters = tuple('ABCD')
    assert len(letters) == NUM_BATCHES
    base, remainder = divmod(len(pending), NUM_BATCHES)
    slices = []
    start = 0
    for letter in letters:
        length = base + (1 if len(slices) < remainder else 0)
        slices.append((letter, pending[start:start + length]))
        start += length
    assert start == EXPECTED_PENDING
    destination = [(letter, AUDIT / f'PARSeq_ELPD_Originales_Pendientes_Lote_{letter}.zip', rows)
                   for letter, rows in slices]
    if OUT_DIR.exists() or any(path.exists() for _, path, _ in destination):
        raise FileExistsError('Ya existe la salida de la auditoria pendiente. '
                              'No se sobrescribe una revision anterior.')
    AUDIT.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=False, exist_ok=False)

    columns = audit_columns(fields)
    (OUT_DIR / 'revision_originales_pendientes.csv').write_bytes(
        csv_bytes([audit_row(r) for r in pending], columns))
    run_summary = {
        'dataset': 'ELPD V17', 'total_imagenes': EXPECTED_TOTAL,
        'ya_exportadas_revision_prioritaria': len(reviewed),
        'pendientes_exportados': len(pending),
        'lotes': {letter: len(rows) for letter, rows in slices},
        'fuente_csv': str(CATALOG_CSV), 'fuente_csv_sha256': sha256(CATALOG_CSV),
        'zip_prioritario': str(PRIORITY_ZIP), 'zip_prioritario_sha256': sha256(PRIORITY_ZIP),
        'no_gpu': True, 'no_ocr': True, 'no_modifica_gt': True,
        'anotacion_visual': 'No deducir pais ni causalidad a partir de la prediccion.',
    }
    (OUT_DIR / 'resumen_exportacion.json').write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for letter, archive_path, part in destination:
        temp = OUT_DIR / f'.{archive_path.name}.tmp'
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=5, allowZip64=True) as z:
            z.writestr('LEEME.txt',
                       'ELPD V17 | Originales pendientes de auditoria visual\n'
                       f'Lote {letter}: {len(part)} casos, sin repeticion del lote prioritario.\n'
                       'Los archivos originales/ son COPIAS EXACTAS del dataset.\n'
                       'Las hojas muestran ampliaciones y autocontraste para inspeccion, '\
                       'no son nuevos datos de entrenamiento.\n'
                       'Rellenar revision_originales_lote.csv manualmente, sin asumir '\
                       'causalidad de los sellos por proximidad textual.\n'
                       'No se ha ejecutado PARSeq.\n')
            z.writestr('revision_originales_lote.csv',
                       csv_bytes([audit_row(row) for row in part], columns))
            for row in part:
                original = safe_original(row['image_path'])
                z.write(original, arcname=f'originales/{row["id_auditoria"]}__{original.name}')
            page_count = 0
            for offset in range(0, len(part), PER_SHEET):
                page_count += 1
                data = contact_sheet(part[offset:offset + PER_SHEET], page_count, letter)
                z.writestr(f'hojas_originales/hoja_{page_count:02d}.jpg', data)
            z.writestr('resumen_lote.json', json.dumps({
                'lote': letter, 'imagenes_originales': len(part),
                'hojas_contacto': page_count,
                'grupos_automaticos': dict(Counter(r['grupo_automatico'] for r in part)),
                'id_primero': part[0]['id_auditoria'], 'id_ultimo': part[-1]['id_auditoria'],
            }, indent=2, ensure_ascii=False) + '\n')
        os.replace(temp, archive_path)
        print(f'Lote {letter}: {len(part)} originales, {page_count} hojas | {archive_path}',
              flush=True)
    print('=== AUDITORIA ELPD V17 | EXPORTACION PENDIENTE ===', flush=True)
    print(f'Total: {len(all_rows)} | Revisados antes: {len(reviewed)} | Pendientes: {len(pending)}',
          flush=True)
    print(f'CSV de revision: {OUT_DIR / "revision_originales_pendientes.csv"}', flush=True)
    print('RESULTADO: EXPORTACION COMPLETA; PENDIENTE CLASIFICACION VISUAL.', flush=True)


if __name__ == '__main__':
    main()
