#!/usr/bin/env python3
"""PASO 16A | Exportar recortes originales de ELPD V17 para comprobación visual.

Instalar en scripts/analysis/parseq/export_parseq_elpd_original_images.py

Uso (CPU, sin GPU):
    python scripts/analysis/parseq/export_parseq_elpd_original_images.py
    python scripts/analysis/parseq/export_parseq_elpd_original_images.py --mode all

Lee solamente el catálogo del Paso 16A y los originales ELPD. No ejecuta OCR,
no cambia GT, imágenes ni predicciones. Genera ZIP con copias exactas de los
originales, hojas de contacto de APOYO y un CSV para validar manualmente.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
DATASETS = Path('/home/miguel.sanchez/datasets/ocr_matriculas')
DEFAULT_CSV = (PROJECT / 'results/audit/ELPD/'
               'ELPD_V17_Auditoria_Formatos_Paso16A/revision_733_matriculas.csv')
DEFAULT_IMAGE_ROOT = DATASETS / 'processed/ELPD_LPO'
DEFAULT_OUTPUT_PARENT = PROJECT / 'results/audit/ELPD'

# Selección documental de la primera pasada visual. NO es una clasificación
# automática inferida del nombre de matrícula; las categorías siguen sujetas
# a revisión de los recortes originales.
PENDIENTES = '''055 063 397 398 399 400 509 513 514 571 574 575 576 577
582 583 585 589 592 593 594 595 602 603 604 605 607 709 710 715
720 721 722 724 727'''
INSERCIONES_A = '''033 068 372 469 570 606'''
CONTROLES_B = '''049 167 180 269 435 479 482 494 507 512 524 526 533
596 597 598 599 645 646'''
OTROS_ERRORES_C = '''015 166 168 485 732'''
VERDE_ESPECIAL = '''058'''


def ids(text: str) -> set[str]:
    return {f'V17-{int(x):03d}' for x in text.split()}


FOCUS_GROUPS = {
    'pendiente_original': ids(PENDIENTES),
    'A_insercion_interna': ids(INSERCIONES_A),
    'B_control_correcto': ids(CONTROLES_B),
    'C_otro_error': ids(OTROS_ERRORES_C),
    'variante_verde': ids(VERDE_ESPECIAL),
}
assert {k: len(v) for k, v in FOCUS_GROUPS.items()} == {
    'pendiente_original': 35, 'A_insercion_interna': 6,
    'B_control_correcto': 19, 'C_otro_error': 5, 'variante_verde': 1,
}
assert sum(map(len, FOCUS_GROUPS.values())) == len(set().union(*FOCUS_GROUPS.values())) == 66
ID_TO_GROUP = {case_id: group for group, cases in FOCUS_GROUPS.items() for case_id in cases}


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {
            'id_auditoria', 'image_path', 'ground_truth', 'prediction_normalized',
            'exact_match', 'grupo_automatico', 'tipo_insercion',
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'CSV incompatible: faltan {sorted(missing)}')
        rows = list(reader)
    if len(rows) != 733:
        raise ValueError(f'Se esperaban 733 filas V17; recibidas {len(rows)}')
    if len({row['id_auditoria'] for row in rows}) != len(rows):
        raise ValueError('IDs repetidos en CSV')
    if len({row['image_path'] for row in rows}) != len(rows):
        raise ValueError('Rutas de imagen repetidas en CSV')
    counts = Counter(row['grupo_automatico'] for row in rows)
    expected = Counter({'correcta': 517, 'insercion_pura': 127, 'otro_error': 89})
    if counts != expected:
        raise ValueError(f'Recuentos V17 inesperados: {counts}; esperados: {expected}')
    if not set(ID_TO_GROUP).issubset({row['id_auditoria'] for row in rows}):
        raise ValueError('Faltan IDs pendientes o de la cohorte en el catálogo 16A')
    return rows


def get_image(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts or len(rel.parts) != 2 or rel.parts[0] != 'images':
        raise ValueError(f'Ruta insegura: {relative}')
    result = (root / rel).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise FileNotFoundError(f'No se encuentra el original: {result}')
    return result


def font(size: int):
    for name in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf']:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(image: Image.Image, size: tuple[int, int], *, enhance: bool) -> Image.Image:
    source = ImageOps.exif_transpose(image).convert('RGB')
    if enhance:
        source = ImageOps.autocontrast(source, cutoff=1)
    # La ampliación es solo para comparar. El ZIP conserva el fichero original.
    picture = ImageOps.contain(source, size, method=Image.Resampling.NEAREST)
    result = Image.new('RGB', size, (238, 239, 241))
    result.paste(picture, ((size[0] - picture.width) // 2,
                           (size[1] - picture.height) // 2))
    return result


def sheet(rows: list[dict[str, str]], images_root: Path, number: int) -> bytes:
    W, H = 1560, 1350
    canvas = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(canvas)
    heading, label, small = font(29), font(21), font(17)
    draw.text((24, 20), f'PASO 16A | Originales | hoja {number:02d}',
              fill=(19, 33, 56), font=heading)
    draw.text((24, 63), 'Izquierda: original ampliado | Derecha: autocontraste SOLO para inspección',
              fill=(70, 70, 70), font=small)
    cw, ch, left, top = 756, 292, 22, 103
    for index, row in enumerate(rows):
        col, rr = index % 2, index // 2
        x, y = left + col * 775, top + rr * 307
        draw.rectangle((x, y, x + cw, y + ch), outline=(195, 198, 202), width=2)
        case_id = row['id_auditoria']
        group = ID_TO_GROUP.get(case_id, 'sin_clasificar')
        draw.text((x + 12, y + 9), f'{case_id}   {group}', fill=(10, 41, 69), font=label)
        draw.text((x + 12, y + 45),
                  f'GT: {row["ground_truth"]}   PARSeq: {row["prediction_normalized"]}',
                  fill=(15, 22, 28), font=small)
        original = get_image(images_root, row['image_path'])
        with Image.open(original) as im:
            dims = im.size
            canvas.paste(panel(im, (350, 155), enhance=False), (x + 12, y + 90))
            canvas.paste(panel(im, (350, 155), enhance=True), (x + 391, y + 90))
        draw.text((x + 12, y + 257),
                  f'Original: {dims[0]}x{dims[1]} px | {row["image_path"]}',
                  fill=(76, 76, 76), font=small)
    file = BytesIO()
    canvas.save(file, format='JPEG', quality=93, subsampling=0)
    return file.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-csv', type=Path, default=DEFAULT_CSV)
    parser.add_argument('--image-root', type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument('--out-parent', type=Path, default=DEFAULT_OUTPUT_PARENT)
    parser.add_argument('--mode', choices=['focus', 'all'], default='focus',
                        help='focus = 66 casos prioritarios; all = 733 originales para auditoría exhaustiva')
    args = parser.parse_args()

    rows = load_rows(args.source_csv)
    if args.mode == 'focus':
        selected = [row for row in rows if row['id_auditoria'] in ID_TO_GROUP]
        assert len(selected) == 66
    else:
        selected = rows

    # Preparación íntegra antes de generar ningún archivo.
    locations = [get_image(args.image_root, row['image_path']) for row in selected]
    stem = 'PARSeq_ELPD_Originales_Revision_Prioritaria' if args.mode == 'focus' else 'PARSeq_ELPD_Originales_Revision_Completa'
    zip_path = args.out_parent / f'{stem}.zip'
    if zip_path.exists():
        raise FileExistsError(f'Archivo existente, no se sobrescribe: {zip_path}')
    args.out_parent.mkdir(parents=True, exist_ok=True)
    fields = ['id_auditoria', 'image_path', 'ground_truth', 'prediction_normalized',
              'exact_match', 'grupo_automatico', 'tipo_insercion', 'grupo_preliminar',
              'pais_confirmado', 'formato_confirmado', 'sellos_centrales',
              'numero_sellos', 'legibilidad_original', 'grupo_final', 'observaciones_revision']
    manifest = BytesIO()
    text_io = __import__('io').TextIOWrapper(manifest, encoding='utf-8-sig', newline='', write_through=True)
    writer = csv.DictWriter(text_io, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in selected:
        writer.writerow({**row, 'grupo_preliminar': ID_TO_GROUP.get(row['id_auditoria'], 'sin_clasificar'),
                         'pais_confirmado': '', 'formato_confirmado': '',
                         'sellos_centrales': '', 'numero_sellos': '',
                         'legibilidad_original': '', 'grupo_final': '',
                         'observaciones_revision': ''})
    text_io.flush()
    csv_data = manifest.getvalue()
    text_io.detach()

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr('LEEME.txt',
                         'PASO 16A | Originales ELPD V17 (sin GPU ni OCR)\n'
                         'Los archivos de originales/ son COPIAS EXACTAS de los recortes del dataset.\n'
                         'Las hojas de contacto contienen una vista ampliada y otra con autocontraste.\n'
                         'No interpretar autocontraste como nueva evidencia sobre el GT.\n'
                         'Cumplimentar revision_originales.csv visualmente.\n'
                         'Sin clasificar NO significa no alemán.\n')
        archive.writestr('revision_originales.csv', csv_data)
        for row, original in zip(selected, locations):
            archive.write(original,
                          arcname=f'originales/{row["id_auditoria"]}__{original.name}')
        for batch_start in range(0, len(selected), 8):
            page = batch_start // 8 + 1
            archive.writestr(f'hojas_originales/hoja_{page:02d}.jpg',
                             sheet(selected[batch_start:batch_start + 8], args.image_root, page))
        archive.writestr('resumen.json', json.dumps({
            'paso': '16A', 'modo': args.mode, 'n_imagenes': len(selected),
            'grupos_preliminares': dict(Counter(ID_TO_GROUP.get(r['id_auditoria'], 'sin_clasificar')
                                                  for r in selected)),
            'no_inferencia': True, 'no_cambios_en_dataset': True,
            'pendiente': 'Verificar originales y completar revisión de los 733 antes de concluir exhaustividad',
        }, ensure_ascii=False, indent=2))
    print('=== PASO 16A | EXPORTACION DE ORIGINALES ===', flush=True)
    print('Modo:', args.mode, '| Imagenes:', len(selected), flush=True)
    print('Grupos:', dict(Counter(ID_TO_GROUP.get(r['id_auditoria'], 'sin_clasificar') for r in selected)), flush=True)
    print('Hojas:', (len(selected) + 7) // 8, flush=True)
    print('ZIP:', zip_path, flush=True)
    print('RESULTADO: EXPORTACION FINALIZADA SIN GPU. PENDIENTE REVISION VISUAL.', flush=True)


if __name__ == '__main__':
    main()
