#!/usr/bin/env python3
"""Comparacion GTC/SMTR frente a RCTC de SVTRv2-Small en ELPD V17.

Legio2 / GVIS: Ejecutar en GPU, SIN argumentos CLI.
Ruta prevista: scripts/analysis/svtrv2/compare_svtrv2_small_gtc_rctc.py

Utiliza el script del diagnostico GTC reproducido en este mismo directorio:
    analyze_svtrv2_small_gtc_decoder.py

Respeta el checkpoint original, las 735 imagenes y los lotes historicos.
NO cambia imagenes, GT, pesos, ni entrena nada. El pre-hook del GTCDecoder
solo COPIA sus caracteristicas de entrada en CPU. RCTC las procesa DESPUES
con el modelo en eval(), evitando alterar las inferencias GTC reproducidas.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time
import zipfile

import analyze_svtrv2_small_gtc_decoder as previous

PROJECT = Path('/home/miguel.sanchez/ocr_matriculas')
OUT = PROJECT / 'results/analysis/SVTRv2/ELPD/comparacion_ramas_gtc_rctc'
ZIP = OUT.parent / 'SVTRv2_Small_ELPD_Comparacion_GTC_RCTC.zip'


def as_percent(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / denominator, 4) if denominator else 0.0


def metrics(rows: list[dict], pred_key: str) -> dict:
    n = len(rows)
    exact = sum(r[pred_key] == r['gt_v17'] for r in rows)
    edits = sum(previous.edit_distance(r['gt_v17'], r[pred_key]) for r in rows)
    chars = sum(len(r['gt_v17']) for r in rows)
    errors = Counter(previous.error_type(r['gt_v17'], r[pred_key]) for r in rows)
    return {
        'imagenes': n, 'exactas': exact, 'EM_pct': as_percent(exact, n),
        'CER_pct': as_percent(edits, chars), 'distancia_edicion_total': edits,
        'caracteres_gt': chars, 'tipos_error': dict(errors),
    }


def ctc_steps(prob, dictionary: list[str], path: str, gt: str, pred_ctc: str,
              pred_gtc: str, record_id: str, level: str, group: str):
    import torch
    if prob.ndim != 2 or len(dictionary) != prob.shape[1]:
        raise ValueError(f'Probabilidades/diccionario CTC inesperados para {path}')
    top = prob.argmax(dim=-1).tolist()
    result = []
    for t, vec in enumerate(prob):
        p2, inds = torch.topk(vec, 2)
        idx = top[t]
        emitted = idx != 0 and (t == 0 or idx != top[t - 1])
        result.append({
            'id': record_id, 'image_path': path, 'grupo': group, 'nivel': level,
            'gt': gt, 'gtc': pred_gtc, 'rctc': pred_ctc, 't': t,
            'top_id': idx, 'top_char': dictionary[idx],
            'top_p': round(float(p2[0]), 8),
            'second_id': int(inds[1]), 'second_char': dictionary[int(inds[1])],
            'margin_top2': round(float(p2[0] - p2[1]), 8),
            'p_blank': round(float(vec[0]), 8),
            'entropy': round(float(-(vec * vec.clamp_min(1e-12).log()).sum()), 8),
            'emite_ctc': int(emitted),
            'orden_caracter_emitido': sum(int(top[j] != 0 and (j == 0 or top[j] != top[j - 1])) for j in range(t + 1)) - 1 if emitted else '',
        })
    return result


def plot_metrics(m_gtc: dict, m_ctc: dict, dest: Path):
    # Graficos informativos, no necesarios para comparar predicciones.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest.mkdir(parents=True, exist_ok=True)
    for metric, file, ylabel in [
        ('EM_pct', 'em_gtc_rctc.png', 'Exact Match (%)'),
        ('CER_pct', 'cer_gtc_rctc.png', 'Character Error Rate (%)'),
    ]:
        fig, ax = plt.subplots(figsize=(6.1, 4.0))
        vals = [m_gtc[metric], m_ctc[metric]]
        bars = ax.bar(['GTC / SMTR', 'RCTC'], vals)
        ax.set_ylabel(ylabel)
        ax.set_title('SVTRv2-Small / ELPD V17')
        ax.set_ylim(0, max(1.0, max(vals) * 1.17))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals)*0.02,
                    f'{v:.2f} %', ha='center', va='bottom')
        fig.tight_layout()
        fig.savefig(dest / file, dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.1, 4.0))
    kinds = ['insercion_pura', 'omision_pura', 'otro_error_igual_longitud', 'otro_error_mixto']
    g = [m_gtc['tipos_error'].get(k, 0) for k in kinds]
    c = [m_ctc['tipos_error'].get(k, 0) for k in kinds]
    xs = list(range(len(kinds)))
    ax.bar([x - .20 for x in xs], g, width=.40, label='GTC')
    ax.bar([x + .20 for x in xs], c, width=.40, label='RCTC')
    ax.set_xticks(xs, ['Inserción', 'Omisión', 'Igual longitud', 'Mixto'])
    ax.set_ylabel('Imágenes')
    ax.legend()
    ax.set_title('Tipos de error / ELPD V17')
    fig.tight_layout()
    fig.savefig(dest / 'tipos_error_gtc_rctc.png', dpi=160)
    plt.close(fig)


def contact_sheet(cohort: list[dict], dest: Path):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default()
    width, height = 1200, 125
    result = Image.new('RGB', (width, 35 + height * len(cohort)), 'white')
    d = ImageDraw.Draw(result)
    d.text((16, 12), 'SVTRv2-Small: GTC vs RCTC | originales ELPD V17',
           fill=(18, 45, 80), font=font)
    for index, row in enumerate(cohort):
        y = 35 + index * height
        with Image.open(previous.IMAGE_ROOT / row['image_path']) as image:
            im = image.convert('RGB')
            im.thumbnail((455, 106))
            result.paste(im, (10, y + (height - im.height) // 2))
        d.text((470, y + 10), f"{row['id']}  {row['grupo']}  [{row['nivel']}]", fill=(27, 45, 72), font=font)
        d.text((470, y + 37), f"GT:   {row['gt_v17']}", fill=(30, 30, 30), font=font)
        d.text((470, y + 64), f"GTC:  {row['gtc']}", fill=(15, 110, 67) if row['gtc']==row['gt_v17'] else (163, 40, 35), font=font)
        d.text((470, y + 91), f"RCTC: {row['rctc']}", fill=(15, 110, 67) if row['rctc']==row['gt_v17'] else (163, 40, 35), font=font)
    dest.parent.mkdir(parents=True, exist_ok=True)
    result.save(dest, optimize=True)


def main():
    t0 = time.perf_counter()
    print('=== GVIS / SVTRv2-Small / COMPARACION GTC-SMTR Y RCTC ===', flush=True)
    print('[RESTRICCIONES] Misma entrada visual, checkpoint original; sin entrenamiento', flush=True)
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'No se sobrescribe una ejecucion anterior: {OUT}')
    if ZIP.exists():
        raise FileExistsError(f'No se sobrescribe ZIP anterior: {ZIP}')
    for path in (previous.CONFIG, previous.WEIGHTS, previous.V17, previous.BASELINE):
        if not path.is_file():
            raise FileNotFoundError(path)
    if previous.git_commit(previous.OPENOCR) != previous.EXPECTED_COMMIT:
        raise RuntimeError('OpenOCR no corresponde al commit auditado')
    v17 = previous.by_path(previous.read_csv(previous.V17,
                                              ['image_path', 'ground_truth', 'prediction_normalized'], 733))
    baseline_rows = previous.read_csv(previous.BASELINE,
                                      ['image_path', 'prediction_normalized'], 735)
    baseline = previous.by_path(baseline_rows)
    if not set(v17).issubset(baseline):
        raise RuntimeError('La referencia de 735 no contiene todas las imagenes V17')
    if not all(previous.IMAGE_ROOT.joinpath(k).is_file() for k in v17):
        raise FileNotFoundError('Hay imagenes ELPD V17 ausentes')
    OUT.mkdir(parents=True, exist_ok=True)
    # El auxiliar previo crea temporalmente enlaces de imagen en su OUT.
    # Redirigirlos a ESTE experimento, sin tocar la salida del diagnostico GTC.
    previous.OUT = OUT
    recog, (smtr_name, smtr), torch = previous.load_model()
    ctc_candidates = [(n, m) for n, m in recog.model.named_modules()
                      if m.__class__.__name__ == 'RCTCDecoder']
    gtc_candidates = [(n, m) for n, m in recog.model.named_modules()
                      if m.__class__.__name__ == 'GTCDecoder']
    if len(ctc_candidates) != 1 or len(gtc_candidates) != 1:
        raise RuntimeError(f'Modulos GTC/RCTC inesperados: GTC={[n for n,_ in gtc_candidates]} '
                           f'RCTC={[n for n,_ in ctc_candidates]}')
    ctc_name, rctc = ctc_candidates[0]
    gtc_name, gtc = gtc_candidates[0]
    print(f'[MODELO] GPU={torch.cuda.get_device_name(0)} | GTC={gtc_name} | RCTC={ctc_name}', flush=True)
    # Se capturan los tensores de entrada al decoder GTC. El mismo tensor es
    # la entrada compartida que se debe usar para la rama RCTC.
    encoder_batches = []
    def capture_encoder_input(_mod, inputs):
        if not inputs or not torch.is_tensor(inputs[0]) or inputs[0].ndim != 4:
            raise RuntimeError('GTCDecoder no recibe mapa visual [B,C,H,W]; no comparar ramas')
        x = inputs[0]
        if not torch.isfinite(x).all():
            raise RuntimeError('Caracteristicas visuales no finitas')
        encoder_batches.append(x.detach().to('cpu', copy=True))
        # hook observacional: no retornar tensor ni argumentos
    h = gtc.register_forward_pre_hook(capture_encoder_input)
    try:
        print('[GTC] Reproduciendo 735 imagenes con lotes originales de 8', flush=True)
        gtc_map, traces = previous.full_inference(recog, smtr, torch, baseline_rows, v17)
    finally:
        h.remove()
    expected_batches = (735 + previous.BATCH_SIZE - 1) // previous.BATCH_SIZE
    # full_inference realiza DOS calentamientos con 8 imagenes antes de la
    # inferencia final. El pre-hook GTC los ve tambien; excluirlos aqui.
    if len(encoder_batches) != expected_batches + 2:
        raise RuntimeError(f'Capturas incluyendo dos warmups: {len(encoder_batches)} != {expected_batches + 2}')
    if encoder_batches[0].shape[0] != previous.BATCH_SIZE or encoder_batches[1].shape[0] != previous.BATCH_SIZE:
        raise RuntimeError('Calentamientos no contienen exactamente 8 imagenes cada uno')
    del encoder_batches[:2]
    if sum(x.shape[0] for x in encoder_batches) != 735:
        raise RuntimeError('Captura de caracteristicas incompleta')
    if len(traces) != 733 or len(gtc_map) != 733:
        raise RuntimeError('Capturas del baseline incompletas')
    mismatches = []
    for rel, rec in gtc_map.items():
        hist = previous.normalize(baseline[rel]['prediction_normalized'])
        got = previous.normalize(previous.get_text(rec))
        if hist != got:
            mismatches.append({'image_path': rel, 'historico': hist, 'reproducido': got})
    previous.write_csv(OUT / 'discrepancias_gtc_baseline.csv', mismatches,
                       ['image_path', 'historico', 'reproducido'])
    print(f'[REPRODUCCION GTC] {733-len(mismatches)}/733', flush=True)
    if mismatches:
        raise RuntimeError('Baseline GTC no reproducido; cancelar interpretacion RCTC')

    from openrec.postprocess.ctc_postprocess import CTCLabelDecode
    from tools.engine.config import Config
    cfg = Config(str(previous.CONFIG)).cfg
    dictionary_path = Path(cfg['Global']['character_dict_path'])
    if not dictionary_path.is_absolute():
        dictionary_path = (previous.OPENOCR / dictionary_path).resolve()
    if not dictionary_path.is_file():
        raise FileNotFoundError(dictionary_path)
    ctc_decode = CTCLabelDecode(character_dict_path=str(dictionary_path),
                                use_space_char=bool(cfg['Global'].get('use_space_char',False)))
    if ctc_decode.character[0] != 'blank':
        raise RuntimeError('Indice CTC 0 no corresponde a blank')
    ctc_predictions = {}
    ctc_prob_cohort = {}
    cohort_paths = {path for _,path,_,_ in previous.COHORT}
    image_keys = [previous.pathkey(r['image_path']) for r in baseline_rows]
    offset = 0
    rctc.eval()
    with torch.inference_mode():
        for batch_i, batch_cpu in enumerate(encoder_batches):
            # Una UNICA pasada por la rama RCTC para exactamente el mismo mapa
            # visual que recibio GTC en la inferencia historica.
            prob = rctc(batch_cpu.to('cuda:0'))
            if not torch.is_tensor(prob) or prob.ndim != 3 or prob.shape[0] != batch_cpu.shape[0]:
                raise RuntimeError(f'RCTC deberia devolver [B,T,V], obtuvo {type(prob)} / {getattr(prob,"shape",None)}')
            if prob.shape[-1] != len(ctc_decode.character):
                raise RuntimeError(f'Diccionario RCTC no coincide con los logits: '
                                   f'{prob.shape[-1]} clases vs {len(ctc_decode.character)} simbolos')
            if not torch.isfinite(prob).all() or prob.min() < -1e-5 or prob.max() > 1+1e-5:
                raise RuntimeError('RCTC no devolvio probabilidades validas')
            if (prob.sum(-1) - 1).abs().max() > 1e-3:
                raise RuntimeError('RCTC deberia devolver softmax normalizado en evaluacion')
            decoded = ctc_decode(prob)
            if len(decoded) != batch_cpu.shape[0]:
                raise RuntimeError('Numero de etiquetas RCTC incoherente')
            for i, (raw, confidence) in enumerate(decoded):
                rel = image_keys[offset+i]
                if rel in v17:
                    ctc_predictions[rel] = {'raw': str(raw), 'normalized': previous.normalize(raw),
                                            'confidence': round(float(confidence),8)}
                    if rel in cohort_paths:
                        ctc_prob_cohort[rel] = prob[i].float().cpu()
            offset += batch_cpu.shape[0]
            if (batch_i+1) % 20 == 0 or batch_i+1 == len(encoder_batches):
                print(f'[RCTC] lotes {batch_i+1}/{len(encoder_batches)} · imagenes {offset}/735', flush=True)
    if set(ctc_predictions) != set(v17) or set(ctc_prob_cohort) != cohort_paths:
        raise RuntimeError('Predicciones CTC o trazas alemanas incompletas')
    # CTC tiene politica de colapso consecutivos y blank diferente de EOS de GTC.
    rows = []
    for rel in sorted(v17):
        gt = previous.normalize(v17[rel]['ground_truth'])
        gtc_raw = previous.get_text(gtc_map[rel])
        gtc_pred = previous.normalize(gtc_raw)
        ctc = ctc_predictions[rel]
        typ_gtc = previous.error_type(gt, gtc_pred)
        typ_ctc = previous.error_type(gt, ctc['normalized'])
        rows.append({
            'image_path': rel, 'gt_v17': gt, 'gtc_raw': gtc_raw, 'gtc': gtc_pred,
            'rctc_raw': ctc['raw'], 'rctc': ctc['normalized'],
            'rctc_confianza': ctc['confidence'],
            'gtc_tipo_error': typ_gtc, 'rctc_tipo_error': typ_ctc,
            'gtc_correcta': int(gt == gtc_pred),
            'rctc_correcta': int(gt == ctc['normalized']),
            'rctc_rescata_error_gtc': int(gt != gtc_pred and gt == ctc['normalized']),
            'rctc_perjudica_acierto_gtc': int(gt == gtc_pred and gt != ctc['normalized']),
            'corrige_insercion_gtc': int(typ_gtc == 'insercion_pura' and gt == ctc['normalized']),
            'introduce_insercion_ctc': int(typ_gtc == 'correcta' and typ_ctc == 'insercion_pura'),
            'distancia_gtc': previous.edit_distance(gt, gtc_pred),
            'distancia_rctc': previous.edit_distance(gt, ctc['normalized']),
        })
    previous.write_csv(OUT / 'predicciones_gtc_rctc_v17.csv', rows, list(rows[0]))
    m_gtc = metrics(rows, 'gtc')
    m_ctc = metrics(rows, 'rctc')
    improvements = [r for r in rows if r['rctc_rescata_error_gtc']]
    damaged = [r for r in rows if r['rctc_perjudica_acierto_gtc']]
    fixed_insertions = [r for r in rows if r['corrige_insercion_gtc']]
    new_insertions = [r for r in rows if r['introduce_insercion_ctc']]
    cohort = []
    token_rows = []
    for record_id, rel, group, level in previous.COHORT:
        row = next(r for r in rows if r['image_path'] == rel)
        record = {'id': record_id, 'grupo': group, 'nivel': level, **row}
        cohort.append(record)
        token_rows.extend(ctc_steps(ctc_prob_cohort[rel], ctc_decode.character, rel,
                                    row['gt_v17'], row['rctc'], row['gtc'],
                                    record_id, level, group))
    previous.write_csv(OUT / 'cohorte_alemana_27.csv', cohort, list(cohort[0]))
    previous.write_csv(OUT / 'alineamientos_ctc_alemania.csv', token_rows,
                       ['id', 'image_path', 'grupo', 'nivel', 'gt', 'gtc', 'rctc', 't',
                        'top_id', 'top_char', 'top_p', 'second_id', 'second_char',
                        'margin_top2', 'p_blank', 'entropy', 'emite_ctc', 'orden_caracter_emitido'])
    previous.write_csv(OUT / 'errores_gtc_corregidos_por_rctc.csv', improvements, list(rows[0]))
    previous.write_csv(OUT / 'aciertos_gtc_perjudicados_por_rctc.csv', damaged, list(rows[0]))
    plot_metrics(m_gtc, m_ctc, OUT / 'visuales')
    contact_sheet(cohort, OUT / 'visuales' / 'cohorte_alemana_gtc_rctc.png')
    summary = {
        'dataset': 'ELPD V17, 733 GT verificados',
        'reproduccion_gtc': 733-len(mismatches),
        'modelo': 'SVTRv2-Small / GTCDecoder + SMTRDecoder / RCTCDecoder',
        'ctc_blank_id': 0, 'ctc_simbolos': len(ctc_decode.character),
        'rctc_modo': 'salida original de RCTC sobre caracteristicas compartidas; greedy CTC',
        'gtc': m_gtc, 'rctc': m_ctc,
        'delta_EM_pp': round(m_ctc['EM_pct']-m_gtc['EM_pct'],4),
        'delta_CER_pp': round(m_ctc['CER_pct']-m_gtc['CER_pct'],4),
        'gtc_errores_corregidos_por_rctc': len(improvements),
        'gtc_aciertos_perjudicados_por_rctc': len(damaged),
        'gtc_inserciones_puras_total': m_gtc['tipos_error'].get('insercion_pura',0),
        'gtc_inserciones_puras_totalmente_corregidas_por_rctc': len(fixed_insertions),
        'nuevas_inserciones_en_aciertos_gtc': len(new_insertions),
        'cohorte_alemana_confirmada': {
           'inserciones': sum(r['grupo']=='insercion_interna' and r['nivel']=='confirmado' for r in cohort),
           'controles': sum(r['grupo']=='control' and r['nivel']=='confirmado' for r in cohort),
           'gtc_aciertos_5': sum(r['gtc_correcta'] for r in cohort if r['grupo']=='insercion_interna'),
           'rctc_aciertos_5': sum(r['rctc_correcta'] for r in cohort if r['grupo']=='insercion_interna'),
           'gtc_aciertos_controles_confirmados': sum(r['gtc_correcta'] for r in cohort if r['grupo']=='control' and r['nivel']=='confirmado'),
           'rctc_aciertos_controles_confirmados': sum(r['rctc_correcta'] for r in cohort if r['grupo']=='control' and r['nivel']=='confirmado'),
        },
        'checkpoint_sha256': previous.EXPECTED_SHA,
        'openocr_commit': previous.EXPECTED_COMMIT,
        'config_sha256': previous.digest(previous.CONFIG),
        'baseline_sha256': previous.digest(previous.BASELINE),
        'v17_sha256': previous.digest(previous.V17),
        'sin_finetuning': True, 'sin_cambios_imagenes': True, 'sin_cambios_pesos': True,
        'segundos': round(time.perf_counter()-t0,2),
    }
    (OUT / 'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    report = [
        '# SVTRv2-Small: GTC/SMTR vs RCTC en ELPD V17', '',
        '## Metodologia', '',
        '- 735 imagenes y lotes de 8 del baseline, filtrando despues 733 etiquetas V17 verificadas.',
        '- GTC reproducido al 100 %. RCTC procesado con exactamente las mismas caracteristicas del encoder.',
        '- Salidas GTC y RCTC del mismo checkpoint oficial y arquitectura original.',
        '- CTC: decodificacion greedy con colapso de repeticiones y supresion de blank id=0.',
        '- Sin entrenamiento, sin cambios de pesos, sin editar imagenes.', '',
        '## Metricas globales', '',
        '| Rama | EM | CER | Inserciones puras |', '|---|---:|---:|---:|',
        f'| GTC | {m_gtc["EM_pct"]:.2f}% | {m_gtc["CER_pct"]:.2f}% | {m_gtc["tipos_error"].get("insercion_pura",0)} |',
        f'| RCTC | {m_ctc["EM_pct"]:.2f}% | {m_ctc["CER_pct"]:.2f}% | {m_ctc["tipos_error"].get("insercion_pura",0)} |', '',
        '## Transiciones', '',
        f'- Errores GTC corregidos por RCTC: {len(improvements)}.',
        f'- Aciertos GTC perjudicados por RCTC: {len(damaged)}.',
        f'- Inserciones puras GTC totalmente corregidas por RCTC: {len(fixed_insertions)}.',
        f'- Aciertos GTC que pasan a insercion pura en RCTC: {len(new_insertions)}.', '',
        '## Casos alemanes', '',
        '| ID | GT | GTC | RCTC | Resultado GTC | Resultado RCTC |',
        '|---|---|---|---|---|---|',
    ]
    for r in cohort:
        if r['grupo'] == 'insercion_interna':
            report.append(f'| {r["id"]} | {r["gt_v17"]} | {r["gtc"]} | {r["rctc"]} | {r["gtc_tipo_error"]} | {r["rctc_tipo_error"]} |')
    report += ['', '## Limitaciones', '',
       '- RCTC se ejecuta en el mismo checkpoint y mapas visuales que GTC, pero su salida no formaba parte del baseline historico GTC.',
       '- La confianza entre GTC y RCTC no debe compararse directamente como si estuviese calibrada.',
       '- Es una comparacion descriptiva: no se ha implementado ninguna seleccion automatica de rama.',
       '- Los GT de LRLPR-26 quedan fuera y no se utiliza el test reservado.',
       '- ELPD V17 ha sido examinado durante el desarrollo; no es test independiente definitivo.',
       '- Los alineamientos greedy CTC no prueban causalidad por si solos.', '',
       '## Decision siguiente', '',
       'Si RCTC corrige errores de GTC sin demasiados falsos positivos, investigar criterios internos sin GT para elegir rama; ',
       'si ambas ramas repiten los errores, estudiar la creacion de caracteres por las representaciones compartidas del encoder.']
    (OUT / 'informe.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    with (OUT / 'SHA256SUMS.txt').open('w',encoding='utf-8') as f:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and path.name != 'SHA256SUMS.txt':
                f.write(previous.digest(path) + '  ' + str(path.relative_to(OUT)) + '\n')
    with zipfile.ZipFile(ZIP, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file():
                z.write(path, arcname=OUT.name + '/' + str(path.relative_to(OUT)))
    print(f'[RESULTADOS] GTC EM={m_gtc["EM_pct"]:.2f}% / RCTC EM={m_ctc["EM_pct"]:.2f}%',flush=True)
    print(f'[TRANSICIONES] GTC corregidas={len(improvements)} / GTC perjudicadas={len(damaged)}',flush=True)
    print(f'[ZIP] {ZIP}',flush=True)

if __name__ == '__main__':
    main()
