"""Rebuild calibrated source inputs from immutable deposits and request receipts."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from .audit import endpoint_info, jsonl, measurement, sha, table, tagged
from .identity import near_neighbors, structure
from .public_audit import (
    assay_endpoint, asset_record, catalog, chembl_evidence, numbers, save, source_records, tested_at, write_lines,
)
from .qc_gate import molar_dose

VERSION = '2.0.0-sources.3'
FROZEN = '20261127T022759-a08121'
AREA = '核心单体母核近邻与药对'
AIDS = (651757, 586, 773885)
PBMC = '10.3389/fphar.2021.673485'
S04 = '10.1002/mnfr.201400799'
POTENCY_TYPES = {'ic50', 'ec50', 'ki', 'kd', 'ac50'}
RELATIONS = {'=', '<', '>', '<=', '>='}
WORD = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


def load(path):
    return json.loads(path.read_bytes())


def evidence(path, locator=None):
    return {'path': str(path.resolve()), 'sha256': sha(path), 'locator': locator}


def seed_structure_join(local, frozen_raw, frozen_processed, receipts):
    seeds, local_molecules = catalog(local, frozen_raw)
    structure_path = frozen_processed / 'chembl_structures.jsonl'
    cached = {row['chembl_id']: row for row in jsonl(structure_path)}
    frozen_ids = defaultdict(list)
    similarity_pages = defaultdict(list)
    for receipt in receipts:
        if not receipt['id'].startswith('chembl-similarity-'):
            continue
        raw_seed = receipt['id'].split('-')[2]
        scope = receipt['scope']
        asset = receipt.get('asset')
        page = dict(receipt=receipt['id'], asset=asset, raw_seed=raw_seed, status=receipt['status'])
        if asset:
            body = load(frozen_raw / asset)
            meta = body['page_meta']
            rows = body['molecules']
            page.update(offset=meta['offset'], total=meta['total_count'], returned=len(rows),
                        next=meta['next'], sha256=receipt['sha256'])
            for index, row in enumerate(rows):
                identifier = row['molecule_chembl_id']
                fields = row.get('molecule_structures') or {}
                frozen_ids[identifier].append({'raw_seed': raw_seed, 'seed_id': scope, 'asset': asset,
                    'index': index, 'registered_inchikey': fields.get('standard_inchi_key'),
                    'canonical_smiles': fields.get('canonical_smiles'), 'database_similarity': row.get('similarity'),
                    'hierarchy_parent': (row.get('molecule_hierarchy') or {}).get('parent_chembl_id')})
        similarity_pages[scope].append(page)

    by_parent = dict(local_molecules)
    normalized_ids = {}
    for identifier, originals in sorted(frozen_ids.items()):
        candidates = {e['canonical_smiles'] for e in originals if e['canonical_smiles']}
        parents = [(raw, structure(raw)) for raw in sorted(candidates)]
        parents = [item for item in parents if item[1]]
        status = 'unparsed'
        item = {}
        if len({p['inchikey'] for _, p in parents}) == 1:
            item = parents[0][1]
            old = cached.get(identifier)
            item['cached_replay_match'] = bool(old and all(item[k] == old[k] for k in
                ('inchikey', 'raw_inchikey', 'scaffold', 'fingerprint_on_bits')))
            by_parent.setdefault(item['inchikey'], {**item, 'natural': bool(old and old['natural']),
                                                   'families': old['families'] if old else []})
            verified = all(e['registered_inchikey'] == item['raw_inchikey'] for e in originals
                           if e['canonical_smiles'])
            status = 'resolved' if verified else 'registered_key_conflict'
        elif parents:
            status = 'ambiguous_parent'
        normalized_ids[identifier] = {'chembl_id': identifier, **item, 'status': status,
                                      'frozen_sources': originals}
    near_neighbors(by_parent, seeds)
    mirrors = defaultdict(list)
    for identifier, row in normalized_ids.items():
        if row['status'] == 'resolved':
            mirrors[row['inchikey']].append(identifier)
    for row in normalized_ids.values():
        if row.get('inchikey'):
            parent = by_parent[row['inchikey']]
            row.update(near_seeds=parent['near_seeds'], natural=parent['natural'], families=parent['families'],
                       mirror_chembl_ids=mirrors[row['inchikey']])
    seed_ledger = []
    for seed in seeds:
        pages = similarity_pages[seed['id']]
        ordered = sorted((p for p in pages if p.get('asset')), key=lambda p: p['offset'])
        expected = 0
        gap = []
        for p in ordered:
            if p['offset'] != expected:
                gap.append([expected, p['offset']])
            expected = p['offset'] + p['returned']
        covered = bool(ordered and not gap and not ordered[-1]['next'] and expected == ordered[0]['total']
                       and all(p['total'] == expected for p in ordered))
        parent = by_parent.get(seed['inchikey'], {})
        seed_ledger.append({'seed_id': seed['id'], 'name': seed['name'], 'family': seed['family'],
                            'inchikey': seed['inchikey'] or None, 'smiles': parent.get('smiles'),
                            'structure_evidence': parent.get('evidence'), 'frozen_seed_evidence': seed.get('evidence'),
                            'pages': pages, 'page_missing_ranges': gap,
                            'coverage': 'complete' if covered else 'partial' if pages else 'no_frozen_similarity_query'})
    return seed_ledger, normalized_ids, by_parent


def receipt_pages(raw, ledger_path, receipts, key):
    """Independently inspect page coverage rather than trusting aggregate labels."""
    ledger = load(ledger_path)
    pages = [receipts[name] for name in ledger['pages']]
    seen = []
    records = []
    offset = 0
    expected = None
    valid = True
    for index, page in enumerate(pages):
        if not page.get('asset'):
            valid = False
            continue
        payload = load(raw / page['asset'])
        meta = payload.get('page_meta')
        if meta is None:
            page_records = payload['resultList']['result']
            total = payload['hitCount']
            valid = valid and (index == 0 or page['url'] != pages[index - 1]['url'])
        else:
            page_records = payload[key]
            total = meta['total_count']
            valid = valid and meta['offset'] == offset and bool(meta['next']) == (offset + len(page_records) < total)
        expected = total if expected is None else expected
        valid = valid and total == expected and page['returned'] == len(page_records)
        offset += len(page_records)
        seen.append({'receipt': page['id'], 'asset': page['asset'], 'returned': len(page_records),
                     'total': total, 'next': page.get('next'), 'offset': offset - len(page_records),
                     'sha256': page['sha256']})
        records.extend((page, i, item) for i, item in enumerate(page_records))
    return {'query': ledger['query'], 'pages': seen, 'receipt_ids': ledger['pages'],
            'terminal_state': ledger['terminal_state'],
            'verified_complete': valid and expected is not None and offset == expected and ledger['terminal_state'] == 'complete',
            'retrieved': offset, 'reported_total': expected, 'missing': None if expected is None else max(0, expected - offset)}, records


def numeric_activity(row):
    raw = {key: row.get(key) for key in ('value', 'units', 'relation', 'type', 'upper_value', 'text_value')}
    std = {key: row.get('standard_' + key) for key in raw}
    result = {'printed': raw, 'standardized': std}
    if row.get('data_validity_comment') or row.get('data_validity_description'):
        return {**result, 'status': 'validity_flag'}
    a, b = numbers(raw['value']), numbers(std['value'])
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
        return {**result, 'status': 'nonquantitative_or_missing_original_value'}
    if raw['relation'] not in RELATIONS or raw['relation'] != std['relation']:
        return {**result, 'status': 'original_standard_relation_unresolved'}
    if raw['upper_value'] is not None or std['upper_value'] is not None:
        return {**result, 'status': 'range_or_upper_value_requires_review'}
    if not (raw['type'] and std['type'] and raw['units'] and std['units']):
        return {**result, 'status': 'original_standard_metric_or_unit_unresolved'}
    if std['type'].casefold() in POTENCY_TYPES:
        x, y = molar_dose([a, raw['units']], {}), molar_dose([b, std['units']], {})
        compatible = (raw['type'].casefold() == std['type'].casefold() and x and y and x['uM'] > 0
                      and math.isclose(x['uM'], y['uM'], rel_tol=0.001))
    else:
        aliases = {'inh': 'inhibition', 'act': 'activity'}
        original = aliases.get(raw['type'].casefold(), raw['type'].casefold())
        compatible = (original == std['type'].casefold() and raw['units'] == std['units']
                      and math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12))
    return {**result, 'status': 'matched' if compatible else 'original_standard_conversion_unresolved'}


DIRECT_ENZYME_ASSAYS = (
    ('ALARMIN', 'MIF tautomerase activity', 'CHEMBL2085',
     re.compile(r'^Inhibition of (?:recombinant human|human cloned) MIF tautomerase activity\b', re.I),
     re.compile(r'\b(?:conversion of L-dopachrome\b|borate-enol complex formation\b)', re.I)),
    ('PGE2_COX2', 'COX-2 catalytic activity', 'CHEMBL230',
     re.compile(r'^Inhibition of human recombinant COX-2\b', re.I),
     re.compile(r'\b(?:prostaglandin production|PGF2 alpha formation) using arachidonic acid as substrate\b', re.I)),
)


def target_endpoint(activity, reading):
    description = activity.get('assay_description') or ''
    target = activity.get('target_pref_name') or ''
    assay_format = activity.get('bao_label')
    specific = assay_format in {'single protein format', 'protein complex format'}
    endpoint = assay_endpoint(description, reading, target=target, molecular_target=specific)
    if assay_format not in {'single protein format', 'assay format'}:
        return endpoint
    for axis, name, target_id, role, product in DIRECT_ENZYME_ASSAYS:
        if activity['target_chembl_id'] != target_id or not role.search(description):
            continue
        if result := product.search(description):
            analyte = 'MIF' if axis == 'ALARMIN' else 'COX-2'
            measured = {'name': name, 'analyte': analyte, 'method': 'enzyme activity', 'definition': description}
            return {**endpoint_info(measured, reading), 'axis': axis, 'deposit_target': target,
                    'endpoint_phrase': description, 'measured_endpoint_status': 'explicit_enzyme_product_readout',
                    'measured_product_or_conversion': result[0]}
        if not specific and endpoint.get('axis') == axis:
            # A generic assay category and inhibition wording do not establish a direct catalytic readout.
            return {**endpoint_info({'name': None, 'definition': description}, reading),
                    'axis': None, 'deposit_target': target, 'endpoint_phrase': description,
                    'measured_endpoint_status': 'unresolved_measured_endpoint'}
    return endpoint


def chembl_candidates(raw, receipts, neighbors, frozen_candidates):
    coverage, candidates, ledger = {}, [], []
    old = defaultdict(list)
    for r in frozen_candidates:
        old[r['observed_id']].append(r['id'])
    seen = set()
    measurements = defaultdict(list)
    for page_path in sorted(raw.glob('chembl-target-activity-*.pages.json')):
        target = page_path.name.split('-')[-1].split('.')[0]
        summary, rows = receipt_pages(raw, page_path, receipts, 'activities')
        outcomes = Counter()
        for page, index, r in rows:
            identifier = str(r['activity_id'])
            source = {'assay_id': r['assay_chembl_id'], 'record_id': r['activity_id'],
                      'verified': True, 'locator': {'asset': page['asset'], 'activities_index': index},
                      'evidence': asset_record(page)}
            alias = r.get('molecule_chembl_id')
            parent = r.get('parent_molecule_chembl_id')
            member = neighbors.get(alias)
            join = 'direct_chembl_id'
            if member is None and parent in neighbors:
                resolved = structure(r.get('canonical_smiles'))
                if resolved.get('inchikey') == neighbors[parent].get('inchikey'):
                    member = {**neighbors[parent], **resolved}
                    join = 'confirmed_parent_alias'
            status = 'near_quantitative'
            numeric = None
            if identifier in seen:
                status = 'duplicate_activity_id'
            elif r['target_chembl_id'] != target or r['assay_type'] not in {'B', 'F'}:
                status = 'unexpected_server_target_or_assay_type'
            elif not member or member['status'] != 'resolved' or not member['near_seeds']:
                status = 'outside_resolved_frozen_neighborhood'
            elif (numeric := numeric_activity(r))['status'] != 'matched':
                status = numeric['status']
            seen.add(identifier)
            item = {'source': source, 'activity_id': identifier, 'molecule_chembl_id': alias,
                    'parent_molecule_chembl_id': parent, 'target_id': target, 'assay_type': r['assay_type'],
                    'status': status, 'deposit_potential_duplicate': r.get('potential_duplicate'),
                    'frozen_candidate_ids': old.get(identifier, []), 'original_and_standard': numeric}
            ledger.append(item)
            outcomes[status] += 1
            if status != 'near_quantitative':
                continue
            a = numeric['standardized']
            read = measurement({'value': numbers(a['value']), 'unit': a['units'], 'relation': a['relation'],
                                'metric': a['type'], 'scale': a['type'], 'basis': 'assay_numeric',
                                'location': source['locator']})
            desc = r.get('assay_description') or ''
            endpoint = target_endpoint(r, read)
            cell_free = (endpoint['measured_endpoint_status'] == 'explicit_enzyme_product_readout'
                         or r.get('bao_label') in {'single protein format', 'protein complex format'})
            outcome = str(r.get('activity_comment') or '').casefold()
            condition = {'study': r.get('document_chembl_id'), 'experiment': r['assay_chembl_id'],
                         'species': r.get('target_organism'), 'model': None,
                         'stimulus': None, 'time': None, 'endpoint': endpoint['name']}
            reduced = {k: v for k, v in member.items() if k != 'frozen_sources'}
            reduced.update(id=alias, name=r.get('molecule_pref_name'), dose=tested_at(desc),
                           identity_status='verified', evidence=member['frozen_sources'][0])
            # Preserve a standard-to-original crosswalk as well as the source deposit.
            original = {'activity': r, 'original_and_standard': numeric, 'structure_join': join}
            node = dict(id=tagged('D1', 'chembl-target', identifier), layer='D1', origin='ChEMBL',
                        observed_id=identifier, source_keys=[f'chembl:activity:{identifier}'], source=source,
                        original_measurement_key=f'chembl:activity:{identifier}',
                        condition=condition, endpoint=endpoint, reading=read, members=[reduced],
                        neighbors=member['near_seeds'], target_id=target, original_deposit=original,
                        activity_outcome=outcome or 'unknown', frozen_candidate_ids=old.get(identifier, []),
                        normalization=chembl_evidence(desc, None, asset_record(page)),
                        quality={'mode': 'cell_free' if cell_free else None, 'method_evidence': asset_record(page)},
                        scope_status='unresolved_measured_endpoint' if not endpoint['axis'] else 'eligible')
            printed = numeric['printed']
            if r.get('record_id') and r.get('assay_chembl_id') and r.get('document_chembl_id'):
                key = (r['record_id'], r['assay_chembl_id'], r['document_chembl_id'], alias,
                       printed['type'], printed['value'], printed['units'], printed['relation'])
                measurements[key].append((node, item))
            if r.get('potential_duplicate') == 1:
                status = {'status': 'deposit_flag_requires_duplicate_review'}
                node['possible_measurement_alias'] = item['possible_measurement_alias'] = status
            if not old.get(identifier):
                candidates.append(node)
            else:
                item['reuse_frozen'] = True
                item['canonical_candidate'] = node
        coverage[target] = {**summary, 'counts': dict(outcomes),
                            'frozen_mirror_count': sum(bool(old.get(str(r['activity_id']))) for _, _, r in rows)}
    for key, group in measurements.items():
        if len(group) > 1:
            status = {'status': 'same_deposit_record_assay_and_printed_value_requires_review',
                      'group_key': tagged('chembl-possible-alias', *key),
                      'activity_ids': sorted(node['observed_id'] for node, _ in group)}
            for node, item in group:
                node['possible_measurement_alias'] = item['possible_measurement_alias'] = status
    return coverage, candidates, ledger


def patch(candidate, changes, source, reason):
    return {'candidate_id': candidate['id'], 'frozen_observed_id': candidate['observed_id'],
            'source_keys': candidate.get('source_keys', []), 'reason': reason, 'source': source,
            'before': {key: candidate.get(key) for key in changes}, 'after': changes}


def pubchem_overlay(frozen_raw, local_rows, published, frozen_receipts):
    ledger, patches, summaries = [], [], {}
    by_aid = defaultdict(list)
    for candidate in [*(r for r in local_rows if r.get('source', {}).get('aid') == 651757), *published]:
        aid = candidate['source'].get('aid')
        if aid and int(aid) in AIDS:
            by_aid[int(aid)].append(candidate)
    for aid in AIDS:
        canonical_by_sid = {str(r['source']['sid']): r['id'] for r in by_aid[aid]
                            if r['source'].get('locator', {}).get('column') == 'Standard Value'}
        source = frozen_receipts[f'pc-csv-{aid}']
        csv_path = frozen_raw / source['asset']
        assay_path = frozen_raw / frozen_receipts[f'pc-aid-{aid}']['asset']
        assay = load(assay_path)['PC_AssayContainer'][0]['assay']['descr']
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream)
            headers = next(reader)
            raw_rows = {i: row for i, row in enumerate(reader, 2)}
        rows = [{**dict(zip(headers, row)), '_record': i} for i, row in raw_rows.items()]
        deposit = Counter(r['PUBCHEM_ACTIVITY_OUTCOME'] or 'metadata' for r in rows)
        protocol = ' '.join(assay.get('protocol', []))
        methods = [r for r in assay.get('results', []) if r.get('name') in
                   {'IC50', 'Inhibition at 30 uM', 'PubChem Standard Value', 'Standard Value'}]
        for candidate in by_aid[aid]:
            source_locator = candidate['source'].get('locator') or {}
            if not (source_locator.get('row') and source_locator.get('column')):
                continue
            row_number = source_locator['row']
            row = raw_rows[row_number]
            ci = source_locator['column']
            column = headers[ci - 1] if isinstance(ci, int) else ci
            raw = row[headers.index(column)]
            record = dict(zip(headers, row))
            match = (str(record['PUBCHEM_SID']) == str(candidate['source']['sid'])
                     and numbers(raw) == candidate['reading'].get('value'))
            outcome = record['PUBCHEM_ACTIVITY_OUTCOME'].casefold()
            data = {'aid': aid, 'sid': candidate['source']['sid'], 'candidate_id': candidate['id'],
                    'row': row_number, 'column': column, 'printed_value': raw,
                    'outcome': outcome, 'raw_value_match': match,
                    'observed_id': candidate['observed_id']}
            if aid == 651757:
                data['status'] = 'original_activation_endpoint_no_inhibitor_censor'
            elif aid == 586:
                qualifier = record['Activity Qualifier']
                excluded = record['Excluded Points']
                data.update(qualifier=qualifier, data_points=record['Number of Datapoints'],
                            excluded_points=excluded, response_at_30uM=record['Inhibition at 30 uM'],
                            status='published_curve_fit' if column == 'IC50' else 'published_fixed_point')
                if column == 'IC50' and qualifier == '>' and numbers(raw) != 30:
                    data['cmax_interpretation'] = 'reported_fit_bound_is_not_the_tested_30uM_limit'
                if column == 'IC50' and match and all(text in protocol for text in
                    ('four parameter equation', 'median_positive_control', 'median_negative_control')):
                    label_conflict = (outcome == 'inactive' and qualifier == '='
                                      and numbers(raw) is not None and float(raw) <= 10)
                    if label_conflict:
                        data['status'] = 'inactive_label_conflicts_with_displayed_fit_no_censor'
                    elif float(excluded or 0) == 0 and qualifier in RELATIONS:
                        ref = {**candidate['normalization'], 'method': 'assay_potency',
                               'same_batch': True, 'assay_controls_verified': True,
                               'evidence': evidence(assay_path, 'assay.descr.protocol, curve and plate anchors')}
                        patches.append(patch(candidate, {'normalization': ref}, ref['evidence'],
                                             'AID 586 fitted IC50 uses documented plate inhibitor/DMSO anchors'))
            else:
                x = molar_dose([numbers(record['PubChem Standard Value']), 'µM'], {})
                y = molar_dose([numbers(record['Standard Value']), record['Standard Units']], {})
                same = bool(x and y and math.isclose(x['uM'], y['uM'], rel_tol=1e-6))
                data.update(qualifier=record['Standard Relation'], same_sid_standard_value_alias=same,
                            status='alternate_unit_same_measurement_controls_unverified' if same else
                            'assay_controls_unverified')
                if same and str(candidate['source']['sid']) in canonical_by_sid:
                    key = f"AID:{aid}:SID:{candidate['source']['sid']}:{record['Standard Type']}"
                    canonical = canonical_by_sid[str(candidate['source']['sid'])]
                    changes = {'original_measurement_key': key}
                    if candidate['id'] != canonical:
                        changes['source_alias_of'] = canonical
                    patches.append(patch(candidate, changes, evidence(csv_path, data['column']),
                                         'original PubChem dual-unit columns describe the same measurement'))
            ledger.append(data)
        summaries[str(aid)] = {'source': evidence(csv_path), 'definition': evidence(assay_path),
            'deposit_counts': dict(deposit), 'original_method_records': methods,
            'primary_control_status': {651757: 'activator HTRF protocol, retains deposit defined ratio',
                586: 'stimulated DMSO and inhibitor per-plate anchors; inactivity thresholds are not all Cmax',
                773885: 'reporter metadata and dual units only; plate normalization details unavailable'}[aid]}
    return ledger, patches, summaries


def s04_tables(path):
    with ZipFile(path) as blob:
        root = ET.fromstring(blob.read('word/document.xml'))
    return [[[(' '.join(n.text for n in cell.iter(WORD + 't') if n.text))
              for cell in row.findall(WORD + 'tc')] for row in tab.findall(WORD + 'tr')]
            for tab in root.iter(WORD + 'tbl')]


def label_s04(loc, reading, tables):
    match = re.search(r'Table S([123]), row (\d+).*?column (\d+)', loc or '')
    if not match:
        return None
    ti, ri, ci = (int(v) - 1 for v in match.groups())
    raw = tables[ti][ri][ci]
    vals = re.findall(r'\d+(?:\.\d+)?', raw)
    sign = -1 if '↓' in raw else 1
    compatible = bool(len(vals) == 2 and sign * float(vals[0]) == reading.get('value')
                      and float(vals[1]) == reading.get('variability'))
    return {'locator': loc, 'table': ti + 1, 'row': ri + 1, 'column': ci + 1, 'cell': raw,
            'treatment': tables[ti][ri][0], 'dose_header': tables[ti][1][ci],
            'assay_header': tables[ti][0][1], 'matches': compatible}


def s04_members(xml_path):
    root = ET.parse(xml_path)
    tab = next(n for n in root.findall('.//table-wrap') if n.findtext('label') == 'Table 1')
    label, *rows = [[''.join(cell.itertext()).strip() for cell in row] for row in tab.findall('.//tr')][1:]
    return {row[0]: [material for material, mark in zip(label[1:], row[1:]) if mark == '+'] for row in rows}


def pbmc_pixel(image, reading):
    detail = reading.get('detail')
    if not isinstance(detail, dict) or detail.get('method_status') != 'estimated':
        return None
    x, y, old_x = (detail[k] for k in ('x', 'y', 'palette_x'))
    if not (44 <= x <= 594 and 606 <= y <= 1436 and 123 <= old_x <= 223):
        return None
    # Glyphs in the center encode CDI independently of the background scale.
    # Sample four offsets within the cell and check agreement with the archived estimate.
    positions = ((x - 5, y - 4), (x + 4, y - 4), (x - 5, y + 4), (x + 4, y + 4))
    palette = [(px, image.getpixel((px, 1508))) for px in range(122, 226)]
    points = []
    for px, py in positions:
        rgb = image.getpixel((px, py))
        dist = lambda a: sum((left - right) ** 2 for left, right in zip(rgb, a))
        nearest, color = min(palette, key=lambda entry: (dist(entry[1]), abs(old_x - entry[0])))
        points.append({'pixel': [px, py], 'rgb': rgb, 'nearest_palette_x': nearest, 'error': dist(color)})
    agree = sum(abs(point['nearest_palette_x'] - old_x) <= 5 and point['error'] <= 500 for point in points)
    # Five palette pixels correspond to about 0.29 log2 units on this raster.
    return {'sampling': points, 'prior_palette_x': old_x, 'palette_y': 1508,
            'archived_log2fc_estimate': reading.get('value'), 'matches': agree >= 2,
            'supporting_pixels': agree, 'palette_log2fc_tolerance': 0.29}


def s04_figure_review(raw, reading, loc):
    figure = raw / 'priority-S04-MNFR-59-1143-g002.jpg.asset'
    panel = re.search(r'Figure 2([HIKLN])', loc or '')
    if not (figure.is_file() and panel):
        return None
    letter = panel[1]
    x, top, baseline, vc_x = {'H': (766, 211, 273, 649), 'I': (173, 353, 420, 53),
                              'K': (566, 373, 420, 450), 'L': (766, 346, 420, 646),
                              'N': (370, 497, 567, 250)}[letter]
    with Image.open(figure) as image:
        if image.size != (780, 595):
            raise ValueError('S04 Figure 2 size changed')
        gray = image.convert('L')
        # A cap may be wide and the center stem may be tall; only the filled bar has both.
        def dark_columns(y):
            return sum(gray.getpixel((column, y)) < 110 for column in range(vc_x - 4, vc_x + 5))

        vc_top = next(y for y in range(baseline - 101, baseline - 4)
                      if all(dark_columns(y + offset) >= 7 for offset in range(4)))
        fill_widths = [dark_columns(vc_top + offset) for offset in range(4)]
    estimate = (baseline - top) * 50 / 33
    vc = (baseline - vc_top) * 50 / 33
    reference = {'id': f'S04.tnfa.figure2{letter}.stimulated_vehicle',
                 'source': evidence(figure, f'Figure 2{letter}, leftmost black VC bar'),
                 'bar_top_xy': [vc_x, vc_top], 'zero_y': baseline, 'estimate': round(vc, 2),
                 'filled_bar_sample': {'x_range_inclusive': [vc_x - 4, vc_x + 4], 'dark_below': 110,
                                       'minimum_dark_columns': 7, 'row_dark_columns': fill_widths},
                 'units_per_33_pixels': 50, 'unit': reading['unit'], 'status': 'figure_estimate',
                 'treatment': '0.1% DMSO vehicle control, THP-1, LPS 100 pg/mL, 3 h'}
    return {'source': evidence(figure, loc), 'panel': letter, 'bar_top_xy': [x, top], 'zero_y': baseline,
            'units_per_33_pixels': 50, 'estimate': round(estimate, 2), 'original_estimate': reading['value'],
            'within_five_axis_units': abs(estimate - reading['value']) <= 5, 'panel_reference': reference,
            'reference_note': 'The axis is LPS-normalized pg/mL and the comparison uses the plotted VC in this panel.'}


def s04_figure_patch(candidate, s04_xml, plotted):
    original = candidate['reading']
    proof = plotted['source']
    reference = plotted['panel_reference']
    citation = evidence(s04_xml, 'Methods, ELISA and statistical analysis; Figure 2 caption')
    original_scale = {'reference_arm_id': original.get('comparator_arm_id'),
                      'unit': original['unit'], 'source': citation,
                      'description': 'Upstream LPS normalization, independent of plotted VC comparison.',
                      'control_numeric_value': None}
    comparison = {'kind': 'panel_vehicle_comparison', 'reference_arm_id': reference['id'],
                  'reference_value': reference['estimate'], 'unit': original['unit'],
                  'location': proof['locator'],
                  'definition': 'Ratio to the corresponding same-panel stimulated DMSO vehicle bar on the published LPS-normalized axis.'}
    changes = {'source': {**candidate['source'], 'verified': True, 'verified_asset': proof,
                          'estimation_rule': 'Panel-specific vertical calibration from baseline at 33 px per 50 axis units.'},
               'reading': {**original, 'comparator_arm_id': reference['id'], 'scale_evidence': comparison,
                           'upstream_lps_normalization': original_scale},
               'normalization': {'method': 'unsubtracted_basal', 'same_batch': True,
                                  'reference_arm_id': reference['id'], 'stimulus_vehicle': reference['estimate'],
                                  'stimulus_verified': True, 'vehicle_verified': True,
                                  'evidence': {'figure': proof, 'methods_caption': citation, 'panel_reference': reference,
                                               'upstream_lps_normalization': original_scale,
                                               'missing': ['unstimulated blank', 'raw LPS normalization denominator',
                                                           'cross-panel batch equivalence']}}}
    return patch(candidate, changes, proof, 'replayed S04 Figure 2 treatment and same-panel stimulated DMSO comparator')


def s04_dose_proof(value, mixtures, members, refs, links):
    if not value:
        return None
    label = re.fullmatch(r'Comb(?:o|ination) (\d+)', value['treatment'], re.I)
    original_members = mixtures.get(label[1]) if label else [value['treatment']]
    if not original_members:
        return None
    aliases = {'4hba': '4HBA', 'pca': 'PCA', 'van': 'VA', 'c3g': 'C3G', 'p3g': 'P3G'}
    def spelling(name):
        text = str(name).casefold()
        parenthetical = re.search(r'\((?:ba-[a-z]+)\)$', text)
        if parenthetical:
            text = parenthetical[0]
        return re.sub(r'[^a-z0-9]', '', text)

    members_match = ({spelling(n) for n in original_members} ==
                     {spelling(aliases.get(m['id'], m.get('name'))) for m in members}
                     if label else len(members) == 1)
    total = float(re.search(r'[0-9.]+', value['dose_header'])[0])
    treatment_dose = total / len(original_members)
    doses_match = all((d := molar_dose(m.get('dose'), m)) and math.isclose(
                      d['uM'], treatment_dose, rel_tol=1e-8) for m in members)
    independent_single_points = []
    for ref, link in zip(refs, links):
        if ref:
            independent_single_points.append({'member': link['member'], 'frozen_dose': link['dose'],
                                              'printed_dose': ref['dose_header'], 'matched_value': ref['matches'],
                                              'original_measurement_id': link.get('original_id')})
    return {'original_members': original_members, 'member_names_match': members_match,
            'reported_total_uM': total, 'each_member_uM': treatment_dose,
            'frozen_member_doses_match': doses_match, 'single_table_points': independent_single_points}


def literature_overlays(local_rows, old_raw, new_raw):
    table_path, s04_xml = old_raw / 'known-S04-attachment.asset', old_raw / 'known-S04.xml'
    tables = s04_tables(table_path)
    mixtures = s04_members(s04_xml)
    s04_source = ET.parse(s04_xml)
    methods = ' '.join(' '.join(s04_source.find('./body').itertext()).split())
    required = ('where each component provided an equal molar concentration',
                'stimulated with LPS (100 pg/mL) for 3 h',
                'Treatments were compared to 0.1% DMSO vehicle control (VC).')
    figure_caption = next(n.find('caption') for n in s04_source.findall('.//fig') if n.findtext('label') == 'Figure 2')
    if not (all(phrase in methods for phrase in required)
            and 'Data were normalized to an LPS control and then compared to VC' in ''.join(figure_caption.itertext())):
        raise ValueError('S04 mixture or Figure 2 reference protocol changed')
    pbmc_img = old_raw / 'attachment-PBMC-0.asset'
    pbmc_xml = old_raw / 'fallback-PBMC-s3.xml'
    pbmc_article = ET.parse(pbmc_xml)
    original_caption = ' '.join(next(n for n in pbmc_article.findall('.//fig') if n.get('id') == 'F2')
                                .find('caption').itertext())
    if 'PBMC donors' not in original_caption or 'R848' not in original_caption or 'LPS' not in original_caption:
        raise ValueError('PBMC Figure 2 caption has unexpected content')
    reviews, patches = [], []
    with Image.open(pbmc_img) as source_image:
        image = source_image.convert('RGB')
    if image.size != (627, 1593):
        raise ValueError('PBMC Figure 2 raster dimensions changed')
    for candidate in local_rows:
        doi = candidate.get('source', {}).get('doi')
        if doi not in {S04, PBMC}:
            continue
        reading, source = candidate['reading'], candidate['source']
        loc = source.get('locator')
        record = {'doi': doi, 'candidate_id': candidate['id'], 'observed_id': candidate['observed_id'],
                  'locator': loc, 'layer': candidate['layer'],
                  'members': [{'id': m['id'], 'name': m.get('name'), 'dose': m.get('dose')}
                              for m in candidate['members']]}
        if doi == S04:
            value = label_s04(loc, reading, tables)
            links = candidate.get('single_links', [])
            refs = [label_s04(r['source'].get('locator'), r['reading'], tables) for r in links]
            doses = s04_dose_proof(value, mixtures, candidate['members'], refs, links)
            plotted = s04_figure_review(new_raw, reading, loc) if reading.get('basis') == 'figure_estimate' else None
            record.update(primary=evidence(table_path) if value else evidence(s04_xml), cell=value,
                          primary_fig2=plotted, dose_proof=doses, original_same_endpoint_single_rows=refs,
                          disposition='original_table_value_verified' if value and value['matches'] else
                          'figure_estimate_verified_with_panel_vehicle_reference'
                          if plotted and plotted['within_five_axis_units'] else 'raw_value_unavailable')
            if value and value['matches']:
                proof = evidence(table_path, loc)
                changes = {'source': {**source, 'verified': True, 'calibrated_asset': proof},
                           'single_links': [{**r, 'source': {**r['source'], 'calibrated_asset':
                                evidence(table_path, r['source']['locator'])}} if match and match['matches'] else r
                               for r, match in zip(candidate.get('single_links', []), refs)]}
                patches.append(patch(candidate, changes, proof, 'verified original S04 table value and SD'))
            elif plotted and plotted['within_five_axis_units']:
                patches.append(s04_figure_patch(candidate, s04_xml, plotted))
        else:
            check = pbmc_pixel(image, reading)
            record.update(primary=evidence(pbmc_img, loc), caption=evidence(pbmc_xml, 'Figure 2C/D; Methods'),
                          pixel=check, disposition='verified_figure_estimate_with_tolerance' if check and check['matches']
                          else 'palette_limit_or_not_independently_reproduced')
            if check and check['matches']:
                proof = evidence(pbmc_img, loc)
                method = 'Four off-center RGB samples, nearest at y=1508; two must agree with the archived estimate within five pixels.'
                changes = {'source': {**source, 'verified': True, 'verified_asset': proof, 'estimation_rule': method},
                           'normalization': {**candidate['normalization'], 'same_batch': True}}
                single_links = []
                for ref in candidate.get('single_links', []):
                    result = pbmc_pixel(image, ref['reading'])
                    if result and result['matches']:
                        where = ref['source']['locator']
                        ref = {**ref, 'source': {**ref['source'], 'verified': True,
                               'verified_asset': evidence(pbmc_img, where), 'estimation_rule': method},
                               'normalization': {**candidate['normalization'], 'same_batch': True}}
                    single_links.append(ref)
                if 'single_links' in candidate:
                    changes['single_links'] = single_links
                patches.append(patch(candidate, changes, proof, 'replayed non-saturated PBMC Figure 2 estimate and same-panel stimulus reference'))
        reviews.append(record)
    return reviews, patches


def details_by_id(raw, receipts):
    entries = defaultdict(dict)
    cov = {}
    for path in sorted(raw.glob('chembl-target-detail-*.pages.json')):
        kind = path.name.split('-')[3]
        coverage, matches = receipt_pages(raw, path, receipts, kind + 's')
        cov[path.name] = coverage
        for receipt, index, row in matches:
            entries[kind][row[kind + '_chembl_id']] = {
                'row': row, 'evidence': {**asset_record(receipt), 'index': index}}
    return entries, cov


def attach_details(candidate, details):
    original = candidate['original_deposit']['activity']
    assay = details['assay'].get(original['assay_chembl_id'], {})
    doc = details['document'].get(original['document_chembl_id'], {})
    evidence_by_kind = {k: v['evidence'] for k, v in (('assay', assay), ('document', doc)) if v}
    description = original.get('assay_description') or assay.get('row', {}).get('description') or ''
    candidate['original_deposit']['metadata'] = evidence_by_kind
    candidate['original_activity'] = original
    candidate['source']['doi'] = doc.get('row', {}).get('doi')
    candidate['condition']['study'] = candidate['source']['doi'] or candidate['condition']['study']
    a = assay.get('row', {})
    if a.get('assay_cell_type') or a.get('cell_chembl_id'):
        candidate['quality']['mode'] = 'cellular'
        candidate['condition']['model'] = a.get('assay_cell_type') or a['cell_chembl_id']
    if evidence_by_kind:
        candidate['normalization'] = chembl_evidence(description, evidence_by_kind.get('assay'),
                                                     candidate['source']['evidence'])
    return candidate


MANUAL_ORIGINS = {
    PBMC: ('replayed_frozen_figure', 'Figure 2C/D; single-drug bands and treated/untreated stimulus reference in caption', ()),
    S04: ('replayed_frozen_tables', 'Methods §2.2; Table 1; Figure 2; Tables S1, S2 and companion mRNA table',
          ('priority-S04-MNFR-59-1143-g002.jpg',)),
    '10.1016/j.jep.2011.08.031': ('primary_endpoints_unavailable',
        'RAW264.7; publisher response lacks figure/matched dose data. Abstract readout claims remain bibliographic.',
        ('origin-ferulate-raw',)),
    '10.3892/etm.2017.4679': ('outside_cellular_endpoint_scope',
        'Animal mass-dose combination and exudation/AQP1, separate from cited RAW264.7 assays.',
        ('origin-ferulate-aqp', 'origin-ferulate-aqp-s3')),
    '10.3892/etm.2014.1604': ('outside_molar_cell_assay_scope',
        'Frozen Figure 6 and Methods document systemic CLP mouse doses, not matched molar cell conditions.', ()),
    '10.1007/s00011-010-0182-8': ('primary_endpoints_unavailable',
        'Likely relevant dose matrix. Publisher HTML access and PDF redirect/403 copies did not provide verified figure/table data.',
        ('origin-flavonoid-matrix', 'origin-flavonoid-matrix-pdf', 'origin-flavonoid-matrix-author-copy')),
    '26546527': ('primary_endpoints_unavailable',
        'Pg-fimbriae RAW264.7 catechin/epicatechin experiment. Publisher HTML and PDF were denied.',
        ('origin-quercetin-catechins', 'origin-quercetin-catechins-pdf')),
    '10.1177/00220345241299789': ('figure_measured_single_arms_timing_pending',
        'Figure 4A/D shows both single arms and combined DQ in the challenged condition. Exact plotted collection window is unresolved; the measured arms remain pending.',
        ('origin-quercetin-dasatinib-s3', 'figure-dasatinib-il8')),
    '10.1080/19768354.2025.2477050': ('outside_measured_p9_endpoint_scope',
        'Figures 2–5 show ALP, RUNX2, COL-1, stemness, and YAP/TAZ rather than a measured P9 inflammatory axis.',
        ('origin-quercetin-dasatinib-osteogenic-s3',)),
    '10.1039/d3md00611e': ('requires_original_panel_confirmation',
        'Wound formulation title and abstract. No verified matched molar P9 arms available from retained requests.',
        ('origin-quercetin-luteolin-hydrogel', 'origin-quercetin-luteolin-hydrogel-s3')),
    '10.1002/prp2.70229': ('outside_molar_cell_assay_scope',
        'Figure 5 TNF, IL1B and IL6 in rat lung tissue; Figure 6 mRNA. The protocol is bleomycin in vivo.',
        ('origin-quercetin-pirfenidone-s3',)),
    '10.3390/ijms25137163': ('high_dose_same_study_panel',
        'Figures 1 and 2 give non-treated senescent human MRC-5 control, singles and metformin/rapamycin combinations; high polyphenol doses require matched viability.',
        ('origin-polyphenol-lung-senescent', 'figure-senescence-polyphenol-singles', 'figure-senescence-polyphenol-combos')),
    '10.4268/cjcmm20152032': ('primary_endpoints_unavailable',
        'Glycyrrhizin/ligustrazine/puerarin; abstract does not verify individual concentrations and arm-specific matching.',
        ('origin-glycyrrhizin-puerarin',)),
    '10.1007/s10266-020-00563-3': ('mixed_extract_partner_not_pure_d3',
        'Equisetum preparation is a plant extract. Separate glycyrrhizin arms can still be evaluated individually where their primary value is available.',
        ('origin-glycyrrhizin-equisetum',)),
    '10.12688/f1000research.133145.2': ('frozen_original_workbook',
        'Prior public candidates trace the original workbook. MTT for tested quercetin 12.5 µg/mL is 73.45%; combination exact-dose singles absent.', ()),
    '10.21873/invivo.11756': ('requires_original_panel_confirmation',
        'A quercetin–tetracycline related-source hit was pursued; separate P9 single-arm values need review.',
        ('origin-quercetin-tetracycline', 'origin-quercetin-tetracycline-s3')),
}


def literature_search_ledger(raw, frozen_processed, receipts):
    prior_reviews = defaultdict(list)
    for row in jsonl(frozen_processed / 'literature_review.jsonl'):
        prior_reviews[(row['doi'] or '').casefold()].append(row)
    coverage, results = {}, []
    keys = set()
    for path in sorted(raw.glob('epmc-*.pages.json')):
        label = path.name.removesuffix('.pages.json')
        cov, matches = receipt_pages(raw, path, receipts, 'resultList')
        coverage[label] = cov
        for receipt, index, row in matches:
            key = (row.get('doi') or row.get('pmid') or row.get('pmcid') or
                   f'{row.get("source")}:{row.get("id")}').casefold()
            pub_type = row.get('pubTypeList', {}).get('pubType', [])
            duplicate = key in keys
            keys.add(key)
            origin = MANUAL_ORIGINS.get(key)
            if origin:
                status, notes, requested = origin
            elif key in prior_reviews:
                status, notes, requested = 'reviewed_in_frozen_sources', None, ()
            elif any('review' in p.casefold() or 'patent' in p.casefold() for p in pub_type):
                status, notes, requested = 'bibliography_or_secondary_record', None, ()
            elif re.search(r'\b(?:extract|network pharmacology|molecular docking|meta-analysis)\b', row.get('title', ''), re.I):
                status, notes, requested = 'title_flags_for_scope_review', None, ()
            else:
                status, notes, requested = 'bibliography_screened_no_primary_value_extracted', None, ()
            results.append({'query': label, 'id': key, 'title': row.get('title'), 'doi': row.get('doi'),
                'pmcid': row.get('pmcid'), 'pmid': row.get('pmid'), 'duplicate_query_hit': duplicate,
                'source': {**asset_record(receipt), 'index': index}, 'disposition': status,
                'notes': notes, 'primary_requests': [{'id': name, 'status': receipts.get(name, {}).get('status'),
                    'asset': receipts.get(name, {}).get('asset')} for name in requested],
                'frozen_review': prior_reviews.get(key, [])})
    return coverage, results


def identity_materials(raw, receipts):
    rows = []
    for receipt in receipts.values():
        if not receipt['id'].startswith('pubchem-material-') or not receipt.get('asset'):
            continue
        path = raw / receipt['asset']
        mapped = {}
        for item in load(path)['PropertyTable']['Properties']:
            chemistry = structure(item.get('SMILES'))
            if chemistry and chemistry['raw_inchikey'] == item['InChIKey']:
                mapped[item['InChIKey']] = {
                    'id': f"pubchem:{item['CID']}", 'name': receipt['query'], 'pubchem_cid': item['CID'],
                    'isomeric_smiles': item['SMILES'], **chemistry, 'evidence': evidence(path, f"CID {item['CID']}")}
        if len(mapped) == 1:
            rows.extend(mapped.values())
    return rows


def digitized_dasatinib(raw, receipts, identities, registry):
    """Re-read the eight arm labels on the original Figure 4, including the singles."""
    figure = receipts.get('figure-dasatinib-il8', {})
    article = receipts.get('origin-quercetin-dasatinib-s3', {})
    if not (figure.get('asset') and article.get('asset')):
        return []
    registry_quercetin, = (r for r in registry if r['compound_id'] == 'CMP-QUE')
    imported = {r['name']: r for r in identities}
    quercetin = {**structure(registry_quercetin['isomeric_smiles']), 'name': 'Quercetin', 'id': 'CMP-QUE',
                 'natural': True, 'families': ['F2'], 'identity_status': 'verified', 'dose': [1, 'µM'],
                 'evidence': registry_quercetin}
    dasatinib = {**imported.get('Dasatinib', {}), 'id': 'dasatinib', 'name': 'Dasatinib',
                 'material_type': 'pure_compound', 'dose': [10, 'nM']}
    figure_path, article_path = raw / figure['asset'], raw / article['asset']
    with Image.open(figure_path) as image:
        if image.size != (668, 361):
            raise ValueError('Unexpected Figure 4 dimensions')
    rows = []
    experiment = '10.1177/00220345241299789'
    doc = ET.parse(article_path)
    if doc.findtext('./front/article-meta/article-id[@pub-id-type="doi"]') != experiment:
        raise ValueError('Incorrect primary article for Figure 4')
    for panel, baseline, tick, tick_value, tops, unit, endpoint in (
        ('A', 139, 32, 8, (62, 104, 103, 102), 'relative IL-8 mRNA expression', 'CXCL8 mRNA'),
        ('D', 323, 215, 800, (240, 242, 274, 278), 'pg/mL', 'CXCL8 secreted protein'),
    ):
        factor = tick_value / (baseline - tick)
        estimates = [round(factor * (baseline - y), 2 if panel == 'A' else 0) for y in tops]
        condition = {'study': experiment, 'experiment': f'{experiment}:figure4{panel}', 'model': 'human TIGKs',
                     'stimulus': 'heat-killed Fusobacterium nucleatum; sham arms also plotted',
                     'time': None, 'endpoint': endpoint,
                     'conflicting_source_conditions': True,
                     'timing_note': ('Caption does not identify the plotted collection time for the panel. '
                                     'ELISA Methods describe day 6 and day 8 and refer to DQ or vehicle only after day 6.')}
        control_key = f'{experiment}:figure4{panel}:challenge-vehicle'
        point = {'name': endpoint, 'axis': 'CHEMOKINE', 'canonical_endpoint': 'cxcl8',
                 'method': 'RT-qPCR' if panel == 'A' else 'ELISA'}
        if panel == 'A':
            point['internal_reference_status'] = 'not_verified_from_main_article_or_figure'
            point['internal_reference_locator'] = 'In Vitro Assays, RNA isolation and RT-qPCR; supplemental methods'
        method = f'Linear vertical calibration from y={baseline} (0) and y={tick} ({tick_value}); original 668×361 pixels.'
        norm = {'method': 'raw_with_controls', 'same_batch': False, 'stimulus_vehicle': estimates[0],
                'reference_arm_id': control_key,
                'evidence': evidence(figure_path, f'Figure 4{panel}, bars 5–8, relative positions 1–4 under challenge')}
        singles = []
        for index, (arm, members) in enumerate((('Q', [quercetin]), ('D', [dasatinib]), ('DQ', [quercetin, dasatinib])), 1):
            arm_key = f'{experiment}:figure4{panel}:{arm.lower()}:challenged'
            locator = f'Figure 4{panel}, challenged {arm}, bar {5 + index}'
            source = {'doi': experiment, 'locator': locator, 'verified': True,
                      'estimation_rule': method, 'evidence': [evidence(figure_path, locator),
                       evidence(article_path, 'In Vitro Assays; Figure 4 caption')]}
            read = measurement({'value': estimates[index], 'unit': unit, 'basis': 'figure_estimate',
                                'scale': 'group bar mean estimate', 'estimation_rule': method, 'location': locator,
                                'comparator_arm_id': control_key, 'plotted_pixels': [tops[index], baseline, tick]})
            row = {'id': tagged('D3' if index == 3 else 'D2', arm_key), 'observed_id': arm_key,
                   'source_keys': [arm_key], 'layer': 'D3' if index == 3 else 'D2', 'origin': 'primary figure',
                   'source': source, 'condition': condition, 'reading': read, 'members': members,
                   'normalization': norm, 'endpoint': point,
                   'quality': {'mode': 'cellular', 'method_evidence': evidence(article_path, 'In Vitro Assays')},
                   'scope_status': 'original_values_replayed_panel_dose_and_sampling_time_pending'}
            if index == 3:
                row['single_links'] = singles
                row['binary_pair'] = True
            else:
                singles.append({'id': row['id'], 'original_id': arm_key, 'role': 'single',
                                'member': members[0]['id'], 'member_ids': [members[0]['id']], 'dose': members[0]['dose'],
                                'source': source, 'condition': condition, 'reading': read, 'normalization': norm})
            rows.append(row)
    return rows


def attachment_coverage(raw, receipts):
    items = []
    for name, receipt in sorted(receipts.items()):
        if not name.startswith('priority-'):
            continue
        item = {'request': name, 'status': receipt['status'], 'asset': receipt.get('asset')}
        if not receipt.get('asset'):
            item['purpose'] = 'request did not provide a usable attachment'
        elif name.startswith('priority-PBMC'):
            with ZipFile(raw / receipt['asset']) as archive:
                if receipt['query'].endswith('XLSX'):
                    workbook = ET.fromstring(archive.read('xl/workbook.xml'))
                    item['sheets'] = [n.get('name') for n in workbook.iter() if n.tag.endswith('}sheet')]
                else:
                    document = ET.fromstring(archive.read('word/document.xml'))
                    item['first_table_header'] = [' '.join(n.itertext()).strip()
                        for n in next(document.iter(WORD + 'tr')).findall(WORD + 'tc')]
            item['purpose'] = {
                'Table1.XLSX': 'differential expression atlas, sheets notes and all.nodes',
                'Table2.XLSX': 'correlation atlas, sheets notes and all.correlation',
                'Table3.DOCX': 'TF-to-drug name catalog; no individual treatment readouts',
            }[receipt['query']]
            item['contains_PBMC_figure2_numeric_groups'] = False
        else:
            item['purpose'] = 'S04 publisher figure, basis distinct from supplementary signed percent'
        items.append(item)
    return items


def make_intake(root, run_id, *, out_root=None):
    raw = root / 'data/raw' / AREA / run_id
    processed = (out_root / 'processed' if out_root else root / 'data/processed' / AREA / run_id)
    output = (out_root / 'sources' if out_root else root / 'runs' / run_id / 'audit/sources')
    for path in (processed, output):
        path.mkdir(parents=True, exist_ok=True)
    local = root / 'runs' / FROZEN / 'audit/local'
    prior_raw = raw.parent / FROZEN
    prior_processed = root / 'data/processed' / AREA / FROZEN
    prior_public = local.parent
    registry_path = root.parents[1] / 'results/牙龈病网络药理学/compound_registry.tsv'
    archive_path = root / 'results/单药化学指纹归档/fingerprints.jsonl'
    frozen_local = load(local / 'input_manifest.json')
    for name in ('candidate', 'seeds', 'molecules', 'coverage', 'd4_conditions'):
        expected = frozen_local['outputs'][name]
        if sha(local / expected['path']) != expected['sha256']:
            raise ValueError(f'Frozen local input changed: {name}')
    frozen_public = load(prior_public / 'manifest.json')
    for group in ('processed', 'public_raw'):
        for entry in frozen_public['records'][group]:
            if sha(Path(entry['path'])) != entry['sha256']:
                raise ValueError(f"Frozen public input changed: {entry['path']}")
    frozen_receipts = {r['id']: r for r in source_records(prior_raw)}
    receipts = {r['id']: r for r in source_records(raw)}
    registry = list(table(registry_path))
    local_rows = list(jsonl(local / 'candidates.jsonl'))
    pubchem_frozen = list(jsonl(prior_processed / 'pubchem_candidates.jsonl'))
    frozen_chembl = list(jsonl(prior_processed / 'chembl_candidates.jsonl'))
    seed_rows, structures, _ = seed_structure_join(local, prior_raw, prior_processed, frozen_receipts.values())
    chembl_coverage, chembl_new, chembl_ledger = chembl_candidates(raw, receipts, structures, frozen_chembl)
    detail, detail_coverage = details_by_id(raw, receipts)
    chembl_new = [attach_details(r, detail) for r in chembl_new]
    frozen_by_id = {r['id']: r for r in frozen_chembl}
    chembl_patches = []
    for item in chembl_ledger:
        if item.get('reuse_frozen'):
            enriched = attach_details(item.pop('canonical_candidate'), detail)
            for frozen_id in item['frozen_candidate_ids']:
                old = frozen_by_id[frozen_id]
                printed = enriched['original_deposit']['original_and_standard']
                prior_comparison = numeric_activity(old.get('original_activity', {}))
                agrees = all(printed.get(key) == prior_comparison.get(key) for key in ('printed', 'standardized'))
                chempatch = {'original_deposit': enriched['original_deposit'],
                             'cross_version_source': enriched['source'],
                             'cross_version_numeric_match': agrees,
                             'original_measurement_key': enriched['original_measurement_key']}
                if 'possible_measurement_alias' in enriched:
                    chempatch['possible_measurement_alias'] = enriched['possible_measurement_alias']
                chembl_patches.append(patch(old, chempatch, item['source'],
                                             'same ChEMBL Activity ID across archived releases'))
    pubchem_rows, pubchem_patches, pubchem_summary = pubchem_overlay(prior_raw, local_rows, pubchem_frozen, frozen_receipts)
    lit_priority, lit_patches = literature_overlays(local_rows, prior_raw, raw)
    lit_coverage, lit_search = literature_search_ledger(raw, prior_processed, receipts)
    identities = identity_materials(raw, receipts)
    literature_new = digitized_dasatinib(raw, receipts, identities, registry)
    patches = chembl_patches + pubchem_patches + lit_patches
    records = {
        'seed_structure_coverage.jsonl': seed_rows,
        'chembl_structure_mapping.jsonl': structures.values(),
        'chembl_target_candidates.jsonl': chembl_new,
        'literature_target_candidates.jsonl': literature_new,
        'evidence_patches.jsonl': patches,
        'identity_materials.jsonl': identities,
    }
    for name, data in records.items():
        write_lines(processed / name, data)
    reports = {
        'chembl_activity_dispositions.jsonl': chembl_ledger,
        'pubchem_review.jsonl': pubchem_rows,
        'literature_priority_review.jsonl': lit_priority,
        'literature_screening.jsonl': lit_search,
    }
    for name, data in reports.items():
        write_lines(output / name, data)
    releases = {k: load(raw / receipts[k]['asset']) for k in ('chembl-release-start', 'chembl-release-end')
                if receipts.get(k, {}).get('asset')}
    target_mapping = load(raw / 'target-resolution.json')
    for row in target_mapping.values():
        row['activity_coverage'] = {hit['target_id']: {
            k: chembl_coverage.get(hit['target_id'], {}).get(k)
            for k in ('verified_complete', 'missing', 'retrieved', 'reported_total', 'terminal_state')}
            for hit in row['hits'] if hit['in_target_scope']}
    summary = {'source_version': VERSION, 'public_release_receipts': releases,
        'same_release': len(releases) == 2 and len({r['chembl_db_version'] for r in releases.values()}) == 1,
        'target_gene_species': target_mapping, 'chembl_activity_coverage': chembl_coverage,
        'chembl_detail_coverage': detail_coverage,
        'near_structure_counts': dict(Counter(r['status'] for r in structures.values())),
        'seeds_by_coverage': dict(Counter(r['coverage'] for r in seed_rows)),
        'frozen_local_layers': dict(Counter(r['layer'] for r in local_rows)),
        'frozen_public_candidates': {'ChEMBL': len(frozen_chembl), 'PubChem': len(pubchem_frozen),
            'literature': sum(1 for _ in jsonl(prior_processed / 'literature_candidates.jsonl'))},
        'literature_query_coverage': lit_coverage,
        'literature_review_counts': dict(Counter(r['disposition'] for r in lit_priority)),
        'public_request_counts': dict(Counter(r['status'] for r in receipts.values())),
        'pubchem_aids': pubchem_summary, 'new_candidates': {'ChEMBL': len(chembl_new), 'literature': len(literature_new)},
        'evidence_patches': len(patches), 'identity_supplements': len(identities)}
    summary['priority_attachments'] = attachment_coverage(raw, receipts)
    save(output / 'source_coverage.json', summary)
    detail_requests = {'assay': sorted({x['source']['assay_id'] for x in chembl_new} |
                       {x['source']['assay_id'] for x in chembl_ledger if x.get('reuse_frozen')}),
                       'document': sorted({x['original_activity']['document_chembl_id'] for x in chembl_new
                           if x['original_activity']['document_chembl_id']} |
                         {x['after']['original_deposit']['activity']['document_chembl_id'] for x in chembl_patches
                           if x['after']['original_deposit']['activity']['document_chembl_id']})}
    save(output / 'chembl-detail-final-requests.json', detail_requests)
    candidates = {
        local / 'candidates.jsonl': ('frozen_full_candidate_denominator', ['D1', 'D2', 'D3', 'D4']),
        prior_processed / 'chembl_candidates.jsonl': ('frozen_public_candidates', ['ChEMBL activity_id']),
        prior_processed / 'pubchem_candidates.jsonl': ('frozen_public_candidates', ['AID/SID/column']),
        prior_processed / 'literature_candidates.jsonl': ('frozen_public_candidates', ['DOI/original locator']),
        processed / 'chembl_target_candidates.jsonl': ('new_candidates', ['ChEMBL activity_id']),
        processed / 'literature_target_candidates.jsonl': ('new_candidates', ['DOI/original Figure 4 arm']),
        processed / 'evidence_patches.jsonl': ('candidate_id_before_after_overlay', ['candidate_id', 'observed_id']),
    }
    inputs = [evidence(p, purpose) for p, purpose in [
        (local / 'input_manifest.json', 'First-round local input, evidence and release hashes'),
        (prior_public / 'manifest.json', 'First-round public input and output hashes'),
        (local / 'seeds.tsv', 'Frozen seed universe'),
        (local / 'molecules.tsv', 'Frozen seed and local parent structure evidence'),
        (prior_processed / 'chembl_structures.jsonl', 'Frozen ChEMBL structure normalization'),
        (prior_processed / 'literature_review.jsonl', 'Frozen original literature reviews'),
        (registry_path, 'Public network pharmacology compound registry, read-only'),
        (archive_path, 'Frozen single-compound fingerprint archive, read-only'),
        (processed / 'identity_materials.jsonl', 'Named primary compounds supplemental exact PubChem structures'),
        (processed / 'seed_structure_coverage.jsonl', 'Seed locations and frozen similarity coverage'),
        (processed / 'chembl_structure_mapping.jsonl', 'ChEMBL ID to normalized parent and seed edges')]]
    source_list = []
    for directory, index in ((prior_raw, frozen_receipts), (raw, receipts)):
        for name, row in index.items():
            if directory == prior_raw and not (name.startswith('chembl-similarity-') or
                    name.startswith('pc-') and str(row.get('query')) in {str(a) for a in AIDS} or
                    'PBMC' in name or 'S04' in name):
                continue
            source_list.append({**evidence(directory / row['metadata'], 'request receipt'), 'source_id': name,
                 'original': evidence(directory / row['asset'], 'unmodified response asset') if row.get('asset') else None,
                 'failed_assets': [evidence(directory / a['asset'], 'failed response body')
                                   for a in row['attempts'] if a.get('asset')], 'parser_version': VERSION})
    for source in sorted(raw.glob('*.pages.json')):
        inputs.append(evidence(source, 'Request pagination terminal evidence'))
    inputs.append(evidence(raw / 'target-resolution.json', 'Gene × taxon target resolution'))
    manifest = {'source_version': VERSION, 'run_id': run_id, 'frozen_run_id': FROZEN,
                'candidate_inputs': [{**evidence(path, purpose), 'source_record_keys': keys,
                                      'parser_version': VERSION} for path, (purpose, keys) in candidates.items()],
                'supporting_inputs': inputs, 'request_sources': source_list,
                'code': [evidence(root / p, 'source implementation for offline replay') for p in (
                    'scripts/monomer_pair_target_sources.py', 'scripts/monomer_pair_public.py',
                    'scripts/monomer_pair_rebuild_sources.py',
                    'src/monomer_pair_synergy/target_sources.py', 'src/monomer_pair_synergy/public_audit.py',
                    'src/monomer_pair_synergy/identity.py')],
                'audit_outputs': [evidence(output / name, 'source audit evidence') for name in (
                    *reports, 'source_coverage.json', 'chembl-detail-final-requests.json')]}
    save(processed / 'source_manifest.json', manifest)
    return {k: summary[k] for k in ('source_version', 'same_release', 'seeds_by_coverage', 'near_structure_counts',
                                    'frozen_local_layers', 'frozen_public_candidates', 'new_candidates',
                                    'evidence_patches', 'identity_supplements')}
