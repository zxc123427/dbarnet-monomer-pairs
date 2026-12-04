"""Audit frozen public snapshots and recalculate monomer-pair gates offline."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .audit import dump, endpoint_info, jsonl, measurement, sha, table, tagged, write_table
from .identity import near_neighbors, structure
from .qc_gate import evaluate, molar_dose

LAYERS = ('D1', 'D2', 'D3', 'D4')
DIRECT_AXES = {'TNF', 'IL1B', 'IL6', 'PGE2_COX2'}
ASSAY_AXES = {
    'TNF': r'tnf[ -]?(?:alpha|α)|tumor necrosis factor(?:[ -]?(?:alpha|α))?(?![ -]?(?:beta|β))',
    'IL1B': r'il[ -]?1[ -]?(?:beta|β)|interleukin[ -]?1[ -]?(?:beta|β)',
    'IL6': r'il[ -]?6\b|interleukin[ -]?6\b',
    'CHEMOKINE': r'\bcxcl8\b|\bil[ -]?8\b|\bccl2\b|\bmcp[ -]?1\b',
    'PGE2_COX2': r'prostaglandin e2|pge2|\bcox[ -]?2\b|cyclooxygenase[ -]?2\b|prostaglandin g/h synthase 2\b|\bptgs2\b',
    'NO_INOS': r'nitric oxide|\b(?-i:NO)\b|\binos\b|\bnos2\b|nitrite',
    'NFKB': r'\bnf[ -]?(?:kappa|κ)[ -]?b\b|\bnfkb\b|\bnfkbia\b|\brela\b',
    'OX_NRF2': r'\bnrf2\b|\bnfe2l2\b|\bhmox1\b|\bho[ -]?1\b|heme oxygenase[ -]?1',
    'ALARMIN': r'\bmif\b|macrophage migration inhibitory factor|hmgb1',
}
GATE_LIMITS = {'pairs': 15, 'dose_stimulus_conditions': 60, 'combination_readouts': 150}


def save(path, data):
    path.write_text(dump(data) + '\n', encoding='utf-8')


def write_lines(path, rows):
    with path.open('w', encoding='utf-8') as file:
        for row in rows:
            file.write(dump(row) + '\n')


def source_records(raw):
    sources = []
    for path in sorted(raw.glob('*.meta.json')):
        row = json.loads(path.read_text())
        for asset in [row, *row['attempts']]:
            if asset.get('asset') and sha(raw / asset['asset']) != asset['sha256']:
                raise ValueError(f"Frozen response changed: {asset['asset']}")
        sources.append({**row, 'metadata': path.name})
    return sources


def catalog(local, raw):
    seeds = list(table(local / 'seeds.tsv'))
    molecules = {}
    for row in table(local / 'molecules.tsv'):
        for k in ('near_seeds', 'families', 'fingerprint_on_bits', 'evidence'):
            row[k] = json.loads(row[k])
        row['natural'] = row['natural'].lower() == 'true'
        molecules[row['inchikey']] = row
    supplement = raw / 'pubchem-compound-aglycone-18beta.json'
    original = raw / 'fallback-glycyrrhizin-forms-s3.xml'
    if supplement.is_file() and original.is_file():
        rows = json.loads(supplement.read_text())['PropertyTable']['Properties']
        row, = rows
        source = ET.parse(original)
        doi = source.find('.//article-meta/article-id[@pub-id-type="doi"]')
        if doi is None or doi.text != '10.1155/2012/650514' or row['CID'] != 10114:
            raise ValueError('Unexpected original identity for the 18β-glycyrrhetinic acid seed')
        normalized = structure(row['SMILES'])
        if normalized['inchikey'] != row['InChIKey']:
            raise ValueError('18β-glycyrrhetinic acid structure and full InChIKey disagree')
        seed = next(s for s in seeds if s['id'] == 'PLAN-18glycyrrhetinicacid')
        seed['inchikey'] = row['InChIKey']
        seed['reason'] = 'public_anchor_identity_from_assayed_standard'
        molecules[seed['inchikey']] = {**normalized, 'natural': True, 'families': ['F3'],
             'evidence': [{'source': supplement.name, 'sha256': sha(supplement), 'CID': row['CID']},
                          {'source': original.name, 'sha256': sha(original), 'locator': 'Figure 1c, Materials'}]}
        near_neighbors(molecules, seeds)
    return seeds, molecules


def numbers(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if abs(result) < float('inf') else None


def axis_hits(text):
    return sorted(a for a, p in ASSAY_AXES.items() if re.search(p, text, re.I))


def asset_record(source):
    return {k: source[k] for k in ('id', 'asset', 'sha256', 'url')}


CONCENTRATION = (r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*"
                 r"(nM|[μµu]M|mM|[μµu]mol\s*/\s*L|(?:[μµu]|micro)g\s*/\s*mL|mg\s*/\s*L)\b")


def tested_at(text):
    hits = re.findall(r'(?i)(?:\bat[ _]+|\bconcentration(?: of)?\s*[:=]?\s*)' + CONCENTRATION, text)
    normalized = {(float(value), re.sub(r'\s+', '', unit).casefold().replace('μ', 'µ').replace('u', 'µ').replace('micro', 'µ'))
                  for value, unit in hits}
    if len(normalized) == 1:
        value, unit = normalized.pop()
        units = {'nm': 'nM', 'µm': 'µM', 'mm': 'mM', 'µmol/l': 'µM', 'µg/ml': 'µg/mL', 'mg/l': 'mg/L'}
        return [value, units[unit]]
    return None


# Endpoint recognition requires a named analyte immediately attached to a readout
# noun. An upstream pathway, stimulation reagent or comparator is not a readout.
ABUNDANCE = r'(?:(?:secreted|mature) )?(?:gene |protein |mRNA |cytokine )?(?:levels?|expression|production|release|secretion|concentration|abundance|cleavage|maturation)'
READOUTS = dict.fromkeys(('TNF', 'IL1B', 'IL6', 'CHEMOKINE'), ABUNDANCE)
READOUTS.update({
    'PGE2_COX2': rf'(?:{ABUNDANCE}|enzyme activity|activity)',
    'NO_INOS': rf'(?:{ABUNDANCE}|enzyme activity|activity)',
    'NFKB': r'(?:p65\s+)?(?:phosphorylation|(?:nuclear )?translocation|transactivation|transcription(?:al activity)?|(?:signaling )?activation|(?:luciferase )?reporter(?: gene)?(?: activity)?)',
    'OX_NRF2': r'(?:nuclear )?(?:translocation|transactivation|transcription(?:al activity)?|activation|(?:ARE |luciferase )?reporter(?: gene)?(?: activity)?|(?:gene |protein |mRNA )?expression|levels?)',
    'ALARMIN': r'(?:tautomerase(?: activity)?|release|binding|chemotaxis|production|activity)',
})
ANALYTE_PATTERN = '|'.join(f'(?:{item})' for item in ASSAY_AXES.values())
STIMULUS_MODIFIER = re.compile(
    rf'(?<![\w-])(?:{ANALYTE_PATTERN})[\s‑–-]+(?:stimulated|induced|activated|treated|challenged|mediated|evoked)\b',
    re.I)
COMPARATOR = re.compile(
    r'\b(?:relative to|compared (?:to|with)|in the presence of|before|after|followed by)\b|\bligand\s*:', re.I)
MEASURED_CLAUSE = re.compile(r'\b(?:assessed|determined|quantified|evaluated|measured)\s+as\b', re.I)
MULTIPLE_ANALYTES = re.compile(
    rf'(?:{ANALYTE_PATTERN})\b\s*(?:,|/|and|or)\s*(?:{ANALYTE_PATTERN})\b', re.I)
DIRECT_ALARMIN_BINDING = re.compile(
    rf"\bbinding(?: affinity)?\s+to\s+(?:(?:human|mouse|recombinant|full-length)\s+)*"
    rf"(?P<analyte>{ASSAY_AXES['ALARMIN']})\b", re.I)
REPORTER_METHOD = re.compile(r'\b(?:luciferase|reporter)\b', re.I)
NON_REPORTER_READOUT = re.compile(
    r'\b(?:counter[ -]?screen|assay interference|reporter interference|'
    r'cell viability|cytotoxicity|cell survival)\b', re.I)
ARE_NAME = r'(?:\b(?-i:ARE)\b|\bantioxidant response elements?\b)'
ARE_ROLE = re.compile(
    rf'(?P<analyte>{ARE_NAME})(?:[ -]+(?:driven|dependent|regulated|based))?'
    r'[ -]+(?:reporter(?: gene)?(?: activity)?|(?:firefly )?luciferase(?: activity)?|activity|activation)\b',
    re.I)
ARE_REPORTER_OF = re.compile(
    rf'\b(?:reporter(?: gene)? activity|luciferase activity)\s+of\s+(?:the\s+)?(?P<analyte>{ARE_NAME})',
    re.I)
PATHHUNTER_NRF2 = re.compile(r'\b(?P<analyte>Nrf2)\s+PathHunter\s+nuclear translocation\b', re.I)
NFKB_REPORTER_PARENTHESES = re.compile(
    rf"\b(?:firefly )?luciferase(?: reporter(?: gene)?)? assay\s*\(\s*(?P<analyte>{ASSAY_AXES['NFKB']})\s*\)",
    re.I)
SOURCE_ATTRIBUTION = re.compile(r'\bfrom\s+(?:US\s+)?(?:patent|publication)\b', re.I)


def measured_reporters(readout, assay_clause):
    if NON_REPORTER_READOUT.search(readout):
        return {}
    direct = {}
    if hit := PATHHUNTER_NRF2.search(readout):
        direct['OX_NRF2'] = hit
    elif REPORTER_METHOD.search(assay_clause):
        if hit := (ARE_ROLE.search(readout) or ARE_REPORTER_OF.search(readout)):
            direct['OX_NRF2'] = hit
    if hit := NFKB_REPORTER_PARENTHESES.search(readout):
        direct['NFKB'] = hit
    return direct


READOUT_ROLE_PATTERNS = {
    axis: (
        re.compile(rf'(?P<analyte>{pattern})\b[ -]+{READOUTS[axis]}\b', re.I),
        re.compile(rf'\b{READOUTS[axis]}\s+of\s+(?:(?:human|mouse|murine|recombinant|'
                   rf'phosphorylated|secreted|mature)\s+)*(?P<analyte>{pattern})\b', re.I),
    )
    for axis, pattern in ASSAY_AXES.items()
}


def assay_endpoint(text, reading, *, target='', molecular_target=False):
    # A deposited description can use a second clause to specify what was actually measured.
    assay_title = SOURCE_ATTRIBUTION.split(text, maxsplit=1)[0]
    assay_clause = MEASURED_CLAUSE.split(assay_title)[-1]
    measured = COMPARATOR.split(assay_clause, maxsplit=1)[0]
    measured = STIMULUS_MODIFIER.sub('', measured)
    measured = re.sub(r'\s+', ' ', measured).strip()
    matches = {}
    for axis, patterns in READOUT_ROLE_PATTERNS.items():
        for pattern in patterns:
            if hit := pattern.search(measured):
                matches[axis] = hit.group('analyte')
                break

    if hit := DIRECT_ALARMIN_BINDING.search(measured):
        matches['ALARMIN'] = hit.group('analyte')
    if re.search(rf'\bnfkbia\s+{ABUNDANCE}\b|\b{ABUNDANCE}\s+of\s+nfkbia\b', measured, re.I):
        matches['NFKB'] = 'NFKBIA'
    reporters = measured_reporters(measured, assay_clause)
    reporter_interference = NON_REPORTER_READOUT.search(measured) and REPORTER_METHOD.search(assay_clause)
    if reporter_interference:
        for axis in ('OX_NRF2', 'NFKB'):
            matches.pop(axis, None)
    matches.update({axis: hit.group('analyte') for axis, hit in reporters.items()})
    ambiguous = MULTIPLE_ANALYTES.search(measured) is not None
    if len(matches) == 1 and not ambiguous:
        (axis, name), = matches.items()
        status = 'explicit_reporter_readout' if axis in reporters else 'explicit_assay_readout'
    else:
        direct = ()
        if molecular_target and not matches and not ambiguous and not reporter_interference and re.search(r'\b(?:binding|enzym|tautomerase|inhibition|activity)\b', measured, re.I):
            # P9 accepts directly assayed COX-2 or alarmin activity. A cytokine used as
            # a receptor ligand is not evidence of cytokine release or expression.
            direct = tuple(axis for axis in axis_hits(target) if axis in {'PGE2_COX2', 'ALARMIN'}
                           and axis in axis_hits(measured))
        if len(direct) == 1:
            axis, name, status = direct[0], target, 'confirmed_molecular_target'
        else:
            axis, name, status = None, None, 'unresolved_measured_endpoint'

    point = endpoint_info({'name': name, 'analyte': name, 'definition': text}, reading)
    point.update(axis=axis, measured_endpoint_status=status, endpoint_phrase=measured,
                 deposit_target=target or None)
    if axis in reporters:
        point['reporter_evidence'] = {'readout': reporters[axis].group(), 'assay_clause': assay_clause}
    return point


def chembl_evidence(description, assay_source, activity_source):
    relative = re.search(r'\brelative to (?:the )?([^.]+)', description, re.I)
    ref_inhibitor = re.search(r'\bpositive control\b', description, re.I)
    vehicle = re.search(r'\b(?:DMSO|vehicle)\b', description, re.I)
    return {'evidence': assay_source or activity_source, 'same_batch': None,
            'raw_control_phrase': relative.group(0) if relative else None,
            'positive_control_mentioned': bool(ref_inhibitor), 'vehicle_mentioned': bool(vehicle),
            'missing': ['verified same-batch control roles and their mapping to the deposited readout']}


def pubchem_evidence(aid, description, source, *, dose, reading):
    protocol = ' '.join(description.get('protocol', []))
    targeted = aid == '586' and all(phrase.casefold() in protocol.casefold() for phrase in (
        'PMA/Ionomycin', 'reference inhibitor', 'DMSO', 'assayed in triplicate',
        'median_positive_control', 'median_negative_control'))
    evidence = {'asset': source, 'locator': 'assay.descr.protocol', 'protocol_available': bool(protocol)}
    if targeted:
        evidence.update(stimulus='PMA/ionomycin', stimulated_vehicle='stimulated DMSO wells, defined 0% inhibition',
            positive_reference='reference inhibitor, defined 100% inhibition', statistic='three replicate wells per dilution',
            unit='percent inhibition against same-plate deposit anchors',
            unstimulated_vehicle='not_documented_in_original_protocol')
        quality = {'mode': 'cellular', 'structured_hts': True, 'method_evidence': evidence}
        if dose and reading['scale'].lower().startswith('inhibition'):
            return {'same_batch': True, 'method': 'inhibition_percent', 'stimulus_vehicle': 0,
                    'vehicle_verified': False, 'stimulus_verified': True, 'evidence': evidence,
                    'missing': ['independent unstimulated vehicle reference']}, quality
        return {'same_batch': True, 'method': 'assay_potency', 'assay_controls_verified': False,
                'vehicle_verified': False, 'evidence': evidence,
                'missing': ['independent unstimulated vehicle reference']}, quality
    return {'same_batch': None, 'evidence': evidence,
            'missing': ['verified plate references and activity scale']}, {'method_evidence': evidence}


def inspect_chembl(raw, sources, seeds, molecules):
    assays, structures, documents, targets, assay_sources = {}, {}, {}, {}, {}
    structure_results = {}
    reviews = defaultdict(Counter)
    for source in sources:
        if 'asset' not in source or source['database'] != 'ChEMBL':
            continue
        content = json.loads((raw / source['asset']).read_text())
        for a in content.get('assays', []):
            assays[a['assay_chembl_id']] = a
            assay_sources[a['assay_chembl_id']] = asset_record(source)
        for a in content.get('documents', []):
            documents[a['document_chembl_id']] = a
        for a in content.get('targets', []):
            targets[a['target_chembl_id']] = a
        for row in content.get('molecules', []):
            stats = reviews[source['id']]
            stats['read'] += 1
            ident = row['molecule_chembl_id']
            fields = row.get('molecule_structures') or {}
            raw_key = (ident, fields.get('canonical_smiles'), fields.get('standard_inchi_key'))
            if raw_key in structure_results:
                stats['duplicate_return'] += 1
                if not structure_results[raw_key]:
                    stats['unparsed'] += 1
                    stats['duplicate_unparsed'] += 1
                continue
            standardized = structure(fields.get('canonical_smiles'))
            structure_results[raw_key] = bool(standardized)
            if not standardized:
                stats['unparsed'] += 1
                continue
            stats['new_parsed'] += 1
            if standardized:
                parent = molecules.get(standardized['inchikey'], {})
                # ChEMBL's uncorroborated natural_product flag is evidence to review.
                structures[ident] = {**standardized, 'name': row.get('pref_name'),
                    'families': parent.get('families', []), 'natural': parent.get('natural', False),
                    'source': asset_record(source), 'database_natural_product_flag': row.get('natural_product'),
                    'registered_inchikey': fields.get('standard_inchi_key')}
    combined = {**molecules, **{m['inchikey']: m for m in structures.values() if m['inchikey'] not in molecules}}
    near_neighbors(combined, seeds)
    for ref, m in structures.items():
        m['near_seeds'] = combined[m['inchikey']]['near_seeds']
    dispositions, candidates = [], []
    for source in sources:
        if not source['id'].startswith('chembl-activity-') or 'asset' not in source:
            continue
        content = json.loads((raw / source['asset']).read_text())
        for i, a in enumerate(content.get('activities', []), 1):
            assay = assays.get(a.get('assay_chembl_id'), {})
            desc = a.get('assay_description') or assay.get('description') or ''
            target = a.get('target_pref_name') or (targets.get(a.get('target_chembl_id')) or {}).get('pref_name') or ''
            assay_description = desc + ' ' + target
            found = axis_hits(assay_description)
            # Preserve neighboring chemokine assays in the candidate ledger even
            # if the actual ligand/receptor is outside the specified P9 panel.
            related_chemokine = bool(re.search(r'\b(?:CCL|CCR|CXCL|CXCR)[ -]?\d+[a-z]?\b',
                                              assay_description, re.I))
            chembl_molecule = a.get('molecule_chembl_id')
            m = structures.get(chembl_molecule)
            if m is None and source['id'].startswith('chembl-activity-mirror-'):
                raw_structure = structure(a.get('canonical_smiles'))
                if raw_structure:
                    parent = combined.get(raw_structure['inchikey'])
                    if parent is None:
                        parent = {**raw_structure, 'families': [], 'natural': False}
                        subset = {seed['inchikey']: combined[seed['inchikey']]
                                  for seed in seeds if seed['inchikey']}
                        near_neighbors({**subset, raw_structure['inchikey']: parent}, seeds)
                    m = {**raw_structure, **{k: parent[k] for k in ('families', 'natural', 'near_seeds')},
                        'source': asset_record(source), 'registered_inchikey': None}
            identity = a['activity_id']
            doc = documents.get(a.get('document_chembl_id'), {})
            base = {'assay_id': a.get('assay_chembl_id'), 'record_id': identity,
                    'locator': {'asset': source['asset'], 'activities_index': i - 1},
                    'evidence': asset_record(source), 'doi': doc.get('doi'), 'verified': True}
            std = {'value': numbers(a.get('standard_value')), 'unit': a.get('standard_units'),
                   'relation': a.get('standard_relation'), 'metric': a.get('standard_type'),
                   'scale': a.get('standard_type'), 'basis': 'assay_numeric', 'location': base['locator']}
            target_id = a.get('target_chembl_id')
            specific = (targets.get(target_id, {}).get('target_type') in {
                'SINGLE PROTEIN', 'PROTEIN COMPLEX', 'PROTEIN FAMILY'}
                or a.get('bao_label') in {'single protein format', 'protein complex format'})
            point = assay_endpoint(desc, std, target=target, molecular_target=specific)
            endpoint_context = found or point['axis'] or related_chemokine
            if not endpoint_context or not m or not m['near_seeds'] or a.get('assay_type') not in {'B', 'F'}:
                dispositions.append({'source': base, 'axes_mentioned': found, 'row': a,
                    'reason': 'p9_or_related_assay_text_not_found' if not endpoint_context else 'structure_missing_or_outside_neighbor_scope'
                    if not m or not m['near_seeds'] else 'outside_B_F'})
                continue
            test_dose = tested_at(desc)
            dose_provenance = {'status': 'reported' if test_dose else 'unresolved_or_not_reported',
                               'location': 'assay_description'}
            if test_dose and test_dose[1] in {'µg/mL', 'mg/L'}:
                dose_provenance['weighed_material'] = 'not_verified_from_activity_deposit'
            result = str(a.get('activity_comment') or '').casefold().strip()
            outcome = 'inactive' if result in {'inactive', 'not active'} else 'active' if result == 'active' else 'unknown'
            member = {**m, 'id': chembl_molecule, 'dose': test_dose,
                      'identity_status': 'verified' if m['registered_inchikey'] == m['raw_inchikey']
                      and not m['removed_fragments'] else 'hold', 'evidence': m['source']}
            candidate = dict(id=tagged('D1', 'chembl', identity, source['id']), layer='D1', observed_id=str(identity),
                source_keys=[f'chembl:activity:{identity}'], origin='ChEMBL',
                source=base, condition={'study': doc.get('doi') or a.get('document_chembl_id'),
                    'experiment': a.get('assay_chembl_id'), 'model': assay.get('assay_cell_type')
                    or (target if not specific and target not in {'Unchecked', 'Unspecified'} else None),
                    'time': None, 'stimulus': None, 'endpoint': point['name'],
                    'extrapolation': 'unconfirmed_assay_model'},
                endpoint=point, axis_mentions=found, related_chemokine_context=related_chemokine,
                reading=measurement(std), original_activity=a,
                original_assay=assay, original_document=doc, activity_outcome=outcome, members=[member],
                neighbors=m['near_seeds'], dose_provenance=dose_provenance,
                quality={'method_evidence': assay_sources.get(a.get('assay_chembl_id'), asset_record(source)),
                         'mode': 'cell_free' if specific and 'cell-based' not in str(a.get('bao_label')) else None},
                normalization=chembl_evidence(
                    desc, assay_sources.get(a.get('assay_chembl_id')), asset_record(source)),
                scope_status=('unresolved_measured_endpoint' if not point['axis'] else 'eligible'
                              if m['natural'] else 'natural_or_semisynthetic_origin_unproved'))
            candidates.append(candidate)
    return structures, candidates, dispositions, reviews


def inspect_pubchem(raw, sources, seeds, molecules):
    descriptions = {r['query']: r for r in sources if r['id'].startswith('pc-aid-') and r.get('asset')}
    included, deposits = [], []
    for source in sources:
        if source['kind'] != 'csv' or 'asset' not in source:
            continue
        aid = source['query']
        meta = descriptions.get(aid)
        contents = json.loads((raw / meta['asset']).read_text()) if meta else {}
        container = contents.get('PC_AssayContainer', [{}])[0]
        description = container.get('assay', {}).get('descr', {})
        assay_name = description.get('name', '')
        desc = ' '.join([assay_name, *description.get('description', [])])
        found = axis_hits(desc)
        title_endpoint = assay_endpoint(assay_name, {})['axis']
        source_link = description.get('aid_source', {}).get('db', {})
        chembl_assay = (source_link.get('source_id', {}).get('str')
                        if source_link.get('name') == 'ChEMBL' else None)
        with (raw / source['asset']).open(encoding='utf-8-sig', newline='') as file:
            reader = csv.DictReader(file)
            metadata = {}
            definitions = {}
            summary = Counter()
            for number, row in enumerate(reader, 2):
                heading = row.get('PUBCHEM_RESULT_TAG') or ''
                if heading.startswith('RESULT_'):
                    metadata[heading] = row
                    summary['metadata_rows'] += 1
                    continue
                if not definitions:
                    definitions = {name: [(metadata.get(heading, {}).get(name) or '') for heading in
                            ('RESULT_TYPE', 'RESULT_DESCR', 'RESULT_UNIT', 'RESULT_IS_ACTIVE_CONCENTRATION',
                             'RESULT_IS_ACTIVE_CONCENTRATION_QUALIFIER')] for name in reader.fieldnames[8:]}
                sid, cid, tag = (row.get(f'PUBCHEM_{k}') for k in ('SID', 'CID', 'RESULT_TAG'))
                summary['deposit_rows'] += 1
                label = (row.get('PUBCHEM_ACTIVITY_OUTCOME') or '').casefold()
                summary[f'label:{label or "unknown"}'] += 1
                if not (sid and cid and str(sid).isdigit()):
                    summary['missing_structure_or_sid'] += 1
                    continue
                summary['submissions'] += 1
                if aid == '651757':
                    # The exact raw deposit is already replayed in the independently verified T001 inventory.
                    continue
                s = structure(row.get('PUBCHEM_EXT_DATASOURCE_SMILES'))
                parent = molecules.get(s.get('inchikey'), {})
                if not s:
                    summary['structure_missing'] += 1
                    continue
                near = parent.get('near_seeds')
                if near is None:
                    new = {**s, 'natural': False, 'families': []}
                    working = {**{key: molecules[key] for key in {r['inchikey'] for r in seeds if r['inchikey']}},
                               s['inchikey']: new}
                    near_neighbors(working, seeds)
                    near = new['near_seeds']
                if not near or not (found or title_endpoint):
                    summary['outside_structural_or_endpoint_scope'] += 1
                    continue
                value_fields = {k: (v, definitions[k]) for k, v in row.items() if k in definitions and numbers(v) is not None}
                if not value_fields:
                    summary['no_numeric_near_neighbor'] += 1
                for col, (value, definition) in value_fields.items():
                    if definition[0] not in {'FLOAT', 'INT', 'DOUBLE'}:
                        continue
                    if not re.search(r'^(?:IC50|EC50|Ki$|KD$|AC50|AbsAC|(?:PubChem )?Standard Value$|'
                                     r'Inhibition[ _]at|Activity[ _]at|Percent Inhibition|Response at)', col, re.I):
                        summary['definition_not_quantitative_endpoint_value'] += 1
                        continue
                    report_unit = {'MICROMOLAR': 'µM', 'NANOMOLAR': 'nM', 'MILLIMOLAR': 'mM',
                                   'PERCENT': '%'}.get(definition[2], definition[2])
                    if col == 'Standard Value':
                        report_unit = row.get('Standard Units') or report_unit
                    elif col == 'PubChem Standard Value':
                        report_unit = report_unit or ('µM' if row.get('Standard Type') in {'IC50', 'EC50', 'Ki', 'Kd'} else '')
                    locator = {'row': number, 'column': col, 'sid': sid, 'cid': cid, 'result_tag': tag}
                    proof = {'aid': aid, 'cid': cid, 'sid': sid, 'locator': locator,
                             'verified': True, 'evidence': asset_record(source)}
                    qualifier = (row.get('Standard Relation') or row.get('PubChem Standard Relation')
                                 or row.get(f'{col} Qualifier') or row.get('Activity Qualifier'))
                    metric = (row.get('Standard Type') or row.get('PubChem Standard Type')
                              if 'standard value' in col.casefold() else col)
                    read = measurement({'value': numbers(value), 'unit': report_unit, 'scale': col,
                                        'relation': qualifier, 'metric': metric,
                                        'basis': 'assay_numeric', 'definition': definition,
                                        'location': locator})
                    point = assay_endpoint(assay_name, read)
                    dose = tested_at(col.replace('_', ' '))
                    normalization, quality = pubchem_evidence(
                        aid, description, asset_record(meta) if meta else asset_record(source),
                        dose=dose, reading=read)
                    if aid == '586' and 'stimulus' in normalization['evidence']:
                        raw_exclusions = (row.get('Excluded Points') or '').strip()
                        exclusions_nonzero = bool(raw_exclusions and raw_exclusions not in {'0', '0.0'})
                        quality['excluded_points_as_reported'] = raw_exclusions or None
                        if exclusions_nonzero:
                            # The count does not identify surviving points; do not qualify them by default.
                            quality['structured_hts'] = False
                        read.update(n=3, reported_n=3, statistics_scope='dose dilution assayed in technical triplicate')
                        quality['artifact'] = label in {'artifact', 'cytotoxic'} or bool(
                            re.search(r'interference|cytotoxic', row.get('PUBCHEM_ASSAYDATA_COMMENT') or '', re.I))
                    member = {**s, 'id': cid, 'dose': dose, 'natural': parent.get('natural', False),
                              'families': parent.get('families', []),
                              'identity_status': 'hold' if s['removed_fragments'] else 'verified',
                              'evidence': proof['evidence']}
                    included.append(dict(id=tagged('D1', aid, sid, tag, col), layer='D1',
                        origin='PubChem BioAssay', observed_id=f'{aid}:{sid}:{tag}:{col}',
                        source_keys=[f'pubchem:{aid}:{sid}:{tag}:{col}'],
                        source=proof, condition={'study': f'PubChem AID {aid}', 'experiment': aid,
                            'model': 'HEK-293 NF-κB reporter' if aid == '586' else None,
                            'stimulus': normalization['evidence'].get('stimulus'), 'time': None,
                            'extrapolation': 'nonoral cell reporter' if aid == '586' else 'unconfirmed_assay_model'},
                        endpoint=point, reading=read, activity_outcome=label or 'unknown', members=[member],
                        axis_mentions=found, original_assay=description,
                        explicit_chembl_assay=chembl_assay,
                        quality=quality, normalization=normalization,
                        neighbors=near, scope_status='unresolved_measured_endpoint' if not point['axis'] else
                        'eligible' if member['natural'] else 'natural_or_semisynthetic_origin_unproved'))
                    summary['near_neighbor_numeric'] += 1
        deposits.append({'source': asset_record(source), 'assay': description.get('name'),
                         'axis_mentions': found, 'counts': dict(summary), 'column_definitions': definitions,
                         'deduplication': 'byte_identical_to_frozen_local_asset' if aid == '651757' and
                             source['sha256'] == 'd2c3c30f2cd78b5fa5b9eb1cea4ef9df07c3d342d52823aa5e1d96b585143e61'
                             else None})
    return included, deposits


def original_assay_mirror(chembl, pubchem):
    def fingerprint(row):
        reading = row['reading']
        assay = (row.get('explicit_chembl_assay') or row['source'].get('assay_id')
                 or ('pubchem-only:' + row['source']['aid'] if 'aid' in row['source'] else None))
        if not assay or reading.get('value') is None or not reading.get('metric'):
            return None
        unit = reading['unit']
        dose = molar_dose([reading['value'], unit], {})
        comparable = ((round(dose['uM'], 10), 'uM') if dose else (round(reading['value'], 10), unit))
        if comparable[1] not in {'uM', '%', 'percent', 'ratio'}:
            return None
        return (assay, row['members'][0].get('raw_inchikey') or row['members'][0]['inchikey'],
                reading['metric'].casefold(), reading.get('relation') or '=', comparable)

    primary, mirrors = defaultdict(dict), defaultdict(list)
    for row in chembl:
        if (key := fingerprint(row)) is not None:
            prior = primary[key].get(row['observed_id'])
            if prior is None or row['scope_status'] == 'eligible':
                primary[key][row['observed_id']] = row
    for row in pubchem:
        if (key := fingerprint(row)) is not None:
            mirrors[key].append(row)

    relations = []
    for key, rows in sorted(mirrors.items(), key=lambda item: dump(item[0])):
        pubchem_result = {(r['source']['aid'], r['source']['sid'], r['source']['locator']['result_tag']) for r in rows}
        exact = primary.get(key, {})
        if len(exact) == 1 and len(pubchem_result) == 1:
            record, = exact.values()
            row = {'layer': 'D1', 'reason': 'explicit_chEMBL_depositor_and_identical_value',
                   'assay_material_metric_relation': key, 'kept': record['id'],
                   'primary_source': record['source'], 'mirror_sources': [m['source'] for m in rows]}
            relations.append(row)
            for copy in rows:
                copy['scope_status'] = 'mirrors_chEMBL_primary_numeric_record'
        elif len(pubchem_result) == 1 and len(rows) > 1:
            primary_row, *alternatives = sorted(rows, key=lambda r: r['reading']['scale'].startswith('PubChem '))
            relations.append({'layer': 'D1', 'reason': 'same_deposit_original_and_standardized_column',
                'assay_material_metric_relation': key, 'kept': primary_row['id'],
                'primary_source': primary_row['source'], 'mirror_sources': [m['source'] for m in alternatives]})
            for copy in alternatives:
                copy['scope_status'] = 'mirrors_same_deposit_numeric_record'
        elif exact:
            relations.append({'layer': 'D1', 'reason': 'ambiguous_cross_database_original_key',
                'assay_material_metric_relation': key, 'candidate_primary_sources': [r['source'] for r in exact.values()],
                'mirror_sources': [m['source'] for m in rows]})
            for copy in rows:
                copy['scope_status'] = 'unresolved_cross_database_original_key'
    return relations


def read_articles(raw, sources):
    records = []
    for source in sources:
        if source['kind'] != 'xml' or 'asset' not in source:
            continue
        article = ET.parse(raw / source['asset']).getroot()
        front = article.find('.//article-meta')
        if front is None:
            continue
        aid = {e.attrib.get('pub-id-type'): ''.join(e.itertext()) for e in front.findall('article-id')}
        titles = [' '.join(''.join(n.itertext()).split()) for n in front.iter('article-title')]
        excerpts, attachments = [], []
        for element_type in ('fig', 'table-wrap', 'supplementary-material'):
            for node in article.iter(element_type):
                label, caption = node.find('label'), node.find('caption')
                text = ' '.join(''.join(caption.itertext()).split()) if caption is not None else ''
                loc = {'kind': element_type, 'id': node.get('id'), 'position': ''.join(label.itertext())
                       if label is not None else None, 'axes_mentioned': axis_hits(text)}
                hrefs = [v for n in node.iter() for k, v in n.attrib.items() if k.endswith('}href')]
                if element_type == 'supplementary-material':
                    attachments.extend(hrefs)
                if loc['axes_mentioned'] or element_type == 'supplementary-material':
                    excerpts.append({**loc, 'caption': text, 'assets': hrefs})
        methods = []
        body = article.find('body')
        if body is not None:
            for section in body.iter('sec'):
                title = section.find('title')
                if title is not None and re.search(r'method|material|cell culture|treatment', ''.join(title.itertext()), re.I):
                    text = ' '.join(''.join(section.itertext()).split())
                    if re.search(r'\b(?:lps|macrophage|pbmc|thp-1|gingival|periodontal)\b', text, re.I):
                        methods.append({'section': section.get('id'), 'heading': ''.join(title.itertext()),
                                        'mentions': axis_hits(text), 'characters': len(text)})
        records.append({'source': asset_record(source), 'phase': source['phase'], 'layer': source['layer'],
                        'scope': source['scope'], 'identifiers': aid, 'titles': titles,
                        'methods_locations': methods, 'readout_locations': excerpts,
                        'attachment_names': sorted(set(attachments)),
                        'status': 'original_indexed_needs_record_level_review'})
    return records


def observation_key(row):
    explicit = row.get('original_measurement_key')
    if explicit:
        return explicit
    keys = row.get('source_keys') or []
    # Alias-based union is used only when the inputs state an identical original record.
    return min(keys) if keys else row['id']


def comparable_member_dose(member):
    value = molar_dose(member.get('dose'), member)
    if value:
        return ['uM', format(value['uM'], '.12g')]
    return ['as_reported', member.get('dose')]


def evidence_signature(row):
    r, c = row.get('reading', {}), row.get('condition', {})
    return [r.get('value'), r.get('unit'), r.get('scale'), r.get('relation'), c.get('study'),
            c.get('experiment'), c.get('model'), c.get('time'), c.get('stimulus'),
            c.get('fixed_background'), r.get('comparator_arm_id'),
            row.get('endpoint', {}).get('canonical_endpoint') or row.get('endpoint', {}).get('name'),
            sorted((m.get('inchikey') or m['id'], dump(comparable_member_dose(m))) for m in row.get('members', []))]


def reconcile(rows):
    aliases, members = {}, defaultdict(list)

    def root(key):
        while key in aliases:
            key = aliases[key]
        return key

    for row in rows:
        keys = [observation_key(row)]
        if not row.get('original_measurement_key'):
            keys.extend(row.get('source_keys', []))
        canonical, *others = sorted({root((row['layer'], k)) for k in keys})
        for alias in others:
            aliases[alias] = canonical
            members[canonical].extend(members.pop(alias, []))
        members[canonical].append(row)

    exports = defaultdict(list)
    dispositions = []
    for key, group in sorted(members.items()):
        signatures = {dump(evidence_signature(r)) for r in group}
        if len(signatures) > 1:
            dispositions.append({'layer': key[0], 'original_key': key[1], 'reason': 'unresolved_conflict',
                'records': [{'id': r['id'], 'signature': evidence_signature(r), 'source': r['source']}
                            for r in group]})
            continue
        keep = min(group, key=lambda r: (not r['qc']['qualified'], r.get('phase') == 'supplement', r['id']))
        if len(group) > 1:
            dispositions.append({'layer': key[0], 'original_key': key[1], 'reason': 'same_original_measurement',
                'kept': keep['id'], 'records': [{'id': r['id'], 'source': r['source']} for r in group]})
        if keep['qc']['qualified']:
            keep = {**keep, 'original_measurement_key': key[1],
                    'source_aliases': sorted({k for row in group for k in row.get('source_keys', [])})}
            exports[key[0]].append(keep)
    return exports, dispositions


def pair_and_dose(row):
    if len(row['members']) != 2 or row['qc'].get('pair_tier') not in {'exact_dose', 'interpolated_dose'}:
        return None
    if not row['endpoint'].get('axis'):
        return None
    parts = sorted((m['inchikey'], float(format(d['uM'], '.12g'))) for m, d in
                   zip(row['members'], row['qc']['dose_uM'], strict=True))
    if parts[0][0] == parts[1][0]:
        return None
    keys, doses = zip(*parts)
    return keys, doses


def counts(qualified, seeds, molecules):
    anchors = defaultdict(list)
    for row in qualified['D2']:
        if len(row['members']) == 1 and row['endpoint'].get('axis'):
            anchors[row['members'][0]['inchikey']].append(row)
    pair_rows = [(row, pair) for row in qualified['D3'] if (pair := pair_and_dose(row))]
    anchors_pairs = defaultdict(set)
    for _, (keys, _) in pair_rows:
        for key in keys:
            anchors_pairs[key].add(keys)
    primary_gate = []
    for seed in seeds:
        key, family = seed['inchikey'], seed['family']
        nearby = [row for row in qualified['D1'] if row['endpoint'].get('axis') and any(
            e['seed_id'] == seed['id'] and e['gate1_neighbor'] and e['tanimoto'] >= .4
            for e in row.get('neighbors', []))]
        near_keys = sorted({a['members'][0]['inchikey'] for a in nearby})
        axes = sorted({a['endpoint']['axis'] for a in nearby})
        negatives = [r for r in nearby if r.get('activity_outcome') == 'inactive'
                     or (r['qc'].get('normalization') or {}).get('direction') == 'zero']
        unknown = [r for r in nearby if r.get('activity_outcome') in {None, '', 'unknown', 'inconclusive'}
                   and (r['qc'].get('normalization') or {}).get('direction') not in {'increase', 'decrease', 'zero'}]
        den = len(nearby)
        lo = len(negatives) / den if den else None
        hi = (len(negatives) + len(unknown)) / den if den else None
        support = (bool(family) and len(near_keys) >= 50 and len(axes) >= 3 and den >= 200
                   and lo >= .15 and hi <= .85)
        label_status = ('undefined' if den == 0 else 'passes_for_all_assignments' if lo >= .15 and hi <= .85
                        else 'fails_for_all_assignments' if hi < .15 or lo > .85 else 'unresolved_unknown_labels')
        singles = anchors[key]
        d2_axes = sorted({a['endpoint']['axis'] for a in singles})
        studies = sorted({study for a in singles if (study := a.get('independence_key')
                       or a['source'].get('doi') or a['condition'].get('study')
                       or a['source'].get('assay_id') or a['source'].get('aid'))})
        d2_points = {(
            a.get('independence_key') or a['source'].get('doi') or a['condition'].get('study'),
            a['condition'].get('experiment'), a['condition'].get('model'),
            dump(a['condition'].get('stimulus')), a['condition'].get('time'),
            a['endpoint'].get('canonical_endpoint') or a['endpoint']['name'],
            format(a['qc']['dose_uM'][0]['uM'], '.12g'),
        ) for a in singles}
        d3_keys = sorted(anchors_pairs[key])
        anchored = (bool(key and family) and len(d2_axes) >= 3 and bool(set(d2_axes) & DIRECT_AXES)
                    and len(studies) >= 2 and len(d2_points) >= 10 and len(d3_keys) >= 2)
        primary_gate.append({'seed_id': seed['id'], 'name': seed['name'], 'inchikey': key, 'family': family,
            'gate1': support, 'gate2': anchored, 'formal_core': support and anchored,
            'analogs': len(near_keys), 'analog_structures': near_keys, 'd1_records': den, 'd1_axes': axes,
            'negative_reads': len(negatives), 'negative_structures': sorted({r['members'][0]['inchikey'] for r in negatives}),
            'unknown_reads': len(unknown), 'unknown_fraction': len(unknown) / den if den else None,
            'possible_negative_fraction': [lo, hi], 'negative_fraction_status': label_status,
            'd1_record_ids': [r['id'] for r in nearby], 'd2_points': len(d2_points), 'd2_axes': d2_axes,
            'd2_independent_sources': studies, 'd2_observation_keys': sorted(a['original_measurement_key'] for a in singles),
            'd2_distinct_concentration_endpoint_keys': sorted(d2_points, key=dump),
            'd3_qualified_pair_keys': d3_keys})
    pool = {r['inchikey']: r['family'] for r in primary_gate if r['formal_core']}
    pairs, conditions, granular = set(), set(), set()
    gate3_rows = []
    for row, (keys, dose) in pair_rows:
        def covered(first, other):
            family = pool.get(first)
            part = molecules.get(other) or next(m for m in row['members'] if m['inchikey'] == other)
            return family and part.get('natural') and family in part.get('families', [])
        if not (all(k in pool for k in keys) or covered(*keys) or covered(*reversed(keys))):
            continue
        condition = row['condition']
        if not condition.get('stimulus'):
            continue
        coarse = (keys, dose, dump(condition['stimulus']))
        refined = (*coarse, *(dump(condition.get(k)) for k in
                              ('study', 'experiment', 'plate', 'model', 'time', 'fixed_background')))
        pairs.add(keys)
        conditions.add(coarse)
        granular.add(refined)
        gate3_rows.append({'id': row['id'], 'pair': keys, 'dose_uM': dose, 'condition': condition,
                           'original_key': row['original_measurement_key']})
    totals = dict(pairs=len(pairs), dose_stimulus_conditions=len(conditions), combination_readouts=len(gate3_rows))
    return primary_gate, {**totals, 'independent_experiment_conditions': len(granular),
        'difference_to_threshold': {k: max(0, n - totals[k]) for k, n in GATE_LIMITS.items()},
        'thresholds': GATE_LIMITS, 'reaches_threshold': all(totals[k] >= n for k, n in GATE_LIMITS.items()),
        'rows': gate3_rows, 'qualified_pair_rows_excluded_from_gate3': len(pair_rows) - len(gate3_rows)}


def phase_replay(local, candidates, phase, seeds, molecules):
    retained = {name: [a for a in candidates if a['phase'] in phases]
                for name, phases in [('first', {'first'}), ('final', {'first', 'supplement'})]}
    validated_local = []
    for layer in LAYERS[:3]:
        for row in jsonl(local / f'qualified_{layer.lower()}.jsonl'):
            validated_local.append({**row, 'phase': 'first'})
    rows, reconciliation = reconcile(validated_local + retained[phase])
    gate12, gate3 = counts(rows, seeds, molecules)
    return rows, reconciliation, gate12, gate3


def assemble(root, raw, processed, output):
    local = output / 'local'
    processed.mkdir(parents=True, exist_ok=True)
    sources = source_records(raw)
    seeds, molecules = catalog(local, raw)
    structures, chembl, excluded, structure_reviews = inspect_chembl(raw, sources, seeds, molecules)
    pubchem, deposits = inspect_pubchem(raw, sources, seeds, molecules)
    mirror_links = original_assay_mirror(chembl, pubchem)
    papers = read_articles(raw, sources)
    curated_path = processed / 'literature_candidates.jsonl'
    curated = list(jsonl(curated_path)) if curated_path.is_file() else []
    for row in curated:
        evidence = row['source']['evidence']
        if sha(raw / evidence['asset']) != evidence['sha256']:
            raise ValueError(f"Literature source changed: {evidence['asset']}")
    candidates = [{**row, 'phase': row.get('phase', 'first'), 'qc': evaluate(row)}
                  for row in chembl + pubchem + curated]
    if len({r['id'] for r in candidates}) != len(candidates):
        raise ValueError('Duplicate candidate record IDs; use original_measurement_key for mirrors')
    first, first_duplicates, first_gates, first_counts = phase_replay(local, candidates, 'first', seeds, molecules)
    final, duplicates, gate12, gate3 = phase_replay(local, candidates, 'final', seeds, molecules)
    baseline = json.loads((local / 'input_manifest.json').read_text())
    source_status = Counter((s['phase'], s['status']) for s in sources)
    source_kind = Counter((s['phase'], s['layer'], s['database'], s['status']) for s in sources)
    source_dispositions = list(jsonl(processed / 'literature_review.jsonl')) if (
        processed / 'literature_review.jsonl').is_file() else []
    for review in source_dispositions:
        for evidence in review.get('evidence', []):
            if sha(raw / evidence['asset']) != evidence['sha256']:
                raise ValueError(f"Reviewed evidence changed: {evidence['asset']}")
    bad_assets = {e['asset'] for r in source_dispositions if r['status'] == 'wrong_accession_rejected'
                  for e in r.get('evidence', [])}
    first_papers = {p['identifiers'].get('doi') or p['identifiers'].get('pmcid') for p in papers
                    if p['phase'] == 'first' and p['source']['asset'] not in bad_assets}
    supplement_papers = {p['identifiers'].get('doi') or p['identifiers'].get('pmcid') for p in papers
                         if p['phase'] == 'supplement'}
    supplement = [s for s in sources if s['phase'] == 'supplement']
    new_ids = {r['id'] for l in LAYERS[:3] for r in final[l]} - {r['id'] for l in LAYERS[:3] for r in first[l]}
    coverage = json.loads((processed / 'coverage_review.json').read_text())
    coverage_limits = coverage['limitations']
    coverage_complete = coverage['complete']
    denominator_complete = coverage.get('denominator_complete', coverage_complete)
    permitted = coverage_complete and denominator_complete and gate3['reaches_threshold']
    reason = (None if permitted else 'evidence_below_thresholds' if denominator_complete else
              'coverage_incomplete_below_verified_thresholds' if not gate3['reaches_threshold'] else
              'coverage_incomplete_pending_independent_audit')
    decision = {
        'schema_version': 1, 'run_id': output.parent.name, 'counts_are': 'reviewed_counts' if denominator_complete else 'verified_lower_bounds',
        'coverage_execution_complete_for_documented_scope': coverage_complete,
        'first': {'status': coverage['first_status'], 'gate3': first_counts, 'seed_counts': first_gates,
                  'source_statuses': {s: n for (p, s), n in source_status.items() if p == 'first'}},
        'supplement': {'triggered': first_counts['pairs'] < 15,
                       'status': coverage['supplement_status'] if supplement else 'not_recorded',
                       'families': ['F1', 'F2', 'F3'] if first_counts['pairs'] < 15 else [],
                       'selection_basis': 'Frozen protocol priority among families with tied confirmed minimal pair counts',
                       'first_observed_family_pairs': {f'F{i}': 0 for i in range(1, 7)} if not first_counts['pairs'] else None,
                       'queries_and_assets': [s['id'] for s in supplement],
                       'distinct_xml_articles': len(supplement_papers),
                       'new_xml_articles': sorted(supplement_papers - first_papers),
                       'duplicate_xml_articles': sorted(supplement_papers & first_papers),
                       'new_qualified_record_ids': sorted(new_ids),
                       'source_statuses': {s: n for (p, s), n in source_status.items() if p == 'supplement'}},
        'formal_core_ids': [r['seed_id'] for r in gate12 if r['formal_core']],
        'chemical_branch_eligible_ids': [r['seed_id'] for r in gate12 if r['gate1']],
        'anchor_only_ids': [r['seed_id'] for r in gate12 if r['gate2'] and not r['gate1']],
        'gate3': gate3, 'training_permitted': permitted, 'stop_reason': reason,
        'coverage_limitations': coverage_limits,
        'qualified_paths': {l: f'qualified_{l.lower()}.jsonl' for l in LAYERS},
        'thresholds': {'gate1': {'analogs': 50, 'axes': 3, 'records': 200, 'negative_fraction': [.15, .85]},
                       'gate2': {'axes': 3, 'studies_or_assays': 2, 'points': 10, 'pairs': 2,
                                 'required_any_axis': sorted(DIRECT_AXES)}, 'gate3': GATE_LIMITS},
    }
    write_lines(processed / 'chembl_candidates.jsonl', chembl)
    write_lines(processed / 'pubchem_candidates.jsonl', pubchem)
    write_lines(output / 'pubchem_deposits.jsonl', deposits)
    write_lines(processed / 'chembl_structures.jsonl', ({'chembl_id': k, **v} for k, v in sorted(structures.items())))
    write_lines(output / 'article_index.jsonl', papers)
    write_lines(output / 'public_qc_ledger.jsonl', (r['qc'] for r in candidates))
    write_lines(output / 'excluded_records.jsonl', [*excluded, *source_dispositions, *(
        {'id': r['id'], 'source': r['source'], 'reason': 'strict_qc', 'checks': r['qc']['checks']}
        for r in candidates if not r['qc']['qualified'])])
    mirrors = [{'layer': 'D1', 'reason': 'byte_identical_primary_asset',
                'scope': 'all deposited result tags and points retained by the local replay',
                'original_key': 'pubchem:AID651757',
                'kept': str(local / 'primary/aid651757.csv'), 'external': d['source']}
               for d in deposits if d['deduplication']]
    write_lines(output / 'dedup_relations.jsonl', duplicates + mirrors + mirror_links)
    for layer in LAYERS:
        rows = final[layer] if layer != 'D4' else jsonl(local / 'qualified_d4.jsonl')
        write_lines(output / f'qualified_{layer.lower()}.jsonl', rows)
    save(output / 'gate_decision.json', decision)
    save(output / 'analog_coverage.json', {
        'cluster_rule': 'same frozen family plus direct chiral Morgan2/2048 Tanimoto >=0.40 to the named seed; no chaining.',
        'scaffold_rule': 'shared nonempty Bemis–Murcko supports D1 candidate review only at similarity below 0.40.',
        'seeds': gate12,
    })
    save(output / 'supplement_log.json', {
        **decision['supplement'], 'first': first_counts, 'final': gate3,
        'reconciled_groups_before_supplement': len(first_duplicates),
        'reconciled_groups_after_supplement': len(duplicates),
        'study_reviews': [r for r in source_dispositions if r.get('phase') == 'supplement'],
    })
    article_assets = {p['source']['id'] for p in papers}
    reviewed_assets = Counter(e['asset'] for r in source_dispositions for e in r.get('evidence', []))
    activity_scope = Counter(r['source']['evidence']['id'] for r in chembl)
    activity_exclusions = Counter(r['source']['evidence']['id'] for r in excluded)
    literature_counts = Counter()
    if (processed / 'public_literature_bibliography.jsonl').exists():
        for record in jsonl(processed / 'public_literature_bibliography.jsonl'):
            for ids in record['query_ids'].values():
                literature_counts.update(ids)
    deposit_counts = {r['source']['id']: r['counts'] for r in deposits}
    fields = ('id', 'phase', 'layer', 'database', 'scope', 'kind', 'query', 'url', 'status', 'total', 'returned',
              'next', 'asset', 'sha256', 'attempts', 'actual_review', 'review_unit', 'record_excluded',
              'structure_new_parsed', 'structure_duplicate_return', 'structure_unparsed', 'structure_new_unparsed',
              'deposit_metadata_rows', 'deposit_rows', 'deposit_with_cid_and_sid', 'deposit_missing_cid_or_sid', 'metadata')
    coverage_rows = []
    for source in sources:
        sid = source['id']
        structs = structure_reviews[sid]
        deposit = deposit_counts.get(sid, {})
        if structs:
            reviewed, unit, rejected = structs['read'], 'returned_structure_entries', structs['unparsed']
        elif sid in deposit_counts:
            reviewed, unit, rejected = (deposit.get('deposit_rows', 0), 'deposit_data_rows',
                                        deposit.get('missing_structure_or_sid', 0))
        elif sid in activity_scope or sid in activity_exclusions:
            reviewed, unit, rejected = (activity_scope[sid] + activity_exclusions[sid],
                                        'original_activity_rows', activity_exclusions[sid])
        else:
            reviewed = literature_counts[sid] or reviewed_assets[source.get('asset')] or int(sid in article_assets)
            unit = ('bibliographic_records' if literature_counts[sid] else
                    'source_assets' if reviewed else 'unreviewed_or_discovery_only')
            rejected = None
        coverage_rows.append({**source, 'actual_review': reviewed, 'review_unit': unit, 'record_excluded': rejected,
            'structure_new_parsed': structs['new_parsed'] if structs else None,
            'structure_duplicate_return': structs['duplicate_return'] if structs else None,
            'structure_unparsed': structs['unparsed'] if structs else None,
            'structure_new_unparsed': structs['unparsed'] - structs['duplicate_unparsed'] if structs else None,
            'deposit_metadata_rows': deposit.get('metadata_rows'),
            'deposit_rows': deposit.get('deposit_rows'),
            'deposit_with_cid_and_sid': deposit.get('submissions'),
            'deposit_missing_cid_or_sid': deposit.get('missing_structure_or_sid')})
    write_table(output / 'source_coverage.tsv', ({k: s.get(k) for k in fields} for s in coverage_rows), fields)
    summary = [{'layer': l, 'local_candidates': baseline['counts'][l]['candidates'],
                'public_record_candidates': sum(r['layer'] == l for r in candidates),
                'first_qualified': len(first[l]) if l != 'D4' else baseline['counts'][l].get('panel_qualified', 0),
                'final_qualified': len(final[l]) if l != 'D4' else baseline['counts'][l].get('panel_qualified', 0)}
               for l in LAYERS]
    write_table(output / 'layer_summary.tsv', summary, tuple(summary[0]))
    detail_fields = ('seed_id', 'name', 'inchikey', 'family', 'analogs', 'd1_records', 'd1_axes',
                     'negative_reads', 'unknown_reads', 'unknown_fraction', 'possible_negative_fraction',
                     'negative_fraction_status', 'd2_points', 'd2_axes', 'd2_independent_sources',
                     'd3_qualified_pair_keys', 'gate1', 'gate2', 'formal_core')
    write_table(output / 'audit_summary.tsv',
                ({key: row[key] for key in detail_fields} for row in gate12), detail_fields)
    save(output / 'source_statuses.json', [{'phase': p, 'layer': l, 'database': d, 'status': s, 'count': n}
                                            for (p, l, d, s), n in sorted(source_kind.items())])
    candidate_names = ['audit_summary.tsv', 'analog_coverage.json', 'gate_decision.json', 'source_coverage.tsv',
                       'supplement_log.json', *(f'qualified_{l.lower()}.jsonl' for l in LAYERS)]
    optional_name = 'audit_review.md'
    if (output / optional_name).exists():
        candidate_names.append(optional_name)
    proposed = [{'source_run': str(output.parent), 'candidate': k,
                 'sha256': sha(output / k), 'state': 'candidate_pending_independent_acceptance',
                 'proposed_result': f'results/核心单体药对多级监督验证/{k}',
                 'use': 'scripts/monomer_pair_audit.py verify-public'} for k in candidate_names]
    save(output / 'candidate_publication.json', {'entries': proposed, 'published': False,
         'dependent_acceptance': 'B001-T002 independent assessment pending',
         'retention': 'Preserve all raw responses, failed transport evidence, local audit, curated candidates and review.'})
    return decision, summary


def paths_for_manifest(root, raw, processed, output):
    code = [output / 'build-literature-evidence.py', output / 'screen-public-literature.py', Path(__file__), Path(__file__).with_name('audit.py'), Path(__file__).with_name('qc_gate.py'),
            Path(__file__).with_name('identity.py'), Path(__file__).with_name('endpoint_identity.py'),
            root / 'scripts' / 'monomer_pair_gates.py', root / 'scripts' / 'monomer_pair_public.py',
            root / 'scripts' / 'monomer_pair_audit.py', output / 'local/code_snapshot/monomer_pair_audit.py',
            output / 'local/code_snapshot/audit.py']
    upstream = [output / 'local' / name for name in ['input_manifest.json', 'seeds.tsv', 'molecules.tsv',
                'candidates.jsonl', 'qc_ledger.jsonl', 'source_dispositions.jsonl', 'source_coverage.tsv',
                'd4_summary.json', 'd4_conditions.jsonl', *(f'qualified_{l.lower()}.jsonl' for l in LAYERS)]]
    outputs = ['pubchem_deposits.jsonl', 'article_index.jsonl', 'public_qc_ledger.jsonl', 'excluded_records.jsonl', 'dedup_relations.jsonl',
               *(f'qualified_{l.lower()}.jsonl' for l in LAYERS), 'gate_decision.json', 'analog_coverage.json',
               'supplement_log.json', 'source_coverage.tsv', 'audit_summary.tsv', 'layer_summary.tsv', 'source_statuses.json',
               'candidate_publication.json']
    if (output / 'audit_review.md').exists():
        outputs.append('audit_review.md')
    return {'code': [p for p in code if p.is_file()], 'upstream': upstream, 'public_raw': sorted(p for p in raw.iterdir() if p.is_file()),
            'processed': sorted(p for p in processed.iterdir() if p.is_file()),
            'outputs': [output / f for f in outputs]}


def build(root, raw, processed, output):
    decision, summary = assemble(root, raw, processed, output)
    inputs = paths_for_manifest(root, raw, processed, output)
    save(output / 'manifest.json', {'version': 1, 'run_id': output.parent.name,
         'records': {k: [{'path': str(p.resolve()), 'sha256': sha(p)} for p in v] for k, v in inputs.items()}})
    return {'permission': decision['training_permitted'], 'gate3': decision['gate3'], 'summary': summary}


def verify(root, raw, processed, output):
    from .legacy_qc_provenance import manifest_digest, matches_code

    path = output / 'manifest.json'
    digest = manifest_digest(path, root, sha, local=False)
    manifest = json.loads(path.read_text())
    replay_paths = {'public_raw': raw, 'processed': processed, 'outputs': output,
                    'upstream': output / 'local'}
    for group, records in manifest['records'].items():
        for r in records:
            original = Path(r['path'])
            expected = r['sha256']
            if sha(original) != expected and not (
                    group == 'code' and matches_code(original, expected, root, digest, sha, local=False)):
                raise ValueError(f"{group} fingerprint mismatch: {original}")
            if group in replay_paths:
                actual = replay_paths[group] / original.name
                if actual != original and sha(actual) != expected:
                    raise ValueError(f"{group} fingerprint mismatch: {actual}")
    sources = source_records(raw)
    local = output / 'local'
    seeds, molecules = catalog(local, raw)
    raw_ledger = jsonl(output / 'public_qc_ledger.jsonl')
    public = [*jsonl(processed / 'chembl_candidates.jsonl'), *jsonl(processed / 'pubchem_candidates.jsonl')]
    if (processed / 'literature_candidates.jsonl').is_file():
        public.extend(jsonl(processed / 'literature_candidates.jsonl'))
    replay = []
    for source, stored in zip(public, raw_ledger, strict=True):
        qc = evaluate(source)
        if qc != stored:
            raise ValueError(f"QC mismatch: {source['id']}")
        replay.append({**source, 'phase': source.get('phase', 'first'), 'qc': qc})
    decision = json.loads((output / 'gate_decision.json').read_text())
    _, _, g12_first, g3_first = phase_replay(local, replay, 'first', seeds, molecules)
    qualified, relations, gate12, gate3 = phase_replay(local, replay, 'final', seeds, molecules)
    if (dump(g3_first) != dump(decision['first']['gate3']) or dump(g12_first) != dump(decision['first']['seed_counts'])
            or dump(gate3) != dump(decision['gate3'])
            or dump(gate12) != dump(json.loads((output / 'analog_coverage.json').read_text())['seeds'])):
        raise ValueError('Frozen gate denominators do not reproduce')
    for layer in LAYERS[:3]:
        if dump(qualified[layer]) != dump(list(jsonl(output / decision['qualified_paths'][layer]))):
            raise ValueError(f'{layer} qualifications do not reproduce')
    if sha(local / 'qualified_d4.jsonl') != sha(output / decision['qualified_paths']['D4']):
        raise ValueError('D4 drift from independently accepted local run')
    all_links = list(jsonl(output / 'dedup_relations.jsonl'))
    recorded = [r for r in all_links if r['reason'] in {'same_original_measurement', 'unresolved_conflict'}]
    replayed_mirrors = original_assay_mirror(
        list(jsonl(processed / 'chembl_candidates.jsonl')), list(jsonl(processed / 'pubchem_candidates.jsonl')))
    cross_reason = {'explicit_chEMBL_depositor_and_identical_value', 'same_deposit_original_and_standardized_column',
                    'ambiguous_cross_database_original_key'}
    if dump(replayed_mirrors) != dump([r for r in all_links if r['reason'] in cross_reason]):
        raise ValueError('Cross-source measurement mirror ledger does not reproduce')
    for row in all_links:
        if row['reason'] == 'byte_identical_primary_asset' and sha(Path(row['kept'])) != row['external']['sha256']:
            raise ValueError('Frozen PubChem primary mirror no longer matches')
    if dump(relations) != dump(recorded):
        raise ValueError('Deduplication ledger does not reproduce')
    coverage = json.loads((processed / 'coverage_review.json').read_text())
    permitted = (coverage['complete'] and coverage.get('denominator_complete', coverage['complete'])
                 and gate3['reaches_threshold'])
    if decision['training_permitted'] != permitted:
        raise ValueError('Formal training permission differs from the reviewed coverage and gate denominators')
    return {'verified_sources': len(sources), 'replayed_public_qc': len(replay), 'gate3': gate3,
            'permission': permitted}
