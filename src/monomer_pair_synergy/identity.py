"""Preserve analytical identities independently of their roles in the formula."""

import re

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

PARAMETERS = {"algorithm": "Morgan bit vector", "radius": 2, "n_bits": 2048,
              "include_chirality": True, "use_bond_types": True, "count_simulation": False}
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
UNCHARGE = rdMolStandardize.Uncharger()
FAMILIES = {
    "F1": ("Chlorogenic acid", "trans-Caffeic acid", "trans-Ferulic acid", "Rosmarinic acid",
           "Protocatechuic acid", "Vanillic acid", "Gallic acid"),
    "F2": ("Quercetin", "Isoquercitrin", "Isorhamnetin", "Luteolin", "Kaempferol", "Apigenin",
           "Liquiritin", "(E)-Isoliquiritigenin", "Rutin"),
    "F3": ("Glycyrrhizin", "18β-Glycyrrhetinic acid"),
    "F4": ("Imperatorin", "Isoimperatorin", "Scoparone", "Xanthotoxin"),
    "F5": ("Paeonol", "Vanillin"),
    "F6": ("Catalpol", "Acteoside"),
}
BENCHMARK_FAMILIES = {"epi": "F2", "egcg": "F2", "genistein": "F2", "baicalein": "F2",
                      "nobiletin": "F2", "nar": "F2", "hes": "F2", "p3g": "F2", "c3g": "F2",
                      "apocynin": "F5"}
NATURAL_REAGENTS = set(BENCHMARK_FAMILIES) | {
    "6-shogaol", "andrographolide", "beta-eudesmol", "capsaicin", "cryptotanshinone",
    "decanoic-acid", "dihydrotanshinone-i", "eucalyptol", "menthol", "rotenone",
    "tanshinone-i", "tanshinone-iia", "wortmannin",
}
CURRENT_HERBS = {"生地黄", "金银花", "茵陈", "蒲公英", "牡丹皮", "沙棘", "白芷", "砂仁", "甘草"}
ALIASES = {
    "Liquiritin": ["甘草素（冻结方案原文，中文误指）", "甘草苷"],
    "Liquiritigenin": ["甘草素", "(2S)-Liquiritigenin"],
    "(E)-Isoliquiritigenin": ["Isoliquiritigenin", "异甘草素"],
    "Kaempferol": ["山柰酚"],
    "Bornyl acetate": ["乙酸龙脑酯"],
    "Paeonol": ["丹皮酚"],
    "Scoparone": ["滨蒿内酯"],
    "18β-Glycyrrhetinic acid": ["18β-甘草次酸"],
}


def name_key(name):
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", name.casefold())


def structure(smiles):
    if not smiles:
        return {}
    raw = Chem.MolFromSmiles(smiles)
    if raw is None:
        return {}
    fragments = sorted(Chem.GetMolFrags(raw, asMols=True), key=lambda mol: (
        -sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms()), -mol.GetNumHeavyAtoms(),
        Chem.MolToSmiles(mol)))
    parent = UNCHARGE.uncharge(fragments[0])
    return {"inchikey": Chem.MolToInchiKey(parent), "smiles": Chem.MolToSmiles(parent),
            "raw_inchikey": Chem.MolToInchiKey(raw), "raw_smiles": Chem.MolToSmiles(raw),
            "removed_fragments": [Chem.MolToSmiles(m) for m in fragments[1:]],
            "parent_mw": Descriptors.MolWt(parent), "raw_structure_mw": Descriptors.MolWt(raw),
            "scaffold": MurckoScaffoldSmiles(mol=parent, includeChirality=False),
            "fingerprint_on_bits": list(FINGERPRINT.GetFingerprint(parent).GetOnBits())}


def bit_vector(bits):
    vector = DataStructs.ExplicitBitVect(2048)
    vector.SetBitsFromList(bits)
    return vector


def near_neighbors(molecules, seed_rows):
    seeds = [(seed, bit_vector(molecules[seed["inchikey"]]["fingerprint_on_bits"]))
             for seed in seed_rows if seed["inchikey"]]
    for parent in molecules.values():
        vector = bit_vector(parent["fingerprint_on_bits"])
        similarities = DataStructs.BulkTanimotoSimilarity(vector, [v for _, v in seeds])
        edges = []
        for (seed, _), score in zip(seeds, similarities):
            scaffold = molecules[seed["inchikey"]]["scaffold"]
            shared = bool(scaffold and parent["scaffold"] == scaffold)
            if not (score >= .4 or shared):
                continue
            family = seed["family"]
            self_match = parent["inchikey"] == seed["inchikey"]
            edges.append({"seed_id": seed["id"], "seed_inchikey": seed["inchikey"],
                          "tanimoto": score, "shared_scaffold": shared, "family": family,
                          "self": self_match, "core_neighbor": score >= .5 and not self_match,
                          "gate1_neighbor": (not self_match and score >= .4 and bool(family)
                                             and family in parent["families"])})
        parent["near_seeds"] = edges


def catalogs(registry, source_rows, archive, history_materials, oral, extra_structures, formula):
    molecules = {}
    seeds = []
    material_by_id = {}

    def add(s, source, family=None, natural=False):
        key = s["inchikey"]
        row = molecules.setdefault(key, {**s, "evidence": [], "families": [], "natural": False})
        row["evidence"].append(source)
        if family and family not in row["families"]:
            row["families"].append(family)
        row["natural"] |= natural

    planned = {name: family for family, names in FAMILIES.items() for name in names}
    planned.update({"Bornyl acetate": None, "Liquiritigenin": "F2"})
    roles = {row["source_id"]: row for row in source_rows}
    selected = [row for row in registry if row["inclusion"] == "selected"]
    assert len(selected) == 25
    for entry in selected:
        name = entry["name"]
        s = structure(entry["isomeric_smiles"])
        if s.get("inchikey") != entry["inchikey"]:
            raise ValueError(f"Frozen structure mismatch for {entry['compound_id']}")
        family = planned.pop(name, None)
        herbs = [herb.strip() for herb in entry["herbs"].split(";")]
        current = [h for h in herbs if h in CURRENT_HERBS and h in formula]
        proof = {"registry": entry, "source_records": [roles[x] for x in entry["source_id"].split(";") if x in roles]}
        identities = (["raw_prototype"] if current else [])
        if name == "Quercetin" and oral:
            identities.append("oral_verified_product")
            proof["oral_conversion"] = oral
        add(s, proof, family, True)
        seed = {"id": entry["compound_id"], "name": name, "family": family, "inchikey": s["inchikey"],
                "aliases": list(dict.fromkeys([a.strip() for a in entry["aliases"].split(";") if a.strip()]
                                              + ALIASES.get(name, []))),
                "herbs": herbs, "current_herbs": current, "identity_roles": identities,
                "reason": "verified_for_identity_audit" if family and identities else
                          "current_herb_or_F1_to_F6_membership_unconfirmed", "evidence": proof}
        seeds.append(seed)
        for member_id in entry["snapshot_member_ids"].split(";"):
            if member_id:
                material_by_id[member_id.strip()] = {**s, "evidence": proof, "identity_status": "verified",
                    "family": family, "natural": True}
    for name, family in planned.items():
        extra = extra_structures.get(name, {})
        if extra:
            add(extra["structure"], extra["evidence"], family, True)
        seeds.append({"id": "PLAN-" + name_key(name), "name": name, "family": family,
                      "inchikey": extra.get("structure", {}).get("inchikey"),
                      "aliases": ALIASES.get(name, []), "herbs": [], "current_herbs": [],
                      "identity_roles": [],
                      "reason": "separately_track_aglycone_and_glycoside" if name == "Liquiritigenin" else
                                "frozen_plan_candidate_no_verified_formula_material",
                      "evidence": extra.get("evidence")})
    for row in archive:
        if any(row["fingerprint_parameters"].get(k) != v for k, v in PARAMETERS.items()):
            raise ValueError("Incompatible archived fingerprint parameters")
        s = structure(row["standardized_smiles"])
        if s.get("inchikey") != row["inchikey"] or s.get("fingerprint_on_bits") != row["fingerprint_on_bits"]:
            raise ValueError(f"Archived structure or fingerprint mismatch {row['inchikey']}")
        add(s, {"fingerprint_archive": row["sources"]})
    for row in history_materials:
        registry = row["registry"]
        s = structure(registry.get("fingerprint_input_smiles"))
        identity = registry.get("status")
        evidence = {"historical_material_id": row["id"], "actual_material_evidence": row["material_evidence"],
                    "structure_decision": registry, "interpretation": row["interpretation"]}
        family = BENCHMARK_FAMILIES.get(row["member_id"])
        natural = row["member_id"] in NATURAL_REAGENTS
        if s and identity == "structure_verified":
            add(s, evidence, family, natural)
        material_by_id[row["member_id"]] = {
            **s, "identity_status": ("verified" if s and identity == "structure_verified" else
                                   "excluded" if row["actual_investigated_type"] == "extract" else "hold"),
            "evidence": evidence, "family": family, "natural": natural,
            "identity_roles": ["pathway_benchmark_partner"] if family and s and identity == "structure_verified" else [],
        }
    near_neighbors(molecules, seeds)
    return seeds, molecules, material_by_id
