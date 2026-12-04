"""Identify the measured target before counting independent D4 endpoints."""

from collections import defaultdict
import gzip
import re
import unicodedata

from .identity import name_key

POLICY_VERSION = "1.0.0"
# Portable terms used by the P9 specification, the frozen panels, and standard source labels.
SYMBOLS = frozenset("""
AGER C3 CASP1 CCL2 CCL5 CCL7 CCL20 CCR2 CD14 CD38 CD44 CD58 CD80 CD83 CD86
CRP CSF1 CSF2 CSF3 CXCL1 CXCL2 CXCL3 CXCL5 CXCL6 CXCL8 CXCL9 CXCL10 CXCL11
HMOX1 HMGB1 IFNA1 IFNB1 IFNG IL1A IL1B IL2 IL4 IL6 IL10 IL12A IL12B IL13 IL17A
IL17F IL18 IL22 IL23A IRAK2 IRF1 IRF7 IRF9 LTA MAPK1 MAPK3 MAPK14 MIF MYD88
NFE2L2 NFKB1 NFKB2 NFKBIA NFKBIE NFKBIZ NLRP3 NOS2 PTGS2 RELA RIPK2
SOCS1 SOCS3 STAT1 STAT3 TGFB1 TLR2 TLR4 TNF TNFAIP3
""".lower().split())

ALIASES = {
    "tnf": ("TNF alpha", "TNFA", "TNFSF2", "tumor necrosis factor", "tumor necrosis factor alpha",
            "tumour necrosis factor", "tumour necrosis factor alpha", "cachectin", "cachexin"),
    "lta": ("TNF beta", "lymphotoxin alpha", "tumor necrosis factor beta", "tumour necrosis factor beta"),
    "il1a": ("interleukin 1 alpha", "IL1 alpha"),
    "il1b": ("interleukin 1 beta", "IL1 beta"),
    "cxcl8": ("IL8", "interleukin 8"),
    "ccl2": ("MCP1", "monocyte chemoattractant protein 1", "monocyte chemotactic protein 1"),
    "cxcl1": ("GRO alpha", "growth regulated oncogene alpha"),
    "cxcl10": ("IP10", "interferon gamma induced protein 10"),
    "ifng": ("IFN gamma", "interferon gamma"),
    "ifnb1": ("IFN beta", "interferon beta"),
    "csf1": ("M CSF", "macrophage colony stimulating factor"),
    "csf2": ("GM CSF", "granulocyte macrophage colony stimulating factor"),
    "csf3": ("G CSF", "granulocyte colony stimulating factor"),
    "nos2": ("iNOS", "inducible nitric oxide synthase", "nitric oxide synthase 2"),
    "ptgs2": ("COX2", "cyclooxygenase 2", "prostaglandin endoperoxide synthase 2"),
    "nfe2l2": ("NRF2", "nuclear factor erythroid 2 related factor 2"),
    "il17a": ("IL17",),
    "casp1": ("caspase 1", "interleukin 1 beta converting enzyme"),
    "rela": ("NF kB p65", "p65", "NFKB3", "RELA proto-oncogene NF-kB subunit"),
    "crp": ("C reactive protein", "C reactive"),
    "mif": ("macrophage migration inhibitory factor",),
    "hmgb1": ("high mobility group box 1",),
    "pge2": ("prostaglandin E2",),
    "mapk1": ("ERK2",),
    "mapk3": ("ERK1",),
    "mapk14": ("p38 alpha",),
    "tgfb1": ("TGF beta 1", "transforming growth factor beta 1"),
}
NON_GENE_ANALYTES = frozenset({"pge2", "ros", "no", "nitricoxide", "nitrite", "orac", "malondialdehyde"})

_CHARACTERS = str.maketrans({"α": "alpha", "β": "beta", "γ": "gamma", "κ": "k",
                            "‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"})
_PROTEIN_FORM = re.compile(r"^(?:secreted|colonic|intracellular|extracellular|soluble|total)\s+", re.I)
_READOUT_SUFFIX = re.compile(
    r"\s+(?:(?:protein|mrna|rna|transcript)(?:\s+(?:secretion|release|expression|abundance|levels?|"
    r"concentration|in tissue homogenate))?|(?:secretion|release|expression|abundance|concentration|levels?)|"
    r"enzyme activity(?: in supernatant)?)$", re.I)
_PHOSPHOSITE = re.compile(
    r"^(.+?)\s+(?:p?(?:ser(?:ine)?|thr(?:eonine)?|tyr(?:osine)?|[STY])\s*\d+)\s+"
    r"(?:single-phosphorylated species|phosphorylation|antibody signal)$", re.I)


def normalized_text(value):
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().translate(_CHARACTERS)
    text = re.sub(r"\binterleukin[\s_-]*(?=\d)", "il-", text)
    text = re.sub(r"\bc[- ]*x[- ]*c motif chemokine ligand\s+(?=\d)", "cxcl", text)
    return re.sub(r"\bc[- ]*c motif chemokine ligand\s+(?=\d)", "ccl", text).strip()


def analyte_key(value):
    return name_key(normalized_text(value))


class EndpointRegistry:
    def __init__(self, hgnc_rows=(), ensembl_path=None):
        self.labels = defaultdict(set)
        self.identifiers = defaultdict(set)
        for gene in SYMBOLS:
            self.labels[gene].add(gene)
        for gene, aliases in ALIASES.items():
            self.labels[gene].add(gene)
            for alias in aliases:
                self.labels[analyte_key(alias)].add(gene)
        for gene in NON_GENE_ANALYTES:
            self.labels[gene].add(gene)
        if ensembl_path:
            with gzip.open(ensembl_path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) != 9 or cols[2] != "gene" or 'gene_biotype "protein_coding"' not in cols[8]:
                        continue
                    values = dict(re.findall(r'(gene_id|gene_name) "([^"]+)"', cols[8]))
                    if not values.get("gene_id") or not values.get("gene_name"):
                        continue
                    key = analyte_key(values["gene_name"])
                    genes = self.labels.get(key)
                    canonical = next(iter(genes)) if genes and len(genes) == 1 else key
                    self.labels[key].add(canonical)
                    self.identifiers[values["gene_id"].upper()].add(canonical)
        for row in hgnc_rows:
            gene = analyte_key(row["symbol"])
            # Exact approved symbol has priority over less specific historical aliases.
            self.labels[gene] = {gene}
            for value in (row["hgnc_id"], row["ensembl_gene_id"], *row["uniprot_ids"].split("|")):
                if value:
                    self.identifiers[value.upper()].add(gene)
            for value in (row["name"], *row["alias_symbol"].split("|"), *row["prev_symbol"].split("|")):
                key = analyte_key(value)
                if key and len(key) >= 4:
                    self.labels[key].add(gene)

    def label_evidence(self, label):
        if not label:
            return set(), False
        direct = self.labels.get(analyte_key(label), set())
        if direct:
            return direct, len(direct) == 1
        text = normalized_text(label)
        text = re.sub(r"\s+\((?:cell lysate|culture supernatant|tissue homogenate)\)$", "", text)
        text = _READOUT_SUFFIX.sub("", _PROTEIN_FORM.sub("", text)).strip()
        precise_site = _PHOSPHOSITE.fullmatch(text)
        if precise_site:
            text = precise_site.group(1)
        direct = self.labels.get(analyte_key(text), set())
        if direct:
            return direct, len(direct) == 1
        if analyte_key(text) == "relap65":
            return {"rela"}, True
        parts = [part.strip() for part in re.split(r"[/()]|\s+aka\s+", text) if part.strip()]
        matches = [self.labels.get(analyte_key(part), set()) for part in parts]
        combined = set().union(*matches)
        return combined, bool(matches and all(len(genes) == 1 for genes in matches) and len(combined) == 1)

    def resolve(self, endpoint, reading):
        detail = reading.get("detail")
        if not isinstance(detail, dict):
            detail = {}
        declared = {}
        for field in ("gene_id", "ensembl_gene_id", "hgnc_id", "uniprot_id", "feature"):
            for item in (endpoint, detail):
                value = item.get(field)
                if isinstance(value, str):
                    key = value.strip().upper()
                    if key.startswith("ENSG"):
                        key = key.split(".", 1)[0]
                    matches = self.identifiers.get(key)
                    if matches:
                        declared[key] = matches
        identifiers = set().union(*declared.values())
        evidence = [self.label_evidence(endpoint.get(key)) for key in ("analyte", "name")]
        labels = set().union(*(genes for genes, _ in evidence))
        if len(identifiers | labels) == 1 and (identifiers or any(complete for _, complete in evidence)):
            return next(iter(identifiers | labels)), {
                "status": "confirmed", "basis": "source_gene_identifier" if identifiers else "recognized_analyte",
                "identifiers": sorted(declared)}
        if identifiers or labels:
            return None, {"status": "hold", "basis": "conflicting_analyte_identity",
                          "identifiers": sorted(declared), "candidate_genes": sorted(identifiers | labels)}
        return None, {"status": "hold", "basis": "independent_analyte_identity_unverified"}


DEFAULT_REGISTRY = EndpointRegistry()
