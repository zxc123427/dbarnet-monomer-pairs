"""Resource-closed leave-pair, leave-monomer and leave-study folds."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
from itertools import combinations

from .dataset import _json


STRATEGIES = ("split-1", "split-2", "split-3")


@dataclass(frozen=True)
class Fold:
    id: str
    strategy: str
    held: tuple
    seed: int
    train: tuple
    validation: tuple
    test: tuple
    scored: tuple
    excluded: dict
    blind_keys: tuple
    validation_molecules: tuple
    relations: tuple
    status: str
    reasons: tuple
    axis_unavailable: dict

    def state_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class SplitPlan:
    folds: tuple
    unavailable: dict
    study_support: dict = field(default_factory=dict)

    def state_dict(self):
        return {"folds": [fold.state_dict() for fold in self.folds],
                "unavailable": self.unavailable, "study_support": self.study_support}


def _pairs(row):
    return combinations(row.keys, 2) if row.layer in {"D3", "D4"} else ()


def _groups(rows, *, by_pair=False, by_single_molecule=False, by_study=False):
    """Union rows connected through a true resource or a declared split group."""
    parent = {row.id: row.id for row in rows}
    owners = defaultdict(list)

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        keys = list(row.resources)
        if by_pair:
            keys.extend(("unordered_pair", *pair) for pair in _pairs(row))
        if by_study:
            keys.append(("research_study", row.study))
        if by_single_molecule and row.layer in {"D1", "D2"}:
            keys.append(("validation_single_molecule", *row.keys))
        for key in keys:
            group = owners[key]
            if group:
                first, other = sorted((root(row.id), root(group[0])))
                parent[other] = first
            group.append(row.id)
    groups = defaultdict(list)
    for rid in sorted(parent):
        groups[root(rid)].append(rid)
    relations = tuple((key, tuple(sorted(set(ids)))) for key, ids in sorted(owners.items())
                      if len(set(ids)) > 1)
    return tuple(tuple(group) for group in groups.values()), relations


def _rank(seed, group):
    return hashlib.sha256(_json([seed, group]).encode()).hexdigest(), group


def _target(row, field):
    if field == "axis" and row.axis is not None:
        return "axis", row.axis
    return "endpoint", row.endpoint


def _validation(rows, seed, preserve_targets, target_field):
    groups, links = _groups(rows, by_pair=True, by_single_molecule=True)
    by_id = {row.id: row for row in rows}
    single_keys = [{by_id[rid].keys[0] for rid in group if by_id[rid].layer in {"D1", "D2"}}
                   for group in groups]
    combos = [sum(by_id[rid].layer == "D3" for rid in group) for group in groups]
    singles_left = sum(map(len, single_keys))
    combos_left = sum(combos)
    group_targets = [{_target(by_id[rid], target_field) for rid in group if by_id[rid].layer == "D3"}
                     for group in groups]
    available = Counter(name for names in group_targets for name in names if name in preserve_targets)

    def preserves_training(i):
        return all(available[target] > 1 for target in group_targets[i] & preserve_targets)

    target = max(1, round(singles_left * .15))
    chosen = set()
    total = 0
    ordered = sorted(range(len(groups)), key=lambda i: (bool(combos[i]), _rank(seed, groups[i])))
    for i in ordered:
        count = len(single_keys[i])
        if (count and singles_left - count > 0 and (not combos[i] or combos_left > combos[i])
                and (not total or abs(total + count - target) < abs(total - target))
                and preserves_training(i)):
            chosen.add(i)
            available.subtract(group_targets[i] & preserve_targets)
            total += count
            singles_left -= count
            combos_left -= combos[i]
    if not any(combos[i] for i in chosen):
        candidates = [i for i, count in enumerate(combos) if 0 < count < combos_left and i not in chosen
                      and (not single_keys[i] or len(single_keys[i]) < singles_left) and preserves_training(i)]
        if candidates:
            chosen.add(min(candidates, key=lambda i: (len(single_keys[i]), _rank(seed, groups[i]))))
    validation = {rid for i in chosen for rid in groups[i]}
    keys = set().union(*(single_keys[i] for i in chosen))
    return validation, tuple(sorted(keys)), links


def _fold(dataset, strategy, held, seed, allowed_targets=None):
    rows = tuple(dataset.observations.values())
    by_id = dataset.observations
    pairs = strategy == "split-1"
    groups, links = _groups(rows, by_pair=True)
    if pairs:
        direct = {row.id for row in rows if row.layer in {"D3", "D4"} and row.keys == held}
    elif strategy == "split-2":
        direct = {row.id for row in rows if held[0] in row.keys}
    else:
        direct = {row.id for row in rows if row.study == held[0]}
    blocked = {rid for group in groups if direct.intersection(group) for rid in group}
    test = blocked if pairs else direct
    quarantine = blocked - test
    excluded = {}
    if quarantine:
        resource_groups, _ = _groups(rows)
        resource_connected = {rid for group in resource_groups if direct.intersection(group) for rid in group}
        target_reason = ("to_heldout_monomer" if strategy == "split-2" else "across_heldout_study")
        excluded = {rid: f"{'resource' if rid in resource_connected else 'unordered_pair'}_linked_{target_reason}"
                    for rid in sorted(quarantine)}
    eligible_train = tuple(row for row in rows if row.id not in blocked)
    scored = {rid for rid in direct if by_id[rid].layer == "D3"
              and (allowed_targets is None or by_id[rid].endpoint in allowed_targets)}
    field = "endpoint" if strategy == "split-3" else "axis"
    validation, valid_keys, val_links = _validation(
        eligible_train, seed, {_target(by_id[rid], field) for rid in scored}, field)
    train = set(by_id) - blocked - validation
    train_channels = {_target(by_id[rid], field) for rid in train if by_id[rid].layer == "D3"}
    missing = {rid: "no_training_observation_for_test_axis_or_endpoint" for rid in sorted(scored)
               if _target(by_id[rid], field) not in train_channels}
    reasons = []
    if not scored:
        reasons.append("no_eligible_test_observations")
    if not train_channels:
        reasons.append("no_independent_training_combinations")
    elif scored and set(missing) == scored:
        reasons.append("no_evaluable_test_axis")
    if not valid_keys:
        reasons.append("no_independent_single_molecule_validation")
    if not any(by_id[rid].layer == "D3" for rid in validation):
        reasons.append("no_independent_combination_validation")
    if not any(by_id[rid].layer in {"D1", "D2"} for rid in train):
        reasons.append("no_independent_training_single_observations")
    fold_id = f"{strategy}-{hashlib.sha256(_json(held).encode()).hexdigest()[:16]}"
    blocking_reasons = {"no_eligible_test_observations", "no_independent_training_combinations",
                        "no_evaluable_test_axis"}
    return Fold(fold_id, strategy, held, seed, tuple(sorted(train)), tuple(sorted(validation)),
                tuple(sorted(test)), tuple(sorted(scored)), excluded,
                held if strategy == "split-2" else (), valid_keys,
                tuple(sorted(set(links) | set(val_links))),
                "unavailable" if blocking_reasons.intersection(reasons) else "ready",
                tuple(reasons), missing)


def _study_support(dataset):
    """Independent research groups for each D3 endpoint, using all observed resources."""
    groups, _ = _groups(tuple(dataset.observations.values()), by_study=True)
    by_endpoint = defaultdict(list)
    for group in groups:
        studies = defaultdict(set)
        for rid in group:
            row = dataset.observations[rid]
            if row.layer == "D3":
                studies[row.endpoint].add(row.study)
        for endpoint, names in studies.items():
            by_endpoint[endpoint].append(tuple(sorted(names)))
    return {name: tuple(sorted(groups)) for name, groups in sorted(by_endpoint.items())}


def make_splits(dataset, *, seed=0, strategies=STRATEGIES):
    """Return fold membership and applicability without reading labels or fitting."""
    if type(seed) is not int or any(name not in STRATEGIES for name in strategies):
        raise ValueError("invalid split seed or strategy")
    if not dataset.training_permitted:
        return SplitPlan((), {strategy: dataset.stop_reason or "training_gate_closed" for strategy in strategies})
    pairs = [row for row in dataset.observations.values() if row.layer == "D3"]
    folds, unavailable, support = [], {}, {}
    for strategy in strategies:
        if strategy == "split-1":
            held_groups = {row.keys for row in pairs}
            result = [_fold(dataset, strategy, held, seed) for held in sorted(held_groups)]
            reason = "no_qualified_unordered_pairs"
        elif strategy == "split-2":
            result = [_fold(dataset, strategy, (key,), seed) for key in dataset.core_keys]
            reason = "no_qualified_core_monomers"
        else:
            support = _study_support(dataset)
            targets = {name for name, groups in support.items() if len(groups) >= 3}
            eligible_studies = {study for name in targets for group in support[name] for study in group}
            result = [_fold(dataset, strategy, (study,), seed, targets) for study in sorted(eligible_studies)]
            reason = "fewer_than_three_independent_studies_for_any_endpoint"
        folds.extend(result)
        if not result:
            unavailable[strategy] = reason
        elif not any(fold.status == "ready" for fold in result):
            unavailable[strategy] = "all_folds_unavailable"
    return SplitPlan(tuple(folds), unavailable, support)


def verify_fold(dataset, fold):
    """Check canonical membership as well as an independent resource-side invariant."""
    if not dataset.training_permitted or fold.strategy not in STRATEGIES:
        raise ValueError("fold forbidden by gate or strategy")
    parts = [fold.train, fold.validation, fold.test, tuple(fold.excluded)]
    flat = [rid for part in parts for rid in part]
    if len(flat) != len(set(flat)) or set(flat) != set(dataset.observations):
        raise ValueError("fold observation partitions overlap, omit rows or contain unknown rows")
    resources = [set().union(*(set(dataset.observations[rid].resources) for rid in part))
                 for part in parts[:3]]
    if any(left & right for i, left in enumerate(resources) for right in resources[i + 1:]):
        raise ValueError("observation resources cross fold sides")
    pair_partitions = [{pair for rid in part for pair in _pairs(dataset.observations[rid])}
                       for part in parts[:3]]
    if any(left & right for i, left in enumerate(pair_partitions) for right in pair_partitions[i + 1:]):
        raise ValueError("unordered drug pairs cross fold sides")
    pairs = [row for row in dataset.observations.values() if row.layer == "D3"]
    targets = None
    if fold.strategy == "split-1":
        eligible = fold.held in {row.keys for row in pairs}
    elif fold.strategy == "split-2":
        eligible = fold.held in {(key,) for key in dataset.core_keys}
    else:
        support = _study_support(dataset)
        targets = {key for key, groups in support.items() if len(groups) >= 3}
        eligible = len(fold.held) == 1 and any(
            fold.held[0] in group for name in targets for group in support[name])
    if not eligible or _fold(dataset, fold.strategy, fold.held, fold.seed, targets) != fold:
        raise ValueError("fold differs from the canonical split definition")
    return True
