from pathlib import Path
import json
import numpy as np
import torch


def load_navigation_config(file_path):
    with open(file_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def get_required_mapping(config, section, key):
    mapping = config[section]
    if key not in mapping:
        raise KeyError(f"Missing {key} in {section}")
    return mapping[key]


def collect_configured_labels(config):
    return sorted(int(label_id) for label_id in config.get("label_rules", {}).keys())


def build_lookup_table(config, lookup_key, label_values=None):
    ignore_index = int(config.get("ignore_index", 255))
    defaults = config.get("defaults", {})
    label_rules = config.get("label_rules", {})

    configured_labels = collect_configured_labels(config)
    observed_labels = [int(value) for value in (label_values or [])]
    max_label = max(configured_labels + observed_labels + [ignore_index, 0])

    if lookup_key == "cost":
        default_value = int(defaults.get("cost", ignore_index))
        lookup = torch.full((max_label + 1,), fill_value=default_value, dtype=torch.long)
    else:
        section = "nav_class_ids" if lookup_key == "nav_class" else "risk_level_ids"
        default_name = defaults.get(lookup_key, "unknown")
        default_value = int(get_required_mapping(config, section, default_name))
        lookup = torch.full((max_label + 1,), fill_value=default_value, dtype=torch.long)

    for raw_label_text, rule in label_rules.items():
        raw_label = int(raw_label_text)
        if lookup_key == "cost":
            mapped_value = int(rule.get("cost", default_value))
        else:
            section = "nav_class_ids" if lookup_key == "nav_class" else "risk_level_ids"
            mapped_name = rule.get(lookup_key, defaults.get(lookup_key, "unknown"))
            mapped_value = int(get_required_mapping(config, section, mapped_name))
        lookup[raw_label] = mapped_value

    return lookup


def build_navigation_lookups(config, label_values=None):
    return {
        "nav_class": build_lookup_table(config, "nav_class", label_values=label_values),
        "risk_level": build_lookup_table(config, "risk_level", label_values=label_values),
        "cost": build_lookup_table(config, "cost", label_values=label_values),
    }


def apply_lookup(mask, lookup, fallback_value):
    if isinstance(mask, np.ndarray):
        tensor_mask = torch.from_numpy(mask.astype(np.int64, copy=False))
        mapped = apply_lookup(tensor_mask, lookup, fallback_value)
        return mapped.numpy()

    mapped = torch.full_like(mask, fill_value=int(fallback_value), dtype=torch.long)
    valid = (mask >= 0) & (mask < len(lookup))
    if torch.any(valid):
        mapped[valid] = lookup[mask[valid]]
    return mapped


def get_binary_traversable_map(nav_class_map, config):
    """Build the binary traversable mask (1 = drivable, 0 = obstacle, 255 = ignore).

    Accepts either a numpy array or a torch tensor and returns the same kind, so
    callers on both the offline (numpy) and tensor paths work unchanged.
    """
    traversable_id = int(config["nav_class_ids"]["traversable"])
    risky_id = int(config["nav_class_ids"]["risky"])
    unknown_id = int(config["nav_class_ids"].get("unknown", -1))

    if torch.is_tensor(nav_class_map):
        binary = torch.zeros_like(nav_class_map, dtype=torch.long)
        binary[(nav_class_map == traversable_id) | (nav_class_map == risky_id)] = 1
        if unknown_id >= 0:
            binary[nav_class_map == unknown_id] = 255
        return binary

    classes = np.asarray(nav_class_map)
    binary = np.zeros(classes.shape, dtype=np.uint8)
    binary[(classes == traversable_id) | (classes == risky_id)] = 1
    if unknown_id >= 0:
        binary[classes == unknown_id] = 255
    return binary


def summarize_label_coverage(label_values, config):
    configured = set(collect_configured_labels(config))
    observed = {int(value) for value in label_values}
    missing = sorted(observed - configured)
    covered = sorted(observed & configured)
    return {
        "observed_label_values": sorted(observed),
        "covered_label_values": covered,
        "missing_label_values": missing,
    }


def save_json(file_path, payload):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
