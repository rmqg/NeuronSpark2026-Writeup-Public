from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


EVENT_KEYS = [
    "goal_reached",
    "collision",
    "hazard",
    "box_on_goal",
    "key_collected",
    "portal_used",
]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_PRED_PATH = PACKAGE_ROOT / "submission" / "valid_results.json"


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                yield json.loads(line)


def split_path(data_dir: Path, split: str) -> Path:
    return data_dir / f"{split}.jsonl"


def read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data}


def rendered_entity_positions(rows: list[str]) -> dict[str, str]:
    positions = {}
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in {"A", "B", "O", "K"}:
                positions[ch] = f"{x},{y}"
    return positions


def score_predictions(data_dir: Path, split: str, pred_path: Path) -> int:
    predictions = read_predictions(pred_path)
    counters = Counter()
    per_event = Counter()
    per_event_total = Counter()
    entity_hit = Counter()
    entity_total = Counter()
    dynamic_cell_hit = 0
    dynamic_cell_total = 0
    terminal_confusion = Counter()
    dynamic_score_chars = {"A", "B", "O", "K", "D"}

    for row in read_jsonl(split_path(data_dir, split)):
        for query in row["queries"]:
            label = query.get("label")
            if not label:
                continue
            pred = predictions[query["query_id"]]
            counters["queries"] += 1
            if pred["final_grid"] == label["final_grid"]:
                counters["final_grid_exact"] += 1
            if pred["events"] == label["events"]:
                counters["event_vector_exact"] += 1
            if pred["event_timeline"] == label["event_timeline"]:
                counters["timeline_exact"] += 1
            if pred["event_order"] == label["event_order"]:
                counters["event_order_exact"] += 1
            if pred["terminal"] == label["terminal"]:
                counters["terminal_exact"] += 1
            terminal_confusion[(label["terminal"], pred["terminal"])] += 1

            for pred_row, true_row in zip(pred["final_grid"], label["final_grid"]):
                for pred_ch, true_ch in zip(pred_row, true_row):
                    if pred_ch in dynamic_score_chars or true_ch in dynamic_score_chars:
                        dynamic_cell_total += 1
                        if pred_ch == true_ch:
                            dynamic_cell_hit += 1

            pred_entities = rendered_entity_positions(pred["final_grid"])
            true_entities = rendered_entity_positions(label["final_grid"])
            for ch in ["A", "B", "O", "K"]:
                pred_pos = pred_entities.get(ch)
                true_pos = true_entities.get(ch)
                if pred_pos is None and true_pos is None:
                    continue
                entity_total[ch] += 1
                entity_total["all"] += 1
                if pred_pos == true_pos:
                    entity_hit[ch] += 1
                    entity_hit["all"] += 1

            for key in EVENT_KEYS:
                per_event_total[key] += 1
                if pred["events"].get(key) == label["events"].get(key):
                    per_event[key] += 1

    total = counters["queries"] or 1
    dynamic_grid_accuracy = dynamic_cell_hit / max(1, dynamic_cell_total)
    entity_accuracy = entity_hit["all"] / max(1, entity_total["all"])
    event_vector_accuracy = counters["event_vector_exact"] / total
    timeline_accuracy = counters["timeline_exact"] / total
    event_order_accuracy = counters["event_order_exact"] / total
    terminal_accuracy = counters["terminal_exact"] / total

    print(f"queries: {counters['queries']}")
    for key in [
        "final_grid_exact",
        "event_vector_exact",
        "timeline_exact",
        "event_order_exact",
        "terminal_exact",
    ]:
        print(f"{key}: {counters[key]}/{total} = {counters[key] / total:.4f}")
    print("\nofficial-like local components:")
    print(
        f"  dynamic_grid_accuracy: {dynamic_cell_hit}/{max(1, dynamic_cell_total)} "
        f"= {dynamic_grid_accuracy:.4f}"
    )
    print(
        f"  entity_accuracy: {entity_hit['all']}/{max(1, entity_total['all'])} "
        f"= {entity_accuracy:.4f}"
    )
    for ch in ["A", "B", "O", "K"]:
        denom = entity_total[ch] or 1
        print(f"    {ch}: {entity_hit[ch]}/{denom} = {entity_hit[ch] / denom:.4f}")
    print("\nper-event boolean accuracy:")
    for key in EVENT_KEYS:
        denom = per_event_total[key] or 1
        print(f"  {key}: {per_event[key]}/{denom} = {per_event[key] / denom:.4f}")
    print("\nterminal confusion, truth -> pred:")
    for (truth, pred), value in terminal_confusion.most_common():
        print(f"  {truth:8s} -> {pred:8s}: {value}")

    exact_based_score = (
        100
        + 225 * (counters["final_grid_exact"] / total)
        + 250 * event_vector_accuracy
        + 250 * timeline_accuracy
        + 250 * event_order_accuracy
        + 200 * terminal_accuracy
    )
    official_like_score = (
        100
        + 225 * dynamic_grid_accuracy
        + 225 * entity_accuracy
        + 250 * event_vector_accuracy
        + 250 * timeline_accuracy
        + 250 * event_order_accuracy
        + 200 * terminal_accuracy
    )
    print(f"\nexact-grid local score, not official: {exact_based_score:.2f}")
    print(f"official-like local score, not official: {official_like_score:.2f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local train/valid scorer for NS-2026-09 predictions.")
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing train.jsonl and valid.jsonl.",
    )
    parser.add_argument("--split", default="valid", choices=["train", "valid"])
    parser.add_argument("--pred", default=str(DEFAULT_PRED_PATH))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return score_predictions(Path(args.data_dir), args.split, Path(args.pred))


if __name__ == "__main__":
    raise SystemExit(main())
