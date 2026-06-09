from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Iterable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_BASELINE_OUT_PATH = PACKAGE_ROOT / "submission" / "results_baseline.json"
DEFAULT_PROFILE_OUT_PATH = PACKAGE_ROOT / "submission" / "results.json"

EVENT_KEYS = [
    "goal_reached",
    "collision",
    "hazard",
    "box_on_goal",
    "key_collected",
    "portal_used",
]

TIMELINE_VALUES = {"never", "early", "mid", "late"}
TERMINAL_VALUES = {"goal", "hazard", "blocked", "active", "timeout"}
ACTION_DELTAS = {
    "U": (0, -1),
    "D": (0, 1),
    "L": (-1, 0),
    "R": (1, 0),
    "WAIT": (0, 0),
}

_PROFILE_WORKER_EXPECTED_CHARS: set[str] = set()
_PROFILE_WORKER_CANDIDATES: list["BaselineProfile"] = []
_PROFILE_WORKER_USE_CONTEXT_CALIBRATION = True
_PROFILE_WORKER_USE_TERMINAL_NORMALIZATION = True
_PROFILE_WORKER_CALIBRATION_EVENT_KEYS: tuple[str, ...] = ("goal_reached", "hazard")

DYNAMIC_CHARS = {"A", "B", "K", "O"}
STATIC_CHARS = {"#", ".", "D", "G", "H", "I", "P", "^", "v", "<", ">"}


@dataclass(frozen=True, order=True)
class Pos:
    x: int
    y: int

    def moved(self, dx: int, dy: int) -> "Pos":
        return Pos(self.x + dx, self.y + dy)

    @classmethod
    def from_text(cls, text: str) -> "Pos":
        x_text, y_text = text.split(",")
        return cls(int(x_text), int(y_text))

    def to_text(self) -> str:
        return f"{self.x},{self.y}"


@dataclass
class ParsedGrid:
    width: int
    height: int
    static_rows: list[list[str]]
    entities: dict[str, list[Pos]] = field(default_factory=lambda: defaultdict(list))
    warnings: list[str] = field(default_factory=list)

    def first(self, ch: str) -> Pos | None:
        values = self.entities.get(ch, [])
        return values[0] if values else None

    def all_positions(self, ch: str) -> set[Pos]:
        return set(self.entities.get(ch, []))

    def static_at(self, pos: Pos) -> str:
        if not (0 <= pos.x < self.width and 0 <= pos.y < self.height):
            return "#"
        return self.static_rows[pos.y][pos.x]

    def set_static(self, pos: Pos, ch: str) -> None:
        if 0 <= pos.x < self.width and 0 <= pos.y < self.height:
            self.static_rows[pos.y][pos.x] = ch

    def clone(self) -> "ParsedGrid":
        return ParsedGrid(
            width=self.width,
            height=self.height,
            static_rows=[row[:] for row in self.static_rows],
            entities={key: list(value) for key, value in self.entities.items()},
            warnings=list(self.warnings),
        )

    def render(self) -> list[str]:
        rows = [row[:] for row in self.static_rows]
        for ch in ["O", "K", "B", "A"]:
            for pos in self.entities.get(ch, []):
                if 0 <= pos.x < self.width and 0 <= pos.y < self.height:
                    rows[pos.y][pos.x] = ch
        return ["".join(row) for row in rows]

@dataclass
class BaselineProfile:
    wall_blocks: bool = True
    door_requires_key: bool = True
    key_consumed_on_door: bool = False
    door_removed_after_open: bool = True
    collision_terminal: bool = True
    stop_on_terminal: bool = True
    push_box: bool = True
    portal_enabled: bool = True
    goal_first: bool = False
    ice_mode: str = "none"
    forced_move_limit: int = 1
    forced_event_mode: str = "none"

    def key(self) -> tuple[Any, ...]:
        return (
            self.wall_blocks,
            self.door_requires_key,
            self.key_consumed_on_door,
            self.door_removed_after_open,
            self.collision_terminal,
            self.stop_on_terminal,
            self.push_box,
            self.portal_enabled,
            self.goal_first,
            self.ice_mode,
            self.forced_move_limit,
            self.forced_event_mode,
        )

    def name(self) -> str:
        flags = []
        for key, value in [
            ("door_req", self.door_requires_key),
            ("key_consume", self.key_consumed_on_door),
            ("door_remove", self.door_removed_after_open),
            ("coll_term", self.collision_terminal),
            ("stop_term", self.stop_on_terminal),
            ("push", self.push_box),
            ("portal", self.portal_enabled),
            ("goal_first", self.goal_first),
        ]:
            flags.append(f"{key}={int(value)}")
        if self.ice_mode != "none":
            flags.append(f"ice={self.ice_mode}")
        if self.forced_move_limit != 1:
            flags.append(f"forced_limit={self.forced_move_limit}")
        if self.forced_event_mode != "none":
            flags.append(f"forced={self.forced_event_mode}")
        return ",".join(flags)


@dataclass
class RolloutResult:
    final_grid: list[str]
    events: dict[str, bool]
    first_step: dict[str, int | None]
    event_timeline: dict[str, str]
    event_order: list[str]
    terminal: str
    entities: dict[str, str]


@dataclass
class ContextCalibration:
    final_o_mode: Pos | None = None
    final_o_support: int = 0
    probe_count: int = 0
    consensus_true_events: dict[str, bool] = field(default_factory=dict)
    event_timeline_mode: dict[str, str] = field(default_factory=dict)
    event_order_mode: list[str] = field(default_factory=lambda: ["none", "none", "none"])


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_grid(
    rows: list[str],
    *,
    expected_chars: set[str] | None = None,
    declared_entities: dict[str, str] | None = None,
) -> ParsedGrid:
    if not rows:
        raise ValueError("grid is empty")
    height = len(rows)
    width = len(rows[0])
    parsed = ParsedGrid(width=width, height=height, static_rows=[])

    for y, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"grid row {y} has width {len(row)}, expected {width}")
        static_row: list[str] = []
        for x, ch in enumerate(row):
            if expected_chars is not None and ch not in expected_chars:
                parsed.warnings.append(f"unknown grid char {ch!r} at {x},{y}")
            if ch in DYNAMIC_CHARS:
                parsed.entities.setdefault(ch, []).append(Pos(x, y))
                static_row.append(".")
            else:
                static_row.append(ch)
        parsed.static_rows.append(static_row)

    if declared_entities:
        for ch, text_pos in declared_entities.items():
            declared = Pos.from_text(text_pos)
            scanned = set(parsed.entities.get(ch, []))
            if declared not in scanned:
                parsed.warnings.append(
                    f"declared entity {ch}={declared.to_text()} not found in rendered grid"
                )

    return parsed


def load_schema(data_dir: Path) -> dict[str, Any]:
    return json.loads((data_dir / "label_schema.json").read_text(encoding="utf-8"))


def split_path(data_dir: Path, split: str) -> Path:
    return data_dir / f"{split}.jsonl"


def entity_positions_as_text(parsed: ParsedGrid) -> dict[str, str]:
    result = {}
    for ch in ["A", "B", "O", "K"]:
        pos = parsed.first(ch)
        if pos is not None:
            result[ch] = pos.to_text()
    return result


def first_char_position(rows: list[str], ch: str) -> Pos | None:
    for y, row in enumerate(rows):
        for x, value in enumerate(row):
            if value == ch:
                return Pos(x, y)
    return None


def rendered_entity_positions(rows: list[str]) -> dict[str, str]:
    result = {}
    for ch in ["A", "B", "O", "K"]:
        pos = first_char_position(rows, ch)
        if pos is not None:
            result[ch] = pos.to_text()
    return result


def replace_rendered_entity(
    rows: list[str],
    ch: str,
    pos: Pos | None,
    *,
    protected_chars: set[str] | None = None,
) -> list[str]:
    protected_chars = protected_chars or set()
    if (
        pos is not None
        and 0 <= pos.y < len(rows)
        and 0 <= pos.x < len(rows[pos.y])
        and rows[pos.y][pos.x] in protected_chars
    ):
        return list(rows)

    mutable = [list(row) for row in rows]
    for y, row in enumerate(mutable):
        for x, value in enumerate(row):
            if value == ch:
                mutable[y][x] = "."
    if (
        pos is not None
        and 0 <= pos.y < len(mutable)
        and 0 <= pos.x < len(mutable[pos.y])
    ):
        mutable[pos.y][pos.x] = ch
    return ["".join(row) for row in mutable]


def build_context_calibration(row: dict[str, Any]) -> ContextCalibration:
    final_o_positions: Counter[Pos] = Counter()
    event_true_counts: Counter[str] = Counter()
    event_timeline_values: dict[str, Counter[str]] = {key: Counter() for key in EVENT_KEYS}
    event_order_values: Counter[tuple[str, str, str]] = Counter()
    probe_count = 0
    for episode in row.get("context_episodes", []):
        probe_count += 1
        o_pos = first_char_position(episode["observed_final_full_grid"], "O")
        if o_pos is not None:
            final_o_positions[o_pos] += 1
        for key in EVENT_KEYS:
            if episode["observed_final_events"][key]:
                event_true_counts[key] += 1
            event_timeline_values[key][episode["observed_final_event_timeline"][key]] += 1
        event_order_values[tuple(episode["observed_final_event_order"])] += 1

    final_o_mode = None
    final_o_support = 0
    if final_o_positions:
        final_o_mode, final_o_support = final_o_positions.most_common(1)[0]
    consensus_true_events = {
        key: probe_count > 0 and event_true_counts[key] == probe_count
        for key in EVENT_KEYS
    }
    event_timeline_mode = {
        key: counter.most_common(1)[0][0] if counter else "never"
        for key, counter in event_timeline_values.items()
    }
    event_order_mode = ["none", "none", "none"]
    if event_order_values:
        event_order_mode = list(event_order_values.most_common(1)[0][0])
    return ContextCalibration(
        final_o_mode=final_o_mode,
        final_o_support=final_o_support,
        probe_count=probe_count,
        consensus_true_events=consensus_true_events,
        event_timeline_mode=event_timeline_mode,
        event_order_mode=event_order_mode,
    )


def apply_context_calibration(
    result: RolloutResult,
    calibration: ContextCalibration,
    *,
    event_keys: tuple[str, ...] = ("goal_reached", "hazard"),
) -> RolloutResult:
    final_grid = result.final_grid
    events = dict(result.events)
    event_timeline = dict(result.event_timeline)
    event_order = list(result.event_order)
    entities = dict(result.entities)
    if calibration.final_o_mode is not None:
        final_grid = replace_rendered_entity(
            final_grid,
            "O",
            calibration.final_o_mode,
            protected_chars={"A", "B", "K"},
        )
        entities = rendered_entity_positions(final_grid)

    changed_consensus_event = False
    for key in event_keys:
        if calibration.consensus_true_events.get(key) and not events.get(key):
            events[key] = True
            event_timeline[key] = calibration.event_timeline_mode.get(key, event_timeline[key])
            changed_consensus_event = True
    if changed_consensus_event:
        event_order = list(calibration.event_order_mode)

    return RolloutResult(
        final_grid=final_grid,
        events=events,
        first_step=dict(result.first_step),
        event_timeline=event_timeline,
        event_order=event_order,
        terminal=result.terminal,
        entities=entities,
    )


def normalize_terminal_from_events(result: RolloutResult) -> RolloutResult:
    terminal = result.terminal
    if result.events.get("goal_reached"):
        terminal = "goal"
    elif result.events.get("hazard"):
        terminal = "hazard"
    elif result.events.get("collision"):
        terminal = "blocked"

    if terminal == result.terminal:
        return result
    return RolloutResult(
        final_grid=list(result.final_grid),
        events=dict(result.events),
        first_step=dict(result.first_step),
        event_timeline=dict(result.event_timeline),
        event_order=list(result.event_order),
        terminal=terminal,
        entities=dict(result.entities),
    )


def mark_event(
    events: dict[str, bool],
    first_step: dict[str, int | None],
    key: str,
    step: int,
) -> None:
    events[key] = True
    if first_step[key] is None:
        first_step[key] = step


def timeline_bucket(step: int | None, horizon: int) -> str:
    if step is None:
        return "never"
    if step * 3 <= horizon:
        return "early"
    if step * 3 <= 2 * horizon:
        return "mid"
    return "late"


def build_event_timeline(first_step: dict[str, int | None], horizon: int) -> dict[str, str]:
    return {key: timeline_bucket(first_step[key], horizon) for key in EVENT_KEYS}


def build_event_order(first_step: dict[str, int | None]) -> list[str]:
    tie_priority = {
        "collision": 0,
        "key_collected": 1,
        "portal_used": 2,
        "box_on_goal": 3,
        "hazard": 4,
        "goal_reached": 5,
    }
    happened = [
        (key, step)
        for key, step in first_step.items()
        if step is not None
    ]
    happened.sort(key=lambda item: (item[1], tie_priority[item[0]]))
    order = [key for key, _ in happened[:3]]
    while len(order) < 3:
        order.append("none")
    return order


def calibration_event_keys(mode: str) -> tuple[str, ...]:
    if mode == "none":
        return ()
    if mode == "critical":
        return ("goal_reached", "hazard")
    if mode == "collision":
        return ("goal_reached", "hazard", "collision")
    if mode == "all":
        return tuple(EVENT_KEYS)
    raise ValueError(f"unknown calibration event mode {mode!r}")


def profile_order_key(profile: BaselineProfile, mode: str) -> tuple[int, ...]:
    if mode == "first":
        return (0,)
    ice_active = profile.ice_mode != "none"
    if mode == "prefer_chain2":
        limit_score = {2: 4, 1: 3, 4: 2, 12: 1}.get(profile.forced_move_limit, 0)
    elif mode == "prefer_chain_any":
        limit_score = {12: 4, 4: 3, 2: 2, 1: 1}.get(profile.forced_move_limit, 0)
    else:
        raise ValueError(f"unknown profile order mode {mode!r}")
    ice_score = {"enter_extra_one": 3, "leave_extra_one": 2, "none": 1}.get(profile.ice_mode, 0)
    forced_score = {"collision": 3, "all": 2, "none": 1}.get(profile.forced_event_mode, 0)
    return (int(ice_active), limit_score, ice_score, forced_score)


def order_profile_candidates(candidates: list[BaselineProfile], mode: str) -> list[BaselineProfile]:
    if mode == "first":
        return candidates
    return sorted(candidates, key=lambda profile: profile_order_key(profile, mode), reverse=True)


def profile_candidates(
    *,
    include_ice: bool = False,
    include_chain: bool = False,
) -> list[BaselineProfile]:
    candidates = [BaselineProfile()]
    bool_grid = {
        "door_requires_key": [True, False],
        "key_consumed_on_door": [False, True],
        "door_removed_after_open": [True, False],
        "collision_terminal": [True, False],
        "stop_on_terminal": [True, False],
        "push_box": [True, False],
        "portal_enabled": [True, False],
        "goal_first": [False, True],
    }
    option_grid: dict[str, list[Any]] = dict(bool_grid)
    if include_ice:
        option_grid.update(
            {
                "ice_mode": ["none", "leave_extra_one", "enter_extra_one"],
                "forced_event_mode": ["none", "collision", "all"],
            }
        )
    if include_chain:
        option_grid.update(
            {
                "forced_move_limit": [1, 2, 4, 12],
            }
        )
    keys = list(option_grid)
    for values in product(*(option_grid[key] for key in keys)):
        kwargs = dict(zip(keys, values))
        if kwargs.get("ice_mode", "none") == "none":
            kwargs["forced_move_limit"] = 1
            kwargs["forced_event_mode"] = "none"
        candidates.append(BaselineProfile(**kwargs))

    unique: dict[tuple[Any, ...], BaselineProfile] = {}
    for profile in candidates:
        unique.setdefault(profile.key(), profile)
    return list(unique.values())


def occupied_by_box(parsed: ParsedGrid, pos: Pos) -> int | None:
    for index, box_pos in enumerate(parsed.entities.get("B", [])):
        if box_pos == pos:
            return index
    return None


def is_static_blocked(parsed: ParsedGrid, pos: Pos, profile: BaselineProfile, has_key: bool) -> bool:
    ch = parsed.static_at(pos)
    if ch == "#":
        return True
    if ch == "D" and profile.door_requires_key and not has_key:
        return True
    return False


def sorted_portals(parsed: ParsedGrid) -> list[Pos]:
    portals = []
    for y, row in enumerate(parsed.static_rows):
        for x, ch in enumerate(row):
            if ch == "P":
                portals.append(Pos(x, y))
    return sorted(portals)


def paired_portal(parsed: ParsedGrid, current: Pos) -> Pos | None:
    portals = sorted_portals(parsed)
    if len(portals) < 2 or current not in portals:
        return None
    index = portals.index(current)
    return portals[(index + 1) % len(portals)]


def extra_forced_delta(
    profile: BaselineProfile,
    *,
    action: str,
    start_terrain: str,
    current_terrain: str,
    dx: int,
    dy: int,
) -> tuple[int, int] | None:
    if profile.ice_mode == "none" or action == "WAIT" or (dx == 0 and dy == 0):
        return None
    if profile.ice_mode == "leave_extra_one" and start_terrain == "I":
        return dx, dy
    if profile.ice_mode == "enter_extra_one" and current_terrain == "I":
        return dx, dy
    return None


def mark_terrain_events_at(
    parsed: ParsedGrid,
    pos: Pos,
    *,
    step_index: int,
    events: dict[str, bool],
    first_step: dict[str, int | None],
    profile: BaselineProfile,
) -> str | None:
    terminal: str | None = None
    terrain = parsed.static_at(pos)
    goal_now = terrain == "G"
    hazard_now = terrain == "H"
    if goal_now and profile.goal_first:
        mark_event(events, first_step, "goal_reached", step_index)
        terminal = "goal"
    if hazard_now:
        mark_event(events, first_step, "hazard", step_index)
        terminal = "hazard"
    if goal_now and not profile.goal_first:
        mark_event(events, first_step, "goal_reached", step_index)
        if terminal is None:
            terminal = "goal"
    return terminal


def attempt_forced_agent_move(
    parsed: ParsedGrid,
    dx: int,
    dy: int,
    *,
    step_index: int,
    events: dict[str, bool],
    first_step: dict[str, int | None],
    profile: BaselineProfile,
    has_key: bool,
) -> tuple[ParsedGrid, bool, str | None, bool]:
    agent = parsed.first("A")
    if agent is None:
        return parsed, has_key, "blocked", True
    target = agent.moved(dx, dy)
    blocked = (
        is_static_blocked(parsed, target, profile, has_key)
        or occupied_by_box(parsed, target) is not None
    )
    if blocked:
        if profile.forced_event_mode in {"collision", "all"}:
            mark_event(events, first_step, "collision", step_index)
            terminal = "blocked" if profile.collision_terminal else None
            return parsed, has_key, terminal, bool(terminal and profile.stop_on_terminal)
        return parsed, has_key, None, False

    parsed.entities["A"] = [target]
    if profile.forced_event_mode == "all":
        key_positions = parsed.entities.get("K", [])
        if target in key_positions:
            parsed.entities["K"] = [pos for pos in key_positions if pos != target]
            has_key = True
            mark_event(events, first_step, "key_collected", step_index)
        terminal = mark_terrain_events_at(
            parsed,
            target,
            step_index=step_index,
            events=events,
            first_step=first_step,
            profile=profile,
        )
        return parsed, has_key, terminal, bool(terminal and profile.stop_on_terminal)
    return parsed, has_key, None, False


def step_once(
    parsed: ParsedGrid,
    action: str,
    *,
    step_index: int,
    events: dict[str, bool],
    first_step: dict[str, int | None],
    profile: BaselineProfile,
    has_key: bool,
) -> tuple[ParsedGrid, bool, str | None, bool]:
    if action not in ACTION_DELTAS:
        raise ValueError(f"unknown action {action!r}")

    terminal: str | None = None
    dx, dy = ACTION_DELTAS[action]
    agent = parsed.first("A")
    if agent is None:
        return parsed, has_key, "blocked", True
    start_terrain = parsed.static_at(agent)
    if action == "WAIT":
        target = agent
    else:
        target = agent.moved(dx, dy)

    box_index = occupied_by_box(parsed, target)
    if box_index is not None:
        if not profile.push_box:
            mark_event(events, first_step, "collision", step_index)
            terminal = "blocked" if profile.collision_terminal else None
            return parsed, has_key, terminal, bool(terminal and profile.stop_on_terminal)
        box_target = target.moved(dx, dy)
        if is_static_blocked(parsed, box_target, profile, has_key) or occupied_by_box(parsed, box_target) is not None:
            mark_event(events, first_step, "collision", step_index)
            terminal = "blocked" if profile.collision_terminal else None
            return parsed, has_key, terminal, bool(terminal and profile.stop_on_terminal)
        parsed.entities["B"][box_index] = box_target
        if parsed.static_at(box_target) == "G":
            mark_event(events, first_step, "box_on_goal", step_index)

    elif action != "WAIT" and is_static_blocked(parsed, target, profile, has_key):
        mark_event(events, first_step, "collision", step_index)
        terminal = "blocked" if profile.collision_terminal else None
        return parsed, has_key, terminal, bool(terminal and profile.stop_on_terminal)

    parsed.entities["A"] = [target]

    terrain = parsed.static_at(target)
    if terrain == "D" and has_key and profile.door_removed_after_open:
        parsed.set_static(target, ".")
        if profile.key_consumed_on_door:
            has_key = False

    key_positions = parsed.entities.get("K", [])
    if target in key_positions:
        parsed.entities["K"] = [pos for pos in key_positions if pos != target]
        has_key = True
        mark_event(events, first_step, "key_collected", step_index)

    if profile.portal_enabled and parsed.static_at(target) == "P":
        destination = paired_portal(parsed, target)
        if destination is not None:
            parsed.entities["A"] = [destination]
            target = destination
            mark_event(events, first_step, "portal_used", step_index)

    forced_start_terrain = start_terrain
    for _ in range(profile.forced_move_limit):
        forced_delta = extra_forced_delta(
            profile,
            action=action,
            start_terrain=forced_start_terrain,
            current_terrain=parsed.static_at(target),
            dx=dx,
            dy=dy,
        )
        if forced_delta is None:
            break
        if profile.forced_event_mode == "all":
            pass_terminal = mark_terrain_events_at(
                parsed,
                target,
                step_index=step_index,
                events=events,
                first_step=first_step,
                profile=profile,
            )
            if pass_terminal is not None:
                terminal = pass_terminal
        before_forced = parsed.first("A") or target
        parsed, has_key, forced_terminal, forced_stop = attempt_forced_agent_move(
            parsed,
            forced_delta[0],
            forced_delta[1],
            step_index=step_index,
            events=events,
            first_step=first_step,
            profile=profile,
            has_key=has_key,
        )
        after_forced = parsed.first("A") or target
        if forced_terminal is not None:
            terminal = forced_terminal
        if forced_stop:
            return parsed, has_key, terminal, True
        if after_forced == before_forced:
            break
        forced_start_terrain = parsed.static_at(before_forced)
        target = after_forced

    terrain_terminal = mark_terrain_events_at(
        parsed,
        target,
        step_index=step_index,
        events=events,
        first_step=first_step,
        profile=profile,
    )
    if terrain_terminal is not None:
        terminal = terrain_terminal

    should_stop = terminal is not None and profile.stop_on_terminal
    return parsed, has_key, terminal, should_stop


def rollout(
    initial_grid: list[str],
    actions: list[str],
    *,
    expected_chars: set[str],
    initial_entities: dict[str, str] | None = None,
    profile: BaselineProfile | None = None,
) -> RolloutResult:
    profile = profile or BaselineProfile()
    parsed = parse_grid(
        initial_grid,
        expected_chars=expected_chars,
        declared_entities=initial_entities,
    )
    events = {key: False for key in EVENT_KEYS}
    first_step = {key: None for key in EVENT_KEYS}
    terminal: str | None = None
    has_key = False

    for zero_based_index, action in enumerate(actions):
        parsed, has_key, step_terminal, should_stop = step_once(
            parsed,
            action,
            step_index=zero_based_index + 1,
            events=events,
            first_step=first_step,
            profile=profile,
            has_key=has_key,
        )
        if step_terminal is not None:
            terminal = step_terminal
        if should_stop:
            break

    if terminal is None:
        terminal = "timeout" if len(actions) > 0 else "active"

    return RolloutResult(
        final_grid=parsed.render(),
        events=events,
        first_step=first_step,
        event_timeline=build_event_timeline(first_step, len(actions)),
        event_order=build_event_order(first_step),
        terminal=terminal,
        entities=entity_positions_as_text(parsed),
    )


def prediction_item(query: dict[str, Any], result: RolloutResult) -> dict[str, Any]:
    return {
        "id": query["query_id"],
        "final_grid": result.final_grid,
        "events": result.events,
        "event_timeline": result.event_timeline,
        "event_order": result.event_order,
        "terminal": result.terminal,
    }


def score_probe_result(
    result: RolloutResult,
    episode: dict[str, Any],
    *,
    expected_chars: set[str],
) -> float:
    score = 0.0
    if result.terminal == episode["observed_final_terminal"]:
        score += 35.0

    event_hits = 0
    for key in EVENT_KEYS:
        if result.events[key] == episode["observed_final_events"][key]:
            event_hits += 1
            score += 6.0
        else:
            score -= 2.0
        if result.event_timeline[key] == episode["observed_final_event_timeline"][key]:
            score += 2.0
    if event_hits == len(EVENT_KEYS):
        score += 18.0

    for pred_value, true_value in zip(result.event_order, episode["observed_final_event_order"]):
        if pred_value == true_value:
            score += 4.0

    true_entities = entity_positions_as_text(
        parse_grid(episode["observed_final_full_grid"], expected_chars=expected_chars)
    )
    for ch in ["A", "B", "K", "O"]:
        if result.entities.get(ch) == true_entities.get(ch):
            score += 8.0
        elif ch in result.entities or ch in true_entities:
            score -= 2.0

    if result.final_grid == episode["observed_final_full_grid"]:
        score += 80.0
    return score


def score_profile_on_context(
    row: dict[str, Any],
    profile: BaselineProfile,
    *,
    expected_chars: set[str],
) -> float:
    total = 0.0
    for episode in row.get("context_episodes", []):
        result = rollout(
            row["initial_full_grid"],
            episode["actions"],
            expected_chars=expected_chars,
            initial_entities=row.get("initial_entities"),
            profile=profile,
        )
        total += score_probe_result(result, episode, expected_chars=expected_chars)
    return total


def choose_profile_for_context(
    row: dict[str, Any],
    *,
    expected_chars: set[str],
    candidates: list[BaselineProfile],
) -> tuple[BaselineProfile, float]:
    best_profile = candidates[0]
    best_score = float("-inf")
    for profile in candidates:
        score = score_profile_on_context(row, profile, expected_chars=expected_chars)
        if score > best_score:
            best_score = score
            best_profile = profile
    return best_profile, best_score


def init_profile_worker(
    expected_chars: set[str],
    candidates: list[BaselineProfile],
    use_context_calibration: bool,
    use_terminal_normalization: bool,
    calibration_event_keys: tuple[str, ...],
) -> None:
    global _PROFILE_WORKER_EXPECTED_CHARS
    global _PROFILE_WORKER_CANDIDATES
    global _PROFILE_WORKER_USE_CONTEXT_CALIBRATION
    global _PROFILE_WORKER_USE_TERMINAL_NORMALIZATION
    global _PROFILE_WORKER_CALIBRATION_EVENT_KEYS
    _PROFILE_WORKER_EXPECTED_CHARS = expected_chars
    _PROFILE_WORKER_CANDIDATES = candidates
    _PROFILE_WORKER_USE_CONTEXT_CALIBRATION = use_context_calibration
    _PROFILE_WORKER_USE_TERMINAL_NORMALIZATION = use_terminal_normalization
    _PROFILE_WORKER_CALIBRATION_EVENT_KEYS = calibration_event_keys


def build_profile_predictions_for_row(
    row_index: int,
    row: dict[str, Any],
    *,
    expected_chars: set[str],
    candidates: list[BaselineProfile],
    use_context_calibration: bool,
    use_terminal_normalization: bool,
    calibration_event_keys: tuple[str, ...],
) -> dict[str, Any]:
    profile, score = choose_profile_for_context(
        row,
        expected_chars=expected_chars,
        candidates=candidates,
    )
    calibration = build_context_calibration(row)
    calibrated_o = calibration.final_o_mode is not None and use_context_calibration
    row_results = []

    for query in row["queries"]:
        result = rollout(
            query["initial_full_grid"],
            query["future_actions"],
            expected_chars=expected_chars,
            initial_entities=query.get("initial_entities"),
            profile=profile,
        )
        if use_context_calibration:
            result = apply_context_calibration(
                result,
                calibration,
                event_keys=calibration_event_keys,
            )
        if use_terminal_normalization:
            result = normalize_terminal_from_events(result)
        row_results.append(prediction_item(query, result))

    return {
        "row_index": row_index,
        "context_id": row["id"],
        "profile_name": profile.name(),
        "score": score,
        "calibrated_o": calibrated_o,
        "o_text": calibration.final_o_mode.to_text() if calibration.final_o_mode else "none",
        "o_support": calibration.final_o_support,
        "results": row_results,
    }


def profile_worker(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    row_index, row = task
    return build_profile_predictions_for_row(
        row_index,
        row,
        expected_chars=_PROFILE_WORKER_EXPECTED_CHARS,
        candidates=_PROFILE_WORKER_CANDIDATES,
        use_context_calibration=_PROFILE_WORKER_USE_CONTEXT_CALIBRATION,
        use_terminal_normalization=_PROFILE_WORKER_USE_TERMINAL_NORMALIZATION,
        calibration_event_keys=_PROFILE_WORKER_CALIBRATION_EVENT_KEYS,
    )


def command_make_baseline(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    schema = load_schema(data_dir)
    expected_chars = set(schema["grid_chars"])
    out_path = Path(args.out)
    results = []
    for row in read_jsonl(split_path(data_dir, args.split)):
        for query in row["queries"]:
            result = rollout(
                query["initial_full_grid"],
                query["future_actions"],
                expected_chars=expected_chars,
                initial_entities=query.get("initial_entities"),
            )
            results.append(prediction_item(query, result))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(results)} predictions to {out_path}")
    return 0


def command_make_profile_baseline(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    schema = load_schema(data_dir)
    expected_chars = set(schema["grid_chars"])
    candidates = profile_candidates(
        include_ice=args.experimental_ice,
        include_chain=args.experimental_chain,
    )
    candidates = order_profile_candidates(candidates, args.candidate_order)
    out_path = Path(args.out)
    results = []
    score_sum = 0.0
    calibrated_o_contexts = 0
    rows = list(read_jsonl(split_path(data_dir, args.split)))
    tasks = list(enumerate(rows))
    use_context_calibration = not args.no_context_calibration
    use_terminal_normalization = not args.no_terminal_normalization
    event_keys = calibration_event_keys(args.calibrate_events)

    if args.workers > 1:
        iterator: Iterable[dict[str, Any]]
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_profile_worker,
            initargs=(
                expected_chars,
                candidates,
                use_context_calibration,
                use_terminal_normalization,
                event_keys,
            ),
        ) as executor:
            iterator = executor.map(profile_worker, tasks, chunksize=args.chunk_size)
            for item in iterator:
                score_sum += item["score"]
                if item["calibrated_o"]:
                    calibrated_o_contexts += 1
                if (
                    args.progress_every > 0
                    and (item["row_index"] + 1) % args.progress_every == 0
                ):
                    print(f"processed {item['row_index'] + 1}/{len(rows)} contexts", flush=True)
                results.extend(item["results"])
    else:
        for row_index, row in tasks:
            item = build_profile_predictions_for_row(
                row_index,
                row,
                expected_chars=expected_chars,
                candidates=candidates,
                use_context_calibration=use_context_calibration,
                use_terminal_normalization=use_terminal_normalization,
                calibration_event_keys=event_keys,
            )
            score_sum += item["score"]
            if item["calibrated_o"]:
                calibrated_o_contexts += 1
            if args.progress_every > 0 and (row_index + 1) % args.progress_every == 0:
                print(f"processed {row_index + 1}/{len(rows)} contexts", flush=True)
            results.extend(item["results"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"evaluated {len(candidates)} profile candidates per context")
    print(f"workers: {args.workers}")
    print(f"average selected probe score: {score_sum / max(1, len(rows)):.2f}")
    if not args.no_context_calibration:
        print(f"applied probe O-position calibration to {calibrated_o_contexts} contexts")
        print(f"calibrated stable events: {','.join(event_keys) if event_keys else 'none'}")
    if not args.no_terminal_normalization:
        print("normalized terminal from goal/hazard/collision events")
    print(f"wrote {len(results)} predictions to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Starter utilities for NS-2026-09 map parsing and baseline rollout."
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing train.jsonl, valid.jsonl, test.jsonl and label_schema.json.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    baseline = subparsers.add_parser("make-baseline", help="Generate baseline predictions.")
    baseline.add_argument("--split", default="test", choices=["train", "valid", "test"])
    baseline.add_argument("--out", default=str(DEFAULT_BASELINE_OUT_PATH))
    baseline.set_defaults(func=command_make_baseline)

    profile_baseline = subparsers.add_parser(
        "make-profile-baseline",
        help="Select a profile from probes for each context, then predict queries.",
    )
    profile_baseline.add_argument("--split", default="test", choices=["train", "valid", "test"])
    profile_baseline.add_argument("--out", default=str(DEFAULT_PROFILE_OUT_PATH))
    profile_baseline.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of local worker processes for context-level profile search.",
    )
    profile_baseline.add_argument(
        "--chunk-size",
        type=int,
        default=1,
        help="ProcessPool chunk size for parallel context tasks.",
    )
    profile_baseline.add_argument(
        "--progress-every",
        type=int,
        default=20,
        help="Print progress after this many contexts; set 0 to disable.",
    )
    profile_baseline.add_argument(
        "--no-context-calibration",
        action="store_true",
        help="Disable probe-derived O-position calibration.",
    )
    profile_baseline.add_argument(
        "--no-terminal-normalization",
        action="store_true",
        help="Disable terminal correction from predicted events.",
    )
    profile_baseline.add_argument(
        "--calibrate-events",
        choices=["none", "critical", "collision", "all"],
        default="critical",
        help="Which probe-consensus true events to copy into query predictions.",
    )
    profile_baseline.add_argument(
        "--candidate-order",
        choices=["first", "prefer_chain2", "prefer_chain_any"],
        default="first",
        help="Tie-break order when multiple profiles get the same probe score.",
    )
    profile_baseline.add_argument(
        "--experimental-ice",
        action="store_true",
        help="Include experimental one-step ice/forced-movement rule candidates.",
    )
    profile_baseline.add_argument(
        "--experimental-chain",
        action="store_true",
        help="Include experimental multi-step forced-movement limits.",
    )
    profile_baseline.set_defaults(func=command_make_profile_baseline)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
