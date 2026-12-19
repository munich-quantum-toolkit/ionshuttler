# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Optional OR-Tools integration for shuttling-aware dynamical decoupling (SADD)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from importlib import import_module
from itertools import count
from math import pi
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from mqt.ionshuttler.core.gates import Rx, SingleQubitGate, TwoQubitGate
from mqt.ionshuttler.core.schedule import Schedule, ScheduledAction
from mqt.ionshuttler.linear.actions import (
    PhysicalSwap,
    Shuttle,
    TransportAction,
)
from mqt.ionshuttler.linear.dd.critical_segments import CriticalSegment, compute_critical_segments
from mqt.ionshuttler.linear.dd.schedule_transform import rebuild_schedule
from mqt.ionshuttler.linear.replay import is_schedule_valid
from mqt.ionshuttler.linear.timeline import CompiledTimeline, build_timeline

if TYPE_CHECKING:
    from types import ModuleType

    from mqt.ionshuttler.core.actions import Action
    from mqt.ionshuttler.linear.architecture import LinearArchitecture

_MISSING_OR_TOOLS_MESSAGE = "OR-Tools is required for SADD optimization; install IonShuttler with the 'dd' extra"
# Solver expression types cannot be imported while the optional extra is absent.
SolverObject: TypeAlias = Any
_PI_PULSE = Rx(ion=0, theta=pi)


@dataclass(frozen=True)
class SADDProblem:
    """Contain one bounded control-window CP-SAT problem."""

    schedule: Schedule
    architecture: LinearArchitecture
    target_pz: str
    t_start: int
    t_end: int
    participating_ions: tuple[int, ...]
    start_positions: dict[int, int]
    fixed_positions: dict[tuple[int, int], int]
    fixed_transport_timesteps: frozenset[tuple[int, int]]
    fixed_transport_starts: frozenset[tuple[int, int]]
    phase_segments: tuple[CriticalSegment, ...]
    sensitivity_profile: tuple[float, ...]
    objective_before: float
    scale: int = 1000
    shuttle_duration: int = 1
    swap_duration: int = 1
    pulse_duration: int = 1
    num_search_workers: int = 8
    local_pulse_action_ids: frozenset[int] = frozenset()

    @property
    def duration(self) -> int:
        """Number of discrete intervals in the opportunity."""
        return self.t_end - self.t_start


@dataclass(frozen=True)
class SADDSolution:
    """Contain a decoded CP-SAT solution and materialization diagnostics."""

    status: str
    objective_before: float
    objective_after: float | None
    trajectories: dict[int, tuple[int, ...]]
    pulse_timesteps: dict[int, tuple[int, ...]]
    pulse_action_ids: dict[int, tuple[int, ...]]
    transport_actions: tuple[tuple[int, Action], ...]
    schedule: Schedule | None
    validation_status: str
    validation_error: str | None
    runtime_s: float
    solver_objective: int | None = None
    model_num_variables: int = 0
    model_num_constraints: int = 0

    @property
    def materialized(self) -> bool:
        """Whether the solution produced a replay-valid schedule."""
        return self.schedule is not None and self.validation_status == "valid"


def build_sadd_problem(
    schedule: Schedule,
    architecture: LinearArchitecture,
    *,
    target_pz: str,
    t_start: int,
    t_end: int,
    participating_ions: tuple[int, ...],
    scale: int = 1000,
    num_search_workers: int = 8,
    local_pulse_action_ids: frozenset[int] = frozenset(),
) -> SADDProblem:
    """Build one shuttling-aware dynamical decoupling optimization problem.

    Synthesized shuttles, swaps, and local pulses take the durations defined
    by the architecture.

    Returns:
        The bounded optimization problem.

    Raises:
        ValueError: If schedule metadata, problem bounds, or the local pulse
            duration are invalid.
    """
    if target_pz not in (architecture.processing_zones or {}):
        msg = f"unknown processing zone: {target_pz!r}"
        raise ValueError(msg)
    if not schedule.start_time <= t_start < t_end <= schedule.end_time:
        msg = f"expected {schedule.start_time} <= t_start < t_end <= {schedule.end_time}"
        raise ValueError(msg)
    if not participating_ions:
        msg = "participating_ions must not be empty"
        raise ValueError(msg)
    if scale < 1:
        msg = "scale must be >= 1"
        raise ValueError(msg)
    if num_search_workers < 1:
        msg = "num_search_workers must be >= 1"
        raise ValueError(msg)

    pulse_duration = architecture.action_duration(_PI_PULSE)
    if pulse_duration < 1 or architecture.is_virtual_gate(_PI_PULSE):
        msg = "SADD requires a physical Rx pulse with a positive duration"
        raise ValueError(msg)
    timeline = build_timeline(schedule, architecture)
    positions_before = _positions_before_timesteps(schedule)
    fixed_positions, fixed_transport_timesteps, fixed_transport_starts = _fixed_positions_for_interval(
        timeline,
        positions_before,
        participating_ions,
        t_start,
        t_end,
    )
    trace = compute_critical_segments(
        schedule,
        architecture,
        local_pulse_action_ids=local_pulse_action_ids,
    )
    phase_segments = tuple(
        segment
        for segment in trace.segments
        if segment.ion in participating_ions and segment.start < t_end and t_start < segment.end
    )
    return SADDProblem(
        schedule=schedule,
        architecture=architecture,
        target_pz=target_pz,
        t_start=t_start,
        t_end=t_end,
        participating_ions=tuple(sorted(participating_ions)),
        start_positions={ion: positions_before[t_start][ion] for ion in participating_ions},
        fixed_positions=fixed_positions,
        fixed_transport_timesteps=fixed_transport_timesteps,
        fixed_transport_starts=fixed_transport_starts,
        phase_segments=phase_segments,
        sensitivity_profile=trace.sensitivity_profile,
        objective_before=sum(segment.squared_phase for segment in phase_segments),
        scale=scale,
        shuttle_duration=architecture.transport_timing.shuttle,
        swap_duration=architecture.transport_timing.swap,
        pulse_duration=pulse_duration,
        num_search_workers=num_search_workers,
        local_pulse_action_ids=local_pulse_action_ids,
    )


def solve_sadd_problem(
    problem: SADDProblem,
    *,
    timeout_s: float = 10.0,
    allow_transport: bool = True,
    allow_pulses: bool = True,
) -> SADDSolution:
    """Solve and materialize one SADD control-window problem.

    Returns:
        The decoded solver outcome and validation diagnostics.
    """
    cp_model = _load_cp_model()
    started = time.perf_counter()
    timeline = build_timeline(problem.schedule, problem.architecture)
    model = cp_model.CpModel()
    rel_times = range(problem.duration)

    x = {}
    for ion in problem.participating_ions:
        for rel_t in rel_times:
            occupancy = []
            for site in range(problem.architecture.num_sites):
                variable = model.NewBoolVar(f"x_i{ion}_s{site}_t{rel_t}")
                x[ion, rel_t, site] = variable
                occupancy.append(variable)
            model.AddExactlyOne(occupancy)

    move = _add_position_and_movement_constraints(model, problem, timeline, x, allow_transport=allow_transport)
    shuttle, swap = _add_transport_kind_constraints(model, problem, x, move)
    control = _add_control_constraints(model, problem, timeline, x, move, allow_pulses=allow_pulses)
    _add_operation_duration_constraints(model, problem, timeline, shuttle, swap, control)
    parity = _add_parity_constraints(model, problem, control)
    secondary_objective_bound = len(control) * 1_000 + len(move)
    square_terms = _add_phase_objective_terms(
        model,
        problem,
        x,
        parity,
        secondary_objective_bound=secondary_objective_bound,
    )
    objective = sum(square_terms) * _PHASE_OBJECTIVE_WEIGHT + sum(control.values()) * 1_000 + sum(move.values())
    model.Minimize(objective)
    _add_unchanged_schedule_hint(model, problem, timeline, x, move, shuttle, swap, control, parity)
    model_proto = model.Proto()
    model_num_variables = len(model_proto.variables)
    model_num_constraints = len(model_proto.constraints)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout_s
    solver.parameters.num_search_workers = problem.num_search_workers
    status_code = solver.Solve(model)
    status = solver.StatusName(status_code)
    if status not in {"OPTIMAL", "FEASIBLE"}:
        return SADDSolution(
            status=status,
            objective_before=problem.objective_before,
            objective_after=None,
            trajectories={},
            pulse_timesteps={},
            pulse_action_ids={},
            transport_actions=(),
            schedule=None,
            validation_status="not_solved",
            validation_error=None,
            runtime_s=time.perf_counter() - started,
            model_num_variables=model_num_variables,
            model_num_constraints=model_num_constraints,
        )

    primary_objective_value = round(solver.ObjectiveValue())
    runtime_s = time.perf_counter() - started

    trajectories = {
        ion: tuple(_selected_site(solver, x, ion, rel_t, problem.architecture.num_sites) for rel_t in rel_times)
        for ion in problem.participating_ions
    }
    pulse_timesteps = {
        ion: tuple(problem.t_start + rel_t for rel_t in rel_times if solver.Value(control[ion, rel_t]))
        for ion in problem.participating_ions
    }
    transport_actions = _decode_transport_actions(problem, trajectories)
    materialized, pulse_action_ids, validation_status, validation_error = _materialize_solution(
        problem,
        transport_actions,
        pulse_timesteps,
    )
    return SADDSolution(
        status=status,
        objective_before=problem.objective_before,
        objective_after=(
            _objective_for_result(materialized, problem, pulse_action_ids) if materialized is not None else None
        ),
        trajectories=trajectories,
        pulse_timesteps=pulse_timesteps,
        pulse_action_ids=pulse_action_ids,
        transport_actions=transport_actions,
        schedule=materialized,
        validation_status=validation_status,
        validation_error=validation_error,
        runtime_s=runtime_s,
        solver_objective=primary_objective_value,
        model_num_variables=model_num_variables,
        model_num_constraints=model_num_constraints,
    )


def _load_cp_model() -> ModuleType:
    """Load the CP-SAT module at the private solver boundary.

    Returns:
        The ``ortools.sat.python.cp_model`` module.

    Raises:
        ImportError: If the optional OR-Tools package is unavailable.
        ModuleNotFoundError: If an unrelated dependency of OR-Tools is unavailable.
    """
    try:
        return import_module("ortools.sat.python.cp_model")
    except ModuleNotFoundError as error:
        if error.name == "ortools" or (error.name is not None and error.name.startswith("ortools.")):
            raise ImportError(_MISSING_OR_TOOLS_MESSAGE) from error
        raise


def _add_unchanged_schedule_hint(
    model: SolverObject,
    problem: SADDProblem,
    timeline: CompiledTimeline,
    x: dict[tuple[int, int, int], SolverObject],
    move: dict[tuple[int, int], SolverObject],
    shuttle: dict[tuple[int, int], SolverObject],
    swap: dict[tuple[int, int, int], SolverObject],
    control: dict[tuple[int, int], SolverObject],
    parity: dict[tuple[int, int], SolverObject],
) -> None:
    """Seed the search with the unchanged input schedule.

    The hint describes a solution the model already admits, so it changes search
    order and incumbent quality without altering the feasible set or objective.
    """
    previous = dict(problem.start_positions)
    for rel_t in range(problem.duration):
        t_abs = problem.t_start + rel_t
        target = {ion: timeline.ion_position(ion, t_abs) for ion in problem.participating_ions}
        for ion, site in target.items():
            for candidate_site in range(problem.architecture.num_sites):
                model.AddHint(x[ion, rel_t, candidate_site], int(candidate_site == site))
            model.AddHint(move[ion, rel_t], int(previous[ion] != site))
            model.AddHint(control[ion, rel_t], 0)
            model.AddHint(parity[ion, rel_t], 0)

        hinted_swap_ions: set[int] = set()
        for (ion_a, ion_b, start), variable in swap.items():
            if start != rel_t:
                continue
            retained = all((ion, t_abs) in problem.fixed_transport_starts for ion in (ion_a, ion_b))
            is_swap = not retained and previous[ion_a] == target[ion_b] and previous[ion_b] == target[ion_a]
            model.AddHint(variable, int(is_swap))
            if is_swap:
                hinted_swap_ions.update((ion_a, ion_b))
        for (ion, start), variable in shuttle.items():
            if start != rel_t:
                continue
            is_shuttle = (
                previous[ion] != target[ion]
                and ion not in hinted_swap_ions
                and (ion, t_abs) not in problem.fixed_transport_starts
            )
            model.AddHint(variable, int(is_shuttle))
        previous = target


def _fixed_positions_for_interval(
    timeline: CompiledTimeline,
    positions_before: dict[int, dict[int, int]],
    participating_ions: tuple[int, ...],
    t_start: int,
    t_end: int,
) -> tuple[dict[tuple[int, int], int], frozenset[tuple[int, int]], frozenset[tuple[int, int]]]:
    fixed: dict[tuple[int, int], int] = {}
    fixed_transport: set[tuple[int, int]] = set()
    fixed_transport_starts: set[tuple[int, int]] = set()
    participant_set = set(participating_ions)
    for ion in participating_ions:
        fixed[ion, t_end - 1] = positions_before[t_end][ion]
    for timestep in range(timeline.start_time, t_end):
        for item in timeline.scheduled_action_at(timestep) or ():
            action = item.action
            if isinstance(action, SingleQubitGate | TwoQubitGate):
                for ion in action.ions:
                    if ion in participant_set and t_start <= timestep < t_end:
                        fixed[ion, timestep] = timeline.ion_position(ion, timestep)
            if not isinstance(action, TransportAction):
                continue
            action_ions = set(action.ions)
            if not action_ions.intersection(participant_set):
                continue
            duration = item.duration
            rewritable = action_ions.issubset(participant_set) and t_start <= timestep and timestep + duration <= t_end
            if rewritable:
                continue
            for ion in action_ions.intersection(participant_set):
                if t_start < timestep < t_end:
                    fixed[ion, timestep - 1] = positions_before[timestep][ion]
                if t_start <= timestep < t_end:
                    fixed[ion, timestep] = timeline.ion_position(ion, timestep)
                    fixed_transport_starts.add((ion, timestep))
                fixed_transport.update(
                    (ion, busy_t) for busy_t in range(max(timestep, t_start), min(timestep + duration, t_end))
                )
    return fixed, frozenset(fixed_transport), frozenset(fixed_transport_starts)


def _positions_before_timesteps(program: Schedule) -> dict[int, dict[int, int]]:
    positions = dict(program.initial_state.positions)
    actions_by_time: dict[int, list[Action]] = {}
    for item in program.scheduled_actions:
        actions_by_time.setdefault(item.start_time, []).append(item.action)
    positions_before: dict[int, dict[int, int]] = {}
    for timestep in range(program.start_time, program.end_time + 1):
        positions_before[timestep] = dict(positions)
        for action in actions_by_time.get(timestep, ()):
            if isinstance(action, Shuttle):
                positions[action.ion] = action.dst
            elif isinstance(action, PhysicalSwap):
                positions[action.ion_a], positions[action.ion_b] = positions[action.ion_b], positions[action.ion_a]
    return positions_before


def _add_position_and_movement_constraints(
    model: SolverObject,
    problem: SADDProblem,
    timeline: CompiledTimeline,
    x: dict[tuple[int, int, int], SolverObject],
    *,
    allow_transport: bool,
) -> dict[tuple[int, int], SolverObject]:
    participant_set = set(problem.participating_ions)
    for rel_t in range(problem.duration):
        t_abs = problem.t_start + rel_t
        fixed_obstacles = {site for ion, site in timeline.state_at(t_abs).positions if ion not in participant_set}
        retained_shuttle_edges = tuple(
            (action.src, action.dst)
            for action in timeline.action_at(t_abs) or ()
            if isinstance(action, Shuttle) and action.ion not in participant_set
        )
        for site in range(problem.architecture.num_sites):
            capacity = 0 if site in fixed_obstacles else 1
            model.Add(sum(x[ion, rel_t, site] for ion in problem.participating_ions) <= capacity)
        for ion in problem.participating_ions:
            fixed = problem.fixed_positions.get((ion, t_abs))
            if fixed is not None:
                model.Add(x[ion, rel_t, fixed] == 1)
            # A participating ion may not traverse a retained shuttle's edge in reverse: that
            # exchanges two ions without a physical swap, which transport-layer replay rejects.
            for retained_src, retained_dst in retained_shuttle_edges:
                if rel_t == 0:
                    if problem.start_positions[ion] == retained_dst:
                        model.Add(x[ion, rel_t, retained_src] == 0)
                else:
                    model.Add(x[ion, rel_t - 1, retained_dst] + x[ion, rel_t, retained_src] <= 1)
            if not allow_transport:
                model.Add(x[ion, rel_t, timeline.ion_position(ion, t_abs)] == 1)

    move = {}
    for ion in problem.participating_ions:
        for rel_t in range(problem.duration):
            destination = {site: x[ion, rel_t, site] for site in range(problem.architecture.num_sites)}
            if rel_t == 0:
                move[ion, rel_t] = _add_initial_transition_constraints(
                    model,
                    problem.architecture,
                    problem.start_positions[ion],
                    destination,
                    f"move_i{ion}_t{rel_t}",
                )
            else:
                source = {site: x[ion, rel_t - 1, site] for site in range(problem.architecture.num_sites)}
                move[ion, rel_t] = _add_transition_constraints(
                    model,
                    problem.architecture,
                    source,
                    destination,
                    f"move_i{ion}_t{rel_t}",
                )
    return move


def _add_initial_transition_constraints(
    model: SolverObject,
    architecture: LinearArchitecture,
    source_site: int,
    destination: dict[int, SolverObject],
    name: str,
) -> SolverObject:
    reachable_sites = {source_site, *architecture.neighbors(source_site)}
    for dst in range(architecture.num_sites):
        if dst not in reachable_sites:
            model.Add(destination[dst] == 0)
    moved = model.NewBoolVar(name)
    model.Add(destination[source_site] == 0).OnlyEnforceIf(moved)
    model.Add(destination[source_site] == 1).OnlyEnforceIf(moved.Not())
    return moved


def _add_transition_constraints(
    model: SolverObject,
    architecture: LinearArchitecture,
    source: dict[int, SolverObject],
    destination: dict[int, SolverObject],
    name: str,
) -> SolverObject:
    for src in range(architecture.num_sites):
        reachable_sites = {src, *architecture.neighbors(src)}
        for dst in range(architecture.num_sites):
            if dst not in reachable_sites:
                model.Add(source[src] + destination[dst] <= 1)
    same_terms = []
    for site in range(architecture.num_sites):
        same = model.NewBoolVar(f"{name}_same_s{site}")
        model.Add(same <= source[site])
        model.Add(same <= destination[site])
        model.Add(same >= source[site] + destination[site] - 1)
        same_terms.append(same)
    moved = model.NewBoolVar(name)
    model.Add(sum(same_terms) == 0).OnlyEnforceIf(moved)
    model.Add(sum(same_terms) == 1).OnlyEnforceIf(moved.Not())
    return moved


def _add_transport_kind_constraints(
    model: SolverObject,
    problem: SADDProblem,
    x: dict[tuple[int, int, int], SolverObject],
    move: dict[tuple[int, int], SolverObject],
) -> tuple[dict[tuple[int, int], SolverObject], dict[tuple[int, int, int], SolverObject]]:
    ions = problem.participating_ions
    num_sites = problem.architecture.num_sites
    # The numeric ordering retains each undirected architecture edge once.
    transport_edges = tuple(
        (site, neighbor)
        for site in range(num_sites)
        for neighbor in problem.architecture.neighbors(site)
        if site < neighbor
    )
    shuttle = {}
    swap = {}
    for rel_t in range(problem.duration):
        t_abs = problem.t_start + rel_t
        for index, ion_a in enumerate(ions):
            for ion_b in ions[index + 1 :]:
                variable = model.NewBoolVar(f"swap_i{ion_a}_i{ion_b}_t{rel_t}")
                swap[ion_a, ion_b, rel_t] = variable
                if all((ion, t_abs) in problem.fixed_transport_starts for ion in (ion_a, ion_b)):
                    # Both ions are already carried by a retained transport action here, so this
                    # displacement must not be attributed to a newly synthesized swap.
                    model.Add(variable == 0)
                    continue
                patterns = []
                if rel_t == 0:
                    src_a = problem.start_positions[ion_a]
                    src_b = problem.start_positions[ion_b]
                    if problem.architecture.are_adjacent(src_a, src_b):
                        patterns.append(
                            _add_bool_and(
                                model,
                                (x[ion_a, rel_t, src_b], x[ion_b, rel_t, src_a]),
                                f"swap_pattern_i{ion_a}_i{ion_b}_t{rel_t}",
                            )
                        )
                else:
                    for first_site, second_site in transport_edges:
                        for src_a, src_b in ((first_site, second_site), (second_site, first_site)):
                            patterns.append(
                                _add_bool_and(
                                    model,
                                    (
                                        x[ion_a, rel_t - 1, src_a],
                                        x[ion_b, rel_t - 1, src_b],
                                        x[ion_a, rel_t, src_b],
                                        x[ion_b, rel_t, src_a],
                                    ),
                                    f"swap_pattern_i{ion_a}_i{ion_b}_s{src_a}_t{rel_t}",
                                )
                            )
                model.Add(variable == sum(patterns))

        for ion in ions:
            ion_swaps = [
                variable
                for (ion_a, ion_b, timestep), variable in swap.items()
                if timestep == rel_t and ion in {ion_a, ion_b}
            ]
            variable = model.NewBoolVar(f"shuttle_i{ion}_t{rel_t}")
            shuttle[ion, rel_t] = variable
            # A retained transport action already accounts for its own displacement, so the
            # unchanged schedule stays representable without synthesizing a second one.
            retained_move = int((ion, t_abs) in problem.fixed_transport_starts)
            model.Add(variable + sum(ion_swaps) + retained_move == move[ion, rel_t])
    return shuttle, swap


def _add_bool_and(
    model: SolverObject,
    literals: tuple[SolverObject, ...],
    name: str,
) -> SolverObject:
    result = model.NewBoolVar(name)
    for literal in literals:
        model.Add(result <= literal)
    model.Add(result >= sum(literals) - len(literals) + 1)
    return result


def _add_control_constraints(
    model: SolverObject,
    problem: SADDProblem,
    timeline: CompiledTimeline,
    x: dict[tuple[int, int, int], SolverObject],
    move: dict[tuple[int, int], SolverObject],
    *,
    allow_pulses: bool,
) -> dict[tuple[int, int], SolverObject]:
    processing_zones = problem.architecture.processing_zones or {}
    zone_sites = processing_zones[problem.target_pz]
    control = {}
    for ion in problem.participating_ions:
        for rel_t in range(problem.duration):
            t_abs = problem.t_start + rel_t
            variable = model.NewBoolVar(f"control_x_i{ion}_t{rel_t}")
            control[ion, rel_t] = variable
            if (
                not allow_pulses
                or timeline.ion_gate_busy(ion, t_abs)
                or (ion, t_abs) in problem.fixed_transport_timesteps
            ):
                model.Add(variable == 0)
                continue
            model.Add(sum(x[ion, rel_t, site] for site in zone_sites) >= 1).OnlyEnforceIf(variable)
            model.Add(move[ion, rel_t] == 0).OnlyEnforceIf(variable)
    for rel_t in range(problem.duration):
        if timeline.pz_busy(problem.target_pz, problem.t_start + rel_t):
            for ion in problem.participating_ions:
                model.Add(control[ion, rel_t] == 0)
        model.Add(sum(control[ion, rel_t] for ion in problem.participating_ions) <= 1)
    return control


def _add_operation_duration_constraints(
    model: SolverObject,
    problem: SADDProblem,
    timeline: CompiledTimeline,
    shuttle: dict[tuple[int, int], SolverObject],
    swap: dict[tuple[int, int, int], SolverObject],
    control: dict[tuple[int, int], SolverObject],
) -> None:
    horizon = problem.duration
    for (_ion, start), variable in shuttle.items():
        if start + problem.shuttle_duration > horizon:
            model.Add(variable == 0)
    for (_ion_a, _ion_b, start), variable in swap.items():
        if start + problem.swap_duration > horizon:
            model.Add(variable == 0)
    for (_ion, start), variable in control.items():
        if start + problem.pulse_duration > horizon:
            model.Add(variable == 0)

    for ion in problem.participating_ions:
        for rel_t in range(horizon):
            active = [
                variable
                for (candidate_ion, start), variable in shuttle.items()
                if candidate_ion == ion and start <= rel_t < start + problem.shuttle_duration
            ]
            active.extend(
                variable
                for (ion_a, ion_b, start), variable in swap.items()
                if ion in {ion_a, ion_b} and start <= rel_t < start + problem.swap_duration
            )
            active.extend(
                variable
                for (candidate_ion, start), variable in control.items()
                if candidate_ion == ion and start <= rel_t < start + problem.pulse_duration
            )
            model.Add(sum(active) <= 1)
            t_abs = problem.t_start + rel_t
            if timeline.ion_gate_busy(ion, t_abs) or (ion, t_abs) in problem.fixed_transport_timesteps:
                model.Add(sum(active) == 0)

    for rel_t in range(horizon):
        active_controls = [
            variable for (_ion, start), variable in control.items() if start <= rel_t < start + problem.pulse_duration
        ]
        model.Add(sum(active_controls) <= 1)
        if timeline.pz_busy(problem.target_pz, problem.t_start + rel_t):
            model.Add(sum(active_controls) == 0)


def _add_parity_constraints(
    model: SolverObject,
    problem: SADDProblem,
    control: dict[tuple[int, int], SolverObject],
) -> dict[tuple[int, int], SolverObject]:
    parity = {}
    allowed = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))
    for ion in problem.participating_ions:
        for rel_t in range(problem.duration):
            parity[ion, rel_t] = model.NewBoolVar(f"parity_i{ion}_t{rel_t}")
            if rel_t == 0:
                model.Add(parity[ion, rel_t] == control[ion, rel_t])
            else:
                model.AddAllowedAssignments(
                    [parity[ion, rel_t - 1], control[ion, rel_t], parity[ion, rel_t]],
                    allowed,
                )
    return parity


_CP_SAT_INT64_MAX = 2**63 - 1
_PHASE_OBJECTIVE_WEIGHT = 1_000_000


@dataclass(frozen=True)
class _PhaseTermData:
    """Contain the fixed values and safe domain bound for one phase term."""

    segment: CriticalSegment
    overlap_start: int
    overlap_end: int
    phase_before_overlap: int
    phase_after_opportunity: int
    phase_bound: int


def _add_phase_objective_terms(
    model: SolverObject,
    problem: SADDProblem,
    x: dict[tuple[int, int, int], SolverObject],
    parity: dict[tuple[int, int], SolverObject],
    *,
    secondary_objective_bound: int = 0,
) -> list[SolverObject]:
    """Build one squared-phase objective term per critical segment.

    Returns:
        The squared-phase solver variables to minimize.

    Raises:
        ValueError: If the scaled squared objective would exceed CP-SAT's int64 limit.
    """
    term_data = _phase_term_data(problem)
    objective_bound = (
        sum(data.phase_bound * data.phase_bound for data in term_data) * _PHASE_OBJECTIVE_WEIGHT
        + secondary_objective_bound
    )
    if objective_bound > _CP_SAT_INT64_MAX:
        msg = "scaled SADD objective bound exceeds CP-SAT's int64 limit; reduce SADDConfig.scale"
        raise ValueError(msg)

    terms = []
    for term_index, data in enumerate(term_data):
        segment = data.segment
        expression_terms = []
        for t_abs in range(data.overlap_start, data.overlap_end):
            offset = t_abs - segment.start
            rel_t = t_abs - problem.t_start
            base_sign = segment.toggling_signs[offset]
            for site in range(problem.architecture.num_sites):
                weight = round(problem.scale * base_sign * problem.sensitivity_profile[site])
                expression_terms.append(weight * x[segment.ion, rel_t, site])
                toggled = model.NewBoolVar(f"toggle_x_i{segment.ion}_s{site}_t{rel_t}_seg{term_index}")
                model.Add(toggled <= x[segment.ion, rel_t, site])
                model.Add(toggled <= parity[segment.ion, rel_t])
                model.Add(toggled >= x[segment.ion, rel_t, site] + parity[segment.ion, rel_t] - 1)
                expression_terms.append(-2 * weight * toggled)
        if data.phase_after_opportunity:
            terminal_parity = parity[segment.ion, problem.duration - 1]
            expression_terms.extend((
                data.phase_after_opportunity,
                -2 * data.phase_after_opportunity * terminal_parity,
            ))
        phase = model.NewIntVar(-data.phase_bound, data.phase_bound, f"phase_seg{term_index}")
        model.Add(phase == data.phase_before_overlap + sum(expression_terms))
        square = model.NewIntVar(0, data.phase_bound * data.phase_bound, f"phase_square_seg{term_index}")
        model.AddMultiplicationEquality(square, [phase, phase])
        terms.append(square)
    return terms


def _phase_term_data(problem: SADDProblem) -> tuple[_PhaseTermData, ...]:
    """Derive safe, contribution-based bounds for all phase expressions.

    Returns:
        The fixed contributions and domain bound for each critical segment.
    """
    maximum_overlap_weight = max(
        (abs(round(problem.scale * sensitivity)) for sensitivity in problem.sensitivity_profile),
        default=0,
    )
    result: list[_PhaseTermData] = []
    for segment in problem.phase_segments:
        overlap_start = max(segment.start, problem.t_start)
        overlap_end = min(segment.end, problem.t_end)
        phase_before_overlap = sum(
            round(
                problem.scale
                * segment.toggling_signs[t_abs - segment.start]
                * segment.sensitivities[t_abs - segment.start]
            )
            for t_abs in range(segment.start, overlap_start)
        )
        phase_after_opportunity = sum(
            round(
                problem.scale
                * segment.toggling_signs[t_abs - segment.start]
                * segment.sensitivities[t_abs - segment.start]
            )
            for t_abs in range(max(overlap_end, problem.t_end), segment.end)
        )
        overlap_bound = (overlap_end - overlap_start) * maximum_overlap_weight
        result.append(
            _PhaseTermData(
                segment=segment,
                overlap_start=overlap_start,
                overlap_end=overlap_end,
                phase_before_overlap=phase_before_overlap,
                phase_after_opportunity=phase_after_opportunity,
                phase_bound=abs(phase_before_overlap) + overlap_bound + abs(phase_after_opportunity),
            )
        )
    return tuple(result)


def _selected_site(
    solver: SolverObject,
    x: dict[tuple[int, int, int], SolverObject],
    ion: int,
    rel_t: int,
    num_sites: int,
) -> int:
    for site in range(num_sites):
        if solver.Value(x[ion, rel_t, site]):
            return site
    msg = "solver returned no selected site for an occupied ion"
    raise ValueError(msg)


def _decode_transport_actions(
    problem: SADDProblem,
    trajectories: dict[int, tuple[int, ...]],
) -> tuple[tuple[int, Action], ...]:
    actions: list[tuple[int, Action]] = []
    previous = dict(problem.start_positions)
    for rel_t in range(problem.duration):
        t_action = problem.t_start + rel_t
        target = {ion: trajectory[rel_t] for ion, trajectory in trajectories.items()}
        fixed_transport_ions = {
            ion for ion in problem.participating_ions if (ion, t_action) in problem.fixed_transport_timesteps
        }
        actions.extend(
            _ordered_transport_actions_for_transition(
                t_action,
                {ion: site for ion, site in previous.items() if ion not in fixed_transport_ions},
                {ion: site for ion, site in target.items() if ion not in fixed_transport_ions},
            )
        )
        previous = dict(target)
    return tuple(actions)


def _ordered_transport_actions_for_transition(
    t_action: int,
    previous: dict[int, int],
    target: dict[int, int],
) -> list[tuple[int, Action]]:
    current = dict(previous)
    moves = {ion: (previous[ion], target[ion]) for ion in previous if previous[ion] != target[ion]}
    actions: list[tuple[int, Action]] = []
    while moves:
        swap = _find_swap(moves)
        if swap is not None:
            ion, other = swap
            src, dst = moves.pop(ion)
            moves.pop(other)
            actions.append((t_action, PhysicalSwap(ion_a=ion, ion_b=other, pos_a=src, pos_b=dst)))
            current[ion], current[other] = current[other], current[ion]
            continue
        occupied = set(current.values())
        shuttle_ion = next((ion for ion, (_src, dst) in sorted(moves.items()) if dst not in occupied), None)
        if shuttle_ion is None:
            msg = (
                f"could not order synchronous transport layer at t={t_action}: previous={previous!r} target={target!r}"
            )
            raise ValueError(msg)
        src, dst = moves.pop(shuttle_ion)
        actions.append((t_action, Shuttle(shuttle_ion, src, dst)))
        current[shuttle_ion] = dst
    return actions


def _find_swap(moves: dict[int, tuple[int, int]]) -> tuple[int, int] | None:
    for ion, (src, dst) in sorted(moves.items()):
        for other, (other_src, other_dst) in sorted(moves.items()):
            if ion < other and src == other_dst and dst == other_src:
                return ion, other
    return None


def _materialize_solution(
    problem: SADDProblem,
    transport_actions: tuple[tuple[int, Action], ...],
    pulse_timesteps: dict[int, tuple[int, ...]],
) -> tuple[Schedule | None, dict[int, tuple[int, ...]], str, str | None]:
    try:
        updated, pulse_action_ids = _materialize_and_validate(problem, transport_actions, pulse_timesteps)
    except Exception as error:  # ruff: ignore[catch-exception-or-base-exception] - Validation details are part of the solver result.
        return None, {}, "invalid", str(error)
    return updated, pulse_action_ids, "valid", None


def _materialize_and_validate(
    problem: SADDProblem,
    transport_actions: tuple[tuple[int, Action], ...],
    pulse_timesteps: dict[int, tuple[int, ...]],
) -> tuple[Schedule, dict[int, tuple[int, ...]]]:
    updated, pulse_action_ids = _rewrite_control_window(problem, transport_actions, pulse_timesteps)
    if not is_schedule_valid(updated, problem.architecture):
        msg = "decoded solution fails full schedule replay validation"
        raise ValueError(msg)
    updated_timeline = build_timeline(updated, problem.architecture)
    original_timeline = build_timeline(problem.schedule, problem.architecture)
    if (
        updated_timeline.state_at(problem.schedule.end_time).positions
        != original_timeline.state_at(problem.schedule.end_time).positions
    ):
        msg = "decoded solution changes final ion positions"
        raise ValueError(msg)
    return updated, pulse_action_ids


def _rewrite_control_window(
    problem: SADDProblem,
    transport_actions: tuple[tuple[int, Action], ...],
    pulse_timesteps: dict[int, tuple[int, ...]],
) -> tuple[Schedule, dict[int, tuple[int, ...]]]:
    timeline = build_timeline(problem.schedule, problem.architecture)
    decoded_transport_by_time: dict[int, list[Action]] = {}
    for timestep, action in transport_actions:
        decoded_transport_by_time.setdefault(timestep, []).append(action)
    pulses_by_time: dict[int, list[Rx]] = {}
    for ion, timesteps in pulse_timesteps.items():
        for timestep in timesteps:
            pulses_by_time.setdefault(timestep, []).append(Rx(ion=ion, theta=pi))

    # The decoded transport moves ions, so a pulse occupies the zone of its
    # rewritten position, not of its position in the input schedule.
    transport_only, _ = _rewritten_actions(problem, timeline, decoded_transport_by_time, {}, None)
    rewritten_timeline = build_timeline(
        rebuild_schedule(problem.schedule, transport_only),
        problem.architecture,
    )
    new_actions, pulse_action_ids = _rewritten_actions(
        problem,
        timeline,
        decoded_transport_by_time,
        pulses_by_time,
        rewritten_timeline,
    )
    return rebuild_schedule(problem.schedule, new_actions), {
        ion: tuple(pulse_action_ids.get(ion, ())) for ion in pulse_timesteps
    }


def _rewritten_actions(
    problem: SADDProblem,
    timeline: CompiledTimeline,
    decoded_transport_by_time: dict[int, list[Action]],
    pulses_by_time: dict[int, list[Rx]],
    rewritten_timeline: CompiledTimeline | None,
) -> tuple[list[ScheduledAction], dict[int, list[int]]]:
    """Merge decoded transport and pulses with the retained input actions.

    Args:
        problem: Control-window problem that owns the input schedule.
        timeline: Timeline of the input schedule.
        decoded_transport_by_time: Decoded transport actions keyed by start time.
        pulses_by_time: Decoded pulses keyed by start time.
        rewritten_timeline: Timeline of the transport-rewritten schedule, which
            supplies the pulse positions. Required whenever pulses are present.

    Returns:
        The ordered scheduled actions and the identifiers of inserted pulses.
    """
    participant_set = set(problem.participating_ions)
    action_ids = count(problem.schedule.next_action_id)
    pulse_action_ids: dict[int, list[int]] = {}
    new_actions: list[ScheduledAction] = []
    for timestep in range(problem.schedule.start_time, problem.schedule.end_time + 1):
        if problem.t_start <= timestep < problem.t_end:
            new_actions.extend(
                ScheduledAction(
                    next(action_ids),
                    action,
                    start_time=timestep,
                    duration=problem.architecture.action_duration(action),
                )
                for action in decoded_transport_by_time.get(timestep, ())
            )
            for action in pulses_by_time.get(timestep, ()):
                action_id = next(action_ids)
                state = cast("CompiledTimeline", rewritten_timeline).state_at(timestep)
                new_actions.append(
                    ScheduledAction(
                        action_id,
                        action,
                        start_time=timestep,
                        duration=problem.pulse_duration,
                        processing_zone_id=problem.architecture.action_processing_zone(action, state),
                    )
                )
                pulse_action_ids.setdefault(action.ion, []).append(action_id)
        original_at_time = timeline.scheduled_action_at(timestep) or ()
        for item in original_at_time:
            action = item.action
            transport_ions = set(action.ions) if isinstance(action, TransportAction) else set()
            if (
                problem.t_start <= timestep < problem.t_end
                and transport_ions.intersection(participant_set)
                and transport_ions.issubset(participant_set)
                and item.end_time <= problem.t_end
            ):
                continue
            new_actions.append(item)
    return new_actions, pulse_action_ids


def _objective_for_result(
    program: Schedule,
    problem: SADDProblem,
    pulse_action_ids: dict[int, tuple[int, ...]],
) -> float:
    # Only inserted pulses carry a Pauli frame. Synthesized transport is also new,
    # so the set of new action identifiers is not a usable pulse identity.
    inserted_pulse_ids = frozenset(action_id for action_ids in pulse_action_ids.values() for action_id in action_ids)
    trace = compute_critical_segments(
        program,
        problem.architecture,
        local_pulse_action_ids=problem.local_pulse_action_ids.union(inserted_pulse_ids),
    )
    segment_keys = {(segment.ion, segment.index, segment.start, segment.end) for segment in problem.phase_segments}
    return sum(
        segment.squared_phase
        for segment in trace.segments
        if (segment.ion, segment.index, segment.start, segment.end) in segment_keys
    )


__all__ = ["SADDProblem", "SADDSolution", "build_sadd_problem", "solve_sadd_problem"]
