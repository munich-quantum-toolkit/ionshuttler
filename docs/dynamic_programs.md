---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# Dynamic Programs

A dynamic program measures ions during execution and chooses later operations
from the outcomes. Besides gates, it contains mid-circuit measurements, resets,
conditional branches (`if`/`else`), loops with a fixed number of iterations
(`for`), and conditional loops (`while`).
{py:func}`~mqt.ionshuttler.dynamic.compiler.compile_program` compiles such a
program for a Grid or Linear architecture. The result holds one precompiled
schedule for every straight-line part of the program and keeps the condition of
every conditional branch and conditional loop, so the control system only
selects the next schedule when an outcome arrives.

## Reading programs with MQT Core

Install the `dynamic` extra to read OpenQASM 3 programs with MQT Core:

```console
uv pip install "mqt.ionshuttler[dynamic]"
```

{py:func}`~mqt.ionshuttler.dynamic.qco.program_from_qasm` imports the program
with MQT Core, synthesizes the native gates `rx`, `ry`, `rz`, and `rxx` together
with measurement and reset, and reads the outcome. Linear architectures support
`rzz` instead of `rxx` by default, so pass `gates=(Rx, Ry, Rz, Rzz)` to
synthesize a program for both architectures. Ion `k` is qubit `k` of the
OpenQASM program, also when MQT Core places the qubits on other sites during
synthesis.

```python
from mqt.ionshuttler.dynamic import program_from_qasm

program = program_from_qasm(
    """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[1] c;
h q[0];
c[0] = measure q[0];
if (c[0]) { x q[1]; }
"""
)
```

If you already have QCO text after native-gate synthesis, use
{py:func}`~mqt.ionshuttler.dynamic.qco.parse_program` instead. Programs can also
be built directly from circuits and branches:

```{code-cell} ipython3
from mqt.ionshuttler.circuit import Circuit
from mqt.ionshuttler.core.gates import Measure, Rx, Rxx
from mqt.ionshuttler.dynamic import Branch, Condition, Program, compile_program
from mqt.ionshuttler.grid import GridCompiler, square_grid

entangle_and_measure = Circuit(
    num_ions=2,
    gates=(Rxx(ion_a=0, ion_b=1, theta=0.5, gate_id=0), Measure(ion=0, outcome=0, gate_id=1)),
    predecessors=(frozenset(), frozenset({0})),
)
correction = Circuit(num_ions=2, gates=(Rx(ion=1, theta=0.5, gate_id=0),), predecessors=(frozenset(),))
program = Program(
    num_ions=2,
    steps=(entangle_and_measure, Branch(Condition.measured(0), (correction,))),
)

architecture = square_grid(2, processing_zone_segments=("h:0:0",), segment_capacity=2)
result = compile_program(program, GridCompiler(architecture), feedback_delay=2)
result.validate()
for summary in result.path_summaries():
    print(summary)
```

## Execution model

- {py:class}`~mqt.ionshuttler.core.gates.Measure` and
  {py:class}`~mqt.ionshuttler.core.gates.Reset` are timed operations in a
  processing zone. Their durations come from
  {py:class}`~mqt.ionshuttler.core.gates.GateTiming`, and each processing zone
  declares whether it supports them.
- A {py:class}`~mqt.ionshuttler.dynamic.program.Condition` is a logic expression
  over measurement outcomes, built from `Condition.measured(n)` with `&`, `|`,
  `^`, and `~`. Integer counters and register comparisons in OpenQASM become
  such expressions, so a condition can read any number of outcomes.
- A {py:class}`~mqt.ionshuttler.dynamic.program.Branch` is a conditional branch
  (`if`/`else`). It starts no earlier than `feedback_delay` after the last
  measurement that its condition reads.
- Both sides of a conditional branch start from the placement before it. When
  later steps follow the branch, both sides return to that placement as the
  target placement of their last circuit, so the program continues from the same
  placement on every path.
- A {py:class}`~mqt.ionshuttler.dynamic.program.Loop` is either a loop with a
  fixed number of iterations (`for`) or a conditional loop (`while`), which
  repeats its steps while a condition holds. Its body is compiled once and
  returns to the placement in which the loop starts, so every iteration runs the
  same schedules. Outcomes measured inside a loop are keyed by outcome number
  and iteration, such as `(3, 0)`.
- {py:meth}`~mqt.ionshuttler.dynamic.compiler.ProgramResult.validate` checks
  each precompiled schedule against its circuit, replays it once, and checks
  that it starts from every state in which the schedules before it can end. This
  covers every path, also through many loop iterations.
- `paths` and `path_summaries` list paths explicitly. A conditional loop needs
  `max_iterations` there; longer paths are left out.
- The Grid compiler lets commuting gates of a circuit change order by default.
  The Linear compiler keeps the circuit order by default. The `dependency_mode`
  setting of each compiler configuration selects the behavior.

A branch side or a loop body can fail to reach the placement where the program
continues, for example if the Grid compiler finds no movement sequence within
`max_routing_states`. The result then has status `FAILED`, and its message names
the failing branch side or loop.

## Compiling along a predicted path

Each circuit compiles on its own by default, so transport for a circuit after a
conditional branch starts only when the outcomes that its condition reads are
known. Often one outcome is much more likely, for example a trivial syndrome in
error correction. With `predicted_outcome`, the compiler assumes that every
measurement that a condition reads returns this value. It compiles the circuits
of this predicted path as one circuit, so transport for later circuits can start
while earlier circuits still run. Gates of a circuit still start only after
every gate of the circuits before it ends, and the result keeps one schedule per
circuit. The other side of each branch on the predicted path starts from the
placement that the predicted path reaches at the branch. When later steps
follow, it ends in the placement where the predicted path continues. A loop ends
a predicted path; its body is compiled along its own predicted path.

```python
result = compile_program(program, GridCompiler(architecture), feedback_delay=2, predicted_outcome=0)
result.validate()
```

The predicted path is often shorter than with separate circuits, and other paths
can get longer. Compile both ways and compare the path summaries to pick one for
a given objective.

## Using another compiler

`compile_program` does not depend on the Grid or Linear compiler. It accepts
every compiler with the interface
{py:class}`~mqt.ionshuttler.core.compiler.Compiler`: an `architecture` that
replays schedules and a `compile` method that compiles one circuit from
`initial_placement` to `target_placement`. The interface lists the conditions
that such a compiler must meet, and
{py:meth}`~mqt.ionshuttler.dynamic.compiler.ProgramResult.validate` checks the
resulting schedules. A new compilation method for Grid or Linear works with
dynamic programs without changes to `compile_program`.
