"""Regression tests for normalizing circuit labels and gate parameters."""

from enum import IntEnum
from math import sin

import numpy as np
import pytest

from marqov import Circuit, LocalExecutor


class Wire(IntEnum):
    FIRST = 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flipped", "other", "expected"),
    [
        (np.int64(0), 1, "10"),
        (np.int32(1), np.int64(0), "01"),
        (Wire.FIRST, 1, "10"),
    ],
)
async def test_integral_subclasses_keep_bit_positions(flipped, other, expected):
    result = await LocalExecutor().execute(Circuit().x(flipped).z(other), shots=4)
    assert result.counts == {expected: 4}


def test_qiskit_export_keeps_wire_index():
    exported = Circuit().x(np.int64(0)).z(1).to_qiskit()
    instruction = exported.data[0]
    assert instruction.operation.name == "x"
    assert exported.find_bit(instruction.qubits[0]).index == 0


def test_braket_export_keeps_wire_index():
    exported = Circuit().x(np.int64(0)).z(1).to_braket()
    instruction = exported.instructions[0]
    assert instruction.operator.name == "X"
    assert list(instruction.target) == [0]


def test_cirq_export_uses_line_qubits():
    import cirq

    exported = Circuit().x(np.int64(0)).z(1).to_cirq()
    assert exported.all_qubits() == set(cirq.LineQubit.range(2))
    assert next(exported.all_operations()) == cirq.X(cirq.LineQubit(0))


def test_numpy_float_angle_matches_analytic_and_restored_circuits():
    angle = np.float32(1e10)
    original = Circuit().h(0).rz(angle, 0).h(0)
    restored = Circuit.from_dict(original.to_dict())
    expected = sin(float(angle) / 2) ** 2
    assert original.simulate().probabilities()[1] == pytest.approx(expected, abs=1e-9, rel=0)
    assert restored.simulate().probabilities()[1] == pytest.approx(expected, abs=1e-9, rel=0)


def test_dictionary_import_normalizes_qubits_and_angles():
    angle = np.float32(1e10)
    restored = Circuit.from_dict({
        "gates": [
            {"gate": "H", "qubits": [np.int64(0)]},
            {"gate": "Rz", "qubits": [np.int64(0)], "params": [angle]},
            {"gate": "H", "qubits": [np.int64(0)]},
            {"gate": "Z", "qubits": [1]},
        ],
    })
    probabilities = restored.simulate().probabilities()
    assert probabilities[1, 0] == pytest.approx(sin(float(angle) / 2) ** 2, abs=1e-9, rel=0)


@pytest.mark.parametrize("label", [True, np.bool_(False), np.int64(-1), 1.5])
def test_invalid_labels_still_fail_at_width_lookup(label):
    circuit = Circuit().x(label)
    with pytest.raises(ValueError, match="qubit labels must be nonnegative integers"):
        _ = circuit.num_qubits
