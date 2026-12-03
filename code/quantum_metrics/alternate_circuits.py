import pennylane as qml
import numpy as np
N_QUBITS = 4


# ============================================================
# Circuit definitions (statevector for fidelity computation)
# ============================================================

dev0 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev0)
def qlstm_circuit(inputs,weights):
    layers=1
    ry_params = [np.arctan(feature) for feature in inputs]
    rz_params = [np.arctan(feature**2) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[i], wires=i)
        qml.RZ(rz_params[i], wires=i)

    for j in range(layers):

        # Entangling layer
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

        # Variational layer
        for i in range(N_QUBITS):
            qml.RX(weights[j][0][i], wires=i)
            qml.RY(weights[j][1][i], wires=i)
            qml.RZ(weights[j][2][i], wires=i)

    return qml.state()


dev1 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev1)
def CRx_circuit(inputs,weights):
    layers=1
    ry_params = [np.arctan(feature) for feature in inputs]
    rz_params = [np.arctan(feature**2) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[i], wires=i)
        qml.RZ(rz_params[i], wires=i)

    for j in range(layers):

        # Entangling layer
        for i in range(N_QUBITS):
            qml.CRX(weights[j][3][i],wires=[i,(i + 1) % N_QUBITS])

        # Variational layer
        for i in range(N_QUBITS):
            qml.RX(weights[j][0][i], wires=i)
            qml.RY(weights[j][1][i], wires=i)
            qml.RZ(weights[j][2][i], wires=i)

    return qml.state()


dev2 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev2)
def C14_circuit(inputs, weights):

    # Encoding
    ry_params = [np.arctan(feature) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[i], wires=i)

    # Variational block
    for i in range (N_QUBITS):
        qml.RY(weights[0][i], wires=i)

    for i in range(N_QUBITS-1,-1,-1):
        qml.CRX(weights[1][i], wires=[i, (i + 1) % N_QUBITS])

    for i in range (N_QUBITS):
        qml.RY(weights[2][i], wires=i)

    for i in range(N_QUBITS):
        qml.CRX(weights[3][i], wires=[(i + N_QUBITS - 1) % N_QUBITS, (i + N_QUBITS - 2) % N_QUBITS])
    
    return qml.state()


dev3 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev3)
def C6_circuit(inputs, weights):
    rotations = N_QUBITS + 3

    # Encoding
    ry_params = [np.arctan(feature) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[i], wires=i)

    # Variational block
    for i in range(N_QUBITS):
        qml.RX(weights[i][i], wires=i)

    for i in range (N_QUBITS):
        qml.RZ(weights[rotations-1][i], wires=i)

    for i in range(N_QUBITS):
        for j in range(N_QUBITS):
            if (j!=i):
                qml.CRX(weights[i][j], wires=[N_QUBITS-1-i, N_QUBITS-1-j])

    for i in range (N_QUBITS):
        qml.RX(weights[rotations-2][i], wires=i)

    for i in range (N_QUBITS):
        qml.RZ(weights[rotations-3][i], wires=i)
    
    return qml.state()

# ============================================================
# Circuit metadata
# ============================================================
CIRCUITS = {
    'QLSTM' : {
        'circuit': qlstm_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (1, 3, N_QUBITS),
        'n_quantum_params': 3 * 1 * N_QUBITS,
        'description': 'Modified LSTM VQC',
        'gates_param': 'n(4L+3)'
    },
    'CRx' : {
        'circuit': CRx_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (1, 4, N_QUBITS),
        'n_quantum_params': 4 * 1 * N_QUBITS,
        'description': 'VQC with Controlled Rx gates instead of CNOT',
        'gates_param': 'n(4L+3)'
    },
    'C14' : {
        'circuit': C14_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (4, N_QUBITS),
        'n_quantum_params': 4 * 1 * N_QUBITS,
        'description': 'Circuit 14 of Expressibility paper',
        'gates_param': '2n(2L+1)'
    },
    'C6' : {
        'circuit': C6_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (N_QUBITS+3, N_QUBITS),
        'n_quantum_params': (N_QUBITS+3) * 1 * N_QUBITS,
        'description': 'Circuit 6 of Expressibility paper',
        'gates_param': 'n^2+n(3L+2)'
    },
}