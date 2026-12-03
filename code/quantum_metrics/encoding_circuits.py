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
def enc1_circuit(inputs,weights):

    ry_params = [np.arctan(feature) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[i], wires=i)

    # Entangling layer
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

    # Variational layer
    for i in range(N_QUBITS):
        qml.RX(weights[0][i], wires=i)
        qml.RY(weights[1][i], wires=i)
        qml.RZ(weights[2][i], wires=i)

    return qml.state()


dev2 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev2)
def enc2_circuit(inputs,weights):

    ry_params = [np.arctan(feature) for feature in inputs]
    rz_params = [np.arctan(feature**2) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[i], wires=i)
        qml.RZ(rz_params[i], wires=i)
        qml.RY(weights[3][i], wires=i)

    # Entangling layer
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

    # Variational layer
    for i in range(N_QUBITS):
        qml.RX(weights[0][i], wires=i)
        qml.RY(weights[1][i], wires=i)
        qml.RZ(weights[2][i], wires=i)

    return qml.state()


dev3 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev3)
def enc_mul1_circuit(inputs,weights):

    ry_params = [np.arctan(feature) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[3*i], wires=i)
        qml.RY(ry_params[3*i+1], wires=i)
        qml.RY(ry_params[3*i+2], wires=i)

    # Entangling layer
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

    # Variational layer
    for i in range(N_QUBITS):
        qml.RX(weights[0][i], wires=i)
        qml.RY(weights[1][i], wires=i)
        qml.RZ(weights[2][i], wires=i)

    return qml.state()


dev4 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev4)
def enc_mul2_circuit(inputs,weights):

    ry_params = [np.arctan(feature) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)
        qml.RY(ry_params[6*i], wires=i)
        qml.RY(ry_params[6*i+1], wires=i)
        qml.RY(ry_params[6*i+2], wires=i)

    # Entangling layer
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

    for i in range(N_QUBITS):
        qml.RY(ry_params[6*i+3], wires=i)
        qml.RY(ry_params[6*i+4], wires=i)
        qml.RY(ry_params[6*i+5], wires=i)

    # Entangling layer
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

    # Variational layer
    for i in range(N_QUBITS):
        qml.RX(weights[0][i], wires=i)
        qml.RY(weights[1][i], wires=i)
        qml.RZ(weights[2][i], wires=i)

    return qml.state()


dev5 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev5)
def enc_amp_circuit(inputs,weights):

    wires = [i for i in range(N_QUBITS)]
    qml.AmplitudeEmbedding(inputs, wires=wires, normalize=True)

        # Entangling layer
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

    # Variational layer
    for i in range(N_QUBITS):
        qml.RX(weights[0][i], wires=i)
        qml.RY(weights[1][i], wires=i)
        qml.RZ(weights[2][i], wires=i)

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
    'Enc1' : {
        'circuit': enc1_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (3, N_QUBITS),
        'n_quantum_params': 3 * 1 * N_QUBITS,
        'description': 'VQC without square term in encoding',
        'gates_param': '2n(2L+1)'
    },
    'Enc2' : {
        'circuit': enc2_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (4, N_QUBITS),
        'n_quantum_params': 4 * 1 * N_QUBITS,
        'description': 'VQC with additional parametric rotation in encoding',
        'gates_param': '4n(L+1)'
    },
    'Enc_mul1' : {
        'circuit': enc_mul1_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (3*N_QUBITS,),
        'weight_shape': (3, N_QUBITS),
        'n_quantum_params': 3 * 1 * N_QUBITS,
        'description': 'VQC with multiple angle encoding (3 elements per qubit)',
        'gates_param': '4n(L+1)'
    },
    'Enc_mul2' : {
        'circuit': enc_mul2_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (6*N_QUBITS,),
        'weight_shape': (3, N_QUBITS),
        'n_quantum_params': 3 * 1 * N_QUBITS,
        'description': 'VQC with multiple angle encoding (6 elements per qubit)',
        'gates_param': '4n(L+2)'
    },
    'Enc_amp' : {
        'circuit': enc_amp_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (2**N_QUBITS,),
        'weight_shape': (3, N_QUBITS),
        'n_quantum_params': 3 * 1 * N_QUBITS,
        'description': 'VQC with multiple amplitude encoding',
        'gates_param': '4(nL+2^n-1)'
    },

}