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
def dr1_1_circuit(inputs,weights):
    layers=1
    ry_params = [np.arctan(feature) for feature in inputs]
    rz_params = [np.arctan(feature**2) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)

    for j in range(layers):
        for i in range(N_QUBITS):
            qml.RY(ry_params[i], wires=i)
            qml.RZ(rz_params[i], wires=i)

        # Entangling layer
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

        # Variational layer
        for i in range(N_QUBITS):
            qml.RX(weights[j][0][i], wires=i)
            qml.RY(weights[j][1][i], wires=i)
            qml.RZ(weights[j][2][i], wires=i)

    return qml.state()



dev2 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev2)
def dr1_2_circuit(inputs,weights):
    layers=2
    ry_params = [np.arctan(feature) for feature in inputs]
    rz_params = [np.arctan(feature**2) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)

    for j in range(layers):
        for i in range(N_QUBITS):
            qml.RY(ry_params[i], wires=i)
            qml.RZ(rz_params[i], wires=i)

        # Entangling layer
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

        # Variational layer
        for i in range(N_QUBITS):
            qml.RX(weights[j][0][i], wires=i)
            qml.RY(weights[j][1][i], wires=i)
            qml.RZ(weights[j][2][i], wires=i)

    return qml.state()


dev3 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev3)
def dr1_3_circuit(inputs,weights):
    layers=3
    ry_params = [np.arctan(feature) for feature in inputs]
    rz_params = [np.arctan(feature**2) for feature in inputs]
    for i in range(N_QUBITS):
        qml.Hadamard(i)

    for j in range(layers):
        for i in range(N_QUBITS):
            qml.RY(ry_params[i], wires=i)
            qml.RZ(rz_params[i], wires=i)

        # Entangling layer
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i,(i + 1) % N_QUBITS])

        # Variational layer
        for i in range(N_QUBITS):
            qml.RX(weights[j][0][i], wires=i)
            qml.RY(weights[j][1][i], wires=i)
            qml.RZ(weights[j][2][i], wires=i)

    return qml.state()



dev4 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev4)
def dr2_1_circuit(inputs,weights):
    layers=1
    for i in range(N_QUBITS):
        qml.Hadamard(i)

    for j in range(layers):
        for i in range(N_QUBITS):
            ry_param = weights[j][2][i] * inputs[i] + weights[j][3][i]
            qml.RY(ry_param, wires=i)
            qml.RX(weights[j][0][i], wires=i)
            qml.RZ(weights[j][1][i], wires=i)

        # Entangling layer
        if j < N_QUBITS-1:
            for i in range(N_QUBITS):
                qml.CNOT(wires=[i,(i + 1) % N_QUBITS])


    return qml.state()


dev5 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev5)
def dr2_2_circuit(inputs,weights):
    layers=2
    for i in range(N_QUBITS):
        qml.Hadamard(i)

    for j in range(layers):
        for i in range(N_QUBITS):
            ry_param = weights[j][2][i] * inputs[i] + weights[j][3][i]
            qml.RY(ry_param, wires=i)
            qml.RX(weights[j][0][i], wires=i)
            qml.RZ(weights[j][1][i], wires=i)

        # Entangling layer
        if j < N_QUBITS-1:
            for i in range(N_QUBITS):
                qml.CNOT(wires=[i,(i + 1) % N_QUBITS])


    return qml.state()


dev6 = qml.device("default.qubit",wires=N_QUBITS)
@qml.qnode(dev6)
def dr2_3_circuit(inputs,weights):
    layers=3
    for i in range(N_QUBITS):
        qml.Hadamard(i)

    for j in range(layers):
        for i in range(N_QUBITS):
            ry_param = weights[j][2][i] * inputs[i] + weights[j][3][i]
            qml.RY(ry_param, wires=i)
            qml.RX(weights[j][0][i], wires=i)
            qml.RZ(weights[j][1][i], wires=i)

        # Entangling layer
        if j < N_QUBITS-1:
            for i in range(N_QUBITS):
                qml.CNOT(wires=[i,(i + 1) % N_QUBITS])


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
    'DR1_1' : {
        'circuit': dr1_1_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (1, 3, N_QUBITS),
        'n_quantum_params': 3 * 1 * N_QUBITS,
        'description': 'Data Reuplaoding first circuit with 1 layer',
        'gates_param': 'n(6L+1)'
    },
    'DR1_2' : {
        'circuit': dr1_2_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (2, 3, N_QUBITS),
        'n_quantum_params': 3 * 2 * N_QUBITS,
        'description': 'Data Reuplaoding first circuit with 2 layers',
        'gates_param': 'n(6L+1)'
    },
    'DR1_3' : {
        'circuit': dr1_3_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (3, 3, N_QUBITS),
        'n_quantum_params': 3 * 3 * N_QUBITS,
        'description': 'Data Reuplaoding first circuit with 3 layers',
        'gates_param': 'n(6L+1)'
    },
    'DR2_1' : {
        'circuit': dr2_1_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (1, 4, N_QUBITS),
        'n_quantum_params': 4 * 1 * N_QUBITS,
        'description': 'Data Reuplaoding second circuit with 1 layer',
        'gates_param': 'n(4L+1)'
    },
    'DR2_2' : {
        'circuit': dr2_2_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (2, 4, N_QUBITS),
        'n_quantum_params': 4 * 2 * N_QUBITS,
        'description': 'Data Reuplaoding second circuit with 2 layers',
        'gates_param': 'n(4L+1)'
    },
    'DR2_3' : {
        'circuit': dr2_3_circuit,
        'n_qubits': N_QUBITS,
        'input_shape': (N_QUBITS,),
        'weight_shape': (3, 4, N_QUBITS),
        'n_quantum_params': 4 * 3 * N_QUBITS,
        'description': 'Data Reuplaoding second circuit with 3 layers',
        'gates_param': 'n(4L+1)'
    }
}