import pennylane as qml
import torch
import torch.nn as nn
import math


# ============================ MODEL N1 ===============================
# ====================================================================
# ====================================================================

# Encoding multiple elements per qubit

class modelN1(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3  # Number of rotations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry = nn.Linear(input_size + hidden_size, 3*self.n_qubits)
        self.transform = nn.Linear(self.n_qubits, 3*self.n_qubits)
        self.exit = nn.Linear(3*self.n_qubits, self.hidden_size * 4)

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            # Encoding
            params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(params[3*i], wires=self.wires[i])
                qml.RZ(params[3*i+1], wires=self.wires[i])
                qml.RX(params[3*i+2], wires=self.wires[i])

            # Variational block
            qml.layer(self._ansatz, self.n_qlayers, weights, wires_type=self.wires)

            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.wires]

        weight_shapes = {"weights": (self.n_qlayers, self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def _ansatz(self, params, wires_type):
        # Entangling layer
        for k in range(self.n_esteps):
            for i in range(self.n_qubits):
                qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

        # Variational layer
        for i in range(self.n_qubits):
            qml.RX(params[0][i], wires=wires_type[i])
            qml.RY(params[1][i], wires=wires_type[i])
            qml.RZ(params[2][i], wires=wires_type[i])

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry(combined)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)



# ============================ MODEL N1_1 ===============================
# ====================================================================
# ====================================================================

# Encoding multiple elements per qubit

class modelN1_1(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3  # Number of rotations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry = nn.Linear(input_size + hidden_size, 6*self.n_qubits)
        self.transform = nn.Linear(self.n_qubits, 6*self.n_qubits)
        self.exit = nn.Linear(6*self.n_qubits, self.hidden_size * 4)

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            # Encoding
            params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(params[6*i], wires=self.wires[i])
                qml.RZ(params[6*i+1], wires=self.wires[i])
                qml.RX(params[6*i+2], wires=self.wires[i])

            # Entangling layer
            for i in range(self.n_qubits):
                qml.CNOT(wires=[self.wires[i], self.wires[(i + 1) % self.n_qubits]])

            # Encoding of the rest of the elements
            for i in range(self.n_qubits):
                qml.RY(params[6*i+3], wires=self.wires[i])
                qml.RZ(params[6*i+4], wires=self.wires[i])
                qml.RX(params[6*i+5], wires=self.wires[i])

            # Variational block
            qml.layer(self._ansatz, self.n_qlayers, weights, wires_type=self.wires)


            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.wires]

        weight_shapes = {"weights": (self.n_qlayers, self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def _ansatz(self, params, wires_type):
        # Entangling layer
        for k in range(self.n_esteps):
            for i in range(self.n_qubits):
                qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

        # Variational layer
        for i in range(self.n_qubits):
            qml.RX(params[0][i], wires=wires_type[i])
            qml.RY(params[1][i], wires=wires_type[i])
            qml.RZ(params[2][i], wires=wires_type[i])

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry(combined)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)


# ============================ MODEL N2 ===============================
# ====================================================================
# ====================================================================

# More measurements per qubit

class modelN2(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3  # Number of ratations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry = nn.Linear(input_size + hidden_size, self.n_qubits)
        self.transform = nn.Linear(2*self.n_qubits-1, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            # Encoding
            ry_params = [torch.arctan(feature) for feature in features]
            rz_params = [torch.arctan(feature**2) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(ry_params[i], wires=self.wires[i])
                qml.RZ(rz_params[i], wires=self.wires[i])

            # Variational block
            qml.layer(self._ansatz, self.n_qlayers, weights, wires_type=self.wires)

            # Measurement (total of 2*n_qubits-1 measurements)
            ret = []
            for i in range(self.n_qubits): 
                ret.append(qml.expval(qml.PauliZ(wires=i)))

            for i in range(self.n_qubits-1):
                ret.append(qml.expval(qml.PauliZ(wires=i) @ qml.PauliZ(wires=i+1)))

            return ret

        weight_shapes = {"weights": (self.n_qlayers, self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def _ansatz(self, params, wires_type):
        # Entangling layer
        for k in range(self.n_esteps):
            for i in range(self.n_qubits):
                qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

        # Variational layer
        for i in range(self.n_qubits):
            qml.RX(params[0][i], wires=wires_type[i])
            qml.RY(params[1][i], wires=wires_type[i])
            qml.RZ(params[2][i], wires=wires_type[i])

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry(combined)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)



# ============================ MODEL N3 ===============================
# ====================================================================
# ====================================================================

# Amplitude encoding

class modelN3(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3  # Number of rotations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry = nn.Linear(input_size + hidden_size, 2**self.n_qubits)
        self.transform = nn.Linear(self.n_qubits, 2**self.n_qubits)
        self.exit = nn.Linear(2**self.n_qubits, self.hidden_size * 4)

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Amplitude encoding
            qml.AmplitudeEmbedding(inputs, wires=self.wires, normalize=True)

            # Variational block
            qml.layer(self._ansatz, self.n_qlayers, weights, wires_type=self.wires)

            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.wires]

        weight_shapes = {"weights": (self.n_qlayers, self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def _ansatz(self, params, wires_type):
        # Entangling layer
        for k in range(self.n_esteps):
            for i in range(self.n_qubits):
                qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

        # Variational layer
        for i in range(self.n_qubits):
            qml.RX(params[0][i], wires=wires_type[i])
            qml.RY(params[1][i], wires=wires_type[i])
            qml.RZ(params[2][i], wires=wires_type[i])

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry(combined)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)



# ============================ MODEL N4_1 ============================
# ====================================================================
# ====================================================================

# Encoding multiple elements (3) per qubit + richer external encoding

class modelN4_1(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3  # Number of rotations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry1 = nn.Linear(input_size + hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, 3 * self.n_qubits)
        self.transform = nn.Linear(self.n_qubits, 3*self.n_qubits)
        self.exit = nn.Linear(3*self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()


        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            # Encoding
            params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(params[3*i], wires=self.wires[i])
                qml.RZ(params[3*i+1], wires=self.wires[i])
                qml.RX(params[3*i+2], wires=self.wires[i])

            # Variational block
            qml.layer(self._ansatz, self.n_qlayers, weights, wires_type=self.wires)


            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.wires]

        weight_shapes = {"weights": (self.n_qlayers, self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def _ansatz(self, params, wires_type):
        # Entangling layer
        for k in range(self.n_esteps):
            for i in range(self.n_qubits):
                qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

        # Variational layer
        for i in range(self.n_qubits):
            qml.RX(params[0][i], wires=wires_type[i])
            qml.RY(params[1][i], wires=wires_type[i])
            qml.RZ(params[2][i], wires=wires_type[i])

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry1(combined)
            entry = self.relu(entry)
            entry = self.entry2(entry)
            entry = self.relu(entry)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)
    

# ============================ MODEL N4_2 ============================
# ====================================================================
# ====================================================================

# Encoding multiple elements (6) per qubit + richer external encoding

class modelN4_2(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3  # Number of rotations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry1 = nn.Linear(input_size + hidden_size, 12 * self.n_qubits)
        self.entry2 = nn.Linear(12 * self.n_qubits, 6 * self.n_qubits)
        self.transform = nn.Linear(self.n_qubits, 6*self.n_qubits)
        self.exit = nn.Linear(6*self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()


        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            # Encoding
            params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(params[6*i], wires=self.wires[i])
                qml.RZ(params[6*i+1], wires=self.wires[i])
                qml.RX(params[6*i+2], wires=self.wires[i])

            # Entangling layer
            for i in range(self.n_qubits):
                qml.CNOT(wires=[self.wires[i], self.wires[(i + 1) % self.n_qubits]])

            # Encoding of the rest of the elements
            for i in range(self.n_qubits):
                qml.RY(params[6*i+3], wires=self.wires[i])
                qml.RZ(params[6*i+4], wires=self.wires[i])
                qml.RX(params[6*i+5], wires=self.wires[i])

            # Variational block
            qml.layer(self._ansatz, self.n_qlayers, weights, wires_type=self.wires)


            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.wires]

        weight_shapes = {"weights": (self.n_qlayers, self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def _ansatz(self, params, wires_type):
        # Entangling layer
        for k in range(self.n_esteps):
            for i in range(self.n_qubits):
                qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

        # Variational layer
        for i in range(self.n_qubits):
            qml.RX(params[0][i], wires=wires_type[i])
            qml.RY(params[1][i], wires=wires_type[i])
            qml.RZ(params[2][i], wires=wires_type[i])

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry1(combined)
            entry = self.relu(entry)
            entry = self.entry2(entry)
            entry = self.relu(entry)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)



# ============================ MODEL N5_1 ============================
# ====================================================================
# ====================================================================

# Encoding multiple elements (3) per qubit + richer external encoding

class modelN5_1(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3 + 3  # Number of rotations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry1 = nn.Linear(input_size + hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, 3 * self.n_qubits)
        self.transform = nn.Linear(self.n_qubits, 3*self.n_qubits)
        self.exit = nn.Linear(3*self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()


        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)
            wires_type = self.wires

            # Encoding
            params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(params[3*i], wires=self.wires[i])
                qml.RY(weights[0][i], wires=wires_type[i])
                qml.RZ(params[3*i+1], wires=self.wires[i])
                qml.RZ(weights[1][i], wires=wires_type[i])
                qml.RX(params[3*i+2], wires=self.wires[i])
                qml.RX(weights[2][i], wires=wires_type[i])

            # Entangling layer
            for k in range(self.n_esteps):
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

            # Variational layer
            for i in range(self.n_qubits):
                qml.RX(weights[3][i], wires=wires_type[i])
                qml.RY(weights[4][i], wires=wires_type[i])
                qml.RZ(weights[5][i], wires=wires_type[i])              

            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.wires]

        weight_shapes = {"weights": (self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry1(combined)
            entry = self.relu(entry)
            entry = self.entry2(entry)
            entry = self.relu(entry)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)



# ============================ MODEL N5_2 ============================
# ====================================================================
# ====================================================================

# Encoding multiple elements (3) per qubit + richer external encoding

class modelN5_2(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
        n_esteps=1,
        backend="default.qubit",
    ):
        super().__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.decay_rate = decay_rate
        self.n_qubits = n_qubits  # qubits of 3 gates are combined
        self.n_qlayers = n_qlayers
        self.n_vrotations = 3 + 6  # Number of rotations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry1 = nn.Linear(input_size + hidden_size, 12 * self.n_qubits)
        self.entry2 = nn.Linear(12 * self.n_qubits, 6 * self.n_qubits)
        self.transform = nn.Linear(self.n_qubits, 6*self.n_qubits)
        self.exit = nn.Linear(6*self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()


        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)
            wires_type = self.wires

            # Encoding
            params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(params[6*i], wires=self.wires[i])
                qml.RY(weights[0][i], wires=wires_type[i])
                qml.RZ(params[6*i+1], wires=self.wires[i])
                qml.RZ(weights[1][i], wires=wires_type[i])
                qml.RX(params[6*i+2], wires=self.wires[i])
                qml.RX(weights[2][i], wires=wires_type[i])

            # Entangling layer
            for k in range(self.n_esteps):
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

            # Encoding
            params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(params[6*i+3], wires=self.wires[i])
                qml.RY(weights[3][i], wires=wires_type[i])
                qml.RZ(params[6*i+4], wires=self.wires[i])
                qml.RZ(weights[4][i], wires=wires_type[i])
                qml.RX(params[6*i+5], wires=self.wires[i])
                qml.RX(weights[5][i], wires=wires_type[i])

            # Entangling layer
            for k in range(self.n_esteps):
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

            # Variational layer
            for i in range(self.n_qubits):
                qml.RX(weights[6][i], wires=wires_type[i])
                qml.RY(weights[7][i], wires=wires_type[i])
                qml.RZ(weights[8][i], wires=wires_type[i])              

            # Measurement
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.wires]

        weight_shapes = {"weights": (self.n_vrotations, self.n_qubits)}
        self.VQC = qml.qnn.TorchLayer(_qnode, weight_shapes)
        # Ensure the quantum layer parameters live on CPU (Pennylane default.qubit is CPU-only)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass

    def to(self, *args, **kwargs):
        # Keep the TorchLayer parameters on CPU even if the parent module is moved to GPU
        res = super().to(*args, **kwargs)
        try:
            self.VQC.to("cpu")
        except Exception:
            pass
        return res

    def forward(self, x: torch.Tensor, hidden=None):
        batch_size, seq_length, features_size = x.size()

        if hidden is None:
            h_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_t = torch.zeros(batch_size, self.hidden_size, device=x.device)
        else:
            h, c = hidden
            h_t = h[0]
            c_t = c[0]

        x = x * self.feature_weighting.exp()

        outputs = []
        for t in range(seq_length):
            x_t = x[:, t, :]

            combined = torch.cat((x_t, h_t), dim=1)

            entry = self.entry1(combined)
            entry = self.relu(entry)
            entry = self.entry2(entry)
            entry = self.relu(entry)

            #qubits = self.VQC(entry)

            # ====== NEW CODE ===============

            # Pennylane's default.qubit executes on CPU. Move the input to CPU
            # and bring the result back to the original device to avoid device mismatch.
            entry_device = entry.device
            if entry_device != torch.device("cpu"):
                entry_cpu = entry.to("cpu")
                qubits = self.VQC(entry_cpu)
                qubits = qubits.to(entry_device)
            else:
                qubits = self.VQC(entry)

            # ====== NEW CODE ==============
            qubits = self.transform(qubits)
            gates = self.exit(entry + qubits)

            f, i, g, o = gates.chunk(chunks=4, dim=1)

            f_t = torch.sigmoid(f + c_t) * (1 - self.decay_rate)
            i_t = torch.sigmoid(i)
            g_t = torch.tanh(g)
            o_t = torch.sigmoid(o)

            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = o_t * torch.tanh(c_t)

            outputs.append(h_t)

        outputs = torch.stack(outputs, dim=1)

        return outputs, (h_t, c_t)