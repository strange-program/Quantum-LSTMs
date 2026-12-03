import pennylane as qml
import torch
import torch.nn as nn


# ============================ MODEL 1 ===============================
# ====================================================================
# ====================================================================

# Extra input encoding layer before the quantum circuit

class model1(nn.Module):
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
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        self.vqc_input_encoding = nn.Parameter(0.01 * torch.randn(self.n_qubits, 1))  # RX and RZ parameters for input encoding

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
                qml.RY(self.vqc_input_encoding[i].squeeze().to("cpu"), wires=self.wires[i])  # Additional RX rotation for input encoding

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
    

# ============================ MODEL 2 ===============================
# ====================================================================
# ====================================================================

# Context added to the input of the quantum circuit (both hidden and cell states are included in the accessway)

class model2(nn.Module):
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
        self.entry = nn.Linear(input_size + 2*hidden_size, self.n_qubits)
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

            combined = torch.cat((x_t, h_t, c_t), dim=1)

            entry = self.entry(combined)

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



# ============================ MODEL 3 ===============================
# ====================================================================
# ====================================================================

# Richer encoding of the input to the quantum circuit

class model3(nn.Module):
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
        self.entry1 = nn.Linear(input_size + hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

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


# ============================ MODEL 4 ===============================
# ====================================================================
# ====================================================================

# CNOT gates replaced by controlled RX gates

class model4(nn.Module):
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
        self.n_vrotations = 3 + 1  # Number of ratations for Variational layer (+1 for controlled RX rotation)
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry = nn.Linear(input_size + hidden_size, self.n_qubits)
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
                qml.CRX(params[3][i], wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])  # Additional controlled RX rotation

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
    


# =========================== MODEL 5 ===============================
# ====================================================================
# ====================================================================

# cqlstm but without the rz encoding

class model5(nn.Module):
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
            #rz_params = [torch.arctan(feature**2) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(ry_params[i], wires=self.wires[i])
                #qml.RZ(rz_params[i], wires=self.wires[i])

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



# =========================== MODEL 6 ===============================
# ====================================================================
# ====================================================================

# Using data reuploading

class model6(nn.Module):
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
            wires_type = self.wires
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])

            for j in range(self.n_qlayers):
                for i in range(self.n_qubits):
                    qml.RY(ry_params[i], wires=self.wires[i])
                    qml.RZ(rz_params[i], wires=self.wires[i])

                # Entangling layer
                for k in range(self.n_esteps):
                    for i in range(self.n_qubits):
                        qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

                # Variational layer
                for i in range(self.n_qubits):
                    qml.RX(weights[j][0][i], wires=wires_type[i])
                    qml.RY(weights[j][1][i], wires=wires_type[i])
                    qml.RZ(weights[j][2][i], wires=wires_type[i])

            # Variational block
            #qml.layer(self._ansatz, self.n_qlayers, weights, wires_type=self.wires)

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



# =========================== MODEL 7 ===============================
# ====================================================================
# ====================================================================

# Using data reuploading (alternative implementation)

class model7(nn.Module):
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
        self.n_vrotations = 4  # Number of ratations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry = nn.Linear(input_size + hidden_size, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            wires_type = self.wires
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])

            for j in range(self.n_qlayers):

                # Variational layer
                for i in range(self.n_qubits):
                    ry_param = weights[j][2][i] * features[i] + weights[j][3][i]
                    qml.RY(ry_param, wires=wires_type[i])
                    qml.RX(weights[j][0][i],wires=wires_type[i])
                    qml.RZ(weights[j][1][i],wires=wires_type[i])

                # Entangling layer
                if j < self.n_qlayers - 1:  # Skip entangling after the last layer
                    for k in range(self.n_esteps):
                        for i in range(self.n_qubits):
                            qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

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




# =========================== MODEL 8 ===============================
# ====================================================================
# ====================================================================

# Input encoding in quantum circuit plus external richer encoding

class model8(nn.Module):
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
        self.entry1 = nn.Linear(input_size + hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        self.vqc_input_encoding = nn.Parameter(0.01 * torch.randn(self.n_qubits, 1))  # RX and RZ parameters for input encoding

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
                #qml.RZ(rz_params[i], wires=self.wires[i])
                qml.RY(self.vqc_input_encoding[i].squeeze().to("cpu"), wires=self.wires[i])  # Additional RX rotation for input encoding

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



# =========================== MODEL 9 ===============================
# ====================================================================
# ====================================================================

# External richer encoding plus Controlled Rx gates

class model9(nn.Module):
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
        self.n_vrotations = 3 + 1  # Number of ratations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry1 = nn.Linear(input_size + hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            # Encoding
            ry_params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(ry_params[i], wires=self.wires[i])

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
                qml.CRX(params[3][i], wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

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


# =========================== MODEL 10 ===============================
# ====================================================================
# ====================================================================

# Input encoding in quantum circuit plus external richer encoding plus Controlled Rx gates

class model10(nn.Module):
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
        self.n_vrotations = 3 + 1  # Number of ratations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry1 = nn.Linear(input_size + hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        self.vqc_input_encoding = nn.Parameter(0.01 * torch.randn(self.n_qubits, 1))  # RX and RZ parameters for input encoding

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
                #qml.RZ(rz_params[i], wires=self.wires[i])
                qml.RY(self.vqc_input_encoding[i].squeeze().to("cpu"), wires=self.wires[i])  # Additional RX rotation for input encoding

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
                #qml.CNOT(wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])
                qml.CRX(params[3][i], wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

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



# =========================== MODEL 11 ===============================
# ====================================================================
# ====================================================================

# Input encoding in quantum circuit plus external richer encoding 
# Added context at the input of the vqc

class model11(nn.Module):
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
        self.entry1 = nn.Linear(input_size + 2*hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        self.vqc_input_encoding = nn.Parameter(0.01 * torch.randn(self.n_qubits, 1))  # RX and RZ parameters for input encoding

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
                #qml.RZ(rz_params[i], wires=self.wires[i])
                qml.RY(self.vqc_input_encoding[i].squeeze().to("cpu"), wires=self.wires[i])  # Additional RX rotation for input encoding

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

            combined = torch.cat((x_t, h_t, c_t), dim=1)

            entry = self.entry1(combined)
            entry = self.relu(entry)
            entry = self.entry2(entry)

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



# =========================== MODEL 12 ===============================
# ====================================================================
# ====================================================================

# Input encoding in quantum circuit plus external even richer encoding

class model12(nn.Module):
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
        self.entry1 = nn.Linear(input_size + hidden_size, 12 * self.n_qubits)
        self.entry2 = nn.Linear(12 * self.n_qubits, 6 * self.n_qubits)
        self.entry3 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        self.vqc_input_encoding = nn.Parameter(0.01 * torch.randn(self.n_qubits, 1))  # RX and RZ parameters for input encoding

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
                #qml.RZ(rz_params[i], wires=self.wires[i])
                qml.RY(self.vqc_input_encoding[i].squeeze().to("cpu"), wires=self.wires[i])  # Additional RX rotation for input encoding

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
            entry = self.entry3(entry)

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



# =========================== MODEL 13 ===============================
# ====================================================================
# ====================================================================

# external even richer encoding plus Controlled Rx gates

class model13(nn.Module):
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
        self.n_vrotations = 3 + 1  # Number of ratations for Variational layer
        self.n_esteps = n_esteps  # Number of steps for Entangling layer pairs
        self.backend = backend

        # Weighted features
        self.feature_weighting = nn.Parameter(torch.ones(1, 1, input_size))

        # Accessway
        self.entry1 = nn.Linear(input_size + hidden_size, 12 * self.n_qubits)
        self.entry2 = nn.Linear(12 * self.n_qubits, 6 * self.n_qubits)
        self.entry3 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

        # Variational quantum circuit
        self.wires = [i for i in range(self.n_qubits)]
        self.device = qml.device(self.backend, wires=self.n_qubits)

        @qml.qnode(self.device, interface="torch")
        def _qnode(inputs, weights):
            # Pennylane uses batch in second dim
            features = inputs.transpose(1, 0)

            # Encoding
            ry_params = [torch.arctan(feature) for feature in features]
            for i in range(self.n_qubits):
                qml.Hadamard(wires=self.wires[i])
                qml.RY(ry_params[i], wires=self.wires[i])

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
                qml.CRX(params[3][i], wires=[wires_type[i], wires_type[(i + k + 1) % self.n_qubits]])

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
            entry = self.entry3(entry)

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



# =========================== MODEL NoQ ===============================
# ====================================================================
# ====================================================================

# No quantum

class modelNoQ(nn.Module):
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
        self.entry1 = nn.Linear(input_size + hidden_size, 6 * self.n_qubits)
        self.entry2 = nn.Linear(6 * self.n_qubits, self.n_qubits)
        self.exit = nn.Linear(self.n_qubits, self.hidden_size * 4)
        self.relu = nn.ReLU()

        self.linear1 = nn.Linear(4,4)
        self.linear2 = nn.Linear(4,4)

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

            qubits = self.linear1(entry)
            qubits = self.relu(qubits)
            qubits = self.linear2(qubits)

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
