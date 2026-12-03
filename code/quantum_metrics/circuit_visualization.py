# Generate random weights and random inputs for circuit visualization
import numpy as np
import os
from alternate_circuits import *

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),"images")
os.makedirs(RESULTS_DIR, exist_ok=True)

random_weights = {}
random_inputs = {}
for name, info in CIRCUITS.items():
    w_shape = info['weight_shape']
    input_shape = info['input_shape']
    random_weights[name] = np.random.uniform(-np.pi, np.pi, size=w_shape)
    random_inputs[name] = np.random.uniform(-np.pi, np.pi, size=input_shape)

    fig, ax = qml.draw_mpl(CIRCUITS[name]['circuit'])(random_inputs[name], random_weights[name])
    fig.savefig(os.path.join(RESULTS_DIR, f"{name}_circuit.png"), dpi=300)