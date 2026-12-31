"""Neural network that predicts the direction of a protein-protein interaction.

The model scores each protein independently with a shared encoder and compares
the two scores:

    logit(a -> b) = g(a) - g(b)

so swapping the pair negates the logit and P(a -> b) + P(b -> a) == 1 exactly,
for every input, without the network having to learn that symmetry from data or
be trained on mirrored copies of each edge. It also matches how the directional
signal actually arises: a protein's position in the signalling hierarchy is a
property of the protein, and the edge direction follows from comparing two such
positions.

Standardisation statistics come from the training proteins only. Fitting the
scaler on all proteins would leak test distribution into training, which is a
quieter version of the same mistake this repository is about.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def _tensorflow():
    import tensorflow as tf

    return tf


@dataclass
class DirectionModel:
    """Trained encoder plus the scaler fitted on its training proteins."""

    keras_model: object
    mean: np.ndarray
    scale: np.ndarray

    def protein_scores(self, nodes: np.ndarray) -> np.ndarray:
        scaled = (nodes - self.mean) / self.scale
        return np.asarray(self.keras_model.predict(scaled, verbose=0)).reshape(-1)

    def predict_proba(self, nodes: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        scores = self.protein_scores(nodes)
        logits = scores[left] - scores[right]
        return 1.0 / (1.0 + np.exp(-logits))


def build_encoder(input_dim: int, hidden: tuple[int, ...] = (64, 32), seed: int = 11):
    tf = _tensorflow()
    tf.keras.utils.set_random_seed(seed)
    initialiser = tf.keras.initializers.GlorotUniform(seed=seed)

    layers = [tf.keras.layers.Input(shape=(input_dim,))]
    current = layers[0]
    for width in hidden:
        current = tf.keras.layers.Dense(width, activation="relu", kernel_initializer=initialiser)(
            current
        )
    # No bias on the output: a constant shift cancels in g(a) - g(b) anyway, so
    # removing it keeps the scores interpretable as relative upstreamness.
    current = tf.keras.layers.Dense(1, use_bias=False, kernel_initializer=initialiser)(current)
    return tf.keras.Model(inputs=layers[0], outputs=current, name="upstreamness_encoder")


def train_direction_model(
    nodes: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    labels: np.ndarray,
    train_protein_rows: np.ndarray,
    epochs: int = 60,
    batch_size: int = 128,
    learning_rate: float = 0.004,
    hidden: tuple[int, ...] = (64, 32),
    seed: int = 11,
    verbose: int = 0,
) -> DirectionModel:
    tf = _tensorflow()
    tf.keras.utils.set_random_seed(seed)

    train_nodes = nodes[train_protein_rows]
    mean = train_nodes.mean(axis=0).astype(np.float32)
    scale = train_nodes.std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    scaled = ((nodes - mean) / scale).astype(np.float32)

    encoder = build_encoder(nodes.shape[1], hidden=hidden, seed=seed)

    left_input = tf.keras.layers.Input(shape=(nodes.shape[1],))
    right_input = tf.keras.layers.Input(shape=(nodes.shape[1],))
    logit = tf.keras.layers.Subtract()([encoder(left_input), encoder(right_input)])
    pair_model = tf.keras.Model(inputs=[left_input, right_input], outputs=logit)
    pair_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    )
    pair_model.fit(
        [scaled[left], scaled[right]],
        labels,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=verbose,
    )
    return DirectionModel(keras_model=encoder, mean=mean, scale=scale)
