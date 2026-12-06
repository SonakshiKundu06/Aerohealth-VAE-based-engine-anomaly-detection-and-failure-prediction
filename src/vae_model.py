"""Variational Autoencoder (Keras 3) for healthy-engine sensor behaviour.

The sampling layer is stochastic only while training. At inference (`training=False`) it returns the
latent mean, so reconstructions - and therefore anomaly scores - are deterministic.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
from keras import layers, ops

from . import config as C


@keras.saving.register_keras_serializable(package="aerohealth")
class SamplingKL(layers.Layer):
    """z = mu + sigma * eps while training (and adds beta * KL to the loss); z = mu at inference."""

    def __init__(self, beta=C.VAE_BETA, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def call(self, inputs, training=None):
        z_mean, z_log_var = inputs
        if not training:
            return z_mean
        kl = -0.5 * ops.sum(1.0 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var), axis=-1)
        self.add_loss(self.beta * ops.mean(kl))
        eps = keras.random.normal(ops.shape(z_mean))
        return z_mean + ops.exp(0.5 * z_log_var) * eps

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"beta": self.beta})
        return cfg


def sum_squared_error(y_true, y_pred):
    return ops.sum(ops.square(y_true - y_pred), axis=-1)


def build_vae(n_features, latent_dim=C.LATENT_DIM, hidden=C.VAE_HIDDEN, beta=C.VAE_BETA, lr=C.VAE_LR,
              activation=C.VAE_ACTIVATION):
    inp = keras.Input(shape=(n_features,), name="sensors")
    x = inp
    for i, h in enumerate(hidden):
        x = layers.Dense(h, activation=activation, name=f"enc_{i}")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = SamplingKL(beta=beta, name="z")([z_mean, z_log_var])

    y = z
    for i, h in enumerate(reversed(hidden)):
        y = layers.Dense(h, activation=activation, name=f"dec_{i}")(y)
    out = layers.Dense(n_features, name="reconstruction")(y)

    vae = keras.Model(inp, out, name="aerohealth_vae")
    vae.compile(optimizer=keras.optimizers.Adam(lr), loss=sum_squared_error)
    return vae


def load_vae(path=C.VAE_PATH):
    return keras.saving.load_model(path, compile=False)
