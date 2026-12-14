import math

import keras
import tensorflow as tf
from keras import layers
from tensorflow_probability import distributions
from TetrisEnv.Moves import Keys

from qtris.data.placement_features import (
    MCTS_CANDIDATE_CAPACITY,
    PLACEMENT_FEATURE_DIM,
)
from qtris.models.base import QtrisModelBase
from qtris.models.encoders import make_patches
from qtris.nn.transformer import CrossAttentionLayer, DecoderLayer, PosEncoding

HARD_DROP_ID = Keys.HARD_DROP


class PlacementPolicyValueNet(QtrisModelBase):
    """Shared-encoder policy+value net (fusion-style). One `process_obs` pass yields
    both a candidate-ranking policy (over up to `candidate_capacity` placements,
    conditioned on the board via cross-attention) and a state-only value."""

    def __init__(
        self,
        batch_size,
        piece_dim,
        depth,
        num_heads,
        num_layers,
        dropout_rate,
        candidate_capacity=MCTS_CANDIDATE_CAPACITY,
        value_activation=None,
        risk_horizon=0,
    ):
        super().__init__()

        self._batch_size = batch_size
        self._depth = depth
        self._candidate_capacity = candidate_capacity
        self.risk_horizon = risk_horizon

        # Shared board/piece/bcg encoder (process_obs reads these).
        self.make_patches = make_patches(depth)
        num_patches = self.make_patches.output_shape[1]
        self.patch_pos_encoding = PosEncoding(depth=depth, max_length=num_patches)
        self.board_decoder_layers = [
            DecoderLayer(
                units=depth,
                causal=False,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                name=f"board_dec_{i}",
            )
            for i in range(num_layers)
        ]
        self.piece_embedding = layers.Embedding(input_dim=piece_dim, output_dim=depth)
        self.piece_pos_encoding = PosEncoding(depth=depth, max_length=7)
        self.piece_decoder_layers = [
            DecoderLayer(
                units=depth,
                causal=False,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                name=f"piece_dec_{i}",
            )
            for i in range(num_layers)
        ]
        self._bcg_proj_b2b = layers.Dense(depth, activation=None, name="bcg_proj_b2b")
        self._bcg_proj_combo = layers.Dense(
            depth, activation=None, name="bcg_proj_combo"
        )
        self._bcg_proj_garbage = layers.Dense(
            depth, activation=None, name="bcg_proj_garbage"
        )
        self._bcg_ln = layers.LayerNormalization(name="bcg_ln")

        # Policy head: embed each placement vector, cross-attend to the board.
        self.move_encoder = keras.Sequential(
            [
                layers.Dense(depth, activation="relu"),
                layers.LayerNormalization(),
            ],
            name="move_encoder",
        )
        self.cand_decoder_layers = [
            CrossAttentionLayer(
                units=depth,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                name=f"cand_dec_{i}",
            )
            for i in range(num_layers)
        ]
        self.score_trunk = keras.Sequential(
            [
                layers.Dropout(dropout_rate),
                layers.Dense(depth, activation="relu"),
            ],
            name="score_trunk",
        )
        self.score_top = layers.Dense(1, name="cand_logit")

        # Value head: state-only scalar from the encoded piece and BCG tokens.
        self.value_trunk = keras.Sequential(
            [
                layers.Flatten(),
                layers.Dropout(dropout_rate),
                layers.Dense(depth, activation="relu"),
                layers.Dense(depth // 2, activation="relu"),
            ],
            name="value_trunk",
        )
        self.value_top = layers.Dense(
            1,
            activation=value_activation,
            name="value",
            kernel_initializer="zeros" if risk_horizon else "glorot_uniform",
        )
        if risk_horizon:
            hazard = 1.0 - 0.95 ** (1.0 / risk_horizon)
            self.risk_top = layers.Dense(
                risk_horizon,
                name="death_hazards",
                kernel_initializer="zeros",
                bias_initializer=keras.initializers.Constant(
                    math.log(hazard / (1 - hazard))
                ),
            )
            self.risk_top.build((None, candidate_capacity, depth))

    def process_obs(self, inputs, training=False):
        """Encoder pass returning the piece latent AND the board patch latent.

        Plain method (no own @tf.function): composed by the non-jit training forward (`call`,
        training=True -> graph-mode dropout) and inlined into the jit inference wrappers
        (`predict`/`policy_value`/`state_value`, training=False -> no dropout op enters XLA).
        """
        board, piece, b2b_combo_garbage = inputs

        piece_scores = []
        patches = self.make_patches(board, training=training)
        board_dec = self.patch_pos_encoding(patches)

        piece_embedding = self.piece_embedding(piece, training=training)
        piece_dec = self.piece_pos_encoding(piece_embedding)

        bcg_tokens = self._tokenize_bcg(b2b_combo_garbage, training=training)
        piece_dec = tf.concat([piece_dec, bcg_tokens], axis=1)
        board_dec = tf.concat([board_dec, bcg_tokens], axis=1)

        for board_dec_layer, piece_dec_layer in zip(
            self.board_decoder_layers, self.piece_decoder_layers
        ):
            board_dec, last_board_attn = board_dec_layer(
                [piece_dec, board_dec], training=training
            )
            piece_dec, last_piece_attn = piece_dec_layer(
                [board_dec, piece_dec], training=training
            )
            piece_scores.append(last_piece_attn)

        return piece_dec, board_dec, piece_scores

    def candidate_features(self, context, cand_placements, training=False):
        cand_dec = self.move_encoder(cand_placements, training=training)
        for layer in self.cand_decoder_layers:
            cand_dec, _ = layer([context, cand_dec], training=training)
        return self.score_trunk(cand_dec, training=training)

    def score_candidates(self, context, cand_placements, cand_mask, training=False):
        features = self.candidate_features(context, cand_placements, training=training)
        logits = tf.squeeze(self.score_top(features, training=training), axis=-1)
        return tf.where(cand_mask, logits, tf.constant(-1e9, dtype=tf.float32))

    def attack_risk(self, inputs, training=False):
        """Return policy logits, attack value, and per-candidate death-hazard logits."""
        board, piece, bcg, placements, mask = inputs
        piece_dec, board_dec, _ = self.process_obs(
            (board, piece, bcg), training=training
        )
        features = self.candidate_features(
            tf.concat([board_dec, piece_dec], axis=1), placements, training=training
        )
        logits = tf.squeeze(self.score_top(features, training=training), axis=-1)
        logits = tf.where(mask, logits, tf.constant(-1e9, tf.float32))
        return (
            logits,
            self.score_value(piece_dec, training=training),
            self.risk_top(features),
        )

    @tf.function(jit_compile=True, reduce_retracing=True)
    def policy_attack_risk(self, inputs):
        """Return policy, attack value, and monotonic cumulative own-death risks."""
        logits, value, hazards = self.attack_risk(inputs, training=False)
        risks = -tf.math.expm1(tf.math.cumsum(tf.math.log_sigmoid(-hazards), axis=-1))
        return logits, value, risks

    def score_value(self, piece_dec, training=False):
        return self.value_top(
            self.value_trunk(piece_dec, training=training), training=training
        )  # (B, 1)

    @tf.function
    def call(self, inputs, training=False, return_scores=False):
        # Non-jit training forward (used by pretraining/AZ train_step at training=True). Graph mode,
        # so dropout (dropout_rate>0) works. Inference goes through the jit wrappers below, not call.
        board, piece, b2b_combo_garbage, cand_placements, cand_mask = inputs

        piece_dec, board_dec, piece_scores = self.process_obs(
            (board, piece, b2b_combo_garbage), training=training
        )
        context = tf.concat([board_dec, piece_dec], axis=1)  # board + pieces + bcg
        logits = self.score_candidates(
            context, cand_placements, cand_mask, training=training
        )
        value = self.score_value(piece_dec, training=training)

        if return_scores:
            return logits, value, piece_scores
        return logits, value

    @tf.function(
        jit_compile=True,
        input_signature=[
            (
                tf.TensorSpec(shape=(None, 24, 10, 1), dtype=tf.float32),
                tf.TensorSpec(shape=(None, None), dtype=tf.int64),
                tf.TensorSpec(shape=(None, 3), dtype=tf.float32),
                tf.TensorSpec(
                    shape=(None, MCTS_CANDIDATE_CAPACITY, PLACEMENT_FEATURE_DIM),
                    dtype=tf.float32,
                ),
                tf.TensorSpec(shape=(None, MCTS_CANDIDATE_CAPACITY), dtype=tf.bool),
            )
        ],
    )
    def policy_value(self, inputs):
        """Jit inference forward: (logits, value) from one encoder pass, training=False.
        Same compute as call() at eval, minus the training flag - so XLA never sees dropout."""
        board, piece, b2b_combo_garbage, cand_placements, cand_mask = inputs
        piece_dec, board_dec, _ = self.process_obs(
            (board, piece, b2b_combo_garbage), training=False
        )
        context = tf.concat([board_dec, piece_dec], axis=1)
        logits = self.score_candidates(
            context, cand_placements, cand_mask, training=False
        )
        value = self.score_value(piece_dec, training=False)
        return logits, value

    @tf.function(
        jit_compile=True,
        input_signature=[
            tf.TensorSpec(shape=(None, 24, 10, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None, None), dtype=tf.int64),
            tf.TensorSpec(shape=(None, 3), dtype=tf.float32),
        ],
    )
    def state_value(self, board, piece, b2b_combo_garbage):
        """Jit inference value-only forward (AZ tail bootstrap): process_obs -> score_value,
        training=False, skipping the candidate cross-attention. Returns (B, 1)."""
        piece_dec, _, _ = self.process_obs(
            (board, piece, b2b_combo_garbage), training=False
        )
        return self.score_value(piece_dec, training=False)

    @tf.function(
        jit_compile=True,
        input_signature=[
            (
                tf.TensorSpec(shape=(None, 24, 10, 1), dtype=tf.float32),
                tf.TensorSpec(shape=(None, 7), dtype=tf.int64),
                tf.TensorSpec(shape=(None, 3), dtype=tf.float32),
                tf.TensorSpec(
                    shape=(None, None, PLACEMENT_FEATURE_DIM), dtype=tf.float32
                ),
                tf.TensorSpec(shape=(None, None), dtype=tf.bool),
            ),
            tf.TensorSpec(shape=None, dtype=tf.bool),
            tf.TensorSpec(shape=(None, None, None), dtype=tf.int64),
            tf.TensorSpec(shape=None, dtype=tf.float32),
        ],
    )
    def predict(self, inputs, greedy=False, cand_sequences=None, temperature=1.0):
        board, piece, b2b_combo_garbage, cand_placements, cand_mask = inputs

        piece_dec, board_dec, piece_scores = self.process_obs(
            (board, piece, b2b_combo_garbage), training=False
        )
        context = tf.concat([board_dec, piece_dec], axis=1)  # board + pieces + bcg
        logits = self.score_candidates(
            context, cand_placements, cand_mask, training=False
        )

        masked_logits = tf.where(
            cand_mask, logits / temperature, tf.constant(-1e9, tf.float32)
        )
        dist = distributions.Categorical(logits=masked_logits, dtype=tf.int64)

        if greedy:
            action_index = tf.argmax(masked_logits, axis=-1, output_type=tf.int64)
        else:
            action_index = dist.sample()

        log_prob = dist.log_prob(action_index)

        batch_indices = tf.range(tf.shape(cand_sequences)[0], dtype=tf.int64)
        selected_sequence = tf.gather_nd(
            cand_sequences,
            tf.stack([batch_indices, action_index], axis=1),
        )

        return selected_sequence, log_prob, action_index, piece_scores
