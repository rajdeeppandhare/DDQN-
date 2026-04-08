"""
ddqn_agent.py  –  Dueling Double DQN with Prioritized Experience Replay
Improvements over the original ddqn_keras.py:
  • Dueling architecture (separate value + advantage streams)
  • Prioritized Experience Replay (PER) with importance-sampling weights
  • Gradient clipping + Huber loss (stable training)
  • Cosine LR decay schedule
  • Soft target-network updates (Polyak averaging)
  • Auto-save / auto-resume from checkpoint
"""

import os
import numpy as np
import random
import keras
from keras import layers, ops


# ─── Prioritized Replay Buffer ─────────────────────────────────────────────────

class PrioritizedReplayBuffer:
    def __init__(self, capacity=60_000, alpha=0.6,
                 beta_start=0.4, beta_end=1.0, beta_steps=200_000):
        self.capacity      = capacity
        self.alpha         = alpha
        self.beta          = beta_start
        self.beta_end      = beta_end
        self.beta_inc      = (beta_end - beta_start) / beta_steps
        self.buffer        = []
        self.priorities    = np.zeros(capacity, dtype=np.float32)
        self.pos           = 0
        self.max_priority  = 1.0

    def add(self, state, action, reward, next_state, done):
        exp = (state, action, reward, next_state, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(exp)
        else:
            self.buffer[self.pos] = exp
        self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        n      = len(self.buffer)
        probs  = self.priorities[:n] ** self.alpha
        probs /= probs.sum()
        idxs   = np.random.choice(n, batch_size, replace=False, p=probs)
        batch  = [self.buffer[i] for i in idxs]

        weights  = (n * probs[idxs]) ** (-self.beta)
        weights /= weights.max()
        self.beta = min(self.beta_end, self.beta + self.beta_inc)

        s, a, r, ns, d = zip(*batch)
        return (np.array(s,  dtype=np.float32),
                np.array(a),
                np.array(r,  dtype=np.float32),
                np.array(ns, dtype=np.float32),
                np.array(d,  dtype=np.float32),
                idxs,
                np.array(weights, dtype=np.float32))

    def update_priorities(self, idxs, td_errors):
        for i, e in zip(idxs, td_errors):
            p = float(abs(e)) + 1e-6
            self.priorities[i] = p
            self.max_priority   = max(self.max_priority, p)

    def __len__(self):
        return len(self.buffer)


# ─── Dueling DDQN Agent ────────────────────────────────────────────────────────

class DDQNAgent:
    def __init__(
        self,
        state_size,
        action_size,
        gamma           = 0.99,
        lr              = 1e-3,
        lr_min          = 5e-5,
        epsilon         = 1.0,
        epsilon_decay   = 0.9995,
        epsilon_min     = 0.05,
        batch_size      = 64,
        memory_size     = 60_000,
        train_start     = 1_000,
        target_update   = 500,
        soft_tau        = 0.005,
        gradient_clip   = 10.0,
        model_path      = "ddqn_model.weights.h5",
    ):
        self.state_size    = state_size
        self.action_size   = action_size
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min   = epsilon_min
        self.batch_size    = batch_size
        self.train_start   = train_start
        self.target_update = target_update
        self.soft_tau      = soft_tau
        self.model_path    = model_path

        self.memory        = PrioritizedReplayBuffer(memory_size)
        self.step_count    = 0
        self.episode_rewards = []
        self.losses          = []

        self.online = self._build(lr, lr_min, gradient_clip)
        self.target = self._build(lr, lr_min, gradient_clip)
        self._hard_sync()

        if os.path.exists(model_path):
            self.load(model_path)
            print(f"[DDQNAgent] Loaded weights from {model_path}")

    # ── Architecture ─────────────────────────────────────────────────────────

    def _build(self, lr, lr_min, clip):
        inp = keras.Input(shape=(self.state_size,))
        x   = layers.Dense(256, activation="relu")(inp)
        x   = layers.LayerNormalization()(x)
        x   = layers.Dense(256, activation="relu")(x)
        x   = layers.LayerNormalization()(x)

        # Value stream
        v   = layers.Dense(128, activation="relu")(x)
        v   = layers.Dense(1, name="value")(v)

        # Advantage stream
        a   = layers.Dense(128, activation="relu")(x)
        a   = layers.Dense(self.action_size, name="advantage")(a)

        # Combine: Q = V + (A - mean(A))
        q   = v + (a - ops.mean(a, axis=1, keepdims=True))
        model = keras.Model(inp, q)

        schedule = keras.optimizers.schedules.CosineDecay(
            lr, decay_steps=300_000, alpha=lr_min / lr)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=schedule, clipnorm=clip),
            loss="huber")
        return model

    def _hard_sync(self):
        self.target.set_weights(self.online.get_weights())

    def _soft_sync(self):
        tau = self.soft_tau
        ow  = self.online.get_weights()
        tw  = self.target.get_weights()
        self.target.set_weights([tau*o + (1-tau)*t for o, t in zip(ow, tw)])

    # ── Act ──────────────────────────────────────────────────────────────────

    def act(self, state, greedy=False):
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        q = self.online(np.expand_dims(state, 0).astype(np.float32), training=False)
        return int(np.argmax(q[0]))

    # ── Remember ─────────────────────────────────────────────────────────────

    def remember(self, s, a, r, ns, done):
        self.memory.add(s, a, r, ns, done)

    # ── Learn ────────────────────────────────────────────────────────────────

    def replay(self):
        if len(self.memory) < self.train_start:
            return None

        s, a, r, ns, d, idxs, w = self.memory.sample(self.batch_size)
        bs = self.batch_size

        # DDQN: online selects action, target evaluates it
        next_q_online  = self.online(ns, training=False).numpy()
        best_actions   = np.argmax(next_q_online, axis=1)
        next_q_target  = self.target(ns, training=False).numpy()
        targets_full   = self.online(s,  training=False).numpy()

        td_targets = r + self.gamma * (1 - d) * next_q_target[np.arange(bs), best_actions]
        td_errors  = td_targets - targets_full[np.arange(bs), a]
        targets_full[np.arange(bs), a] = td_targets

        loss = self.online.train_on_batch(s, targets_full, sample_weight=w)
        self.losses.append(float(loss))
        self.memory.update_priorities(idxs, td_errors)

        self.step_count += 1
        self._soft_sync()
        if self.step_count % self.target_update == 0:
            self._hard_sync()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return float(loss)

    # ── Persist ──────────────────────────────────────────────────────────────

    def save(self, path=None):
        self.online.save_weights(path or self.model_path)

    def load(self, path=None):
        self.online.load_weights(path or self.model_path)
        self._hard_sync()

    # ── Stats ────────────────────────────────────────────────────────────────

    def record_episode(self, reward):
        self.episode_rewards.append(reward)

    def stats(self):
        return {
            "eps":        round(self.epsilon, 4),
            "avg100":     round(float(np.mean(self.episode_rewards[-100:])) if self.episode_rewards else 0, 1),
            "avg_loss":   round(float(np.mean(self.losses[-500:]))          if self.losses          else 0, 5),
            "mem":        len(self.memory),
            "steps":      self.step_count,
        }