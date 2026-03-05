# Reinforcement Learning to RLHF: From First Principles

> **Note:** This repo is adapted from my solutions for the [ARENA](https://www.arena.education/) course (Chapter 2: RL). My original ARENA solutions can be found [here](https://github.com/robnanarivo/ARENA_3.0/tree/main/chapter2_rl). The notebooks have been cleaned up and restructured as a standalone repository.

An end-to-end implementation of the reinforcement learning stack that powers modern language model alignment. The project progresses from tabular RL through deep RL to full RLHF fine-tuning of transformer language models, with each module building on the previous one.

The final module implements three distinct approaches to aligning language models with human preferences: PPO-based RLHF, LoRA-accelerated RLHF, and GRPO (Group Relative Policy Optimization).

## Project Structure

### [`01_rl_basics/`](01_rl_basics/)

**Tabular RL: Dynamic Programming, TD Learning, and Multi-Armed Bandits**

Establishes the conceptual foundation of reinforcement learning with exact and approximate methods for sequential decision-making. Key components:

- **Dynamic programming** -- Implements policy evaluation (iterative and exact), policy improvement, and policy iteration for environments with known dynamics. Tested on a Toy 3-state MDP and Norvig's 3x4 gridworld with stochastic transitions.
- **Temporal difference learning** -- Implements Q-Learning (off-policy) and SARSA (on-policy) agents, plus SARSA(lambda) with eligibility traces for multi-step credit assignment. The CliffWalking environment demonstrates how on-policy vs. off-policy learning leads to fundamentally different strategies (safe path vs. optimal path).
- **Multi-armed bandits** -- Implements epsilon-greedy, optimistic initialization, and UCB (Upper Confidence Bound) agents to explore the exploration-exploitation tradeoff in its simplest form.

---

### [`02_dqn/`](02_dqn/)

**Deep Q-Networks with Experience Replay and Target Networks**

Scales RL to continuous state spaces by replacing the Q-table with a neural network. Key components:

- **Q-Network** -- An MLP that takes continuous observations and outputs Q-value estimates for each discrete action
- **Experience replay buffer** -- Stores past transitions in a circular buffer and samples random minibatches for training, breaking temporal correlations that destabilize gradient-based optimization
- **Target network** -- A periodically-synced copy of the Q-network used to compute stable training targets, preventing the divergence that occurs when the optimization target shifts with every gradient step
- **Linear epsilon schedule** -- Decays exploration rate from 1.0 to 0.1 over the first 20% of training
- **Probe environments** -- Five minimal diagnostic environments that isolate specific agent capabilities (constant reward, observation-dependent values, temporal discounting, action discrimination, observation-to-action mapping), serving as unit tests for the DQN implementation
- **Full training loop** -- Trains DQN on CartPole-v1 with Weights & Biases logging

---

### [`03_ppo/`](03_ppo/)

**Proximal Policy Optimization with GAE and Actor-Critic**

Moves from value-based (DQN) to policy gradient methods, directly optimizing a parameterized policy. This enables stochastic policies, continuous action spaces, and more stable optimization. Key components:

- **Actor-critic architecture** -- Two networks trained jointly: the actor outputs a probability distribution over actions, while the critic estimates state values as a variance-reducing baseline
- **Generalized Advantage Estimation (GAE)** -- Computes advantages by blending short-term and long-term credit assignment with a tunable bias-variance tradeoff parameter (lambda)
- **PPO clipped surrogate objective** -- Constrains policy updates by clipping the probability ratio between new and old policies, preventing destructively large updates. Combined with a value function loss and entropy bonus to encourage exploration.
- **Environments**
  - Classic control (CartPole) with MLP actor-critic
  - Reward shaping (EasyCart, SpinCart) demonstrating how shaped rewards guide learning and can cause catastrophic forgetting

---

### [`04_rlhf/`](04_rlhf/)

**RLHF Fine-Tuning of GPT-2 with PPO, LoRA, and GRPO**

Applies the PPO framework to fine-tune autoregressive transformer language models (GPT-2 Medium) toward human preferences. Implements three approaches with different memory/complexity tradeoffs:

- **PPO-based RLHF** -- The complete RLHF training loop:
  - A value head MLP attached to the transformer's residual stream via forward hooks, producing per-token value estimates for advantage computation
  - One-step TD residual advantages computed only over generated tokens (prefix is frozen)
  - Four-term objective: clipped surrogate (policy improvement) + entropy bonus (exploration) - value loss (critic accuracy) - KL penalty (prevents divergence from reference model)
  - Reward functions: character counting (structural control) and DistilBERT sentiment classification on IMDB (semantic steering)
  - The KL penalty is the critical addition over standard PPO -- without it, the model collapses to degenerate reward-maximizing outputs

- **LoRA (Low-Rank Adaptation) RLHF** -- Reduces memory by freezing base model weights and training only small low-rank adapter matrices injected alongside each attention projection (Q, K, V, O) via TransformerLens hooks. The same model instance serves as both the fine-tuned policy (hooks enabled) and the frozen reference model (hooks disabled), eliminating the need for two full model copies.

- **GRPO (Group Relative Policy Optimization)** -- A critic-free variant that removes the value head entirely. Instead of learning advantages, GRPO normalizes rewards across the rollout batch and uses them directly as advantages. Simpler and lower memory than PPO-based RLHF, but higher variance. Used in practice by DeepSeek for training reasoning models.

## Setup

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install torch gymnasium numpy einops jaxtyping wandb transformer_lens plotly tqdm rich tabulate transformers eindex
   ```
3. Run notebooks

## Technologies

- **PyTorch**
- **TransformerLens**
- **Gymnasium**
- **Weights & Biases**
- **HuggingFace Transformers**: Pre-trained sentiment classifier (DistilBERT) for RLHF reward
- **Plotly**
