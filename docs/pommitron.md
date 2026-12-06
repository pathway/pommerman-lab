# Pommitron: a partly model-based PPO agent for team Pommerman

Robin Ranjit Singh Chauhan, Pathway Intelligence Inc. Agent and code: 2018 (one commit in April 2019).

> **Authorship.** Robin Ranjit Singh Chauhan designed and wrote the Pommitron agent and all of its code himself, by hand, in 2018 (last change April 2019). No AI wrote any of the agent or its code.  
> Only this write-up was written by Claude (an AI assistant), in 2026, from the author's code and his December 2018 slides, and checked against the code.

File references are to branch `freshy` of this repository. "Inferred" marks a claim that the code or the slides do not show directly.

## Abstract

Pommitron is a solo entry in the NeurIPS 2018 Pommerman competition [1]. It is a PPO2 policy [2, 3] with three additions that were unusual for a competition agent in 2018. (1) **Futron**, a separate CNN that predicts where flames will be at several horizons, trained by supervised learning on frames the policy never sees, and fed to the policy as extra input channels. (2) **Cirriculotron**, a curriculum system in which each training regime fixes the opponents, the environment settings and a weighted reward string. (3) **Immortatron**, which saves game states from just before a loss and restarts training from them. Opponents and the predictor run as ZeroMQ servers across many processes. Of about 100 submitted agents, 31 qualified for the tournament, and Pommitron ranked 20th of those 31. The code also records a reward-design gap: for most of 2018 no reward term penalised the agent's own death.

## 1 What is special

| Idea | What it does | Where |
|---|---|---|
| Futron | Predicts flames at +1 step and over the windows +3..+5 and +6..+12; output goes to the policy as 4 channels | `pommerman/memtron.py:373-420, 524-556` |
| Histron | Keeps 15 frames; the policy sees 2, Futron learns from the rest | `memtron.py:1007-1008, 1190-1197, 501-531` |
| Slicetron | 20-layer board encoding with CoordConv [5], ability and time layers | `pommerman/obs_transformer.py:83-202` |
| Centron | Re-centres every channel on the agent | `memtron.py:1300-1385` |
| Rewarditron | Reward as a weighted string of named terms | `pommerman/forward_model.py:18-36, 920-1006` |
| Cirriculotron + Envirotron | Regimes of opponents, environment settings and reward | `CIRRIC_indiv.py:298-580` |
| Immortatron | Near-death save and replay | `pommerman/envs/v0.py:239-277, 362-380` |
| Stimpytron | A harder scripted opponent | `pommerman/agents/stimpy_agent.py:304-325` |
| Ztron | ZeroMQ servers for opponents and for Futron | `pommerman/agents/composite_agent.py:326-466`, `zmq_lib.py` |

## 2 The problem

Pommerman is a Bomberman-like game on an 11x11 board [1]. In the team game, two teams of two play; each agent sees only part of the board. A bomb explodes 10 ticks after it is placed, and flames spread by blast strength, so a safe move now depends on events several steps ahead. The game reward is only +1 or -1 at the end. The environment and the organisers' scripted opponent were slow, which the author lists as a constraint.

## 3 Agent design

```
 observation (dict)
      |
 Slicetron: 20 layers, 11x11
      |
 Memtron:  Histron stores 15 frames ---> Futron training memory
      |    Pastron outputs newest 2 frames (40 channels)
      |                 |
      |          Futron CNN (local or ZeroMQ server)
      |                 |  4 flame maps
      +--------+--------+
               |  44 channels
 Centron: re-centre on the agent, pad -0.05
               |
 Convolutron (PPO2 policy): 3 x conv3x3(32) -> FC1000 -> policy and value heads (64)
               |
          action (one of 6)
```

**Slicetron** turns the observation into 20 planes: fog, self, enemy, ally, wood, rigid wall, two power-up planes, flames, bombs, blast strength, bomb life, and constant planes for can-kick, blast strength, ammo, x and y position (CoordConv [5]) and three time planes (`obs_transformer.py:149-202`).

**Convolutron.** The original base CNN design is [Ross Wightman](https://github.com/rwightman)'s; the author extended it: smaller dimensions for the 11x11 board, agent-relative input (Centron), and a second instance with a different design as Futron. The policy, `FeedForwardPolicy20`, takes 11x11x44 input through three 3x3 convolutions of 32 filters, a 1000-unit layer and two 64-unit heads (`pommerman/agents/stable_baselines_agent.py:143-181`). It is trained with PPO2 from stable-baselines [3] (`n_steps=128`, 4 minibatches, learning rate 1e-4 in the training scripts; `stable_baselines_agent.py:1100-1142`). The learner is agent 0 (`CIRRIC_indiv.py:176-177`).

## 4 The partial model-based design

The policy itself is model-free. The model-based part is narrow on purpose: it predicts only the dynamics that a policy finds hardest to learn from a sparse reward.

**Futron** is a separate Keras CNN with its own weights, trainer and server (`memtron.py:185-236, 373-420`). Its input is the two newest frames (11x11x40). It is fully convolutional: two 5x5 convolutions with batch norm, one 5x5 convolution applied four times with shared weights, and a 5x5 output layer with sigmoid. Loss is mean squared error.

**Several horizons.** The four output maps are flames at +1 step, and the union of flames over +3..+5 and over +6..+12 (`memtron.py:524-556`). Wider windows further ahead let one small net answer "will this cell burn soon" without predicting every step exactly.

**Histron as the data source.** Memtron keeps 15 frames and gives the policy only the newest 2. On each step the whole 15-frame window is written to Futron's memory (`memtron.py:1190-1197`, field 6). Futron's training pairs are built later from that window: frames 0 and 1 are the input, and the flames in frames 2 to 13 are the labels (`memtron.py:501-531`). Training uses all 8 rotations and reflections of the board (`memtron.py:627-676`). The name `HISTRON` first appears on 2018-10-19 (commit 8e78bab); on 2018-10-27 it became separate store and output lengths (commit b1c446f).

**Why this design.** The deck says Futron "removed the burden" of learning flame dynamics from the RL agent. Supervised labels exist on every frame, so the predictor learns from dense signal, and the policy no longer has to assign credit through the 10-tick bomb delay. Futron deliberately predicts no agents, so that the policy does not lock into one opponent's behaviour (deck).

**Relation to other work.** UNREAL [4] trains auxiliary prediction heads that share the policy's network. Futron instead has its own network, and its predictions are an input to the policy, not a shaping of shared features; the deck lists "multiheaded with policy" as future work. World Models [6] learn a full model and train a controller in its latent space. Futron is a much narrower forward model: one observation layer, a few horizons, no agents.

## 5 Curriculum training

**Rewarditron.** A reward is a string such as `0.5*woodburn+1.0*pueater+5.0*std+3.0*murder+1.0*theydie-team+4.0*kicker`. Each label names a preset of event factors, for example `woodburn` +0.05 per wood burned, `pueater` +0.1 per power-up, `kicker` +0.005 per kick, and `std` the game score (`forward_model.py:18-36, 920-1006`).

**Cirriculotron and Envirotron.** A training regime fixes seven values: weights for autokick, wood and blast strength; an environment stage; special flags; an opponent set; and a reward stage (`CIRRIC_indiv.py:298-528`). Environment options include starting with kick, random blast strength, start ammo, random bomb drops and a collapsing board. Each pass of a shell loop samples one environment and one opponent set, trains for a fixed number of steps, saves, and repeats (`CIRRIC_indiv.py:593-646`). Regimes were changed by hand between runs (inferred); the adaptive progression is a stub.

**Opponents.** The organisers' scripted SimpleAgent; **Stimpytron**, a modified SimpleAgent that, when every move is in range of a bomb, picks a random move that is not a dead end, which makes it harder to pin down; a pacifist variant that never bombs; copies of the learner's live weights (self-play, `wrap::0`); and saved checkpoints served over ZeroMQ, which reload as the trainer writes new weights.

**Immortatron** (first called Deathtron). In write mode the environment keeps its last 20 states; when the learner loses, it saves four of them from shortly before the loss. In read mode, each reset starts from a random saved state (`v0.py:239-277, 362-380`). This puts the agent straight into the rare, dangerous situations it most needs to practise. It is switched off in the committed code (`immortatron.py:8-15`); agent folders named `imort01` to `imort03` suggest it was used (inferred).

## 6 Infrastructure

One host ran on the order of 100 processes (inferred from the constants): 50 to 60 environment workers per training run, 15 Futron servers (ports 5550 to 5564), opponent pools of 8 servers on ports 7300 to 7600, and 20 evaluation workers reporting to a score server on port 9999 (`multipom.py`, `futron_serve_multi.py`, `multi_eval.py`, `pommerman/eval_server.py`). Training loops restart after crashes. The submission is a CPU-only Docker image (`run_sbl.sh`, `examples/docker-agent/Dockerfile.composite.003`). The author tried TensorForce, RLlib and Dopamine before moving to stable-baselines PPO2 on 2018-10-06.

## 7 Results and limits

- **Result:** About 100 agents were submitted; 31 did well enough to enter the tournament, and Pommitron ranked 20th of those 31 (author; the deck gives "20 out of 31 in agent rankings"). No other result and no ablation of Futron are in the repository, so Futron's benefit is not measured.
- **Weights:** the submitted agent loads `agent-ppo20-burn-005-selfteam-012-001-02-a`, which is not in the repository. A failed load is caught silently, so a rebuild runs untrained weights.
- **Compositron**, the rule-based switch between several agents, is disabled in the submission (`composite_agent.py:175-181`). The submission is one policy.
- **Futron details:** one output channel duplicates another, so the +2 step is missing; training clears 7 input layers that inference does not; the train/test split is made after augmentation. Which trainer produced the served model file is not shown.
- **Software:** the code needs the 2018 stack (Python 3.6, TensorFlow 1.x, stable-baselines, Keras 2.2, CUDA 9).

## 8 Lessons

**Own death was cheap.** Until the April 2019 commit, no reward preset penalised the agent's own death (`git diff d959ae1 a6c33ce`). In 2018 regimes, dying cost only the shaped reward the agent would have earned later, plus the end-of-game result, while terms such as enemy deaths and wood burned paid out. This matches the author's own account that the agent "didn't care whether it died". It is a small, concrete case of specification gaming: the agent follows the reward as written, not as meant, and nothing in the system checked what the sum of the terms rewarded.

**A one-line bug hid a whole term.** `if killer_agent_id:` treats agent id 0 as "no killer" (`forward_model.py:681`). The learner is agent 0, so it never received kill credit. A unit test with a known kill would have caught it.

**Silent fallbacks hide failures.** A failed weight load or Futron load gives a random network with no error. Learned components need their own tests; the PPO score alone cannot show a predictor bug.

## 9 Future work (from the 2018 deck)

Maskitron (mask known bad actions), Opponitron (model the opponents), Kaleidotron (board symmetry inside the network; a disabled prototype exists in `kaleidoscope_env.py`), Utilitron (several reward dimensions, towards general value functions), Futron as an extra head of the policy, Rememberator (a Bayesian state estimator), and parallel rollouts for planning.

## References

[1] Resnick, C. et al. (2018). Pommerman: A Multi-Agent Playground. https://arxiv.org/abs/1809.07124

[2] Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347

[3] Hill, A. et al. stable-baselines. https://github.com/hill-a/stable-baselines

[4] Jaderberg, M. et al. (2016). Reinforcement Learning with Unsupervised Auxiliary Tasks. https://arxiv.org/abs/1611.05397

[5] Liu, R. et al. (2018). An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution. https://arxiv.org/abs/1807.03247

[6] Ha, D. and Schmidhuber, J. (2018). World Models. https://arxiv.org/abs/1803.10122
