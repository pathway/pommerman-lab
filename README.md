# pommerman-lab: Pommitron

Pommitron is a PPO agent for the NeurIPS 2018 Pommerman competition (the deck calls it a self-play agent; see Curriculum). It pairs a PPO2 policy with a separate multi-step predictive model of flames (Futron), a curriculum system that mixes opponents, environments and reward strings (Cirriculotron), and near-death replay (Immortatron). The commits on `freshy` that are not upstream are by one author, from July 2018 to April 2019. Of about 100 submitted agents, 31 qualified for the tournament, and Pommitron ranked 20th of those 31.

> **Authorship.** Robin Ranjit Singh Chauhan designed and wrote the Pommitron agent and all of its code himself, by hand, in 2018. No AI wrote any of the agent or its code.  
> Only this README (and the separate write-up) was written by Claude (an AI assistant), in 2026, from the author's code and his 2018 slides, and checked against the code.

**Branches.** Branch `freshy` is the author's work. Branch `master` is the organisers' unchanged code (MultiAgentLearning/playground, Apache 2.0). This README describes `freshy`. File:line references are to `freshy` at HEAD (the April 2019 version).

## Key components

1. **A separate multi-step flame predictor.** Futron is a small Keras CNN, not a policy head. It predicts the Flames layer at +1 step, and as unions over 3 and 7 later steps. It learns from Histron: the 15-frame history that the policy never sees. (`pommerman/memtron.py:373-420, 524-556`)
2. **The prediction goes to the policy as input.** PPO sees 44 channels: 2 past frames of 20 layers plus 4 predicted maps. (`memtron.py:1109-1139`)
3. **Everything is centred on the agent**, with absolute CoordConv kept in two channels. (`memtron.py:1300-1385`)
4. **A reward string with named terms.** For example `0.5*woodburn+1.0*pueater+5.0*std+3.0*murder+...`. (`pommerman/forward_model.py:18-36, 939-1006`)
5. **A curriculum of regimes.** Each regime fixes env weights, an opponent set and a reward string. (`CIRRIC_indiv.py:298-580`)
6. **Near-death replay.** The env saves states from before a loss and restarts training from them. (`pommerman/envs/v0.py:239-277, 362-380`)
7. **Opponents served over ZeroMQ.** Checkpoints act as opponents from server farms and reload as the trainer writes them. (`pommerman/agents/composite_agent.py:326-466`)

## Architecture

**CNN credit.** The original base CNN design is [Ross Wightman](https://github.com/rwightman)'s; the author extended it: smaller dimensions for the 11x11 board, agent-relative input (Centron), and a second instance with a different design as Futron (deck, "Convolutron").

```
 raw obs --> Slicetron (20 layers, CoordConv, ability, time)
                |
                v
          Memtron / Pastron: stack of last 2 frames (store 15)
                |                         |
                |                  Futron (Keras CNN, ZeroMQ or local)
                |                  11x11x40 in -> 11x11x4 flame maps
                v                         |
          concat: 2x20 + 4 = 44 channels <-+
                |
                v
          Centron: re-centre on SELF, 11x11 crop
                |
                v
          PPO2 policy ppo20 (3 conv, FC1000, 64/64 heads) --> action (6)
```

Source: `composite_agent.py:116-206` (decision path), `memtron.py:1070-1139`.

## Components

Deck names are used. The deck spells "Cirriculotron" this way.

| Deck name | What it does | File |
|---|---|---|
| Slicetron | Turns the obs into 20 layers: Fog, SELF, ENEMY, ALLY, Wood, Rigid, power-ups, Flames, Bomb, bomb strength, bomb life, ability (3), x, y, time (3). | `pommerman/obs_transformer.py:83-202` |
| Memtron | Wraps the agent env. Holds the frame stack and calls Futron. | `memtron.py:1006-1139` |
| Pastron | The frame stack: 15 stored, newest 2 used. | `memtron.py:1006-1010, 1090-1110` |
| Histron | The long frame store (15 frames) that the policy never sees. It is written to Futron's memory on each step and gives Futron its training labels (frames 2 to 13). Added as the `HISTRON` flag on 2018-10-19 (commit 8e78bab); split into store and output lengths on 2018-10-27 (commit b1c446f). | `memtron.py:1007-1008, 1190-1197, 501-531` |
| Futron | Predicts future flames. Own weights, own trainer. | `memtron.py:373-420, 627-676` |
| Centron | Re-centres all channels on the agent. | `memtron.py:1300-1498` |
| Convolutron | The policy net, and the Futron net. The original base CNN design is [Ross Wightman](https://github.com/rwightman)'s; the author extended it: smaller dimensions for the 11x11 board, agent-relative input (Centron), and a second instance with a different design as Futron (deck, "Convolutron"). | `stable_baselines_agent.py:143-181`; `memtron.py:185-236` |
| Rewarditron | Reward-string parser and sub-reward table. | `forward_model.py:18-36, 939-1006` |
| Envirotron | Env knobs: layout, wood, ammo, autokick, blast strength, random bombs. | `pommerman/envs/utility.py`, `characters.py`, `envs/v0.py:144-179` |
| Cirriculotron | Regime sampler that builds one training command per chunk. | `CIRRIC_indiv.py` |
| Immortatron | Near-death save and replay. | `envs/v0.py:239-277`; `immortatron.py:8-15` |
| Stimpytron | Modified SimpleAgent. When all four moves are in range of a bomb, it picks a random move that is not a dead end (else Stop). | `pommerman/agents/stimpy_agent.py:304-325` |
| Compositron | Rule-based choice between agents. Disabled in the submitted agent (see limits). | `composite_agent.py:175-181` |
| Ztron | ZeroMQ servers for remote opponents and for Futron. | `composite_agent.py:326-466`; `zmq_lib.py` |
| Rememberator | Persistent board memory under fog (built Oct 2018, switched off); full-board observations captured as belief targets; belief-state predictor networks designed | `memtron.py:241-284, 731-1004` |
| Kaleidotron | Eight-fold rotation and reflection: augmentation used for Futron training; environment wrapper (off), action remap and rotation-equivariant policy head built | `stats_help.py:70`, `kaleidoscope_env.py`, `agentlibs.py:22-40`, `stable_baselines_agent.py:240-292` |
| Utilitron | Reward computed as about 18 named terms and mixed by a weighted string | `forward_model.py:914-1128` |
| Opponitron | Opponent pools: scripted agents, the learner's live weights, earlier policies served over ZeroMQ | `CIRRIC_indiv.py:71-163` |
| Maskitron | Action-mask design in the policy code; invalid-action penalties and bomb-dodging training used | `stable_baselines_agent.py:225-239`, `forward_model.py:285-306` |

Slicetron detail: Passage and AgentDummy are computed but not emitted. Time layers are a linear plane, a 25-step chunk counter and a 25-step phase plane (`obs_transformer.py:167-180`).

## Futron

- Input: last 2 frames, 11x11x40. Output: 4 sigmoid maps. Loss: MSE. (`memtron.py:145-165, 214-236`)
- Labels come retroactively from Histron, the stored 15-frame window: the two oldest frames are the input, later Flames layers are the labels. The whole window is written to Futron's memory with each step (`memtron.py:1190-1197`, field 6) and read back at `memtron.py:501-531`.
- The 4 maps: +1 step, +1 step again, max over +3..+5, max over +6..+12. (`memtron.py:524-556`)
- Training uses all 8 rotations and flips. (`memtron.py:627-676`)
- Serving: ZeroMQ ROUTER/DEALER, one worker thread per process, 15 CPU processes on ports 5550-5564. (`futron_serve_multi.py:1-16`; `memtron.py:1617-1656`)

Known defects in the code: Channel 1 duplicates channel 0, and the +2 frame is dropped. The layer names "Flames2-5" and "Flames5-15" do not match the offsets (`obs_transformer.py:222-226`). Training zeroes 7 input layers that inference does not (`obs_transformer.py:284-293`). The train/test split happens after augmentation, so rotated copies can sit in both sets (inferred). The deck says "flame and bomb cnn". The current trainer predicts flames only. Which trainer produced the served `futron_model_01.keras` cannot be told from the code. In the committed code the memory writers for Futron training data are off (`REDIS = False`, `MEMTRON_FILESYSTEM_WRITE = False`, `memtron.py:16-18, 298`), so `train_step` has no data source until they are switched on. No ablation is in the repo, so the benefit of Futron is not shown.

## Reward DSL

A reward is `factor*label+factor*label+...`. `parse_reward_string` splits it. Labels index a fixed table, so a new term needs a code edit. An unknown label raises KeyError. (`forward_model.py:18-36, 939-1006`)

```
0.5*woodburn+1.0*pueater+5.0*std+3.0*murder+1.0*theydie-team+4.0*kicker
```

Sample terms: `woodburn` +0.05 per wood burned. `pueater` +0.1 per power-up. `kicker` +0.005 per kick. `std` is the game score: in FFA +1 for the winner and -1 for the others at the end, -1 per step for a dead agent, -1 for all on timeout (`forward_model.py:1130-1152`; the team branch was not read). (`forward_model.py:920-1006`)

Known bugs:
- `if killer_agent_id:` treats agent 0 as "no killer", so agent 0 never gets `kill` credit (the `kill_enemy` term in `murder`). The training command lists the learner first, so it is agent 0 (inferred from `CIRRIC_indiv.py:177`). (`forward_model.py:681`)
- Until mid-November 2018 the reward tables had no explicit death term. The `die` penalties were added between 19 and 21 November 2018, days before submission; they are in the submission image and were published in commit a6c33ce (dated April 2019).
- Enemy-death credit (`deaths_enemy`) goes to every living agent that has the dead agent as an enemy, whoever caused the death (`forward_model.py:651-670`).

## Curriculum

Each training pass runs `CIRRIC_indiv.py <label> <mode> 0 <lr> <steps_k> <regime>`. It samples one env id, opponent set and specials, builds a `train_tf_adaptive.py` command, trains `steps_k*1000` steps, and exits. A shell `while [ 1 ]` loop resamples on the next pass. (`CIRRIC_indiv.py:593-646`; `trainer_kick.sh:38-75`)

A regime has 7 values: autokick, wood and blast-strength weights; an env stage; specials; opponent weights; a reward stage. The deck names two axes (opponent, environment). The code adds the reward string as a third. (`CIRRIC_indiv.py:298-580`)

Opponent sets include: Simple/Stimpy mixes, three SimplePeace agents, self-play copies (`wrap::0`), and remote checkpoints. (`CIRRIC_indiv.py:77-172`)

**Worked regime: `team-kick-megakick`** (`trainer_kick.sh`, lr 0.0001, 80k steps). Autokick on, wood on, blast strength fixed, stage 93. It expands to a Pommerman FFA env, `ppo20` learner, opponents `SimpleAgent, StimpyAgent, StimpyAgent`, and reward `0.5*woodburn+1.0*pueater+5.0*std+3.0*murder+1.0*theydie-team+4.0*kicker`. The expansion was produced by running `build_cmd` in a stub, with no training. (`CIRRIC_indiv.py:476-484, 228`)

Limits of the curriculum:
- Regime weights are static. The adaptive progression is not implemented: performance is a constant 0.1 and the time limit is 0. Regime changes were made by hand (inferred). (`CIRRIC_indiv.py:261-286`)
- All scripts pass `rand=0`, so autokick, wood and blast strength use argmax, not sampling. Wood is always on. (`CIRRIC_indiv.py:539-541`; `stats_help.py:50-57`)
- Any `wrap` opponent set forces lr 0.01, local mode and 5k steps. (`CIRRIC_indiv.py:581-585`)
- The deck is titled "Self-Play Agent". In code, self-play is only the `wrap::0` sets, used by the `team` regime. Most opponents are scripted or remote checkpoints.

## Immortatron

Formerly Deathtron. In write mode `Pomme.step` keeps the last up to 20 states. When agent 0's standard reward is -1, it saves four of them, roughly 19, 13, 7 and 1 steps before the end (inferred from the pops). In read mode, `reset()` loads a random saved state. (`envs/v0.py:239-277, 362-380`)

It is off in committed code: `Immortatron.mode = None`. The CLI flags `--deathtron_mode` and `--deathtron_folder` are read nowhere. No saved-state folder is in the repo. (`immortatron.py:8-15`; `cliutil.py:56-57`) Agent folders named `imort01..03` suggest it ran (inferred). No time-saving claim can be checked here.

## Infrastructure

- One host (inferred from localhost addresses). Python launches shell-wrapped processes with a `multiprocessing.Pool`. (`multiport.py:1-28`)
- Opponent farms: 8 processes per pool on ports 7300 (start), 7400 (main), 7500 (kick), 7600 (collapse). Servers reload `agent.pkl` every 20000 requests. (`multipom.py:1-21`; `composite_agent.py:360-366`)
- Evaluation: 20 parallel eval processes send win/lose/tie counts to a score server on `localhost:9999`. (`multi_eval.py:1-21`; `eval_server.py:41-107`; `scoreboard.py`)
- Training: 50 to 60 env subprocesses. Crashes restart through the shell loop. (`trainer_kick.sh:39`; `trainer_burn_team.sh:57`)
- Redis code exists. The score path does not use it. (`stable_baselines_agent.py:904-910`)
- Submission: `PommitronAgent` in a Docker image, CPU only (`CUDA_VISIBLE_DEVICES=""`). (`run_sbl.py:13-19, 51`; `run_sbl.sh:4`; `examples/docker-agent/Dockerfile.composite.003`)

## History

| Month | What changed | Library |
|---|---|---|
| Jul 2018 | Iterative training from the command line, adaptive composite curriculum | TensorForce |
| Jul-Sep 2018 | `train_rllib.py` added 30 Jul; RLlib runloops in a 7 Sep commit | RLlib |
| Sep 2018 | Dockerize (PR #3), Rainbow runs, reward-credit fixes | Dopamine |
| Oct 2018 | "integrated stable baselines" 6 Oct, "selfplay begins" 7 Oct, Memtron, Stimpy and SimplePeace 19 Oct, team 21 Oct, curriculum 26 Oct | stable-baselines PPO2 |
| Nov 2018 | Run loops and eval server 17 Nov; last 2018 commit 19 Nov | stable-baselines PPO2 |
| Apr 2019 | One commit, "pre tournament changes". Not examined. | stable-baselines PPO2 |

Source: `git log --author=pathwayi origin/freshy`.

## Results and limits

- **Ranking:** About 100 agents were submitted; 31 did well enough to enter the tournament, and Pommitron ranked 20th of those 31 (author; the deck gives "20 out of 31 in agent rankings"). Nothing in the repo reproduces this number.
- **Weights.** The submitted agent loads `agent-ppo20-burn-005-selfteam-012-001-02-a`. Its weights and the author's evaluation scores are in the private submission-image repository, not in this repository. `pom_load_model` catches load errors, so a rebuild from this repository alone runs a randomly initialised network with no error. (`composite_agent.py:90-92`; `stable_baselines_agent.py:690-702`)
- **Compositron is dead code in the submission.** The rule block is overwritten by `agent_label='start'`. The deck describes composing several agents. The code runs one policy; this README follows the code. (`composite_agent.py:175-181`)
- **2018 stack.** The Docker image is CUDA 9.0 on Ubuntu 16.04 with TensorFlow 1.12 and unpinned stable-baselines, Keras and gym. (`Dockerfile.composite.003:1-45`)
- **Changed baseline.** The owner's `SimpleAgent` differs from the organisers' (search depth 7, FIFO queue). Scores against it do not compare directly with the official one (inferred). (`git diff origin/master origin/freshy -- pommerman/agents/simple_agent.py`)
- **Pickle warning.** `agent-*/agent.pkl` files are Python pickles. Loading a pickle runs code. Load only files you trust.
- No ablation of Futron, the curriculum or Immortatron is in the repo.

## Repository map

| Path | Content |
|---|---|
| `pommerman/memtron.py` | Memtron, Pastron, Futron, Centron, Futron server |
| `pommerman/obs_transformer.py` | Slicetron |
| `pommerman/forward_model.py` | Game rules and Rewarditron |
| `pommerman/envs/` | Envs, Envirotron, Immortatron hooks |
| `pommerman/agents/` | `composite_agent.py`, `stable_baselines_agent.py`, `stimpy_agent.py`, `simplepeace_agent.py` |
| `CIRRIC_indiv.py`, `train_tf_adaptive.py` | Curriculum and one training chunk |
| `trainer_*.sh`, `runloop_*.sh` | Hand-edited run scripts |
| `multipom.py`, `multi_eval*.py`, `agent_serve_multi.py`, `futron_serve_multi.py` | Process farms and eval |
| `run_sbl.py`, `examples/docker-agent/` | Competition submission |
| `futron_model_01.keras`, `futron_model_2p2f.keras` | Futron models |

## Related

- Each component, including the 2018 deck's further items and their status in the code, is described in the write-up (section 6 and section 11).

- **Write-up and bibliography:** [github.com/pathway/pommitron](https://github.com/pathway/pommitron): a short technical paper on the agent ([PDF](https://github.com/pathway/pommitron/blob/main/paper/pommitron.pdf)) and 35 related works.
- **Design notes from 2018:** the [pommerman-private wiki](https://github.com/pathway/pommerman-private/wiki/Home).
- **The author's podcast:** [TalkRL](https://talkrl.com).

## License

Apache 2.0. The base code is from MultiAgentLearning/playground. Pommitron additions are on top of it.
