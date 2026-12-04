# Behavior Cloning and DAgger for Fetch Pick-and-Place

## 1. Overview

This project trains a policy to pick up a block with a simulated Fetch robot arm and move it to a target position. The policy is learned from demonstrations (imitation learning), not by trial and error, because the sparse reward makes this a hard problem for reinforcement learning.

Result: a behavior-cloning policy reaches 99.8% success on 473 held-out episodes at 18.5 steps per episode. DAgger, tested as an extension, gave no measurable improvement on this task.

## 2. Task

Pick-and-Place simulation task with a sparse reward signal, using the Fetch environment “FetchPickAndPlace-v4” (Gymnasium-Robotics): https://robotics.farama.org/envs/fetch/pick_and_place

The task is to design a controller/policy to move a block to a target position, on top of a table or in mid-air, reliably and quickly. The robot is a 7-DoF Fetch Mobile Manipulator with a two-fingered parallel gripper. It is controlled by small displacements of the gripper in Cartesian coordinates, and the inverse kinematics (joint positions) are computed internally by the MuJoCo framework.

Block and target positions are randomized at every reset. The task is continuing: the episode is never terminated, only truncated at the step limit.

| Item | Definition |
| :--- | :--- |
| Action (4) | `dx`, `dy`, `dz` displacement of the gripper, plus a gripper open/close command, each in `[-1, 1]` |
| Observation (28) | 25-value kinematic vector (gripper, block, fingers, velocities) + 3-value desired goal, concatenated |
| Reward (sparse) | `-1` per step until the block is within `0.05 m` of the goal, then `0` |
| Episode end | Truncated after `100` steps; never terminated |

* **Metrics:** success rate and average number of steps. Failed episodes count as `100` steps in the average, so a policy cannot look fast by failing.
* **Test protocol:** the policy is treated like a real robot. Each test episode is one attempt: the policy sees only the current observation, and there are no resets, retries, simulator-state copies, or action searches at test time.

## 3. Background

* Imitation learning learns a policy from expert data instead of from interaction with the environment.
* Behavior cloning (BC) is a type of IL. It uses supervised learning to learn a policy, `action = f(state)`, from a dataset of demonstrations `(state, action)`. It depends on high-quality demonstrations.
* **Compounding errors.** The policy only sees states the expert visited. After a small mistake it lands in a state the expert never showed it, makes a larger mistake there, and drifts off. This is distribution shift.
* DAgger addresses this by running the policy, labeling the states it actually visits with the expert's actions, and adding them to the dataset.

## 4. Approach

### 4.1 Scripted expert

**Building the expert dataset**

No Minari dataset exists for the Fetch environment, so I generated demonstrations with a hand-written, rule-based expert with four phases:

1. Move the gripper above the block, with the gripper open (this prevents the gripper from crashing into the block and moving it).
2. Descend to the block.
3. Close the gripper.
4. Lift and move to the goal position, then hold.

The expert has no memory: its phase follows from the current observation, so every state has exactly one expert action. This matters for cloning, because a memoryless network cannot represent history-dependent behavior. The expert is also fast, which matters because steps are a metric and the cloned policy copies its speed.

Data collection keeps only successful episodes and stops each at the first success: 3,000 episodes, 53,046 `(state, action)` pairs.

### 4.2 Policy and training

* **Network:** 28 inputs, two hidden layers of 256 units with ReLU, 4 outputs with Tanh.
* **Loss and optimizer:** MSE loss, Adam, batch size 128.
* **Input normalization:** the inputs are on very different scales. Therefore, each input is standardized with the mean and standard deviation of the training data. The same statistics are applied at training and at test time.

### 4.3 DAgger

* **Training data:** only states the perfect expert visits (distribution shift).
* **At test time:** the policy makes small errors, which put it in states the expert never visited. There it has no training examples, so its next action is worse, which pushes it further off. The errors compound over the episode.
* **DAgger's fix:** run the policy itself for multiple rounds (10 rounds, 50 episodes each). In each round record the states it actually visits, label them with the expert's actions (labels only, never executed), and add them to the dataset, then retrain for 10 epochs. The training data then covers the states the policy really ends up in.

## 5. Evaluation

* **Fixed seeds.** Every policy is tested on the same block and goal layouts, so differences come from the policy, not from easier or harder tasks.
* **Development vs. test seeds.** Seeds 0 to 99 were used while developing. The final numbers use fresh seeds 1000 to 1499.
* Episodes where the goal already lies within `0.05 m` of the block at reset are skipped, since they need no pick-and-place. This leaves 473 of 500 episodes.
* Success means the reward reaches `0` within `100` steps. Steps are counted to the first success.

## 6. Results

### 6.1 Held-out test (seeds 1000 to 1499, 473 episodes)

| Policy | Success rate | Mean steps |
| :--- | :---: | :---: |
| Expert (scripted) | 100.0% | 18.3 |
| Behavior cloning (150 epochs) | 99.8% | 18.5 |
| BC + DAgger (after round 10) | 100.0% | 18.3 |

DAgger rounds 1 to 10 ranged from 98.9% to 100% success and 18.3 to 19.4 steps on these seeds; the number for round 10 is reported without selecting the best round.

### 6.2 Development runs (seeds 0 to 99, 98 episodes)

| Policy | Success rate | Mean steps |
| :--- | :---: | :---: |
| Expert (scripted) | 100.0% | 18.3 |
| Initial BC, not normalized, 64 units, 20 epochs | 8.2% | 94.3 |
| BC, normalized, 256 units, 20 epochs | 99.6% | 19.0 |
| BC, normalized, 256 units, 50 epochs | 99.8% | 18.6 |
| BC, normalized, 256 units, 150 epochs | 99.8% | 18.5 |
| BC, normalized, 256 units, 1200 epochs | 99.4% | 19.0 |

## 7. Findings

* The initial policy failed from compounding errors. Its error against the expert was about 0.06 at the start of an episode and rose to about 0.6 later, with the gripper command (close/carry) the main failure.
* Improvement came from input normalization and a larger network (256 units).
* The BC agent training is stable: tested seed variation (`seed = [0, 1, 2]`) and the results are:
  * `seed = 0`: Success rate: 99.8% | Mean steps (all, failures = 100): 18.9
  * `seed = 1`: Success rate: 100.0% | Mean steps (all, failures = 100): 18.4
  * `seed = 2`: Success rate: 99.8% | Mean steps (all, failures = 100): 18.7
* Training length did not matter for plain BC.
* DAgger gave no measurable gain over a long-trained BC baseline: the baseline BC already reached 98% success rate, and the 99.8% $\rightarrow$ 100.0% difference is within normal evaluation noise.
* When successful, the policy is about as fast as the expert.

## 8. Setup

Tested on Google Colab with Python 3.13. MuJoCo is pinned because newer releases raised an assertion error in Gymnasium-Robotics when creating the Fetch environment.

The expert dataset is not included in the repository, as the notebook regenerates it in about 2.5 minutes.

## 9. Limitations

Simulation only, and the expert uses ground-truth positions from the observation.
