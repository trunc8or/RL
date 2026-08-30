import copy, random, os, csv
import numpy as np
import torch
import torch.nn.functional as F
from controllers.rl.agent import RLAgentController, flatten_state, N_ACTIONS_PER_ELEVATOR
from controllers.rl.models import QNetwork
from controllers.rl.replay_buffer import ReplayBuffer
from simulation.env import ElevatorEnv


def train(config, n_episodes=500, checkpoint_interval=100, traffic_profiles=None):
    building_cfg = config["building"]
    n_elevators = building_cfg["n_elevators"]
    n_floors = building_cfg["n_floors"]

    env = ElevatorEnv(config)
    state_dim = RLAgentController._infer_state_dim(n_elevators, n_floors) + 1

    q_net = QNetwork(state_dim, N_ACTIONS_PER_ELEVATOR)
    target_net = copy.deepcopy(q_net)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=1e-4)
    buffer = ReplayBuffer(capacity=200_000)

    epsilon, epsilon_min, epsilon_decay = 1.0, 0.05, 0.99
    gamma, batch_size, target_update_every = 0.99, 128, 10

    best_eval_reward = float("-inf")
    best_state_dict = None

    # --- All setup that the loop depends on MUST happen before the loop ---
    checkpoint_dir = config.get("logging", {}).get("checkpoint_dir", "results/checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    reward_log_path = f"{checkpoint_dir}/reward_log.csv"
    with open(reward_log_path, "w", newline="") as f:
        csv.writer(f).writerow(["episode", "reward", "epsilon"])

    for episode in range(n_episodes):
        if traffic_profiles:
            config["traffic"] = random.choice(traffic_profiles)
        state = env.reset(seed=episode)
        episode_reward = 0.0
        done = False

        while not done:
            base_vec = flatten_state(state, n_elevators, n_floors)
            actions = []
            per_elevator_state_vecs = []
            for i in range(n_elevators):
                vec = np.concatenate([base_vec, [i / max(n_elevators - 1, 1)]])
                per_elevator_state_vecs.append(vec)
                if random.random() < epsilon:
                    a = random.randint(0, N_ACTIONS_PER_ELEVATOR - 1)
                else:
                    with torch.no_grad():
                        q_values = q_net(torch.from_numpy(vec).float().unsqueeze(0))
                    a = int(torch.argmax(q_values, dim=1).item())
                actions.append(a)

            next_state, reward, done, info = env.step(actions)
            next_base_vec = flatten_state(next_state, n_elevators, n_floors)

            for i in range(n_elevators):
                s_i = per_elevator_state_vecs[i]
                s_next_i = np.concatenate([next_base_vec, [i / max(n_elevators - 1, 1)]])
                buffer.push(s_i, actions[i], reward, s_next_i, float(done))

            state = next_state
            episode_reward += reward

            if len(buffer) >= batch_size:
                states, acts, rewards, next_states, dones = buffer.sample(batch_size)
                states_t = torch.from_numpy(states)
                next_states_t = torch.from_numpy(next_states)
                acts_t = torch.from_numpy(acts)
                rewards_t = torch.from_numpy(rewards)
                dones_t = torch.from_numpy(dones)

                q_pred = q_net(states_t).gather(1, acts_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    q_next = target_net(next_states_t).max(dim=1)[0]
                    q_target = rewards_t + gamma * q_next * (1 - dones_t)

                loss = F.mse_loss(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
                optimizer.step()

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        if episode % target_update_every == 0:
            target_net.load_state_dict(q_net.state_dict())

        # Periodic checkpoint -- restores the ability to inspect/use
        # intermediate training states, not just the final episode.
        if checkpoint_interval > 0 and episode > 0 and episode % checkpoint_interval == 0:
            interim_path = f"{checkpoint_dir}/dqn_episode{episode}.pt"
            torch.save(q_net.state_dict(), interim_path)
            print(f"  -> checkpoint saved: {interim_path}")

        # Fixed-seed greedy evaluation -- tracks the best-ever policy so a
        # single unlucky final episode can't ruin the saved checkpoint.
        if episode % 50 == 0:
            eval_state = env.reset(seed=999999)
            eval_reward = 0.0
            eval_done = False
            while not eval_done:
                eval_base_vec = flatten_state(eval_state, n_elevators, n_floors)
                eval_actions = []
                for i in range(n_elevators):
                    vec = np.concatenate([eval_base_vec, [i / max(n_elevators - 1, 1)]])
                    with torch.no_grad():
                        q_values = q_net(torch.from_numpy(vec).float().unsqueeze(0))
                    eval_actions.append(int(torch.argmax(q_values, dim=1).item()))
                eval_state, r, eval_done, _ = env.step(eval_actions)
                eval_reward += r
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                best_state_dict = copy.deepcopy(q_net.state_dict())
                print(f"  -> new best eval reward: {eval_reward:.2f} (episode {episode})")

        if episode % config.get("logging", {}).get("log_interval_episodes", 10) == 0:
            print(f"Episode {episode:4d} | reward {episode_reward:8.2f} | epsilon {epsilon:.3f}")

        with open(reward_log_path, "a", newline="") as f:
            csv.writer(f).writerow([episode, episode_reward, epsilon])

    final_path = f"{checkpoint_dir}/dqn_final.pt"
    torch.save(best_state_dict if best_state_dict is not None else q_net.state_dict(), final_path)
    print(f"Saved final checkpoint to {final_path}")