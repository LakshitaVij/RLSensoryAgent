"""How the deployed agent turns its scores into one action (inference setting only; the trained model is unchanged).

"top": always the highest-probability allowed action (argmax; what Sessions 1 and the 22:54 pattern-3 session used).
"sample": draw from the agent's own probabilities over the allowed actions, as PPO does during training ("free choice").
The draw uses a numpy generator with a logged seed, and each decision's probabilities are recorded, so a session is reproducible.
"""
import numpy as np
import torch

_AGENT = {}


def load_agent(model_path, features):
    key = (str(model_path), tuple(features))
    if key not in _AGENT:
        import gymnasium as gym
        import wesad_ppo
        from env import WesadStressEnv
        envs = gym.vector.SyncVectorEnv([lambda: WesadStressEnv(split="validation", features=list(features))])   # only to size the network
        agent = wesad_ppo.Agent(envs)
        agent.load_state_dict(torch.load(model_path, map_location="cpu"))
        agent.eval()
        _AGENT[key] = agent
    return _AGENT[key]


def probabilities(agent, obs, mask):
    with torch.no_grad():
        logits = agent.actor(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))[0].double().numpy()
    logits = np.where(np.asarray(mask, bool), logits, -np.inf)
    p = np.exp(logits - logits.max())
    return p / p.sum()


def make_policy(model_path, features, choice, seed=None, record=None):
    agent = load_agent(model_path, features)
    rng = np.random.default_rng(seed)

    def policy(obs, mask):
        p = probabilities(agent, obs, mask)
        a = int(np.argmax(p)) if choice == "top" else int(rng.choice(len(p), p=p))
        if record is not None:
            record["probs"] = [round(float(x), 4) for x in p]
        return a
    return policy
