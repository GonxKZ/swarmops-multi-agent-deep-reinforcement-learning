"""Double Q learning for many robots, each on its own (`idqn`) or paid as a team (`vdn` and `qmix`)."""

import copy
from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor, nn

from swarmops.learning import returns
from swarmops.learning.actor import explore
from swarmops.learning.mixers import Monotonic, total
from swarmops.learning.networks import initialise
from swarmops.learning.optimiser import Optimiser
from swarmops.learning.options import ActionValue, each_seed
from swarmops.learning.runs import Runs, restarts
from swarmops.learning.types import Decision, Inputs, Sequences, Shape


class QLearning(Runs):
    on_policy = False

    def __init__(
        self,
        options: ActionValue,
        shape: Shape,
        device: torch.device,
        *,
        mixture: Literal["none", "sum", "monotonic"],
    ) -> None:
        ends = each_seed(options, "exploration", len(shape.seeds))
        super().__init__(options, shape, device, ends)
        self._options, self._mixture = options, mixture
        self.central = mixture == "monotonic" and shape.central > 0
        learned: list[nn.Module] = [self.robots]
        if mixture == "monotonic":
            self._mixer = Monotonic(self.seeds, self.robots.reader.outputs + shape.central)
            learned.append(self._mixer)
        for network in learned:
            initialise(network, self.first)
            network.to(device)
        # The targets come from a copy that follows the learned networks slowly: they would chase their own tail.
        self._learned, self._slow = (
            nn.ModuleList(learned),
            copy.deepcopy(nn.ModuleList(learned)).requires_grad_(requires_grad=False),
        )
        self._ends = torch.tensor(ends, device=device)
        self._decay = torch.tensor(each_seed(options, "exploration_decay", self.seeds), device=device)
        self._optimiser = Optimiser(
            self._learned.parameters(), each_seed(options, "learning_rate", self.seeds), options.max_gradient
        )
        del self.parts["actor"]
        self.parts.update(learned=self._learned, slow=self._slow, optimiser=self._optimiser)

    def initial_memory(self, envs: int, robots: int) -> Tensor:
        self.expect(robots)
        return torch.zeros(self.seeds, envs, robots, self.robots.keeps, device=self.device)

    @torch.no_grad()
    def act(self, inputs: Inputs, memory: Tensor, progress: float) -> Decision:
        values, memory = self.robots.step(inputs, memory)
        share = torch.maximum(self._ends, 1 - (1 - self._ends) * progress / self._decay)
        action = self.chance.choose(explore(values, share.view(-1, 1, 1, 1)))
        return Decision(action.byte(), None, memory)

    def learn(self, data: Sequences) -> Mapping[str, Tensor]:
        restart, ended, reward = restarts(data), data.ended, data.reward
        values, _ = self.robots(data.inputs, data.memory, restart)
        chosen = values[:, :-1].gather(-1, data.action.long().unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            older, _ = self._slow[0](data.inputs, data.memory, restart)
            following = returns.preferred(values[:, 1:], older[:, 1:])
        if self._mixture == "none":
            ended = ended.unsqueeze(-1)
        else:
            reward = reward.mean(dim=-1)  # the pay of each robot, so that orders and potential are averaged together
            chosen = self._mix(self._learned, chosen, data.inputs, slice(None, -1))
            with torch.no_grad():
                following = self._mix(self._slow, following, data.inputs, slice(1, None))
        target = returns.one_step(reward, following, ended, discount=self._options.discount)
        loss = (target - chosen).square().flatten(1).mean(dim=1)
        torch.autograd.backward(loss.sum())
        gradient = self._optimiser.step()
        with torch.no_grad():
            for slow, weight in zip(self._slow.parameters(), self._learned.parameters(), strict=True):
                slow.lerp_(weight, self._options.target_rate)
        return {
            "loss": loss.detach(),
            "value": chosen.detach().flatten(1).mean(dim=1),
            "target": target.flatten(1).mean(dim=1),
            "gradient": gradient,
        }

    def _mix(self, networks: nn.ModuleList, values: Tensor, inputs: Inputs, steps: slice) -> Tensor:
        """[S, T, E, A] to what the team expects, [S, T, E]."""
        if self._mixture == "sum":
            return total(values)
        seen = self.robots.reader(inputs)[:, steps]
        if self.central:
            if inputs.central is None:
                raise ValueError("this mixer reads the whole warehouse, and `central` is missing")
            seen = torch.cat([seen, inputs.central[:, steps].to(seen.dtype)], dim=-1)
        return networks[1](values, seen)
