"""PPO for many robots, with a critic that sees what the robot sees (`ippo`) or the whole warehouse (`mappo`)."""

from collections import defaultdict
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from swarmops.learning import returns
from swarmops.learning.features import Reader
from swarmops.learning.networks import Body, initialise
from swarmops.learning.optimiser import Optimiser
from swarmops.learning.options import PolicyGradient, each_seed
from swarmops.learning.runs import Runs, picked, restarts
from swarmops.learning.types import Decision, Inputs, Sequences, Shape


class Critic(nn.Module):
    """What each robot can expect to be paid from now on.

    The central one also reads `Inputs.central`, and puts next to each robot the mean of all of them: that works for
    any number of robots.
    """

    def __init__(self, groups: int, shape: Shape, options: PolicyGradient, *, central: bool) -> None:
        super().__init__()
        self._central = shape.central if central else 0
        self._together = central
        self.reader = Reader(shape.spec)
        self.body = Body(
            groups,
            self.reader.outputs + self._central,
            1,
            hidden=options.hidden,
            memory=options.memory,
            beside=options.hidden if central else 0,
            gain=1.0,
            span=options.span,
        )

    def forward(self, inputs: Inputs, memory: Tensor, restart: Tensor) -> tuple[Tensor, Tensor]:
        """[S, T, E, A], in the scale of the returns that it has learned, and its memory after the last step."""
        seen = self.reader(inputs)
        if self._central:
            if inputs.central is None:
                raise ValueError("this critic reads the whole warehouse, and `central` is missing")
            seen = torch.cat([seen, inputs.central.to(seen.dtype)], dim=-1)
        encoded = self.body.encode(seen)
        if self._together:
            encoded = torch.cat([encoded, encoded.mean(dim=-2, keepdim=True).expand_as(encoded)], dim=-1)
        value, memory = self.body(encoded, memory, restart)
        return value.squeeze(-1), memory


class PPO(Runs):
    on_policy = True

    def __init__(self, options: PolicyGradient, shape: Shape, device: torch.device, *, central: bool) -> None:
        super().__init__(options, shape, device)
        self.central = central
        self._options = options
        self._critic = Critic(self.groups, shape, options, central=central)
        for network in (self.robots, self._critic):
            initialise(network, self.first)
            network.to(device)
        self._entropy = torch.tensor(each_seed(options, "entropy", self.seeds), device=device)
        self._scale = returns.Scale(self.seeds, device)
        self._optimiser = Optimiser(
            [*self.robots.parameters(), *self._critic.parameters()],
            each_seed(options, "learning_rate", self.seeds),
            options.max_gradient,
        )
        self.parts.update(critic=self._critic, scale=self._scale, optimiser=self._optimiser)

    def initial_memory(self, envs: int, robots: int) -> Tensor:
        self.expect(robots)
        return torch.zeros(self.seeds, envs, robots, self.robots.keeps + self._options.memory, device=self.device)

    @torch.no_grad()
    def act(self, inputs: Inputs, memory: Tensor, progress: float) -> Decision:
        mine, critic = self._apart(memory)
        scores, mine = self.robots.step(inputs, mine)
        log_probs = scores.log_softmax(dim=-1)
        action = self.chance.choose(log_probs)
        if self._options.memory:
            restart = torch.zeros(self.seeds, 1, len(critic[0]), dtype=torch.bool, device=self.device)
            _, critic = self._critic(inputs.map(lambda field: field.unsqueeze(1)), critic, restart)
        chosen = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return Decision(action.byte(), chosen, torch.cat([mine, critic], dim=-1))

    def learn(self, data: Sequences) -> Mapping[str, Tensor]:
        options, envs = self._options, data.reward.shape[2]
        if envs < options.minibatches:
            raise ValueError(f"{envs} warehouses per seed cannot be split into {options.minibatches} minibatches")
        restart = restarts(data)
        expected = self._scale.restore(self._values(data, restart))
        ended, cut = data.ended.unsqueeze(-1), data.cut.unsqueeze(-1)
        advantage = returns.advantage(
            data.reward,
            expected[:, :-1],
            expected[:, 1:],
            ended,
            cut,
            discount=options.discount,
            gae_lambda=options.gae_lambda,
        )
        target = advantage + expected[:, :-1]
        self._scale.update(target)
        better = returns.standardise(advantage)  # once for all the data, as the authors of both methods do
        figures: defaultdict[str, list[Tensor]] = defaultdict(list)
        for _ in range(options.epochs):
            for part in self.chance.orders(envs).tensor_split(options.minibatches, dim=1):
                for name, figure in self._update(data, restart, better, target, part).items():
                    figures[name].append(figure)
        wrong, spread = (x.flatten(1).var(dim=1, correction=0) for x in (advantage, target))
        return {
            **{name: torch.stack(figure).mean(dim=0) for name, figure in figures.items()},
            "value": expected[:, :-1].flatten(1).mean(dim=1),
            "return": target.flatten(1).mean(dim=1),
            # 1, the critic foresaw every return; 0, it did no better than their mean. If they are all alike there is
            # nothing to explain, and any doubt would give a huge number: it stops at -1.
            "explained_variance": (1 - wrong / spread.clamp(min=1e-8)).clamp(min=-1),
        }

    @torch.no_grad()
    def _values(self, data: Sequences, restart: Tensor) -> Tensor:
        """[S, T + 1, E, A], in as many pieces as minibatches, because it does not all fit in a graphics card."""
        envs = torch.arange(restart.shape[2], device=self.device).expand(self.seeds, -1)
        values: list[Tensor] = []
        for part in envs.tensor_split(self._options.minibatches, dim=1):
            pick, memory = picked(slice(None), part), self._memory(data, part)[1]
            values.append(self._critic(data.inputs.map(pick), memory, pick(restart))[0])
        return torch.cat(values, dim=2)

    def _update(
        self, data: Sequences, restart: Tensor, better: Tensor, target: Tensor, part: Tensor
    ) -> dict[str, Tensor]:
        """One step of the optimiser with the warehouses of `part`, [S, M].

        `better` is how much better than expected each action went, in deviations.
        """
        if data.log_prob is None:
            raise ValueError("PPO needs to know how likely each action was when it was chosen: `log_prob`")
        options, pick = self._options, picked(slice(0, data.reward.shape[1]), part)
        inputs, (mine, critic) = data.inputs.map(pick), self._memory(data, part)
        log_probs = self.robots(inputs, mine, pick(restart))[0].log_softmax(dim=-1)
        chosen = log_probs.gather(-1, pick(data.action).long().unsqueeze(-1)).squeeze(-1)
        change = chosen - pick(data.log_prob)
        ratio = change.exp()
        gain = returns.surrogate(ratio, pick(better), options.clip)
        # An action that is never taken adds nothing: 0 times minus infinity would not be a number.
        entropy = -(log_probs.exp() * log_probs.masked_fill(log_probs.isinf(), 0)).sum(dim=-1)
        error = self._critic(inputs, critic, pick(restart))[0] - self._scale.normalise(pick(target))
        policy_loss, value_loss, entropy = (x.flatten(1).mean(dim=1) for x in (-gain, error.square(), entropy))
        loss = policy_loss + options.value_weight * value_loss - self._entropy * entropy
        torch.autograd.backward(loss.sum())  # not the mean: a seed learns the same whoever is beside it
        ratio, change = ratio.detach().flatten(1), change.detach().flatten(1)
        return {
            "policy_loss": policy_loss.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy.detach(),
            "divergence": (ratio - 1 - change).mean(dim=1),  # how far the policy is from the one that chose
            "clipped": ((ratio - 1).abs() > options.clip).to(ratio.dtype).mean(dim=1),
            "gradient": self._optimiser.step(),
        }

    def _memory(self, data: Sequences, part: Tensor) -> tuple[Tensor, Tensor]:
        """What the warehouses of `part` remembered at the first step."""
        seeds = torch.arange(self.seeds, device=self.device)
        return self._apart(data.memory[seeds[:, None], part])

    def _apart(self, memory: Tensor) -> tuple[Tensor, Tensor]:
        """What the robots remember and what the critic does: they travel together."""
        return memory[..., : self.robots.keeps], memory[..., self.robots.keeps :]
