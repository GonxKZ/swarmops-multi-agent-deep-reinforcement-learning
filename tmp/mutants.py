"""Throwaway: put one fault at a time in a copy of the package, and see whether some test notices it.

mutants.py <folder of the copy> <shard>/<shards> [words of the names...]
"""

import os
import shutil
import signal
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
shard, shards = (int(part) for part in sys.argv[2].split("/"))
COPY = Path(sys.argv[1]) / str(shard)
wanted = set(sys.argv[3:])

L, C = "tests/learning/", "tests/contracts/test_learners.py"
MUTANTS = [
    # name, file, before, after, tests
    ("an end is forgotten in the surprise", "returns.py", "reward + discount * alive * following - value", "reward + discount * following - value", [L + "test_returns.py"]),
    ("the advantage goes over a cut", "returns.py", "torch.logical_not(ended | cut)", "torch.logical_not(ended)", [L + "test_returns.py"]),
    ("the advantage goes over an end", "returns.py", "torch.logical_not(ended | cut)", "torch.logical_not(cut)", [L + "test_returns.py"]),
    ("the target chooses", "returns.py", "target.gather(-1, online.argmax(-1, keepdim=True))", "target.gather(-1, target.argmax(-1, keepdim=True))", [L + "test_returns.py"]),
    ("the target goes on after an end", "returns.py", "reward + discount * torch.logical_not(ended) * following", "reward + discount * following", [L + "test_returns.py"]),
    ("the objective is the largest of both", "returns.py", "torch.minimum(ratio", "torch.maximum(ratio", [L + "test_returns.py"]),
    ("seeds are standardised together", "returns.py", "around = tuple(range(1, values.dim()))", "around = tuple(range(values.dim()))", [L + "test_returns.py"]),
    ("the scale forgets the jump of the mean", "returns.py", " + jump.square() * before * new / self._count", "", [L + "test_returns.py"]),
    ("one limit for all the seeds", "optimiser.py", "norms = torch.stack(squares).sum(0).sqrt()", "norms = torch.stack(squares).sum(0).sum(0, keepdim=True).sqrt().expand(self._seeds)", [L + "test_optimiser.py"]),
    ("the clip is not applied", "optimiser.py", "self._gradient(parameter).mul_(self._spread(factors, parameter))", "pass", [L + "test_optimiser.py"]),
    ("one rate for all the seeds", "optimiser.py", "torch.tensor(rates, dtype=p.dtype, device=p.device)", "torch.tensor([rates[0]] * len(rates), dtype=p.dtype, device=p.device)", [L + "test_optimiser.py"]),
    ("Adam does not correct its beginning", "optimiser.py", "value=-1 / mean_so_far", "value=-1", [L + "test_optimiser.py"]),
    ("the mixture may fall: first layer", "mixers.py", "weights.abs()", "weights", [L + "test_mixers.py", L + "test_parity.py"]),
    ("the mixture may fall: second layer", "mixers.py", "combine.abs()", "combine", [L + "test_mixers.py", L + "test_parity.py"]),
    ("another curve in the mixture", "mixers.py", "nn.functional.elu(", "nn.functional.relu(", [L + "test_mixers.py", L + "test_parity.py"]),
    ("the mixture ignores the warehouse", "mixers.py", "torch.cat([each, summary.expand_as(each)], dim=-1)", "torch.cat([each, each], dim=-1)", [L + "test_mixers.py"]),
    ("each run with the weights of the first", "networks.py", "y = torch.baddbmm(self.bias, rows.reshape(groups, -1, inputs), self.weight)", "y = torch.baddbmm(self.bias, rows.reshape(groups, -1, inputs), self.weight[:1].expand_as(self.weight))", [L + "test_networks.py"]),
    ("the memory does not begin again", "networks.py", "memory = memory * carried[:, t]", "memory = memory * 1", [L + "test_networks.py"]),
    ("the memory has no reset gate", "networks.py", "torch.sigmoid(reset + old_reset) * old_write", "old_write", [L + "test_networks.py"]),
    ("the gradient goes back for ever", "networks.py", "if t and t % self._span == 0:", "if False:", [L + "test_networks.py"]),
    ("everybody is heard", "networks.py", "match = match.masked_fill(torch.logical_not(near).unsqueeze(-2), -math.inf)", "pass", [L + "test_networks.py", L + "test_actor.py"]),
    ("the seeds begin alike", "networks.py", "generators[group // each]", "generators[0]", [L + "test_networks.py"]),
    ("the window turns the other way", "features.py", "torch.arange(cells).view(side, side), k)", "torch.arange(cells).view(side, side), -k)", [L + "test_features.py"]),
    ("headings are not relative", "features.py", "(codes >> HEADING_SHIFT) - heading.unsqueeze(-1) & 3", "(codes >> HEADING_SHIFT) & 3", [L + "test_features.py"]),
    ("marks are not read", "features.py", "marks / 255, larger", "marks * 0, larger * 0", [L + "test_features.py"]),
    ("what is left stops counting", "features.py", "remaining / 2], dim=-1)", "remaining.clamp(max=16) / 2], dim=-1)", [L + "test_features.py"]),
    ("a robot cannot always wait", "features.py", " | (self.actions == Action.WAIT)", "", [L + "test_actor.py", L + "test_features.py"]),
    ("they are heard from six cells", "messages.py", "_REACH: Final = 5", "_REACH: Final = 6", [L + "test_messages.py"]),
    ("a robot hears itself", "messages.py", "(apart <= _REACH) & torch.logical_not(torch.eye(apart.shape[-1], dtype=torch.bool, device=apart.device))", "apart <= _REACH", [L + "test_messages.py"]),
    ("messages arrive from the last episode", "messages.py", "heard * torch.logical_not(restart)[..., None, None]", "heard", [L + "test_messages.py"]),
    ("messages arrive at once", "messages.py", "torch.cat([before.unsqueeze(1), said[:, :-1]], dim=1)", "said", [L + "test_messages.py", L + "test_actor.py"]),
    ("useless actions come out", "actor.py", "scores = scores.masked_fill(torch.logical_not(self.reader.useful(inputs)), -math.inf)", "pass", [L + "test_actor.py"]),
    ("exploring may make the best the least likely", "actor.py", "torch.minimum(share, (count - 1) / count)", "share.expand_as(count)", [L + "test_actor.py"]),
    ("the policy reads what only the critic may", "actor.py", "encoded = self.body.encode(self.reader(inputs))", "encoded = self.body.encode(self.reader(inputs)) + (0 if inputs.central is None else inputs.central.mean())", [L + "test_actor.py"]),
    ("the seeds draw alike", "chance.py", "torch.Generator(device).manual_seed(seed) for seed in seeds", "torch.Generator(device).manual_seed(0) for seed in seeds", [L + "test_runs.py"]),
    ("the last thing seen begins another episode", "runs.py", "inside = data.ended[:, :-1]\n    border = torch.zeros_like(data.ended[:, :1])\n    return torch.cat([border, inside, border], dim=1)", "border = torch.zeros_like(data.ended[:, :1])\n    return torch.cat([border, data.ended | data.cut], dim=1)", [L + "test_runs.py"]),
    ("a cut inside goes unnoticed", "runs.py", "if data.cut[:, :-1].any():", "if False:", [L + "test_runs.py"]),
    ("the loss is the mean of the seeds, in PPO", "ppo.py", "torch.autograd.backward(loss.sum())", "torch.autograd.backward(loss.mean())", [C + "::test_three_seeds_together_learn_what_each_one_learns_alone"]),
    ("the loss is the mean of the seeds, in Q", "q_learning.py", "torch.autograd.backward(loss.sum())", "torch.autograd.backward(loss.mean())", [C + "::test_three_seeds_together_learn_what_each_one_learns_alone"]),
    ("entropy is charged, not paid", "ppo.py", "- self._entropy * entropy", "+ self._entropy * entropy", [L + "test_ppo.py"]),
    ("the policy goes against the advantage", "ppo.py", "for x in (-gain, error.square(), entropy)", "for x in (gain, error.square(), entropy)", [C + "::test_it_learns_to_do_what_pays"]),
    ("the critic learns returns without their scale", "ppo.py", "- self._scale.normalise(pick(target))", "- pick(target)", [L + "test_ppo.py", C + "::test_it_learns_to_do_what_pays"]),
    ("the critic of mappo does not see the others", "ppo.py", "encoded.mean(dim=-2, keepdim=True).expand_as(encoded)", "encoded", [L + "test_ppo.py"]),
    ("the critic forgets while the robots act", "ppo.py", "return Decision(action.byte(), chosen, torch.cat([mine, critic], dim=-1))", "return Decision(action.byte(), chosen, torch.cat([mine, critic * 0], dim=-1))", [L + "test_ppo.py"]),
    ("the policy learns from a memory that it did not have", "ppo.py", "log_probs = self.robots(inputs, mine, pick(restart))[0]", "log_probs = self.robots(inputs, mine * 0 + 1, pick(restart))[0]", [L + "test_runs.py"]),
    ("the explained variance has no floor", "ppo.py", "(1 - wrong / spread.clamp(min=1e-8)).clamp(min=-1)", "1 - wrong / spread.clamp(min=1e-8)", [L + "test_ppo.py"]),
    ("a team is paid the sum", "q_learning.py", "reward = reward.mean(dim=-1)", "reward = reward.sum(dim=-1)", [L + "test_q_learning.py"]),
    ("the slow network never follows", "q_learning.py", "slow.lerp_(weight, self._options.target_rate)", "pass", [L + "test_q_learning.py", C + "::test_one_that_was_stopped_goes_on_as_if_nothing_had_happened"]),
    ("the learned network sets the target", "q_learning.py", "older, _ = self._slow[0](data.inputs, data.memory, restart)", "older = values", [L + "test_q_learning.py"]),
    ("exploration does not fall", "q_learning.py", "1 - (1 - self._ends) * progress / self._decay", "1 - 0 * progress / self._decay", [L + "test_q_learning.py"]),
    ("the digest is not looked at", "policy.py", "if hashlib.sha256(data).hexdigest() != model.weights.sha256:", "if False:", [L + "test_policy.py"]),
    ("the header is not looked at", "policy.py", "if there != right:", "if False:", [L + "test_policy.py"]),
    ("a weight may not be a number", "policy.py", "if not all(tensor.isfinite().all() for tensor in tensors.values()):", "if False:", [L + "test_policy.py"]),
    ("the size is not looked at", "policy.py", "if size > limit:", "if False:", [L + "test_policy.py"]),
    ("a warehouse that begins again remembers", "policy.py", "self._kept[:, torch.tensor(mask)] = 0", "pass", [L + "test_policy.py"]),
    ("a robot may keep its own message", "policy.py", "torch.randint(1, max(robots, 2), (1, envs, 1), generator=self._random)", "torch.randint(0, max(robots, 1), (1, envs, 1), generator=self._random)", [L + "test_policy.py"]),
    ("no message is ever lost", "policy.py", ">= channel.lost", ">= 0", [L + "test_policy.py"]),
    ("the policy scores in single precision", "policy.py", "Actor(network, runs=1).double()", "Actor(network, runs=1).float()", [L + "test_policy.py"]),
    ("the scores keep the digits in doubt", "policy.py", "_rounded(scores)[0].numpy()", "scores[0].numpy()", [L + "test_policy.py"]),
    ("the memory keeps the digits in doubt", "policy.py", "_rounded(scores)[0].numpy(), _rounded(kept)", "_rounded(scores)[0].numpy(), kept", [L + "test_policy.py"]),
    ("a zero lets the impossible out", "chance.py", "uniform.clamp(min=torch.finfo(kind).tiny)", "uniform", [L + "test_runs.py"]),
    ("the values begin far from nothing", "actor.py", "gain=0.01,  # every action", "gain=1.0,  # every action", [L + "test_q_learning.py::test_before_learning_nothing_is_worth_much"]),
    ("the mixture begins by adding a lot: shift", "mixers.py", "self.shift = Dense(groups, hidden, width, gain=0.01)", "self.shift = Dense(groups, hidden, width, gain=1.0)", [L + "test_q_learning.py::test_before_learning_nothing_is_worth_much"]),
    ("the mixture begins by adding a lot: offset", "mixers.py", "Dense(groups, width, 1, gain=0.01)", "Dense(groups, width, 1, gain=1.0)", [L + "test_q_learning.py::test_before_learning_nothing_is_worth_much"]),
    ("the second layer of the mixture is always the same", "mixers.py", "shift, combine, offset.squeeze(-1))", "shift, combine * 0 + 1, offset.squeeze(-1))", [L + "test_mixers.py"]),
    ("the mixture has no shift", "mixers.py", "shift, combine, offset.squeeze(-1))", "shift * 0, combine, offset.squeeze(-1))", [L + "test_mixers.py", L + "test_q_learning.py"]),
    ("the mixture has no offset", "mixers.py", "shift, combine, offset.squeeze(-1))", "shift, combine, offset.squeeze(-1) * 0)", [L + "test_mixers.py", L + "test_q_learning.py"]),
    ("the span is not that of the options", "runs.py", "span=options.span", "span=20", [C + "::test_no_option_is_there_for_nothing"]),
    ("the clip is not that of the options", "ppo.py", "pick(better), options.clip)", "pick(better), 0.2)", [C + "::test_no_option_is_there_for_nothing"]),
    ("the weight of the values is not that of the options", "ppo.py", "options.value_weight * value_loss", "0.5 * value_loss", [C + "::test_no_option_is_there_for_nothing"]),
    ("lambda is not that of the options", "ppo.py", "gae_lambda=options.gae_lambda", "gae_lambda=0.95", [C + "::test_no_option_is_there_for_nothing"]),
    ("the discount is not that of the options, in PPO", "ppo.py", "discount=options.discount", "discount=0.99", [C + "::test_no_option_is_there_for_nothing"]),
    ("the discount is not that of the options, in Q", "q_learning.py", "discount=self._options.discount", "discount=0.99", [C + "::test_no_option_is_there_for_nothing"]),
    ("the rate of the slow network is not that of the options", "q_learning.py", "self._options.target_rate", "0.01", [C + "::test_no_option_is_there_for_nothing"]),
    ("the largest gradient is not that of the options, in Q", "q_learning.py", "options.max_gradient", "10.0", [C + "::test_no_option_is_there_for_nothing"]),
    ("the largest gradient is not that of the options, in PPO", "ppo.py", "options.max_gradient,", "0.5,", [C + "::test_no_option_is_there_for_nothing"]),
    ("the epochs are not those of the options", "ppo.py", "range(options.epochs)", "range(2)", [C + "::test_no_option_is_there_for_nothing"]),
    ("the critic does not go back as far as the options say", "ppo.py", "span=options.span", "span=20", [C + "::test_no_option_is_there_for_nothing"]),
    ("the policy of values is always the best action", "policy.py", "if share is None else explore(values, values.new_tensor(share))", "if share is None else values.log_softmax(dim=-1)", [L + "test_policy.py"]),
]


def prepare() -> None:
    if COPY.exists():
        shutil.rmtree(COPY)
    (COPY / "src").mkdir(parents=True)
    shutil.copytree(HERE / "src/swarmops", COPY / "src/swarmops", ignore=shutil.ignore_patterns("__pycache__"))
    for native in (HERE / ".venv/lib").glob("python3.*/site-packages/swarmops/_core*.so"):
        shutil.copy(native, COPY / "src/swarmops")
    shutil.copytree(HERE / "tests", COPY / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HERE / "docs", COPY / "docs")
    shutil.copy(HERE / "pyproject.toml", COPY)


def run(tests: list[str]) -> int:
    """The tests in a process of their own, that has PyTorch loaded already."""
    child = os.fork()
    if child == 0:
        signal.alarm(600)
        os.chdir(COPY)
        out = os.open(COPY / "out.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.dup2(out, 1)
        os.dup2(out, 2)
        import swarmops  # noqa: PLC0415 - the copy, or no fault would be noticed

        if not swarmops.__file__.startswith(str(COPY)):
            print("this is not the copy:", swarmops.__file__)
            os._exit(9)
        code = pytest.main(["-x", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", "--tb=line", "-m", "not slow", *tests])
        os._exit(int(code))
    _, status = os.waitpid(child, 0)
    return os.waitstatus_to_exitcode(status)


sys.meta_path[:] = [finder for finder in sys.meta_path if not type(finder).__name__.startswith("ScikitBuild")]
sys.path[:] = [str(COPY / "src"), *(path for path in sys.path if path != str(HERE / "src"))]
prepare()
import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import safetensors.torch  # noqa: E402, F401

alive = []
chosen = [mutant for mutant in MUTANTS if not wanted or any(word in mutant[0] for word in wanted)]
every = sorted({test for mutant in chosen[shard::shards] for test in mutant[4]})
code = run(every)
print("without any fault:", code, (COPY / "out.txt").read_text().strip().splitlines()[-1], flush=True)
if code:
    print((COPY / "out.txt").read_text()[-3000:])
    raise SystemExit(1)
for name, file, before, after, tests in chosen[shard::shards]:
    path = COPY / "src/swarmops/learning" / file
    source = path.read_text()
    if source.count(before) != 1:
        print(f"?? {name}: the line is there {source.count(before)} times", flush=True)
        alive.append(name)
        continue
    path.write_text(source.replace(before, after))
    start = time.time()
    code = run(tests)
    path.write_text(source)
    text = (COPY / "out.txt").read_text().strip().splitlines()
    last = next((line for line in reversed(text) if "FAILED" in line or "Error" in line), text[-1] if text else "")
    print(f"{'killed' if code == 1 else f'ALIVE ({code})'} {time.time() - start:4.0f} s  {name}: {last[:150]}", flush=True)
    if code != 1:
        alive.append(name)
print("alive:", alive or "none")
