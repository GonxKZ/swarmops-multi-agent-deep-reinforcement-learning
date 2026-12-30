"""A Hypothesis that looks for a failure and does not make it smaller: `mutants.py` only asks whether there is one."""

from hypothesis import Phase, settings

settings.register_profile("unshrunk", phases=(Phase.explicit, Phase.generate))
settings.load_profile("unshrunk")
