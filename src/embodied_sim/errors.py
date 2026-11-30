"""Exception hierarchy for embodied_sim."""


class SimulationError(Exception):
    """Base class for all errors raised by this package."""


class LayoutError(SimulationError):
    """An ASCII layout is malformed."""


class EpisodeOverError(SimulationError):
    """``step`` was called after the episode terminated or was truncated."""


class GenerationError(SimulationError):
    """A solvable random map could not be generated within the attempt budget."""
