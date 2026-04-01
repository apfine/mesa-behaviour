"""Homeostatic behavioral agent prototype for Mesa.

The classes in this module show how continuous internal state can coexist with
Mesa's deterministic stepping. The agent keeps scalar drives such as hunger and
fear in continuous ranges, but converts threshold crossings into queued,
interruptible intentions through a mocked signal boundary. This preserves
clean separation between future reactive infrastructure and present-day Mesa
control flow.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, DefaultDict, List, Optional

from mesa import Agent, Model

from behavior_core import BehaviorManager, IntentionTask, ManagedTask


# MOCK: Targeting Issue #2547.
class SignalDispatcher:
    """Lightweight mock of Mesa's future observables and signals boundary."""

    def __init__(self) -> None:
        self._subscribers: DefaultDict[str, List[Callable[..., None]]] = (
            defaultdict(list)
        )

    def subscribe(self, signal_name: str, callback: Callable[..., None]) -> None:
        """Register a callback for a named signal."""
        self._subscribers[signal_name].append(callback)

    def dispatch(self, signal_name: str, *args: object, **kwargs: object) -> None:
        """Invoke subscribers to simulate asynchronous-style notification."""
        for callback in list(self._subscribers[signal_name]):
            callback(*args, **kwargs)


# MOCK: Targeting Issue #2529.
def clamp_continuous_state(
    value: float,
    minimum: float = 0.0,
    maximum: float = 100.0,
) -> float:
    """Mock boundary for future continuous-state primitives."""
    return max(minimum, min(maximum, value))


class EmergencyForageTask(ManagedTask):
    """Urgent task injected when the agent's hunger exceeds a safe threshold."""

    def __init__(
        self,
        on_complete: Optional[Callable[[Agent], None]] = None,
    ) -> None:
        super().__init__(
            name="Emergency Forage",
            duration=1.5,
            on_complete=on_complete,
        )


class PatrolTask(ManagedTask):
    """Baseline task representing ordinary exploratory movement."""

    def __init__(self) -> None:
        super().__init__(name="Patrol", duration=2.0)


class HomeostaticAgent(Agent):
    """Predator-prey agent with continuous drives and interruptible behavior.

    This structure resolves the tension between homeostatic theory and Mesa's
    discrete scheduler by isolating continuous state updates in ``perceive``
    while routing threshold-based reactions through a behavior manager. Signals
    act as a reactive bridge, allowing urgent needs to preempt the current
    intention without abandoning deterministic, step-bounded execution.
    """

    def __init__(
        self,
        unique_id: int,
        model: Model,
        dispatcher: SignalDispatcher,
        hunger: float = 25.0,
        fear: float = 10.0,
    ) -> None:
        super().__init__(unique_id, model)
        self.hunger = hunger
        self.fear = fear
        self.dispatcher = dispatcher
        self._emergency_forage_pending = False
        self.behavior = BehaviorManager(
            agent=self,
            perception=self._perceive_environment,
            deliberation=self._deliberate_actions,
        )
        self.dispatcher.subscribe("critical_hunger", self._on_critical_hunger)

    def step(self) -> Optional[IntentionTask]:
        """Advance homeostatic state and execute one behavioral slice."""
        return self.behavior.cycle(time_delta=1.0)

    def _perceive_environment(self, agent: Agent) -> None:
        del agent
        self.hunger = clamp_continuous_state(self.hunger + 12.5)
        self.fear = clamp_continuous_state(self.fear + 2.0)

        if self.hunger > 80.0:
            self.dispatcher.dispatch("critical_hunger", self)

    def _deliberate_actions(
        self,
        agent: Agent,
        manager: BehaviorManager,
    ) -> None:
        del agent
        if manager.has_pending_work():
            return

        manager.enqueue_task(PatrolTask())

    def _on_critical_hunger(self, source_agent: "HomeostaticAgent") -> None:
        if source_agent is not self:
            return
        if self._emergency_forage_pending:
            return

        self.behavior.interrupt_current_task()
        self._emergency_forage_pending = True
        self.behavior.inject_task_front(
            EmergencyForageTask(on_complete=self._complete_emergency_forage)
        )

    def _complete_emergency_forage(self, agent: Agent) -> None:
        del agent
        self.hunger = clamp_continuous_state(self.hunger - 45.0)
        self.fear = clamp_continuous_state(self.fear - 10.0)
        self._emergency_forage_pending = False
