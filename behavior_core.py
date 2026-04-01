"""Core behavioral abstractions for Mesa agents.

This module introduces a small object-oriented layer that separates a Mesa
agent's discrete scheduler step into three cognitively meaningful phases:
perception, deliberation, and execution. The structure lets agents represent
continuous or interruptible internal processes while still committing state
changes through Mesa's deterministic step cycle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Optional, Protocol

from mesa import Agent


# MOCK: Targeting Issue #2538.
class MockDEVSimulatorBoundary:
    """Mock adapter for future continuous and interruptible runtime services.

    Mesa's current deterministic scheduler is intentionally preserved, while
    this boundary marks the integration point where a future experimental
    simulator could provide sub-step timing, interrupts, or external event
    delivery without leaking those concerns into agent domain classes.
    """

    def normalize_time_delta(self, time_delta: float) -> float:
        """Return a safe scheduler-compatible execution slice."""
        return max(0.0, time_delta)


class PerceptionStrategy(Protocol):
    """Protocol for pluggable perception behaviors."""

    def __call__(self, agent: Agent) -> None:
        """Update the agent's beliefs or internal state."""


class DeliberationStrategy(Protocol):
    """Protocol for pluggable deliberation behaviors."""

    def __call__(self, agent: Agent, manager: "BehaviorManager") -> None:
        """Translate current state into queued intentions."""


class IntentionTask(ABC):
    """Abstract durational task used by behavior managers.

    A task is modeled as an interruptible process with explicit progress and a
    finite duration. This boundary decouples long-running intentions from
    Mesa's single-tick execution model by allowing tasks to advance in
    fractional increments, pause safely, and resume across future scheduler
    steps.
    """

    name: str
    duration: float
    progress: float

    @abstractmethod
    def advance(self, time_delta: float) -> bool:
        """Advance the task and return ``True`` when it is complete."""

    @abstractmethod
    def interrupt(self) -> None:
        """Safely pause or abort the task."""


@dataclass
class ManagedTask(IntentionTask):
    """Reusable concrete task implementation for durational intentions."""

    name: str
    duration: float
    progress: float = 0.0
    paused: bool = False
    aborted: bool = False
    on_complete: Optional[Callable[[Agent], None]] = None
    on_interrupt: Optional[Callable[[Agent], None]] = None
    agent: Optional[Agent] = field(default=None, repr=False)

    def advance(self, time_delta: float) -> bool:
        """Advance progress unless the task is paused or aborted."""
        if self.aborted or self.paused:
            return False

        bounded_delta: float = max(0.0, time_delta)
        self.progress = min(self.duration, self.progress + bounded_delta)
        is_complete: bool = self.progress >= self.duration

        if is_complete and self.on_complete is not None and self.agent is not None:
            self.on_complete(self.agent)

        return is_complete

    def interrupt(self) -> None:
        """Pause the task and invoke the optional interrupt hook."""
        self.paused = True
        if self.on_interrupt is not None and self.agent is not None:
            self.on_interrupt(self.agent)

    def bind(self, agent: Agent) -> "ManagedTask":
        """Associate the task with the owning Mesa agent."""
        self.agent = agent
        return self


class BehaviorManager:
    """Component that mediates cognition and execution for a Mesa agent.

    The manager applies the component pattern rather than subclassing Mesa's
    scheduler assumptions directly. Cognitive models can continuously update
    beliefs and intentions inside ``perceive`` and ``deliberate``, while
    ``execute_next`` remains the deterministic boundary that consumes
    durational tasks in scheduler-compatible slices.
    """

    def __init__(
        self,
        agent: Agent,
        perception: Optional[PerceptionStrategy] = None,
        deliberation: Optional[DeliberationStrategy] = None,
    ) -> None:
        self._agent = agent
        self._perception = perception
        self._deliberation = deliberation
        self._simulator = MockDEVSimulatorBoundary()
        self._task_queue: Deque[IntentionTask] = deque()
        self._current_task: Optional[IntentionTask] = None

    @property
    def current_task(self) -> Optional[IntentionTask]:
        """Return the task currently executing, if any."""
        return self._current_task

    def has_pending_work(self) -> bool:
        """Return ``True`` when there is active or queued work."""
        return self._current_task is not None or bool(self._task_queue)

    def enqueue_task(self, task: IntentionTask) -> None:
        """Append a task to the end of the intention queue."""
        self._bind_task_if_needed(task)
        self._task_queue.append(task)

    def inject_task_front(self, task: IntentionTask) -> None:
        """Push a task to the front of the queue for urgent execution."""
        self._bind_task_if_needed(task)
        self._task_queue.appendleft(task)

    def clear_queue(self) -> None:
        """Remove all queued tasks without disturbing the current task."""
        self._task_queue.clear()

    def perceive(self) -> None:
        """Execute the perception phase for the attached agent."""
        if self._perception is not None:
            self._perception(self._agent)

    def deliberate(self) -> None:
        """Execute the deliberation phase for the attached agent."""
        if self._deliberation is not None:
            self._deliberation(self._agent, self)

    def execute_next(self, time_delta: float = 1.0) -> Optional[IntentionTask]:
        """Advance the active task or pull the next intention from the queue."""
        if self._current_task is None and self._task_queue:
            self._current_task = self._task_queue.popleft()

        if self._current_task is None:
            return None

        normalized_delta: float = self._simulator.normalize_time_delta(time_delta)
        completed: bool = self._current_task.advance(normalized_delta)
        finished_task: IntentionTask = self._current_task

        if completed:
            self._current_task = None

        return finished_task

    def interrupt_current_task(self) -> Optional[IntentionTask]:
        """Interrupt and release the current task."""
        if self._current_task is None:
            return None

        interrupted_task: IntentionTask = self._current_task
        interrupted_task.interrupt()
        self._current_task = None
        return interrupted_task

    def cycle(self, time_delta: float = 1.0) -> Optional[IntentionTask]:
        """Run the full perceive-deliberate-execute cycle."""
        self.perceive()
        self.deliberate()
        return self.execute_next(time_delta=time_delta)

    def _bind_task_if_needed(self, task: IntentionTask) -> None:
        if isinstance(task, ManagedTask):
            task.bind(self._agent)
