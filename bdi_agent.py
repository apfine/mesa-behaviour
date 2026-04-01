"""Belief-Desire-Intention prototype agent for Mesa.

This module demonstrates how a BDI architecture can live inside Mesa's
deterministic step cycle without collapsing cognition into monolithic step
methods. Beliefs and desires remain explicit data structures, deliberation
translates them into a queue of durational intentions, and execution consumes
that queue incrementally so plans remain interruptible and scheduler-friendly.
"""

from __future__ import annotations

from typing import Callable, Optional, TypedDict

from mesa import Agent, Model

from behavior_core import BehaviorManager, IntentionTask, ManagedTask


class TraderBeliefs(TypedDict):
    """Typed belief state used by the trader's deliberation phase."""

    wood_price_low: bool
    market_open: bool
    at_market: bool


class TraderDesires(TypedDict):
    """Typed desire state used by the trader's deliberation phase."""

    maximize_profit: bool
    preserve_inventory: bool


class TravelTask(ManagedTask):
    """Task representing travel toward the market."""

    def __init__(
        self,
        on_complete: Optional[Callable[[Agent], None]] = None,
    ) -> None:
        super().__init__(name="Travel", duration=2.0, on_complete=on_complete)


class WaitTask(ManagedTask):
    """Task representing waiting for favorable conditions."""

    def __init__(self) -> None:
        super().__init__(name="Wait", duration=1.0)


class TradeTask(ManagedTask):
    """Task representing the market exchange itself."""

    def __init__(
        self,
        on_complete: Optional[Callable[[Agent], None]] = None,
    ) -> None:
        super().__init__(name="Trade", duration=1.0, on_complete=on_complete)


class MarketTrader(Agent):
    """BDI-driven trading agent built on a reusable behavior component.

    The agent retains explicit cognitive state in typed belief and desire
    dictionaries, making the deliberation logic inspectable and testable.
    Converting those dictionaries into a queued intention chain lets the model
    express multi-step reasoning without violating Mesa's deterministic,
    one-step-at-a-time scheduling contract.
    """

    def __init__(
        self,
        unique_id: int,
        model: Model,
        beliefs: Optional[TraderBeliefs] = None,
        desires: Optional[TraderDesires] = None,
    ) -> None:
        super().__init__(unique_id, model)
        self.beliefs: TraderBeliefs = beliefs or {
            "wood_price_low": True,
            "market_open": True,
            "at_market": False,
        }
        self.desires: TraderDesires = desires or {
            "maximize_profit": True,
            "preserve_inventory": False,
        }
        self.behavior = BehaviorManager(
            agent=self,
            perception=self._perceive_market,
            deliberation=self._deliberate_intentions,
        )

    def step(self) -> Optional[IntentionTask]:
        """Run one BDI cycle slice."""
        return self.behavior.cycle(time_delta=1.0)

    def _perceive_market(self, agent: Agent) -> None:
        del agent
        if self.beliefs["at_market"]:
            self.beliefs["market_open"] = True

    def _deliberate_intentions(
        self,
        agent: Agent,
        manager: BehaviorManager,
    ) -> None:
        del agent
        if manager.has_pending_work():
            return

        should_trade: bool = (
            self.desires["maximize_profit"]
            and self.beliefs["wood_price_low"]
            and self.beliefs["market_open"]
        )

        if should_trade:
            manager.enqueue_task(TravelTask(on_complete=self._arrive_at_market))
            manager.enqueue_task(WaitTask())
            manager.enqueue_task(TradeTask(on_complete=self._complete_trade))

    def _arrive_at_market(self, agent: Agent) -> None:
        del agent
        self.beliefs["at_market"] = True

    def _complete_trade(self, agent: Agent) -> None:
        del agent
        self.beliefs["wood_price_low"] = False
