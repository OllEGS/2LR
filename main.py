"""ЛР № 2. Сравнение двух механизмов назначения в МАС курьерской доставки."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from functools import partial
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
from statistics import mean


# Двусторонняя дорожная сеть из ЛР № 1. Вес ребра задан в минутах.
ROADS = {
    ("W", "H"): 4, ("H", "D"): 5, ("W", "D"): 12,
    ("B", "W"): 6, ("B", "H"): 3, ("W", "J"): 6, ("J", "D"): 7,
}
MODES = ("central", "contract-net")


def shortest_path(start: str, goal: str) -> tuple[int, tuple[str, ...]]:
    """Алгоритм Дейкстры из ЛР № 1 для фиксированной дорожной сети."""
    frontier = [(0, (start,))]
    settled = set()
    while frontier:
        minutes, path = heappop(frontier)
        vertex = path[-1]
        if vertex in settled:
            continue
        if vertex == goal:
            return minutes, path
        settled.add(vertex)
        for (left, right), cost in ROADS.items():
            neighbor = {left: right, right: left}.get(vertex)
            if neighbor is not None and neighbor not in settled:
                heappush(frontier, (minutes + cost, path + (neighbor,)))
    raise ValueError(f"Нет маршрута из {start} в {goal}")


@dataclass(frozen=True)
class Request:
    released: int
    destination: str
    kilograms: int
    allowance: int


@dataclass(frozen=True)
class Scenario:
    fleet: tuple[tuple[str, int], ...]
    requests: tuple[Request, ...]


BASE_FLEET = (("W", 3), ("B", 5), ("H", 2))
BURST = (
    Request(0, "D", 2, 15), Request(0, "H", 4, 12),
    Request(0, "B", 3, 17), Request(0, "J", 1, 16),
    Request(0, "D", 5, 28), Request(0, "H", 2, 24),
    Request(0, "B", 1, 30), Request(0, "D", 3, 38),
)
SCENARIOS = {
    "single": Scenario(BASE_FLEET[:2], (Request(0, "D", 2, 20),)),
    "burst": Scenario(BASE_FLEET, BURST),
    "stream": Scenario(BASE_FLEET, tuple(
        Request(4 * index, request.destination, request.kilograms, request.allowance)
        for index, request in enumerate(BURST)
    )),
    "large-fleet": Scenario(BASE_FLEET + (("J", 4), ("D", 5), ("W", 2)), BURST),
}


@dataclass
class Order:
    id: str
    request: Request
    state: str = "NEW"
    holder: str = "W"
    courier: str | None = None
    version: int = 0
    attempted_with: tuple[tuple[str, str], ...] = ()
    round_started: int | None = None
    assigned_at: int | None = None
    delivered_at: int | None = None

    @property
    def deadline(self) -> int:
        return self.request.released + self.request.allowance

    @property
    def on_time(self) -> bool:
        return self.delivered_at is not None and self.delivered_at <= self.deadline


@dataclass
class Courier:
    name: str
    position: str
    capacity: int
    order_id: str | None = None

    def quote(self, order: Order) -> int | None:
        if self.order_id is not None or self.capacity < order.request.kilograms:
            return None
        to_warehouse, _ = shortest_path(self.position, "W")
        to_client, _ = shortest_path("W", order.request.destination)
        return to_warehouse + to_client

    def reply_to_cfp(self, model: Simulation, round_: ContractRound) -> None:
        minutes = self.quote(round_.order)
        verb = "REFUSE" if minutes is None else "PROPOSE"
        estimate = "превышена грузоподъёмность" if minutes is None else f"путь={minutes} мин"
        model.transmit(self.name, "DSP", verb, f"{round_.order.id}, {estimate}",
                       round_.collect, self, minutes)


@dataclass
class ContractRound:
    model: Simulation
    order: Order
    remaining: int
    bids: list[tuple[int, str, Courier]] = field(default_factory=list)

    def collect(self, courier: Courier, minutes: int | None) -> None:
        if minutes is not None:
            self.bids.append((minutes, courier.name, courier))
        self.remaining -= 1
        if self.remaining == 0:
            self.model.choose(self.order, self.bids)


class Simulation:
    def __init__(self, scenario: Scenario, mode: str, latency: int, trace: bool = False):
        self.mode = mode
        self.latency = latency
        self.trace = trace
        self.time = 0
        self.messages = 0
        self.coord_messages = 0
        self.orders = [Order(f"O{i}", request) for i, request in enumerate(scenario.requests, 1)]
        self.couriers = [Courier(f"K{i}", position, capacity)
                         for i, (position, capacity) in enumerate(scenario.fleet, 1)]
        self.queue: list[Order] = []
        self.allocating = False
        self.events: list[tuple[int, int, int, Callable[[], None]]] = []
        self.sequence = count()

    def schedule(self, delay: int, callback: Callable, *args, dispatch: bool = False) -> None:
        # В тот же момент поступления, доставки и ответы обрабатываются перед диспетчеризацией.
        heappush(self.events, (self.time + delay, int(dispatch), next(self.sequence),
                               partial(callback, *args)))

    def log(self, detail: str) -> None:
        if self.trace:
            print(f"[{self.time:03} мин] {detail}")

    def send(self, sender: str, recipient: str, verb: str, detail: str,
             *, coordination: bool = False) -> None:
        self.messages += 1
        self.coord_messages += int(coordination)
        self.log(f"{sender} → {recipient} | {verb} | {detail}")

    def transmit(self, sender: str, recipient: str, verb: str, detail: str,
                 callback: Callable, *args) -> None:
        self.send(sender, recipient, verb, detail, coordination=True)
        self.schedule(self.latency, callback, *args)

    def notify_dispatcher(self) -> None:
        self.schedule(0, self.dispatch, dispatch=True)

    def release(self, order: Order) -> None:
        client = f"C{order.id[1:]}"
        self.send(client, "DSP", "REQUEST",
                  f"{order.id}, адрес {order.request.destination}, {order.request.kilograms} кг, "
                  f"срок t={order.deadline}")
        self.send("DSP", "W", "CHECK_READY", order.id)
        self.send("W", "DSP", "READY", order.id)
        order.state = "QUEUED"
        self.queue.append(order)
        self.notify_dispatcher()

    def dispatch(self) -> None:
        if self.allocating or not self.queue:
            return
        idle = [courier for courier in self.couriers if courier.order_id is None]
        if not idle:
            return
        signature = tuple((courier.name, courier.position) for courier in idle)
        order = next((order for order in self.queue if order.attempted_with != signature), None)
        if order is None:
            return
        order.attempted_with = signature
        order.round_started = self.time
        self.allocating = True
        if self.mode == "central":
            quotes = [(minutes, courier.name, courier) for courier in idle
                      if (minutes := courier.quote(order)) is not None]
            self.choose(order, quotes)
            return
        round_ = ContractRound(self, order, len(idle))
        request = order.request
        detail = f"{order.id}, W → {request.destination}, {request.kilograms} кг, срок t={order.deadline}"
        for courier in idle:
            self.transmit("DSP", courier.name, "CFP", detail, courier.reply_to_cfp, self, round_)

    def choose(self, order: Order, bids: list[tuple[int, str, Courier]]) -> None:
        if not bids:
            self.log(f"DSP: {order.id} остаётся в очереди, подходящих заявок нет")
            self.allocating = False
            self.notify_dispatcher()
            return
        minutes, _, winner = min(bids)
        self.queue.remove(order)
        order.state = "OFFERED"
        order.version += 1
        order.courier = winner.name
        winner.order_id = order.id
        if self.mode == "contract-net":
            for _, _, courier in bids:
                if courier is not winner:
                    self.send("DSP", courier.name, "REJECT_PROPOSAL", order.id, coordination=True)
        verb = "ASSIGN" if self.mode == "central" else "ACCEPT_PROPOSAL"
        eta = self.time + 2 * self.latency + minutes
        self.transmit("DSP", winner.name, verb, f"{order.id}, v{order.version}, ETA={eta}",
                      self.accept, order, winner)

    def accept(self, order: Order, courier: Courier) -> None:
        self.transmit(courier.name, "DSP", "ACCEPT", f"{order.id}, v{order.version}",
                      self.confirm_assignment, order, courier)

    def confirm_assignment(self, order: Order, courier: Courier) -> None:
        order.assigned_at = self.time
        order.state = "ASSIGNED"
        self.allocating = False
        self.travel(courier, "W", self.pick_up, order, courier, order.version)
        self.notify_dispatcher()

    def travel(self, courier: Courier, goal: str, callback: Callable, *args) -> None:
        minutes, path = shortest_path(courier.position, goal)
        if minutes:
            self.log(f"{courier.name}: {' → '.join(path)} ({minutes} мин)")
        self.schedule(minutes, self.arrive, courier, goal, callback, args)

    @staticmethod
    def arrive(courier: Courier, goal: str, callback: Callable, args: tuple) -> None:
        courier.position = goal
        callback(*args)

    @staticmethod
    def holds_assignment(order: Order, courier: Courier, version: int) -> bool:
        return (order.courier == courier.name and courier.order_id == order.id
                and order.version == version)

    def pick_up(self, order: Order, courier: Courier, version: int) -> None:
        if (order.state != "ASSIGNED" or order.holder != "W" or courier.position != "W"
                or not self.holds_assignment(order, courier, version)):
            raise RuntimeError(f"Нельзя выдать груз {order.id} курьеру {courier.name}")
        self.send(courier.name, "W", "PICKUP", f"{order.id}, v{version}")
        order.holder = courier.name
        order.state = "IN_TRANSIT"
        self.send("W", "DSP", "PICKED_UP", f"{order.id}, v{version}")
        self.travel(courier, order.request.destination, self.deliver, order, courier, version)

    def deliver(self, order: Order, courier: Courier, version: int) -> None:
        if (order.state != "IN_TRANSIT" or order.holder != courier.name
                or courier.position != order.request.destination
                or not self.holds_assignment(order, courier, version)):
            raise RuntimeError(f"Нельзя подтвердить доставку {order.id}")
        self.send(courier.name, "DSP", "DELIVERED", f"{order.id}, v{version}")
        order.delivered_at = self.time
        order.state = "DELIVERED"
        order.holder = f"C{order.id[1:]}"
        courier.order_id = None
        self.send("DSP", order.holder, "INFORM", f"{order.id}, DELIVERED")
        self.notify_dispatcher()

    def run(self) -> None:
        for order in self.orders:
            self.schedule(order.request.released, self.release, order)
        while self.events:
            self.time, _, _, callback = heappop(self.events)
            callback()
        for order in self.queue:
            order.state = "UNASSIGNED"
            self.send("DSP", f"C{order.id[1:]}", "INFORM", f"{order.id}, UNASSIGNED")


def average(values: Iterable[int]) -> float | None:
    numbers = list(values)
    return mean(numbers) if numbers else None


@dataclass(frozen=True)
class Result:
    scenario: str
    mode: str
    latency: int
    orders: int
    delivered: int
    on_time: int
    on_time_pct: float
    makespan_min: int | None
    mean_delivery_min: float | None
    mean_assignment_min: float | None
    mean_protocol_min: float | None
    messages: int
    coordination_messages: int
    coordination_per_delivery: float | None

    @classmethod
    def from_model(cls, name: str, model: Simulation) -> Result:
        assigned = [o for o in model.orders if o.assigned_at is not None]
        delivered = [o for o in model.orders if o.delivered_at is not None]
        on_time = sum(o.on_time for o in delivered)
        last_delivery = max((o.delivered_at for o in delivered), default=None)
        first_release = min(o.request.released for o in model.orders)
        return cls(
            name, model.mode, model.latency, len(model.orders), len(delivered), on_time,
            100 * on_time / len(model.orders),
            last_delivery - first_release if last_delivery is not None else None,
            average(o.delivered_at - o.request.released for o in delivered),
            average(o.assigned_at - o.request.released for o in assigned),
            average(o.assigned_at - o.round_started for o in assigned),
            model.messages, model.coord_messages,
            model.coord_messages / len(delivered) if delivered else None,
        )


def show_summary(results: list[Result]) -> None:
    print("Сценарий       Режим          δ   Дост./вход  В срок  Tпосл  Tср   Ожид.  Прот.  Сообщ.  Коорд.")
    for r in results:
        numbers = (r.makespan_min, r.mean_delivery_min, r.mean_assignment_min, r.mean_protocol_min)
        times = "  ".join(f"{n:5.1f}" if n is not None else f"{'—':>5}" for n in numbers)
        volume = f"{r.delivered}/{r.orders}"
        print(f"{r.scenario:<15}{r.mode:<15}{r.latency:<4}{volume:<11}{r.on_time:>3}"
              f"    {times}{r.messages:>8}{r.coordination_messages:>8}")
    print("δ — задержка сообщения координации, Tпосл — до последней доставки, Tср — среднее "
          "время доставки, Ожид. — от поступления до назначения, Прот. — успешный раунд. "
          "Время в модельных минутах.")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def order_result(name: str, model: Simulation, order: Order) -> dict:
    return {
        "scenario": name, "mode": model.mode, "latency": model.latency,
        "order": order.id, "released": order.request.released, "destination": order.request.destination,
        "kilograms": order.request.kilograms, "deadline": order.deadline,
        "courier": order.courier, "assigned_at": order.assigned_at, "delivered_at": order.delivered_at,
        "state": order.state, "on_time": int(order.on_time),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--mode", choices=("compare", *MODES), default="compare")
    parser.add_argument("--latency", action="append", type=int, help="задержка, по умолчанию 1")
    parser.add_argument("--trace", action="store_true", help="показать ход симуляции")
    parser.add_argument("--csv", type=Path, help="записать сводные метрики")
    parser.add_argument("--orders-csv", type=Path, help="записать результаты по заказам")
    args = parser.parse_args()
    latencies = tuple(dict.fromkeys(args.latency if args.latency else (1,)))
    if any(latency < 0 for latency in latencies):
        parser.error("--latency должна быть неотрицательной")
    names = SCENARIOS if args.scenario == "all" else (args.scenario,)
    modes = MODES if args.mode == "compare" else (args.mode,)
    results = []
    order_rows = []
    for name in names:
        for latency in latencies:
            for mode in modes:
                if args.trace:
                    print(f"\n=== {name} | {mode} | δ={latency} мин ===")
                model = Simulation(SCENARIOS[name], mode, latency, trace=args.trace)
                model.run()
                results.append(Result.from_model(name, model))
                if args.orders_csv:
                    order_rows.extend(order_result(name, model, order) for order in model.orders)
    if args.trace:
        print()
    show_summary(results)
    if args.csv:
        write_csv(args.csv, [asdict(result) for result in results])
    if args.orders_csv:
        write_csv(args.orders_csv, order_rows)


if __name__ == "__main__":
    main()
