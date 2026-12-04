import hashlib
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, TYPE_CHECKING
from threading import Event as Threading_Event
from threading import Lock, Thread

from .constants import LOG_COST, MODEL_COST

if TYPE_CHECKING:
    from .participant import Participant


@dataclass
class AlignmentResult:
    cost: int = sys.maxsize
    entrypoint: Optional['Entrypoint'] = None
    participant: Optional['Participant'] = None

    @staticmethod
    def max() -> 'AlignmentResult':
        return AlignmentResult()

    def is_valid(self) -> bool:
        return self.participant is not None and self.entrypoint is not None

    def __lt__(self, other: 'AlignmentResult') -> bool:
        return self.cost < other.cost

    def with_participant(self, participant: 'Participant') -> 'AlignmentResult':
        return AlignmentResult(self.cost, self.entrypoint, participant)


class Event:
    def __init__(self, activity: str, case_id: str, location: str, timestamp):
        self.activity = activity
        self.case_id = case_id
        self.location = location
        self.timestamp = timestamp

    def __str__(self) -> str:
        return self.activity


class Entrypoint:
    def __init__(self, previous_entrypoint: 'Entrypoint | None', activity: str, participant_id: str, frequency: int = 1, context_depth: int | None = None):
        self.previous_entrypoint = previous_entrypoint
        self.activity = activity
        self.participant_id = participant_id
        self.depth = (previous_entrypoint.depth + 1) if previous_entrypoint else 0
        self.hash = self.compute_hash(context_depth)
        self.frequency = frequency

    def compute_hash(self, context_depth: int | None = None) -> str:
        if context_depth is None:
            if self.previous_entrypoint is None:
                return hashlib.sha256(self.activity.encode()).hexdigest()
            return hashlib.sha256((self.previous_entrypoint.hash + self.activity).encode()).hexdigest()

        acts: List[str] = []
        cur = self
        while cur is not None and len(acts) < context_depth:
            acts.append(cur.activity)
            cur = cur.previous_entrypoint
        return hashlib.sha256("|".join(reversed(acts)).encode()).hexdigest()


class DecisionPath:
    def __init__(self, cost, move_type, predecessor_entrypoint, predecessor_log_index):
        self.cost = cost
        self.move_type = move_type
        self.predecessor_entrypoint = predecessor_entrypoint
        self.predecessor_log_index = predecessor_log_index
        self.alignment: Optional['Alignment'] = None

    def __lt__(self, other: 'DecisionPath') -> bool:
        return self.cost < other.cost


class Alignment:
    def __init__(self, moves: Optional[List[Tuple[Optional[str], Optional[str]]]] = None):
        self._moves: List[Tuple[Optional[str], Optional[str]]] = moves if moves is not None else []

    @property
    def moves(self) -> List[Tuple[Optional[str], Optional[str]]]:
        return self._moves

    @property
    def cost(self) -> int:
        cost = 0
        for model, log in self._moves:
            if model is None:
                cost += LOG_COST
            elif log is None:
                cost += MODEL_COST
        return cost

    def __str__(self) -> str:
        lines = []
        for m, l in self._moves:
            left = m if m is not None else ">>"
            right = l if l is not None else ">>"
            lines.append(f"({left:20s}, {right})")
        return f"Alignment(cost={self.cost}, len={len(self._moves)})\n" + "\n".join(lines)

    def add_sync_move(self, activity: str) -> 'Alignment':
        return Alignment(self._moves + [(activity, activity)])

    def add_log_move(self, activity: str) -> 'Alignment':
        return Alignment(self._moves + [(None, activity)])

    def add_model_move(self, activity: str) -> 'Alignment':
        return Alignment(self._moves + [(activity, None)])


class Event_Buffer():
    def __init__(self, size:int = 5, max_wait_time:float = 0.01):
        if size <= 0:
            raise ValueError("Buffer size must be at least 1")
        self.size = size
        self.buffer = []
        self.wait_time = max_wait_time

        # Prevent multiple access to critical sections
        self.lock = Lock()
        # Use Event from threading library to allow wait with timeout for specific states
        self.is_full = Threading_Event()
        self.has_space = Threading_Event()
        self.has_space.set()
        
        self.i = 0

    def buffer_event(self, event:Event, log_index: int) -> bool:
        """
        Buffer the event.

        Returns True if buffer was empty.

        Intended to be called by only one thread. 
        Otherwise, a condition object is needed for the self.has_space.wait() call.
        """
        if not self.has_space.wait(15):
            raise RuntimeError("Event processing has taken too long. Reached buffer timeout")
        
        with self.lock:
            if self.i >= self.size:
                raise RuntimeError(f"Tried to add event ({event}, {log_index}) to full buffer")
        
            self.buffer.append((event, log_index))
            self.i += 1

            if self.i >= self.size:
                self.has_space.clear()
                self.is_full.set()

            return self.i <= 1

    def wait_for_events(self, waiting:bool) -> list:
        """
        Wait until buffer full or timeout reached.

        Returns the current buffer state.

        Intended to be called by only one thread. 
        Otherwise, a condition object is needed for the self.is_full.wait() call.
        """
        if waiting:
            self.is_full.wait(self.wait_time)
        
        with self.lock:
            event_buffer = self.buffer
            self.buffer = []
            self.i = 0
            self.has_space.set()
            self.is_full.clear()
        
        return event_buffer