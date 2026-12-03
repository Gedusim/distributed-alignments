from __future__ import annotations

from typing import Callable, List, NamedTuple, Optional, Tuple

from .constants import LOG_COST, MODEL_COST, MOVE_LOG, MOVE_MODEL, MOVE_SYNC
from .models import DecisionPath, Entrypoint


class MoveCandidate(NamedTuple):
    move_type: int
    predecessor_entrypoint: Optional[Entrypoint]
    predecessor_log_index: int
    add_cost: int

class BatchingMoveCandidate(NamedTuple):
    move_type: int
    predecessor_entrypoint: Optional[Entrypoint]
    predecessor_log_index: int
    add_cost: int
    case_id: str

class CostCandidateList:
    def __init__(
        self,
        entrypoint: Entrypoint,
        log_index: int,
        activity: Optional[str],
        pruning: bool,
    ):
        self._pruning = pruning
        self._candidates: List[MoveCandidate] = []
        if activity is not None and activity == entrypoint.activity:
            self._candidates.append(
                MoveCandidate(MOVE_SYNC, entrypoint.previous_entrypoint, log_index - 1, 0)
            )
        self._candidates.append(
            MoveCandidate(MOVE_MODEL, entrypoint.previous_entrypoint, log_index, MODEL_COST)
        )
        if log_index >= 0:
            self._candidates.append(
                MoveCandidate(MOVE_LOG, entrypoint, log_index - 1, LOG_COST)
            )

    def best(
        self,
        request_cost: Callable[[Optional[Entrypoint], int], int],
    ) -> DecisionPath:
        first = self._candidates[0]
        predecessor_cost = request_cost(first.predecessor_entrypoint, first.predecessor_log_index)
        best_cost = predecessor_cost + first.add_cost
        best = DecisionPath(best_cost, first.move_type, first.predecessor_entrypoint, first.predecessor_log_index)

        for candidate in self._candidates[1:]:
            if self._pruning and candidate.add_cost >= best_cost:
                continue
            predecessor_cost = request_cost(candidate.predecessor_entrypoint, candidate.predecessor_log_index)
            total = predecessor_cost + candidate.add_cost
            if total < best_cost:
                best_cost = total
                best = DecisionPath(
                    total,
                    candidate.move_type,
                    candidate.predecessor_entrypoint,
                    candidate.predecessor_log_index
                )
                if self._pruning and best_cost == 0:
                    break

        return best

class BatchCostCandidateList(CostCandidateList):
    def __init__(
            self,
            entrypoint: Entrypoint,
            log_indexes: List[int],
            activities: Optional[str],
            pruning: bool,
            case_ids: List[str],
        ):
            self._pruning = pruning
            batch_size = len(log_indexes)
            self._candidates: List[List[BatchingMoveCandidate]] = []
            sync_candidate: List[BatchingMoveCandidate] = []
            model_candidate: List[BatchingMoveCandidate] = []
            log_candidate: List[BatchingMoveCandidate] = []
            
            for i in range(batch_size):
                log_index = log_indexes[i]
                case_id = case_ids[i]
                
                model_candidate.append(
                    BatchingMoveCandidate(MOVE_MODEL, entrypoint.previous_entrypoint, log_index, MODEL_COST, case_id)
                )

                if activities[i] is not None and activities[i] == entrypoint.activity:
                    sync_candidate.append(
                        BatchingMoveCandidate(MOVE_SYNC, entrypoint.previous_entrypoint, log_index - 1, 0, case_id)
                    )
                else:
                    sync_candidate.append(None)
                
                if log_index >= 0:
                    log_candidate.append(
                        BatchingMoveCandidate(MOVE_LOG, entrypoint, log_index - 1, LOG_COST, case_id)
                    )
                else:
                    log_candidate.append(None)

            self._candidates.append(model_candidate)
            self._candidates.append(sync_candidate)
            self._candidates.append(log_candidate)

    def bests(self, request_costs: Callable[[Optional[Entrypoint], List[int], List[str]], List[int]]):
        first: List[BatchingMoveCandidate] = self._candidates[0]
        batch_size = len(first)
        
        if batch_size <= 0:
            return []

        # Request costs from MOVE_MODEL candidates
        log_indexes = []
        case_ids = []
        for i in range(batch_size):
            log_indexes.append(first[i].predecessor_log_index)
            case_ids.append(first[i].case_id)
        # The whole batch has the same entrypoint and previous entrypoint, 
        # so we can just select one entrypoint for every move type
        predecessor_costs = request_costs(first[0].predecessor_entrypoint, log_indexes, case_ids)
        
        best_path = []
        best_cost = []
        for i in range(batch_size):
            best_cost.append(predecessor_costs[i] + first[i].add_cost)
            best_path.append(DecisionPath(best_cost[i], first[i].move_type, first[i].predecessor_entrypoint, first[i].predecessor_log_index))
        
        for candidate in self._candidates[1:]:
            # Get costs from the next move candidate
            log_indexes = []
            case_ids = []
            predecessor_entrypoint = None
            for i in range(batch_size):
                if candidate[i] is not None:
                    log_indexes.append(candidate[i].predecessor_log_index)
                    case_ids.append(candidate[i].case_id)
                    predecessor_entrypoint = candidate[i].predecessor_entrypoint
            
            if len(log_indexes) > 0:
                # Again the same predecessor_entrypoint for the whole batch
                predecessor_costs = request_costs(predecessor_entrypoint, log_indexes, case_ids)

            # reverse to operate pop() on start of the list
            predecessor_costs.reverse()
            # Update best costs
            for i in range(batch_size):
                if candidate[i] is None:
                    continue
                
                predecessor_cost = predecessor_costs.pop()
                total = predecessor_cost + candidate[i].add_cost
                if total < best_cost[i]:
                    best_cost[i] = total
                    best_path[i] = DecisionPath(
                        total,
                        candidate[i].move_type,
                        candidate[i].predecessor_entrypoint,
                        candidate[i].predecessor_log_index
                    )
        
        return best_path
