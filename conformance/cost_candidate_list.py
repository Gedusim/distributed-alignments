from __future__ import annotations

from typing import Callable, List, NamedTuple, Optional, Tuple

from .constants import LOG_COST, MODEL_COST, MOVE_LOG, MOVE_MODEL, MOVE_SYNC
from .models import DecisionPath, Entrypoint


class MoveCandidate(NamedTuple):
    move_type: int
    predecessor_entrypoint: Optional[Entrypoint]
    predecessor_log_index: int
    add_cost: int


class CostCandidateList:
    def __init__(
        self,
        entrypoint: Entrypoint,
        log_index: int,
        activity: Optional[str],
        pruning: bool,
    ):
        self._pruning = pruning
        self._candidates_batch: List[MoveCandidate] = []
        if activity is not None and activity == entrypoint.activity:
            self._candidates_batch.append(
                MoveCandidate(MOVE_SYNC, entrypoint.previous_entrypoint, log_index - 1, 0)
            )
        self._candidates_batch.append(
            MoveCandidate(MOVE_MODEL, entrypoint.previous_entrypoint, log_index, MODEL_COST)
        )
        if log_index >= 0:
            self._candidates_batch.append(
                MoveCandidate(MOVE_LOG, entrypoint, log_index - 1, LOG_COST)
            )

    def best(
        self,
        request_cost: Callable[[Optional[Entrypoint], int], int],
    ) -> DecisionPath:
        first = self._candidates_batch[0]
        predecessor_cost = request_cost(first.predecessor_entrypoint, first.predecessor_log_index)
        best_cost = predecessor_cost + first.add_cost
        best = DecisionPath(best_cost, first.move_type, first.predecessor_entrypoint, first.predecessor_log_index)

        for candidate in self._candidates_batch[1:]:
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


class BatchingMoveCandidate(NamedTuple):
    move_type: int
    predecessor_entrypoint: Optional[Entrypoint]
    predecessor_log_index: int
    add_cost: int
    case_id: str


class BatchCostCandidateList(CostCandidateList):
    def __init__(
            self,
            entrypoint: Entrypoint,
            log_index_batch: List[int],
            activities: Optional[str],
            pruning: bool,
            case_id_batch: List[str],
        ):
            self._pruning = pruning
            batch_size = len(log_index_batch)
            self._candidates_batch: List[List[BatchingMoveCandidate]] = []
            sync_candidate_batch: List[BatchingMoveCandidate] = []
            model_candidate_batch: List[BatchingMoveCandidate] = []
            log_candidate_batch: List[BatchingMoveCandidate] = []

            for i in range(batch_size):
                log_index = log_index_batch[i]
                case_id = case_id_batch[i]
                
                # Add possible move candidates of the current batch
                model_candidate_batch.append(
                    BatchingMoveCandidate(MOVE_MODEL, entrypoint.previous_entrypoint, log_index, MODEL_COST, case_id)
                )

                if activities[i] is not None and activities[i] == entrypoint.activity:
                    sync_candidate_batch.append(
                        BatchingMoveCandidate(MOVE_SYNC, entrypoint.previous_entrypoint, log_index - 1, 0, case_id)
                    )
                else: # We use None so that the sync_candidate_batch index matches the batch index
                    sync_candidate_batch.append(None)
                
                if log_index >= 0:
                    log_candidate_batch.append(
                        BatchingMoveCandidate(MOVE_LOG, entrypoint, log_index - 1, LOG_COST, case_id)
                    )
                else: # We use None so that the log_candidate_batch index matches the batch index
                    log_candidate_batch.append(None)

            self._candidates_batch.append(model_candidate_batch)
            self._candidates_batch.append(sync_candidate_batch)
            self._candidates_batch.append(log_candidate_batch)

    def best_batch(self, request_costs_from_batch: Callable[[Optional[Entrypoint], List[int], List[str]], List[int]]):
        first: List[BatchingMoveCandidate] = self._candidates_batch[0]
        
        # First is MOVE_MODEL candidate batch which always has the same size as the original batch_size, 
        # even when None values removed
        batch_size = len(first)
        if batch_size <= 0:
            return []

        # Request costs from MOVE_MODEL candidates
        log_index_batch = []
        case_id_batch = []
        for i in range(batch_size):
            log_index_batch.append(first[i].predecessor_log_index)
            case_id_batch.append(first[i].case_id)
        # The whole batch has the same entrypoint and previous entrypoint, 
        # so we can just select one entrypoint for every move type
        predecessor_cost_batch = request_costs_from_batch(first[0].predecessor_entrypoint, log_index_batch, case_id_batch)
        
        best_path_batch = []
        best_cost_batch = []
        for i in range(batch_size):
            best_cost_batch.append(predecessor_cost_batch[i] + first[i].add_cost)
            best_path_batch.append(DecisionPath(best_cost_batch[i], first[i].move_type, first[i].predecessor_entrypoint, first[i].predecessor_log_index))
        
        for candidate_batch in self._candidates_batch[1:]:
            # Get costs from the next move candidate
            log_index_batch = []
            case_id_batch = []
            predecessor_entrypoint = None
            for i in range(batch_size):
                if candidate_batch[i] is not None:
                    log_index_batch.append(candidate_batch[i].predecessor_log_index)
                    case_id_batch.append(candidate_batch[i].case_id)
                    predecessor_entrypoint = candidate_batch[i].predecessor_entrypoint
            
            if len(log_index_batch) > 0: # Check if current candidate exist in the batch
                # Again the same predecessor_entrypoint for the whole batch
                predecessor_cost_batch = request_costs_from_batch(predecessor_entrypoint, log_index_batch, case_id_batch)

            # reverse to operate pop() on start of the list
            predecessor_cost_batch.reverse()
            # Update best costs
            for i in range(batch_size):
                if candidate_batch[i] is None:
                    continue
                
                predecessor_cost = predecessor_cost_batch.pop()
                total_cost = predecessor_cost + candidate_batch[i].add_cost
                if total_cost < best_cost_batch[i]:
                    best_cost_batch[i] = total_cost
                    best_path_batch[i] = DecisionPath(
                        total_cost,
                        candidate_batch[i].move_type,
                        candidate_batch[i].predecessor_entrypoint,
                        candidate_batch[i].predecessor_log_index
                    )
        
        return best_path_batch
