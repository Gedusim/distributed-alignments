from .participant import Participant

import sys
from typing import Dict, List, Tuple, Optional
from threading import Event as Threading_Event
from threading import Thread, RLock

from .constants import LOG_COST, MOVE_LOG, MOVE_MODEL
from .models import Entrypoint, DecisionPath, Alignment, AlignmentResult, Event, Event_Buffer
from .network import Network
from .predecessor_iterator import PredecessorIterator
from .alignment_builder import AlignmentBuilder, IndexedEntrypoint
from .cost_candidate_list import BatchCostCandidateList

class Batching_Participant(Participant):
    def __init__(
                self,
                participant_id: str,
                network: Network,
                entrypoints: List[Entrypoint],
                predecessor_ranking: List[Tuple[str, float]],
                predecessor_map: Dict[str, float],
                max_depth: Optional[int] = None,
                pruning: bool = True,
                predecessor_threshold: float = 1.0,
                buffer_size: int = 5,
                buffer_timeout: float = 0.01,
        ):
        
        super().__init__(participant_id, 
                       network, 
                       entrypoints, 
                       predecessor_ranking, 
                       predecessor_map, 
                       max_depth, 
                       pruning, 
                       predecessor_threshold)

        self.event_buffer = Event_Buffer(buffer_size, buffer_timeout)
        self.stop = Threading_Event()
        self.start = Threading_Event()
        self.lock = RLock()
        self.batch_processed = Threading_Event()
        self.force_processing = False
        self.thread = Thread(target=Batching_Participant.participant_thread_loop, args=[self], daemon=True)
        self.thread.start()
        self.processed_alignments = {}

        # TODO: Track batch sizes?


    def buffer_event(self, event:Event, log_index:int):
        
        # Needed, otherwise a different move could be registered due to delayed alignment calculation, 
        # resulting into wrong cost calculation
        self.local_events[(event.case_id, log_index)] = event.activity 
        
        # When the buffer has been empty, notify the participant thread that events are available (again)
        if self.event_buffer.buffer_event(event, log_index):
            self.start.set()

    
    def participant_thread_loop(self):
        """
        Used by the participants thread. When notified, starts processing the events from the buffer.

        Use self.stop_participant to stop the thread.
        """
        self.start.wait()
        
        while not self.stop.is_set():
            self.start.clear()
            
            if self.force_processing:
                self.force_processing = False
                self.process_events_from_buffer(waiting=False)
                self.batch_processed.set()
            else:
                self.process_events_from_buffer()

            self.start.wait()

        # Cleanup: Process last events from the buffer
        self.process_events_from_buffer(waiting=False)
        
        self.batch_processed.set()


    def force_event_processing(self):
        """
        Compute all remaining events from the buffer. Ignores buffer waiting.

        Returns when all remaining events from the buffer has been computed.
        """
        self.batch_processed.clear()
        self.force_processing = True
        self.start.set()
        if not self.batch_processed.wait(30): # TODO: For some reason, 5 or lower results into timeout in sepsis dataset. Analyze further. Maybe we spam the buffer with events so some kind of DDOS maybe?
            raise RuntimeError(f"Event processing has taken too long. Reached timeout from participant {self.id}")


    def stop_participant(self):
        self.stop.set()
        self.start.set()
        if not self.batch_processed.wait(5):
            raise RuntimeError(f"Event processing has taken too long. Reached timeout from participant {self.id}")


    # TODO: Restart Thread, reset event flags and clear history
    def restart_participant(self):
        self.thread = Thread(target=Batching_Participant.participant_thread_loop, args=[self])

    # TODO: Implement batched version of process_event()
    def process_events_from_buffer(self,waiting:bool = True):
        events_and_log_indexes_batch:list[Tuple[Event, int]] = self.event_buffer.wait_for_events(waiting)
        if len(events_and_log_indexes_batch) <= 0:
            return

        self.process_events_in_batch(events_and_log_indexes_batch)
        #for event, log_index in events_and_log_indexes_batch:
        #    alignment = super().process_event(event, log_index)
        #    self.processed_alignments[(event.case_id,log_index)] = alignment


    # TODO:
    def process_events_in_batch(self, event_and_log_index_batch: List[Tuple[Event, int]]):
        if not self.entrypoints:
            return self._align_unseen_entrypoint(self, event_and_log_index_batch)

        # Get best alignment results
        best_alignment_result_batch = self.get_best_alignment_results_from_batch(event_and_log_index_batch)

        # Reconstruct alignments
        for i in range(len(event_and_log_index_batch)):
            event, log_index = event_and_log_index_batch[i]
            best_alignment = best_alignment_result_batch[i]
            self.processed_alignments[(event.case_id, log_index)] = best_alignment.participant.reconstruct_alignment(
                best_alignment_result_batch[i].entrypoint, log_index, event.case_id)

    
    
    def get_best_alignment_results_from_batch(self, event_and_log_index_batch: List[Tuple[Event, int]]) -> List[AlignmentResult]:
        batch_size = len(event_and_log_index_batch)
        min_costs_from_batch = [AlignmentResult().max()] * batch_size
        # Unzip batch into log_indexes and events and extract event.case_id from the batch
        log_index_batch = []
        case_id_batch = []
        for event, log_index in event_and_log_index_batch:
            log_index_batch.append(log_index)
            case_id_batch.append(event.case_id)

        # Calculate minimal alignment costs for the batch
        for participant in self.network.participants.values():
            participant: Batching_Participant

            costs_from_batch = participant.compute_minimal_alignment_costs_from_batch(log_index_batch, case_id_batch)
            for i in range(batch_size):
                costs_from_batch[i] = costs_from_batch[i].with_participant(participant)
            
            # Update min_costs
            for i in range(batch_size):
                if costs_from_batch[i] < min_costs_from_batch[i]:
                    min_costs_from_batch[i] = costs_from_batch[i]
        
        return min_costs_from_batch
    
    
    # TODO: Check if correct (and for correct types)
    def compute_minimal_alignment_costs_from_batch(self, log_index_batch: List[int], case_id_batch: List[str]) -> List[AlignmentResult]:
        batch_size = len(log_index_batch)
        if not self.entrypoints:
            return [AlignmentResult.max()] * batch_size

        best_cost_batch = [sys.maxsize] * batch_size
        best_entrypoint_batch = [None] * batch_size
        for entrypoint in self.entrypoints:
            # Calculate cost with recursion
            costs_from_batch = self.calculate_cost_from_batch(entrypoint, log_index_batch, case_id_batch)

            # Update best_cost_batch and best_entrypoint_batch
            for i in range(batch_size):
                if costs_from_batch[i] < best_cost_batch[i]:
                    best_cost_batch[i] = costs_from_batch[i]
                    best_entrypoint_batch[i] = entrypoint

        # Construct return package
        alignment_result_batch = []
        for i in range(batch_size):
            alignment_result_batch.append(AlignmentResult(best_cost_batch[i], best_entrypoint_batch[i]))

        return alignment_result_batch
    
    # TODO
    def calculate_cost_from_batch(self, entrypoint, log_index_batch: List[int], case_id_batch: List[str]) -> List[int]:
        if len(log_index_batch) != len(case_id_batch):
            raise IndexError(f"Batch with log indexes {log_index_batch} does not match case ids {case_id_batch}")
        
        batch_size = len(log_index_batch)
        self.calculate_cost_calls += 1  # TODO: Use for evaluation and also add to super class
        cost_batch = [sys.maxsize] * batch_size
        
        if entrypoint is None:
            for i in range(batch_size):
                log_index = log_index_batch[i]
                case_id = case_id_batch[i]
                cost_batch[i] = (LOG_COST * (log_index + 1))
            return cost_batch

        # TODO: Figure out how to use the cache for cost calculation. 
        #       Maybe add blocker so double calculation is avoided?
        cache_miss = [None] * batch_size
        remaining_log_index_batch = []
        remaining_case_id_batch = []
        for i in range(batch_size):
            log_index = log_index_batch[i]
            case_id = case_id_batch[i]
            key = IndexedEntrypoint(entrypoint, log_index, case_id)

            # Identify cached alignments
            with self.lock:
                if key in self.alignment_cache:
                    # Cached:
                    # self.alignment_cache[key] = (decision_path, Threading_Event())
                    cache_miss[i] = False
                else:
                    cache_miss[i] = True
                    #self.alignment_cache[key] = (None, Threading_Event())
                    remaining_log_index_batch.append(log_index)
                    remaining_case_id_batch.append(case_id)

        
        # TODO: Calculate costs not in cache
        remaining_batch_size = len(remaining_log_index_batch)
        remaining_activity_batch = []
        for i in range(remaining_batch_size):
            log_index = remaining_log_index_batch[i]
            case_id = remaining_case_id_batch[i]
            remaining_activity_batch.append(self._get_activity_at(case_id, log_index))

        batch_cost_candidates = BatchCostCandidateList(entrypoint, remaining_log_index_batch, remaining_activity_batch, self.pruning, remaining_case_id_batch)
        best_candidates_from_batch = batch_cost_candidates.best_batch(
            lambda ep, reduced_log_indexes, reduced_case_ids: self.request_predecessor_cost_from_batch(ep, reduced_log_indexes, reduced_case_ids)
        )

        # TODO: Add calculated costs into cache and retrieve cached alignments
        
        # Reverse best_candidates_from_batch to perform pop() in reversed order
        best_candidates_from_batch.reverse()
        
        for i in range(batch_size):
            log_index = log_index_batch[i]
            case_id = case_id_batch[i]
            key = IndexedEntrypoint(entrypoint, log_index, case_id)

            # Add calculated cost to cache and indicate waiters to continue
            if cache_miss[i]:
                best_candidate = best_candidates_from_batch.pop() # Get calculated result
                with self.lock:
                    #_, waiter = self.alignment_cache[key]
                    waiter = Threading_Event() # TODO: remove this line
                    waiter: Threading_Event
                    waiter.set()
                    self.alignment_cache[key] = (best_candidate, waiter) 
                cost_batch[i] = best_candidate.cost
            
            # Wait for values in cache and extract them
            else:
                # Wait for decision_path to be available in cache
                with self.lock:
                    _, waiter = self.alignment_cache[key]
                    waiter: Threading_Event
                
                #if not waiter.wait(10):
                #    raise RuntimeError("Event processing has taken too long. Reached cache timeout")

                # Extract cost from cache
                with self.lock:
                    best_candidate, _ = self.alignment_cache[key]
                    best_candidate: DecisionPath
                
                cost_batch[i] = best_candidate.cost
        
        return cost_batch


    def request_predecessor_cost_from_batch(self, entrypoint: Entrypoint, log_index_batch: List[int], case_id_batch: List[str]) -> List[int]:
        if len(log_index_batch) != len(case_id_batch):
            raise IndexError(f"Batch with log indexes {log_index_batch} does not match the case ids {case_id_batch}")
        
        batch_size = len(log_index_batch)
        cost_batch = [sys.maxsize] * batch_size
        
        if entrypoint is None:
            for i in range(batch_size):
                cost_batch[i] = LOG_COST * (log_index_batch[i] + 1)
            return cost_batch

        if self.predecessor_iterator.is_blocked(entrypoint.participant_id):
            for i in range(batch_size):
                cost_batch[i] = LOG_COST * (log_index_batch[i] + 1)
            return cost_batch

        entrypoint_owner: Batching_Participant = self.network.get_participant(entrypoint.participant_id, self.id)
        cost_batch = entrypoint_owner.calculate_cost_from_batch(entrypoint, log_index_batch, case_id_batch)
        return cost_batch


    def _align_unseen_entrypoint(self, event_and_log_index_batch: List[Tuple[Event, int]]):
        batch_size = len(event_and_log_index_batch)
        best_alignment_batch = [None] * batch_size
        
        # Construct batch with log_index != 0
        remaining_alignment_batch = []
        remaining_log_index_batch = []
        remaining_case_id_batch = []
        for i in range(batch_size):
            event, log_index = event_and_log_index_batch[i]
            if log_index == 0:
                best_alignment_batch[i] = Alignment([(None, event.activity)])
            else:
                remaining_alignment_batch.append(AlignmentResult.max())
                remaining_log_index_batch.append(log_index - 1)
                remaining_case_id_batch.append(event.case_id)

        # Calculate best_alignments with log_index != 0
        for participant in self.network.participants.values():
            participant:Batching_Participant
            if participant is self:
                continue
            
            minimal_remaining_alignment_batch = participant.compute_minimal_alignment_costs_from_batch(remaining_log_index_batch, remaining_case_id_batch)
            minimal_remaining_alignment_batch.reverse()
            for i in range(batch_size):
                _, log_index = event_and_log_index_batch[i]
                if log_index != 0:
                    continue
                
                alignment = minimal_remaining_alignment_batch.pop()
                if alignment < best_alignment_batch[i]:
                    best_alignment_batch[i] = alignment

        # Reconstruct valid alignments
        alignment_batch = []
        for i in range(batch_size):
            event, log_index = event_and_log_index_batch[i]

            if best_alignment_batch[i].is_valid():
                alignment_batch.append(best_alignment_batch[i].participant.reconstruct_alignment(
                    best_alignment_batch[i].entrypoint, log_index - 1, event.case_id
                ))
            else:
                alignment.append(Alignment())
            alignment_batch[i].add_log_move(event.activity)
        
        return alignment_batch
    
    
    def get_proccessed_alignment(self, event:Event, log_index:int) -> Alignment:
        return self.processed_alignments[(event.case_id,log_index)]


    # TODO: Convert to batched version?
    def reconstruct_alignment(self, entrypoint, log_index, case_id):
        """Same as in super class, except for cache access"""
        if entrypoint is None:
            return Alignment([(None, "?") for _ in range(log_index + 1)])
        
        key = IndexedEntrypoint(entrypoint, log_index, case_id)
        if key not in self.alignment_cache:
            self.calculate_cost_from_batch(entrypoint, log_index, case_id)
        
        decision, _ = self.alignment_cache[key]
        if decision.alignment is not None:
            return decision.alignment
        
        predecessor_alignment = self.request_predecessor_alignment(
            decision.predecessor_entrypoint, decision.predecessor_log_index, case_id
        )
        
        if decision.move_type == MOVE_LOG:
            activity = self._get_activity_at(case_id, log_index)
            align = predecessor_alignment.add_log_move(activity if activity is not None else "?")
        elif decision.move_type == MOVE_MODEL:
            align = predecessor_alignment.add_model_move(entrypoint.activity)
        else:
            align = predecessor_alignment.add_sync_move(entrypoint.activity)
        
        decision.alignment = align
        return align