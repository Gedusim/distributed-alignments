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
        events_and_log_indexes:list[Tuple[Event, int]] = self.event_buffer.wait_for_events(waiting)
        if len(events_and_log_indexes) <= 0:
            return

        self.process_events(events_and_log_indexes)
        #for event, log_index in events_and_log_indexes:
        #    alignment = super().process_event(event, log_index)
        #    self.processed_alignments[(event.case_id,log_index)] = alignment


    # TODO:
    def process_events(self, events_and_log_indexes: List[Tuple[Event, int]]):
        if not self.entrypoints:
            return self._align_unseen_entrypoint(self, events_and_log_indexes)

        best_alignment_results = self.get_best_alignment_results(events_and_log_indexes)

        for i in range(len(events_and_log_indexes)):
            event, log_index = events_and_log_indexes[i]
            best_alignment = best_alignment_results[i]
            self.processed_alignments[(event.case_id, log_index)] = best_alignment.participant.reconstruct_alignment(
                best_alignment_results[i].entrypoint, log_index, event.case_id)

    
    
    def get_best_alignment_results(self, events_and_log_indexes: List[Tuple[Event, int]]) -> List[AlignmentResult]:
        batch_size = len(events_and_log_indexes)
        min_costs = [AlignmentResult().max()] * batch_size
        # Extract event.case_id from the batch
        log_indexes = []
        case_ids = []
        for event, log_index in events_and_log_indexes:
            log_indexes.append(log_index)
            case_ids.append(event.case_id)
        
        for participant in self.network.participants.values():
            participant: Batching_Participant

            costs = participant.compute_minimal_alignment_cost(log_indexes, case_ids)
            for i in range(batch_size):
                costs[i] = costs[i].with_participant(participant)
            
            # Update min_costs
            for i in range(batch_size):
                if costs[i] < min_costs[i]:
                    min_costs[i] = costs[i]
        
        return min_costs
    
    
    # TODO: Check if correct (and for correct types)
    def compute_minimal_alignment_cost(self, log_indexes: List[int], case_ids: List[str]) -> List[AlignmentResult]:
        batch_size = len(log_indexes)
        if not self.entrypoints:
            return [AlignmentResult.max()] * batch_size

        best_costs = [sys.maxsize] * batch_size
        best_entrypoints = [None] * batch_size
        for entrypoint in self.entrypoints:
            # Calculate cost with recursion
            costs = self.calculate_costs(entrypoint, log_indexes, case_ids)

            # Update best_cost and best_entrypoint
            for i in range(batch_size):
                if costs[i] < best_costs[i]:
                    best_costs[i] = costs[i]
                    best_entrypoints[i] = entrypoint

        # Construct return package
        alignment_results = []
        for i in range(batch_size):
            alignment_results.append(AlignmentResult(best_costs[i], best_entrypoints[i]))

        return alignment_results
    
    # TODO
    def calculate_costs(self, entrypoint, log_indexes: List[int], case_ids: List[str]) -> List[int]:
        if len(log_indexes) != len(case_ids):
            raise IndexError(f"Batch with log indexes {log_indexes} does not match case ids {case_ids}")
        
        batch_size = len(log_indexes)
        self.calculate_cost_calls += 1
        costs = [sys.maxsize] * batch_size
        
        if entrypoint is None:
            for i in range(batch_size):
                log_index = log_indexes[i]
                case_id = case_ids[i]
                costs[i] = (LOG_COST * (log_index + 1))
            return costs

        # TODO: Figure out how to use the cache for cost calculation. 
        #       Maybe add blocker so double calculation is avoided?
        cache_miss = [None] * batch_size
        remaining_log_indexes = []
        remaining_case_ids = []
        for i in range(batch_size):
            log_index = log_indexes[i]
            case_id = case_ids[i]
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
                    remaining_log_indexes.append(log_index)
                    remaining_case_ids.append(case_id)

        
        # TODO: Calculate costs not in cache
        remaining_batch_size = len(remaining_log_indexes)
        activities = []
        for i in range(remaining_batch_size):
            log_index = remaining_log_indexes[i]
            case_id = remaining_case_ids[i]
            activities.append(self._get_activity_at(case_id, log_index))

        batch_candidates = BatchCostCandidateList(entrypoint, remaining_log_indexes, activities, self.pruning, remaining_case_ids)
        best_list = batch_candidates.bests(lambda ep, reduced_log_indexes, reduced_case_ids: self.request_predecessor_costs(ep, reduced_log_indexes, reduced_case_ids))

        # TODO: Add calculated costs into cache and retrieve cached alignments
        
        # Reverse best_list to perform pop() in reversed order
        best_list.reverse()
        
        for i in range(batch_size):
            log_index = log_indexes[i]
            case_id = case_ids[i]
            key = IndexedEntrypoint(entrypoint, log_index, case_id)

            # Add to cache and indicate waiters to continue
            if cache_miss[i]:
                best = best_list.pop() # Get calculated result
                with self.lock:
                    #_, waiter = self.alignment_cache[key]
                    waiter = Threading_Event() # TODO: remove this line
                    waiter: Threading_Event
                    waiter.set()
                    self.alignment_cache[key] = (best, waiter) 
                costs[i] = best.cost
            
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
                    best, _ = self.alignment_cache[key]
                    best: DecisionPath
                
                costs[i] = best.cost
        
        return costs


    def request_predecessor_costs(self, entrypoint: Entrypoint, log_indexes: List[int], case_ids: List[str]) -> List[int]:
        if len(log_indexes) != len(case_ids):
            raise IndexError(f"Batch with log indexes {log_indexes} does not match case ids {case_ids}")
        
        batch_size = len(log_indexes)
        costs = [sys.maxsize] * batch_size
        
        if entrypoint is None:
            for i in range(batch_size):
                costs[i] = LOG_COST * (log_indexes[i] + 1)
            return costs

        if self.predecessor_iterator.is_blocked(entrypoint.participant_id):
            for i in range(batch_size):
                costs[i] = LOG_COST * (log_indexes[i] + 1)
            return costs

        entrypoint_owner: Batching_Participant = self.network.get_participant(entrypoint.participant_id, self.id)
        costs = entrypoint_owner.calculate_costs(entrypoint, log_indexes, case_ids)
        return costs


    # TODO
    def _align_unseen_entrypoint(self, events_and_log_indexes: List[Tuple[Event, int]]):
        print("\n-------\nProblem\n-------\n")
        pass
    
    
    def get_proccessed_alignment(self, event:Event, log_index:int) -> Alignment:
        #print("Debug:\n ---------")
        #print(event.case_id)
        #print(self.processed_alignments)
        #print("---------")
        return self.processed_alignments[(event.case_id,log_index)]

    def reconstruct_alignment(self, entrypoint, log_index, case_id):
        """Same as in super class, except for cache access"""
        if entrypoint is None:
            return Alignment([(None, "?") for _ in range(log_index + 1)])
        
        key = IndexedEntrypoint(entrypoint, log_index, case_id)
        if key not in self.alignment_cache:
            self.calculate_costs(entrypoint, log_index, case_id)
        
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