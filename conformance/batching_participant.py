from .participant import Participant

import sys
from typing import Dict, List, Tuple, Optional
from threading import Event as Threading_Event
from threading import Thread, main_thread

from .constants import LOG_COST, MOVE_LOG, MOVE_MODEL
from .models import Entrypoint, DecisionPath, Alignment, AlignmentResult, Event, Event_Buffer
from .network import Network
from .predecessor_iterator import PredecessorIterator
from .alignment_builder import AlignmentBuilder, IndexedEntrypoint
from .cost_candidate_list import CostCandidateList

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
        self.batch_processed = Threading_Event()
        self.force_processing = False
        self.thread = Thread(target=Batching_Participant.participant_thread_loop, args=[self], daemon=True)
        self.thread.start()
        self.processed_alignments = {}


    def buffer_event(self, event, log_index):
        
        # Needed, otherwise a different move could be registered due to delayed alignment calculation, 
        # resulting into wrong cost calculation
        self.local_events[(event.case_id, log_index)] = event.activity 
        
        # When the buffer has been empty, notify the participant thread that events are available (again)
        if self.event_buffer.buffer_event(event, log_index):
            self.start.set()
        
        return None

    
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
        if not self.batch_processed.wait(6): # TODO: For some reason, 5 or lower results into timeout in sepsis dataset. Analyze further
            raise RuntimeError(f"Event processing has taken too long. Reached timeout from participant {self.id}")

    def stop_participant(self):
        self.stop.set()
        self.start.set()
        if not self.batch_processed.wait(5):
            raise RuntimeError(f"Event processing has taken too long. Reached timeout from participant {self.id}")

    def restart_participant(self):
        self.thread = Thread(target=Batching_Participant.participant_thread_loop, args=[self])

    # TODO: Implement batched version of process_event()
    def process_events_from_buffer(self,waiting:bool = True):
        events_and_log_indexes:list[Tuple[Event, int]] = self.event_buffer.wait_for_events(waiting)
        if len(events_and_log_indexes) <= 0:
            return

        for event, log_index in events_and_log_indexes:
            alignment = super().process_event(event, log_index)
            self.processed_alignments[(event.case_id,log_index)] = alignment

    def get_proccessed_alignment(self, event:Event, log_index:int) -> Alignment:
        #print("Debug:\n ---------")
        #print(event.case_id)
        #print(self.processed_alignments)
        #print("---------")
        return self.processed_alignments[(event.case_id,log_index)]