from __future__ import annotations

from typing import Dict

from utility.event import Event
from .network import Network
from .models import Alignment
from .participant import Participant
from .batching_participant import Batching_Participant

class Executor:
    def __init__(self, network: Network, participant_mapping: Dict[str, str]):
        self.network = network
        self.participant_mapping = participant_mapping
        self.case_event_count: Dict[str, int] = {}
        self.case_event_count2: Dict[str, int] = {}

    def record_event(self, event: Event) -> Alignment:
        """
        Process the event at the corresponding participant to get the lowest cost alignment
        """
        count = self.case_event_count.get(event.case_id, 0) + 1
        self.case_event_count[event.case_id] = count
        log_index = count - 1
        participant_id = self.participant_mapping.get(event.activity)
        participant: Participant = self.network.get_participant(participant_id, None)
        if participant is None:
            new_id = f"_unknown_{event.activity}"
            participant = Participant(new_id, self.network, [], [], {}, max_depth=None, predecessor_threshold=1.0)
            self.network.register_participant(participant)
            self.participant_mapping[event.activity] = new_id
        return participant.process_event(event, log_index) # Returns lowest cost alignment


    def record_event_batching(self, event: Event):
        """
        Process the event at the corresponding participant to get the lowest cost alignment
        """
        count = self.case_event_count.get(event.case_id, 0) + 1
        self.case_event_count[event.case_id] = count
        log_index = count - 1
        participant_id = self.participant_mapping.get(event.activity)
        participant: Batching_Participant = self.network.get_participant(participant_id, None)
        if participant is None:
            new_id = f"_unknown_{event.activity}"
            participant = Batching_Participant(new_id, self.network, [], [], {}, max_depth=None, predecessor_threshold=1.0)
            self.network.register_participant(participant)
            self.participant_mapping[event.activity] = new_id
        participant.buffer_event(event, log_index) # Lowest cost alignment is saved at participant
    
    def get_saved_batching_alignment(self, event: Event) -> Alignment:
        count = self.case_event_count2.get(event.case_id, 0) + 1
        self.case_event_count2[event.case_id] = count
        log_index = count - 1
        participant_id = self.participant_mapping.get(event.activity)
        participant: Batching_Participant = self.network.get_participant(participant_id, None)
        participant.force_event_processing()
        return participant.get_proccessed_alignment(event, log_index)