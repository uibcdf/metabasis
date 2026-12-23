"""Metabasis diagnostic catalog."""

CODES = {
    "MTB-E001": {
        "title": "Invalid argument",
        "user_message": "Argument '{argument}' requires {requirement}.",
    },
    "MTB-E002": {
        "title": "Invalid h5mtb file",
        "user_message": "{location} — {reason}",
    },
    "MTB-W001": {
        "title": "Attribution unavailable",
        "user_message": "Could not record the transition network citation ({reason}).",
    },
}

SIGNALS = {
    "metabasis.network.transition_network.save": {
        "description": "Write a transition network snapshot.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.__init__": {
        "description": "Count microstate visits and directed transitions.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.add_visit": {
        "description": "Record independent visits to a microstate.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.add_transition": {
        "description": "Record transitions and their source visits.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.add_trajectories": {
        "description": "Add independent trajectories to a transition network.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.extend_trajectory": {
        "description": "Continue the last trajectory of a transition network.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.group_nodes": {
        "description": "Merge one or more groups of microstates in place or in a new network.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.remove_nodes": {
        "description": "Remove microstates, incident transitions and their source visits.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.set_label": {
        "description": "Assign a unique label to an existing node.",
        "level": "INFO",
    },
    "metabasis.network.transition_network.remove_label": {
        "description": "Remove a node label while preserving its counts.",
        "level": "INFO",
    },
}
