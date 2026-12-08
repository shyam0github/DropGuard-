"""Single source of truth for what the models are allowed to see."""

LABEL_COL = "label"
LABEL_NAME_COL = "label_name"
BINARY_LABEL_COL = "label_bin"
GROUP_COL = "group_key"

# Any column starting with this prefix is simulator ground truth. It exists for
# analysis and plots only. Never put one in FEATURE_COLUMNS.
LEAKAGE_PREFIX = "gt_"

FEATURE_COLUMNS = [
    # observed forwarding behaviour
    "obs_fwd_ratio",
    "obs_drop_ratio",
    "obs_rx",
    "obs_fwd",
    # control-plane behaviour (forged RREPs show up here)
    "rreq_seen",
    "rrep_sent",
    "rrep_per_rreq",
    # routing position and load
    "flows_relayed",
    "relay_intensity",
    "route_centrality",
    "load_per_neighbour",
    "hop_pos_mean",
    "path_len_mean",
    # local network conditions (the confounders)
    "neighbour_mean",
    "speed_mean",
    "link_changes",
    # temporal consistency: attacks persist, congestion comes and goes
    "fwd_ratio_roll_mean",
    "fwd_ratio_roll_std",
    "rx_roll_mean",
]

CONTEXT_COLUMNS = [
    "run_id",
    "scenario",
    "node_id",
    "window",
    "cfg_num_nodes",
    "cfg_max_speed",
    "cfg_link_error",
    "cfg_blackhole_frac",
    "is_congested",
]
