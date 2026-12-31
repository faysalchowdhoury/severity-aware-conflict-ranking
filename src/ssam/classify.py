"""SSAM conflict-type rules (FHWA-HRT-08-051): link/lane first, then conflict angle."""

REAR_END = "rear-end"
LANE_CHANGE = "lane-change"
CROSSING = "crossing"
TYPES = (REAR_END, LANE_CHANGE, CROSSING)


def classify_by_angle(angle_deg: float, rear_max: float = 30.0, cross_min: float = 85.0) -> str:
    """Classify from the absolute heading difference between the two vehicles."""
    a = abs((float(angle_deg) + 180.0) % 360.0 - 180.0)
    if a < rear_max:
        return REAR_END
    if a > cross_min:
        return CROSSING
    return LANE_CHANGE


def classify(angle_deg: float, same_lane: bool = False, changed_lane: bool = False) -> str:
    """Lane information overrides the angle when it is informative.

    changed_lane: a vehicle moved between adjacent lanes of one approach.
    same_lane: both vehicles stayed in one common lane.
    """
    a = abs((float(angle_deg) + 180.0) % 360.0 - 180.0)
    if a <= 85.0:
        if changed_lane:
            return LANE_CHANGE
        if same_lane:
            return REAR_END
    return classify_by_angle(a)
