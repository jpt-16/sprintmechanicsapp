"""Keypoint layout (Halpe-26, as produced by RTMPose 'body with feet' models).

Standard body-only models (17-point COCO, ~18-point OpenPose-style) have no heel or toe
points. Touchdown/toe-off detection and foot-based metrics need them, so the whole
pipeline assumes this 26-point layout.
"""

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
HEAD, NECK, PELVIS = 17, 18, 19
L_BIG_TOE, R_BIG_TOE = 20, 21
L_SMALL_TOE, R_SMALL_TOE = 22, 23
L_HEEL, R_HEEL = 24, 25

NUM_KEYPOINTS = 26

# Per-side index groups, so the rest of the code can loop over "L" and "R".
SIDES = {
    "L": dict(hip=L_HIP, knee=L_KNEE, ankle=L_ANKLE, heel=L_HEEL, toe=L_BIG_TOE,
              shoulder=L_SHOULDER, elbow=L_ELBOW, wrist=L_WRIST),
    "R": dict(hip=R_HIP, knee=R_KNEE, ankle=R_ANKLE, heel=R_HEEL, toe=R_BIG_TOE,
              shoulder=R_SHOULDER, elbow=R_ELBOW, wrist=R_WRIST),
}

# Skeleton lines for the overlay.
SKELETON = [
    (NECK, HEAD), (NECK, L_SHOULDER), (NECK, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (NECK, PELVIS), (PELVIS, L_HIP), (PELVIS, R_HIP),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (L_ANKLE, L_HEEL), (L_ANKLE, L_BIG_TOE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (R_ANKLE, R_HEEL), (R_ANKLE, R_BIG_TOE),
]
