"""Finding the ball in a camera frame wrt pixel frame only
"""


TOP_HSV = (40, 80, 120, 68, 255, 255)
SIDE_HSV = (58, 70, 90, 82, 255, 255)


def color_mask(frame, hsv_range):
    """White where the pixel's color is inside hsv_range, black elsewhere (uint8 mask)."""
    # TODO: mask around hsv values
    return


def detect_ball(frame, hsv_range, min_area=40, max_area=20000, exclude=None):
    """Biggest roundish blob in the ball's color range: (u, v, radius_px), or None.

    exclude = optional mask of pixels to ignore (e.g. the robot in block_test).
    """
    #TODO: using the mask, find the center pixel (x, y) of the ball
    #TODO: use the ball position and movement to rescale what pixels we search over
    return 