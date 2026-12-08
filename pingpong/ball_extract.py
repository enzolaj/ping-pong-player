"""Finding the ball in a camera frame wrt pixel frame only
"""

import cv2
import numpy as np 
import math

# hsv thresholds
TOP_HSV = (40, 40, 120, 90, 255, 255)
SIDE_HSV = (58, 70, 90, 82, 255, 255)


def color_mask(frame, hsv_range):
    '''
    white where the pixel's color is inside hsv_range, black elsewhere (uint8 mask)."""
    '''
    h_min, s_min, v_min, h_max, s_max, v_max = hsv_range
    # create arrays
    lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
    upper = np.array([h_max, s_max, v_max], dtype=np.uint8)
    # convert bgr to hsv
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    return mask

def scaled_half_box(radius_px, du, dv, radius_mult=2.5, speed_mult=1.5, min_half=80, max_half=300):
    '''
    compute half-width/half-height (hb) in pixels from ball radius and frame to frame speed
    '''
    # displacement between detections
    speed = math.hypot(du, dv)
    # make search box larger during faster movement
    size = radius_mult * max(radius_px, 1.0) + speed_mult * speed
    return int(max(min_half, min(max_half, round(size)))) # has clamp

def center_search(frame, hsv_range, min_area = 40, max_area = 20000, exclude = None, prev_detection = None, half_box = 120, velocity = (0.0, 0.0)):
    '''
    find the largest roundish blob in the ball's color range: (u, v, radius_px)
    check if ball is within box, if box fails, check the full frame
        exclude = optional mask of pixels to ignore (the robot).
    '''
    
    if exclude is None:
       exclude = np.zeros(frame.shape[:2], dtype=np.uint8)
    
    h, w = frame.shape[:2]
    if prev_detection is not None:
        
        u_prev, v_prev, prev_radius = prev_detection
        du, dv = velocity

        # project one frame ahead
        pred_u = u_prev + du
        pred_v = v_prev + dv
        hb = scaled_half_box(prev_radius, du, dv)
        
        # clamp to bounds
        x0 = max(0, int(pred_u - hb))
        y0 = max(0, int(pred_v - hb))
        x1 = min(w, int(pred_u+ hb))
        y1 = min(h, int(pred_v + hb))
        
        # crop when the box has a non-zero width and height
        if x1 > x0 and y1>y0:
            box = (x0, y0, x1, y1)
            crop = frame[y0:y1, x0:x1]
            crop_exclude = exclude[y0:y1, x0:x1]
            found = detect_ball(crop, crop_exclude, hsv_range, min_area, max_area)
            if found is not None:
                cx, cy, radius = found
                return (cx + x0, cy + y0, radius), box
    # go back to full frame if the previous detection was none       
    return detect_ball(frame, exclude, hsv_range, min_area, max_area), None

def detect_ball(region_frame, region_exclude, hsv_range, min_area, max_area):
    '''
    biggest roundish blob in the ball's color range: (u, v, radius_px), or None.
    need to edit
    '''
    # mask inside the search region 
    mask = color_mask(region_frame, hsv_range)
    #if region_exclude is not None:
    #    mask[region_exclude > 0] = 0

    # extract contours of the white regions in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_cnt = None
    best_area = -1.0

    # pick the largest contour of the bounded
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area and area > best_area:
            best_area = area
            best_cnt = cnt

    if best_cnt is None:
        return None

    # fit a circle around the largest contour
    (cx, cy), radius = cv2.minEnclosingCircle(best_cnt)
    return (float(cx), float(cy), float(radius))

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("could not open video...")
        return

    prev_detection= None
    velocity = (0.0, 0.0)
    
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            # reached end of video
            break

        mask = color_mask(frame, TOP_HSV)
        # search predicted region first
        detection, search_box = center_search(
            frame,
            TOP_HSV,
            min_area=40,
            max_area=20000,
            exclude=None,
            prev_detection=prev_detection,
            velocity=velocity,
        )
        # copy so overlays don't affect the source frame
        vis_frame = frame.copy()
        
        # draw the search box + print pixels (was useful during testing)
        if search_box is not None:
            x0, y0, x1, y1 = search_box
            print(f"box=({x0}, {y0}, {x1}, {y1}), width={x1 - x0} px, height={y1 - y0} px")
            cv2.rectangle(vis_frame, (x0, y0), (x1, y1), (255, 0, 0), 2)
        
        # update vel and detection
        # draw circle around the ball
        if detection is not None:
            if prev_detection is not None:
                velocity = (
                    detection[0] - prev_detection[0],
                    detection[1] - prev_detection[1],
                )
            prev_detection = detection

            u, v, radius_px = detection
            cv2.circle(
                vis_frame,
                (int(round(u)), int(round(v))),
                max(1, int(round(radius_px))),
                (0, 0, 255),
                3,
            )

        # needed to make the pop up window smaller :p
        small_frame = cv2.resize(vis_frame, (960, 540))
        small_mask = cv2.resize(mask, (960, 540))

        cv2.imshow("og video", small_frame)
        cv2.imshow("masked video", small_mask)

        # escape from window
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    
