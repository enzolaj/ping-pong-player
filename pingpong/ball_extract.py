"""Finding the ball in a camera frame wrt pixel frame only
"""

import cv2
import numpy as np 
import math

# hsv thresholds
TOP_HSV = (6, 90, 120, 24, 255, 255)
SIDE_HSV = (6, 90, 120, 24, 255, 255)


def color_mask(frame, hsv_range):
    '''
    creates a binary mask for pixels falling within the HSV threshold range

    args:
        frame: input BGR image
        hsv_range (tuple): six-element HSV bounds
        
    outputs:
        np.ndarray: uint8 mask where matching pixels are white
    '''
    h_min, s_min, v_min, h_max, s_max, v_max = hsv_range
    # create arrays
    lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
    upper = np.array([h_max, s_max, v_max], dtype=np.uint8)
    # convert bgr to hsv
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    return mask

def scaled_half_box(du, dv, speed_multiplier =1.5, min_half=80, max_half=300):
    '''
   computes a clamped search-window half-size in pixels from frame to frame motion

    args:
        du (float): horizontal displacement in pixels between consecutive detections
        dv (float): vertical displacement in pixels between consecutive detections
        speed_multiplier (float): scale factor applied to euclidean displacement speed
        min_half (int): minimum allowed half-width/half-height in pixels
        max_half (int): maximum allowed half-width/half-height in pixels

    outputs:
        int: clamped half-size of the square search region in pixels
    '''
    # displacement between detections (euclidean)
    speed = math.hypot(du, dv)
    # make search box larger during faster movement by multiplying by gain
    size = speed_multiplier * speed
    return int(max(min_half, min(max_half, round(size)))) # has clamp

def center_search(frame, hsv_range, min_area = 40, max_area = 20000, exclude = None, prev_detection = None, velocity = (0.0, 0.0)):
    '''
    search a predicted region of interest around the prior detection, falling back to the full frame

    args:
        frame (np.ndarray): input bgr image frame from opencv
        hsv_range (tuple): six-element hsv bounds
        min_area (float): minimum contour area in square pixels to consider a candidate
        max_area (float): maximum contour area in square pixels to consider a candidate
        exclude (np.ndarray | none): not used!
        prev_detection (tuple): previous detection 
        velocity (tuple): estimated per-frame pixel displacement (du, dv)

    outputs:
        detection, search_box (tuple): position and search box
    
    '''
    
    h, w = frame.shape[:2]
    if prev_detection is not None:
        
        u_prev, v_prev, _= prev_detection # have to keep the third element (rad_px used to draw circle)
        du, dv = velocity

        # project one frame ahead
        pred_u = u_prev + du
        pred_v = v_prev + dv
        hb = scaled_half_box(du, dv)
        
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

def detect_ball(region_frame, hsv_range, min_area, max_area):
    '''
    find the largest contour within an area range inside a frame or crop and fit a circle

    args:
        region_frame: bgr image or cropped sub-region to search
        hsv_range (tuple): six-element hsv bounds
        min_area (float): minimum contour area in square pixels
        max_area (float): maximum contour area in square pixels

    outputs:
        tuple: pixel coordinates for the largest qualifying contour or none if no
            valid contour is found
    '''
    # mask inside the search region 
    mask = color_mask(region_frame, hsv_range)
 

    # extract contours of the white regions in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # if none, don't start eval
    if not contours:
        return None

    best_cont = None
    best_area = -1.0

    # pick the largest contour of the bounded
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area and area > best_area:
            best_area = area
            best_cont = cnt

    if best_cont is None:
        return None

    # fit a circle around the largest contour
    (cx, cy), radius = cv2.minEnclosingCircle(best_cont)
    return (float(cx), float(cy), float(radius))

def main():
    '''
    run live webcam ball tracking with predicted roi cropping and visualization windows

    args:
        none

    outputs:
        none: opens display windows until the esc key is pressed
    '''
    
   # open cam 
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

        #create mask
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
        # copy frame so overlays don't affect the source frame
        vis_frame = frame.copy()
        
        # draw the search box + print pixels in terminal (was useful during testing)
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

        # press esc to escape from window :P
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    
