"""Camera geometry: pixel to 3D ray, ray/plane intersections and two-ray triangulation."""
import cv2
import numpy as np


def pixel_to_ray(camera, u, v):
    """Return (origin, direction) in table frame for pixel (u, v); direction is unit length."""
    # undistortPoints removes lens distortion and K, leaving the ray's direction in camera coords (z = 1)
    pixel = np.array([[[u, v]]], dtype=np.float64)
    undistorted = cv2.undistortPoints(pixel, camera.K, camera.dist)
    x_n, y_n = undistorted[0, 0]

    dir_cam = np.array([x_n, y_n, 1.0], dtype=np.float64)

    R = np.asarray(camera.R, dtype=np.float64)
    t = np.asarray(camera.t, dtype=np.float64).reshape(3)

    # R, t map table -> camera, so R^T takes the direction back to the table frame
    direction = R.T @ dir_cam
    direction /= np.linalg.norm(direction)

    origin = -R.T @ t  # camera center in table coords

    return origin, direction


def intersect_horizontal_plane(ray_origin, ray_direction, height):
    """Return the 3D point where a ray crosses the horizontal plane z = height."""
    if abs(ray_direction[2]) < 1e-12:
        raise ValueError("Ray is parallel to the horizontal plane.")

    # origin_z + s * direction_z = height
    s = (height - ray_origin[2]) / ray_direction[2]
    return ray_origin + s * ray_direction


def intersect_vertical_plane(ray_origin, ray_direction, plane_point, plane_normal):
    """Return the 3D point where a ray crosses the plane through plane_point with plane_normal."""
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)

    denom = np.dot(ray_direction, plane_normal)
    if abs(denom) < 1e-12:
        raise ValueError("Ray is parallel to the plane.")

    # ((origin + s * direction) - plane_point) . plane_normal = 0
    s = np.dot(plane_point - ray_origin, plane_normal) / denom
    return ray_origin + s * ray_direction


def overhead_position(overhead_camera, u, v, ball_height):
    """Compute 3D ball position from an overhead pixel and a known table-frame height."""
    origin, direction = pixel_to_ray(overhead_camera, u, v)
    return intersect_horizontal_plane(origin, direction, ball_height)


def side_position(side_camera, u, v, sideways_position, sideways_axis):
    """Compute 3D ball position from a side pixel and a known sideways coordinate."""
    origin, direction = pixel_to_ray(side_camera, u, v)

    axis = np.asarray(sideways_axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)

    # plane where the sideways coord is known, normal to the sideways axis
    plane_point = sideways_position * axis
    return intersect_vertical_plane(origin, direction, plane_point, axis)


def triangulate(camera_a, pixel_a, camera_b, pixel_b):
    """Triangulate a 3D point from simultaneous pixels in two cameras.

    Returns (midpoint, ray_gap) for the shortest segment between the two rays.
    """
    o1, d1 = pixel_to_ray(camera_a, pixel_a[0], pixel_a[1])
    o2, d2 = pixel_to_ray(camera_b, pixel_b[0], pixel_b[1])

    # closest points on two skew lines, closed form (rays rarely cross exactly bc of noise)
    w0 = o1 - o2
    b = np.dot(d1, d2)
    d = np.dot(d1, w0)
    e = np.dot(d2, w0)

    # Since d1 and d2 are unit vectors, a = d1.d1 = 1 and c = d2.d2 = 1
    denom = 1.0 - b * b
    if abs(denom) < 1e-12:
        raise ValueError("Rays are parallel and cannot be triangulated.")

    s = (b * e - d) / denom
    t = (e - b * d) / denom

    closest_a = o1 + s * d1
    closest_b = o2 + t * d2

    midpoint = 0.5 * (closest_a + closest_b)
    ray_gap = float(np.linalg.norm(closest_a - closest_b))  # how much the cams disagree, handy for debugging

    return midpoint, ray_gap
