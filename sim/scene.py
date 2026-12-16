"""Build the MuJoCo scene (table, ball, cameras at their calibrated poses, arm from its URDF)."""
import math
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import sim  # sets up import paths
import camera_setup_3d as setup3d
import table_calib as tc

# Hiwonder's arm description package. Default: next to this repo in the same ROS 2 workspace src/
# folder (ros2_ws/src/armpi_fpv_description); set ARMPI_URDF_DIR to use a copy somewhere else.
URDF_PACKAGE_DIR = os.environ.get('ARMPI_URDF_DIR',
                                  os.path.join(sim.REPO_DIR, '..', 'armpi_fpv_description'))

CAMERA_NAMES = ('top', 'side')

BALL_RADIUS = 0.020        # m, regulation 40 mm ball
BALL_MASS = 0.0027         # kg
BALL_RGB = (0.38, 0.85, 0.38)   # mint green; renders at OpenCV hue ~60, inside both TOP_HSV and SIDE_HSV
BALL_PARKED_POS = (-3.0, 0.0, BALL_RADIUS)   # behind the side camera: out of every view before the throw

# URDF base_link sits this high above the DH model origin: DH l1 (base to shoulder, 0.155)
# minus the URDF's base-to-shoulder offset (0.028505 + 0.0361)
ARM_BASE_ABOVE_MODEL_ORIGIN = 0.155 - (0.028505 + 0.0361)

# URDF "forward" is its -y axis; DH "forward" is model +x, so the URDF is yawed +90 deg
URDF_YAW_IN_MODEL_DEG = 90.0

# grasp point on link5 (URDF grasping_frame_joint), the point FiveDOF FK puts at the target
GRASP_POINT_ON_LINK5 = (0.0, 0.0, 0.1126)

# ArmPi Pro chassis footprint (model x, y) from the top-camera frames; the arm sits at its front end
CHASSIS_HALF_FOOTPRINT = (0.115, 0.095)
CHASSIS_CENTER_BEHIND_ARM = 0.075

PHYSICS_TIMESTEP = 0.0005   # s; short so the ball's bounces stay crisp

# small geometry helpers


def table_to_model_matrix():
    """Return the 4x4 pose of the robot (model) frame in the table frame."""
    theta = math.radians(tc.ROBOT_ROTATION_DEG)
    pose = np.eye(4)
    pose[:3, :3] = [[math.cos(theta), -math.sin(theta), 0], [math.sin(theta), math.cos(theta), 0], [0, 0, 1]]
    pose[:3, 3] = [tc.ROBOT_BASE_XY[0], tc.ROBOT_BASE_XY[1], -setup3d.TABLE_Z_IN_MODEL]
    return pose


def quat_from_axes(x_axis, y_axis, z_axis):
    """Return the quaternion of a rotation given by its three axes."""
    rotation = np.column_stack([x_axis, y_axis, z_axis]).astype(np.float64)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    return quat


def quat_about_z(angle_deg):
    """Return the quaternion of a rotation about z."""
    half = math.radians(angle_deg) / 2
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)])


def fmt(values):
    """Format numbers as a space-separated MuJoCo attribute string."""
    return ' '.join(f'{float(v):.6g}' for v in values)


def camera_position_and_axes(name):
    """Return a calibrated camera's position and rotation in the table frame."""
    camera = setup3d.load_camera(name)
    rotation = camera['R']
    return -rotation.T @ camera['t'].ravel(), rotation


# arm from the URDF

def arm_mjcf_from_urdf():
    """Convert the arm URDF to MuJoCo XML; return (assets, worldbody items)."""
    spec = mujoco.MjSpec.from_file(os.path.join(URDF_PACKAGE_DIR, 'urdf', 'armpi_fpv.urdf'))
    for mesh in spec.meshes:
        mesh.file = os.path.join(URDF_PACKAGE_DIR, 'meshes', os.path.basename(mesh.file))
    spec.compile()
    root = ET.fromstring(spec.to_xml())

    arm_joints = {'joint1', 'joint2', 'joint3', 'joint4', 'joint5'}
    for parent in root.iter():
        for child in list(parent):
            if child.tag == 'joint' and child.get('name') not in arm_joints and parent.tag == 'body':
                parent.remove(child)
            elif child.tag == 'joint' and child.get('name') in arm_joints:
                child.attrib.pop('range', None)        # kinematic; the IK's own limits apply
                child.attrib.pop('actuatorfrcrange', None)
            elif child.tag == 'geom':
                child.attrib.pop('rgba', None)
                child.set('material', 'arm')
                child.set('contype', '1')
                child.set('conaffinity', '2')

    link5 = next(body for body in root.iter('body') if body.get('name') == 'link5')
    ET.SubElement(link5, 'site', name='grasp_point', pos=fmt(GRASP_POINT_ON_LINK5), size='0.004', rgba='1 0 1 0')
    return list(root.find('asset')), list(root.find('worldbody'))


# MJCF pieces

def camera_elements():
    """Return MuJoCo camera elements matching each real camera's pose and intrinsics."""
    lines = []
    for name in CAMERA_NAMES:
        position, rotation = camera_position_and_axes(name)
        K, _, (width, height) = setup3d.load_intrinsics(name)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        # principalpixel = offset of the image center from the principal point, signs flipped;
        # OpenCV's pixel centers sit at integers, so its cx is MuJoCo's cx + 0.5
        offset = (-(cx + 0.5 - width / 2), -(cy + 0.5 - height / 2))
        lines.append(f'<camera name="{name}" pos="{fmt(position)}" xyaxes="{fmt(np.r_[rotation[0], -rotation[1]])}" '
                     f'resolution="{width} {height}" focalpixel="{fmt((fx, fy))}" '
                     f'principalpixel="{fmt(offset)}" sensorsize="{fmt((width * 1e-5, height * 1e-5))}"/>')
    return '\n'.join(lines)


def floating_camera_bodies():
    """Return box geoms showing where each camera sits."""
    sizes = {'top': (0.038, 0.078, 0.005), 'side': (0.062, 0.0145, 0.013)}   # phone; RealSense D455 (half sizes)
    lines = []
    for name in CAMERA_NAMES:
        position, rotation = camera_position_and_axes(name)
        right, down, forward = rotation
        body_half = sizes[name]
        quat = quat_from_axes(right, -down, -forward)   # local z points backward, out of the lens
        body_center = position - forward * (body_half[2] + 0.004)
        lines.append(f'<geom type="box" size="{fmt(body_half)}" pos="{fmt(body_center)}" '
                     f'quat="{fmt(quat)}" material="camera" contype="0" conaffinity="0"/>')
        lines.append(f'<geom type="cylinder" size="0.008 0.002" pos="{fmt(position - forward * 0.002)}" '
                     f'quat="{fmt(quat)}" material="lens" contype="0" conaffinity="0"/>')
    return '\n'.join(lines)


def robot_body(arm_worldbody_items):
    """Return the robot body XML: chassis stand-in plus the arm, placed at the robot base."""
    model_pose = table_to_model_matrix()
    floor_in_model = setup3d.TABLE_Z_IN_MODEL
    chassis_half_height = (ARM_BASE_ABOVE_MODEL_ORIGIN - floor_in_model) / 2
    arm_items = '\n'.join(ET.tostring(item, encoding='unicode') for item in arm_worldbody_items)
    return f'''
    <body name="robot" pos="{fmt(model_pose[:3, 3])}" quat="{fmt(quat_about_z(tc.ROBOT_ROTATION_DEG))}">
      <geom name="chassis" type="box" size="{fmt((*CHASSIS_HALF_FOOTPRINT, chassis_half_height))}"
            pos="{CHASSIS_CENTER_BEHIND_ARM} 0 {floor_in_model + chassis_half_height:.4f}"
            material="chassis" contype="1" conaffinity="2"/>
      <body name="arm_base" pos="0 0 {ARM_BASE_ABOVE_MODEL_ORIGIN:.5f}"
            quat="{fmt(quat_about_z(URDF_YAW_IN_MODEL_DEG))}">
        {arm_items}
      </body>
    </body>'''


def build_scene_xml():
    """Return the full scene XML."""
    arm_assets, arm_worldbody_items = arm_mjcf_from_urdf()
    arm_asset_xml = '\n'.join(ET.tostring(item, encoding='unicode') for item in arm_assets)
    camera_sizes = [setup3d.load_intrinsics(name)[2] for name in CAMERA_NAMES]
    offscreen_w = max([1920] + [size[0] for size in camera_sizes])
    offscreen_h = max([1080] + [size[1] for size in camera_sizes])

    return f'''
<mujoco model="pingpong_m2">
  <compiler angle="radian"/>
  <option timestep="{PHYSICS_TIMESTEP}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <statistic center="0.15 0.1 0.3" extent="1.5"/>
  <visual>
    <global offwidth="{offscreen_w}" offheight="{offscreen_h}" fovy="40"/>
    <quality offsamples="8"/>
    <headlight ambient="0.55 0.55 0.55" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
    <map znear="0.01" zfar="60"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="flat" rgb1="0.97 0.97 0.97" rgb2="0.97 0.97 0.97"
             width="16" height="16"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.93 0.93" rgb2="0.93 0.93 0.93"
             mark="edge" markrgb="0.86 0.86 0.86" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="4 4" texuniform="true" specular="0" shininess="0"/>
    <material name="arm" rgba="0.2 0.2 0.22 1" specular="0" shininess="0"/>
    <material name="chassis" rgba="0.3 0.3 0.32 1" specular="0" shininess="0"/>
    <material name="camera" rgba="0.25 0.25 0.27 1" specular="0" shininess="0"/>
    <material name="lens" rgba="0.08 0.08 0.1 1" specular="0" shininess="0"/>
    <material name="ball" rgba="{fmt(BALL_RGB)} 1" specular="0" shininess="0" emission="0.3"/>
    {arm_asset_xml}
  </asset>

  <worldbody>
    <light name="overhead" directional="true" pos="0 0 3" dir="0.2 0.3 -1" diffuse="0.35 0.35 0.35"
           specular="0 0 0" castshadow="false"/>
    <!-- the floor touches only the ball, through the tuned pair below -->
    <geom name="floor" type="plane" size="8 8 0.05" material="floor" contype="0" conaffinity="0"/>
    {camera_elements()}
    {floating_camera_bodies()}
    {robot_body(arm_worldbody_items)}

    <body name="ball" pos="{fmt(BALL_PARKED_POS)}">
      <freejoint name="ball"/>
      <!-- a hollow shell, like a real ball: on a skidding bounce friction spins it up and it ends
           rolling with 3/5 of its forward speed (a solid ball would keep 5/7) -->
      <geom name="ball" type="sphere" size="{BALL_RADIUS}" mass="{BALL_MASS}" material="ball" shellinertia="true"
            contype="2" conaffinity="1" condim="3" friction="0.4 0.005 0.0005"
            solref="-30000 -15" solimp="0.95 0.99 0.001"/>
    </body>

  </worldbody>

  <contact>
    <!-- ball on the lab floor, matched to bounces in the real 23:53 run: forward speed kept 0.57-0.66,
         vertical rebound 0.80-0.81. solref = (-stiffness, -damping) for the bounce; solreffriction
         has to be stiff too, or the 2.7 g ball skids through the bounce barely slowed (it kept 0.88).
         Friction 0.08 is fit to the real post-bounce forward speeds of throws #1, #3, #5 (rms error
         0.07 m/s). It's an effective value: it also soaks up spin from the hand, which isn't modeled -->
    <pair geom1="ball" geom2="floor" condim="3" friction="0.08 0.08 0.005 0.0005 0.0005"
          solref="-30000 -22" solimp="0.95 0.99 0.001" solreffriction="-100000 -100"/>
  </contact>
</mujoco>'''


def load_scene():
    """Build and compile the MuJoCo model."""
    return mujoco.MjModel.from_xml_string(build_scene_xml())
