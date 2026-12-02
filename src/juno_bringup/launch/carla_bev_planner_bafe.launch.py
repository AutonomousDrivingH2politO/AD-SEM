"""
carla_bev_planner_bafe.launch.py - CARLA LiDAR + camera BEV obstacle planner, one command.

Start the CARLA scenario FIRST (carla_odometry needs the hero vehicle to exist):
  python3 simulation/carla/scripts/obstacle_scenario_bafe.py
Then:
  ros2 launch juno_bringup carla_bev_planner_bafe.launch.py \
      weights:=$HOME/Downloads/TwinLiteNetPlus_weights/large.pth

Nodes:
  roi_filter_bafe       /carla/ego/lidar/point_cloud -> /lidar/roi   (|y| <= lidar_y_half, original keeps 5 m)
  carla_odometry        odom -> ego TF (needed by the obstacle_detector deskew)
  obstacle_detector     /lidar/roi -> /lidar/objects (pin/unknown), /lidar/obstacles, /lidar/boxes
  seg_node_bafe         camera -> /camera/segmented_image   (use_camera:=false to skip)
  bev_obstacle_planner_bafe   mask + obstacles -> steering, /bev_planner/debug
  (the same map is also published as nav_msgs/OccupancyGrid on /bev_planner/grid, frame 'ego', for RViz)
No viewer is started. To watch: ros2 run rqt_image_view rqt_image_view /bev_planner/bev   (or /bev_planner/debug)

Arguments:
  weights          TwinLiteNet+ large.pth (required when use_camera:=true)
  camera_topic     CARLA RGB camera topic (default /carla/ego/rgb_front/image)
  use_camera       true/false: run seg_node_bafe; false = plan on LiDAR only (road unknown)
  deskew           true/false: obstacle_detector deskew (needs carla_odometry TF)
  obstacle_source  roi (/lidar/roi, height above the local road: works on slopes, default),
                   points (/lidar/obstacles) or boxes (/lidar/boxes)
  lidar_flip_y     true if obstacles appear mirrored left/right in the debug image
  lidar_y_half     LiDAR ROI half width [m] (default 10: 4-lane roads; the original roi_filter uses 5)
  lidar_hfov       LiDAR horizontal FOV [deg]: 120 for the EMX profiles (140 if the sensor runs in its
                   140 deg mode), 120 for the original 64-channel profile
  lidar_lower_fov  lowest LiDAR beam in the SENSOR frame [deg]: -12 for the EMX (user guide),
                   -20 for the original profile (the planner adds lidar_pitch and keeps remembered
                   obstacles in the blind zone this creates)
  lidar_x, lidar_z, lidar_pitch
                   LiDAR mount = "mount" block of the LiDAR profile (EMX Juno-like profiles: 2.5, 1.2, -7;
                   original 64-channel profile: 1.5, 1.8, 0)
  lidar_min_range  drop LiDAR points closer than this [m] (own body), EMX profiles: 1.5
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    arg = LaunchConfiguration
    args = [
        DeclareLaunchArgument("weights", default_value=""),
        DeclareLaunchArgument("camera_topic", default_value="/carla/ego/rgb_front/image"),
        DeclareLaunchArgument("use_camera", default_value="true"),
        DeclareLaunchArgument("deskew", default_value="true"),
        DeclareLaunchArgument("obstacle_source", default_value="roi"),
        DeclareLaunchArgument("lidar_flip_y", default_value="false"),
        DeclareLaunchArgument("lidar_y_half", default_value="10.0"),
        DeclareLaunchArgument("lidar_hfov", default_value="120.0"),
        DeclareLaunchArgument("lidar_lower_fov", default_value="-12.0"),
        # LiDAR mount, must match the "mount" block of the LiDAR profile used by the scenario
        DeclareLaunchArgument("lidar_x", default_value="2.5"),
        DeclareLaunchArgument("lidar_z", default_value="1.2"),
        DeclareLaunchArgument("lidar_pitch", default_value="-7.0"),
        DeclareLaunchArgument("lidar_min_range", default_value="1.5"),
    ]

    nodes = [
        Node(package="ad_juno", executable="roi_filter_bafe", name="roi_filter_bafe", output="screen",
             # z_min -4 m: keep the road and obstacles where the road drops ahead (original: -2 m)
             # sensor frame limits; a sensor tilted down sees far points higher up, hence z_max 5
             parameters=[{"y_half": ParameterValue(arg("lidar_y_half"), value_type=float), "z_min": -4.0,
                          "z_max": 5.0, "min_range": ParameterValue(arg("lidar_min_range"), value_type=float)}]),
        Node(package="lidar_perception", executable="carla_odometry", name="carla_odometry", output="screen"),
        Node(package="lidar_perception", executable="obstacle_detector", name="obstacle_detector", output="screen",
             parameters=[{"deskew_enabled": ParameterValue(arg("deskew"), value_type=bool)}]),
        Node(package="ad_juno", executable="seg_node_bafe", name="seg_node_bafe", output="screen",
             condition=IfCondition(arg("use_camera")),
             parameters=[{
                 "input_topic": arg("camera_topic"),
                 "weights": arg("weights"),
                 "process_every_n": 1,
                 # LiDAR handles obstacles here, so filling camera holes is safe
                 "fill_holes": True,
             }]),
        Node(package="ad_juno", executable="bev_obstacle_planner_bafe", name="bev_obstacle_planner_bafe",
             output="screen",
             parameters=[{
                 "obstacle_source": arg("obstacle_source"),
                 # wait for the camera mask before driving (only when the camera is used)
                 "require_mask": ParameterValue(arg("use_camera"), value_type=bool),
                 "lidar_flip_y": ParameterValue(arg("lidar_flip_y"), value_type=bool),
                 # must match obstacle_scenario_bafe.py (camera) and config/lidar_profiles.yaml (LiDAR)
                 "cam_x": 1.0, "cam_y": 0.0, "cam_z": 1.6, "cam_pitch_down_deg": 10.0, "cam_hfov_deg": 90.0,
                 "lidar_x": ParameterValue(arg("lidar_x"), value_type=float), "lidar_y": 0.0,
                 "lidar_z": ParameterValue(arg("lidar_z"), value_type=float),
                 "lidar_pitch_deg": ParameterValue(arg("lidar_pitch"), value_type=float),
                 "wheelbase": 2.9,           # CARLA Tesla Model 3
                 # wide roads (Town04 has 4 lanes): see up to 11 m sideways, shift up to 8 m
                 "bev_y_half": 11.0,
                 "max_lateral_shift": 8.0,
                 "lidar_view_half_width": ParameterValue(arg("lidar_y_half"), value_type=float),
                 "lidar_hfov_deg": ParameterValue(arg("lidar_hfov"), value_type=float),
                 "lidar_lower_fov_deg": ParameterValue(arg("lidar_lower_fov"), value_type=float),
                 "vehicle_half_width": 0.95,
                 "obstacle_timeout_s": 2.0,
                 "mask_ignore_bottom_px": 90,  # Tesla hood at the bottom of the CARLA camera image
             }]),
    ]
    return LaunchDescription(args + nodes)
