import os
from glob import glob

from setuptools import Extension, find_packages, setup

package_name = "ad_juno"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    ext_modules=[
        Extension("ad_juno._crop_voxel", ["ad_juno/_crop_voxel.cpp"], language="c++"),
    ],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*launch.[pxy][yma]*")),
        ),
    ],
    tests_require=["pytest"],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="canozaydin",
    maintainer_email="ozaydincan.app@gmail.com",
    description="Entry points for ROS2 system",
    license="MIT License",
    entry_points={
        "console_scripts": [
            "can_node_resurrections = ad_juno.can_node_resurrections:main",
            "path_planning_plus1 = ad_juno.path_planning_plus1:main",
            "stop_node = ad_juno.stop_node:main",
            "stop_node_wdepth = ad_juno.stop_node_wdepth:main",
            "stop_node_tester = ad_juno.stop_node_tester:main",
            "stop_node_wdepth_tester = ad_juno.stop_node_wdepth_tester:main",
            "path_planning = ad_juno.path_planning:main",
            "path_planning_plus3 = ad_juno.path_planning_plus3:main",
            "path_planning_plus2 = ad_juno.path_planning_plus2:main",
            "path_planning_plus4 = ad_juno.path_planning_plus4:main",
            "path_planning_plus5 = ad_juno.path_planning_plus5:main",
            "seg_node = ad_juno.seg_node:main",
            "seg_node_bafe = ad_juno.seg_node_bafe:main",
            "path_planning_bafe = ad_juno.path_planning_bafe:main",
            "bev_obstacle_planner_bafe = ad_juno.bev_obstacle_planner_bafe:main",
            "throttle_node = ad_juno.throttle_node:main",
            "throttle_node_v2 = ad_juno.throttle_node_v2:main",
            "zed_node = ad_juno.zed_node:main",
            "obstacle_avoidance = ad_juno.obstacle_avoidance:main",
            "lidar_cylinder_detector = ad_juno.lidar_cylinder_detector:main",
            "old_obstacle_avoidance = ad_juno.old_obstacle_avoidance:main",
            "steering_node = ad_juno.steering_node:main",
            "video_test = ad_juno.webcam_node:main",
            "seg_node_plus1 = ad_juno.seg_node_plus1:main",
            "seg_node_plus2 = ad_juno.seg_node_plus2:main",
            "path_planning_lane= ad_juno.path_planning_lane:main",
            "fake_odom_node = ad_juno.fake_odom_node:main",
            "waypoint_node = ad_juno.waypoints:main",
            "waypoint_el_node = ad_juno.waypoints_elaborate:main",
            "seg_node_bafe = ad_juno.seg_node_bafe:main",
            "path_planning_bafe = ad_juno.path_planning_bafe:main",
            "roi_filter_bafe = ad_juno.roi_filter_bafe:main",
        ],
    },
)
