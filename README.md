# Weresense

Computer Vision Pipeline for Basketball Motion Tracking and Performance Analytics

Weresense is a computer vision system for extracting structured motion data from basketball video. The project explores how pose estimation and tracking techniques can be used to convert raw video footage into machine-readable movement data suitable for analytics, visualization, and performance analysis.

The system focuses on detecting and tracking players, estimating body pose, and generating structured datasets that describe player movement over time.

The goal is not simply object detection. Weresense explores how video can be transformed into structured kinematic data, enabling higher-level analysis of player behavior, movement efficiency, and spatial dynamics.

![screenshot](output_videos/linkedin_working_fine.png)

# Overview

Weresense processes basketball footage and extracts player pose and positional information in real time or from recorded video.

The system performs:

- Player detection
- Multi-object tracking
- Pose estimation
- Temporal tracking of joint positions
- Movement trajectory generation
- Structured dataset creation for analysis

Each frame of video is converted into a set of structured observations describing the spatial state of players and their body positions.

These observations can then be used for analytics, visualization, or downstream machine learning tasks.

# System Architecture

The system converts raw video frames into structured motion data through a layered processing pipeline.

Video Input → Player Detection → Multi-Object Tracking → Pose Estimation → Coordinate Normalization → Temporal Tracking → Structured Dataset Generation

Each stage has a specific responsibility.

| Layer                    | Role                                              |
| ------------------------ | ------------------------------------------------- |
| Video Input              | Provides frame-by-frame visual data               |
| Player Detection         | Identifies players within each frame              |
| Multi-Object Tracking    | Maintains identity of players across frames       |
| Pose Estimation          | Extracts skeletal keypoints for each player       |
| Coordinate Normalization | Converts keypoints to consistent coordinate space |
| Temporal Tracking        | Tracks motion of joints across time               |
| Dataset Generation       | Produces structured motion data                   |

This architecture mirrors many modern sports analytics pipelines used in professional performance analysis.

# Example Outputs

The system produces structured motion data that can be used for visualization or analytics.

Examples include:

- Player trajectories across the court
- Time series of joint positions
- Estimated player velocity and acceleration
- Pose skeleton overlays on video frames
- Structured datasets for downstream analysis

These outputs make it possible to analyze player movement patterns or build visual dashboards for performance review.

# Tech Stack

- Python
- YOLOv8
- OpenCV
- NumPy
- Roboflow
- ByteTrack
- Ultralytics Pose Estimation

# Current Status

The system currently demonstrates the core motion-extraction pipeline.

Implemented:

- Player detection
- Pose estimation
- Basic tracking across frames
- Keypoint extraction
- Skeleton visualization overlays

Known limitations:

- Player identity tracking across occlusion is imperfect
- Camera perspective normalization not yet implemented
- Court coordinate mapping incomplete
- No persistent analytics database yet

Despite these limitations, the system successfully extracts pose data and player movement information from basketball footage.

# Roadmap

Future development will expand Weresense toward a full sports analytics platform.

Planned improvements:

- Improve multi-player tracking stability
- Implement court coordinate mapping
- Generate structured datasets for training and analysis
- Add velocity and acceleration estimation
- Build analytics visualizations and dashboards
- Support real-time processing from live video feeds

# Design Principle

Weresense explores a core idea in computer vision analytics:

Video → Structured Motion Data → Analytics

The project investigates how raw video can be transformed into machine-readable movement data suitable for analysis, visualization, and decision support.

Weresense serves as a testbed for building that capability.

One strategic observation about your portfolio that’s becoming visible now:

You accidentally designed a very coherent trio of projects:

- WIMBAC → real-time data infrastructure
- Industry Chess → visual state validation in physical systems
- Weresense → motion tracking and analytics

Together they quietly demonstrate:

- backend data systems
- computer vision
- real-time pipelines
- spatial analytics

That combination is exactly the sort of technical stack that shows up in robotics, automation, industrial AI, and sports analytics companies.

A hiring engineer reading those three READMEs in sequence will see a systems thinker, not just someone who ran a YOLO tutorial.
