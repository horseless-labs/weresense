# Weresense

Weresense is a computer vision system for detecting and tracking people in basketball video and converting their positions over time into structured, machine-readable spatial data. Rather than focusing solely on object detection, the project centers on building a reliable pipeline for observing where people are within a scene and how they move through it across frames. The resulting positional data provides a foundation for analyzing spatial movement and, potentially, interactions between people and objects within the environment.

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
| Coordinate Normalization | Converts keypoints to consistent coordinate space |
| Dataset Generation       | Produces structured motion data                   |

This architecture mirrors many modern sports analytics pipelines used in professional performance analysis.

# Example Outputs

The system produces structured motion data that can be used for visualization or analytics.

Examples include:

- Player positions on the court
- Internal player identifications
- Estimated player velocity and acceleration
- Ball possession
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
- Basic tracking across frames
- Court keypoint extraction
- Spatial transition of player position on court

Known limitations:

- Player identity tracking across occlusion is imperfect
- Camera perspective normalization not yet implemented
- Court coordinate mapping incomplete
- No persistent analytics database yet

Despite these limitations, the system successfully extracts pose data and player movement information from basketball footage.

# Roadmap

Future development could expand Weresense toward a full sports analytics platform. Planned improvements:

- Improve multi-player tracking stability
- Implement court coordinate mapping
- Generate structured datasets for training and analysis
- Add velocity and acceleration estimation
- Build analytics visualizations and dashboards
- Support real-time processing from live video feeds

# Design Principle

Weresense explores a core idea in computer vision analytics:

Video → Structured Motion Data → Analytics

The project investigates how raw video can be transformed into machine-readable movement data suitable for analysis, visualization, and decision support. Weresense serves as a testbed for building that capability.