from utils import read_video, save_video
from trackers import PlayerTracker, BallTracker
from drawers import (
    PlayerTracksDrawer,
    BallTracksDrawer,
    TeamBallControlDrawer,
    CourtKeypointDrawer,
    TacticalViewDrawer,
    SpeedAndDistanceDrawer
)

from team_assigner import TeamAssigner
from ball_acquisition import BallAcquisitionDetector
from court_keypoint_detector import CourtKeypointDetector
from tactical_view_converter import TacticalViewConverter
from speed_and_distance_calculator import SpeedAndDistanceCalculator

def main():
    # Read video
    video_frames = read_video("input_videos/video_1.mp4")

    # Initialize Tracker
    player_tracker = PlayerTracker("models/player_detector.pt")
    ball_tracker = BallTracker("models/ball_detector.pt")

    # Initialize court keypoint detector
    # court_keypoint_detector = CourtKeypointDetector("models/court_keypoint_detector.pt")
    court_keypoint_detector = CourtKeypointDetector("../weights/best.pt")

    # Run Trackers
    player_tracks = player_tracker.get_object_tracks(video_frames,
                                                     read_from_stub=True,
                                                     stub_path="stubs/player_track_stubs.pkl")
    
    ball_tracks = ball_tracker.get_object_tracks(video_frames,
                                                 read_from_stub=True,
                                                 stub_path="stubs/ball_track_stubs.pkl")
    
    court_keypoints = court_keypoint_detector.get_court_keypoints(
        video_frames,
        read_from_stub=True,  # False forces fresh detection
        stub_path="stubs/court_keypoints_stubs.pkl"
    )

    # Remvoe wrong ball detections
    ball_tracks = ball_tracker.remove_wrong_detections(ball_tracks)
    # Interpolate ball tracks
    ball_tracks = ball_tracker.interpolate_ball_positions(ball_tracks)

    # Assign player teams
    team_assigner = TeamAssigner()
    player_assignment = team_assigner.get_player_teams_across_frames(video_frames,
                                                                player_tracks,
                                                                read_from_stub=True,
                                                                stub_path="stubs/player_assignment_stub.pkl")
    # Ball acquisition
    ball_acquisition_detector = BallAcquisitionDetector()
    ball_acquisition = ball_acquisition_detector.detect_ball_possession(player_tracks, ball_tracks)

    # TODO: add code for passes and interceptions

    # Tactical view converter
    tactical_view_converter = TacticalViewConverter(court_image_path="images/basketball_court.png")
    # TODO: fix this validator; using it makes our base code perform worse.
    court_keypoints = tactical_view_converter.validate_keypoints(court_keypoints)
    tactical_player_positions = tactical_view_converter.transform_players_to_tactical_view(court_keypoints, player_tracks)

    # Speed and distance calculator
    speed_distance_calculator = SpeedAndDistanceCalculator(tactical_view_converter.width,
                                                           tactical_view_converter.height,
                                                           tactical_view_converter.actual_width_in_meters,
                                                           tactical_view_converter.actual_height_in_meters)
    player_distances_per_frame = speed_distance_calculator.calculate_distance(tactical_player_positions)
    player_speeds_per_frame = speed_distance_calculator.calculate_speed(player_distances_per_frame)

    #Draw output
    # Initialize Drawers
    player_tracks_drawer = PlayerTracksDrawer()
    ball_tracks_drawer = BallTracksDrawer()
    team_ball_control_drawer = TeamBallControlDrawer()
    tactical_view_drawer = TacticalViewDrawer()
    speed_and_distance_drawer = SpeedAndDistanceDrawer()
    
    # Draw only high-confidence keypoints with their original indices
    court_keypoint_drawer = CourtKeypointDrawer(confidence_threshold=0.5)

    # Draw Object tracks
    output_video_frames = player_tracks_drawer.draw(video_frames, player_tracks, player_assignment, ball_acquisition)
    output_video_frames = ball_tracks_drawer.draw(output_video_frames, ball_tracks)

    # Draw team ball control
    output_video_frames = team_ball_control_drawer.draw(output_video_frames, player_assignment, ball_acquisition)

    # Draw court keypoints
    output_video_frames = court_keypoint_drawer.draw(output_video_frames,
                                                     court_keypoints)
    
    # Tactical view
    output_video_frames = tactical_view_drawer.draw(output_video_frames,
                                                    tactical_view_converter.court_image_path,
                                                    tactical_view_converter.width,
                                                    tactical_view_converter.height,
                                                    tactical_view_converter.keypoints,
                                                    tactical_player_positions,
                                                    player_assignment,
                                                    ball_acquisition)
    
    # Speed and distance drawer
    output_video_frames = speed_and_distance_drawer.draw(output_video_frames,
                                                         player_tracks,
                                                         player_distances_per_frame,
                                                         player_speeds_per_frame)
    
    print("ORIG frame shape:", video_frames[0].shape[:2])
    print("OUT  frame shape:", output_video_frames[0].shape[:2])

    # Save video
    save_video(output_video_frames, "output_videos/output_video.avi")
    print("Video saved successfully!")

if __name__ == '__main__':
    main()