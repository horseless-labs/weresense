"""
Validate that stubs match the video they're supposed to be for
"""

import pickle
import cv2
import numpy as np

def validate_stub(stub_path, video_path):
    """
    Check if stub data makes sense for the given video
    """
    print("=" * 80)
    print(f"VALIDATING STUB: {stub_path}")
    print("=" * 80)
    
    # Load stub
    try:
        with open(stub_path, 'rb') as f:
            stub_data = pickle.load(f)
    except FileNotFoundError:
        print(f"❌ Stub file not found: {stub_path}")
        return
    
    # Load video
    cap = cv2.VideoCapture(video_path)
    video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    print(f"\nVideo info:")
    print(f"  Path: {video_path}")
    print(f"  Frames: {video_frames}")
    print(f"  Resolution: {w}x{h}")
    
    print(f"\nStub info:")
    print(f"  Type: {type(stub_data)}")
    print(f"  Length: {len(stub_data)}")
    
    # Check frame count match
    if len(stub_data) != video_frames:
        print(f"⚠️  WARNING: Stub length ({len(stub_data)}) != video frames ({video_frames})")
        print(f"   Stub may be from a different video!")
    
    # Analyze keypoint data
    valid_count = 0
    none_count = 0
    x_out_of_bounds = []
    y_out_of_bounds = []
    x_ranges = []
    y_ranges = []
    
    for i, kpts in enumerate(stub_data):
        if kpts is None:
            none_count += 1
            continue
        
        kpts = np.asarray(kpts)
        valid_count += 1
        
        # Check shape
        if kpts.shape != (18, 2):
            print(f"⚠️  Frame {i}: Unexpected shape {kpts.shape}")
            continue
        
        # Check bounds
        x_min, x_max = kpts[:, 0].min(), kpts[:, 0].max()
        y_min, y_max = kpts[:, 1].min(), kpts[:, 1].max()
        
        x_ranges.append((x_min, x_max))
        y_ranges.append((y_min, y_max))
        
        if x_min < 0 or x_max > w:
            x_out_of_bounds.append(i)
        if y_min < 0 or y_max > h:
            y_out_of_bounds.append(i)
    
    print(f"\nDetection summary:")
    print(f"  Valid detections: {valid_count}/{len(stub_data)}")
    print(f"  None detections: {none_count}/{len(stub_data)}")
    
    if x_out_of_bounds:
        print(f"\n⚠️  X coordinates out of bounds in {len(x_out_of_bounds)} frames")
        print(f"   First few: {x_out_of_bounds[:5]}")
    
    if y_out_of_bounds:
        print(f"⚠️  Y coordinates out of bounds in {len(y_out_of_bounds)} frames")
        print(f"   First few: {y_out_of_bounds[:5]}")
    
    if x_ranges:
        # Analyze coordinate distributions
        all_x_mins = [r[0] for r in x_ranges]
        all_x_maxs = [r[1] for r in x_ranges]
        all_y_mins = [r[0] for r in y_ranges]
        all_y_maxs = [r[1] for r in y_ranges]
        
        avg_x_spread = np.mean([x_max - x_min for x_min, x_max in x_ranges])
        avg_y_spread = np.mean([y_max - y_min for y_min, y_max in y_ranges])
        
        print(f"\nCoordinate statistics:")
        print(f"  X range across all frames: [{min(all_x_mins):.1f}, {max(all_x_maxs):.1f}]")
        print(f"  Y range across all frames: [{min(all_y_mins):.1f}, {max(all_y_maxs):.1f}]")
        print(f"  Average X spread per frame: {avg_x_spread:.1f} px ({avg_x_spread/w*100:.1f}% of width)")
        print(f"  Average Y spread per frame: {avg_y_spread:.1f} px ({avg_y_spread/h*100:.1f}% of height)")
        
        # Clustering detection
        if avg_x_spread < w * 0.2:
            print(f"\n❌ CLUSTERING DETECTED!")
            print(f"   Keypoints only span {avg_x_spread/w*100:.1f}% of frame width")
            print(f"   Expected: >40% for a basketball court")
        
        if avg_y_spread < h * 0.2:
            print(f"\n❌ CLUSTERING DETECTED!")
            print(f"   Keypoints only span {avg_y_spread/h*100:.1f}% of frame height")
            print(f"   Expected: >40% for a basketball court")
        
        # Check for suspicious patterns
        if max(all_x_maxs) < w * 0.5:
            print(f"\n⚠️  SUSPICIOUS: All keypoints are in left half of frame")
            print(f"   Max X coordinate: {max(all_x_maxs):.1f} (frame width: {w})")
        
        if min(all_x_mins) > w * 0.5:
            print(f"\n⚠️  SUSPICIOUS: All keypoints are in right half of frame")
            print(f"   Min X coordinate: {min(all_x_mins):.1f} (frame width: {w})")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    # Validate court keypoints stub
    validate_stub(
        stub_path="stubs/court_keypoints_stubs.pkl",
        video_path="input_videos/video_3.mp4"
    )