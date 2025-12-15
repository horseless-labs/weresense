"""
Diagnostic script to verify keypoint detection is working correctly
Run this BEFORE drawing to verify the model outputs
"""

from ultralytics import YOLO
import cv2
import numpy as np

def diagnose_keypoint_detection(model_path, video_path, num_frames=5):
    """
    Run inference on first few frames and print detailed diagnostics
    """
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    print("=" * 80)
    print("KEYPOINT DETECTION DIAGNOSTIC")
    print("=" * 80)
    
    for frame_idx in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w = frame.shape[:2]
        print(f"\n--- Frame {frame_idx} ---")
        print(f"Frame shape: (h={h}, w={w})")
        
        # Run inference
        results = model.predict(frame, conf=0.8, verbose=False)
        res = results[0]
        
        print(f"Number of detections: {len(res.boxes) if res.boxes else 0}")
        print(f"Keypoints present: {res.keypoints is not None}")
        
        if res.keypoints is not None and len(res.keypoints) > 0:
            # Get keypoints
            kpts_xy = res.keypoints.xy[0].cpu().numpy()
            
            print(f"Keypoints shape: {kpts_xy.shape}")
            print(f"X range: [{kpts_xy[:, 0].min():.1f}, {kpts_xy[:, 0].max():.1f}]")
            print(f"Y range: [{kpts_xy[:, 1].min():.1f}, {kpts_xy[:, 1].max():.1f}]")
            
            # Check if keypoints are within frame bounds
            x_out_of_bounds = np.sum((kpts_xy[:, 0] < 0) | (kpts_xy[:, 0] > w))
            y_out_of_bounds = np.sum((kpts_xy[:, 1] < 0) | (kpts_xy[:, 1] > h))
            print(f"X coords out of bounds: {x_out_of_bounds}/18")
            print(f"Y coords out of bounds: {y_out_of_bounds}/18")
            
            # Check for clustered keypoints (all within small region)
            x_spread = kpts_xy[:, 0].max() - kpts_xy[:, 0].min()
            y_spread = kpts_xy[:, 1].max() - kpts_xy[:, 1].min()
            print(f"X spread: {x_spread:.1f} px ({x_spread/w*100:.1f}% of frame width)")
            print(f"Y spread: {y_spread:.1f} px ({y_spread/h*100:.1f}% of frame height)")
            
            # Expected: basketball court should span significant portion of frame
            if x_spread < w * 0.3:
                print("⚠️  WARNING: X spread is very small - keypoints may be clustered!")
            if y_spread < h * 0.3:
                print("⚠️  WARNING: Y spread is very small - keypoints may be clustered!")
            
            # Print first 5 keypoints for manual verification
            print("\nFirst 5 keypoints (for manual verification):")
            for i in range(min(5, len(kpts_xy))):
                print(f"  Keypoint {i}: ({kpts_xy[i, 0]:.1f}, {kpts_xy[i, 1]:.1f})")
            
            # Also check if there's confidence info
            if hasattr(res.keypoints, 'conf') and res.keypoints.conf is not None:
                conf = res.keypoints.conf[0].cpu().numpy()
                print(f"\nConfidence range: [{conf.min():.3f}, {conf.max():.3f}]")
                low_conf = np.sum(conf < 0.5)
                print(f"Low confidence keypoints (<0.5): {low_conf}/18")
        else:
            print("❌ No keypoints detected!")
    
    cap.release()
    print("\n" + "=" * 80)


def visualize_raw_detections(model_path, video_path, output_path, num_frames=30):
    """
    Create a video showing ONLY keypoints (no other overlays)
    to verify they're correct before adding complexity
    """
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    print(f"\nCreating diagnostic video: {output_path}")
    print(f"Processing {num_frames} frames...")
    
    for frame_idx in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference
        results = model.predict(frame, conf=0.8, verbose=False)
        res = results[0]
        
        # Draw ONLY keypoints, nothing else
        vis_frame = frame.copy()
        
        if res.keypoints is not None and len(res.keypoints) > 0:
            kpts_xy = res.keypoints.xy[0].cpu().numpy()
            
            # Draw each keypoint
            for i, (x, y) in enumerate(kpts_xy):
                # Large, bright circles
                cv2.circle(vis_frame, (int(x), int(y)), 12, (0, 255, 0), -1)
                cv2.circle(vis_frame, (int(x), int(y)), 12, (255, 255, 255), 2)
                
                # Label with keypoint number
                label = str(i)
                cv2.putText(vis_frame, label, (int(x)+15, int(y)+5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add frame number
        cv2.putText(vis_frame, f"Frame {frame_idx}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        out.write(vis_frame)
    
    cap.release()
    out.release()
    print(f"✓ Diagnostic video saved: {output_path}")


if __name__ == "__main__":
    MODEL_PATH = "../weights/best.pt"
    VIDEO_PATH = "input_videos/video_3.mp4"
    
    # Run diagnostics
    diagnose_keypoint_detection(MODEL_PATH, VIDEO_PATH, num_frames=10)
    
    # Create simple visualization
    visualize_raw_detections(MODEL_PATH, VIDEO_PATH, 
                            "output_videos/diagnostic_keypoints_only.mp4",
                            num_frames=100)