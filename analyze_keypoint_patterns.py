"""
Analyze which keypoints are detected in different frames
to understand the model's keypoint mapping
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt

def analyze_keypoint_patterns(stub_path):
    """
    Analyze which keypoints appear in which frames
    to understand the dataset's keypoint ordering
    """
    with open(stub_path, 'rb') as f:
        keypoints = pickle.load(f)
    
    # Track which keypoints have high confidence in each frame
    keypoint_visibility = np.zeros((len(keypoints), 18))
    
    for frame_idx, kpts_data in enumerate(keypoints):
        if kpts_data is None:
            continue
        
        if isinstance(kpts_data, dict):
            conf = kpts_data['conf']
        else:
            conf = np.ones(18)
        
        # Mark keypoints with conf > 0.5 as visible
        keypoint_visibility[frame_idx] = (conf > 0.5).astype(int)
    
    # Print statistics
    print("=" * 80)
    print("KEYPOINT VISIBILITY ANALYSIS")
    print("=" * 80)
    print(f"Total frames: {len(keypoints)}")
    print(f"\nKeypoint visibility across all frames:")
    print("-" * 80)
    
    for kpt_idx in range(18):
        visible_count = keypoint_visibility[:, kpt_idx].sum()
        visibility_pct = (visible_count / len(keypoints)) * 100
        print(f"Keypoint {kpt_idx:2d}: visible in {visible_count:3d}/{len(keypoints)} frames ({visibility_pct:5.1f}%)")
    
    # Find frames where specific keypoints are visible
    print("\n" + "=" * 80)
    print("EXAMPLE FRAMES FOR EACH KEYPOINT")
    print("=" * 80)
    
    for kpt_idx in range(18):
        visible_frames = np.where(keypoint_visibility[:, kpt_idx] == 1)[0]
        if len(visible_frames) > 0:
            example_frames = visible_frames[:5]  # First 5 frames where this keypoint is visible
            print(f"Keypoint {kpt_idx:2d}: First visible in frames {example_frames.tolist()}")
        else:
            print(f"Keypoint {kpt_idx:2d}: NEVER visible")
    
    # Analyze keypoint co-occurrence
    print("\n" + "=" * 80)
    print("COMMON KEYPOINT GROUPS (which keypoints appear together)")
    print("=" * 80)
    
    from collections import Counter
    keypoint_groups = Counter()
    
    for frame_idx in range(len(keypoints)):
        visible_kpts = tuple(np.where(keypoint_visibility[frame_idx] == 1)[0])
        if visible_kpts:
            keypoint_groups[visible_kpts] += 1
    
    print("\nMost common keypoint combinations:")
    for group, count in keypoint_groups.most_common(10):
        print(f"  Keypoints {group}: appears in {count} frames")
    
    # Visualize keypoint visibility over time
    plt.figure(figsize=(15, 8))
    plt.imshow(keypoint_visibility.T, aspect='auto', cmap='RdYlGn', interpolation='nearest')
    plt.colorbar(label='Visible (1) / Occluded (0)')
    plt.xlabel('Frame Number')
    plt.ylabel('Keypoint Index')
    plt.title('Keypoint Visibility Across Video')
    plt.yticks(range(18), [f'KP {i}' for i in range(18)])
    plt.tight_layout()
    plt.savefig('output_videos/keypoint_visibility_heatmap.png', dpi=150)
    print(f"\nVisualization saved to: output_videos/keypoint_visibility_heatmap.png")
    
    # Analyze spatial distribution
    print("\n" + "=" * 80)
    print("SPATIAL DISTRIBUTION OF KEYPOINTS")
    print("=" * 80)
    
    keypoint_positions = {i: [] for i in range(18)}
    
    for frame_idx, kpts_data in enumerate(keypoints):
        if kpts_data is None:
            continue
        
        if isinstance(kpts_data, dict):
            xy = kpts_data['xy']
            conf = kpts_data['conf']
        else:
            xy = kpts_data
            conf = np.ones(18)
        
        for kpt_idx in range(18):
            if conf[kpt_idx] > 0.5:
                keypoint_positions[kpt_idx].append(xy[kpt_idx])
    
    print("\nAverage position of each keypoint (when visible):")
    for kpt_idx in range(18):
        if keypoint_positions[kpt_idx]:
            positions = np.array(keypoint_positions[kpt_idx])
            avg_x = positions[:, 0].mean()
            avg_y = positions[:, 1].mean()
            std_x = positions[:, 0].std()
            std_y = positions[:, 1].std()
            print(f"Keypoint {kpt_idx:2d}: avg=({avg_x:6.1f}, {avg_y:6.1f})  std=({std_x:5.1f}, {std_y:5.1f})")
        else:
            print(f"Keypoint {kpt_idx:2d}: No data")


if __name__ == "__main__":
    analyze_keypoint_patterns("stubs/court_keypoints_stubs.pkl")