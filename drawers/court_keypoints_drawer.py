import supervision as sv
import numpy as np
import cv2

class CourtKeypointDrawer:
    def __init__(self, confidence_threshold=0.5):
        """
        Args:
            confidence_threshold: Only draw keypoints with confidence above this value
                                 Default 0.5 filters out low-confidence/invisible keypoints
        """
        self.keypoint_color = "#ff2c2c"
        self.confidence_threshold = confidence_threshold
    
    def draw(self, frames, court_keypoints):
        """
        Draw keypoints, filtering by confidence and preserving original indices
        
        CRITICAL: The model outputs 18 keypoints with specific meanings:
        - Keypoint 0 = specific court landmark (e.g., top-left 3-point line corner)
        - Keypoint 1 = another specific landmark
        - etc.
        
        When camera pans, different keypoints become visible. We should:
        1. Keep the ORIGINAL indices (0-17) for each keypoint
        2. Only draw keypoints with high confidence
        3. NOT renumber them sequentially
        """
        output_frames = []
        
        for index, frame in enumerate(frames):
            annotate_frame = frame.copy()

            kpts_data = court_keypoints[index]
            if kpts_data is None:
                output_frames.append(annotate_frame)
                continue

            # Handle both old format (just xy) and new format (dict with xy and conf)
            if isinstance(kpts_data, dict):
                kpts_xy = kpts_data['xy']
                kpts_conf = kpts_data.get('conf')
            else:
                # Old format - no confidence filtering possible
                kpts_xy = kpts_data
                kpts_conf = None

            kpts_xy = np.asarray(kpts_xy, dtype=np.float32)
            
            if kpts_xy.shape[0] != 18:
                raise ValueError(f"Expected 18 keypoints, got {kpts_xy.shape[0]} at frame {index}")
            
            # Draw each keypoint individually with original index
            for kpt_idx in range(18):
                x, y = kpts_xy[kpt_idx]
                
                # Check confidence if available
                if kpts_conf is not None:
                    conf = kpts_conf[kpt_idx]
                    if conf < self.confidence_threshold:
                        continue  # Skip low-confidence keypoints
                else:
                    conf = 1.0  # No confidence data, assume visible
                
                # Color based on confidence
                if conf > 0.7:
                    color = (0, 255, 0)  # Green - high confidence
                elif conf > 0.5:
                    color = (0, 255, 255)  # Yellow - medium confidence
                else:
                    color = (0, 165, 255)  # Orange - low confidence (shouldn't appear)
                
                # Draw circle
                cv2.circle(annotate_frame, (int(x), int(y)), 8, color, -1)
                cv2.circle(annotate_frame, (int(x), int(y)), 8, (255, 255, 255), 2)
                
                # Draw label with ORIGINAL index (not renumbered)
                label = f"{kpt_idx}"
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                text_x = int(x - text_size[0] / 2)
                text_y = int(y - 10)
                
                # Black background for label
                cv2.rectangle(annotate_frame, 
                            (text_x - 2, text_y - text_size[1] - 2),
                            (text_x + text_size[0] + 2, text_y + 2),
                            (0, 0, 0), -1)
                
                # White text
                cv2.putText(annotate_frame, label, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            output_frames.append(annotate_frame)
        
        return output_frames