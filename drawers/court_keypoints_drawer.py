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
        """Draw keypoints, filtering by confidence to avoid clustered/random positions"""
        vertex_annotator = sv.VertexAnnotator(
            color=sv.Color.from_hex(self.keypoint_color),
            radius=8
        )

        vertex_label_annotator = sv.VertexLabelAnnotator(
            color=sv.Color.from_hex(self.keypoint_color),
            text_color=sv.Color.WHITE,
            text_scale=0.5,
            text_thickness=1
        )
        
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
            
            # CRITICAL: Filter by confidence to remove low-confidence keypoints
            # Low confidence keypoints are often placed at random/edge positions
            if kpts_conf is not None:
                kpts_conf = np.asarray(kpts_conf, dtype=np.float32)
                
                # Create filter mask
                conf_mask = kpts_conf > self.confidence_threshold
                
                # Filter keypoints
                kpts_xy_filtered = kpts_xy[conf_mask]
                kpts_conf_filtered = kpts_conf[conf_mask]
                
                # Skip frame if no high-confidence keypoints
                if len(kpts_xy_filtered) == 0:
                    output_frames.append(annotate_frame)
                    continue
                
                # Reshape for Supervision: (N_keypoints, 2) -> (1, N_keypoints, 2)
                kpts_xy_batched = kpts_xy_filtered[np.newaxis, :, :]
                kpts_conf_batched = kpts_conf_filtered[np.newaxis, :]
                
                # Create KeyPoints with confidence
                sv_kpts = sv.KeyPoints(xy=kpts_xy_batched, confidence=kpts_conf_batched)
            else:
                # No confidence data - use all keypoints (old behavior)
                if kpts_xy.shape == (18, 2):
                    kpts_xy = kpts_xy[None, :, :]
                elif kpts_xy.shape != (1, 18, 2):
                    raise ValueError(f"Unexpected keypoint shape at frame {index}: {kpts_xy.shape}")
                
                sv_kpts = sv.KeyPoints(xy=kpts_xy)

            # Draw annotations
            annotate_frame = vertex_annotator.annotate(scene=annotate_frame, key_points=sv_kpts)
            annotate_frame = vertex_label_annotator.annotate(scene=annotate_frame, key_points=sv_kpts)

            output_frames.append(annotate_frame)
        
        return output_frames