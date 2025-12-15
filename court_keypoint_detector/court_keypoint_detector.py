from ultralytics import YOLO
import sys
sys.path.append("../")
from utils import read_stub, save_stub


class CourtKeypointDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def get_court_keypoints(self, frames, read_from_stub=False, stub_path=None):
        """
        Get court keypoints from frames
        
        The model outputs 18 keypoints with FIXED meanings:
        - Each index (0-17) corresponds to a specific court landmark
        - Some may have low confidence (occluded/out of frame)
        - Indices are consistent across frames - keypoint 0 is always the same landmark
        """
        court_keypoints = read_stub(read_from_stub, stub_path)
        if court_keypoints is not None and len(court_keypoints) == len(frames):
            return court_keypoints

        batch_size = 20
        court_keypoints = []

        for i in range(0, len(frames), batch_size):
            results_batch = self.model.predict(frames[i:i+batch_size], conf=0.8, verbose=False)
            for res in results_batch:
                if res.keypoints is None or len(res.keypoints) == 0:
                    court_keypoints.append(None)
                    continue

                # Get pixel coords in ORIGINAL frame space
                kpts_xy = res.keypoints.xy[0].cpu().numpy()  # (18,2)
                
                # Get keypoint confidence scores
                # These tell us which keypoints are actually visible/reliable
                kpts_conf = res.keypoints.conf[0].cpu().numpy() if hasattr(res.keypoints, 'conf') and res.keypoints.conf is not None else None
                
                # Store both xy and confidence
                if kpts_conf is not None:
                    court_keypoints.append({
                        'xy': kpts_xy,
                        'conf': kpts_conf
                    })
                else:
                    # Fallback for older format
                    court_keypoints.append(kpts_xy)

        save_stub(stub_path, court_keypoints)
        return court_keypoints