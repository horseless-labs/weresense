from copy import deepcopy
import sys
sys.path.append("../")
from utils import measure_distance

class TacticalViewConverter:
    def __init__(self, court_image_path):
        self.court_image_path = court_image_path
        self.width= 300
        self.height = 161

        self.actual_width_in_meters = 28
        self.actual_height_in_meters = 15

        # Define keypoints
        self.keypoints = [
            # left edge
            (0,0),
            (0,int((0.91/self.actual_height_in_meters)*self.height)),
            (0,int((5.18/self.actual_height_in_meters)*self.height)),
            (0,int((10/self.actual_height_in_meters)*self.height)),
            (0,int((14.1/self.actual_height_in_meters)*self.height)),
            (0,int(self.height)),

            # Middle line
            (int(self.width/2),self.height),
            (int(self.width/2),0),
            
            # Left Free throw line
            (int((5.79/self.actual_width_in_meters)*self.width),int((5.18/self.actual_height_in_meters)*self.height)),
            (int((5.79/self.actual_width_in_meters)*self.width),int((10/self.actual_height_in_meters)*self.height)),

            # right edge
            (self.width,int(self.height)),
            (self.width,int((14.1/self.actual_height_in_meters)*self.height)),
            (self.width,int((10/self.actual_height_in_meters)*self.height)),
            (self.width,int((5.18/self.actual_height_in_meters)*self.height)),
            (self.width,int((0.91/self.actual_height_in_meters)*self.height)),
            (self.width,0),

            # Right Free throw line
            (int(((self.actual_width_in_meters-5.79)/self.actual_width_in_meters)*self.width),int((5.18/self.actual_height_in_meters)*self.height)),
            (int(((self.actual_width_in_meters-5.79)/self.actual_width_in_meters)*self.width),int((10/self.actual_height_in_meters)*self.height)),
        ]
    
    def validate_keypoints(self, keypoints_list):
        keypoints_list = deepcopy(keypoints_list)
        for frame_idx, frame_keypoints_data in enumerate(keypoints_list):
            # Handle None frames
            if frame_keypoints_data is None:
                continue
            
            # Extract xy coordinates - handle both dict and object formats
            if isinstance(frame_keypoints_data, dict):
                # New format: dict with 'xy' and 'conf' keys
                frame_keypoints = frame_keypoints_data['xy'].tolist()
            else:
                # Old format: supervision.KeyPoints object with .xy attribute
                frame_keypoints = frame_keypoints_data.xy.tolist()[0]

            # Indices of all valid keypoints
            detected_indices = [i for i, kp in enumerate(frame_keypoints) if kp[0]>0 and kp[1]>0]

            if len(detected_indices) < 3:
                continue

            invalid_keypoints = []

            for i in detected_indices:
                # skip keypoints of (0,0)
                if frame_keypoints[i][0] == 0 and frame_keypoints[i][1] == 0:
                    continue

                other_indices = [idx for idx in detected_indices if idx != i and idx not in invalid_keypoints]

                if len(other_indices) < 2:
                    continue

                j, k = other_indices[0], other_indices[1]

                # Check distances between detected keypoints
                d_ij = measure_distance(frame_keypoints[i], frame_keypoints[j])
                d_ik = measure_distance(frame_keypoints[i], frame_keypoints[k])

                # Check distances between tactical representation keypoints
                t_ij = measure_distance(self.keypoints[i], self.keypoints[j])
                t_ik = measure_distance(self.keypoints[i], self.keypoints[k])

                if t_ij > 0 and t_ik > 0:
                    prop_detected = d_ij/d_ik if d_ik > 0 else float('inf')
                    prop_tactical = t_ij/t_ik if t_ik > 0 else float('inf')

                    error = (prop_detected - prop_tactical) / prop_tactical
                    error = abs(error)

                    if error > 0.8:
                        # Invalidate keypoint - handle both formats
                        if isinstance(keypoints_list[frame_idx], dict):
                            keypoints_list[frame_idx]['xy'][i] = [0.0, 0.0]
                            if 'conf' in keypoints_list[frame_idx]:
                                keypoints_list[frame_idx]['conf'][i] = 0.0
                        else:
                            keypoints_list[frame_idx].xy[0][i] *= 0
                            keypoints_list[frame_idx].xyn[0][i] *= 0
                        
                        invalid_keypoints.append(i)
                
        return keypoints_list