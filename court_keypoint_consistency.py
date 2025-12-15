"""
Maintains temporal consistency of court keypoints across frames
Prevents flipping between symmetrical sides of the basketball court
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


class CourtKeypointConsistencyTracker:
    """
    Tracks keypoints across frames to maintain consistent identity
    despite court symmetry
    """
    
    def __init__(self, distance_threshold=100.0, confidence_threshold=0.5):
        """
        Args:
            distance_threshold: Maximum pixel distance to consider same keypoint
            confidence_threshold: Minimum confidence to use for tracking
        """
        self.distance_threshold = distance_threshold
        self.confidence_threshold = confidence_threshold
        self.previous_keypoints = None
        self.previous_mapping = None
        
    def compute_cost_matrix(self, prev_kpts, curr_kpts):
        """
        Compute distance-based cost matrix between previous and current keypoints
        
        Args:
            prev_kpts: (N, 2) array of previous keypoint positions
            curr_kpts: (N, 2) array of current keypoint positions
            
        Returns:
            (N, N) cost matrix where cost[i,j] is distance from prev[i] to curr[j]
        """
        # Compute pairwise Euclidean distances
        diff = prev_kpts[:, np.newaxis, :] - curr_kpts[np.newaxis, :, :]  # (N, N, 2)
        distances = np.linalg.norm(diff, axis=2)  # (N, N)
        
        return distances
    
    def match_keypoints(self, prev_kpts, curr_kpts):
        """
        Use Hungarian algorithm to find optimal keypoint matching
        
        Args:
            prev_kpts: (N, 2) array of previous keypoint positions
            curr_kpts: (N, 2) array of current keypoint positions
            
        Returns:
            mapping: list where mapping[i] = j means prev[i] matches curr[j]
                    or None if no good match found
        """
        cost_matrix = self.compute_cost_matrix(prev_kpts, curr_kpts)
        
        # Use Hungarian algorithm to find optimal assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Build mapping, rejecting matches that are too far apart
        mapping = [None] * len(prev_kpts)
        for prev_idx, curr_idx in zip(row_ind, col_ind):
            if cost_matrix[prev_idx, curr_idx] < self.distance_threshold:
                mapping[prev_idx] = curr_idx
        
        return mapping
    
    def reorder_keypoints(self, kpts_xy, kpts_conf, mapping):
        """
        Reorder current keypoints to match previous frame's ordering
        
        Args:
            kpts_xy: (N, 2) current keypoints
            kpts_conf: (N,) current confidences
            mapping: list from match_keypoints
            
        Returns:
            reordered_xy, reordered_conf
        """
        N = len(kpts_xy)
        reordered_xy = np.zeros_like(kpts_xy)
        reordered_conf = np.zeros_like(kpts_conf)
        
        # Create reverse mapping: where should each current keypoint go?
        reverse_mapping = {}
        for prev_idx, curr_idx in enumerate(mapping):
            if curr_idx is not None:
                reverse_mapping[curr_idx] = prev_idx
        
        # Place matched keypoints in correct positions
        for curr_idx, prev_idx in reverse_mapping.items():
            reordered_xy[prev_idx] = kpts_xy[curr_idx]
            reordered_conf[prev_idx] = kpts_conf[curr_idx]
        
        # For unmatched positions, keep original (will have low confidence)
        for prev_idx in range(N):
            if prev_idx not in reverse_mapping.values():
                # Find an unassigned current keypoint (if any)
                unassigned = [i for i in range(N) if i not in reverse_mapping]
                if unassigned:
                    curr_idx = unassigned[0]
                    reordered_xy[prev_idx] = kpts_xy[curr_idx]
                    reordered_conf[prev_idx] = kpts_conf[curr_idx]
                    reverse_mapping[curr_idx] = prev_idx
        
        return reordered_xy, reordered_conf
    
    def process_frame(self, kpts_data):
        """
        Process a single frame's keypoints, maintaining consistency with previous frame
        
        Args:
            kpts_data: dict with 'xy' and 'conf' keys, or numpy array, or None
            
        Returns:
            dict with consistently ordered 'xy' and 'conf', or None if no detection
        """
        if kpts_data is None:
            # No detection - keep previous state
            return None
        
        # Parse input format
        if isinstance(kpts_data, dict):
            curr_xy = np.asarray(kpts_data['xy'], dtype=np.float32)
            curr_conf = np.asarray(kpts_data.get('conf', np.ones(len(curr_xy))), dtype=np.float32)
        else:
            curr_xy = np.asarray(kpts_data, dtype=np.float32)
            curr_conf = np.ones(len(curr_xy), dtype=np.float32)
        
        # Filter by confidence
        high_conf_mask = curr_conf > self.confidence_threshold
        
        # First frame or no previous keypoints
        if self.previous_keypoints is None:
            self.previous_keypoints = curr_xy.copy()
            self.previous_mapping = list(range(len(curr_xy)))
            return {'xy': curr_xy, 'conf': curr_conf}
        
        # Only use high-confidence keypoints for matching
        if np.any(high_conf_mask):
            # Match high-confidence current keypoints to previous frame
            prev_high_conf = self.previous_keypoints
            curr_high_conf = curr_xy[high_conf_mask]
            curr_high_conf_indices = np.where(high_conf_mask)[0]
            
            # Find matching between high-confidence keypoints
            mapping = self.match_keypoints(prev_high_conf, curr_high_conf)
            
            # Build full mapping for all keypoints
            full_mapping = [None] * len(curr_xy)
            for prev_idx, matched_curr_high_idx in enumerate(mapping):
                if matched_curr_high_idx is not None:
                    # Map to original index in curr_xy
                    full_mapping[prev_idx] = curr_high_conf_indices[matched_curr_high_idx]
            
            # Reorder current keypoints to match previous ordering
            reordered_xy, reordered_conf = self.reorder_keypoints(curr_xy, curr_conf, full_mapping)
            
            # Update state for next frame (only with high-confidence keypoints)
            self.previous_keypoints = reordered_xy.copy()
            self.previous_mapping = full_mapping
            
            return {'xy': reordered_xy, 'conf': reordered_conf}
        else:
            # All low confidence - return as-is but don't update state
            return {'xy': curr_xy, 'conf': curr_conf}
    
    def reset(self):
        """Reset tracker state (e.g., at scene cuts)"""
        self.previous_keypoints = None
        self.previous_mapping = None


def apply_temporal_consistency(court_keypoints, distance_threshold=100.0, confidence_threshold=0.5):
    """
    Apply temporal consistency tracking to a full video's worth of keypoints
    
    Args:
        court_keypoints: List of keypoint data per frame (from detector)
        distance_threshold: Max pixel distance for matching
        confidence_threshold: Min confidence for tracking
        
    Returns:
        List of consistently ordered keypoints
    """
    tracker = CourtKeypointConsistencyTracker(
        distance_threshold=distance_threshold,
        confidence_threshold=confidence_threshold
    )
    
    consistent_keypoints = []
    for frame_idx, kpts in enumerate(court_keypoints):
        consistent_kpts = tracker.process_frame(kpts)
        consistent_keypoints.append(consistent_kpts)
    
    return consistent_keypoints