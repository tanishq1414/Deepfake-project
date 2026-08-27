import numpy as np
import cv2
from typing import Dict, Any, Tuple, Optional

class FacialGeometry:
    """
    Computes geometric facial features: EAR (Eye Aspect Ratio), MAR (Mouth Aspect Ratio),
    inter-eye distance, and 3D Head Pose (Pitch, Yaw, Roll) via Perspective-n-Point.
    """

    # 3D Model reference points for generic face (canonical coordinates in mm)
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye left corner
        (225.0, 170.0, -135.0),   # Right eye right corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0)   # Right mouth corner
    ], dtype=np.float64)

    @staticmethod
    def calculate_ear(eye_landmarks_pixel: np.ndarray) -> float:
        """
        Eye Aspect Ratio: (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
        eye_landmarks_pixel: 6 points [outer, top1, top2, inner, bottom2, bottom1] or [p1..p6]
        """
        if len(eye_landmarks_pixel) < 6:
            return 0.0

        p1, p2, p3, p4, p5, p6 = eye_landmarks_pixel[:6]
        # Vertical distances
        v1 = np.linalg.norm(p2 - p6)
        v2 = np.linalg.norm(p3 - p5)
        # Horizontal distance
        h = np.linalg.norm(p1 - p4) + 1e-6

        ear = (v1 + v2) / (2.0 * h)
        return float(ear)

    @staticmethod
    def calculate_mar(mouth_landmarks_pixel: np.ndarray) -> float:
        """
        Mouth Aspect Ratio: vertical lip distance / horizontal mouth width
        """
        if len(mouth_landmarks_pixel) < 4:
            return 0.0

        # outer corners & top/bottom lips
        left_corner = mouth_landmarks_pixel[0]
        right_corner = mouth_landmarks_pixel[1]
        top_lip = mouth_landmarks_pixel[2]
        bottom_lip = mouth_landmarks_pixel[3]

        v = np.linalg.norm(top_lip - bottom_lip)
        h = np.linalg.norm(left_corner - right_corner) + 1e-6

        mar = v / h
        return float(mar)

    @classmethod
    def estimate_head_pose(cls, landmarks_pixel: np.ndarray, frame_dims: Tuple[int, int]) -> Dict[str, float]:
        """
        Estimate 3D head orientation (pitch, yaw, roll) using cv2.solvePnP.
        """
        w, h = frame_dims

        # 2D image coordinates corresponding to 3D model points
        # 1: Nose tip, 152: Chin, 33: Left eye outer, 263: Right eye outer, 61: Left mouth, 291: Right mouth
        indices = [1, 152, 33, 263, 61, 291]
        if len(landmarks_pixel) < 300:
            return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}

        try:
            image_points = np.array([landmarks_pixel[idx] for idx in indices], dtype=np.float64)

            # Approximate camera matrix assuming focal length = frame width
            focal_length = float(w)
            center = (w / 2.0, h / 2.0)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)
            dist_coeffs = np.zeros((4, 1), dtype=np.float64)

            success, rot_vec, trans_vec = cv2.solvePnP(
                cls.MODEL_POINTS_3D,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if not success:
                return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}

            # Convert rotation vector to Euler angles
            rot_mat, _ = cv2.Rodrigues(rot_vec)
            # Decompose projection matrix
            proj_matrix = np.hstack((rot_mat, trans_vec))
            _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

            pitch = float(euler_angles[0][0])
            yaw = float(euler_angles[1][0])
            roll = float(euler_angles[2][0])

            return {
                "pitch": pitch,
                "yaw": yaw,
                "roll": roll
            }
        except Exception:
            return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}

    @classmethod
    def extract_frame_geometry(cls, landmark_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute full geometric feature vector for a single frame.
        """
        coords_pixel = landmark_data["landmarks_pixel"]
        frame_dims = landmark_data["frame_dimensions"]

        # Left eye landmarks
        left_eye_pts = np.array([
            coords_pixel[33], coords_pixel[160], coords_pixel[158],
            coords_pixel[133], coords_pixel[153], coords_pixel[144]
        ])
        left_ear = cls.calculate_ear(left_eye_pts)

        # Right eye landmarks
        right_eye_pts = np.array([
            coords_pixel[362], coords_pixel[385], coords_pixel[387],
            coords_pixel[263], coords_pixel[373], coords_pixel[380]
        ])
        right_ear = cls.calculate_ear(right_eye_pts)
        avg_ear = (left_ear + right_ear) / 2.0

        # Mouth landmarks
        mouth_pts = np.array([
            coords_pixel[61], coords_pixel[291], coords_pixel[13], coords_pixel[14]
        ])
        mar = cls.calculate_mar(mouth_pts)
        mouth_width = float(np.linalg.norm(coords_pixel[61] - coords_pixel[291]))

        # Inter-ocular distance
        inter_ocular_dist = float(np.linalg.norm(coords_pixel[33] - coords_pixel[263]))

        # Face width/height normalization factor
        bbox = landmark_data["bbox"]
        face_width = max(1.0, float(bbox[2]))
        norm_inter_ocular = inter_ocular_dist / face_width
        norm_mouth_width = mouth_width / face_width

        # Head pose
        pose = cls.estimate_head_pose(coords_pixel, frame_dims)

        return {
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": avg_ear,
            "mar": mar,
            "mouth_width": norm_mouth_width,
            "inter_ocular_dist": norm_inter_ocular,
            "pitch": pose["pitch"],
            "yaw": pose["yaw"],
            "roll": pose["roll"],
            "raw_feature_vector": np.array([
                norm_inter_ocular,
                norm_mouth_width,
                avg_ear,
                mar,
                pose["pitch"],
                pose["yaw"],
                pose["roll"]
            ], dtype=np.float32)
        }
