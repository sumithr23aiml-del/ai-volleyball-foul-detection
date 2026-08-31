"""
Volleyball Court Line Detection, Homography Mapping, and Net boundaries.
Allows manual or automated corner selection to convert pixel coordinates into a standard 2D top-down court map in meters.
"""
import cv2
import numpy as np
from src.config import COURT_WIDTH, COURT_LENGTH

class CourtDetector:
    def __init__(self):
        # 4 source points in pixel coordinates: [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
        self.src_corners = None
        # Target points in meters: width 9m, length 18m
        self.dst_corners = np.array([
            [0, 0],               # Top-Left
            [COURT_WIDTH, 0],      # Top-Right
            [COURT_WIDTH, COURT_LENGTH], # Bottom-Right
            [0, COURT_LENGTH]      # Bottom-Left
        ], dtype=np.float32)
        
        self.homography_matrix = None
        self.inv_homography_matrix = None

    def set_court_corners(self, corners):
        """
        Set pixel coordinates for court corners manually or from UI selection.
        corners: List of 4 tuples/lists: [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
        """
        if len(corners) == 4:
            self.src_corners = np.array(corners, dtype=np.float32)
            self.homography_matrix = cv2.getPerspectiveTransform(self.src_corners, self.dst_corners)
            self.inv_homography_matrix = cv2.getPerspectiveTransform(self.dst_corners, self.src_corners)
            return True
        return False

    def setup_default_corners(self, frame_width, frame_height):
        """
        Creates a reasonable camera-angle default for court borders.
        """
        W, H = frame_width, frame_height
        # A trapezoidal projection typical for court broadcasts matching dst_corners:
        # dst_corners[0]: Top-Left (Far-Left in screen)
        # dst_corners[1]: Top-Right (Far-Right in screen)
        # dst_corners[2]: Bottom-Right (Close-Right in screen)
        # dst_corners[3]: Bottom-Left (Close-Left in screen)
        default_corners = [
            [int(0.38 * W), int(0.57 * H)], # Far-Left (Top-Left)
            [int(0.62 * W), int(0.57 * H)], # Far-Right (Top-Right)
            [int(0.82 * W), int(0.94 * H)], # Close-Right (Bottom-Right)
            [int(0.18 * W), int(0.94 * H)]  # Close-Left (Bottom-Left)
        ]
        self.set_court_corners(default_corners)

    def pixel_to_court(self, point):
        """
        Convert pixel coordinate (x, y) to court coordinates (X_m, Y_m) in meters.
        """
        if self.homography_matrix is None:
            return None
        
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.homography_matrix)
        return transformed[0][0][0], transformed[0][0][1]

    def court_to_pixel(self, court_pt):
        """
        Convert court coordinate (X_m, Y_m) to pixel coordinate (x, y).
        """
        if self.inv_homography_matrix is None:
            return None
        
        pt = np.array([[[court_pt[0], court_pt[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.inv_homography_matrix)
        return int(transformed[0][0][0]), int(transformed[0][0][1])

    def is_in_bounds(self, court_pt):
        """
        Checks if court coordinate (X_m, Y_m) is inside the court boundary with a small buffer.
        """
        x, y = court_pt
        # Standard court is 0 to 9m in X, 0 to 18m in Y
        margin = 0.05  # 5 cm buffer for line thickness
        return (-margin <= x <= COURT_WIDTH + margin) and (-margin <= y <= COURT_LENGTH + margin)

    def is_pixel_in_court(self, pixel_pt, margin=30.0):
        """
        Checks if a pixel coordinate (x, y) lies inside the manually selected court polygon,
        tolerating an optional margin in pixels (positive values allow points slightly outside).
        """
        if self.src_corners is None or len(self.src_corners) != 4:
            return True  # If court corners are not set/calibrated, don't filter out anything
            
        polygon = self.src_corners.astype(np.int32).reshape((-1, 1, 2))
        pt = (float(pixel_pt[0]), float(pixel_pt[1]))
        
        # Signed distance from point to polygon (positive: inside, negative: outside, zero: on boundary)
        dist = cv2.pointPolygonTest(polygon, pt, measureDist=True)
        
        # dist >= -margin means point is inside or within 'margin' pixels outside the boundary
        return dist >= -margin

    def draw_court_overlay(self, frame):
        """
        Draw court boundaries and division line (net line) on raw video frame.
        """
        if self.src_corners is None:
            return frame
        
        overlay = frame.copy()
        # Draw boundaries
        pts = self.src_corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts], isClosed=True, color=(46, 204, 113), thickness=3)

        # Draw Net line (center line at Y_court = 9.0m)
        net_p1 = self.court_to_pixel((0, 9.0))
        net_p2 = self.court_to_pixel((COURT_WIDTH, 9.0))
        if net_p1 and net_p2:
            cv2.line(overlay, net_p1, net_p2, (155, 89, 182), 4)
            cv2.putText(overlay, "NET LINE", (net_p1[0] + 10, net_p1[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (155, 89, 182), 2)

        # Blend original frame and overlay
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
        # Draw corners
        for i, pt in enumerate(self.src_corners):
            cv2.circle(frame, (int(pt[0]), int(pt[1])), 8, (241, 196, 15), -1)
            cv2.putText(frame, f"C{i+1}", (int(pt[0]) - 15, int(pt[1]) - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
        return frame

    def generate_topdown_view(self, player_positions, ball_position=None):
        """
        Renders a clean top-down 2D court visual (300 x 600 px).
        """
        W_canvas, H_canvas = 300, 600
        canvas = np.zeros((H_canvas, W_canvas, 3), dtype=np.uint8)
        # Background: dark blue theme
        canvas[:] = (30, 35, 45)

        # Draw Court Boundary
        pad = 20
        cv2.rectangle(canvas, (pad, pad), (W_canvas - pad, H_canvas - pad), (255, 255, 255), 2)
        # Net Line (midway)
        mid_y = H_canvas // 2
        cv2.line(canvas, (pad, mid_y), (W_canvas - pad, mid_y), (155, 89, 182), 2)

        # Draw 3m attack lines (at 3m from net on both sides)
        # 18m court -> mid is 9m -> 3m from mid is 6m and 12m.
        # Scale: 18m maps to 560px (600 - 2 * 20) -> 1m = 31.11px
        m_to_px = (H_canvas - 2 * pad) / COURT_LENGTH
        
        y_attack1 = int(pad + 6.0 * m_to_px)
        y_attack2 = int(pad + 12.0 * m_to_px)
        cv2.line(canvas, (pad, y_attack1), (W_canvas - pad, y_attack1), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.line(canvas, (pad, y_attack2), (W_canvas - pad, y_attack2), (120, 120, 120), 1, cv2.LINE_AA)

        # Draw players
        for pid, pos_m in player_positions.items():
            if pos_m:
                cx = int(pad + pos_m[0] * ((W_canvas - 2 * pad) / COURT_WIDTH))
                cy = int(pad + pos_m[1] * m_to_px)
                # Ensure coordinates are within target canvas bounding
                if pad <= cx <= W_canvas - pad and pad <= cy <= H_canvas - pad:
                    # Select color based on which side they are on
                    color = (235, 104, 65) if pos_m[1] < 9.0 else (52, 152, 219)
                    cv2.circle(canvas, (cx, cy), 8, color, -1)
                    cv2.putText(canvas, str(pid), (cx - 5, cy - 12), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Draw ball
        if ball_position:
            bx = int(pad + ball_position[0] * ((W_canvas - 2 * pad) / COURT_WIDTH))
            by = int(pad + ball_position[1] * m_to_px)
            if pad <= bx <= W_canvas - pad and pad <= by <= H_canvas - pad:
                cv2.circle(canvas, (bx, by), 6, (0, 255, 255), -1)

        return canvas
