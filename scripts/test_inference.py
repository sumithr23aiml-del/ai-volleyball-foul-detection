"""
Verification test suite to validate pipeline module integration,
coordinate space mathematical transitions, and event analysis state machines.
"""
import numpy as np
from src.tracker import CentroidIOUTracker
from src.court_detector import CourtDetector
from src.event_analyzer import EventAnalyzer

def test_court_mapping():
    print("Testing Court Homography transformations...")
    detector = CourtDetector()
    
    # Define custom corner coordinates
    src_corners = [
        [100, 900],   # TL
        [1800, 900],  # TR
        [1400, 200],  # BR
        [500, 200]    # BL
    ]
    
    success = detector.set_court_corners(src_corners)
    assert success is True, "Failed to compute homography matrix from corners."
    
    # Test boundary conversions
    # Coordinate (4.5, 9.0) in meters is exactly the net center
    pixel_pt = detector.court_to_pixel((4.5, 9.0))
    assert pixel_pt is not None, "Failed to map meter coordinate to pixels."
    
    # Convert it back
    meter_pt = detector.pixel_to_court(pixel_pt)
    assert np.allclose(meter_pt, (4.5, 9.0), atol=0.2), f"Re-projection mismatch: {meter_pt} vs (4.5, 9.0)"
    
    # In-bounds checks
    assert detector.is_in_bounds((4.5, 9.0)) is True, "Center of court evaluated out of bounds."
    assert detector.is_in_bounds((-1.0, 5.0)) is False, "Point outside boundary incorrectly marked in-bounds."
    
    # 2D Pixel polygon tests
    assert detector.is_pixel_in_court(pixel_pt) is True, "Center of court pixel evaluated outside polygon."
    assert detector.is_pixel_in_court((0, 0)) is False, "Top-left origin (0, 0) incorrectly evaluated inside polygon."
    
    # Border margin tests: [100, 900] is TL corner. (80, 900) is 20px outside.
    assert detector.is_pixel_in_court((80, 900), margin=30.0) is True, "Point within 30px margin incorrectly rejected."
    assert detector.is_pixel_in_court((80, 900), margin=10.0) is False, "Point outside 10px margin incorrectly accepted."
    
    print("Court Homography tests successfully passed.")

def test_tracker():
    print("Testing multi-object Centroid/IOU Tracker...")
    tracker = CentroidIOUTracker(max_disappeared=5, max_distance=50)
    
    # Simulating 2 frames of incoming player positions
    detections_f1 = [
        {"bbox": [100, 100, 150, 200], "centroid": (125, 150), "class_id": 0},
        {"bbox": [300, 100, 350, 200], "centroid": (325, 150), "class_id": 0}
    ]
    
    tracks = tracker.update(detections_f1)
    assert len(tracks) == 2, "Tracker failed to initialize tracks."
    assert 1 in tracks and 2 in tracks, "Tracker keys do not match register sequence."
    
    # Frame 2: Slight displacement
    detections_f2 = [
        {"bbox": [105, 102, 155, 202], "centroid": (130, 152), "class_id": 0},
        {"bbox": [298, 98, 348, 198], "centroid": (323, 148), "class_id": 0}
    ]
    
    tracks = tracker.update(detections_f2)
    assert len(tracks) == 2, "Tracker dropped track on slight displacement."
    assert tracks[1].centroid == (130, 152), "Track 1 was not updated correctly."
    
    print("Tracker integration tests successfully passed.")

def test_event_analyzer():
    print("Testing Event Analyzer state machines...")
    analyzer = EventAnalyzer()
    detector = CourtDetector()
    detector.set_court_corners([[100, 900], [1800, 900], [1400, 200], [500, 200]])

    # 1. Double Hit verification
    # Player contacts twice consecutively
    f1 = analyzer.log_foul("DOUBLE HIT", 5, 0.94, 20)
    assert f1 is not None, "Failed to log double-hit foul."
    assert len(analyzer.fouls_logged) == 1, "Foul history failed to append."
    
    # 2. Out of bounds check
    # Point outside the court
    f2 = analyzer.trigger_mock_bounds_check((-0.5, 4.0), 30, detector)
    assert f2 is not None, "Failed to flag bounce out of bounds."
    assert analyzer.fouls_logged[-1]["type"] == "OUT OF BOUNDS", "Incorrect foul type logged."
    
    # 3. Test automatic Out of Bounds bounce detection
    analyzer_auto = EventAnalyzer()
    # Trajectory peak at frame 12 (local maximum in Y pixel coordinates)
    # Target corners: TL=[100, 900], TR=[1800, 900], BR=[1400, 200], BL=[500, 200]
    # Land outside the court near BL: e.g. X=50, Y=920
    for frame_idx, bx, by in [(10, 50, 910), (11, 50, 915), (12, 50, 920), (13, 50, 915), (14, 50, 910)]:
        ball_det = {"centroid": (bx, by)}
        analyzer_auto.analyze_frame(frame_idx, ball_det, {}, {}, detector)
        
    assert len(analyzer_auto.fouls_logged) == 1, "Failed to automatically detect out-of-bounds bounce."
    assert analyzer_auto.fouls_logged[0]["type"] == "OUT OF BOUNDS", "Detected foul is not OUT OF BOUNDS."
    
    # 4. Test team touch count reset on possession change
    analyzer_pos = EventAnalyzer()
    from collections import namedtuple
    TrackMock = namedtuple("TrackMock", ["centroid", "bbox", "class_id", "action"])
    
    tracks = {
        1: TrackMock(centroid=(400, 300), bbox=[350, 200, 450, 400], class_id=0, action="standing"),
        7: TrackMock(centroid=(1000, 800), bbox=[950, 700, 1050, 900], class_id=0, action="standing")
    }
    
    # Ball is close to Player 1's left_wrist at frame 10 (Team A, Y < 9.0)
    # The court corners TL=[100, 900], TR=[1800, 900], BR=[1400, 200], BL=[500, 200]
    # Y-meters for player 1 foot (bbox[3]=400) is well under 9.0m (near baseline BL is 900px which is Y=18.0, BR is 900px, TR is 200px which is Y=0.0)
    # So Y=400px maps to court Y ~ 5.0m (Team A).
    # Y=900px (bbox[3] for Player 7) maps to court Y ~ 18.0m (Team B).
    
    ball_det_p1 = {"centroid": (420, 280)}
    poses_p1 = {1: {"left_wrist": (420, 280)}}
    analyzer_pos.analyze_frame(10, ball_det_p1, tracks, poses_p1, detector)
    assert analyzer_pos.team_touch_count == 1, f"Expected touch count 1, got {analyzer_pos.team_touch_count}"
    
    # Now, Player 7 contacts ball at frame 30 (Team B, Y >= 9.0)
    ball_det_p7 = {"centroid": (1020, 780)}
    poses_p7 = {7: {"left_wrist": (1020, 780)}}
    analyzer_pos.analyze_frame(30, ball_det_p7, tracks, poses_p7, detector)
    assert analyzer_pos.team_touch_count == 1, f"Expected touch count reset to 1 on possession change, got {analyzer_pos.team_touch_count}"
    
    print("Event Analyzer integration tests successfully passed.")

def test_deep_learning_models():
    print("Testing PyTorch Deep Learning model compilation and forward passes...")
    import torch
    from models.stgcn import STGCN
    from models.transformer_foul import TemporalActionTransformer
    from models.tracker_reid import PlayerReIDNet

    # 1. Test ST-GCN Block & Model
    print("  Asserting ST-GCN forward passes...")
    stgcn = STGCN(in_channels=3, num_classes=6, num_joints=12)
    dummy_skeleton_seq = torch.randn(2, 3, 30, 12)  # Batch 2, Channels 3, Frames 30, Joints 12
    out_gcn = stgcn(dummy_skeleton_seq)
    assert out_gcn.shape == (2, 6), f"ST-GCN output shape mismatch: {out_gcn.shape} vs (2, 6)"

    # 2. Test Temporal Action Transformer
    print("  Asserting Temporal Action Transformer forward passes...")
    transformer = TemporalActionTransformer(input_dim=42, num_classes=6)
    dummy_feature_seq = torch.randn(2, 45, 42)  # Batch 2, Frames 45, InputDim 42
    out_trans = transformer(dummy_feature_seq)
    assert out_trans.shape == (2, 6), f"Transformer output shape mismatch: {out_trans.shape} vs (2, 6)"

    # 3. Test Jersey Re-ID Encoder
    print("  Asserting Player Re-ID Encoder CNN forward passes...")
    reid_net = PlayerReIDNet(embedding_dim=128)
    dummy_crop_batch = torch.randn(4, 3, 128, 64)  # Batch 4, Channels 3, Height 128, Width 64
    out_reid = reid_net(dummy_crop_batch)
    assert out_reid.shape == (4, 128), f"Re-ID output shape mismatch: {out_reid.shape} vs (4, 128)"
    
    # Assert L2 Normalization (norm of each vector is 1.0)
    norms = torch.norm(out_reid, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms)), "Re-ID embeddings are not properly L2 normalized."

    print("Deep learning models integration tests successfully passed.")

def test_pose_and_referee():
    print("Testing Pose Estimator and Referee Detector...")
    from src.pose_estimator import PoseEstimator
    from src.referee_detector import RefereeDetector
    
    pose_est = PoseEstimator()
    ref_det = RefereeDetector()
    
    # Create dummy black frame
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Run pose estimation (should not crash on initialization or execution)
    landmarks = pose_est.estimate_player_pose(dummy_frame, [10, 10, 100, 150])
    assert isinstance(landmarks, dict), "Pose estimator did not return a dictionary."
    
    # Test pose drawing
    pose_est.draw_skeleton(dummy_frame, landmarks)
    
    # Test referee gesture classification
    gesture = ref_det.classify_gesture(landmarks)
    assert gesture == "UNKNOWN", f"Expected default UNKNOWN gesture for empty landmarks, got {gesture}"
    
    print("Pose Estimator and Referee Detector tests successfully passed.")

if __name__ == "__main__":
    print("==================================================")
    print("RUNNING UNIT TESTS...")
    print("==================================================")
    test_court_mapping()
    test_tracker()
    test_event_analyzer()
    test_deep_learning_models()
    test_pose_and_referee()
    print("==================================================")
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("==================================================")

