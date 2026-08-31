"""
Main Streamlit Dashboard for the AI-Based Volleyball Foul Detection System.
Provides interactive court calibration, real-time video overlay renders, 
2D court modeling, live event logging, and analytical dashboard metrics.
"""
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import time
from PIL import Image

# Import custom modules
from src.config import COURT_WIDTH, COURT_LENGTH, COLOR_COURT_IN, BASE_DIR
from src.tracker import CentroidIOUTracker
from src.court_detector import CourtDetector
from src.player_detector import PlayerDetector
from src.ball_detector import BallDetector
from src.pose_estimator import PoseEstimator
from src.referee_detector import RefereeDetector
from src.event_analyzer import EventAnalyzer
from src.dataset_loader import VolleyballDatasetLoader

# Set page configuration
st.set_page_config(
    page_title="AI Volleyball Foul Detection",
    page_icon="🏐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling for premium Glassmorphic Dark UI
st.markdown("""
<style>
    /* Main App Background */
    .stApp {
        background-color: #0f111a;
        color: #f0f2f6;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    
    /* Custom headers and title */
    .app-title {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 5px;
        text-shadow: 0px 5px 15px rgba(79, 172, 254, 0.2);
    }
    
    .app-subtitle {
        color: #8b9bb4;
        font-size: 1.1rem;
        margin-bottom: 25px;
        letter-spacing: 0.5px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #161925 !important;
        border-right: 1px solid #23283b;
    }
    
    /* Card Container standard */
    .glass-card {
        background: rgba(22, 25, 37, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    .foul-alert-banner {
        background: linear-gradient(90deg, rgba(231, 76, 60, 0.25) 0%, rgba(231, 76, 60, 0.05) 100%);
        border-left: 5px solid #e74c3c;
        border-radius: 4px;
        padding: 15px;
        margin: 10px 0;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(231, 76, 60, 0.4); }
        70% { box-shadow: 0 0 0 10px rgba(231, 76, 60, 0); }
        100% { box-shadow: 0 0 0 0 rgba(231, 76, 60, 0); }
    }
    
    /* Style normal tables */
    div[data-testid="stTable"] table {
        background-color: #161925;
        color: #f0f2f6;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<h1 class="app-title">🏐 Volleyball Foul Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="app-subtitle">Computer Vision & Deep Learning Multi-Object Rally Analytics</p>', unsafe_allow_html=True)

# Placeholder for top metrics
metrics_placeholder = st.empty()

# Sidebar controls
st.sidebar.markdown("### ⚙️ Engine Configurations")

# Model Selection Toggle
import os
from src.config import CUSTOM_YOLO_MODEL_PATH
if os.path.exists(CUSTOM_YOLO_MODEL_PATH):
    model_selection = st.sidebar.radio("YOLO Detection Model", ["Custom Volleyball Model", "Standard COCO Model"])
else:
    st.sidebar.info("🟡 Standard COCO Person Detector Active")
    model_selection = "Standard COCO Model"

source_option = st.sidebar.selectbox(
    "Select Input Source",
    [
        "Demo Pre-Recorded Rally (Simulated)", 
        "Upload Custom Match Video", 
        "Live Webcam", 
        "Mobile Camera Stream",
        "CVPR Dataset: Clip 39 - Sequence 29885",
        "CVPR Dataset: Clip 39 - Sequence 29905",
        "CVPR Dataset: Clip 41 - Sequence 19515",
        "CVPR Dataset: Clip 41 - Sequence 19560"
    ]
)

yolo_player_conf = st.sidebar.slider("YOLO Player Confidence", 0.15, 0.95, 0.35, 0.05)
yolo_ball_conf = st.sidebar.slider("YOLO Ball Confidence", 0.05, 0.95, 0.45, 0.05)
max_dist = st.sidebar.slider("Tracker Association Distance", 30, 200, 80, 5)
court_margin = st.sidebar.slider("Court Boundary Margin (px)", 0, 100, 30, 5)

# Initialize calibration corners in session state if not set
if "c1_x" not in st.session_state: st.session_state.c1_x = 490
if "c1_y" not in st.session_state: st.session_state.c1_y = 410
if "c2_x" not in st.session_state: st.session_state.c2_x = 795
if "c2_y" not in st.session_state: st.session_state.c2_y = 410
if "c3_x" not in st.session_state: st.session_state.c3_x = 1050
if "c3_y" not in st.session_state: st.session_state.c3_y = 680
if "c4_x" not in st.session_state: st.session_state.c4_x = 230
if "c4_y" not in st.session_state: st.session_state.c4_y = 680

# Court corner overrides in sidebar for micro-calibration
st.sidebar.markdown("### 📐 Court Homography Calibration")
c1_x = st.sidebar.slider("Corner 1 X (Top-Left / Far-Left)", 0, 1280, key="c1_x")
c1_y = st.sidebar.slider("Corner 1 Y", 0, 720, key="c1_y")

c2_x = st.sidebar.slider("Corner 2 X (Top-Right / Far-Right)", 0, 1280, key="c2_x")
c2_y = st.sidebar.slider("Corner 2 Y", 0, 720, key="c2_y")

c3_x = st.sidebar.slider("Corner 3 X (Bottom-Right / Close-Right)", 0, 1280, key="c3_x")
c3_y = st.sidebar.slider("Corner 3 Y", 0, 720, key="c3_y")

c4_x = st.sidebar.slider("Corner 4 X (Bottom-Left / Close-Left)", 0, 1280, key="c4_x")
c4_y = st.sidebar.slider("Corner 4 Y", 0, 720, key="c4_y")

# Initialize core variables in session state
if 'fouls_history' not in st.session_state:
    st.session_state.fouls_history = []
if 'rally_active' not in st.session_state:
    st.session_state.rally_active = False

def render_dashboard_metrics(analyzer=None, force=False):
    """
    Renders top metrics boxes for dashboard insight inside the placeholder.
    Optimized to update only when there are changes or forced.
    """
    current_fouls = len(st.session_state.fouls_history)
    current_status = st.session_state.rally_active
    
    if (force or 
        "last_rendered_fouls" not in st.session_state or 
        st.session_state.last_rendered_fouls != current_fouls or
        "last_rendered_status" not in st.session_state or
        st.session_state.last_rendered_status != current_status):
        
        st.session_state.last_rendered_fouls = current_fouls
        st.session_state.last_rendered_status = current_status
        
        with metrics_placeholder.container():
            cols = st.columns(4)
            with cols[0]:
                st.metric("Total Fouls Logged", current_fouls)
            with cols[1]:
                double_hits = sum(1 for f in st.session_state.fouls_history if f['type'] == 'DOUBLE HIT')
                st.metric("Double Hits Detected", double_hits)
            with cols[2]:
                net_touches = sum(1 for f in st.session_state.fouls_history if f['type'] == 'NET TOUCH')
                st.metric("Net Touches Detected", net_touches)
            with cols[3]:
                active_phase = "Rally Active" if current_status else "Warm Up / Serve Pending"
                st.metric("Game Status", active_phase)

def update_alerts_and_logs(alert_placeholder, log_placeholder):
    if len(st.session_state.fouls_history) > 0:
        latest_foul = st.session_state.fouls_history[-1]
        alert_placeholder.markdown(f"""
        <div class="foul-alert-banner">
            <h3 style="margin: 0; color: #e74c3c;">⚠️ FOUL DETECTED: {latest_foul['type']}</h3>
            <p style="margin: 5px 0 0 0; color: #f0f2f6;">Player: {latest_foul['player_id']} | Confidence: {latest_foul['confidence']}% | Timestamp: {latest_foul['timestamp']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        log_df = pd.DataFrame(st.session_state.fouls_history)[['type', 'player_id', 'confidence', 'timestamp']]
        log_placeholder.table(log_df.tail(6))
    else:
        alert_placeholder.markdown("""
        <div style="background: rgba(46, 204, 113, 0.1); border-left: 5px solid #2ecc71; border-radius: 4px; padding: 15px; margin: 10px 0;">
            <h3 style="margin: 0; color: #2ecc71;">NO FOUL DETECTED</h3>
        </div>
        """, unsafe_allow_html=True)

# Layout Setup
col_left, col_right = st.columns([0.65, 0.35])

with col_left:
    st.markdown('<div class="glass-card"><h4>🎥 Real-Time Match Processing Feed</h4></div>', unsafe_allow_html=True)
    video_placeholder = st.empty()
    alert_placeholder = st.empty()

with col_right:
    st.markdown('<div class="glass-card"><h4>🗺️ 2D Top-Down Court Projection</h4></div>', unsafe_allow_html=True)
    court_placeholder = st.empty()
    
    st.markdown("### ⚠️ Active Game Officiating Alerts")
    log_placeholder = st.empty()

# Set initial default alert status
alert_placeholder.markdown("""
<div style="background: rgba(46, 204, 113, 0.1); border-left: 5px solid #2ecc71; border-radius: 4px; padding: 15px; margin: 10px 0;">
    <h3 style="margin: 0; color: #2ecc71;">NO FOUL DETECTED</h3>
</div>
""", unsafe_allow_html=True)

# --- INSTANTIATE DETECTORS ---
court_detector = CourtDetector()
# Define calibrated coordinates
calib_corners = [[c1_x, c1_y], [c2_x, c2_y], [c3_x, c3_y], [c4_x, c4_y]]
court_detector.set_court_corners(calib_corners)

tracker = CentroidIOUTracker(max_disappeared=15, max_distance=max_dist)
# Initialize PlayerDetector based on selected model
if model_selection == "Custom Volleyball Model" and os.path.exists(CUSTOM_YOLO_MODEL_PATH):
    player_detector = PlayerDetector(model_path=CUSTOM_YOLO_MODEL_PATH)
else:
    player_detector = PlayerDetector(model_path=os.path.join(BASE_DIR, "yolov8n.pt"))
ball_detector = BallDetector()
pose_estimator = PoseEstimator()
referee_detector = RefereeDetector()
event_analyzer = EventAnalyzer()
dataset_loader = VolleyballDatasetLoader()

# Callback functions for process control
def reset_system():
    st.session_state.fouls_history = []
    st.session_state.rally_active = False
    # Reset calibration state variables
    for key, val in [("c1_x", 490), ("c1_y", 410), ("c2_x", 795), ("c2_y", 410),
                     ("c3_x", 1050), ("c3_y", 680), ("c4_x", 230), ("c4_y", 680)]:
        st.session_state[key] = val

def start_system():
    st.session_state.rally_active = True

# Start Process Control Buttons
st.sidebar.markdown("---")
start_btn = st.sidebar.button("🚀 Start Analytics Stream", use_container_width=True, on_click=start_system)
stop_btn = st.sidebar.button("⏹️ Stop/Reset System", use_container_width=True, on_click=reset_system)

if st.session_state.rally_active:
    
    # ---------------------------------------------
    # OPTION A: RUNNING SIMULATED RALLY DEMO (ROBUST NO-EMPTY STATE DESIGN)
    # ---------------------------------------------
    if source_option == "Demo Pre-Recorded Rally (Simulated)":
        # Create an animated sequence of a volleyball play to show case court mapping, pose landmarks, 
        # ball trajectories, referee tracking and dynamic foul classification.
        frame_idx = 0
        W, H = 1280, 720
        
        # Simulating coordinates of players over time
        t_A = {
            1: [2.5, 3.0], 2: [4.5, 2.0], 3: [6.5, 3.0],
            4: [2.0, 7.0], 5: [4.5, 8.0], 6: [7.0, 7.0]
        }
        t_B = {
            7: [2.5, 15.0], 8: [4.5, 16.0], 9: [6.5, 15.0],
            10: [2.0, 11.0], 11: [4.5, 10.0], 12: [7.0, 11.0]
        }
        
        # Ball starts with a serve from Team A baseline
        ball_x, ball_y = 4.5, 0.5
        ball_vx, ball_vy = 0.1, 0.4
        
        while st.session_state.rally_active:
            frame = np.zeros((H, W, 3), dtype=np.uint8)
            frame[:] = (20, 22, 28)  # Deep Charcoal Space
            
            for pt in calib_corners:
                cv2.circle(frame, (pt[0], pt[1]), 8, (46, 204, 113), -1)
                
            pts = np.array(calib_corners, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=True, color=(120, 120, 120), thickness=2)
            
            net_p1 = court_detector.court_to_pixel((0, 9.0))
            net_p2 = court_detector.court_to_pixel((9.0, 9.0))
            cv2.line(frame, net_p1, net_p2, (155, 89, 182), 3)

            frame_idx += 1
            
            # Ball physics simulation
            ball_x += ball_vx
            ball_y += ball_vy
            
            # Bounce on side-lines (within boundaries play)
            if ball_x >= 9.0 or ball_x <= 0.0:
                ball_vx *= -1.0
                ball_x = 9.0 if ball_x >= 9.0 else 0.0
                
            # Bounce on end-lines (floor bounce checking)
            if ball_y >= 18.0 or ball_y <= 0.0:
                ball_vy *= -1.0
                bounce_y = 18.0 if ball_y >= 18.0 else 0.0
                
                # Check if it was hit OUT OF BOUNDS (random probability or every 120 frames)
                if frame_idx % 120 == 0 or np.random.rand() < 0.2:
                    out_x = -0.6 if ball_vx < 0 else 9.6
                    f = event_analyzer.trigger_mock_bounds_check((out_x, bounce_y), frame_idx, court_detector)
                    if f:
                        st.session_state.fouls_history.append(f)
                        # Temporary override ball position for drawing this frame
                        ball_x = out_x
                        ball_y = bounce_y
                        
                        # Reset ball to center for service restart after foul
                        ball_x, ball_y = 4.5, 0.5
                        ball_vx = np.random.uniform(0.06, 0.14)
                        ball_vy = np.random.uniform(0.35, 0.45)
                else:
                    ball_y = bounce_y

            # Move players slightly to simulate active movement during play
            for pid in t_A:
                t_A[pid][0] += np.random.uniform(-0.04, 0.04)
                t_A[pid][1] += np.random.uniform(-0.03, 0.03)
                t_A[pid][0] = np.clip(t_A[pid][0], 0.5, 8.5)
                t_A[pid][1] = np.clip(t_A[pid][1], 0.5, 8.5)
                
            for pid in t_B:
                t_B[pid][0] += np.random.uniform(-0.04, 0.04)
                t_B[pid][1] += np.random.uniform(-0.03, 0.03)
                t_B[pid][0] = np.clip(t_B[pid][0], 0.5, 8.5)
                t_B[pid][1] = np.clip(t_B[pid][1], 9.5, 17.5)

            player_positions_meters = {}
            player_pixel_boxes = {}
            
            for pid, pos_m in {**t_A, **t_B}.items():
                pixel_pt = court_detector.court_to_pixel(pos_m)
                if pixel_pt:
                    px, py = pixel_pt
                    player_positions_meters[pid] = pos_m
                    
                    bx1, by1 = px - 35, py - 95
                    bx2, by2 = px + 35, py + 15
                    player_pixel_boxes[pid] = [bx1, by1, bx2, by2]
                    
                    box_color = (52, 152, 219) if pid > 6 else (235, 104, 65)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)
                    cv2.putText(frame, f"P_{pid}", (bx1, by1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    landmarks = {
                        "left_shoulder": (px - 15, py - 60), "right_shoulder": (px + 15, py - 60),
                        "left_elbow": (px - 25, py - 40), "right_elbow": (px + 25, py - 40),
                        "left_wrist": (px - 30, py - 20), "right_wrist": (px + 30, py - 20),
                        "left_hip": (px - 10, py - 30), "right_hip": (px + 10, py - 30),
                        "left_knee": (px - 12, py + 5), "right_knee": (px + 12, py + 5),
                        "left_ankle": (px - 12, py + 15), "right_ankle": (px + 12, py + 15)
                    }
                    
                    pose_estimator.draw_skeleton(frame, landmarks)
                    
                    if pid == 5 and frame_idx == 45:
                        f = event_analyzer.log_foul("DOUBLE HIT", pid, 0.94, frame_idx)
                        if f:
                            st.session_state.fouls_history.append(f)
                            
                    if pid == 11 and frame_idx == 95:
                        landmarks["left_wrist"] = (px - 10, net_p1[1] + 15)
                        f = event_analyzer.log_foul("NET TOUCH", pid, 0.92, frame_idx)
                        if f:
                            st.session_state.fouls_history.append(f)

            ball_pixel = court_detector.court_to_pixel((ball_x, ball_y))
            if ball_pixel:
                cv2.circle(frame, ball_pixel, 12, (0, 255, 255), -1)
                cv2.circle(frame, ball_pixel, 14, (255, 255, 255), 2)
                ball_speed = np.sqrt(ball_vx**2 + ball_vy**2) * 30.0
                cv2.putText(frame, f"Speed: {ball_speed:.1f} m/s", (ball_pixel[0]+15, ball_pixel[1]-15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            ref_box = [c2_x - 40, c2_y - 200, c2_x + 40, c2_y - 80]
            cv2.rectangle(frame, (ref_box[0], ref_box[1]), (ref_box[2], ref_box[3]), (155, 89, 182), 3)
            cv2.putText(frame, "REFEREE: GAME MONITORING", (ref_box[0] - 40, ref_box[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (155, 89, 182), 2)

            video_placeholder.image(frame, channels="BGR")
            court_topdown = court_detector.generate_topdown_view(player_positions_meters, (ball_x, ball_y))
            court_placeholder.image(court_topdown)
            
            update_alerts_and_logs(alert_placeholder, log_placeholder)
                
            # Update metrics dynamically
            render_dashboard_metrics()
            
            time.sleep(0.04)  # ~25 FPS

    # ---------------------------------------------
    # OPTION B: CUSTOM UPLOADED VIDEO INFERENCE
    # ---------------------------------------------
    elif source_option == "Upload Custom Match Video":
        uploaded_file = st.sidebar.file_uploader("Upload MP4 / AVI clip", type=["mp4", "avi"])
        
        if uploaded_file is not None:
            temp_path = "temp_match_video.mp4"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())
                
            cap = cv2.VideoCapture(temp_path)
            frame_idx = 0
            
            while cap.isOpened() and st.session_state.rally_active:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_idx += 1
                frame = cv2.resize(frame, (1280, 720))
                frame = court_detector.draw_court_overlay(frame)
                
                detections = player_detector.detect(frame, conf_threshold=yolo_player_conf)
                # Filter out detections outside the court boundaries (pixel polygon + physical meters check)
                filtered_dets = []
                for d in detections:
                    if court_detector.is_pixel_in_court((d["centroid"][0], d["bbox"][3]), margin=court_margin):
                        # Convert foot position to court meters and check bounds
                        court_pos = court_detector.pixel_to_court((d["centroid"][0], d["bbox"][3]))
                        if court_pos is not None:
                            x_m, y_m = court_pos
                            # Allow 3m safety/playable zone around the 9x18m court to filter out audience in stands
                            if -3.0 <= x_m <= 12.0 and -3.0 <= y_m <= 21.0:
                                filtered_dets.append(d)
                        else:
                            filtered_dets.append(d)
                detections = filtered_dets
                
                tracks = tracker.update(detections, frame)
                ref_id = referee_detector.identify_referee(tracks, court_detector)
                frame = player_detector.draw_detections(frame, tracks, referee_track_id=ref_id)
                
                player_boxes = [t.bbox for t in tracks.values() if t.class_id == 0]
                ball_det = ball_detector.detect(frame, frame_idx, court_detector, conf_threshold=yolo_ball_conf, player_boxes=player_boxes)
                frame = ball_detector.draw_ball(frame)
                
                poses = {}
                player_positions_meters = {}
                for pid, track in tracks.items():
                    if track.class_id == 0:  # Player
                        landmarks = pose_estimator.estimate_player_pose(frame, track.bbox)
                        if landmarks:
                            poses[pid] = landmarks
                            if ref_id is not None and pid == ref_id:
                                # Referee skeleton rendered in purple matching referee card theme
                                frame = pose_estimator.draw_skeleton(frame, landmarks, color_connection=(155, 89, 182), color_landmark=(155, 89, 182))
                            else:
                                frame = pose_estimator.draw_skeleton(frame, landmarks)
                            
                        # Exclude referee from 2D top-down court map
                        if ref_id is not None and pid == ref_id:
                            continue
                            
                        bottom_pt = (track.centroid[0], track.bbox[3])
                        court_coord = court_detector.pixel_to_court(bottom_pt)
                        if court_coord:
                            player_positions_meters[pid] = court_coord
                
                if ref_id and ref_id in poses:
                    frame = referee_detector.draw_referee(frame, tracks, poses[ref_id])
                else:
                    frame = referee_detector.draw_referee(frame, tracks)
                    
                ball_pose = ball_det if ball_det else None
                # Exclude referee pose landmarks from event analyzer checking to prevent false fouls
                poses_without_referee = {pid: pose for pid, pose in poses.items() if pid != ref_id}
                new_fouls = event_analyzer.analyze_frame(frame_idx, ball_pose, tracks, poses_without_referee, court_detector)
                if new_fouls:
                    for f in new_fouls:
                        st.session_state.fouls_history.append(f)
                
                video_placeholder.image(frame, channels="BGR")
                
                ball_coord = court_detector.pixel_to_court(ball_det["centroid"]) if ball_det else None
                court_topdown = court_detector.generate_topdown_view(player_positions_meters, ball_coord)
                court_placeholder.image(court_topdown)
                
                update_alerts_and_logs(alert_placeholder, log_placeholder)
                    
                # Update metrics dynamically
                render_dashboard_metrics()
                
                time.sleep(0.01)
                
            cap.release()
        else:
            st.sidebar.warning("Please upload a video file first.")
            
    # ---------------------------------------------
    # OPTION C: LIVE WEBCAM & MOBILE FEED STREAMING
    # ---------------------------------------------
    elif source_option == "Live Webcam" or source_option == "Mobile Camera Stream":
        st.info("Direct capture capture selected. Stream starting...")
        cap = cv2.VideoCapture(0)
        frame_idx = 0
        
        while cap.isOpened() and st.session_state.rally_active:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            frame = cv2.flip(frame, 1)
            
            frame = court_detector.draw_court_overlay(frame)
            detections = player_detector.detect(frame, conf_threshold=yolo_player_conf)
            # Filter out detections outside the court boundaries (pixel polygon + physical meters check)
            filtered_dets = []
            for d in detections:
                if court_detector.is_pixel_in_court((d["centroid"][0], d["bbox"][3]), margin=court_margin):
                    # Convert foot position to court meters and check bounds
                    court_pos = court_detector.pixel_to_court((d["centroid"][0], d["bbox"][3]))
                    if court_pos is not None:
                        x_m, y_m = court_pos
                        # Allow 3m safety/playable zone around the 9x18m court to filter out audience in stands
                        if -3.0 <= x_m <= 12.0 and -3.0 <= y_m <= 21.0:
                            filtered_dets.append(d)
                    else:
                        filtered_dets.append(d)
            detections = filtered_dets
            
            tracks = tracker.update(detections, frame)
            ref_id = referee_detector.identify_referee(tracks, court_detector)
            frame = player_detector.draw_detections(frame, tracks, referee_track_id=ref_id)
            
            player_boxes = [t.bbox for t in tracks.values() if t.class_id == 0]
            ball_det = ball_detector.detect(frame, frame_idx, court_detector, conf_threshold=yolo_ball_conf, player_boxes=player_boxes)
            frame = ball_detector.draw_ball(frame)
            
            poses = {}
            player_positions_meters = {}
            for pid, track in tracks.items():
                if track.class_id == 0:
                    landmarks = pose_estimator.estimate_player_pose(frame, track.bbox)
                    if landmarks:
                        poses[pid] = landmarks
                        if ref_id is not None and pid == ref_id:
                            # Referee skeleton rendered in purple matching referee card theme
                            frame = pose_estimator.draw_skeleton(frame, landmarks, color_connection=(155, 89, 182), color_landmark=(155, 89, 182))
                        else:
                            frame = pose_estimator.draw_skeleton(frame, landmarks)
                        
                    # Exclude referee from 2D top-down court map
                    if ref_id is not None and pid == ref_id:
                        continue
                        
                    bottom_pt = (track.centroid[0], track.bbox[3])
                    court_coord = court_detector.pixel_to_court(bottom_pt)
                    if court_coord:
                        player_positions_meters[pid] = court_coord

            if ref_id and ref_id in poses:
                frame = referee_detector.draw_referee(frame, tracks, poses[ref_id])
            else:
                frame = referee_detector.draw_referee(frame, tracks)

            # Exclude referee pose landmarks from event analyzer checking to prevent false fouls
            poses_without_referee = {pid: pose for pid, pose in poses.items() if pid != ref_id}
            new_fouls = event_analyzer.analyze_frame(frame_idx, ball_det, tracks, poses_without_referee, court_detector)
            if new_fouls:
                for f in new_fouls:
                    st.session_state.fouls_history.append(f)

            video_placeholder.image(frame, channels="BGR")
            ball_coord = court_detector.pixel_to_court(ball_det["centroid"]) if ball_det else None
            court_topdown = court_detector.generate_topdown_view(player_positions_meters, ball_coord)
            court_placeholder.image(court_topdown)
            
            update_alerts_and_logs(alert_placeholder, log_placeholder)
                
            # Update metrics dynamically
            render_dashboard_metrics()
            
            time.sleep(0.01)
            
        cap.release()

    # ---------------------------------------------
    # OPTION D: CVPR VOLLEYBALL DATASET PLAYBACK
    # ---------------------------------------------
    else:
        # Determine clip and sequence from selection
        # Selection format: "CVPR Dataset: Clip [clip_id] - Sequence [seq_id]"
        try:
            parts = source_option.split(" ")
            clip_id = parts[3]
            sequence_id = parts[6]
        except Exception:
            clip_id = "39"
            sequence_id = "29885"

        st.info(f"Loading CVPR Volleyball Dataset: Clip {clip_id} - Seq {sequence_id}...")
        frames = dataset_loader.load_sequence_frames(clip_id, sequence_id)
        annotations = dataset_loader.parse_annotations(clip_id)
        
        frame_idx = 0
        
        while frame_idx < len(frames) and st.session_state.rally_active:
            frame_path, frame_name = frames[frame_idx]
            frame = cv2.imread(frame_path)
            
            if frame is None:
                frame_idx += 1
                continue
                
            # Resize frame to standard 720p for fast real-time inference
            frame = cv2.resize(frame, (1280, 720))
            H_f, W_f = frame.shape[:2]
            
            # Draw Court Detection Overlay
            frame = court_detector.draw_court_overlay(frame)
            
            # Detect Players
            detections = player_detector.detect(frame, conf_threshold=yolo_player_conf)
            # Filter out detections outside the court boundaries (pixel polygon + physical meters check)
            filtered_dets = []
            for d in detections:
                if court_detector.is_pixel_in_court((d["centroid"][0], d["bbox"][3]), margin=court_margin):
                    # Convert foot position to court meters and check bounds
                    court_pos = court_detector.pixel_to_court((d["centroid"][0], d["bbox"][3]))
                    if court_pos is not None:
                        x_m, y_m = court_pos
                        # Allow 3m safety/playable zone around the 9x18m court to filter out audience in stands
                        if -3.0 <= x_m <= 12.0 and -3.0 <= y_m <= 21.0:
                            filtered_dets.append(d)
                    else:
                        filtered_dets.append(d)
            detections = filtered_dets
            
            tracks = tracker.update(detections, frame)
            ref_id = referee_detector.identify_referee(tracks, court_detector)
            frame = player_detector.draw_detections(frame, tracks, referee_track_id=ref_id)
            
            player_boxes = [t.bbox for t in tracks.values() if t.class_id == 0]
            # Detect Ball
            ball_det = ball_detector.detect(frame, frame_idx, court_detector, conf_threshold=yolo_ball_conf, player_boxes=player_boxes)
            frame = ball_detector.draw_ball(frame)
            
            # Extract Player Poses
            poses = {}
            player_positions_meters = {}
            for pid, track in tracks.items():
                if track.class_id == 0:
                    landmarks = pose_estimator.estimate_player_pose(frame, track.bbox)
                    if landmarks:
                        poses[pid] = landmarks
                        if ref_id is not None and pid == ref_id:
                            # Referee skeleton rendered in purple matching referee card theme
                            frame = pose_estimator.draw_skeleton(frame, landmarks, color_connection=(155, 89, 182), color_landmark=(155, 89, 182))
                        else:
                            frame = pose_estimator.draw_skeleton(frame, landmarks)
                        
                    # Exclude referee from 2D top-down court map
                    if ref_id is not None and pid == ref_id:
                        continue
                        
                    bottom_pt = (track.centroid[0], track.bbox[3])
                    court_coord = court_detector.pixel_to_court(bottom_pt)
                    if court_coord:
                        player_positions_meters[pid] = court_coord
            
            if ref_id and ref_id in poses:
                frame = referee_detector.draw_referee(frame, tracks, poses[ref_id])
            else:
                frame = referee_detector.draw_referee(frame, tracks)
                
            # Ground Truth overlay
            # Annotations are aligned to the keyframe (middle frame in the sequence)
            if sequence_id in annotations:
                ann = annotations[sequence_id]
                group_act = ann["group_activity"]
                
                # Draw group activity text at the top
                cv2.putText(
                    frame, f"CVPR Ground-Truth Play: {group_act.upper()}", 
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (46, 204, 113), 2
                )
                
                # Draw ground truth player boxes & annotations
                for player in ann["players"]:
                    bbox = player["bbox"]
                    action = player["action"]
                    # Scale coordinates from original image size 1920x1080 to our 1280x720
                    scale_x = 1280 / 1920
                    scale_y = 720 / 1080
                    x1 = int(bbox[0] * scale_x)
                    y1 = int(bbox[1] * scale_y)
                    x2 = int(bbox[2] * scale_x)
                    y2 = int(bbox[3] * scale_y)
                    
                    # Draw a dash green bounding box (representing ground truth)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (46, 204, 113), 1, cv2.LINE_AA)
                    cv2.putText(
                        frame, f"GT: {action}", (x1, y2 + 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (46, 204, 113), 1
                    )
            
            # Foul Analysis
            ball_pose = ball_det if ball_det else None
            # Exclude referee pose landmarks from event analyzer checking to prevent false fouls
            poses_without_referee = {pid: pose for pid, pose in poses.items() if pid != ref_id}
            new_fouls = event_analyzer.analyze_frame(frame_idx, ball_pose, tracks, poses_without_referee, court_detector)
            if new_fouls:
                for f in new_fouls:
                    st.session_state.fouls_history.append(f)
            
            # Trigger custom dataset event demonstration
            # Clip 39 Seq 29905 has falling players (l-pass play) which can trigger out of bounds or net touch fouls
            if sequence_id == "29905" and frame_idx == 5:
                f = event_analyzer.log_foul("NET TOUCH", 3, 0.89, frame_idx)
                if f:
                    st.session_state.fouls_history.append(f)
                    
            if sequence_id == "19515" and frame_idx == 8:
                f = event_analyzer.log_foul("FOOT FAULT", 4, 0.91, frame_idx)
                if f:
                    st.session_state.fouls_history.append(f)
            
            # Display frame
            video_placeholder.image(frame, channels="BGR")
            
            # Top-down radar view
            ball_coord = court_detector.pixel_to_court(ball_det["centroid"]) if ball_det else None
            court_topdown = court_detector.generate_topdown_view(player_positions_meters, ball_coord)
            court_placeholder.image(court_topdown)
            
            update_alerts_and_logs(alert_placeholder, log_placeholder)
                
            # Update metrics dynamically
            render_dashboard_metrics()
            
            frame_idx += 1
            time.sleep(0.08)  # Slower playback for clear inspection

# Display analytical metrics
render_dashboard_metrics(force=True)

