"""
Volleyball Event Analyzer and Foul Classification Engine.
Maintains state machines to detect:
1. Out of Bounds (ball landing)
2. Double Hit (consecutive player touches)
3. Net Touch (wrist crossing net line under strict physical and temporal conditions)
4. Foot Fault (ankle crossing serving line at serve moment)
5. Four Hits (exceeding 3 touches per team)
"""
import time
import numpy as np

class EventAnalyzer:
    def __init__(self):
        # Active foul logs
        self.fouls_logged = []
        
        # Game State
        self.last_contact_player_id = None
        self.last_contact_frame = 0
        self.last_contact_action = None
        self.touches_since_net_cross = []  # List of player_ids
        self.last_ball_side = None  # 'A' (Y < 9.0) or 'B' (Y >= 9.0)
        self.team_touch_count = 0
        self.is_serving_state = True
        self.ball_trajectory = []  # List of (x, y, frame_idx, confidence)
        self.last_contact_team = None  # 'A' or 'B'
        
        # Net Touch Stateful Trackers
        self.net_intersection_frames = {}  # pid -> consecutive frames intersecting net
        self.last_player_y = {}            # pid -> last Y court coordinate
        self.net_touch_votes = []          # sliding window of last 5 frames: [ {pid: bool} ]
        
        # Debounce states to prevent repeated logging of the same foul within short timeframes
        self.last_foul_times = {
            "OUT OF BOUNDS": 0,
            "DOUBLE HIT": 0,
            "NET TOUCH": 0,
            "FOOT FAULT": 0,
            "FOUR HITS": 0
        }

    def log_foul(self, foul_type, player_id, confidence, frame_idx):
        """
        Record a detected foul with a debounce mechanism (max once per 2 seconds).
        """
        now = time.time()
        # Convert frame index to video timestamp (assuming 30fps)
        secs = frame_idx // 30
        mins = secs // 60
        secs = secs % 60
        timestamp = f"{mins:02d}:{secs:02d}"

        # 2-second debounce
        if now - self.last_foul_times[foul_type] > 2.0:
            foul = {
                "type": foul_type,
                "player_id": f"ID_{player_id}" if player_id else "UNKNOWN",
                "confidence": int(confidence * 100),
                "timestamp": timestamp,
                "system_time": now
            }
            self.fouls_logged.append(foul)
            self.last_foul_times[foul_type] = now
            return foul
        return None

    def analyze_frame(self, frame_idx, ball_det, tracks, poses, court_detector):
        """
        Processes detections frame-by-frame.
        ball_det: {'centroid': (bx, by), 'confidence': float, ...}
        tracks: dict of player_id -> Track
        poses: dict of player_id -> Pose landmarks dict
        court_detector: CourtDetector instance
        """
        if court_detector is None or court_detector.homography_matrix is None:
            return None

        detected_fouls = []

        # Store ball position in trajectory with confidence
        if ball_det:
            bx, by = ball_det["centroid"]
            b_conf = ball_det.get("confidence", 0.0)
            self.ball_trajectory.append((bx, by, frame_idx, b_conf))
            if len(self.ball_trajectory) > 30:
                self.ball_trajectory.pop(0)

        # Check if any player is currently performing a "service" action to activate serving state
        for pid, track in tracks.items():
            if hasattr(track, 'action') and track.action == 'service':
                self.is_serving_state = True

        # 1. NET CROSSING AND TEAM TOUCHES
        if ball_det:
            ball_pt = ball_det["centroid"]
            ball_court = court_detector.pixel_to_court(ball_pt)
            if ball_court:
                ball_x, ball_y = ball_court
                current_side = 'A' if ball_y < 9.0 else 'B'

                # Reset team touches on net cross
                if self.last_ball_side is not None and current_side != self.last_ball_side:
                    self.team_touch_count = 0
                    self.touches_since_net_cross = []
                    self.is_serving_state = False  # Rally is actively in play
                    
                self.last_ball_side = current_side

        # 2. CONTACT DETECTION & DOUBLE HIT / FOOT FAULT / FOUR HITS
        contact_player_id = None
        contact_joint = None
        min_dist = float('inf')

        if ball_det and len(poses) > 0:
            ball_xy = np.array(ball_det["centroid"])
            
            # Find the closest player's hand/wrist to the ball
            for pid, landmarks in poses.items():
                track = tracks.get(pid)
                # Stand action reduces contact radius, active actions increase it or confirm it
                has_active_action = hasattr(track, 'action') and track.action in ['attack', 'block', 'reception', 'service', 'setting', 'Defense-Move']
                
                # Active player has a larger contact radius (~50px), standing player has smaller (~30px)
                contact_threshold = 50 if has_active_action else 30
                
                for joint_name in ["left_wrist", "right_wrist"]:
                    if joint_name in landmarks:
                        joint_xy = np.array(landmarks[joint_name][:2])
                        dist = np.linalg.norm(ball_xy - joint_xy)
                        
                        if dist < contact_threshold and dist < min_dist:
                            min_dist = dist
                            contact_player_id = pid
                            contact_joint = joint_name

        if contact_player_id is not None:
            # Prevent double-counting of a single physical contact (e.g. over 10 consecutive frames)
            if contact_player_id != self.last_contact_player_id or (frame_idx - self.last_contact_frame > 10):
                
                # Determine contacting player's team and reset touch count on possession change
                contact_team = None
                track = tracks.get(contact_player_id)
                if track:
                    player_pixel_pt = (track.centroid[0], track.bbox[3])
                    player_court_pt = court_detector.pixel_to_court(player_pixel_pt)
                    if player_court_pt:
                        contact_team = 'A' if player_court_pt[1] < 9.0 else 'B'
                    else:
                        net_p = court_detector.court_to_pixel((0, 9.0))
                        if net_p:
                            contact_team = 'A' if track.centroid[1] < net_p[1] else 'B'
                
                if contact_team is not None and contact_team != self.last_contact_team:
                    self.team_touch_count = 0
                    self.touches_since_net_cross = []
                self.last_contact_team = contact_team

                # Check for Foot Fault during Serve
                if self.is_serving_state:
                    server_pose = poses.get(contact_player_id)
                    if server_pose:
                        # Find server's baseline foot crossing
                        for joint_name in ["left_ankle", "right_ankle"]:
                            if joint_name in server_pose:
                                foot_pt = server_pose[joint_name]
                                foot_court = court_detector.pixel_to_court(foot_pt)
                                if foot_court:
                                    fy = foot_court[1]
                                    # Team A serve baseline is Y=0. Team B serve baseline is Y=18.
                                    # If foot crosses court baseline inside:
                                    is_crossing = (self.last_ball_side == 'A' and fy > 0.05) or (self.last_ball_side == 'B' and fy < 17.95)
                                    if is_crossing:
                                        # Double check pixel distance to baseline to prevent warped homography errors
                                        baseline_p1 = court_detector.court_to_pixel((0, 0) if self.last_ball_side == 'A' else (0, 18))
                                        baseline_p2 = court_detector.court_to_pixel((9.0, 0) if self.last_ball_side == 'A' else (9.0, 18))
                                        
                                        is_fault = False
                                        # If clearly inside the court (e.g. >30cm inside), it is a fault regardless of pixel dist
                                        if (self.last_ball_side == 'A' and fy > 0.3) or (self.last_ball_side == 'B' and fy < 17.7):
                                            is_fault = True
                                        elif baseline_p1 and baseline_p2:
                                            p = np.array(foot_pt, dtype=np.float32)
                                            a = np.array(baseline_p1, dtype=np.float32)
                                            b = np.array(baseline_p2, dtype=np.float32)
                                            ab = b - a
                                            ap = p - a
                                            ab_len_sq = np.sum(ab**2)
                                            pixel_dist = np.linalg.norm(p - (a + np.clip(np.dot(ap, ab) / ab_len_sq, 0.0, 1.0) * ab)) if ab_len_sq > 0 else np.linalg.norm(p - a)
                                            if pixel_dist < 60:
                                                is_fault = True
                                                
                                        if is_fault:
                                            f = self.log_foul("FOOT FAULT", contact_player_id, 0.89, frame_idx)
                                            if f:
                                                detected_fouls.append(f)

                # Check for Double Hit (same player contacts ball twice consecutively)
                track = tracks.get(contact_player_id)
                current_action = track.action if hasattr(track, 'action') else None
                if contact_player_id == self.last_contact_player_id and (frame_idx - self.last_contact_frame < 40):
                    is_block = (current_action == 'block') or (self.last_contact_action == 'block')
                    if not is_block:
                        f = self.log_foul("DOUBLE HIT", contact_player_id, 0.94, frame_idx)
                        if f:
                            detected_fouls.append(f)

                # Track team touches for Four Hits
                if current_action != 'block':
                    self.team_touch_count += 1
                    self.touches_since_net_cross.append(contact_player_id)
                    if self.team_touch_count > 3:
                        f = self.log_foul("FOUR HITS", contact_player_id, 0.91, frame_idx)
                        if f:
                            detected_fouls.append(f)

                # Update contact state
                self.last_contact_player_id = contact_player_id
                self.last_contact_frame = frame_idx
                self.last_contact_action = current_action

        # 3. STRICT REDESIGNED NET TOUCH DETECTION
        # Find closest player to the net Y=9.0 plane among all active tracks
        closest_pid = None
        min_net_dist = float('inf')
        for tid, track in tracks.items():
            if track.class_id == 0:  # player
                player_pixel_pt = (track.centroid[0], track.bbox[3])
                player_court_pt = court_detector.pixel_to_court(player_pixel_pt)
                if player_court_pt:
                    dist_to_net = abs(player_court_pt[1] - 9.0)
                    if dist_to_net < min_net_dist:
                        min_net_dist = dist_to_net
                        closest_pid = tid

        # Check conditions frame-by-frame for voting
        foul_votes_this_frame = {}

        for pid, landmarks in poses.items():
            track = tracks.get(pid)
            if not track or track.class_id != 0:
                continue

            # Get player position and side
            player_pixel_pt = (track.centroid[0], track.bbox[3])
            player_court_pt = court_detector.pixel_to_court(player_pixel_pt)
            if not player_court_pt:
                continue
            curr_y = player_court_pt[1]

            # Condition 4: Volleyball currently in play (rally active, ball not lost)
            ball_in_play = False
            ball_conf = 0.0
            if len(self.ball_trajectory) > 0:
                # Ball detected recently (within last 5 frames)
                last_ball = self.ball_trajectory[-1]
                if (frame_idx - last_ball[2]) < 5:
                    ball_in_play = True
                    ball_conf = last_ball[3]

            # Condition 5: Movement is directed toward the net
            prev_y = self.last_player_y.get(pid)
            self.last_player_y[pid] = curr_y
            is_moving_to_net = False
            if prev_y is not None:
                if curr_y < 9.0 and curr_y > prev_y + 0.005:  # Team A moving towards net
                    is_moving_to_net = True
                elif curr_y > 9.0 and curr_y < prev_y - 0.005:  # Team B moving towards net
                    is_moving_to_net = True
            else:
                is_moving_to_net = True  # initial frame fallback

            # Condition 3: Hand belongs to player closest to the net
            is_closest = (pid == closest_pid)

            # Check individual joint intersections (wrist/forearm/elbow)
            intersects_net = False
            hand_crosses_plane = False
            highest_hand_conf = 0.0

            for joint_name in ["left_wrist", "right_wrist", "left_elbow", "right_elbow"]:
                if joint_name in landmarks:
                    joint_pt = landmarks[joint_name]
                    joint_court = court_detector.pixel_to_court(joint_pt)
                    
                    if joint_court:
                        jx, jy = joint_court
                        joint_conf = landmarks.get(joint_name + "_confidence", 1.0)
                        
                        # Condition 1: Hand/wrist intersects net plane
                        # Court space intersection: Y ~ 9.0m
                        if 8.85 < jy < 9.15 and (0 <= jx <= 9.0):
                            # Double check in pixel space to confirm physical proximity
                            net_p1 = court_detector.court_to_pixel((0, 9.0))
                            net_p2 = court_detector.court_to_pixel((9.0, 9.0))
                            if net_p1 and net_p2:
                                p = np.array(joint_pt, dtype=np.float32)
                                a = np.array(net_p1, dtype=np.float32)
                                b = np.array(net_p2, dtype=np.float32)
                                ab = b - a
                                ap = p - a
                                ab_len_sq = np.sum(ab**2)
                                pixel_dist = np.linalg.norm(p - (a + np.clip(np.dot(ap, ab) / ab_len_sq, 0.0, 1.0) * ab)) if ab_len_sq > 0 else np.linalg.norm(p - a)
                                
                                if pixel_dist < 60:
                                    intersects_net = True
                                    highest_hand_conf = max(highest_hand_conf, joint_conf)
                                    
                        # Condition 6: Hand crosses net plane Y=9.0
                        if curr_y < 9.0 and jy > 9.0:
                            hand_crosses_plane = True
                        elif curr_y > 9.0 and jy < 9.0:
                            hand_crosses_plane = True

            # Track Condition 2: Intersection duration counter
            if intersects_net:
                self.net_intersection_frames[pid] = self.net_intersection_frames.get(pid, 0) + 1
            else:
                self.net_intersection_frames[pid] = 0

            duration_ok = (self.net_intersection_frames.get(pid, 0) >= 3)

            # Confidence check checks
            # Player > 0.75, Hand > 0.75, Net > 0.80, Ball > 0.50
            player_conf = track.confidence if hasattr(track, 'confidence') else 1.0
            net_conf = 1.0  # Mathematically projected line is 100% confident
            
            conf_ok = (player_conf > 0.75 and highest_hand_conf > 0.75 and net_conf > 0.80 and ball_conf > 0.50)

            # Verify all conditions for frame vote
            foul_vote = (
                intersects_net and         # Condition 1
                duration_ok and            # Condition 2
                is_closest and             # Condition 3
                ball_in_play and           # Condition 4
                is_moving_to_net and       # Condition 5
                hand_crosses_plane and     # Condition 6 (crosses net plane)
                conf_ok                    # Confidence thresholds
            )
            
            foul_votes_this_frame[pid] = foul_vote

        # Append to sliding window
        self.net_touch_votes.append(foul_votes_this_frame)
        if len(self.net_touch_votes) > 5:
            self.net_touch_votes.pop(0)

        # Majority voting (at least 3 of last 5 frames must confirm the foul)
        for pid in poses.keys():
            track = tracks.get(pid)
            if not track or track.class_id != 0:
                continue
            
            votes = sum(1 for f_votes in self.net_touch_votes if f_votes.get(pid, False))
            if votes >= 3:
                # Trigger the Net Touch foul!
                f = self.log_foul("NET TOUCH", pid, 0.92, frame_idx)
                if f:
                    detected_fouls.append(f)

        # 4. OUT OF BOUNDS DETECTION (bounces)
        if len(self.ball_trajectory) >= 5:
            pts = self.ball_trajectory[-5:]
            y_coords = [p[1] for p in pts]
            x_coords = [p[0] for p in pts]
            f_indices = [p[2] for p in pts]
            
            # Check for local maximum bounce peak in pixel Y coordinates
            if (y_coords[2] > y_coords[1] and y_coords[2] > y_coords[3] and
                y_coords[2] >= y_coords[0] and y_coords[2] >= y_coords[4]):
                
                court_corners = court_detector.src_corners
                if court_corners is not None and len(court_corners) == 4:
                    court_min_y = min(pt[1] for pt in court_corners)
                    court_max_y = max(pt[1] for pt in court_corners)
                    
                    if (court_min_y - 80) < y_coords[2] < (court_max_y + 120):
                        time_since_contact = abs(f_indices[2] - self.last_contact_frame)
                        if time_since_contact > 5:
                            landing_court_pt = court_detector.pixel_to_court((x_coords[2], y_coords[2]))
                            if landing_court_pt:
                                is_in = court_detector.is_in_bounds(landing_court_pt)
                                if not is_in:
                                    f = self.log_foul("OUT OF BOUNDS", None, 0.96, f_indices[2])
                                    if f:
                                        detected_fouls.append(f)

        return detected_fouls

    def trigger_mock_bounds_check(self, ball_court_pos, frame_idx, court_detector):
        """
        Analyzes a landing/bounce coordinate on the court to decide if it's Out of Bounds.
        """
        if court_detector is None:
            return None
        
        is_in = court_detector.is_in_bounds(ball_court_pos)
        if not is_in:
            f = self.log_foul("OUT OF BOUNDS", None, 0.96, frame_idx)
            return f
        return None
