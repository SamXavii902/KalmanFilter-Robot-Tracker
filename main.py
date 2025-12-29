import cv2
import numpy as np
import math
import sys
import matplotlib.pyplot as plt
from collections import deque
from ultralytics import YOLO  # For Automatic Detection

# ==============================================================================
# 1. HELPER CLASSES & FUNCTIONS
# ==============================================================================

def create_tracker():
    """Factory to create CSRT tracker based on OpenCV version."""
    if hasattr(cv2, 'TrackerCSRT_create'): return cv2.TrackerCSRT_create()
    if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'): return cv2.legacy.TrackerCSRT_create()
    try: return cv2.TrackerCSRT.create()
    except AttributeError: 
        print("Error: CSRT Tracker not found. Install opencv-contrib-python")
        sys.exit(1)

def get_orientation_from_velocity(current_pos, prev_pos):
    """Calculates angle based on movement vector."""
    dx = current_pos[0] - prev_pos[0]
    dy = current_pos[1] - prev_pos[1]
    if (dx**2 + dy**2) < 25.0: return None # Too slow to determine angle
    return math.atan2(dy, dx)

class BoxSmoother:
    """Exponential Moving Average (EMA) to prevent bounding box jitter."""
    def __init__(self, alpha=0.6):
        self.box = None
        self.alpha = alpha 

    def update(self, new_box):
        if self.box is None:
            self.box = new_box
            return new_box
        sx, sy, sw, sh = self.box
        nx, ny, nw, nh = new_box
        sx = sx * (1 - self.alpha) + nx * self.alpha
        sy = sy * (1 - self.alpha) + ny * self.alpha
        sw = sw * (1 - self.alpha) + nw * self.alpha
        sh = sh * (1 - self.alpha) + nh * self.alpha
        self.box = (sx, sy, sw, sh)
        return (int(sx), int(sy), int(sw), int(sh))

class SmartObjectLearner:
    """Analyzes object color/structure to improve segmentation."""
    def __init__(self):
        self.mode = "UNKNOWN"
        self.object_hist = None

    def learn_object(self, frame, bbox):
        x, y, w, h = [int(v) for v in bbox]
        # Safety check for image bounds
        h_img, w_img = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(w, w_img-x), min(h, h_img-y)
        
        roi = frame[y:y+h, x:x+w]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        saturation = hsv_roi[:, :, 1]
        mean_sat = np.mean(saturation)
        
        if mean_sat > 30: 
            self.mode = "COLOR"
            mask = cv2.inRange(hsv_roi, np.array([0, 30, 30]), np.array([180, 255, 255]))
            self.object_hist = cv2.calcHist([hsv_roi], [0, 1], mask, [180, 256], [0, 180, 0, 256])
            cv2.normalize(self.object_hist, self.object_hist, 0, 255, cv2.NORM_MINMAX)
        else:
            self.mode = "STRUCTURE"

    def get_elastic_box(self, frame, tracker_box):
        # Simply returns tracker box if unknown, can be expanded for mask-based correction
        return tracker_box

# ==============================================================================
# 2. ADVANCED ROBUST EKF (With Gating & Adaptive R)
# ==============================================================================

class AdvancedRobustEKF:
    def __init__(self, dt, start_state):
        self.dt = dt
        # State: [x, y, psi, v, omega]
        self.x = np.array(start_state, dtype=float).reshape(5, 1)
        self.P = np.eye(5) * 100.0
        
        # Tuning: Base parameters
        self.base_Q = np.diag([1.0, 1.0, 0.1, 2.0, 0.5]) 
        self.Q = self.base_Q.copy()
        
        # Base Measurement Noise (Position X, Y, Angle)
        self.base_R = np.diag([10.0, 10.0, 0.1]) 
        self.R = self.base_R.copy()
        
        self.H = np.array([[1, 0, 0, 0, 0], 
                           [0, 1, 0, 0, 0], 
                           [0, 0, 1, 0, 0]])
        
        # Gating Threshold (Chi-square value for 3 degrees of freedom, 95% conf)
        self.GATE_THRESHOLD = 9.0 # Slightly loose to allow turns

    def predict(self):
        # --- Standard CTRV / nonlinear prediction ---
        x, y, psi, v, omega = self.x.flatten()
        dt = self.dt
        
        # Avoid division by zero in Jacobian
        if abs(omega) < 0.001:
            new_x = x + v * np.cos(psi) * dt
            new_y = y + v * np.sin(psi) * dt
        else:
            new_x = x + (v/omega) * (np.sin(psi + omega*dt) - np.sin(psi))
            new_y = y + (v/omega) * (-np.cos(psi + omega*dt) + np.cos(psi))
            
        new_psi = psi + omega * dt
        
        self.x = np.array([[new_x], [new_y], [new_psi], [v], [omega]])
        
        # Jacobian F (Linearized motion model)
        F = np.eye(5)
        F[0, 2] = -v * np.sin(psi) * dt
        F[0, 3] = np.cos(psi) * dt
        F[1, 2] = v * np.cos(psi) * dt
        F[1, 3] = np.sin(psi) * dt
        F[2, 4] = dt
        
        self.P = F @ self.P @ F.T + self.Q
        return self.x

    def update(self, z, confidence_score=1.0):
        """
        z: Measurement vector [x, y, psi]
        confidence_score: 0.0 to 1.0 (from YOLO/Tracker)
        """
        z = z.reshape(3, 1)
        
        # 1. ADAPTIVE R: Scale noise inversely to confidence
        # Low confidence = High R (Don't trust it)
        scaler = 1.0 / (confidence_score + 0.001) 
        scaler = min(scaler, 5.0) # Cap the uncertainty multiplier
        self.R = self.base_R * scaler

        # 2. INNOVATION (Residual)
        y_residual = z - (self.H @ self.x)
        y_residual[2, 0] = (y_residual[2, 0] + np.pi) % (2 * np.pi) - np.pi # Normalize Angle

        # 3. MAHALANOBIS GATING (Outlier Rejection)
        S = self.H @ self.P @ self.H.T + self.R
        try:
            S_inv = np.linalg.inv(S)
        except:
            return self.x, False # Singular matrix

        mahalanobis_dist = y_residual.T @ S_inv @ y_residual
        
        # REJECT if distance is too high (GLITCH DETECTION)
        if mahalanobis_dist > self.GATE_THRESHOLD:
            # Trust prediction 100%, ignore measurement
            return self.x, False 

        # 4. STANDARD UPDATE
        K = self.P @ self.H.T @ S_inv
        self.x = self.x + K @ y_residual
        self.P = (np.eye(5) - K @ self.H) @ self.P
        
        # Pump energy into P if error is large (Catch-up mechanism)
        if np.linalg.norm(y_residual[:2]) > 15.0:
            self.P += self.base_Q * 2.0 
            
        return self.x, True

# ==============================================================================
# 3. VIRTUAL CONTROLLER
# ==============================================================================

class VirtualDrone:
    def __init__(self, start_x, start_y, dt):
        self.x = start_x
        self.y = start_y
        self.theta = 0.0
        self.dt = dt
        self.path = deque(maxlen=100) 

    def update_control(self, target_x, target_y):
        dx = target_x - self.x
        dy = target_y - self.y
        dist_error = math.sqrt(dx**2 + dy**2)
        target_angle = math.atan2(dy, dx)
        angle_error = target_angle - self.theta
        angle_error = (angle_error + np.pi) % (2 * np.pi) - np.pi
        
        # Proportional Controller
        Kv, Kw = 3.0, 5.0
        if dist_error > 10: 
            v_cmd = Kv * dist_error
            omega_cmd = Kw * angle_error
        else:
            v_cmd, omega_cmd = 0, 0 
            
        v_cmd = min(v_cmd, 400.0) # Speed limit
        
        self.x += v_cmd * math.cos(self.theta) * self.dt
        self.y += v_cmd * math.sin(self.theta) * self.dt
        self.theta += omega_cmd * self.dt
        self.path.append((int(self.x), int(self.y)))
        return v_cmd, omega_cmd, dist_error

# ==============================================================================
# 4. PLOTTING & MAIN
# ==============================================================================

def generate_report_plots(data_log):
    print("\n" + "="*40)
    print(" GENERATING PERFORMANCE REPORT ")
    print("="*40)

    errors = np.array(data_log['error'])
    times = np.array(data_log['time'])
    rmse = np.sqrt(np.mean(errors**2))
    success_rate = (np.sum(errors < 50) / len(errors)) * 100 if len(errors) > 0 else 0
    
    print(f"[-] Total Frames: {len(errors)}")
    print(f"[-] RMSE: {rmse:.2f} pixels")
    print(f"[-] Success Rate: {success_rate:.1f}%")
    print("="*40 + "\n")

    plt.figure(figsize=(10, 6))
    plt.plot(data_log['target_x'], data_log['target_y'], 'g--', label='Target (EKF)', linewidth=2)
    plt.plot(data_log['drone_x'], data_log['drone_y'], 'r-', label='Follower (Drone)', linewidth=2)
    plt.title(f'Trajectory Tracking (RMSE: {rmse:.2f} px)')
    plt.xlabel('X (px)')
    plt.ylabel('Y (px)')
    plt.legend()
    plt.grid(True, linestyle='--')
    plt.gca().invert_yaxis()
    plt.savefig('Final_Trajectory.png')
    
    plt.figure(figsize=(10, 5))
    plt.plot(times, errors, 'b-', linewidth=2)
    plt.title('Tracking Error')
    plt.xlabel('Time (s)')
    plt.ylabel('Error (px)')
    plt.grid(True)
    plt.savefig('Final_Error.png')
    
    print("Plots saved. Showing graphs...")
    plt.show()

def main():
    VIDEO_PATH = '142898-781314377.mp4'  # <--- SET YOUR VIDEO FILE HERE
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open {VIDEO_PATH}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps): video_fps = 30
    
    MAX_W, MAX_H = 1280, 800
    cv2.namedWindow('Advanced Tracking', cv2.WINDOW_AUTOSIZE)

    ret, frame = cap.read()
    if not ret: return

    # Resize
    h, w = frame.shape[:2]
    scale = min(MAX_W/w, MAX_H/h)
    if scale < 1.0: frame = cv2.resize(frame, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

    # --- AUTO DETECTION (YOLOv8) ---
    print("[INIT] Loading YOLOv8...")
    try:
        model = YOLO("yolov8n.pt") 
        results = model(frame, verbose=False)
        detected_roi = None
        # Classes: 0=person, 2=car, 7=truck
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) in [0, 2, 7] and float(box.conf[0]) > 0.4:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    detected_roi = (int(x1), int(y1), int(x2-x1), int(y2-y1))
                    break 
        
        if detected_roi:
            print(f"[INIT] Auto-Detected: {detected_roi}")
            roi = detected_roi
        else:
            print("[WARN] Auto-detect failed. Select manually.")
            roi = cv2.selectROI('Advanced Tracking', frame, showCrosshair=True, fromCenter=False)
    except Exception as e:
        print(f"[ERR] {e}. Select manually.")
        roi = cv2.selectROI('Advanced Tracking', frame, showCrosshair=True, fromCenter=False)

    # Init Modules
    tracker = create_tracker()
    tracker.init(frame, roi)
    
    learner = SmartObjectLearner()
    learner.learn_object(frame, roi)
    
    smoother = BoxSmoother(alpha=0.6)
    
    cx, cy = roi[0] + roi[2]/2, roi[1] + roi[3]/2
    # USE ADVANCED EKF HERE
    ekf = AdvancedRobustEKF(1.0/video_fps, [cx, cy, 0, 0, 0])
    prev_meas = (cx, cy)
    
    drone = VirtualDrone(50, 50, 1.0/video_fps)
    data_log = {'time':[], 'target_x':[], 'target_y':[], 'drone_x':[], 'drone_y':[], 'error':[]}
    frame_count = 0

    print("Running... Press 'q' to stop.")

    while True:
        start_t = cv2.getTickCount()
        ret, frame = cap.read()
        if not ret: break
        
        if scale < 1.0: frame = cv2.resize(frame, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        
        # 1. Tracker Update
        success, box = tracker.update(frame)
        
        # 2. Smooth & Correct
        raw_box = learner.get_elastic_box(frame, box if success else (0,0,0,0))
        final_box = smoother.update(raw_box)
        
        detected = (final_box[2] > 0 and final_box[3] > 0)
        meas_x = final_box[0] + final_box[2]/2
        meas_y = final_box[1] + final_box[3]/2
        
        # 3. EKF Predict
        predicted = ekf.predict()
        
        # 4. EKF Update (With Gating)
        accepted = False
        if detected:
            psi = get_orientation_from_velocity((meas_x, meas_y), prev_meas)
            if psi is None: psi = predicted[2, 0]
            
            # Confidence estimation (Simple wrapper for CSRT)
            conf = 0.9 if success else 0.4
            
            _, accepted = ekf.update(np.array([meas_x, meas_y, psi]), confidence_score=conf)
            if accepted: prev_meas = (meas_x, meas_y)
            
        target_state = ekf.x.flatten()

        # 5. Control
        drone.update_control(target_state[0], target_state[1])
        error = math.sqrt((target_state[0]-drone.x)**2 + (target_state[1]-drone.y)**2)

        # 6. Log
        data_log['time'].append(frame_count/video_fps)
        data_log['target_x'].append(target_state[0])
        data_log['target_y'].append(target_state[1])
        data_log['drone_x'].append(drone.x)
        data_log['drone_y'].append(drone.y)
        data_log['error'].append(error)
        frame_count += 1

        # 7. Viz
        if detected:
            color = (0, 255, 0) if accepted else (0, 0, 255) # Green=Accepted, Red=Rejected
            label = "LOCKED" if accepted else "OUTLIER"
            cv2.rectangle(frame, (int(final_box[0]), int(final_box[1])), 
                          (int(final_box[0]+final_box[2]), int(final_box[1]+final_box[3])), color, 2)
            cv2.putText(frame, label, (int(final_box[0]), int(final_box[1]-10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw Drone
        cv2.circle(frame, (int(drone.x), int(drone.y)), 8, (0, 255, 255), -1)
        cv2.line(frame, (int(drone.x), int(drone.y)), (int(target_state[0]), int(target_state[1])), (255, 255, 0), 1)

        cv2.imshow('Advanced Tracking', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    generate_report_plots(data_log)

if __name__ == "__main__":
    main()
