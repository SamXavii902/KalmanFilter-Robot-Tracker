import cv2
import numpy as np
import math
import sys
import matplotlib.pyplot as plt
from collections import deque

# --- HELPER: Handle OpenCV Versions for CSRT ---
def create_tracker():
    if hasattr(cv2, 'TrackerCSRT_create'): return cv2.TrackerCSRT_create()
    if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'): return cv2.legacy.TrackerCSRT_create()
    try: return cv2.TrackerCSRT.create()
    except AttributeError: pass
    print("Error: Please pip install opencv-contrib-python")
    sys.exit(1)

# --- CLASS 1: HYBRID FUZZY-ADAPTIVE EKF ---
class HybridFuzzyEKF:
    def __init__(self, dt, start_state):
        self.dt = dt
        self.x = np.array(start_state, dtype=float).reshape(5, 1)
        self.P = np.eye(5) * 100.0
        self.base_Q = np.diag([1.0, 1.0, 0.1, 2.0, 0.5]) 
        self.Q = self.base_Q.copy() 
        self.R = np.diag([10.0, 10.0, 0.1]) 
        self.H = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]])

    def fuzzy_adaptation(self, innovation):
        error_mag = np.linalg.norm(innovation[:2])
        alpha = 1.0 
        if error_mag < 10.0: alpha = 1.0     
        elif error_mag < 40.0: alpha = 5.0     
        else: alpha = 25.0    
        self.Q = self.base_Q * alpha
        return alpha

    def predict(self):
        x, y, psi, v, omega = self.x.flatten()
        dt = self.dt
        new_x = x + v * np.cos(psi) * dt
        new_y = y + v * np.sin(psi) * dt
        new_psi = psi + omega * dt
        self.x = np.array([[new_x], [new_y], [new_psi], [v], [omega]])
        F = np.eye(5)
        F[0, 2] = -v * np.sin(psi) * dt
        F[0, 3] = np.cos(psi) * dt
        F[1, 2] = v * np.cos(psi) * dt
        F[1, 3] = np.sin(psi) * dt
        F[2, 4] = dt
        self.P = F @ self.P @ F.T + self.Q
        return self.x

    def update(self, z):
        z = z.reshape(3, 1)
        y_residual = z - (self.H @ self.x)
        y_residual[2, 0] = (y_residual[2, 0] + np.pi) % (2 * np.pi) - np.pi
        adapt_factor = self.fuzzy_adaptation(y_residual)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_residual
        self.P = (np.eye(5) - K @ self.H) @ self.P
        return self.x, adapt_factor

# --- CLASS 2: VIRTUAL DRONE CONTROLLER ---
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
        Kv, Kw = 2.5, 4.0
        if dist_error > 10: 
            v_cmd = Kv * dist_error
            omega_cmd = Kw * angle_error
        else:
            v_cmd, omega_cmd = 0, 0 
        v_cmd = min(v_cmd, 350.0)
        self.x += v_cmd * math.cos(self.theta) * self.dt
        self.y += v_cmd * math.sin(self.theta) * self.dt
        self.theta += omega_cmd * self.dt
        self.path.append((int(self.x), int(self.y)))
        return v_cmd, omega_cmd, dist_error

def get_orientation_from_velocity(current_pos, prev_pos):
    dx = current_pos[0] - prev_pos[0]
    dy = current_pos[1] - prev_pos[1]
    if (dx**2 + dy**2) < 25.0: return None
    return math.atan2(dy, dx)

# --- FAST BLOB CORRECTION (Optimized) ---
def get_blob_correction(frame, tracker_box):
    tx, ty, tw, th = [int(v) for v in tracker_box]
    tracker_center = (tx + tw//2, ty + th//2)
    h_frame, w_frame = frame.shape[:2]
    
    # Pre-process
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
    
    # Smaller kernel for speed
    kernel = np.ones((5, 5), np.uint8) 
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_box = None
    min_dist = float('inf')
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200 or area > (w_frame * h_frame * 0.9): 
            continue 
        
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w//2, y + h//2
        dist = math.sqrt((cx - tracker_center[0])**2 + (cy - tracker_center[1])**2)
        
        if dist < 100 and dist < min_dist:
            min_dist = dist
            best_box = (x, y, w, h)
            
    if best_box: return best_box
    return (tx, ty, tw, th)

def draw_tech_hud(frame, cx, cy, w, h, vel, adapt_factor):
    cx, cy = int(cx), int(cy)
    w, h = int(w), int(h)
    
    if adapt_factor > 10.0: status, color = "HYBRID: AGGRESSIVE", (0, 0, 255)
    elif adapt_factor > 1.0: status, color = "HYBRID: DYNAMIC", (0, 165, 255)
    else: status, color = "HYBRID: STABLE", (0, 255, 255)
    
    l = int(min(w, h) / 4) 
    for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
        x_c, y_c = cx + dx*w//2, cy + dy*h//2
        # Bounds check for drawing
        p1 = (int(x_c), int(y_c))
        p2_h = (int(x_c - dx*l), int(y_c))
        p2_v = (int(x_c), int(y_c - dy*l))
        cv2.line(frame, p1, p2_h, color, 3)
        cv2.line(frame, p1, p2_v, color, 3)
        
    text_y = cy - h//2 - 25
    if text_y < 30: text_y = cy + h//2 + 40
        
    cv2.putText(frame, "TARGET LOCKED", (cx-w//2, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(frame, status, (cx-w//2, text_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    cv2.putText(frame, f"V: {vel:.1f} px/s", (cx+w//2 + 5, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

def generate_report_plots(data_log):
    print("Generating Report Plots...")
    times = data_log['time']
    
    # 1. Trajectory
    plt.figure(figsize=(10, 6))
    plt.plot(data_log['target_x'], data_log['target_y'], 'g--', label='Reference (Robot)', linewidth=2)
    plt.plot(data_log['drone_x'], data_log['drone_y'], 'r-', label='Controlled (Drone)', linewidth=2)
    plt.title('Hybrid Tracking: Reference vs Controlled Trajectory')
    plt.legend()
    plt.grid(True)
    plt.gca().invert_yaxis()
    plt.savefig('Final_Plot_Trajectory.png')
    
    # 2. Error
    plt.figure(figsize=(10, 5))
    plt.plot(times, data_log['error'], 'b-', linewidth=2)
    plt.title('Tracking Error Convergence')
    plt.xlabel('Time (s)')
    plt.ylabel('Error (px)')
    plt.grid(True)
    plt.savefig('Final_Plot_Error.png')
    
    # 3. Adaptation
    plt.figure(figsize=(10, 5))
    plt.plot(times, data_log['adapt'], 'm-', linewidth=2)
    plt.title('Hybrid Fuzzy Adaptation Factor (Alpha)')
    plt.xlabel('Time (s)')
    plt.ylabel('Alpha (Q Multiplier)')
    plt.grid(True)
    plt.savefig('Final_Plot_Adaptation.png')
    
    print("Plots Saved. Close graph window to exit.")
    plt.show()

# --- MAIN LOOP ---
def main():
    VIDEO_PATH = 'robot_video.mp4'
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened(): return

    # FPS handling
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps): video_fps = 30
    target_frame_time = 1000.0 / video_fps 
    
    # ---------------------------------------------------------
    # OPTIMIZATION SETTINGS
    # ---------------------------------------------------------
    # We will process tracking on a smaller frame to boost FPS
    PROCESS_WIDTH = 640  
    
    MAX_W, MAX_H = 1280, 800
    cv2.namedWindow('Hybrid Tracking System', cv2.WINDOW_AUTOSIZE)

    ret, frame = cap.read()
    if not ret: return

    # Calculate scaling for Processing vs Display
    orig_h, orig_w = frame.shape[:2]
    proc_scale = PROCESS_WIDTH / orig_w
    proc_h = int(orig_h * proc_scale)
    
    # Display Scale (to fit screen)
    disp_scale = min(MAX_W/orig_w, MAX_H/orig_h)
    
    # Initial Resizing for Selection
    display_frame = cv2.resize(frame, (int(orig_w*disp_scale), int(orig_h*disp_scale)))
    
    print("Draw box around TARGET ROBOT. Press SPACE.")
    roi_disp = cv2.selectROI('Hybrid Tracking System', display_frame, showCrosshair=True, fromCenter=False)
    
    # Convert ROI from Display Scale -> Processing Scale
    roi_proc = (
        int(roi_disp[0] / disp_scale * proc_scale),
        int(roi_disp[1] / disp_scale * proc_scale),
        int(roi_disp[2] / disp_scale * proc_scale),
        int(roi_disp[3] / disp_scale * proc_scale)
    )
    
    # Init Tracker on Small Frame
    proc_frame = cv2.resize(frame, (PROCESS_WIDTH, proc_h))
    tracker = create_tracker()
    tracker.init(proc_frame, roi_proc)
    
    # Init EKF & Drone in Processing Coordinates
    cx = roi_proc[0] + roi_proc[2]/2
    cy = roi_proc[1] + roi_proc[3]/2
    ekf = HybridFuzzyEKF(1.0/video_fps, [cx, cy, 0, 0, 0])
    prev_meas = (cx, cy)
    drone = VirtualDrone(50, 50, 1.0/video_fps)

    data_log = {'time':[], 'target_x':[], 'target_y':[], 'drone_x':[], 'drone_y':[], 'error':[], 'adapt':[]}
    start_time = 0

    print(f"System Active at {video_fps} FPS. Optimization Enabled.")

    while True:
        start_t = cv2.getTickCount()

        ret, frame = cap.read()
        if not ret: break
        
        # 1. Resize for Processing (This is the SPEED BOOST)
        proc_frame = cv2.resize(frame, (PROCESS_WIDTH, proc_h), interpolation=cv2.INTER_LINEAR)
        
        # 2. Tracker Update (Fast on small frame)
        success, box = tracker.update(proc_frame)
        
        # 3. Blob Correction (Fast on small frame)
        corrected_box = get_blob_correction(proc_frame, box if success else (0,0,0,0))
        
        meas_x, meas_y, meas_w, meas_h = 0, 0, 0, 0
        detected = False
        
        if corrected_box[2] > 0 and corrected_box[3] > 0:
            detected = True
            tx, ty, tw, th = corrected_box
            meas_x, meas_y = tx + tw/2, ty + th/2
            meas_w, meas_h = tw, th
        
        # 4. Hybrid EKF Update
        predicted_target = ekf.predict()
        adapt_factor = 1.0
        
        if detected:
            meas_psi = get_orientation_from_velocity((meas_x, meas_y), prev_meas)
            if meas_psi is None: meas_psi = predicted_target[2, 0]
            _, adapt_factor = ekf.update(np.array([meas_x, meas_y, meas_psi]))
            prev_meas = (meas_x, meas_y)
            
        target_state = ekf.x.flatten()

        # 5. Control Update
        v_ctrl, w_ctrl, dist_error = drone.update_control(target_state[0], target_state[1])

        # 6. Logging (Store raw processing coordinates for clean plots)
        current_t = start_time * (1.0/video_fps)
        data_log['time'].append(current_t)
        data_log['target_x'].append(target_state[0])
        data_log['target_y'].append(target_state[1])
        data_log['drone_x'].append(drone.x)
        data_log['drone_y'].append(drone.y)
        # Scale error for realistic report numbers (convert back to original pixels)
        data_log['error'].append(dist_error / proc_scale) 
        data_log['adapt'].append(adapt_factor)
        start_time += 1

        # 7. Visualization (Scale UP for viewing)
        # We draw on a nice display-sized frame, not the tiny processing one
        display_frame = cv2.resize(frame, (int(orig_w*disp_scale), int(orig_h*disp_scale)))
        
        # Helper to convert Proc Coords -> Display Coords
        def p2d(val): return int(val / proc_scale * disp_scale)
        
        if detected:
            # Scale the box and center
            d_cx, d_cy = p2d(target_state[0]), p2d(target_state[1])
            d_w, d_h = p2d(meas_w), p2d(meas_h)
            draw_tech_hud(display_frame, d_cx, d_cy, d_w, d_h, target_state[3] / proc_scale, adapt_factor)

        # Draw Drone
        d_dx, d_dy = p2d(drone.x), p2d(drone.y)
        dx_d = 20 * math.cos(drone.theta)
        dy_d = 20 * math.sin(drone.theta)
        
        # Simple Circle for Drone (cleaner look)
        cv2.circle(display_frame, (d_dx, d_dy), 10, (0, 0, 255), -1)
        # Heading line
        cv2.line(display_frame, (d_dx, d_dy), (int(d_dx + dx_d*2), int(d_dy + dy_d*2)), (0,0,255), 2)
        
        # Error Line
        if detected:
            cv2.line(display_frame, (d_dx, d_dy), (p2d(target_state[0]), p2d(target_state[1])), (0, 255, 255), 1)

        cv2.imshow('Hybrid Tracking System', display_frame)
        
        # --- DYNAMIC WAIT LOGIC ---
        end_t = cv2.getTickCount()
        processing_time_ms = (end_t - start_t) / cv2.getTickFrequency() * 1000.0
        
        # If we are FAST, wait the remaining time. If SLOW, wait 1ms.
        wait_ms = max(1, int(target_frame_time - processing_time_ms))
        
        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    generate_report_plots(data_log)

if __name__ == "__main__":
    main()