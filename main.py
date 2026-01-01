import cv2
import numpy as np
import math
import sys
import time
import matplotlib.pyplot as plt
from collections import deque

# ==============================================================================
#  1. PERFORMANCE OPTIMIZER (AUTO-TUNING)
# ==============================================================================

class SystemBenchmarker:
    """
    Analyzes computer speed before starting to ensure smooth playback.
    """
    @staticmethod
    def optimize(cap):
        print("\n[BENCHMARK] Analyzing System Performance...")
        ret, frame = cap.read()
        if not ret: return 640 
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        h, w = frame.shape[:2]
        resolutions = [640, 480, 320]
        
        if hasattr(cv2, 'TrackerCSRT_create'): tracker = cv2.TrackerCSRT_create()
        else: tracker = cv2.TrackerCSRT.create()
        
        bbox = (w//2-50, h//2-50, 100, 100)
        
        for res in resolutions:
            scale = res / w
            small_h = int(h * scale)
            small_frame = cv2.resize(frame, (res, small_h))
            
            t0 = cv2.getTickCount()
            tracker.init(small_frame, (int(bbox[0]*scale), int(bbox[1]*scale), 50, 50))
            tracker.update(small_frame)
            t1 = cv2.getTickCount()
            
            time_sec = (t1 - t0) / cv2.getTickFrequency()
            fps_est = 1.0 / time_sec
            print(f"  - Testing Res {res}px: Est. Processing FPS = {fps_est:.1f}")
            
            if fps_est > 45: 
                print(f"[BENCHMARK] Optimal Width: {res}px")
                return res
        return 320

# ==============================================================================
#  2. OPTIMIZED VISUALIZATION ENGINE (THE FIX)
# ==============================================================================

class GlassHUD:
    @staticmethod
    def draw_panel(frame, x, y, w, h, color=(20, 20, 20), alpha=0.6):
        # --- OPTIMIZATION START ---
        # Instead of copying the whole frame, we only slice the ROI.
        # This reduces memory bandwidth usage by ~90%.
        
        h_img, w_img = frame.shape[:2]
        # Clamp coordinates to avoid crashes
        x, y = max(0, x), max(0, y)
        w, h = min(w, w_img-x), min(h, h_img-y)
        
        if w <= 0 or h <= 0: return

        # 1. Slice the Region of Interest
        roi = frame[y:y+h, x:x+w]
        
        # 2. Create a colored block of the same size
        colored_rect = np.full(roi.shape, color, dtype=np.uint8)
        
        # 3. Blend them (Fast operation on small array)
        blended = cv2.addWeighted(roi, 1 - alpha, colored_rect, alpha, 0)
        
        # 4. Paste back
        frame[y:y+h, x:x+w] = blended
        # --- OPTIMIZATION END ---

        # Draw Sci-Fi Border
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 255, 100), 1)
        # Corner accents
        cv2.line(frame, (x, y), (x + 20, y), (0, 255, 255), 2)
        cv2.line(frame, (x + w - 20, y + h), (x + w, y + h), (0, 255, 255), 2)

    @staticmethod
    def draw_target_reticle(frame, cx, cy, w, h, color=(0, 255, 255), pulse_val=0):
        l = int(min(w, h) / 4)
        thickness = 2
        pts = [((cx-w//2, cy-h//2), (1, 1)), ((cx+w//2, cy-h//2), (-1, 1)),
               ((cx-w//2, cy+h//2), (1, -1)), ((cx+w//2, cy+h//2), (-1, -1))]
        
        for (start_x, start_y), (dx, dy) in pts:
            start_x, start_y = int(start_x), int(start_y)
            cv2.line(frame, (start_x, start_y), (int(start_x + dx*l), start_y), color, thickness)
            cv2.line(frame, (start_x, start_y), (start_x, int(start_y + dy*l)), color, thickness)
        
        radius = 4 + int(3 * math.sin(pulse_val * 0.2))
        cv2.circle(frame, (int(cx), int(cy)), radius, (0, 0, 255), -1)

class LivePlotter:
    def __init__(self, max_len=100, y_range=(0, 100), color=(0, 255, 0), title="Data"):
        self.data = deque(maxlen=max_len)
        self.max_len = max_len
        self.min_y, self.max_y = y_range
        self.color = color
        self.title = title

    def update(self, val):
        self.data.append(val)

    def draw(self, frame, x, y, w, h):
        GlassHUD.draw_panel(frame, x, y, w, h, (0, 0, 0), 0.5)
        cv2.putText(frame, self.title, (x + 5, y + 15), cv2.FONT_HERSHEY_PLAIN, 1.0, (200, 200, 200), 1)
        if len(self.data) < 2: return
        
        cv2.line(frame, (x, y + h//2), (x + w, y + h//2), (50, 50, 50), 1)
        points = []
        for i, val in enumerate(self.data):
            px = x + int((i / (self.max_len - 1)) * w)
            clamped = max(self.min_y, min(val, self.max_y))
            norm_y = (clamped - self.min_y) / (self.max_y - self.min_y + 1e-5)
            py = y + h - int(norm_y * h)
            points.append((px, py))
        
        # OPTIMIZATION: Use LINE_4 instead of LINE_AA for speed
        cv2.polylines(frame, [np.array(points)], False, self.color, 1, cv2.LINE_4)
        
        if self.data:
            cv2.putText(frame, f"{self.data[-1]:.1f}", (x + w - 50, y + 15), cv2.FONT_HERSHEY_PLAIN, 1.0, self.color, 1)

# ==============================================================================
#  3. CORE LOGIC (UNCHANGED)
# ==============================================================================

def create_tracker():
    if hasattr(cv2, 'TrackerCSRT_create'): return cv2.TrackerCSRT_create()
    try: return cv2.TrackerCSRT.create()
    except: 
        print("Error: Install opencv-contrib-python")
        sys.exit(1)

class HybridFuzzyEKF:
    def __init__(self, dt, start_state):
        self.dt = dt
        self.x = np.array(start_state, dtype=float).reshape(5, 1)
        self.P = np.eye(5) * 100.0
        self.base_Q = np.diag([1.0, 1.0, 0.1, 2.0, 0.5]) 
        self.Q = self.base_Q.copy() 
        self.R = np.diag([10.0, 10.0, 0.1]) 
        self.H = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]])

    def predict(self):
        x, y, psi, v, omega = self.x.flatten()
        dt = self.dt
        if abs(omega) < 0.001:
            new_x = x + v * np.cos(psi) * dt
            new_y = y + v * np.sin(psi) * dt
        else:
            new_x = x + (v/omega) * (np.sin(psi + omega*dt) - np.sin(psi))
            new_y = y + (v/omega) * (-np.cos(psi + omega*dt) + np.cos(psi))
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
        y_res = z - (self.H @ self.x)
        y_res[2, 0] = (y_res[2, 0] + np.pi) % (2 * np.pi) - np.pi
        error_mag = np.linalg.norm(y_res[:2])
        alpha = 25.0 if error_mag > 40.0 else (5.0 if error_mag > 10.0 else 1.0)
        self.Q = self.base_Q * alpha
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.P = (np.eye(5) - K @ self.H) @ self.P
        return self.x, alpha

    def get_ghost_path(self, steps=25):
        path = []
        temp_x = self.x.copy()
        dt = self.dt
        for _ in range(steps):
            x, y, psi, v, omega = temp_x.flatten()
            nx = x + v * np.cos(psi) * dt
            ny = y + v * np.sin(psi) * dt
            psi += omega * dt
            path.append((int(nx), int(ny)))
            temp_x = np.array([nx, ny, psi, v, omega]).reshape(5,1)
        return path

class VirtualDrone:
    def __init__(self, start_x, start_y, dt):
        self.x, self.y, self.theta = start_x, start_y, 0.0
        self.dt = dt
        self.Kv, self.Kw = 2.5, 4.0

    def update(self, tx, ty):
        dx, dy = tx - self.x, ty - self.y
        dist = math.sqrt(dx**2 + dy**2)
        target_ang = math.atan2(dy, dx)
        ang_err = (target_ang - self.theta + np.pi) % (2 * np.pi) - np.pi
        v_cmd = self.Kv * dist
        w_cmd = self.Kw * ang_err
        v_cmd = min(v_cmd, 400.0)
        self.x += v_cmd * math.cos(self.theta) * self.dt
        self.y += v_cmd * math.sin(self.theta) * self.dt
        self.theta += w_cmd * self.dt
        return v_cmd, w_cmd, dist

def get_orientation(curr, prev):
    dx, dy = curr[0] - prev[0], curr[1] - prev[1]
    return math.atan2(dy, dx) if (dx**2 + dy**2) > 9.0 else None

def get_blob_correction(frame, tracker_box):
    tx, ty, tw, th = [int(v) for v in tracker_box]
    cx, cy = tx + tw//2, ty + th//2
    h, w = frame.shape[:2]
    screen_area = h * w
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((5,5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_box, min_dist = None, float('inf')
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200: continue 
        if area > (screen_area * 0.6): continue 
        
        x, y, w_cnt, h_cnt = cv2.boundingRect(cnt)
        dist = math.sqrt(((x+w_cnt/2)-cx)**2 + ((y+h_cnt/2)-cy)**2)
        if dist < 100 and dist < min_dist:
            min_dist = dist
            best_box = (x, y, w_cnt, h_cnt)
    return best_box if best_box else (tx, ty, tw, th)

def generate_report_plots(data_log):
    print("Generating Report Plots...")
    times = data_log['time']
    plt.figure(figsize=(10, 6))
    plt.plot(data_log['target_x'], data_log['target_y'], 'g--', label='Reference (Robot)', linewidth=2)
    plt.plot(data_log['drone_x'], data_log['drone_y'], 'r-', label='Controlled (Drone)', linewidth=2)
    plt.title('Hybrid Tracking Trajectory')
    plt.legend()
    plt.grid(True)
    plt.gca().invert_yaxis()
    plt.savefig('Final_Plot_Trajectory.png')
    
    plt.figure(figsize=(10, 5))
    plt.plot(times, data_log['error'], 'b-', linewidth=2)
    plt.title('Tracking Error')
    plt.grid(True)
    plt.savefig('Final_Plot_Error.png')
    
    plt.figure(figsize=(10, 5))
    plt.plot(times, data_log['adapt'], 'm-', linewidth=2)
    plt.title('Adaptation Factor (Alpha)')
    plt.grid(True)
    plt.savefig('Final_Plot_Adaptation.png')
    print("Plots Saved.")
    plt.show()

# ==============================================================================
#  4. MAIN LOOP
# ==============================================================================

def main():
    VIDEO_PATH = 'Atlas ｜ Partners in Parkour.mp4' 
    MAX_W = 1024 # Optimized display resolution
    win_name = "Tactical Hybrid System"
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Cannot open {VIDEO_PATH}")
        return

    # Auto-Tune Processing Resolution
    PROCESS_WIDTH = SystemBenchmarker.optimize(cap)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps): video_fps = 30
    frame_duration_ms = 1000.0 / video_fps
    
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    
    ret, frame = cap.read()
    if not ret: return
    
    orig_h, orig_w = frame.shape[:2]
    proc_scale = PROCESS_WIDTH / orig_w
    proc_h = int(orig_h * proc_scale)
    disp_scale = min(MAX_W/orig_w, 768/orig_h) # Fit nicely on standard screens
    
    display_frame = cv2.resize(frame, (int(orig_w*disp_scale), int(orig_h*disp_scale)))
    print(">> Draw Box. Press SPACE. If wrong, press 'c' to cancel.")
    roi_disp = cv2.selectROI(win_name, display_frame, showCrosshair=True, fromCenter=False)
    
    if roi_disp[2] == 0 or roi_disp[3] == 0:
        cap.release()
        cv2.destroyAllWindows()
        return

    roi_proc = (
        int(roi_disp[0] / disp_scale * proc_scale),
        int(roi_disp[1] / disp_scale * proc_scale),
        int(roi_disp[2] / disp_scale * proc_scale),
        int(roi_disp[3] / disp_scale * proc_scale)
    )
    
    proc_frame = cv2.resize(frame, (PROCESS_WIDTH, proc_h))
    tracker = create_tracker()
    tracker.init(proc_frame, roi_proc)
    
    cx, cy = roi_proc[0]+roi_proc[2]/2, roi_proc[1]+roi_proc[3]/2
    ekf = HybridFuzzyEKF(1.0/video_fps, [cx, cy, 0, 0, 0])
    drone = VirtualDrone(50, 50, 1.0/video_fps)
    prev_meas = (cx, cy)
    
    plot_err = LivePlotter(y_range=(0, 300), color=(0, 165, 255), title="Error (px)")
    plot_vel = LivePlotter(y_range=(0, 400), color=(255, 0, 255), title="Velocity")
    
    def nothing(x): pass
    cv2.createTrackbar("Drone Kv", win_name, 25, 100, nothing)
    cv2.createTrackbar("Turn Kw", win_name, 40, 100, nothing)
    
    data_log = {'time':[], 'target_x':[], 'target_y':[], 'drone_x':[], 'drone_y':[], 'error':[], 'adapt':[]}
    frame_count = 0
    
    print(f"System Running. Target FPS: {video_fps}")

    while True:
        loop_start = cv2.getTickCount()
        
        ret, frame = cap.read()
        if not ret: 
            print("End of Video.")
            break
        
        # PROCESSING (Fast on Small Frame)
        proc_frame = cv2.resize(frame, (PROCESS_WIDTH, proc_h), interpolation=cv2.INTER_LINEAR)
        success, box = tracker.update(proc_frame)
        
        detected, alpha = False, 1.0
        
        if success:
            box = get_blob_correction(proc_frame, box)
            tx, ty, tw, th = box
            mx, my = tx + tw/2, ty + th/2
            
            m_psi = get_orientation((mx, my), prev_meas)
            pred = ekf.predict()
            if m_psi is None: m_psi = pred[2, 0]
            
            _, alpha = ekf.update(np.array([mx, my, m_psi]))
            prev_meas = (mx, my)
            detected = True
        else:
            ekf.predict()
            tw, th = 0, 0
            
        target_state = ekf.x.flatten()
        
        kv = cv2.getTrackbarPos("Drone Kv", win_name) / 10.0
        kw = cv2.getTrackbarPos("Turn Kw", win_name) / 10.0
        drone.Kv, drone.Kw = max(0.1, kv), max(0.1, kw)
        
        v_cmd, _, err = drone.update(target_state[0], target_state[1])
        real_error = err / proc_scale 
        plot_err.update(real_error)
        plot_vel.update(v_cmd)
        
        data_log['time'].append(frame_count * (1.0/video_fps))
        data_log['target_x'].append(target_state[0] / proc_scale * disp_scale)
        data_log['target_y'].append(target_state[1] / proc_scale * disp_scale)
        data_log['drone_x'].append(drone.x / proc_scale * disp_scale)
        data_log['drone_y'].append(drone.y / proc_scale * disp_scale)
        data_log['error'].append(real_error)
        data_log['adapt'].append(alpha)

        # RENDER (High-Res Display)
        disp = cv2.resize(frame, (int(orig_w*disp_scale), int(orig_h*disp_scale)))
        def s(v): return int(v / proc_scale * disp_scale)
        
        if detected:
            dcx, dcy = s(target_state[0]), s(target_state[1])
            dw, dh = s(tw), s(th)
            
            ghost = ekf.get_ghost_path(30)
            g_pts = [np.array([(s(p[0]), s(p[1])) for p in ghost], np.int32)]
            cv2.polylines(disp, g_pts, False, (0, 255, 255), 2, cv2.LINE_4) # Fast lines
            if len(ghost) > 0: cv2.circle(disp, (s(ghost[-1][0]), s(ghost[-1][1])), 3, (0,255,255), -1)
            
            GlassHUD.draw_target_reticle(disp, dcx, dcy, dw, dh, pulse_val=frame_count)
            lbl = f"HYBRID: {alpha:.1f}x"
            col = (0, 255, 0) if alpha < 2 else (0, 0, 255)
            cv2.putText(disp, "LOCKED", (dcx-30, dcy-dh//2-20), 0, 0.6, (0,255,255), 2)
            cv2.putText(disp, lbl, (dcx-30, dcy-dh//2-5), 0, 0.5, col, 1)
            
        ddx, ddy = s(drone.x), s(drone.y)
        cv2.circle(disp, (ddx, ddy), 8, (0,0,255), -1)
        tip_x, tip_y = int(ddx + 20*math.cos(drone.theta)), int(ddy + 20*math.sin(drone.theta))
        cv2.line(disp, (ddx, ddy), (tip_x, tip_y), (0,0,255), 2)
        if detected: cv2.line(disp, (ddx, ddy), (s(target_state[0]), s(target_state[1])), (0, 255, 255), 1)

        px = disp.shape[1] - 260
        plot_err.draw(disp, px, 50, 250, 80)
        plot_vel.draw(disp, px, 150, 250, 80)
        GlassHUD.draw_panel(disp, px, 250, 250, 60)
        cv2.putText(disp, f"FPS: {video_fps:.1f}", (px+10, 275), 0, 0.6, (200,200,200), 1)
        cv2.putText(disp, f"Gains: {drone.Kv:.1f} / {drone.Kw:.1f}", (px+10, 295), 0, 0.6, (200,200,200), 1)
        
        cv2.imshow(win_name, disp)
        frame_count += 1
        
        # EXACT TIMING LOGIC
        loop_time_ms = (cv2.getTickCount() - loop_start) / cv2.getTickFrequency() * 1000.0
        wait_ms = max(1, int(frame_duration_ms - loop_time_ms))
        
        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    for i in range(5): cv2.waitKey(1)
    generate_report_plots(data_log)

if __name__ == "__main__":
    main()