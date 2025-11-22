import cv2
import mediapipe as mp
import numpy as np
import math

# --- CONFIGURATION FOR PRECISION ---
SMOOTHING_FACTOR = 0.7  # Lower = smoother (slower), Higher = more responsive (jittery). 0.5-0.7 is a sweet spot.
CONFIDENCE_THRESHOLD = 0.8 # Stricter detection (0.0 - 1.0)
CAM_WIDTH = 1280 # Force HD resolution
CAM_HEIGHT = 720

class AngleSmoother:
    """
    Helper class to smooth out angle readings using Exponential Moving Average.
    Prevents the numbers from flickering rapidly.
    """
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.prev_value = None

    def update(self, new_value):
        if self.prev_value is None:
            self.prev_value = new_value
            return new_value
        
        # EMA formula: Smooth = (Alpha * New) + ((1 - Alpha) * Old)
        smoothed = (self.alpha * new_value) + ((1 - self.alpha) * self.prev_value)
        self.prev_value = smoothed
        return smoothed

def calculate_angle(p1, p2, p3):
    """Calculates the angle (in degrees) between three points at p2."""
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    
    angle1 = math.atan2(v1[1], v1[0])
    angle2 = math.atan2(v2[1], v2[0])
    
    angle = math.degrees(angle2 - angle1)
    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle
        
    return angle

# def process_frame(frame, face_mesh, smoothers):
    annotated_image = frame.copy()
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape
    
    results = face_mesh.process(image_rgb)
    
    if not results.multi_face_landmarks:
        return annotated_image

    landmarks = results.multi_face_landmarks[0].landmark

    try:
        # --- Coordinate Extraction ---
        # Using standard indexing (no changes needed here, just better input data)
        p_glabella = (int(landmarks[10].x * w), int(landmarks[10].y * h))
        p_nasion = (int(landmarks[168].x * w), int(landmarks[168].y * h))
        p_pronasale = (int(landmarks[1].x * w), int(landmarks[1].y * h))
        
        p_subnasale = (int(landmarks[13].x * w), int(landmarks[13].y * h))
        p_labrale_s = (int(landmarks[14].x * w), int(landmarks[14].y * h))
        
        # --- Calculate Raw Angles ---
        raw_fn_angle = calculate_angle(p_glabella, p_nasion, p_pronasale)
        raw_nl_angle = calculate_angle(p_pronasale, p_subnasale, p_labrale_s)
        
        # --- Apply Smoothing ---
        # We pass the raw numbers through our smoother objects
        smooth_fn_angle = smoothers['fn'].update(raw_fn_angle)
        smooth_nl_angle = smoothers['nl'].update(raw_nl_angle)
        
        # --- Drawing ---
        color_fn = (0, 255, 0) 
        color_nl = (255, 0, 0) 
        color_points = (0, 0, 255)

        # Frontonasal
        cv2.line(annotated_image, p_glabella, p_nasion, color_fn, 2)
        cv2.line(annotated_image, p_nasion, p_pronasale, color_fn, 2)
        
        # Nasolabial
        cv2.line(annotated_image, p_pronasale, p_subnasale, color_nl, 2)
        cv2.line(annotated_image, p_subnasale, p_labrale_s, color_nl, 2)

        # Key Points
        for p in [p_glabella, p_nasion, p_pronasale, p_subnasale, p_labrale_s]:
            cv2.circle(annotated_image, p, 3, color_points, -1)
        
        # --- Text with Smoothed Values ---
        cv2.putText(annotated_image, f"Frontonasal: {smooth_fn_angle:.1f} deg", 
                    (p_nasion[0] + 15, p_nasion[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_fn, 2)
        
        cv2.putText(annotated_image, f"Nasolabial: {smooth_nl_angle:.1f} deg", 
                    (p_subnasale[0] + 15, p_subnasale[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_nl, 2)

    except Exception as e:
        pass

    return annotated_image
# def process_frame(frame, face_mesh, smoothers):
    annotated_image = frame.copy()
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape
    
    results = face_mesh.process(image_rgb)
    
    if not results.multi_face_landmarks:
        return annotated_image

    landmarks = results.multi_face_landmarks[0].landmark

    try:
        # --- CORRECTED LANDMARKS FOR NASOLABIAL ANGLE ---
        # 1   = Tip of Nose
        # 164 = Subnasale (The fold between nose and lip)
        # 0   = Upper Lip Top (Cupid's Bow)
        
        p_tip = (int(landmarks[1].x * w), int(landmarks[1].y * h)) 
        p_subnasale = (int(landmarks[164].x * w), int(landmarks[164].y * h)) 
        p_lip = (int(landmarks[0].x * w), int(landmarks[0].y * h))
        
        # --- Helper Landmarks for Profile Check ---
        # We use the ears to check head rotation better
        p_left_ear = (int(landmarks[234].x * w), int(landmarks[234].y * h))
        p_right_ear = (int(landmarks[454].x * w), int(landmarks[454].y * h))
        p_nose_center = (int(landmarks[1].x * w), int(landmarks[1].y * h))

        # --- 2. Check if User is in Profile View ---
        # Logic: If the nose is too close to the X-coordinate of either ear, 
        # or if the distance between nose and "vertex" is too small horizontally.
        
        # Simple Profile Check: distance between tip and subnasale in X axis
        # In a front view, they stack vertically (x_diff is ~0). 
        # In a profile view, they separate horizontally.
        x_diff = abs(p_tip[0] - p_subnasale[0])
        
        # Threshold: If x_diff is small, you are facing front.
        is_profile = x_diff > 10 # Lowered threshold slightly for sensitivity

        color_nl = (0, 255, 255) if is_profile else (100, 100, 100)

        # --- 3. Calculate Angles ---
        # We calculate the angle at p_subnasale (the vertex)
        raw_nl_angle = calculate_angle(p_tip, p_subnasale, p_lip)
        
        # Smooth the values
        smooth_nl_angle = smoothers['nl'].update(raw_nl_angle)
        
        # --- 4. Visualization ---
        if is_profile:
            # Draw the geometrical angle
            cv2.line(annotated_image, p_tip, p_subnasale, color_nl, 2) # Nose Line
            cv2.line(annotated_image, p_subnasale, p_lip, color_nl, 2) # Lip Line
            
            # Draw the points
            cv2.circle(annotated_image, p_tip, 3, (0,0,255), -1)
            cv2.circle(annotated_image, p_subnasale, 4, (0,255,0), -1) # Green Vertex
            cv2.circle(annotated_image, p_lip, 3, (0,0,255), -1)

            # Display the value
            # Position text slightly to the side of the vertex
            label_pos = (p_subnasale[0] + 20, p_subnasale[1] - 20)
            label = f"{int(smooth_nl_angle)} deg"
            cv2.putText(annotated_image, label, label_pos, 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_nl, 2)
            
            cv2.putText(annotated_image, "Nasolabial Angle", (label_pos[0], label_pos[1]-25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_nl, 1)
            
        else:
            # Instruction
            msg = "TURN 90 DEG TO SIDE"
            cv2.putText(annotated_image, msg, (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            # Draw grey ghost lines
            cv2.line(annotated_image, p_tip, p_subnasale, (50, 50, 50), 1)
            cv2.line(annotated_image, p_subnasale, p_lip, (50, 50, 50), 1)

    except Exception as e:
        pass

    return annotated_image
def process_frame(frame, face_mesh, smoothers):
    annotated_image = frame.copy()
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape
    
    results = face_mesh.process(image_rgb)
    
    if not results.multi_face_landmarks:
        return annotated_image

    landmarks = results.multi_face_landmarks[0].landmark

    try:
        # --- 1. DEFINE LANDMARKS ---
        
        # Common Point: Nose Tip (Pronasale)
        p_tip = (int(landmarks[1].x * w), int(landmarks[1].y * h)) 
        
        # Nasolabial Points
        p_subnasale = (int(landmarks[164].x * w), int(landmarks[164].y * h)) # The correct fold
        p_lip = (int(landmarks[0].x * w), int(landmarks[0].y * h))      # Cupid's bow
        
        # Frontonasal Points
        p_glabella = (int(landmarks[10].x * w), int(landmarks[10].y * h)) # Forehead
        p_nasion = (int(landmarks[168].x * w), int(landmarks[168].y * h)) # Root of nose (Vertex)

        # --- 2. PROFILE CHECK ---
        # Both angles require a side profile view.
        # We check if the nose tip sticks out horizontally from the subnasale.
        x_diff = abs(p_tip[0] - p_subnasale[0])
        is_profile = x_diff > 10 

        # Colors
        color_nl = (0, 255, 255)   # Yellow for Nasolabial
        color_fn = (0, 255, 0)     # Green for Frontonasal
        color_bad = (100, 100, 100) # Grey

        # --- 3. CALCULATIONS & SMOOTHING ---
        
        # Calculate Raw
        raw_nl_angle = calculate_angle(p_tip, p_subnasale, p_lip)
        raw_fn_angle = calculate_angle(p_glabella, p_nasion, p_tip)
        
        # Smooth (Ensure your main() function has 'nl' and 'fn' smoothers initialized!)
        smooth_nl_angle = smoothers['nl'].update(raw_nl_angle)
        smooth_fn_angle = smoothers['fn'].update(raw_fn_angle)
        
        # --- 4. VISUALIZATION ---
        
        if is_profile:
            # --- Draw Nasolabial (Lower) ---
            cv2.line(annotated_image, p_tip, p_subnasale, color_nl, 2)
            cv2.line(annotated_image, p_subnasale, p_lip, color_nl, 2)
            cv2.circle(annotated_image, p_subnasale, 4, color_nl, -1)
            
            # Text for Nasolabial
            cv2.putText(annotated_image, f"Nasolabial: {int(smooth_nl_angle)} deg", 
                        (p_subnasale[0] + 20, p_subnasale[1] + 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_nl, 2)

            # --- Draw Frontonasal (Upper) ---
            cv2.line(annotated_image, p_glabella, p_nasion, color_fn, 2)
            cv2.line(annotated_image, p_nasion, p_tip, color_fn, 2)
            cv2.circle(annotated_image, p_nasion, 4, color_fn, -1)
            
            # Text for Frontonasal
            cv2.putText(annotated_image, f"Frontonasal: {int(smooth_fn_angle)} deg", 
                        (p_nasion[0] + 20, p_nasion[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_fn, 2)
            
        else:
            # Guidance when facing front
            msg = "TURN 90 DEG TO SIDE"
            cv2.putText(annotated_image, msg, (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            # Grey ghost lines
            cv2.line(annotated_image, p_tip, p_subnasale, color_bad, 1)
            cv2.line(annotated_image, p_subnasale, p_lip, color_bad, 1)
            cv2.line(annotated_image, p_glabella, p_nasion, color_bad, 1)
            cv2.line(annotated_image, p_nasion, p_tip, color_bad, 1)

    except Exception as e:
        # print(e) # Uncomment for debugging
        pass

    return annotated_image

def main():
    # 1. Initialize Smoothers
    # We create independent smoothers for each angle so they don't interfere
    angle_smoothers = {
        'fn': AngleSmoother(alpha=SMOOTHING_FACTOR),
        'nl': AngleSmoother(alpha=SMOOTHING_FACTOR)
    }

    # 2. Initialize MediaPipe with STRICTER confidence
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1, 
        refine_landmarks=True, 
        min_detection_confidence=CONFIDENCE_THRESHOLD, # Increased
        min_tracking_confidence=CONFIDENCE_THRESHOLD   # Increased
    )
    
    cap = cv2.VideoCapture(0)
    
    # 3. Request Higher Resolution from Camera
    # (Note: Your camera must support these dimensions, otherwise it defaults back)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Precision Mode Active. Press 'q' to quit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
            
        frame = cv2.flip(frame, 1)
        annotated_frame = process_frame(frame, face_mesh, angle_smoothers)
        cv2.imshow('Precision Face Calculator', annotated_frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()

if __name__ == "__main__":
    main()