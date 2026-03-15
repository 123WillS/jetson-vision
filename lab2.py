import cv2
import numpy as np
from jetson_camera import initialize_camera

def run_lab_2():
    cap = initialize_camera()
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        h, s, v = cv2.split(hsv_frame)

        cv2.putText(frame, "1. INPUT: Original BGR", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(hsv_frame, "2. PROCESS: Full HSV", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        v_display = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) 
        cv2.putText(v_display, "3. OUTPUT: Value (Brightness)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # ใช้ ColorMap เพื่อแสดงค่า Hue ให้เป็นสีรุ้ง (Wow Factor - ช่วยให้นักศึกษาเห็นความต่างของสีชัดเจน)
        h_colormap = cv2.applyColorMap(h, cv2.COLORMAP_HSV)
        cv2.putText(h_colormap, "3. OUTPUT: Hue (Color Type)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # ย่อขนาดและจัดเรียงหน้าต่าง (Stacking)
        f_res = cv2.resize(frame, (640, 360))
        hsv_res = cv2.resize(hsv_frame, (640, 360))
        v_res = cv2.resize(v_display, (640, 360))
        h_res = cv2.resize(h_colormap, (640, 360))

        top = np.hstack((f_res, hsv_res))
        bottom = np.hstack((v_res, h_res))
        final = np.vstack((top, bottom))

        # แสดงผล
        cv2.imshow("Lab 2: Color Spaces", final)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_lab_2()
