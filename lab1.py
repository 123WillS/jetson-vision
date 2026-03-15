import cv2 
import numpy as np
from jetson_camera import initialize_camera 
def run_lab_1():
    cap = initialize_camera() 
    print("Lab 1 Running... Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break 

        b, g, r = cv2.split(frame)

        blank = np.zeros_like(b)

        blue_img = cv2.merge([b, blank, blank]) 
        green_img = cv2.merge([blank, g, blank]) 
        red_img = cv2.merge([blank, blank, r]) 

        cv2.putText(frame, "INPUT: Raw Feed (BGR)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(blue_img, "PROCESS/OUTPUT: Blue Channel", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(green_img, "PROCESS/OUTPUT: Green Channel", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(red_img, "PROCESS/OUTPUT: Red Channel", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        frame_resized = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
        b_res = cv2.resize(blue_img, (0,0), fx=0.5, fy=0.5)
        g_res = cv2.resize(green_img, (0,0), fx=0.5, fy=0.5)
        r_res = cv2.resize(red_img, (0,0), fx=0.5, fy=0.5)

        top_row = np.hstack((frame_resized, r_res))
        bottom_row = np.hstack((g_res, b_res))
        final_display = np.vstack((top_row, bottom_row)) 

        cv2.imshow("Lab 1: Image Representation", final_display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release() 
    cv2.destroyAllWindows() 

if __name__ == "__main__":
    run_lab_1()