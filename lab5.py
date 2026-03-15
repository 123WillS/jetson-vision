# ==========================================
# Program Title: Lab 5 - Edge Detection (Canny Algorithm)
# Purpose: ค้นหาโครงสร้างและขอบเขตของวัตถุ (Edges) เพื่อใช้ในการวัดขนาดหรือแยกแยะรูปทรง
# Steps to do:
#   1. รับภาพสีต้นฉบับ (Input BGR)
#   2. แปลงเป็นภาพระดับสีเทา (Grayscale) และเบลอภาพเพื่อลดรอยหยัก/Noise (Process 1)
#   3. ใช้ Canny Edge Detection เพื่อดึงเฉพาะเส้นขอบออกมา (Process 2 / Output)
# Hint: การเบลอภาพก่อนทำ Canny (Gaussian Blur) สำคัญมาก! หากไม่เบลอ กล้องจะจับ Noise เล็กๆ เป็นเส้นขอบเต็มไปหมด
# ==========================================

import cv2
import numpy as np
from jetson_camera import initialize_camera

def run_lab_5():
    cap = initialize_camera()
    print("Lab 5: Edge Detection... Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        # [PROCESS 1] แปลงเป็นสีเทาและลดสัญญาณรบกวน (Pre-processing)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # เบลอภาพด้วยเคอร์เนล 5x5 เพื่อให้เส้นขอบที่ได้มีความต่อเนื่อง ไม่ขาดท่อน
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # [PROCESS 2 / OUTPUT] ใช้ Canny Edge Detection
        # พารามิเตอร์ 50 (Low Threshold) และ 150 (High Threshold)
        # - ถ้าความชันแสง > 150: ถือว่าเป็นเส้นขอบแน่นอน
        # - ถ้าอยู่ระหว่าง 50-150: จะเป็นเส้นขอบก็ต่อเมื่อมันเชื่อมต่อกับเส้นขอบหลัก
        edges = cv2.Canny(blurred, 50, 150)

        # [WOW FACTOR / DISPLAY] แปลงภาพ 1 แชนเนล (เทา/ขาวดำ) กลับเป็น 3 แชนเนล เพื่อให้ใส่ข้อความสีๆ ได้
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        # ใส่ข้อความกำกับอธิบาย
        cv2.putText(frame, "1. INPUT: Raw RGB", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(gray_bgr, "2. PROCESS: Grayscale", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(edges_bgr, "3. OUTPUT: Canny Edges", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # ย่อขนาดภาพให้แสดงผลพร้อมกัน 3 หน้าต่างแบบสวยงาม
        h, w = frame.shape[:2]
        new_w, new_h = w // 2, h // 2  # ลดขนาดลง 50%
        
        f_res = cv2.resize(frame, (new_w, new_h))
        g_res = cv2.resize(gray_bgr, (new_w, new_h))
        e_res = cv2.resize(edges_bgr, (new_w, new_h))
        
        # แสดงผล: แถวบนคือ Input และ Process / แถวล่างคือ Output (ขยายกว้างเพื่อให้เห็นเส้นขอบชัดๆ)
        top_row = np.hstack((f_res, g_res))
        
        # นำ output มาขยายให้กว้างเท่ากับ top_row เพื่อซ้อนกัน (Stack) ได้
        e_res_wide = cv2.resize(edges_bgr, (new_w * 2, new_h))
        final_display = np.vstack((top_row, e_res_wide))

        cv2.imshow("Lab 5: Canny Edge Detection", final_display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_lab_5()
