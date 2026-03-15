# ==========================================
# Program Title: Lab 3 - Geometric Transformations
# Purpose: เพื่อเรียนรู้การดัดแปลงขนาดพื้นที่ภาพ (Scaling) และการดึงเฉพาะจุดที่สนใจ (Region of Interest: ROI)
# Steps to do:
#   1. รับภาพขนาดเต็ม (Input)
#   2. ย่อขนาดภาพลง 50% ด้วย Interpolation (Process)
#   3. คำนวณหาจุดกึ่งกลางและตัดเฉพาะพื้นที่ตรงกลาง (Crop ROI) (Output)
# Hint: การทำ ROI เป็นขั้นตอนที่สำคัญมากในงาน AI อุตสาหกรรม เพื่อตัดแบ็คกราวด์ที่ไม่จำเป็นออกและลดภาระ GPU
# ==========================================

import cv2
import numpy as np
from jetson_camera import initialize_camera

def run_lab_3():
    cap = initialize_camera()
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        height, width = frame.shape[:2] # ดึงค่าความสูงและความกว้างของภาพปัจจุบัน

        # [PROCESS 1: Scaling] ย่อขนาดภาพลง 50%
        # ใช้ fx=0.5, fy=0.5 เพื่อลดขนาดแกน X และ Y ลงครึ่งหนึ่ง
        # ใช้ INTER_AREA ซึ่งเหมาะที่สุดสำหรับการย่อขนาดภาพ (ให้ภาพเนียน ไม่แตก)
        scaled_frame = cv2.resize(frame, (0,0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

        # [PROCESS 2: Crop ROI] ตัดเอาเฉพาะสี่เหลี่ยมตรงกลางภาพ
        cx, cy = width // 2, height // 2 # หาพิกัดศูนย์กลางภาพ (หารเอาส่วน)
        roi_size = 200 # กำหนดขนาดครึ่งหนึ่งของกล่องที่จะตัด (รวม 400x400)
        
        # ตัดภาพด้วยเทคนิค Numpy Slicing: frame[แกนY_เริ่มต้น:แกนY_สิ้นสุด, แกนX_เริ่มต้น:แกนX_สิ้นสุด]
        cropped_roi = frame[cy-roi_size : cy+roi_size, cx-roi_size : cx+roi_size]

        # [WOW FACTOR / OUTPUT] วาดกรอบสีแดงบนภาพต้นฉบับเพื่อแสดงให้เห็นว่าเรากำลังตัดส่วนไหน
        frame_with_box = frame.copy()
        cv2.rectangle(frame_with_box, (cx-roi_size, cy-roi_size), (cx+roi_size, cy+roi_size), (0, 0, 255), 4)

        # ใส่ข้อความ
        cv2.putText(frame_with_box, "1. INPUT: Target Area Highlighted", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(scaled_frame, "2. PROCESS: Scaled Down 50%", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(cropped_roi, "3. OUTPUT: Extracted ROI", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # แสดงผลแยก 3 หน้าต่างเพื่อให้เห็นกระบวนการทำงานแบบชัดเจน (เนื่องจากขนาดภาพไม่เท่ากัน จึงไม่ใช้ hstack)
        cv2.imshow("1. Input Stage", frame_with_box)
        cv2.imshow("2. Process Stage (Scaled)", scaled_frame)
        cv2.imshow("3. Output Stage (ROI)", cropped_roi)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_lab_3()
