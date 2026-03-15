# ==========================================
# Program Title: Lab 4 - Image Filtering and Noise Reduction
# Purpose: เพื่อเรียนรู้วิธีการลดสัญญาณรบกวน (Noise) จากเซ็นเซอร์กล้องอุตสาหกรรม โดยใช้เทคนิคการเบลอแบบต่างๆ
# Steps to do:
#   1. รับภาพปกติ (Input)
#   2. ใส่ Gaussian Blur แบบมาตรฐานเพื่อเบลอภาพทั้งแผ่น (Process 1)
#   3. ใส่ Bilateral Filter เพื่อเบลอภาพแต่ยังคงรักษาเส้นขอบวัตถุไว้ (Process 2 / Output)
# Hint: Bilateral Filter มีประโยชน์มากในงานอ่านบาร์โค้ด หรือ OCR เพราะมันลบ Noise ออก แต่เส้นตัวอักษรยังคมชัด
# ==========================================

import cv2
import numpy as np
from jetson_camera import initialize_camera

def run_lab_4():
    cap = initialize_camera()
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        # [PROCESS 1] Gaussian Blur (ลด Noise ได้ดี แต่ภาพรวมจะเบลอ ขอบวัตถุไม่คม)
        # เคอร์เนล (15, 15) คือขนาดของกล่องที่ใช้เฉลี่ยค่าสี ยิ่งใหญ่ยิ่งเบลอ
        gaussian = cv2.GaussianBlur(frame, (15, 15), 0)

        # [PROCESS 2 / OUTPUT] Bilateral Filter (ลด Noise แต่รักษา Edge ไว้)
        # พารามิเตอร์: 9=ขนาดพิกเซลเพื่อนบ้าน, 75=ความต่างสี, 75=ความไกลของพื้นที่
        # ใช้พลังการประมวลผล (Compute) สูงกว่า Gaussian
        bilateral = cv2.bilateralFilter(frame, 9, 75, 75)

        # จัดเตรียมข้อความแสดงผลแบบเปรียบเทียบ
        cv2.putText(frame, "1. INPUT: Noisy / Raw Frame", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(gaussian, "2. PROCESS: Gaussian Blur (Edges lost)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(bilateral, "3. OUTPUT: Bilateral Filter (Edges kept)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # ย่อขนาดลงเพื่อเรียงเทียบกัน 3 เฟรมซ้ายไปขวา
        f_res = cv2.resize(frame, (426, 240))
        g_res = cv2.resize(gaussian, (426, 240))
        b_res = cv2.resize(bilateral, (426, 240))

        # ต่อภาพในแนวนอน
        comparison_view = np.hstack((f_res, g_res, b_res))

        cv2.imshow("Lab 4: Noise Reduction Comparison", comparison_view)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_lab_4()
