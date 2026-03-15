import cv2

def get_best_gstreamer_pipeline(device="/dev/video0", width=1280, height=720):
    # Pipeline สำหรับ MJPEG (เหมาะกับกล้อง USB อุตสาหกรรม)
    mjpeg_pipeline = (
        f"v4l2src device={device} ! image/jpeg, width={width}, height={height} ! "
        f"nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1 sync=false"
    )
    
    # Pipeline สำหรับ RAW format (YUYV)
    raw_pipeline = (
        f"v4l2src device={device} ! video/x-raw, width={width}, height={height} ! "
        f"nvvidconv ! video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1 sync=false"
    )
    
    return [mjpeg_pipeline, raw_pipeline]

def initialize_camera(device="/dev/video0", width=1280, height=720):
    print(f"[INFO] กำลังพยายามเชื่อมต่อกล้อง {device}...")
    
    # ---------------------------------------------------------
    # 1. ลองใช้ GStreamer ก่อน (เพื่อดึงพลัง GPU ของ Jetson)
    # ---------------------------------------------------------
    pipelines = get_best_gstreamer_pipeline(device, width, height)
    for pipe in pipelines:
        cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            # ทดสอบอ่านภาพ 1 เฟรมว่า GStreamer ทำงานจริงและมีภาพส่งมาไหม
            ret, test_frame = cap.read()
            if ret and test_frame is not None:
                print("[SUCCESS] เชื่อมต่อ GStreamer สำเร็จ! (ประมวลผลผ่าน GPU)")
                return cap
        cap.release() # ถ้าเปิดไม่ได้ หรืออ่านภาพไม่ได้ ให้คืนทรัพยากร

    # ---------------------------------------------------------
    # 2. FALLBACK: สลับมาใช้ V4L2 (ประมวลผลด้วย CPU)
    # ---------------------------------------------------------
    print("[WARN] GStreamer ล้มเหลว สลับไปใช้โหมด Standard V4L2 (CPU)...")
    
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # ลด Buffer size ของ V4L2 บน Jetson เพื่อลดความหน่วง (Latency)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # ทดสอบอ่านภาพ 1 เฟรม (ป้องกัน Error NoneType ในไฟล์หลัก)
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            print("[SUCCESS] เชื่อมต่อผ่าน V4L2 สำเร็จ!")
            return cap
        else:
            print("[ERROR] เปิดพอร์ต V4L2 ได้ แต่ไม่สามารถดึงภาพจากเซนเซอร์กล้องได้")
            cap.release()

    # ---------------------------------------------------------
    # 3. ล้มเหลวทั้งหมด (ส่ง None กลับไปให้ไฟล์หลักจัดการ)
    # ---------------------------------------------------------
    print("[CRITICAL] ไม่สามารถเปิดกล้องได้ทั้ง 2 ระบบ โปรดตรวจสอบสาย USB หรือรันคำสั่งเคลียร์โปรเซส")
    return None