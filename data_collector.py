import cv2
import time
import os
import keyboard  # 直接读取物理键盘状态，解决连按卡顿
from AllMotorCtrl import Motor_ctl

# ==========================================
# ⚙️ 采集配置区
# ==========================================
SAVE_DIR = r"E:\dataset_new_angle3"  # 照片保存的 E 盘路径
COM_PORT = "COM6"                   # 小车连接你电脑的串口号
BAUD_RATE = 115200                  # 波特率
CAMERA_ID = 2                       # 摄像头编号 
TARGET_FPS = 10                     # 目标抓拍帧率 (每秒最多拍10张)
# ==========================================

def main():
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        print(f"📁 已创建保存目录: {SAVE_DIR}")

    # 1. 初始化电机控制
    print(f"🔌 正在连接小车串口 {COM_PORT}...")
    motor = Motor_ctl()
    motor.init_motor(COM_PORT, BAUD_RATE)
    time.sleep(1) 
    
    # 💡 如果觉得小车默认速度不合适，可以取消下面这行的注释并修改数值 (最大255)
    # motor.maxspd = 40 

    # 2. 初始化摄像头
    print(f"📷 正在打开摄像头 {CAMERA_ID}...")
    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("❌ 错误：无法打开摄像头！")
        return

    print("\n" + "="*45)
    print("🚗 点动式自动驾驶数据采集系统已启动！")
    print("操作说明 (必须保持英文输入法)：")
    print("  [按住 W ] : 持续直行 + 连续抓拍 FW")
    print("  [按住 A ] : 持续左转 + 连续抓拍 LEFT")
    print("  [按住 D ] : 持续右转 + 连续抓拍 RIGHT")
    print("  [按住 S ] : 强制刹车 + 连续抓拍 STOP  <-- (新功能)")
    print("  [ 松开 ]  : 自动刹车，停止拍照 (待机状态)")
    print("  [按一次 Q] : 安全退出程序")
    print("="*45 + "\n")

    saved_count = 0
    last_save_time = 0.0  
    last_cmd = "stop"  

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # --- 核心逻辑：读取物理按键状态 ---
            current_cmd = "stop"      # 发给小车的指令，默认是停
            is_recording = False      # 是否要拍照保存的开关，默认是不拍

            if keyboard.is_pressed('w'):
                current_cmd = "fw"
                is_recording = True
            elif keyboard.is_pressed('a'):
                current_cmd = "left"
                is_recording = True
            elif keyboard.is_pressed('d'):
                current_cmd = "right"
                is_recording = True
            elif keyboard.is_pressed('s'):
                current_cmd = "stop"  # 同样是刹车
                is_recording = True   # 但此时需要疯狂抓拍 STOP 照片
            elif keyboard.is_pressed('q'):
                print("🛑 收到退出指令，正在退出...")
                motor.car_control_cmd_set("stop")
                break

            # 1. 小车控制逻辑：只有当状态发生改变时，才向串口发送一次指令
            if current_cmd != last_cmd:
                motor.car_control_cmd_set(current_cmd)
                last_cmd = current_cmd

            # 2. 同步拍摄逻辑：依靠 is_recording 标志和 TARGET_FPS 限流抓拍
            if is_recording:
                current_time = time.time()
                if current_time - last_save_time >= (1.0 / TARGET_FPS):
                    timestamp = int(current_time * 1000)
                    filename = f"FV_{timestamp}_{current_cmd.upper()}.jpg"
                    filepath = os.path.join(SAVE_DIR, filename)
                    
                    cv2.imwrite(filepath, frame)
                    saved_count += 1
                    last_save_time = current_time 
                    
            # 3. 实时画面显示
            status_color = (0, 0, 255) if not is_recording else (0, 255, 0)
            status_text = "STANDBY" if not is_recording else f"RECORDING {current_cmd.upper()}"
            cv2.putText(frame, f"STATUS: {status_text} | Saved: {saved_count}", 
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
            
            cv2.imshow("Data Collection (Press Q to exit)", frame)
            
            # 必须要有这行，否则 OpenCV 窗口会直接卡死未响应！
            cv2.waitKey(1)

    except KeyboardInterrupt:
        print("\n强制中断！")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        motor.close_uart()
        print(f"✅ 采集结束！共高质量同步抓拍了 {saved_count} 张照片至 {SAVE_DIR}。")

if __name__ == "__main__":
    main()