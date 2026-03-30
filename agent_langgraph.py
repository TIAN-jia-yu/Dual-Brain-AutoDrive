import signal
import time
from typing import Dict, Any

import cv2
from PIL import Image
import requests
import io

from langgraph.graph import StateGraph, END
from AllMotorCtrl import Motor_ctl

# ====== 参数 ======
CAM_ID = 1
FRAME_WIDTH, FRAME_HEIGHT = 1280, 720
INFER_FPS = 2
MOTOR_BAUD = 115200
DEVICE_NAME_HINT = "COM3"
CLOUD_API_URL = "http://127.0.0.1:8001/infer"  # ← 改成你的云端 API 地址

# ====== 指令映射：云端 cmd → 电机控制指令 ======
CMD_MAP = {
    "fw": "fw",     # 前进
    "left": "left",   # 左转
    "right": "right",  # 右转
    "stop": "stop", # 停车
}

# ====== 节点：摄像头取帧 ======
def make_capture_frame(cap):
    def capture_frame(state: Dict[str, Any]) -> Dict[str, Any]:
        ok, frame = cap.read()
        if not ok:
            state["error"] = "摄像头取帧失败"
            return state
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        state["frame"] = pil
        state["ts"] = time.time()
        return state
    return capture_frame

# ====== 节点：请求云端 LLM ======
def make_policy_cloud():
    def policy_cloud(state):
        if state.get("frame") is None:
            state["error"] = "无有效图像"
            return state

        img = state["frame"]  # PIL.Image

        # === 等比缩放至最大 960×540，不裁剪 ===
        max_w, max_h = 1280, 720
        w, h = img.size
        scale = min(max_w / w, max_h / h, 1.0)  # 只缩小不放大
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)

        # === 保存并上传 ===
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
        files = {"file": ("frame.jpg", buf.getvalue(), "image/jpeg")}
        try:
            resp = requests.post(CLOUD_API_URL, files=files, timeout=15)
            data = resp.json()

            state["cmd"] = data.get("cmd")
            state["raw"] = data.get("raw", "")
            source = data.get("source", "unknown")
            # 这里的打印更有助于你观察实验效果
            print(f"[{source}] cmd={state['cmd']} | info={state['raw']}")
        except Exception as e:
            state["error"] = f"云端推理失败: {e}"
        return state
    return policy_cloud

# ====== 节点：执行器 ======
def make_act(motor: Motor_ctl):
    def act(state: Dict[str, Any]) -> Dict[str, Any]:
        if state.get("cmd"):
            mapped = CMD_MAP.get(state["cmd"], "stop")
            motor.car_control_cmd_set(mapped)
            print(f"[ACT] send cmd: {mapped} (raw: {state['raw']})")
        return state
    return act

# ====== 条件边（单步版：只跑一次就结束） ======
def should_continue(state: Dict[str, Any]) -> str:
    return "end"

# ====== 构建 LangGraph ======
def build_graph(cap, motor):
    g = StateGraph(dict)
    g.add_node("capture_frame", make_capture_frame(cap))
    g.add_node("policy_cloud", make_policy_cloud())
    g.add_node("act", make_act(motor))

    g.set_entry_point("capture_frame")
    g.add_edge("capture_frame", "policy_cloud")
    g.add_edge("policy_cloud", "act")
    g.add_conditional_edges("act", should_continue, {"end": END})

    return g.compile()

# ====== 主程序 ======
def main():
    motor = Motor_ctl()
    car_com = motor.find_port_by_name(DEVICE_NAME_HINT)
    if car_com is None:
        print("未找到小车控制端串口，请检查 USB/串口。")
        return
    print(f"[MOTOR] 使用串口：{car_com}")
    motor.init_motor(car_com, MOTOR_BAUD)

    cap = cv2.VideoCapture(CAM_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    stop_flag = {"stop": False}
    def _graceful_exit(*_):
        stop_flag["stop"] = True
        print("\n[SYS] 收到退出信号，正在停车...")
    signal.signal(signal.SIGINT, _graceful_exit)
    signal.signal(signal.SIGTERM, _graceful_exit)

    app = build_graph(cap, motor)
    state: Dict[str, Any] = {}

    try:
        interval = 1.0 / max(1, INFER_FPS)
        last_t = 0.0
        while not stop_flag["stop"]:
            now = time.time()
            if now - last_t < interval:
                time.sleep(0.001)
                continue
            last_t = now

            # 🚗 每次只跑一帧
            state = app.invoke(state)
            if state.get("error"):
                print(f"[ERR] {state['error']}")
                break
    finally:
        try:
            motor.car_control_cmd_set("stop")
            time.sleep(0.2)
            motor.close_uart()
        except Exception:
            pass
        cap.release()
        print("[SYS] 已退出。")

if __name__ == "__main__":
    main()
