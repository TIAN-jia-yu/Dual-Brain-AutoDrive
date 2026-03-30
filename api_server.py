from fastapi import FastAPI, UploadFile
import uvicorn
from PIL import Image
import io
import traceback
# 确保导入的是你修改后的新类名
from core_adapter import HybridLLMAdapter

app = FastAPI()

# === 初始化混合推理适配器 ===
# 注意：这里参数名必须与 HybridLLMAdapter.__init__ 定义的一致
adapter = HybridLLMAdapter(
    qwen_model_path="/root/models/Qwen2.5-VL-7B-Instruct", # 你的 Qwen 模型路径
    clip_model_name="/root/.cache/clip/ViT-B-32.pt",        # 对应你下载的 .pt 文件名
    device="cuda"
)

@app.post("/infer")
async def infer(file: UploadFile):
    try:
        # 读取上传的图片
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # 调用混合推理逻辑
        # 返回值对应：最终指令, 原始输出文本, 推理来源(CLIP/Qwen-VL)
        cmd, raw, source = adapter.infer_hybrid(img)
        
        print(f"[INFER] Result: {cmd} | Source: {source} | Raw: {raw}")
        
        return {
            "cmd": cmd, 
            "raw": raw, 
            "source": source
        }
    except Exception as e:
        # 打印详细错误堆栈到云端控制台，方便调试
        print("--- Server Error ---")
        traceback.print_exc()
        return {"error": str(e), "cmd": "STOP", "source": "ERROR"}

if __name__ == "__main__":
    # 启动服务器，监听 8000 端口
    uvicorn.run(app, host="0.0.0.0", port=8001)