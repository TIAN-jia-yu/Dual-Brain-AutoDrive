import os
import time
from PIL import Image
from llm_adapter_hybrid_base import HybridLLMAdapter, map_output_to_cmd

# === 配置区 ===
# 你的新视角数据集路径（就是刚才跑离线测试的那个文件夹）
DATASET_DIR = "/root/autodl-tmp/dataset_new_angle3" 

def extract_ground_truth(filename):
    """解析文件名获取正确答案，例如: 'FV_1758516851990_FW.jpg' -> 'fw'"""
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split('_')
    if len(parts) > 0:
        raw_cmd = parts[-1].lower()
        return map_output_to_cmd(raw_cmd)
    return "stop"

def main():
    print("=== 🛠️ 正在启动 ChromaDB 经验库构建系统 ===")
    
    # 1. 初始化适配器（我们只需要它的 CLIP 特征提取器和数据库连接）
    adapter = HybridLLMAdapter(
        qwen_model_path="/root/models/Qwen2.5-VL-7B-Instruct", 
        clip_model_name="/root/.cache/clip/ViT-B-32.pt",
        db_path="/root/autodl-tmp/experience_db_v3",
        device="cuda"
    )
    
    # 获取图片
    valid_exts = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(valid_exts)]
    total = len(image_files)
    
    if total == 0:
        print(f"❌ 找不到图片，请检查路径: {DATASET_DIR}")
        return

    print(f"📥 准备将 {total} 张新视角图片注入经验库...\n")

    success_count = 0
    start_time = time.time()

    # 2. 遍历图片，提取特征并入库
    for idx, filename in enumerate(image_files, 1):
        img_path = os.path.join(DATASET_DIR, filename)
        cmd = extract_ground_truth(filename)
        
        try:
            img = Image.open(img_path).convert("RGB")
            
            # 使用现有的 CLIP 提取 512 维特征向量
            vector = adapter._get_image_embedding(img)
            
            # 写入 ChromaDB (使用 upsert 防止重复运行报错)
            adapter.collection.upsert(
                embeddings=[vector],
                metadatas=[{"control_cmd": cmd, "source": "new_angle_dataset"}],
                ids=[filename]  # 用文件名作为唯一 ID
            )
            
            success_count += 1
            print(f"[{idx}/{total}] ✅ 已入库: {filename} -> 指令: {cmd.upper()}")
            
        except Exception as e:
            print(f"[{idx}/{total}] ❌ 处理失败: {filename} | 错误: {e}")

    # 3. 报告结果
    print("\n" + "="*40)
    print("🎉 经验库构建完成！")
    print(f"成功入库: {success_count}/{total} 条新经验")
    print(f"总耗时: {time.time() - start_time:.2f} 秒")
    print("现在小车已经‘记住’了新的摄像头视角！")
    print("="*40)

if __name__ == "__main__":
    main()