import os
import time
import csv
from PIL import Image

# 导入你写好的混合推理适配器和指令映射函数
from llm_adapter_hybrid_base import HybridLLMAdapter, map_output_to_cmd

# ==========================================
# ⚙️ 评估配置区 (只需要在这里修改)
# ==========================================
TEST_IMAGE_DIR = "/root/autodl-tmp/dataset_new_angle2"  # 测试图片目录

# 支持四种模式: "QWEN_ONLY" | "CLIP_ONLY" | "HYBRID" | "DB_QWEN"
TEST_MODE = "HYBRID"  # 👈 直接使用这个新模式！

# 混合模式下，CLIP 认为自己多有把握时才不求助 Qwen？(0.0 到 1.0)
HYBRID_CLIP_THRESHOLD = 0.95 
# ==========================================

def extract_ground_truth(filename):
    """解析文件名获取正确答案 (例如: 'FV_1758516851990_FW.jpg' -> 'fw')"""
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split('_')
    if len(parts) > 0:
        raw_cmd = parts[-1].lower()
        return map_output_to_cmd(raw_cmd)
    return "stop" 

def main():
    print(f"=== 🚀 正在初始化脱机评估系统 | 当前模式: {TEST_MODE} ===")
    
    # 1. 初始化适配器
    adapter = HybridLLMAdapter(
        qwen_model_path="/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct",
        clip_model_name="/root/.cache/clip/ViT-B-32.pt",
        db_path="/root/autodl-tmp/experience_db_v3",
        device="cuda"
    )
    
    # 2. 核心魔法：通过控制阈值来隔离模型
    if TEST_MODE == "QWEN_ONLY":
        # 纯大模型：全线屏蔽，强迫直接走 Qwen
        adapter.DB_SIMILARITY_THRESHOLD = 1.0
        adapter.CLIP_CONF_THRESHOLD = 1.0
        
    elif TEST_MODE == "CLIP_ONLY":
        # 纯 CLIP：屏蔽数据库，只要 CLIP 有一点置信度就采纳
        adapter.DB_SIMILARITY_THRESHOLD = 1.0
        adapter.CLIP_CONF_THRESHOLD = 0.0
        
    elif TEST_MODE == "HYBRID":
        # 传统三层架构：保留数据库，保留 CLIP 盲猜，搞不定再给 Qwen
        adapter.DB_SIMILARITY_THRESHOLD = 0.90
        adapter.CLIP_CONF_THRESHOLD = HYBRID_CLIP_THRESHOLD
        
    elif TEST_MODE == "DB_QWEN":
        # 🌟 极简双脑架构：数据库搞不定，直接跳过 CLIP 分类，直达 Qwen
        adapter.DB_SIMILARITY_THRESHOLD = 0.93 # 正常开启数据库匹配
        adapter.CLIP_CONF_THRESHOLD = 1.0      # 将及格线设为 1.0，彻底封死 CLIP 分类
        
    else:
        print("❌ 错误的 TEST_MODE 配置！")
        return

    # 动态生成报告文件名
    report_csv = f"eval_report_{TEST_MODE.lower()}.csv"

    if not os.path.exists(TEST_IMAGE_DIR):
        print(f"\n❌ 错误：找不到图片文件夹 '{TEST_IMAGE_DIR}'")
        return

    # 获取所有图片文件
    valid_exts = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(TEST_IMAGE_DIR) if f.lower().endswith(valid_exts)]
    total_images = len(image_files)
    
    if total_images == 0:
        print(f"\n⚠ 文件夹 '{TEST_IMAGE_DIR}' 中没有图片。")
        return

    print(f"\n🔍 发现 {total_images} 张测试图片。开始逐帧评估...\n")

    correct_count = 0
    total_time = 0.0
    results = []

    # 3. 遍历推理
    for idx, filename in enumerate(image_files, 1):
        img_path = os.path.join(TEST_IMAGE_DIR, filename)
        ground_truth = extract_ground_truth(filename)
        
        try:
            img = Image.open(img_path).convert("RGB")
            
            start_time = time.time()
            # 调用混合推理逻辑
            cmd, raw, source = adapter.infer_hybrid(img)
            latency = time.time() - start_time
            
            total_time += latency
            
            is_correct = (cmd == ground_truth)
            if is_correct:
                correct_count += 1
                status = "✅ 准确"
            else:
                status = "❌ 错误"
                
            print(f"[{idx}/{total_images}] {filename} | 真实: {ground_truth.upper():<5} | 预测: {cmd.upper():<5} | 来源: {source:<12} | 耗时: {latency:.2f}s | {status}")
            
            results.append({
                "filename": filename,
                "ground_truth": ground_truth,
                "prediction": cmd,
                "source": source,
                "is_correct": is_correct,
                "latency_sec": round(latency, 2),
                "raw_output": raw
            })
            
        except Exception as e:
            print(f"[{idx}/{total_images}] {filename} 处理失败: {e}")

    # 4. 输出统计报告
    accuracy = (correct_count / total_images) * 100
    avg_latency = total_time / total_images

    print("\n" + "="*50)
    print(f"📊 {TEST_MODE} 模式 - 离线评估测试报告")
    print("="*50)
    print(f"测试样本: {total_images} 张")
    print(f"准确率 (Accuracy) : {accuracy:.2f}% ({correct_count}/{total_images})")
    print(f"平均推理耗时      : {avg_latency:.2f} 秒/张")
    print("="*50)

    # 5. 生成 CSV 记录表
    with open(report_csv, 'w', newline='', encoding='utf-8') as f:
        headers = ["filename", "ground_truth", "prediction", "source", "is_correct", "latency_sec", "raw_output"]
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(results)
        
    print(f"📄 详细明细已保存至: {report_csv}")

if __name__ == "__main__":
    main()