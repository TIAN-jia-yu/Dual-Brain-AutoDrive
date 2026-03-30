import os
import torch
from transformers import AutoProcessor, TrainingArguments, Trainer
from transformers import Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# 如果使用了量化，还需要导入 bitsandbytes
# from transformers import BitsAndBytesConfig

# ==========================================
# ⚙️ 训练配置区
# ==========================================
MODEL_ID = "/root/models/Qwen2.5-VL-7B-Instruct"  # 原始大模型路径
OUTPUT_DIR = "/root/autodl-tmp/qwen_lora_sandtable" # LoRA 权重输出路径
DATASET_JSONL = "/root/autodl-tmp/dataset_new_angle3/train.jsonl" # 预处理后的数据集

def main():
    print("=== 🚀 启动 Qwen-VL 沙盘域适配 LoRA 微调 ===")
    
    # 1. 加载处理器 (Processor)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    
    # 2. 加载基础模型 (支持 bf16 半精度训练以节省显存)
    print("📦 正在加载基础模型...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 3. 核心：注入 LoRA 适配器 (与实验指导书参数严格一致)
    # 冻结绝大部分参数，只在 Attention 层旁路训练极少量的权重
    lora_config = LoraConfig(
        r=8, 
        lora_alpha=16, 
        target_modules=["c_attn", "attn.c_proj"], # 针对 Qwen 架构的注意力层
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # 开启梯度检查点，进一步降低显存占用
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    
    print("🛠️ LoRA 注入完成！可训练参数占比：")
    model.print_trainable_parameters()

    # 4. 加载数据集 (此处省略具体 Dataset 类的展开，需根据 Qwen 官方格式重写 __getitem__)
    # train_dataset = CustomSandTableDataset(DATASET_JSONL, processor)
    train_dataset = [] # 占位符：你的图文配对数据集
    
    # 5. 设置训练超参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,   # 根据你的显存大小调整
        gradient_accumulation_steps=4,   # 累计梯度，模拟大 Batch Size
        learning_rate=2e-4,              # LoRA 通常使用较大的学习率
        logging_steps=10,                # 每 10 步打印一次 Loss
        max_steps=3000,                  # 实验指导书中提到的收敛步数
        save_steps=500,
        bf16=True,                       # 开启 bfloat16 加速
        optim="adamw_torch",
        report_to="none"                 # 关掉 wandb 等第三方记录
    )
    
    # 6. 启动 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        # data_collator=data_collator    # 需要自定义 collator 处理多模态 padding
    )
    
    print("🔥 开始训练！观察 Loss 曲线是否收敛至 1.1 附近...")
    trainer.train()
    
    # 7. 保存最终的 LoRA 权重
    trainer.save_model(os.path.join(OUTPUT_DIR, "final_lora"))
    print(f"✅ 训练圆满结束！LoRA 权重已保存至: {OUTPUT_DIR}/final_lora")

if __name__ == "__main__":
    main()