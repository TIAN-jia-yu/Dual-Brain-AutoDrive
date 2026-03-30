import torch
import clip 
import chromadb
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer
import os, time
from typing import Tuple, Optional, Literal

# === 指令标准化转换 (输出小写格式) ===
def map_output_to_cmd(text: str) -> Literal["fw", "left", "right", "stop"]:
    """将所有输入（DB标签、模型原生输出）统一映射为小写硬件指令"""
    t = (text or "").strip().lower()
    
    # 1. 直接匹配映射
    mapping = {
        "fw": "fw",
        "forward": "fw",
        "left": "left",
        "tl": "left",
        "right": "right",
        "tr": "right",
        "stop": "stop"
    }
    if t in mapping:
        return mapping[t]

    # 2. 关键字模糊匹配
    keywords = {
        "left": ["左转", "left", "tl", "turn left"],
        "right": ["右转", "right", "tr", "turn right"],
        "fw": ["直行", "前进", "fw", "forward", "go straight", "straight"],
    }

    found = []
    for cmd, kws in keywords.items():
        for kw in kws:
            if kw in t:
                found.append((t.find(kw), cmd))
    
    if not found:
        return "stop"
    
    # 优先识别转弯指令
    for _, cmd in sorted(found, key=lambda x: x[0]):
        if cmd in ("left", "right"):
            return cmd
    return sorted(found, key=lambda x: x[0])[0][1]


class HybridLLMAdapter:
    def __init__(
        self, 
        llm_model_path: str = "/root/autodl-tmp/models/MiniCPM-V-2_6-int4", 
        clip_model_name: str = "/root/.cache/clip/ViT-B-32.pt", 
        db_path: str = "/root/autodl-tmp/experience_db_ultimate", 
        device: str = "cuda"
    ):
        self.device = device
        self.llm_path = llm_model_path
        self.clip_model_name = clip_model_name
        
        # 默认阈值设置
        self.DB_SIMILARITY_THRESHOLD = 0.90
        self.CLIP_CONF_THRESHOLD = 0.85
        
        # 初始化数据库
        print(f"[INIT] 连接终极经验库: {db_path}")
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="experience_library", 
            metadata={"hnsw:space": "cosine"}
        )
        
        self.vlm_pipeline = None
        self.clip_pipeline = None
        
        # CLIP 候选标签 (色彩锚定终极版)
        self.clip_labels = [
            "a first-person driving view of a straight track, with a straight yellow directional line ahead, flanked by red and white boundaries and black walls.",
            "a first-person driving view of a track, where the yellow directional line, red and white boundaries, and black walls curve sharply to the left.",
            "a first-person driving view of a track, where the yellow directional line, red and white boundaries, and black walls curve sharply to the right.",
            "a first-person driving view where the path is completely blocked directly ahead by a black wall or red boundaries."
        ]

        # 映射关系确保输出小写指令
        self.label_to_cmd = {
            self.clip_labels[0]: "fw",
            self.clip_labels[1]: "left",
            self.clip_labels[2]: "right",
            self.clip_labels[3]: "stop"
        }

    def _load_clip(self):
        if self.clip_pipeline is None:
            print(f"[INIT] 加载 CLIP: {self.clip_model_name}")
            import clip
            model, preprocess = clip.load(self.clip_model_name, device=self.device)
            self.clip_pipeline = (model, preprocess)

    def _load_vlm(self):
        if self.vlm_pipeline is None:
            print(f"[INIT] 正在加载视觉大模型 MiniCPM-V: {self.llm_path}")
            tokenizer = AutoTokenizer.from_pretrained(self.llm_path, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                self.llm_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="cuda"
            ).eval()
            self.vlm_pipeline = (model, tokenizer)
            print("[INIT] 大模型加载完毕！")

    @torch.inference_mode()
    def _get_image_embedding(self, image: Image.Image) -> list:
        self._load_clip()
        model, preprocess = self.clip_pipeline
        img_input = preprocess(image).unsqueeze(0).to(self.device)
        feature = model.encode_image(img_input)
        feature /= feature.norm(dim=-1, keepdim=True)
        return feature.cpu().numpy().flatten().tolist()

    def _query_db(self, image: Image.Image) -> Tuple[Optional[str], float]:
        """第一层：检索库匹配"""
        current_vec = self._get_image_embedding(image)
        results = self.collection.query(query_embeddings=[current_vec], n_results=1)
        if not results['ids'] or not results['ids'][0]:
            return None, 0.0
        similarity = 1.0 - results['distances'][0][0]
        raw_cmd = results['metadatas'][0][0].get('control_cmd', 'stop')
        return map_output_to_cmd(raw_cmd), similarity

    @torch.inference_mode()
    def _infer_clip_zero_shot(self, image: Image.Image) -> Tuple[str, float]:
        """第二层：直觉分类"""
        self._load_clip()
        model, preprocess = self.clip_pipeline
        img_input = preprocess(image).unsqueeze(0).to(self.device)
        text_inputs = clip.tokenize(self.clip_labels).to(self.device)
        logits_per_image, _ = model(img_input, text_inputs)
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]
        idx = probs.argmax()
        return self.label_to_cmd[self.clip_labels[idx]], float(probs[idx])

    @torch.inference_mode()
    def _infer_vlm_reasoning(self, image: Image.Image) -> str:
        """第三层：大模型推理 (MiniCPM 原生 Chat 模式)"""
        self._load_vlm()
        model, tokenizer = self.vlm_pipeline

        safe_image = image.copy().convert("RGB").resize((448, 448))
        
        system_prompt = (
            "You are an autonomous driving agent. Look at this first-person view from a toy car. "
            "The track has a yellow directional line, red and white boundaries, and black walls. "
            "Based on the visual information, you must output ONLY ONE of the following strictly lowercase commands: "
            "'fw' (forward), 'left', 'right', or 'stop'. "
            "Do not output any other text, explanation, or punctuation."
        )
        
        msgs = [{'role': 'user', 'content': system_prompt}]
        
        try:
            res = model.chat(
                image=safe_image,
                msgs=msgs,
                tokenizer=tokenizer,
                sampling=False,   # 贪心解码
                temperature=0.0
            )
            return res.strip()
        except Exception as e:
            print(f"[ERR] 大模型推理失败: {e}")
            return "stop"

    def _save_to_experience(self, image: Image.Image, cmd: str, source_raw: str):
        """【核心进化功能】：将大模型的成功推理结果存入 ChromaDB，实现知识反哺"""
        try:
            # 1. 提取当前帧的视觉特征向量
            vector = self._get_image_embedding(image)
            
            # 2. 生成基于时间戳的唯一 ID
            doc_id = f"exp_{int(time.time() * 1000)}"
            
            # 3. 存入 Collection
            self.collection.add(
                ids=[doc_id],
                embeddings=[vector],
                metadatas=[{
                    "control_cmd": cmd,
                    "source": "LLM-Teacher",           # 标记这是由大模型指导的经验
                    "raw_reasoning": source_raw[:100]  # 保留原始输出片段供追溯
                }]
            )
            print(f"🔄 [AUTO-OPTIMIZE] 新经验已内化入库: ID={doc_id}, 动作={cmd.upper()}")
        except Exception as e:
            print(f"❌ [ERR] 自动优化入库失败: {e}")

    def infer_hybrid(self, image: Image.Image) -> Tuple[str, str, str]:
        # --- 1. 数据库匹配 (System 1: 记忆检索) ---
        db_cmd, db_sim = self._query_db(image)
        print(f"[DB Search] 匹配相似度: {db_sim:.4f}") 
        if db_sim >= self.DB_SIMILARITY_THRESHOLD:
            print(f">>> 命中数据库经验: {db_cmd}")
            return db_cmd, f"DB Match ({db_sim:.2f})", "Experience-DB"

        # --- 2. CLIP 直觉 (System 1: 零样本直觉) ---
        clip_cmd, clip_conf = self._infer_clip_zero_shot(image)
        print(f"[CLIP] 建议指令: {clip_cmd} | 置信度: {clip_conf:.4f}") 
        
        if clip_conf >= self.CLIP_CONF_THRESHOLD:
            print(f">>> 触发 CLIP 快速分类: {clip_cmd}")
            return clip_cmd, f"CLIP Confident ({clip_conf:.2f})", "CLIP"

        # --- 3. 大模型推理 (System 2: 专家慢思考) ---
        print(f"⚠️ [HYBRID] 常规手段失效，启动大模型视觉推理...")
        raw_output = self._infer_vlm_reasoning(image)
        
        # 提取标准指令
        std_cmd = map_output_to_cmd(raw_output)
        print(f"🧠 [LLM-AD] 最终决策: {std_cmd.upper()} | 原始输出: {raw_output}")
        
        # --- 4. 自主进化 (数据飞轮) ---
        # 只要大模型输出了明确的有效动作 (不仅限于 stop 的常规失效)，就把经验存进数据库
        if std_cmd in ["fw", "left", "right", "stop"]:
            self._save_to_experience(image, std_cmd, raw_output)
            
        return std_cmd, raw_output, "MiniCPM-V"