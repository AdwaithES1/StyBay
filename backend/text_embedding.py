import torch
from transformers import CLIPProcessor, CLIPModel , AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import requests
from io import BytesIO
#Loads CLIP model and processor
model_name = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(model_name)
clip_processor = CLIPProcessor.from_pretrained(model_name)

clip_model.eval()

def get_text_embedding(text: str) -> torch.Tensor:

    inputs = clip_processor(
        text = [text],
        return_tensors = "pt",
        padding = True,
        max_length = clip_processor.tokenizer.model_max_length,
        truncation = True
    )
    with torch.no_grad():
          text_features = clip_model.get_text_features(
              input_ids=inputs["input_ids"],
              attention_mask=inputs["attention_mask"]
          )
    text_embed = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
    return text_embed.squeeze()

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

#Loading qwen
qwen_name = "Qwen/Qwen2.5-1.5B-Instruct"

qwen_tokenizer = AutoTokenizer.from_pretrained(
    qwen_name,
    trust_remote_code=True
)

qwen_model = AutoModelForCausalLM.from_pretrained(
    qwen_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

qwen_model.eval()

#Function which user text input and make it into a concise sentence without loosing information so that CLIP model can understand easily.
def rewrite_text_for_clip(user_text: str) -> str:
    system_prompt = (
        "Rewrite the user text into a short natural description suitable for CLIP embedding. "
        "Preserve all fashion context and avoid adding new facts. "
        "Output must be a single simple sentence between 8 and 18 words. "
        "Do not include instruction words like describe, show, or find. "
        "Keep important details such as color, style, pattern, and clothing type."
        "Do not infer or replace traditional clothing with western clothing or vice versa, that is dont add new keywords or different types of clothing. "
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]

    text = qwen_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = qwen_tokenizer(text, return_tensors="pt").to(qwen_model.device)

    with torch.no_grad():
        outputs = qwen_model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            temperature=0.0,
            eos_token_id=qwen_tokenizer.eos_token_id
        )

    decoded = qwen_tokenizer.decode(outputs[0], skip_special_tokens=True)

    return decoded.strip()

def get_user_text_embedding(user_text: str):
    

    # Step 1: rewrite using Qwen
    rewritten_text = rewrite_text_for_clip(user_text)

    # Step 2: embed rewritten text using CLIP
    embedding = get_text_embedding(rewritten_text)

    return {
        "raw_text": user_text,
        "rewritten_text": rewritten_text,
        "embedding": embedding
    }


