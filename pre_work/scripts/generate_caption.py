from pathlib import Path
import json
import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGES_ROOT = PROJECT_ROOT / "data" / "RUGD" / "images"
CAPTION_FILE = PROJECT_ROOT / "data" / "RUGD" / "metadata" / "captions.jsonl"
DEVICE = "cuda"
MODEL_NAME = "Salesforce/blip2-opt-2.7b"

processor = Blip2Processor.from_pretrained(MODEL_NAME)

model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16
).to(DEVICE)

CAPTION_FILE.parent.mkdir(parents=True, exist_ok=True)

with CAPTION_FILE.open("w", encoding="utf-8") as fp:
    for img_path in sorted(IMAGES_ROOT.rglob("*.png")):
        rel_path = img_path.relative_to(IMAGES_ROOT).as_posix()
        img = Image.open(img_path).convert("RGB")

        inputs = processor(
            images=img,
            return_tensors="pt"
        ).to(DEVICE, torch.float16)

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=30
            )

        txt = processor.batch_decode(
            out,
            skip_special_tokens=True
        )[0]

        record = {
            "image": rel_path,
            "caption": txt.strip()
        }
        fp.write(json.dumps(record, ensure_ascii=True) + "\n")
        print(rel_path, txt)
