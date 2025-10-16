"""LLM-powered parsing and feature extraction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd
import torch
from pydantic import BaseModel, Field, ValidationError


class ParsedRecord(BaseModel):
    sample_id: int
    brand: Optional[str] = None
    item_name: Optional[str] = None
    value: Optional[float] = Field(default=None, ge=0)
    unit: Optional[str] = None
    pack_count: Optional[float] = Field(default=None, ge=0)
    normalized_quantity: Optional[float] = Field(default=None, ge=0)
    unit_family: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    raw_response: Optional[str] = None


def build_prompt(catalog_content: str, tokenizer=None) -> str:
    """Build instruction prompt for Qwen models."""
    # Qwen models work better with direct instruction format
    prompt = f"""Extract product information and return valid JSON only.

Catalog text:
{catalog_content}

Return JSON with these fields:
- brand: brand name (string or null)
- item_name: product name (string)
- value: numeric value (number or null)
- unit: measurement unit (string or null)
- pack_count: number in pack (number or null)
- normalized_quantity: total quantity (number or null)
- unit_family: volume/mass/count/length (string or null)
- confidence: 0.0-1.0 (number)

JSON:"""
    
    # Try chat template if available
    if tokenizer and hasattr(tokenizer, 'apply_chat_template'):
        try:
            messages = [{"role": "user", "content": prompt}]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except:
            pass
    
    return prompt


class HFInferenceClient:
    """Thin wrapper around Hugging Face transformers for local inference."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda:0",
        **generate_kwargs: Any,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device_request = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if device == "auto":
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=dtype,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            self.primary_device = torch.device(self.model.device)
        else:
            resolved_device = (
                torch.device(device)
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map={"": resolved_device} if resolved_device.type == "cuda" else None,
                torch_dtype=torch.float16 if resolved_device.type == "cuda" else torch.float32,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            if resolved_device.type == "cuda":
                self.model.to(resolved_device)
            self.primary_device = resolved_device

        self.model.eval()
        
        # Setup tokenizer padding
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.generate_kwargs = {
            "max_new_tokens": generate_kwargs.get("max_new_tokens", 512),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": False,
            "num_beams": 1,
        }
        self.generate_kwargs.update(generate_kwargs)

    def generate(self, prompts: Sequence[str]) -> List[str]:
        if not prompts:
            return []
        
        # Generate one at a time to avoid issues
        results = []
        with torch.inference_mode():
            for prompt in prompts:
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    padding=False,
                    truncation=True,
                    max_length=2048,
                ).to(self.primary_device)
                
                # Explicitly create attention mask
                attention_mask = inputs["attention_mask"]
                
                try:
                    outputs = self.model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=attention_mask,
                        **self.generate_kwargs,
                    )
                    gen_tokens = outputs[0, inputs["input_ids"].shape[1]:]
                    text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                    results.append(text.strip())
                except Exception as e:
                    print(f"Generation error: {e}")
                    results.append("")
        
        return results


def parse_batch(rows: List[Dict[str, Any]], client: HFInferenceClient) -> List[ParsedRecord]:
    prompts = [build_prompt(r["catalog_content"], client.tokenizer) for r in rows]
    generations = client.generate(prompts)
    parsed: List[ParsedRecord] = []
    for row, generation in zip(rows, generations):
        # Try to extract JSON from the response
        data = {}
        raw_gen = generation.strip()
        
        try:
            # Try direct JSON parsing
            data = json.loads(raw_gen)
        except json.JSONDecodeError:
            # Try to find JSON in the response
            json_start = raw_gen.find('{')
            json_end = raw_gen.rfind('}')
            if json_start != -1 and json_end != -1 and json_end > json_start:
                try:
                    data = json.loads(raw_gen[json_start:json_end+1])
                except json.JSONDecodeError:
                    pass

        data["sample_id"] = row["sample_id"]
        data["raw_response"] = generation or None
        try:
            parsed.append(ParsedRecord(**data))
        except ValidationError as exc:
            fallback = {field: None for field in ParsedRecord.__fields__}
            fallback["sample_id"] = row["sample_id"]
            fallback["raw_response"] = generation or None
            parsed.append(ParsedRecord(**fallback))
    return parsed


def save_records(records: List[ParsedRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(r.model_dump() for r in records)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(records)} records to {output_path}")

