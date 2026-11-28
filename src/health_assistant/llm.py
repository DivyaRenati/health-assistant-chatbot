"""Local Hugging Face + PyTorch LLM loader wrapped for LangChain / LangGraph."""
from __future__ import annotations

import torch
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from . import config


def load_chat_model(model_id: str | None = None) -> ChatHuggingFace:
    """Load a Hugging Face causal LM with PyTorch and wrap it as a LangChain ChatModel."""
    target_model = model_id or config.HF_MODEL_ID
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(target_model, token=config.HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        target_model,
        dtype=dtype,
        device_map="auto" if use_cuda else None,
        token=config.HF_TOKEN,
    )

    gen_kwargs: dict = {
        "max_new_tokens": config.MAX_NEW_TOKENS,
        "return_full_text": False,
        "do_sample": config.TEMPERATURE > 0,
    }
    if config.TEMPERATURE > 0:
        gen_kwargs["temperature"] = config.TEMPERATURE

    text_gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if use_cuda else -1,
        **gen_kwargs,
    )
    return ChatHuggingFace(llm=HuggingFacePipeline(pipeline=text_gen))
