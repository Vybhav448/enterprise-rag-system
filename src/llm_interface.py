"""
LLMInterface module for enterprise RAG system

- Loads local LLMs via Huggingface transformers (e.g. Mistral, Llama 2, Phi)
- Multiple prompt templates (QA, summarization, extraction, and custom)
- Streaming and regular completion support
- Robust error handling, logging, and device detection
- Config-driven, type-safe, and ready for integration

Example usage:
    from src.llm_interface import LLMInterface
    llm = LLMInterface(model_name='mistral-7b', device='cuda')
    answer = llm.generate(context="...", query="...", max_tokens=256)
    for token in llm.generate_stream(context="...", query="..."):
        print(token, end="", flush=True)
"""

import logging
from typing import List, Dict, Callable, Generator, Optional, Any
import time

_logger = logging.getLogger(__name__)

try:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TextIteratorStreamer,
        pipeline,
        GenerationConfig,
    )
except ImportError:
    raise ImportError("transformers, torch required. Install with: pip install transformers torch")

_PROMPT_TEMPLATES: Dict[str, Callable[[str, str], str]] = {
    "RAG_QA": lambda context, question: (
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    ),
    "SUMMARIZATION": lambda context, _: (
        f"Context:\n{context}\n\nSummarize the above context:"
    ),
    "EXTRACTION": lambda context, _: (
        f"Extract important information from the following context:\n{context}\n"
    ),
}

_DEFAULT_MODEL_MAP = {
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.2",
    "llama-2-7b": "meta-llama/Llama-2-7b-hf",
    "phi-2": "microsoft/phi-2",
}

def _auto_device(device: Optional[str] = None) -> str:
    try:
        if device and device in ("cuda", "cpu"):
            return device
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

class LLMInterface:
    """
    Local LLM interface using Huggingface Transformers.

    Supports RAG prompt templates, streaming, error recovery, logging.
    """

    def __init__(
        self,
        model_name: str = "mistral-7b",
        device: Optional[str] = None,
        template: str = "RAG_QA",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 256
    ):
        """
        Initialize LLMInterface.

        Args:
            model_name (str): Model name or HF repo. ("mistral-7b", "llama-2-7b", "phi-2", or HF ID)
            device (str): 'cuda' or 'cpu' (auto if None)
            template (str): Initial prompt template key
            temperature (float): Generation temperature
            top_p (float): Top-p sampling
            max_tokens (int): Max tokens for each response
        """
        self.model_name = model_name
        self.device = _auto_device(device)
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

        # Prompt template system
        self.prompt_templates: Dict[str, Callable[[str, str], str]] = dict(_PROMPT_TEMPLATES)
        self.template_key = template if template in self.prompt_templates else "RAG_QA"

        # Model selection
        model_id = _DEFAULT_MODEL_MAP.get(model_name, model_name)

        try:
            _logger.info(f"Loading model '{model_id}' on {self.device}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device=="cuda" else torch.float32,
                device_map="auto" if self.device=="cuda" else {"": "cpu"}
            )
            self.model.eval()
            _logger.info(f"LLMInterface loaded model '{self.model_name}'")
        except Exception as e:
            _logger.error(f"Failed to load LLM ({model_id}): {e}")
            raise

    def set_prompt_template(self, template: str) -> None:
        """
        Set the prompt template by key (RAG_QA, SUMMARIZATION, EXTRACTION, or custom).

        Args:
            template (str): Template key or custom Jinja-style string
        """
        if template in self.prompt_templates:
            self.template_key = template
            _logger.info(f"Set LLM prompt template to: {template}")
        else:
            # Accepts a string as a literal custom template: context will be {{context}}, question will be {{query}}
            def custom_func(context: str, query: str) -> str:
                return template.replace("{{context}}", context or "").replace("{{query}}", query or "")
            t_key = f"custom_{int(time.time())}"
            self.prompt_templates[t_key] = custom_func
            self.template_key = t_key
            _logger.info(f"Registered custom prompt template: {template[:30]}...")

    def get_available_templates(self) -> List[str]:
        """
        List available template keys.
        """
        return list(self.prompt_templates.keys())

    def _format_prompt(self, context: str, query: str) -> str:
        try:
            return self.prompt_templates[self.template_key](context, query)
        except Exception as e:
            _logger.warning(f"Falling back to RAG_QA template: {e}")
            return _PROMPT_TEMPLATES["RAG_QA"](context, query)

    def generate(
        self,
        context: str,
        query: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        timeout: Optional[float] = None
    ) -> str:
        """
        Generate a completion given a prompt.

        Args:
            context (str): Source/context for prompt
            query (str): User query for prompt
            max_tokens (int): Output token limit
            temperature (float): Temp override
            top_p (float): Top-p override
            timeout (float): Max time in seconds

        Returns:
            str: Model completion
        """
        prompt = self._format_prompt(context, query)
        _logger.info(f"Prompt: {prompt[:100]}...")

        temp = temperature if temperature is not None else self.temperature
        topp = top_p if top_p is not None else self.top_p
        max_new_tokens = max_tokens if max_tokens is not None else self.max_tokens

        # Tokenize and check token counts
        try:
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
            input_tokens = input_ids.shape[1]
            if input_tokens + max_new_tokens > getattr(self.model.config, "max_position_embeddings", 4096):
                max_new_tokens = getattr(self.model.config, "max_position_embeddings", 4096) - input_tokens
                max_new_tokens = max(1, max_new_tokens)
        except Exception as e:
            _logger.warning(f"Token check failed: {e}")
            max_new_tokens = self.max_tokens

        # Actual generation
        try:
            with torch.no_grad():
                output_ids = self.model.generate(
                    self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device),
                    do_sample=True,
                    temperature=temp,
                    top_p=topp,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                response = self.tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
                _logger.info(f"LLM response: {response[:100]}...")
                return response
        except Exception as e:
            _logger.error(f"Generation failed: {e}")
            raise

    def generate_stream(
        self,
        context: str,
        query: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        timeout: Optional[float] = None
    ) -> Generator[str, None, None]:
        """
        Stream tokens from the LLM incrementally (generator).

        Args: same as generate()

        Yields:
            str: Token-by-token or chunked output
        """
        prompt = self._format_prompt(context, query)
        _logger.info(f"Streaming prompt: {prompt[:100]}...")

        temp = temperature if temperature is not None else self.temperature
        topp = top_p if top_p is not None else self.top_p
        max_new_tokens = max_tokens if max_tokens is not None else self.max_tokens

        try:
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            gen_config = GenerationConfig(
                do_sample=True,
                temperature=temp,
                top_p=topp,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            import threading
            def _gen_thread():
                try:
                    self.model.generate(
                        **inputs,
                        streamer=streamer,
                        generation_config=gen_config,
                    )
                except Exception as e:
                    _logger.error(f"Streamer thread error: {e}")

            t = threading.Thread(target=_gen_thread)
            t.start()
            for new_text in streamer:
                yield new_text
            t.join()
        except Exception as e:
            _logger.error(f"Streaming failed: {e}")
            raise

    def __repr__(self):
        return f"LLMInterface(model_name={self.model_name}, template={self.template_key})"


# # === Example Usage ===
# if __name__ == "__main__":
#     import logging
#     logging.basicConfig(level=logging.INFO)
#     # Demo with Mistral or a small local model
#     # llm = LLMInterface(model_name="mistral-7b", device="cpu", template="RAG_QA")
#     llm = LLMInterface(model_name='sshleifer/tiny-gpt2', device='cpu')
#
#     context = "India is the largest democracy."
#     q = "Where is the largest democracy?"
#     print("== Completion ==")
#     print(llm.generate(context, q, max_tokens=64))
#
#     print("== Streaming ==")
#     for t in llm.generate_stream(context, q, max_tokens=64):
#         print(t, end='', flush=True)
#
#     print("\n== Templates ==")
#     print("Available:", llm.get_available_templates())
#     llm.set_prompt_template("SUMMARIZATION")
#     print(llm.generate(context, "", max_tokens=40))
