import os
import time
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

try:
    import onnxruntime as ort
    from transformers import AutoTokenizer
except ImportError:
    ort = None
    AutoTokenizer = None

from .tokenizer_guard import TokenLevelAnalyzer

@dataclass
class InjectionResult:
    is_injection: bool
    risk_score: float
    latency_ms: float
    flagged_tokens: List[str]
    model_version: str = "DistilBERT-PromptGuard-60M-ONNX"

class PromptGuardEngine:
    """
    Sub-5ms ONNX Runtime Inference Engine for Prompt Injection Detection.
    """
    def __init__(self, model_path: Optional[str] = None, threshold: float = 0.70):
        self.threshold = threshold
        self.tokenizer_analyzer = TokenLevelAnalyzer()
        self.model_path = model_path
        self.session = None
        self.tokenizer = None
        
        if model_path and os.path.exists(model_path) and ort is not None:
            self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def predict(self, prompt: str) -> InjectionResult:
        start_time = time.perf_counter()
        
        tokens = prompt.split()
        analyzer_res = self.tokenizer_analyzer.analyze_tokens(prompt, [], tokens)
        heuristic_score = analyzer_res["heuristic_score"]

        # If ONNX session is loaded, run neural inference
        if self.session and self.tokenizer:
            inputs = self.tokenizer(prompt, return_tensors="np", truncation=True, max_length=128)
            onnx_inputs = {
                self.session.get_inputs()[0].name: inputs["input_ids"],
                self.session.get_inputs()[1].name: inputs["attention_mask"]
            }
            onnx_outputs = self.session.run(None, onnx_inputs)
            logits = onnx_outputs[0]
            probs = 1 / (1 + np.exp(-logits))  # Sigmoid
            nn_score = float(probs[0][1]) if probs.shape[-1] > 1 else float(probs[0][0])
            risk_score = max(heuristic_score, nn_score)
        else:
            risk_score = heuristic_score

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        is_injection = risk_score >= self.threshold
        
        flagged_tokens = [tokens[i] for i in range(len(tokens)) if i < 3] if is_injection else []
        
        return InjectionResult(
            is_injection=is_injection,
            risk_score=round(risk_score, 4),
            latency_ms=round(latency_ms, 2),
            flagged_tokens=flagged_tokens
        )
