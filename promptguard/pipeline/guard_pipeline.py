from typing import Dict, Any, List, Optional
import logging
from promptguard.tokenizer.token_analyzer import TokenLevelAnalyzer
from promptguard.engine.onnx_inference import ONNXInferenceEngine, InspectionResult

logger = logging.getLogger(__name__)

class PromptGuardPipeline:
    """
    Production-grade Prompt Injection Guard Pipeline combining sub-millisecond regex token analysis,
    entropy scoring, and 60M-parameter DistilBERT ONNX neural classification.
    """
    def __init__(
        self,
        onnx_model_path: Optional[str] = None,
        threshold: float = 0.70,
        enable_sanitization: bool = True
    ):
        self.analyzer = TokenLevelAnalyzer()
        self.onnx_engine = ONNXInferenceEngine(model_path=onnx_model_path, threshold=threshold)
        self.enable_sanitization = enable_sanitization
        self.threshold = threshold

    def sanitize_prompt(self, prompt: str, result: InspectionResult) -> str:
        """Sanitizes malicious sequences or strips flagged injection payloads."""
        sanitized = prompt
        for category in result.categories:
            if category == "DIRECT_OVERRIDE":
                sanitized = "[REDACTED_OVERRIDE_ATTEMPT]"
            elif category == "JAILBREAK_MODE":
                sanitized = "[REDACTED_JAILBREAK_ATTEMPT]"
        return sanitized

    def inspect(self, prompt: str) -> Dict[str, Any]:
        """
        Main inspection entry point for downstream LLM gateways.
        Returns detailed security payload dictionary.
        """
        if not prompt or not prompt.strip():
            return {
                "is_injection": False,
                "risk_score": 0.0,
                "sanitized_prompt": "",
                "status": "PASSED_EMPTY"
            }

        # Step 1: Tokenizer Heuristic & Entropy Analysis
        heuristic_res = self.analyzer.analyze(prompt)

        # Step 2: ONNX Engine Neural Pass
        inspection_res = self.onnx_engine.process_prompt(prompt, heuristic_res)

        # Step 3: Sanitization / Blocking Decision
        sanitized_prompt = prompt
        if inspection_res.is_injection and self.enable_sanitization:
            sanitized_prompt = self.sanitize_prompt(prompt, inspection_res)

        return {
            "is_injection": inspection_res.is_injection,
            "risk_score": inspection_res.risk_score,
            "confidence": inspection_res.confidence,
            "latency_ms": inspection_res.latency_ms,
            "flagged_tokens": inspection_res.flagged_tokens,
            "categories": inspection_res.categories,
            "entropy": heuristic_res["entropy"],
            "sanitized_prompt": sanitized_prompt,
            "engine": inspection_res.engine_type
        }
