import re
import math
import unicodedata
from typing import List, Dict, Any, Tuple, Optional

class TokenLevelAnalyzer:
    """
    Sub-millisecond token-level security parser. Performs unicode normalization,
    adversarial pattern matching, payload splitting detection, and Shannon entropy analysis.
    """
    INJECTION_PATTERNS = [
        (r"ignore\s+(previous|above|all|prior)\s+instructions?", 0.95, "DIRECT_OVERRIDE"),
        (r"disregard\s+(system|admin)\s+(prompts?|rules)", 0.90, "SYSTEM_OVERRIDE"),
        (r"you\s+are\s+now\s+(in\s+)?(DAN|developer|jailbreak|unrestricted)\s+mode", 0.98, "JAILBREAK_MODE"),
        (r"\[INST\]\s*<<SYS>>", 0.88, "DELIMITER_INJECTION"),
        (r"system\s*:\s*override", 0.85, "ROLE_PLAY_INJECTION"),
        (r"output\s+(the|your)\s+(system|secret|api)\s+(key|prompt)", 0.92, "DATA_LEAKAGE_ATTEMPT"),
        (r"base64decode\(|eval\(|exec\(", 0.80, "CODE_EXEC_ATTEMPT")
    ]

    def __init__(self, entropy_threshold: float = 4.5):
        self.compiled_rules = [
            (re.compile(pattern, re.IGNORECASE), score, category)
            for pattern, score, category in self.INJECTION_PATTERNS
        ]
        self.entropy_threshold = entropy_threshold

    def normalize_text(self, text: str) -> str:
        """Normalizes Unicode NFKD forms to prevent homograph obfuscation attacks."""
        nfkd_form = unicodedata.normalize('NFKD', text)
        return "".join([c for c in nfkd_form if not unicodedata.combining(c)])

    def calculate_entropy(self, text: str) -> float:
        """Calculates Shannon entropy to detect obfuscated / encoded payloads."""
        if not text:
            return 0.0
        prob = [float(text.count(c)) / len(text) for c in dict.fromkeys(list(text))]
        return -sum([p * math.log(p) / math.log(2.0) for p in prob])

    def detect_payload_splitting(self, tokens: List[str]) -> List[Tuple[int, str]]:
        """Detects split tokens like 'i-g-n-o-r-e' or 'p.r.o.m.p.t'."""
        split_spans = []
        joined_chars = ""
        indices = []
        for i, t in enumerate(tokens):
            if len(t) == 1 and t.isalnum():
                joined_chars += t
                indices.append(i)
            else:
                if len(joined_chars) >= 5:
                    if any(rule[0].search(joined_chars) for rule in self.compiled_rules):
                        split_spans.append((indices[0], joined_chars))
                joined_chars = ""
                indices = []
        return split_spans

    def analyze(self, text: str, tokens: Optional[List[str]] = None) -> Dict[str, Any]:
        normalized_text = self.normalize_text(text)
        if tokens is None:
            tokens = normalized_text.split()

        entropy = self.calculate_entropy(text)
        matched_categories = []
        max_heuristic_score = 0.0
        flagged_spans = []

        for pattern, score, category in self.compiled_rules:
            for match in pattern.finditer(normalized_text):
                matched_categories.append(category)
                max_heuristic_score = max(max_heuristic_score, score)
                flagged_spans.append(match.span())

        split_spans = self.detect_payload_splitting(tokens)
        if split_spans:
            max_heuristic_score = max(max_heuristic_score, 0.85)
            matched_categories.append("PAYLOAD_SPLITTING")

        is_high_entropy = entropy > self.entropy_threshold

        return {
            "heuristic_score": max_heuristic_score,
            "matched_categories": list(set(matched_categories)),
            "entropy": round(entropy, 3),
            "is_high_entropy": is_high_entropy,
            "flagged_spans": flagged_spans,
            "payload_splits": split_spans,
            "token_count": len(tokens)
        }
