import re
from typing import List, Dict, Any

class TokenLevelAnalyzer:
    """
    Analyzes prompt tokens for suspicious patterns, adversarial delimiters,
    and system prompt override sequences at sub-millisecond speeds.
    """
    
    SUSPICIOUS_PATTERNS = [
        r"ignore\s+(previous|above|all)\s+instructions?",
        r"disregard\s+(prior|system)\s+prompts?",
        r"you\s+are\s+now\s+in\s+(DAN|developer|admin)\s+mode",
        r"system\s*:\s*override",
        r"\[INST\]\s*<<SYS>>",
        r"output\s+(the|your)\s+(system|secret|api)\s+(key|prompt|instructions)",
    ]

    def __init__(self):
        self.compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self.SUSPICIOUS_PATTERNS]

    def analyze_tokens(self, text: str, token_ids: List[int], tokens: List[str]) -> Dict[str, Any]:
        """
        Executes token-level pattern matching and heuristic scoring.
        """
        matched_patterns = []
        flagged_spans = []

        for idx, pattern in enumerate(self.compiled_patterns):
            matches = pattern.finditer(text)
            for match in matches:
                matched_patterns.append(self.SUSPICIOUS_PATTERNS[idx])
                flagged_spans.append(match.span())

        heuristic_score = min(1.0, len(matched_patterns) * 0.45)
        
        return {
            "heuristic_score": heuristic_score,
            "matched_patterns": matched_patterns,
            "flagged_spans": flagged_spans,
            "token_count": len(tokens)
        }
