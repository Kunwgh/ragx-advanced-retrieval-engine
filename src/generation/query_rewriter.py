SYSTEM = (
    "Rewrite the user's latest question as ONE standalone question for a document "
    "search engine. Replace pronouns (he, she, it, they) with names from the earlier "
    "questions, and spell out vague words (for example 'currently' becomes 'current "
    "job and employer'). Keep names and numbers. Output only the question, nothing else."
)


class QueryRewriter:
    def __init__(self, llm):
        self.llm = llm

    def rewrite(self, question: str, history=None) -> str:
        history = [h for h in (history or []) if h.strip()][-3:]
        earlier = "\n".join(f"- {h}" for h in history) or "- (none)"
        user = f"Earlier questions:\n{earlier}\n\nLatest question: {question}"
        try:
            rewritten = self.llm.chat(SYSTEM, user).strip().strip('"')
        except RuntimeError:
            return question
        # Fall back to the original if the model rambles or returns nothing
        if not rewritten or len(rewritten) > 300 or "\n" in rewritten:
            return question
        return rewritten