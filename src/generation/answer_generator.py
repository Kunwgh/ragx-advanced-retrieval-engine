from src.generation.context_builder import build_context
from src.generation.prompt_templates import SYSTEM_PROMPT, USER_TEMPLATE


class AnswerGenerator:
    def __init__(self, llm):
        self.llm = llm

    def generate(self, question: str, chunks) -> str:
        user_prompt = USER_TEMPLATE.format(
            context=build_context(chunks), question=question
        )
        return self.llm.chat(SYSTEM_PROMPT, user_prompt)