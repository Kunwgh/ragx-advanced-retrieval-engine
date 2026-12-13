import requests


class OllamaClient:
    def __init__(
        self,
        model="llama3.2:3b",
        host="http://localhost:11434",
        temperature=0.1,
        max_tokens=300,
        timeout=120,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        try:
            response = requests.post(
                f"{self.host}/api/chat", json=payload, timeout=self.timeout
            )
            response.raise_for_status()
        except requests.ConnectionError:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve`."
            )
        except requests.HTTPError:
            raise RuntimeError(
                f"Ollama returned an error ({response.status_code}). "
                f"Is the model pulled? Run `ollama pull {self.model}`."
            )
        return response.json()["message"]["content"].strip()