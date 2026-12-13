from urllib.parse import urlsplit


def chat_options(base_url: str, temperature: float, *, json_mode: bool = False) -> dict:
    """Shupp rejects temperature and response_format. Prompts still request JSON."""
    if urlsplit(base_url).hostname in {"api.shupp.ru", "api.shugg.ru"}:
        return {}
    options: dict = {"temperature": temperature}
    if json_mode:
        options["response_format"] = {"type": "json_object"}
    return options
