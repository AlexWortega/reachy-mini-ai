"""LLM brain with streaming and tool calling via OpenAI-compatible API (OpenRouter)."""

import json
import logging
from typing import Any, Callable, Generator, Optional

from .config import Config

logger = logging.getLogger(__name__)

ToolFunction = Callable[..., str]


class LLMBrain:
    """Streaming LLM with tool/function calling via OpenAI-compatible API."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = None
        self._tools: dict[str, ToolFunction] = {}
        self._tool_schemas: list[dict[str, Any]] = []
        self._conversation_history: list[dict[str, Any]] = []

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI

            kwargs = {"api_key": self._config.effective_api_key}
            if self._config.effective_base_url:
                kwargs["base_url"] = self._config.effective_base_url
            self._client = OpenAI(**kwargs)

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolFunction,
    ) -> None:
        self._tools[name] = handler
        self._tool_schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )
        logger.info(f"Registered tool: {name}")

    def chat_stream(
        self,
        user_message: str,
        context: str = "",
    ) -> Generator[str, None, Optional[str]]:
        """Send a message and stream the response. Handles tool calls automatically.

        Yields text chunks. Returns complete response text.
        """
        self._ensure_client()

        system_instruction = self._config.brain_system_prompt
        if context:
            system_instruction += f"\n\nТекущий контекст:\n{context}"

        self._conversation_history.append({"role": "user", "content": user_message})

        full_response = ""
        max_tool_rounds = 5

        for _ in range(max_tool_rounds):
            messages = [{"role": "system", "content": system_instruction}]
            messages.extend(self._conversation_history)

            kwargs: dict[str, Any] = {
                "model": self._config.llm_model,
                "messages": messages,
                "stream": True,
            }
            if self._tool_schemas:
                kwargs["tools"] = self._tool_schemas
                kwargs["tool_choice"] = "auto"

            stream = self._client.chat.completions.create(**kwargs)

            text_in_round = ""
            tool_calls_map: dict[int, dict] = {}

            for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is None:
                    continue

                if delta.content:
                    text_in_round += delta.content
                    full_response += delta.content
                    yield delta.content

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls_map:
                            tool_calls_map[idx] = {
                                "id": tc.id or "",
                                "name": "",
                                "arguments": "",
                            }
                        if tc.id:
                            tool_calls_map[idx]["id"] = tc.id
                        if tc.function and tc.function.name:
                            tool_calls_map[idx]["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            tool_calls_map[idx]["arguments"] += tc.function.arguments

            if not tool_calls_map:
                # No tool calls — done
                self._conversation_history.append(
                    {"role": "assistant", "content": full_response}
                )
                return full_response

            # Build assistant message with tool calls
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if text_in_round:
                assistant_msg["content"] = text_in_round
            else:
                assistant_msg["content"] = None

            tool_calls_list = []
            for idx in sorted(tool_calls_map):
                tc_data = tool_calls_map[idx]
                tool_calls_list.append(
                    {
                        "id": tc_data["id"],
                        "type": "function",
                        "function": {
                            "name": tc_data["name"],
                            "arguments": tc_data["arguments"],
                        },
                    }
                )
            assistant_msg["tool_calls"] = tool_calls_list
            self._conversation_history.append(assistant_msg)

            # Execute tool calls and add results
            for tc_info in tool_calls_list:
                tool_name = tc_info["function"]["name"]
                try:
                    tool_args = json.loads(tc_info["function"]["arguments"])
                except json.JSONDecodeError:
                    tool_args = {}

                logger.info(f"Tool call: {tool_name}({tool_args})")

                handler = self._tools.get(tool_name)
                if handler is None:
                    result = f"Error: unknown tool '{tool_name}'"
                else:
                    try:
                        result = handler(**tool_args)
                    except Exception as e:
                        result = f"Error executing {tool_name}: {e}"
                        logger.error(f"Tool error: {e}")

                self._conversation_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_info["id"],
                        "content": str(result),
                    }
                )

        return full_response

    def chat(self, user_message: str, context: str = "") -> str:
        """Non-streaming chat. Returns full response text."""
        result = ""
        gen = self.chat_stream(user_message, context)
        try:
            while True:
                chunk = next(gen)
                result += ""  # chunks accumulated via full_response in generator
        except StopIteration as e:
            return e.value or result
        return result

    def clear_history(self) -> None:
        self._conversation_history.clear()

    def trim_history(self, max_turns: int = 20) -> None:
        if len(self._conversation_history) > max_turns:
            self._conversation_history = self._conversation_history[-max_turns:]
