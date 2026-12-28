from ..core.trace import (
    AttributeValue,
    Attributes,
    Tracer,
    clip_content,
    error_type,
)
from ..core.types import (
    ChatOptions,
    ChatRequest,
    ChatResult,
    Model,
    to_api_dict,
)
from .retry import classify_error


def _model_error_type(error: BaseException) -> str:
    kind = classify_error(error).kind
    if kind != "unknown":
        return kind
    return error_type(error)


def split_model_name(name: str) -> tuple[str, str]:
    prefix, separator, rest = name.partition(":")
    if not separator:
        return name, name
    return prefix, rest or prefix


class TracedModel:
    def __init__(
        self,
        model: Model,
        tracer: Tracer,
        *,
        provider: str | None = None,
        capture_content: bool = False,
        max_content_chars: int = 4000,
    ) -> None:
        self.name = model.name
        self._model = model
        self.tracer = tracer
        self.provider = provider
        self.capture_content = capture_content
        self.max_content_chars = max_content_chars

    def chat(
        self,
        request: ChatRequest,
        options: ChatOptions | None = None,
    ) -> ChatResult:
        inferred_provider, request_model = split_model_name(self.name)
        provider = self.provider or inferred_provider
        attributes: Attributes = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": request_model,
            "delve.request.message_count": len(request.messages),
        }
        if request.tools:
            attributes["delve.request.tool_count"] = len(request.tools)
        optional: dict[str, AttributeValue] = {}
        if request.temperature is not None:
            optional["gen_ai.request.temperature"] = request.temperature
        if request.top_p is not None:
            optional["gen_ai.request.top_p"] = request.top_p
        if request.max_tokens is not None:
            optional["gen_ai.request.max_tokens"] = request.max_tokens
        if request.stop:
            optional["gen_ai.request.stop_sequences"] = list(request.stop)
        attributes.update(optional)
        if self.capture_content:
            attributes["gen_ai.input.messages"] = clip_content(
                [to_api_dict(message) for message in request.messages],
                self.max_content_chars,
            )

        with self.tracer.span(
            f"chat {request_model}",
            attributes,
            kind="client",
            classifier=_model_error_type,
        ) as active:
            result = self._model.chat(request, options)
            usage = result.usage
            response_attributes: Attributes = {
                "gen_ai.response.model": request_model,
                "gen_ai.response.finish_reasons": [result.finish_reason],
                "gen_ai.usage.input_tokens": usage.input_tokens,
                "gen_ai.usage.output_tokens": usage.output_tokens,
                "delve.usage.cached_tokens": usage.cached_tokens,
                "delve.usage.reasoning_tokens": usage.reasoning_tokens,
                "delve.response.tool_call_count": len(
                    result.message.tool_calls
                ),
            }
            if self.capture_content:
                response_attributes["gen_ai.output.messages"] = clip_content(
                    [to_api_dict(result.message)],
                    self.max_content_chars,
                )
            active.set_attributes(response_attributes)
            active.mark_ok()
            return result


def trace_model(
    model: Model,
    tracer: Tracer | None,
    *,
    provider: str | None = None,
    capture_content: bool = False,
    max_content_chars: int = 4000,
) -> Model:
    if tracer is None:
        return model
    return TracedModel(
        model,
        tracer,
        provider=provider,
        capture_content=capture_content,
        max_content_chars=max_content_chars,
    )


def ensure_traced_model(
    model: Model,
    tracer: Tracer | None,
    *,
    provider: str | None = None,
    capture_content: bool = False,
    max_content_chars: int = 4000,
) -> Model:
    if tracer is None:
        return model
    if isinstance(model, TracedModel) and model.tracer is tracer:
        return model
    return trace_model(
        model,
        tracer,
        provider=provider,
        capture_content=capture_content,
        max_content_chars=max_content_chars,
    )
