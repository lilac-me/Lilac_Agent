"""Polar-side hook for episodes whose token stream is recorded by the Uni-Agent Gateway."""

from polar.trajectory.builder.base import BaseTrajectoryBuilder
from polar.trajectory.models import CompletionSession, Trajectory


def format_polar_vllm_prompt(payload: dict) -> tuple[list, list | None]:
    """Use the same prompt normalization as Polar's vLLM chat endpoint."""
    from polar.gateway.transform.anthropic import AnthropicTransformer
    from vllm.entrypoints.chat_utils import _postprocess_messages

    request = AnthropicTransformer().transform_request(payload)
    messages = request["messages"]
    # Polar's HTTP API sends tool arguments as JSON strings. The vLLM chat
    # server converts them to mappings before applying Qwen's template.
    _postprocess_messages(messages)
    # The gateway stores tool-only assistant messages with empty text. Qwen
    # renders null and empty text alike, but session rollback compares values.
    for message in messages:
        if message.get("tool_calls") and message.get("content") is None:
            message["content"] = ""
    return messages, request.get("tools")


class ExternalTrajectoryBuilder(BaseTrajectoryBuilder):
    async def build(self, session: CompletionSession) -> Trajectory:
        if session.completions:
            raise ValueError("Model requests reached Polar inference during a Uni-Agent rollout")
        # Only the normal agent and fresh judge may finalize this shell. Never synthesize tokens.
        metadata = {"external_trajectory_owner": "uni_agent"}
        if session.termination_reason:
            metadata["termination_reason"] = session.termination_reason
        return Trajectory(status="COMPLETED", metadata=metadata)
