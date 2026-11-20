"""Polar-side hook for episodes whose token stream is recorded by the Uni-Agent Gateway."""

from polar.trajectory.builder.base import BaseTrajectoryBuilder
from polar.trajectory.models import CompletionSession, Trajectory


class ExternalTrajectoryBuilder(BaseTrajectoryBuilder):
    async def build(self, session: CompletionSession) -> Trajectory:
        if session.completions:
            raise ValueError("Model requests reached Polar inference during a Uni-Agent rollout")
        # Only the normal agent and fresh judge may finalize this shell. Never synthesize tokens.
        return Trajectory(status="COMPLETED", metadata={"external_trajectory_owner": "uni_agent"})
