"""Add unique prediction request constraint.

Revision ID: 364270a7b03e
Revises: be6e2a2a6acb
Create Date: 2026-11-20 00:36:46.650480
"""

from collections.abc import Sequence

from alembic import op

# Revision identifiers used by Alembic.
revision: str = "364270a7b03e"
down_revision: str | Sequence[str] | None = "be6e2a2a6acb"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add unique constraint for prediction requests."""

    op.create_unique_constraint(
        "uq_prediction_events_version_request",
        "prediction_events",
        ["model_version_id", "request_id"],
    )


def downgrade() -> None:
    """Remove unique constraint for prediction requests."""

    op.drop_constraint(
        "uq_prediction_events_version_request",
        "prediction_events",
        type_="unique",
    )
