"""Store predictions and index each user's history."""

from alembic import op
import sqlalchemy as sa

revision = "0001_predictions"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("owner", sa.String(100), nullable=False),
        sa.Column("smiles", sa.String(1024), nullable=False),
        sa.Column("target_id", sa.String(10), nullable=False),
        sa.Column("pki", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_predictions_owner_id", "predictions", ["owner", "id"])
    op.create_index("ix_predictions_owner_target_id", "predictions", ["owner", "target_id", "id"])


def downgrade() -> None:
    op.drop_table("predictions")
