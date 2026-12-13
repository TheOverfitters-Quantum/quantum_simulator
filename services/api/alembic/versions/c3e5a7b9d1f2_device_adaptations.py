"""few-shot device adaptations (KD-17): device_adaptations table

Revision ID: c3e5a7b9d1f2
Revises: b2d4f6a8c0e1
Create Date: 2026-12-13 12:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = 'c3e5a7b9d1f2'
down_revision: Union[str, Sequence[str], None] = 'b2d4f6a8c0e1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')
    op.create_table(
        'device_adaptations',
        sa.Column('id', sa.Uuid(as_uuid=False), nullable=False),
        sa.Column('model_version_id', sa.Uuid(as_uuid=False), nullable=False),
        sa.Column('device_id', sa.String(), nullable=False),
        sa.Column('shift_theta', sa.Float(), nullable=False),
        sa.Column('shift_phi', sa.Float(), nullable=False),
        sa.Column('accepted', sa.Boolean(), nullable=False),
        sa.Column('active', sa.Boolean(), nullable=False),
        sa.Column('evidence', json_type, nullable=False),
        sa.Column('measurements_sha256', sa.String(length=64), nullable=False),
        sa.Column('owner_id', sa.Uuid(as_uuid=False), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('deactivated_at', sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint('accepted OR NOT active', name='ck_device_adaptations_active_accepted'),
        sa.ForeignKeyConstraint(['model_version_id'], ['model_versions.id'],
                                name='fk_device_adaptations_model_version_id'),
        sa.ForeignKeyConstraint(['owner_id'], ['users.id'], name='fk_device_adaptations_owner_id'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_device_adaptations_model_version_id', 'device_adaptations', ['model_version_id'])
    op.create_index('ix_device_adaptations_owner_id', 'device_adaptations', ['owner_id'])
    op.create_index(
        'uq_device_adaptations_one_active', 'device_adaptations', ['model_version_id', 'device_id'],
        unique=True, postgresql_where=sa.text('active'), sqlite_where=sa.text('active = 1'),
    )


def downgrade() -> None:
    op.drop_index('uq_device_adaptations_one_active', table_name='device_adaptations')
    op.drop_index('ix_device_adaptations_owner_id', table_name='device_adaptations')
    op.drop_index('ix_device_adaptations_model_version_id', table_name='device_adaptations')
    op.drop_table('device_adaptations')
