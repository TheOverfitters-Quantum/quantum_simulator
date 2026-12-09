"""device comparisons (KD-13): comparisons table, simulation_jobs.comparison_id

Revision ID: b2d4f6a8c0e1
Revises: a1c3e5f7b9d2
Create Date: 2026-12-09 20:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = 'b2d4f6a8c0e1'
down_revision: Union[str, Sequence[str], None] = 'a1c3e5f7b9d2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')
    op.create_table(
        'comparisons',
        sa.Column('id', sa.Uuid(as_uuid=False), nullable=False),
        sa.Column('owner_id', sa.Uuid(as_uuid=False), nullable=True),
        sa.Column('circuit_id', sa.Uuid(as_uuid=False), nullable=False),
        sa.Column('device_ids', json_type, nullable=False),
        sa.Column('excluded', json_type, nullable=False),
        sa.Column('model_version_id', sa.Uuid(as_uuid=False), nullable=False),
        sa.Column('shots', sa.Integer(), nullable=False),
        sa.Column('seed', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['owner_id'], ['users.id'], name='fk_comparisons_owner_id'),
        sa.ForeignKeyConstraint(['circuit_id'], ['circuits.id']),
        sa.ForeignKeyConstraint(['model_version_id'], ['model_versions.id'], name='fk_comparisons_model_version_id'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_comparisons_owner_id', 'comparisons', ['owner_id'], unique=False)
    with op.batch_alter_table('simulation_jobs', schema=None) as batch_op:
        batch_op.add_column(sa.Column('comparison_id', sa.Uuid(as_uuid=False), nullable=True))
        batch_op.create_index('ix_simulation_jobs_comparison_id', ['comparison_id'], unique=False)
        batch_op.create_foreign_key('fk_simulation_jobs_comparison_id', 'comparisons', ['comparison_id'], ['id'])


def downgrade() -> None:
    with op.batch_alter_table('simulation_jobs', schema=None) as batch_op:
        batch_op.drop_constraint('fk_simulation_jobs_comparison_id', type_='foreignkey')
        batch_op.drop_index('ix_simulation_jobs_comparison_id')
        batch_op.drop_column('comparison_id')
    op.drop_index('ix_comparisons_owner_id', table_name='comparisons')
    op.drop_table('comparisons')
