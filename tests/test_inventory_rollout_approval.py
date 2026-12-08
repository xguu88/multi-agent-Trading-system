"""Synthetic reviewers, temporary SQLite, Fake Redis; no traffic promotion."""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, OperationalError

from models.database_models import Base
from models.inventory_rollout_approval_schema import InventoryRolloutApprovalModel
from models.inventory_rollout_guard_schema import GuardThresholds
from services.inventory_rollout_approval import InventoryRolloutApprovalService, RolloutApprovalError
from services.inventory_rollout_guard import InventoryRolloutGuard
from tests.test_inventory_rollout_control_plane import setup, plane
from tests.test_inventory_shadow_observation import enable
from tests.test_inventory_rollout_service import Agent, PRODUCTS, result


async def prepare(tmp_path, kind='safe'):
    db, repo, metrics = await setup(tmp_path)
    await enable(repo)
    if kind != 'empty':
        shadow = result() if kind == 'safe' else result(0, 'redis', 'out_of_stock')
        await plane(repo, metrics, shadow=Agent(shadow)).run(PRODUCTS, sample_key='synthetic')
    guard = InventoryRolloutGuard(metrics, thresholds=GuardThresholds(min_shadow_requests=1,min_comparisons=1))
    service = InventoryRolloutApprovalService(repo, guard)
    return db, repo, metrics, service


@pytest.mark.parametrize('kind,decision', [('safe','SAFE_TO_INCREASE'), ('empty','HOLD'), ('mismatch','ROLLBACK_REQUIRED')])
def test_pending_saves_version_guard_snapshot_and_does_not_touch_rollout(tmp_path, kind, decision):
    async def run():
        db, repo, metrics, service = await prepare(tmp_path, kind)
        try:
            before, counters = await repo.history(), await metrics.totals()
            pending = await service.request_review(rollout_version=1, requested_by='synthetic-requester')
            assert pending.approval_status == 'PENDING_REVIEW' and pending.rollout_version == 1
            assert pending.guard_decision == pending.guard_snapshot.decision == decision
            assert pending.reviewer is None and await service.get(pending.approval_id) == pending
            assert await repo.history() == before and await metrics.totals() == counters
            assert 'inventory_rollout_approval' not in Base.metadata.tables
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('action', ['APPROVED', 'REJECTED'])
def test_human_review_terminal_idempotency_and_conflict(tmp_path, action):
    async def run():
        db, repo, metrics, service = await prepare(tmp_path)
        try:
            before = await repo.history()
            pending = await service.request_review(rollout_version=1, requested_by='synthetic')
            reviewed = await service.review(pending.approval_id, approval_status=action, reviewer='synthetic-reviewer')
            assert reviewed.approval_status == action and reviewed.reviewed_at is not None
            assert await service.review(pending.approval_id, approval_status=action, reviewer='synthetic-reviewer') == reviewed
            with pytest.raises(RolloutApprovalError, match='ALREADY_REVIEWED'):
                await service.review(pending.approval_id, approval_status=action, reviewer='different-reviewer')
            with pytest.raises(RolloutApprovalError, match='ALREADY_REVIEWED'):
                await service.review(pending.approval_id, approval_status='REJECTED' if action == 'APPROVED' else 'APPROVED', reviewer='synthetic-reviewer')
            assert await repo.history() == before and (await repo.get_config()).percentage == 100
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('kind', ['empty', 'mismatch'])
def test_unsafe_guard_cannot_be_approved_but_can_be_rejected(tmp_path, kind):
    async def run():
        db, _, _, service = await prepare(tmp_path, kind)
        try:
            pending = await service.request_review(rollout_version=1, requested_by='synthetic')
            with pytest.raises(RolloutApprovalError, match='GUARD_NOT_SAFE'):
                await service.review(pending.approval_id, approval_status='APPROVED', reviewer='synthetic-reviewer')
            assert (await service.get(pending.approval_id)).approval_status == 'PENDING_REVIEW'
            assert (await service.review(pending.approval_id, approval_status='REJECTED', reviewer='synthetic-reviewer')).approval_status == 'REJECTED'
        finally: await db.close()
    asyncio.run(run())


def test_guard_is_rechecked_at_review_when_new_failures_arrive(tmp_path):
    async def run():
        db, repo, metrics, service = await prepare(tmp_path)
        try:
            pending = await service.request_review(rollout_version=1, requested_by='synthetic')
            assert pending.guard_decision == 'SAFE_TO_INCREASE'
            await plane(repo, metrics, shadow=Agent(result(0,'redis','out_of_stock'))).run(PRODUCTS,sample_key='synthetic')
            with pytest.raises(RolloutApprovalError, match='GUARD_NOT_SAFE'):
                await service.review(pending.approval_id, approval_status='APPROVED', reviewer='synthetic-reviewer')
            refreshed = await service.get(pending.approval_id)
            assert refreshed.guard_decision == 'ROLLBACK_REQUIRED' and refreshed.approval_status == 'PENDING_REVIEW'
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('previous', ['PENDING_REVIEW','APPROVED'])
def test_expiration_at_ttl_and_new_version(tmp_path, previous):
    async def run():
        db, repo, _, service = await prepare(tmp_path)
        now = [datetime.now(timezone.utc)]
        service.clock = lambda: now[0]
        try:
            pending = await service.request_review(rollout_version=1, requested_by='synthetic')
            if previous == 'APPROVED':
                await service.review(pending.approval_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            now[0] = pending.expires_at - timedelta(microseconds=1)
            assert (await service.get(pending.approval_id)).approval_status == previous
            now[0] = pending.expires_at
            expired = await service.review(pending.approval_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            assert expired.approval_status == 'EXPIRED' and expired.expired_reason == 'TTL'
            fresh = await service.request_review(rollout_version=1, requested_by='synthetic')
            await repo.rollback(expected_version=1,actor='synthetic')
            expired = await service.get(fresh.approval_id)
            assert expired.approval_status == 'EXPIRED' and expired.expired_reason == 'VERSION_REPLACED'
            with pytest.raises(RolloutApprovalError, match='VERSION_NOT_CURRENT'):
                await service.request_review(rollout_version=1, requested_by='synthetic')
        finally: await db.close()
    asyncio.run(run())


def test_concurrent_review_has_single_terminal_winner(tmp_path):
    async def run():
        db, _, _, service = await prepare(tmp_path)
        try:
            pending = await service.request_review(rollout_version=1,requested_by='synthetic')
            outcomes = await asyncio.gather(*(service.review(pending.approval_id,approval_status=action,
                reviewer='synthetic-reviewer') for action in ('APPROVED','REJECTED')),return_exceptions=True)
            assert sum(isinstance(o,RolloutApprovalError) for o in outcomes) == 1
            assert (await service.get(pending.approval_id)).approval_status in ('APPROVED','REJECTED')
        finally: await db.close()
    asyncio.run(run())


def test_durable_read_from_independent_engine(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db, _, _, service = await prepare(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'control.db'))
        try:
            pending = await service.request_review(rollout_version=1,requested_by='synthetic')
            await service.review(pending.approval_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            replica = InventoryRolloutApprovalService(InventoryRolloutRepository(other),service.guard)
            restored = await replica.get(pending.approval_id)
            assert restored.approval_status == 'APPROVED' and restored.guard_snapshot.latency.count == 1
        finally: await other.close(); await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('kind', ['schema_missing','write_failure'])
def test_persistence_failure_never_claims_saved_or_approved(tmp_path, kind):
    async def run():
        db, _, _, service = await prepare(tmp_path)
        try:
            async with db.engine.begin() as conn:
                if kind == 'schema_missing': await conn.execute(text('DROP TABLE inventory_rollout_approval'))
                else: await conn.execute(text("CREATE TRIGGER fail_approval BEFORE INSERT ON inventory_rollout_approval BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            with pytest.raises((OperationalError,IntegrityError)):
                await service.request_review(rollout_version=1,requested_by='synthetic')
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('ttl', [0,59,86401,True,'60'])
def test_invalid_ttl(tmp_path,ttl):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            with pytest.raises(ValueError): InventoryRolloutApprovalService(repo,service.guard,ttl_seconds=ttl)
        finally: await db.close()
    asyncio.run(run())


def test_invalid_input_corrupt_guard_and_unknown_program_exception(tmp_path,monkeypatch):
    async def run():
        db,_,_,service = await prepare(tmp_path)
        try:
            with pytest.raises(ValidationError):
                await service.request_review(rollout_version=True,requested_by='synthetic')
            with pytest.raises(ValidationError):
                await service.request_review(rollout_version=1,requested_by='secret\ninvalid')
            with pytest.raises(RolloutApprovalError,match='NOT_FOUND'):
                await service.get('missing')
            pending = await service.request_review(rollout_version=1,requested_by='synthetic')
            with pytest.raises(RolloutApprovalError,match='STATUS_INVALID'):
                await service.review(pending.approval_id,approval_status='EXPIRED',reviewer='synthetic')
            async with db.engine.begin() as conn:
                await conn.execute(text("UPDATE inventory_rollout_approval SET guard_snapshot='{}'"))
            with pytest.raises(ValidationError): await service.get(pending.approval_id)
            async def broken(**kwargs): raise RuntimeError('synthetic-program-error')
            monkeypatch.setattr(service.guard,'evaluate',broken)
            with pytest.raises(RuntimeError,match='synthetic-program-error'):
                await service.request_review(rollout_version=1,requested_by='synthetic')
        finally: await db.close()
    asyncio.run(run())


def test_fake_redis_automatic_guard_to_human_approval_chain(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    async def run():
        db,repo,metrics = await setup(tmp_path)
        inventory = await inventory_setup(tmp_path)
        try:
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory,RedisInventoryV2Service(FakeRedis()))))
            await enable(repo)
            await plane(repo,metrics,agent,agent).run(PRODUCTS,sample_key='synthetic')
            guard = InventoryRolloutGuard(metrics,thresholds=GuardThresholds(min_shadow_requests=1,min_comparisons=1))
            service = InventoryRolloutApprovalService(repo,guard)
            pending = await service.request_review(rollout_version=1,requested_by='synthetic')
            approved = await service.review(pending.approval_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            assert approved.approval_status == 'APPROVED'
            assert (await inventory.get_inventory('P001')).stock == 10 and (await repo.get_config()).percentage == 100
        finally: await inventory.close(); await db.close()
    asyncio.run(run())


def test_guard_cannot_attest_for_another_database(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db,_,_,service = await prepare(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'different.db'))
        try:
            with pytest.raises(ValueError,match='DATABASE_MISMATCH'):
                InventoryRolloutApprovalService(InventoryRolloutRepository(other),service.guard)
        finally: await other.close(); await db.close()
    asyncio.run(run())


def test_database_rejects_approval_with_unsafe_decision(tmp_path):
    async def run():
        db,_,_,service = await prepare(tmp_path,'empty')
        try:
            pending = await service.request_review(rollout_version=1,requested_by='synthetic')
            with pytest.raises(IntegrityError):
                async with db.engine.begin() as conn:
                    await conn.execute(text("UPDATE inventory_rollout_approval SET approval_status='APPROVED',reviewer='synthetic',reviewed_at=:stamp WHERE approval_id=:id"),
                        {'stamp':datetime.now(timezone.utc).isoformat(),'id':pending.approval_id})
            assert (await service.get(pending.approval_id)).approval_status == 'PENDING_REVIEW'
        finally: await db.close()
    asyncio.run(run())
