"""Human rollback loop only; synthetic labels, temporary SQLite/Fake Redis."""
import asyncio
from datetime import timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError,OperationalError

from models.database_models import Base
from models.inventory_rollout_rollback_approval_schema import RollbackProposalError
from services.inventory_rollout_rollback import InventoryRolloutRollbackService
from services.inventory_rollout_rollback_approval import InventoryRollbackApprovalService
from tests.test_inventory_rollout_rollback import executed


async def reviewed(service,execution_id):
    proposal = await service.propose(execution_id,requested_by='synthetic-requester')
    return await service.review(proposal.proposal_id,approval_status='APPROVED',reviewer='synthetic-reviewer')


def test_proposal_review_execute_audit_and_no_early_config_changes(tmp_path):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            before = await repo.history()
            proposal = await service.propose(execution.execution_id,requested_by='synthetic')
            assert proposal.approval_status=='PENDING_REVIEW' and (proposal.head_version,proposal.restore_version)==(2,1)
            assert await repo.history()==before
            approval = await service.review(proposal.proposal_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            assert approval.approval_status=='APPROVED' and await repo.history()==before
            receipt = await service.execute(proposal.proposal_id,actor='synthetic-executor')
            assert receipt.rollback_status=='SIMULATED_ROLLED_BACK' and (await repo.get_config()).version==3
            assert (await service.get(proposal.proposal_id)).executed_rollback_id==receipt.rollback_id
            audit = await service.audit(proposal.proposal_id)
            assert [a.action for a in audit]==['PROPOSED','APPROVED','EXECUTED']
            assert audit[-1].rollback_id==receipt.rollback_id
            assert await service.execute(proposal.proposal_id,actor='synthetic-executor')==receipt
            assert len(await service.audit(proposal.proposal_id))==3
            assert 'inventory_rollout_rollback_proposal' not in Base.metadata.tables
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('case', ['no_id','unknown_id','pending','rejected'])
def test_direct_simulator_cannot_bypass_approval(tmp_path,case):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            proposal = await service.propose(execution.execution_id,requested_by='synthetic')
            if case=='rejected': await service.review(proposal.proposal_id,approval_status='REJECTED',reviewer='synthetic-reviewer')
            before = await repo.history()
            simulator = InventoryRolloutRollbackService(repo)
            with pytest.raises(RollbackProposalError):
                await simulator.rollback(execution.execution_id,actor='synthetic',
                    proposal_id=None if case=='no_id' else 'unknown' if case=='unknown_id' else proposal.proposal_id)
            assert await repo.history()==before and await simulator.history()==()
            if case in ('pending','rejected'):
                with pytest.raises(RollbackProposalError,match='NOT_APPROVED'):
                    await service.execute(proposal.proposal_id,actor='synthetic')
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('case', ['head_changed','target_changed','expired'])
def test_review_revalidates_context_and_expires_stale_proposals(tmp_path,case):
    from models.inventory_rollout_config import RolloutSettings
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            proposal = await service.propose(execution.execution_id,requested_by='synthetic')
            if case=='head_changed':
                await repo.update(RolloutSettings(enabled=True,state='SHADOW',percentage=50),expected_version=2,actor='synthetic')
            elif case=='target_changed':
                async with db.engine.begin() as conn:
                    await conn.execute(text('UPDATE inventory_rollout_config SET percentage=60 WHERE version=1'))
            else: service.clock = lambda:proposal.expires_at
            before = await repo.history()
            result = await service.review(proposal.proposal_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            assert result.approval_status=='EXPIRED' and result.error_code is not None
            with pytest.raises(RollbackProposalError): await service.execute(proposal.proposal_id,actor='synthetic')
            assert await repo.history()==before
            assert [a.action for a in await service.audit(proposal.proposal_id)]==['PROPOSED','EXPIRED']
        finally: await db.close()
    asyncio.run(run())


def test_approved_record_rechecked_inside_simulator_transaction(tmp_path):
    from models.inventory_rollout_config import RolloutSettings
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            proposal = await reviewed(service,execution.execution_id)
            await repo.update(RolloutSettings(enabled=True,state='SHADOW',percentage=50),expected_version=2,actor='synthetic')
            before = await repo.history()
            receipt = await InventoryRolloutRollbackService(repo).rollback(execution.execution_id,actor='synthetic',proposal_id=proposal.proposal_id)
            assert receipt.rollback_status=='FAILED' and receipt.error_code=='ROLLBACK_HEAD_VERSION_MISMATCH'
            assert await repo.history()==before
            assert (await service.audit(proposal.proposal_id))[-1].action=='EXECUTION_FAILED'
        finally: await db.close()
    asyncio.run(run())


def test_execution_binding_and_consumption_cannot_be_reused(tmp_path):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            proposal = await reviewed(service,execution.execution_id)
            before = await repo.history()
            with pytest.raises(RollbackProposalError,match='EXECUTION_MISMATCH'):
                await InventoryRolloutRollbackService(repo).rollback('other-execution',actor='synthetic',proposal_id=proposal.proposal_id)
            assert await repo.history()==before
            await service.execute(proposal.proposal_id,actor='synthetic')
            with pytest.raises(RollbackProposalError,match='CONSUMED'):
                await service.execute(proposal.proposal_id,actor='other-executor')
            assert (await repo.get_config()).version==3
        finally: await db.close()
    asyncio.run(run())


def test_invalid_execution_and_missing_target_rejected_before_proposal(tmp_path):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            with pytest.raises(RollbackProposalError,match='NOT_FOUND'):
                await service.propose('unknown',requested_by='synthetic')
            # Explicit TEMPORARY fault injection; reenable FK before service call.
            async with db.engine.begin() as conn:
                await conn.execute(text('PRAGMA foreign_keys=OFF'))
                await conn.execute(text('DELETE FROM inventory_rollout_config WHERE version=1'))
            async with db.engine.connect() as conn:
                await conn.execute(text('PRAGMA foreign_keys=ON'))
            with pytest.raises(RollbackProposalError,match='TARGET_VERSION_NOT_FOUND'):
                await service.propose(execution.execution_id,requested_by='synthetic')
            assert (await repo.get_config()).version==2
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('phase', ['proposal','review','execute'])
def test_audit_failure_rolls_back_entire_phase(tmp_path,phase):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            proposal = None
            if phase!='proposal': proposal = await service.propose(execution.execution_id,requested_by='synthetic')
            if phase=='execute': proposal = await service.review(proposal.proposal_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            action = {'proposal':'PROPOSED','review':'APPROVED','execute':'EXECUTED'}[phase]
            async with db.engine.begin() as conn:
                await conn.execute(text(f"CREATE TRIGGER reject_approval_audit BEFORE INSERT ON inventory_rollout_rollback_approval_audit WHEN NEW.action='{action}' BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            before = await repo.history()
            with pytest.raises(IntegrityError):
                if phase=='proposal': await service.propose(execution.execution_id,requested_by='synthetic')
                elif phase=='review': await service.review(proposal.proposal_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
                else: await service.execute(proposal.proposal_id,actor='synthetic')
            assert await repo.history()==before
            if proposal:
                restored = await service.get(proposal.proposal_id)
                assert restored.approval_status==('PENDING_REVIEW' if phase=='review' else 'APPROVED')
                assert restored.executed_rollback_id is None
            assert await InventoryRolloutRollbackService(repo).history()==()
        finally: await db.close()
    asyncio.run(run())


def test_concurrent_execute_and_recreated_service(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'control.db'))
        try:
            first = InventoryRollbackApprovalService(repo)
            proposal = await reviewed(first,execution.execution_id)
            second = InventoryRollbackApprovalService(InventoryRolloutRepository(other))
            outputs = await asyncio.gather(*(s.execute(proposal.proposal_id,actor='synthetic') for s in (first,second)))
            assert outputs[0]==outputs[1] and (await repo.get_config()).version==3
            assert [a.action for a in await second.audit(proposal.proposal_id)]==['PROPOSED','APPROVED','EXECUTED']
        finally: await other.close(); await db.close()
    asyncio.run(run())


def test_review_conflict_and_two_proposals_cannot_both_execute(tmp_path):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            first = await reviewed(service,execution.execution_id)
            second = await reviewed(service,execution.execution_id)
            with pytest.raises(RollbackProposalError,match='ALREADY_REVIEWED'):
                await service.review(first.proposal_id,approval_status='REJECTED',reviewer='synthetic-reviewer')
            await service.execute(first.proposal_id,actor='synthetic')
            with pytest.raises(RollbackProposalError,match='NOT_APPROVED'):
                await service.execute(second.proposal_id,actor='synthetic')
            assert (await service.get(second.proposal_id)).approval_status=='EXPIRED'
            assert (await repo.get_config()).version==3
        finally: await db.close()
    asyncio.run(run())


def test_corrupt_snapshot_and_program_error_are_not_silenced(tmp_path,monkeypatch):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            proposal = await reviewed(service,execution.execution_id)
            async with db.engine.begin() as conn:
                await conn.execute(text("UPDATE inventory_rollout_rollback_proposal SET restore_snapshot='{}'"))
            before = await repo.history()
            with pytest.raises(ValidationError): await service.execute(proposal.proposal_id,actor='synthetic')
            def broken(): raise RuntimeError('synthetic-program-error')
            monkeypatch.setattr(service,'clock',broken)
            with pytest.raises(RuntimeError,match='synthetic-program-error'):
                await service.propose(execution.execution_id,requested_by='synthetic')
            assert await repo.history()==before
        finally: await db.close()
    asyncio.run(run())


def test_approved_proposal_expiry_checked_by_both_entrypoints(tmp_path):
    async def run():
        db,repo,_,_,execution = await executed(tmp_path)
        try:
            service = InventoryRollbackApprovalService(repo)
            proposal = await reviewed(service,execution.execution_id)
            before = await repo.history()
            service.clock = lambda:proposal.expires_at
            with pytest.raises(RollbackProposalError,match='PROPOSAL_EXPIRED'):
                await InventoryRolloutRollbackService(repo,clock=service.clock).rollback(
                    execution.execution_id,actor='synthetic',proposal_id=proposal.proposal_id)
            with pytest.raises(RollbackProposalError,match='NOT_APPROVED'):
                await service.execute(proposal.proposal_id,actor='synthetic')
            assert (await service.get(proposal.proposal_id)).approval_status=='EXPIRED'
            assert await repo.history()==before
            assert [a.action for a in await service.audit(proposal.proposal_id)]==['PROPOSED','APPROVED','EXPIRED']
        finally: await db.close()
    asyncio.run(run())


def test_fake_redis_observation_to_human_rollback_loop(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from services.inventory_rollout_approval import InventoryRolloutApprovalService
    from services.inventory_rollout_guard import InventoryRolloutGuard
    from services.inventory_rollout_executor import InventoryRolloutExecutor
    from models.inventory_rollout_guard_schema import GuardThresholds
    from tests.test_inventory_rollout_control_plane import setup,plane
    from tests.test_inventory_rollout_service import PRODUCTS
    from tests.test_inventory_shadow_observation import enable
    from tests.test_inventory_rollout_executor import approved
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    async def run():
        db,repo,metrics = await setup(tmp_path); inventory = await inventory_setup(tmp_path)
        try:
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory,RedisInventoryV2Service(FakeRedis()))))
            await enable(repo)
            await plane(repo,metrics,agent,agent).run(PRODUCTS,sample_key='synthetic')
            approval = await approved(InventoryRolloutApprovalService(repo,InventoryRolloutGuard(metrics,
                thresholds=GuardThresholds(min_shadow_requests=1,min_comparisons=1))))
            execution = await InventoryRolloutExecutor(repo).execute(approval.approval_id,percentage=25,actor='synthetic')
            service = InventoryRollbackApprovalService(repo)
            proposal = await reviewed(service,execution.execution_id)
            receipt = await service.execute(proposal.proposal_id,actor='synthetic')
            assert receipt.rollback_status=='SIMULATED_ROLLED_BACK' and (await repo.get_config()).percentage==100
            assert (await inventory.get_inventory('P001')).stock==10
        finally: await inventory.close(); await db.close()
    asyncio.run(run())
