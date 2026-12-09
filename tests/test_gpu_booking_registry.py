"""Check durable policy and booking state without requiring CUDA devices."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from libkernelbot.gpu_bookings import BookingRegistry, PolicyConflict

GPU, GPU2, GPU3 = [f"GPU-{n:08d}-0000-0000-0000-{n:012d}" for n in range(3)]


@pytest.fixture
def registry(tmp_path):
    return BookingRegistry(tmp_path, [GPU, GPU2, GPU3])


def policy(*, expected=None, limit=2, **updates):
    return {
        "expected_revision": expected,
        "limit": limit,
        "eligible_gpu_uuids": [GPU, GPU2, GPU3],
        **updates,
    }


def test_hard_cap_counts_pending_recovery_and_retirement(registry):
    registry.stage(policy())
    selected_policy = registry.desired()
    assert selected_policy is not None
    wait = Barrier(3)

    def reserve(device):
        other = BookingRegistry(registry.root.parent, registry.qualified)
        wait.wait()
        return other.reserve(device, selected_policy)

    with ThreadPoolExecutor(3) as executor:
        reservations = list(executor.map(reserve, [GPU, GPU2, GPU3]))
    existing = [item for item in reservations if item is not None]
    assert len(existing) == 2
    assert all(item.state == "recovering" for item in existing)
    registry.save(replace(existing[0], state="draining"))
    denied = next(
        device for device, row in zip([GPU, GPU2, GPU3], reservations, strict=True) if row is None
    )
    assert registry.reserve(denied, selected_policy) is None


def test_recheck_publishes_chosen_revision_after_a_new_write(registry):
    first = registry.stage(policy())
    assert first["desired"]["idle_retention"] == "keep"
    assert first["desired"]["idle_vram_mib"] == 512
    assert first["desired"]["idle_signal_mode"] == "vram"
    assert first["applied"] is None
    assert registry.snapshot() is None
    revision = first["desired_revision"]
    chosen = registry.desired()
    assert chosen is not None
    assert registry.reserve(GPU, chosen) is not None
    registry.stage(policy(expected=revision, limit=1, idle_retention="release", idle_vram_mib=256))
    registry.publish(chosen)
    reopened = BookingRegistry(registry.root.parent, registry.qualified)
    assert reopened.describe_policy()["desired_revision"] > revision
    assert reopened.describe_policy()["applied_revision"] == revision
    assert reopened.describe_policy()["last_recheck_at"] is not None
    assert reopened.snapshot()["bookings"] == [{"gpu_uuid": GPU, "state": "recovering"}]
    assert reopened.snapshot()["limit"] == 2
    latest = reopened.desired()
    assert latest is not None
    reopened.publish(latest)
    assert reopened.snapshot()["limit"] == 1
    assert reopened.applied().idle_vram_mib == 256


def test_competing_updates_use_compare_and_swap(registry):
    revision = registry.stage(policy())["desired_revision"]
    wait = Barrier(2)

    def change(limit):
        wait.wait()
        try:
            return registry.stage(policy(expected=revision, limit=limit))["desired_revision"]
        except PolicyConflict:
            return None

    with ThreadPoolExecutor(2) as executor:
        seen = list(executor.map(change, [0, 1]))
    assert seen.count(None) == 1
    assert registry.desired().revision in seen


def test_signal_modes_are_revisioned_and_older_policy_defaults_to_vram(registry):
    revision = registry.stage(policy())["desired_revision"]
    with registry._db(write=True) as db:
        row = db.execute("SELECT settings FROM policies WHERE revision=?", (revision,)).fetchone()
        settings = json.loads(row["settings"])
        del settings["idle_signal_mode"]
        db.execute(
            "UPDATE policies SET settings=? WHERE revision=?", (json.dumps(settings), revision)
        )

    first = registry.desired()
    assert first.idle_signal_mode == "vram"
    assert registry.stage(policy(expected=revision))["desired_revision"] == revision
    second = registry.stage(policy(expected=revision, idle_signal_mode="vram_and_sm_pulse"))
    reopened = BookingRegistry(registry.root.parent, registry.qualified)
    assert reopened.desired().idle_signal_mode == "vram_and_sm_pulse"
    assert second["desired_revision"] > revision


@pytest.mark.parametrize("field,value", [
    ("limit", 3), ("limit", False), ("eligible_gpu_uuids", [GPU, GPU]),
    ("eligible_gpu_uuids", ["foreign"]), ("idle_retention", "other"),
    ("idle_vram_mib", 0), ("idle_vram_mib", 0.5), ("idle_vram_mib", True),
    ("idle_signal_mode", "pulse"),
])
def test_invalid_policy_leaves_store_unchanged(registry, field, value):
    with pytest.raises(ValueError):
        registry.stage({**policy(), field: value})
    assert registry.desired() is None


def test_authority_missing_after_startup_fails_closed(registry):
    registry.path.unlink()
    with pytest.raises(FileNotFoundError):
        registry.snapshot()
    with pytest.raises(FileNotFoundError):
        BookingRegistry(registry.root.parent, registry.qualified)


def test_snapshot_withholds_unpublished_ownership_after_interrupted_recheck(registry):
    registry.stage(policy())
    chosen = registry.desired()
    registry.publish(chosen)
    assert registry.snapshot()["bookings"] == []
    assert registry.reserve(GPU2, chosen) is not None
    assert registry.snapshot() is None
    registry.publish(chosen)
    assert registry.snapshot()["bookings"] == [{"gpu_uuid": GPU2, "state": "recovering"}]


def test_drained_release_makes_slot_available_without_applying_new_policy(registry):
    first = registry.stage(policy(limit=1))["desired_revision"]
    booking = registry.reserve(GPU, registry.desired())
    registry.publish(registry.desired())
    next_revision = registry.stage(policy(expected=first, limit=1, idle_vram_mib=128))["desired_revision"]
    next_policy = registry.desired()

    draining = replace(booking, state="draining")
    registry.save(draining)
    registry.release_drained([draining])
    assert registry.get(GPU) is None
    assert registry.describe_policy()["applied_revision"] == first
    assert registry.snapshot() is None
    assert registry.reserve(GPU2, next_policy) is not None
    registry.publish(next_policy)
    assert registry.describe_policy()["applied_revision"] == next_revision
