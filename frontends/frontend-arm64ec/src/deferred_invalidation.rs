use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};

use crossbeam_queue::ArrayQueue;

#[cfg(not(test))]
use crate::ntdll::{wait_on_u32, wake_all_on_u32};

#[cfg(test)]
fn wait_on_u32(_value: &AtomicU32, _current: u32) {
    extern crate std;
    std::thread::yield_now();
}

#[cfg(test)]
fn wake_all_on_u32(_value: &AtomicU32) {}

const MAX_PENDING_RANGES: usize = 4096;
const DRAIN_IN_PROGRESS: u32 = 1 << 0;
const INVALIDATE_ALL: u32 = 1 << 1;
const REMOVE_ALL_METADATA: u32 = 1 << 2;
const POISON_ALL_METADATA: u32 = 1 << 3;
const DRAIN_WAITERS: u32 = 1 << 4;
const QUEUED_WORK: u32 = 1 << 5;
const DRAIN_STATE_MASK: u32 = DRAIN_IN_PROGRESS | DRAIN_WAITERS;
const ACTIVE_PUBLISHER_ONE: u32 = 1 << 8;
const DRAIN_SPIN_LIMIT: u32 = 1 << 10;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum InvalidationKind {
    Engine,
    Code,
    ReusableCode,
    ReusableCodePreservingImages,
}

impl InvalidationKind {
    #[inline]
    pub(super) const fn invalidates_frontend_cache(self) -> bool {
        !matches!(self, Self::Engine)
    }

    #[inline]
    pub(super) const fn invalidates_image_identity(self) -> bool {
        matches!(self, Self::Code | Self::ReusableCode)
    }

    #[inline]
    pub(super) const fn reusable(self) -> bool {
        matches!(
            self,
            Self::ReusableCode | Self::ReusableCodePreservingImages
        )
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct PendingRange {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) kind: InvalidationKind,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum MetadataUpdateKind {
    Remove,
    Poison,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct PendingMetadataUpdate {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) kind: MetadataUpdateKind,
}

#[derive(Copy, Clone)]
struct RangeEvent {
    position: u64,
    kind: InvalidationKind,
    starts: bool,
}

#[derive(Default)]
struct ActiveInvalidations {
    non_reusable: usize,
    reusable: usize,
    frontend_cache: usize,
    image_identity: usize,
}

impl ActiveInvalidations {
    fn update(&mut self, event: RangeEvent) {
        match event.kind {
            InvalidationKind::Engine => update_count(&mut self.non_reusable, event.starts),
            InvalidationKind::Code => {
                update_count(&mut self.non_reusable, event.starts);
                update_count(&mut self.frontend_cache, event.starts);
                update_count(&mut self.image_identity, event.starts);
            }
            InvalidationKind::ReusableCode => {
                update_count(&mut self.reusable, event.starts);
                update_count(&mut self.frontend_cache, event.starts);
                update_count(&mut self.image_identity, event.starts);
            }
            InvalidationKind::ReusableCodePreservingImages => {
                update_count(&mut self.reusable, event.starts);
                update_count(&mut self.frontend_cache, event.starts);
            }
        }
    }

    fn kind(&self) -> Option<InvalidationKind> {
        if self.non_reusable != 0 {
            Some(if self.frontend_cache != 0 {
                InvalidationKind::Code
            } else {
                InvalidationKind::Engine
            })
        } else if self.reusable != 0 {
            Some(if self.image_identity != 0 {
                InvalidationKind::ReusableCode
            } else {
                InvalidationKind::ReusableCodePreservingImages
            })
        } else {
            None
        }
    }
}

fn update_count(count: &mut usize, increment: bool) {
    if increment {
        *count += 1;
    } else {
        debug_assert_ne!(*count, 0);
        *count -= 1;
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum PendingInvalidationAction {
    All,
    Ranges(Vec<PendingRange>),
    MetadataAll(MetadataUpdateKind),
    MetadataUpdates(Vec<PendingMetadataUpdate>),
}

#[repr(C, align(128))]
pub struct AlignedPendingInvalidationState(AtomicU32);

#[unsafe(no_mangle)]
pub static Cross86PendingInvalidationState: AlignedPendingInvalidationState =
    AlignedPendingInvalidationState(AtomicU32::new(0));

enum PendingState {
    Global(&'static AtomicU32),
    #[cfg(test)]
    Local(AtomicU32),
}

impl PendingState {
    #[inline]
    fn as_atomic(&self) -> &AtomicU32 {
        match self {
            Self::Global(state) => state,
            #[cfg(test)]
            Self::Local(state) => state,
        }
    }
}

pub(super) struct PendingInvalidations {
    state: PendingState,
    ranges: ArrayQueue<PendingRange>,
    metadata: ArrayQueue<PendingMetadataUpdate>,
}

struct DrainInProgress<'a>(&'a AtomicU32);

impl DrainInProgress<'_> {
    fn try_begin(state: &AtomicU32) -> Option<DrainInProgress<'_>> {
        let previous = state.fetch_or(DRAIN_IN_PROGRESS, Ordering::AcqRel);
        if previous & DRAIN_IN_PROGRESS == 0 {
            Some(DrainInProgress(state))
        } else {
            None
        }
    }
}

impl Drop for DrainInProgress<'_> {
    fn drop(&mut self) {
        let previous = self
            .0
            .fetch_and(!(DRAIN_IN_PROGRESS | DRAIN_WAITERS), Ordering::Release);
        if previous & DRAIN_WAITERS != 0 {
            wake_all_on_u32(self.0);
        }
    }
}

impl PendingInvalidations {
    pub(super) fn new_process() -> Self {
        Self {
            state: PendingState::Global(&Cross86PendingInvalidationState.0),
            ranges: ArrayQueue::new(MAX_PENDING_RANGES),
            metadata: ArrayQueue::new(MAX_PENDING_RANGES),
        }
    }

    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self {
            state: PendingState::Local(AtomicU32::new(0)),
            ranges: ArrayQueue::new(MAX_PENDING_RANGES),
            metadata: ArrayQueue::new(MAX_PENDING_RANGES),
        }
    }

    #[inline]
    fn state(&self) -> &AtomicU32 {
        self.state.as_atomic()
    }

    #[inline]
    fn finish_publish(&self, flag: u32) {
        let mut current = self.state().load(Ordering::Relaxed);
        loop {
            debug_assert!(current >= ACTIVE_PUBLISHER_ONE);
            let next = (current - ACTIVE_PUBLISHER_ONE) | flag;
            match self.state().compare_exchange_weak(
                current,
                next,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }

    pub(super) fn record_range(&self, start: u64, end: u64, kind: InvalidationKind) {
        if start >= end {
            return;
        }

        self.state()
            .fetch_add(ACTIVE_PUBLISHER_ONE, Ordering::AcqRel);
        let flag = if self.ranges.push(PendingRange { start, end, kind }).is_err() {
            INVALIDATE_ALL
        } else {
            QUEUED_WORK
        };
        self.finish_publish(flag);
    }

    pub(super) fn record_all(&self) {
        self.state().fetch_or(INVALIDATE_ALL, Ordering::Release);
    }

    pub(super) fn record_metadata(&self, start: u64, end: u64, kind: MetadataUpdateKind) {
        if start >= end {
            return;
        }

        self.state()
            .fetch_add(ACTIVE_PUBLISHER_ONE, Ordering::AcqRel);
        let flag = if self
            .metadata
            .push(PendingMetadataUpdate { start, end, kind })
            .is_err()
        {
            match kind {
                MetadataUpdateKind::Remove => REMOVE_ALL_METADATA,
                MetadataUpdateKind::Poison => POISON_ALL_METADATA,
            }
        } else {
            QUEUED_WORK
        };
        self.finish_publish(flag);
    }

    pub(super) fn record_all_metadata(&self, kind: MetadataUpdateKind) {
        let all = match kind {
            MetadataUpdateKind::Remove => REMOVE_ALL_METADATA,
            MetadataUpdateKind::Poison => POISON_ALL_METADATA,
        };
        self.state().fetch_or(all, Ordering::Release);
    }

    pub(super) fn drain(&self, mut apply: impl FnMut(PendingInvalidationAction)) {
        while self.needs_drain() {
            let Some(_in_progress) = DrainInProgress::try_begin(self.state()) else {
                self.wait_for_drain();
                continue;
            };
            loop {
                self.state().fetch_and(!QUEUED_WORK, Ordering::AcqRel);
                let invalidation = self.take();
                let metadata = self.take_metadata();
                if invalidation.is_none() && metadata.is_none() {
                    if self.state().load(Ordering::Acquire) & !DRAIN_STATE_MASK != 0 {
                        core::hint::spin_loop();
                        continue;
                    }
                    break;
                }
                if let Some(action) = invalidation {
                    apply(action);
                }
                if let Some(action) = metadata {
                    apply(action);
                }
            }
        }
    }

    fn wait_for_drain(&self) {
        let mut spins = 0;
        loop {
            let state = self.state().load(Ordering::Acquire);
            if state & DRAIN_IN_PROGRESS == 0 {
                return;
            }
            if spins < DRAIN_SPIN_LIMIT {
                spins += 1;
                core::hint::spin_loop();
                continue;
            }
            let waiting = state | DRAIN_WAITERS;
            if state != waiting
                && self
                    .state()
                    .compare_exchange_weak(state, waiting, Ordering::Acquire, Ordering::Acquire)
                    .is_err()
            {
                continue;
            }
            wait_on_u32(self.state(), waiting);
        }
    }

    pub(super) fn needs_drain(&self) -> bool {
        !self.ranges.is_empty()
            || !self.metadata.is_empty()
            || self.state().load(Ordering::Acquire) != 0
    }

    fn take(&self) -> Option<PendingInvalidationAction> {
        let all = self.state().fetch_and(!INVALIDATE_ALL, Ordering::AcqRel) & INVALIDATE_ALL != 0;
        let count = self.ranges.len();
        let mut events = Vec::with_capacity(if all { 0 } else { count * 2 });
        for _ in 0..count {
            let Some(range) = self.ranges.pop() else {
                break;
            };
            if !all {
                events.push(RangeEvent {
                    position: range.start,
                    kind: range.kind,
                    starts: true,
                });
                events.push(RangeEvent {
                    position: range.end,
                    kind: range.kind,
                    starts: false,
                });
            }
        }

        if all {
            Some(PendingInvalidationAction::All)
        } else {
            events.sort_unstable_by_key(|event| event.position);
            let mut previous = events.first()?.position;
            let mut active = ActiveInvalidations::default();
            let mut merged: Vec<PendingRange> = Vec::with_capacity(events.len());
            let mut index = 0;
            while index < events.len() {
                let position = events[index].position;
                if previous < position {
                    if let Some(kind) = active.kind() {
                        if let Some(last) = merged.last_mut()
                            && last.end == previous
                            && last.kind == kind
                        {
                            last.end = position;
                        } else {
                            merged.push(PendingRange {
                                start: previous,
                                end: position,
                                kind,
                            });
                        }
                    }
                }
                while index < events.len() && events[index].position == position {
                    active.update(events[index]);
                    index += 1;
                }
                previous = position;
            }
            debug_assert!(active.kind().is_none());
            (!merged.is_empty()).then_some(PendingInvalidationAction::Ranges(merged))
        }
    }

    fn take_metadata(&self) -> Option<PendingInvalidationAction> {
        let all = self.state().fetch_and(
            !(REMOVE_ALL_METADATA | POISON_ALL_METADATA),
            Ordering::AcqRel,
        );
        let count = self.metadata.len();
        let poison_all = all & POISON_ALL_METADATA != 0;
        let remove_all = all & REMOVE_ALL_METADATA != 0;
        let mut updates = Vec::with_capacity(if poison_all || remove_all { 0 } else { count });
        let mut queued_poison = false;
        for _ in 0..count {
            let Some(update) = self.metadata.pop() else {
                break;
            };
            queued_poison |= update.kind == MetadataUpdateKind::Poison;
            if !poison_all && !remove_all {
                updates.push(update);
            }
        }

        if poison_all || (remove_all && queued_poison) {
            Some(PendingInvalidationAction::MetadataAll(
                MetadataUpdateKind::Poison,
            ))
        } else if remove_all {
            Some(PendingInvalidationAction::MetadataAll(
                MetadataUpdateKind::Remove,
            ))
        } else {
            (!updates.is_empty()).then_some(PendingInvalidationAction::MetadataUpdates(updates))
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use alloc::sync::Arc;
    use alloc::vec;
    use core::sync::atomic::{AtomicUsize, Ordering};

    use std::thread;

    use super::*;

    #[test]
    fn coalesces_reusable_code_ranges() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x2000, 0x4000, InvalidationKind::ReusableCode);
        pending.record_range(0x1000, 0x3000, InvalidationKind::ReusableCode);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![PendingRange {
                start: 0x1000,
                end: 0x4000,
                kind: InvalidationKind::ReusableCode,
            }]))
        );
    }

    #[test]
    fn disjoint_ranges_remain_precise() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::ReusableCode);
        pending.record_range(0x3000, 0x4000, InvalidationKind::Engine);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![
                PendingRange {
                    start: 0x1000,
                    end: 0x2000,
                    kind: InvalidationKind::ReusableCode,
                },
                PendingRange {
                    start: 0x3000,
                    end: 0x4000,
                    kind: InvalidationKind::Engine,
                },
            ]))
        );
    }

    #[test]
    fn overlapping_kinds_preserve_exact_invalidation_semantics() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x3000, InvalidationKind::ReusableCode);
        pending.record_range(0x2000, 0x4000, InvalidationKind::Code);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![
                PendingRange {
                    start: 0x1000,
                    end: 0x2000,
                    kind: InvalidationKind::ReusableCode,
                },
                PendingRange {
                    start: 0x2000,
                    end: 0x4000,
                    kind: InvalidationKind::Code,
                },
            ]))
        );
    }

    #[test]
    fn engine_and_reusable_overlap_requires_non_reusable_frontend_invalidation() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x3000, InvalidationKind::Engine);
        pending.record_range(0x2000, 0x4000, InvalidationKind::ReusableCode);

        assert_eq!(
            pending.take(),
            Some(PendingInvalidationAction::Ranges(vec![
                PendingRange {
                    start: 0x1000,
                    end: 0x2000,
                    kind: InvalidationKind::Engine,
                },
                PendingRange {
                    start: 0x2000,
                    end: 0x3000,
                    kind: InvalidationKind::Code,
                },
                PendingRange {
                    start: 0x3000,
                    end: 0x4000,
                    kind: InvalidationKind::ReusableCode,
                },
            ]))
        );
    }

    #[test]
    fn full_invalidation_supersedes_ranges() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);
        pending.record_all();

        assert_eq!(pending.take(), Some(PendingInvalidationAction::All));
        assert_eq!(pending.take(), None);
    }

    #[test]
    fn drain_processes_notifications_arriving_during_invalidation() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);

        let mut actions = 0;
        pending.drain(|_| {
            actions += 1;
            if actions == 1 {
                pending.record_range(0x3000, 0x4000, InvalidationKind::Code);
            }
        });

        assert_eq!(actions, 2);
        assert_eq!(pending.take(), None);
    }

    #[test]
    fn active_drain_keeps_an_empty_queue_on_the_slow_path() {
        let pending = PendingInvalidations::new();
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);

        pending.drain(|_| {
            assert!(pending.ranges.is_empty());
            assert!(pending.needs_drain());
        });

        assert!(!pending.needs_drain());
    }

    #[test]
    fn waiting_dispatchers_return_only_after_the_drain_applies() {
        const WAITERS: usize = 8;

        let pending = Arc::new(PendingInvalidations::new());
        let applied = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(AtomicUsize::new(0));
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);

        let drainer = {
            let pending = Arc::clone(&pending);
            let applied = Arc::clone(&applied);
            let started = Arc::clone(&started);
            thread::spawn(move || {
                pending.drain(|_| {
                    started.store(1, Ordering::Release);
                    // Hold the drain past the spin window so waiters sleep.
                    while started.load(Ordering::Acquire) != WAITERS + 1 {
                        thread::yield_now();
                    }
                    applied.fetch_add(1, Ordering::Release);
                });
            })
        };
        while started.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }

        let mut waiters = Vec::new();
        for _ in 0..WAITERS {
            let pending = Arc::clone(&pending);
            let applied = Arc::clone(&applied);
            let started = Arc::clone(&started);
            waiters.push(thread::spawn(move || {
                assert!(pending.needs_drain());
                started.fetch_add(1, Ordering::AcqRel);
                pending.drain(|_| panic!("the drain in progress owns the queued range"));
                assert_eq!(applied.load(Ordering::Acquire), 1);
            }));
        }
        for waiter in waiters {
            waiter.join().unwrap();
        }
        drainer.join().unwrap();
        assert!(!pending.needs_drain());
    }

    #[test]
    fn a_waiter_drains_ranges_recorded_during_another_drain() {
        let pending = Arc::new(PendingInvalidations::new());
        let stage = Arc::new(AtomicUsize::new(0));
        let applied = Arc::new(AtomicUsize::new(0));
        pending.record_range(0x1000, 0x2000, InvalidationKind::Code);

        let drainer = {
            let pending = Arc::clone(&pending);
            let stage = Arc::clone(&stage);
            let applied = Arc::clone(&applied);
            thread::spawn(move || {
                pending.drain(|_| {
                    if applied.fetch_add(1, Ordering::AcqRel) == 0 {
                        stage.store(1, Ordering::Release);
                        while stage.load(Ordering::Acquire) != 2 {
                            thread::yield_now();
                        }
                    }
                });
            })
        };
        while stage.load(Ordering::Acquire) != 1 {
            thread::yield_now();
        }
        let waiter = {
            let pending = Arc::clone(&pending);
            let stage = Arc::clone(&stage);
            let applied = Arc::clone(&applied);
            thread::spawn(move || {
                pending.record_range(0x3000, 0x4000, InvalidationKind::Code);
                stage.store(2, Ordering::Release);
                pending.drain(|_| {
                    applied.fetch_add(1, Ordering::AcqRel);
                });
                // Whichever thread applied the late range did so before this
                // drain returned.
                assert_eq!(applied.load(Ordering::Acquire), 2);
            })
        };
        waiter.join().unwrap();
        drainer.join().unwrap();
        assert_eq!(applied.load(Ordering::Acquire), 2);
        assert!(!pending.needs_drain());
    }

    #[test]
    fn concurrent_record_and_take_preserves_every_range() {
        const PRODUCERS: usize = 4;
        const RANGES_PER_PRODUCER: usize = 512;

        let pending = Arc::new(PendingInvalidations::new());
        let completed = Arc::new(AtomicUsize::new(0));
        let mut producers = Vec::new();
        for producer in 0..PRODUCERS {
            let pending = Arc::clone(&pending);
            let completed = Arc::clone(&completed);
            producers.push(thread::spawn(move || {
                for index in 0..RANGES_PER_PRODUCER {
                    let id = producer * RANGES_PER_PRODUCER + index;
                    let start = (id as u64) << 13;
                    pending.record_range(start, start + 0x1000, InvalidationKind::Code);
                }
                completed.fetch_add(1, Ordering::Release);
            }));
        }

        let mut observed = 0;
        while completed.load(Ordering::Acquire) != PRODUCERS {
            if let Some(action) = pending.take() {
                match action {
                    PendingInvalidationAction::Ranges(ranges) => observed += ranges.len(),
                    PendingInvalidationAction::All => {
                        panic!("bounded producer set must not overflow")
                    }
                    PendingInvalidationAction::MetadataAll(_)
                    | PendingInvalidationAction::MetadataUpdates(_) => unreachable!(),
                }
            }
            thread::yield_now();
        }
        for producer in producers {
            producer.join().unwrap();
        }
        while let Some(action) = pending.take() {
            match action {
                PendingInvalidationAction::Ranges(ranges) => observed += ranges.len(),
                PendingInvalidationAction::All => panic!("bounded producer set must not overflow"),
                PendingInvalidationAction::MetadataAll(_)
                | PendingInvalidationAction::MetadataUpdates(_) => unreachable!(),
            }
        }

        assert_eq!(observed, PRODUCERS * RANGES_PER_PRODUCER);
    }

    #[test]
    fn range_overflow_falls_back_to_full_invalidation() {
        let pending = PendingInvalidations::new();
        for index in 0..=MAX_PENDING_RANGES {
            let start = (index as u64) << 12;
            pending.record_range(start, start + 0x1000, InvalidationKind::Code);
        }

        assert_eq!(pending.take(), Some(PendingInvalidationAction::All));
    }

    #[test]
    fn fast_entry_state_word_tracks_queued_work_and_drain() {
        let pending = PendingInvalidations::new();
        assert_eq!(pending.state().load(Ordering::Acquire), 0);

        pending.record_range(0x1000, 0x2000, InvalidationKind::ReusableCode);
        assert_ne!(pending.state().load(Ordering::Acquire), 0);
        pending.drain(|_| {
            assert_ne!(pending.state().load(Ordering::Acquire), 0);
        });
        assert_eq!(pending.state().load(Ordering::Acquire), 0);

        pending.record_metadata(0x2000, 0x3000, MetadataUpdateKind::Poison);
        assert_ne!(pending.state().load(Ordering::Acquire), 0);
        pending.drain(|_| {
            assert_ne!(pending.state().load(Ordering::Acquire), 0);
        });
        assert_eq!(pending.state().load(Ordering::Acquire), 0);
    }

    #[test]
    fn active_publisher_keeps_state_nonzero_until_publish_finishes() {
        let pending = Arc::new(PendingInvalidations::new());
        let entered = Arc::new(AtomicUsize::new(0));
        let applied = Arc::new(AtomicUsize::new(0));

        pending
            .state()
            .fetch_add(ACTIVE_PUBLISHER_ONE, Ordering::AcqRel);
        assert_ne!(pending.state().load(Ordering::Acquire), 0);

        let drainer = {
            let pending = Arc::clone(&pending);
            let entered = Arc::clone(&entered);
            let applied = Arc::clone(&applied);
            thread::spawn(move || {
                entered.store(1, Ordering::Release);
                pending.drain(|action| {
                    if matches!(action, PendingInvalidationAction::Ranges(_)) {
                        applied.fetch_add(1, Ordering::AcqRel);
                    }
                });
            })
        };

        while entered.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }
        thread::yield_now();
        assert_ne!(pending.state().load(Ordering::Acquire), 0);

        assert!(
            pending
                .ranges
                .push(PendingRange {
                    start: 0x4000,
                    end: 0x5000,
                    kind: InvalidationKind::Code,
                })
                .is_ok()
        );
        pending.finish_publish(QUEUED_WORK);

        drainer.join().unwrap();
        assert_eq!(applied.load(Ordering::Acquire), 1);
        assert_eq!(pending.state().load(Ordering::Acquire), 0);
    }
}
