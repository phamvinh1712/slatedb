use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

const SHARD_COUNT: usize = 64;
const FLUSH_THRESHOLD: usize = 64 * 1024;

static NEXT_THREAD_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    // Non-Drop const TLS avoids destructor registration, which Rust forbids in #[global_allocator].
    static THREAD_SHARD: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

#[uniffi::export]
fn native_allocated_bytes() -> u64 {
    ALLOCATOR.live_bytes() as u64
}

#[uniffi::export]
fn native_peak_allocated_bytes() -> u64 {
    ALLOCATOR.peak_bytes() as u64
}

#[repr(align(128))]
struct AllocationShard(AtomicIsize);

struct CountingAllocator<A> {
    inner: A,
    global_live: AtomicIsize,
    peak: AtomicUsize,
    shards: [AllocationShard; SHARD_COUNT],
}

impl<A> CountingAllocator<A> {
    const fn new(inner: A) -> Self {
        Self {
            inner,
            global_live: AtomicIsize::new(0),
            peak: AtomicUsize::new(0),
            shards: [const { AllocationShard(AtomicIsize::new(0)) }; SHARD_COUNT],
        }
    }

    fn live_bytes(&self) -> usize {
        let total = self
            .shards
            .iter()
            .fold(self.global_live.load(Ordering::Relaxed), |sum, shard| {
                sum.wrapping_add(shard.0.load(Ordering::Relaxed))
            });
        let live = total.max(0) as usize;
        if live > 0 {
            self.peak.fetch_max(live, Ordering::Relaxed);
        }
        live
    }

    fn peak_bytes(&self) -> usize {
        self.live_bytes();
        self.peak.load(Ordering::Relaxed)
    }

    fn add_global(&self, delta: isize) {
        if delta == 0 {
            return;
        }
        let current = self
            .global_live
            .fetch_add(delta, Ordering::Relaxed)
            .wrapping_add(delta);
        if delta > 0 && current > 0 {
            self.peak.fetch_max(current as usize, Ordering::Relaxed);
        }
    }

    fn shard_index() -> usize {
        THREAD_SHARD.with(|slot| match slot.get() {
            0 => {
                let next = NEXT_THREAD_SHARD.fetch_add(1, Ordering::Relaxed) & (SHARD_COUNT - 1);
                slot.set(next + 1);
                next
            }
            assigned => assigned - 1,
        })
    }

    fn record(&self, delta: isize) {
        if delta == 0 {
            return;
        }
        if delta.unsigned_abs() >= FLUSH_THRESHOLD {
            self.add_global(delta);
            return;
        }
        let shard = &self.shards[Self::shard_index()].0;
        let updated = shard
            .fetch_add(delta, Ordering::Relaxed)
            .wrapping_add(delta);
        if updated.unsigned_abs() >= FLUSH_THRESHOLD {
            self.add_global(shard.swap(0, Ordering::Relaxed));
        }
    }

    fn record_ptr(&self, ptr: *mut u8, delta: isize) -> *mut u8 {
        if !ptr.is_null() {
            self.record(delta);
        }
        ptr
    }
}

unsafe impl<A: GlobalAlloc> GlobalAlloc for CountingAllocator<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.record_ptr(self.inner.alloc(layout), layout.size() as isize)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        self.record_ptr(self.inner.alloc_zeroed(layout), layout.size() as isize)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.record(-(layout.size() as isize));
        self.inner.dealloc(ptr, layout);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let delta = (new_size as isize).wrapping_sub(layout.size() as isize);
        self.record_ptr(self.inner.realloc(ptr, layout, new_size), delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;
    use std::sync::atomic::AtomicPtr;
    use std::thread;

    #[test]
    fn counts_zeroed_allocation_and_resizes() {
        let allocator = CountingAllocator::new(System);
        let mut layout = Layout::from_size_align(64, 8).unwrap();

        unsafe {
            let mut ptr = allocator.alloc_zeroed(layout);
            assert!(!ptr.is_null());
            assert_eq!(allocator.live_bytes(), layout.size());
            assert_eq!(allocator.peak_bytes(), layout.size());
            assert_eq!(std::slice::from_raw_parts(ptr, layout.size()), &[0; 64]);

            for size in [256, 16] {
                ptr = allocator.realloc(ptr, layout, size);
                assert!(!ptr.is_null());
                layout = Layout::from_size_align(size, layout.align()).unwrap();
                assert_eq!(allocator.live_bytes(), size);
            }
            assert_eq!(allocator.peak_bytes(), 256);

            allocator.dealloc(ptr, layout);
        }
        assert_eq!(allocator.live_bytes(), 0);
        assert_eq!(allocator.peak_bytes(), 256);
    }

    struct RejectResize;

    unsafe impl GlobalAlloc for RejectResize {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            System.alloc(layout)
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            System.dealloc(ptr, layout);
        }

        unsafe fn realloc(&self, _ptr: *mut u8, _layout: Layout, _new_size: usize) -> *mut u8 {
            ptr::null_mut()
        }
    }

    #[test]
    fn failed_resize_preserves_live_bytes() {
        let allocator = CountingAllocator::new(RejectResize);
        let layout = Layout::from_size_align(64, 8).unwrap();

        unsafe {
            let ptr = allocator.alloc(layout);
            assert!(!ptr.is_null());
            assert!(allocator.realloc(ptr, layout, 256).is_null());
            assert_eq!(allocator.live_bytes(), layout.size());
            allocator.dealloc(ptr, layout);
        }
        assert_eq!(allocator.live_bytes(), 0);
        assert_eq!(allocator.peak_bytes(), 64);
    }

    #[test]
    fn counts_cross_thread_free() {
        let allocator = CountingAllocator::new(System);
        let layout = Layout::from_size_align(64, 8).unwrap();

        let ptr = unsafe { allocator.alloc(layout) };
        assert!(!ptr.is_null());
        assert_eq!(allocator.live_bytes(), layout.size());

        let ptr = AtomicPtr::new(ptr);
        thread::scope(|scope| {
            scope.spawn(|| {
                unsafe { allocator.dealloc(ptr.load(Ordering::Relaxed), layout) };
            });
        });
        assert_eq!(allocator.live_bytes(), 0);
        assert_eq!(allocator.peak_bytes(), layout.size());
    }

    #[test]
    fn tracks_large_allocation_peak_immediately() {
        let allocator = CountingAllocator::new(System);
        let layout = Layout::from_size_align(128 * 1024, 8).unwrap();

        unsafe {
            let ptr = allocator.alloc(layout);
            assert!(!ptr.is_null());
            assert_eq!(allocator.global_live.load(Ordering::Relaxed), 128 * 1024);
            assert_eq!(allocator.peak.load(Ordering::Relaxed), 128 * 1024);
            allocator.dealloc(ptr, layout);
        }
        assert_eq!(allocator.live_bytes(), 0);
        assert_eq!(allocator.peak_bytes(), 128 * 1024);
    }

    #[test]
    fn batches_small_allocations_until_threshold() {
        let allocator = CountingAllocator::new(System);
        let layout = Layout::from_size_align(1024, 8).unwrap();
        let mut ptrs = Vec::with_capacity(64);

        unsafe {
            for _ in 0..63 {
                let ptr = allocator.alloc(layout);
                assert!(!ptr.is_null());
                ptrs.push(ptr);
            }
            assert_eq!(allocator.global_live.load(Ordering::Relaxed), 0);

            let ptr = allocator.alloc(layout);
            assert!(!ptr.is_null());
            ptrs.push(ptr);
            assert_eq!(allocator.global_live.load(Ordering::Relaxed), 64 * 1024);
            assert_eq!(allocator.peak.load(Ordering::Relaxed), 64 * 1024);

            for ptr in ptrs {
                allocator.dealloc(ptr, layout);
            }
        }
        assert_eq!(allocator.live_bytes(), 0);
        assert_eq!(allocator.peak_bytes(), 64 * 1024);
    }
}
