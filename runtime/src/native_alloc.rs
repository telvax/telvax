//! Allocation frames for native (MLIR/LLVM) code.
//!
//! Generated functions call `tv_native_enter` on entry and `tv_native_leave` on every return.
//! Buffers made by `tv_native_alloc` belong to the innermost frame. Before returning, the generated
//! code calls `tv_native_keep` for each pointer in its result: that moves the buffer to the caller's
//! frame, so a value that escapes a call is freed when its final owner returns. Everything left in
//! a frame is released by `tv_native_leave`. Interned text constants are not in any frame and are
//! therefore never freed; passing one to `keep` is a no-op.
//!
//! The counters are thread-local: a JIT call and the test that measures it share a thread, while
//! unrelated threads cannot perturb the numbers.

use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;

struct Buffer {
    ptr: *mut u8,
    layout: Layout,
}

#[derive(Default)]
struct State {
    /// Frame zero owns allocations made outside a generated function (for example by the host).
    frames: Vec<Vec<Buffer>>,
    live_bytes: i64,
    live_buffers: i64,
    allocations: u64,
    releases: u64,
}

impl State {
    fn new() -> Self {
        Self {
            frames: vec![Vec::new()],
            ..State::default()
        }
    }
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::new());
}

/// Enter a new allocation frame. Returns the frame's depth for diagnostics.
#[unsafe(no_mangle)]
pub extern "C" fn tv_native_enter() -> i64 {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.frames.push(Vec::new());
        (s.frames.len() - 1) as i64
    })
}

/// Release every buffer still owned by the innermost frame and leave it.
#[unsafe(no_mangle)]
pub extern "C" fn tv_native_leave() {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if s.frames.len() <= 1 {
            return;
        }
        let frame = s.frames.pop().expect("frame exists");
        for b in frame {
            // SAFETY: `b` was allocated by `tv_native_alloc` with the same layout.
            unsafe { dealloc(b.ptr, b.layout) };
            s.live_bytes -= b.layout.size() as i64;
            s.live_buffers -= 1;
            s.releases += 1;
        }
    });
}

/// Allocate `n` bytes owned by the current frame. Never returns null for `n == 0`.
#[unsafe(no_mangle)]
pub extern "C" fn tv_native_alloc(n: i64) -> *mut u8 {
    let size = n.max(1) as usize;
    let layout = Layout::from_size_align(size, 8).expect("valid buffer size");
    // SAFETY: the layout has a non-zero size and a power-of-two alignment.
    let ptr = unsafe { alloc(layout) };
    if !ptr.is_null() {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.frames
                .last_mut()
                .expect("root frame exists")
                .push(Buffer { ptr, layout });
            s.live_bytes += size as i64;
            s.live_buffers += 1;
            s.allocations += 1;
        });
    }
    ptr
}

/// Transfer ownership of `p` from the current frame to the caller's frame.
/// Unknown pointers (text constants, caller-owned arguments, already moved buffers) are ignored.
#[unsafe(no_mangle)]
pub extern "C" fn tv_native_keep(p: *const u8) {
    if p.is_null() {
        return;
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if s.frames.len() < 2 {
            return;
        }
        let current = s.frames.len() - 1;
        let found = s.frames[current]
            .iter()
            .position(|b| b.ptr == p.cast_mut());
        if let Some(i) = found {
            let b = s.frames[current].remove(i);
            // Ownership moves up; the counters stay unchanged because nothing was freed yet.
            s.frames[current - 1].push(b);
        }
    });
}

/// Bytes alive in this thread's native frames.
pub fn live_bytes() -> i64 {
    STATE.with(|s| s.borrow().live_bytes)
}

/// Number of buffers alive in this thread's native frames.
pub fn live_buffers() -> i64 {
    STATE.with(|s| s.borrow().live_buffers)
}

/// Native allocations made by this thread since the process started.
pub fn allocations() -> u64 {
    STATE.with(|s| s.borrow().allocations)
}

/// Native buffers released by this thread since the process started.
pub fn releases() -> u64 {
    STATE.with(|s| s.borrow().releases)
}
