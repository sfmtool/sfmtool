// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

#![cfg(any(windows, target_os = "macos", target_os = "linux"))]

//! The viewer's windowed tests: what only a real window, on a real desktop,
//! can be asked.
//!
//! **The tests read the window through the viewer's own MCP endpoint.** A
//! viewer launched with `--mcp 0` answers `get_widgets` with every widget egui
//! drew in a frame (role, name, rectangle, enabled and toggled state) and the
//! dialogs and menus drawn above the dock, and `click` presses a widget the way
//! a person's mouse would. That is the same information the platform's
//! accessibility tree carries, read in the viewer's process instead of across
//! the operating system's accessibility bridge, which is the expensive part: on
//! a GitHub-hosted Windows runner one walk of the viewer's tree through that
//! bridge took about 18.6s. See `specs/gui/architecture.md` § "Testing" for how
//! the suite reads the window, and `specs/gui/mcp-server.md` § "`get_widgets`",
//! § "`click` / `hover`" and § "What synthetic input does not exercise" for the
//! tools.
//!
//! **One smoke test reads the tree through the platform, on Windows only**:
//! `window_appears` asks UI Automation for the viewer's window subtree and
//! checks that the menu bar's buttons are in it. What it checks is outside the
//! viewer's process, so MCP cannot show it. Its doc says why it runs on Windows
//! alone.
//!
//! **One test sends real OS input**:
//! `a_real_right_click_opens_the_reconstruction_rows_context_menu` (Windows
//! only) presses the right mouse button with `SendInput` and checks that it
//! reaches egui. A synthetic `click` over MCP goes into egui's input directly
//! and cannot see a defect in how the operating system's input gets there. It
//! finds where to press, and reads the menu that opened, over MCP.
//!
//! The MCP tests wait on the endpoint, polling `get_widgets` until the window's
//! menu bar is listed (see [`McpViewer::launched`]), and anything else that has
//! to wait for state polls an MCP read with a deadline. ([`dump_widgets`],
//! `#[ignore]`d, prints the whole window's listing for a person debugging one.)
//!
//! Setup goes through the **command line** where it can: `--demo` in place of
//! driving File > Load Demo Data… and its dialog.
//! [`the_scene_panel_lists_the_loaded_reconstruction`] is the one test that
//! drives that route, and says so.
//!
//! **The suite reports its own cost**: every test prints a `UIPROBE` line as
//! its [`Guard`] drops, which is how a reader of one CI log tells a slow runner
//! apart from an expensive suite. See [`Guard::report`] for the fields.

use std::cell::Cell;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sfmtool_sfmr_format::{
    read_sfmr, write_sfmr, ColourCalibrationRecord, ColourImageStatus, ColourModelColumns,
    ReadingSampler, SfmrData, StoredColourCalibrationOptions, ViewDirectionStatus,
    ViewDirectionTermColumns, ViewDirectionTermFigures,
};

/// Serializes the UI tests so at most one `sfm-explorer` window is alive at a
/// time. `cargo test` runs tests on multiple threads by default, and several
/// viewers at once compete for one desktop and one GPU. Two tests also share
/// one on-disk file, the default layout (see [`DefaultLayoutFile`]), and the
/// Windows-only right-click test drives the real cursor, which belongs to
/// whichever window is in front. Each test holds this lock for its whole body,
/// so a plain `cargo test` behaves the same as `--test-threads=1` without the
/// caller having to remember the flag.
static UI_TEST_LOCK: Mutex<()> = Mutex::new(());

fn ui_test_lock() -> MutexGuard<'static, ()> {
    // A panicking test (every assertion failure here panics) would otherwise
    // poison the mutex and turn every later test into a spurious failure;
    // recover the guard instead so the suite keeps running serially.
    UI_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// --- What the suite costs, as the suite sees it ---
//
// Costs with different causes are added together in a job's wall clock:
// launching a viewer (process spawn, GPU init, the first frame), querying the
// platform's accessibility tree (a cross-process snapshot of the window's
// subtree), and the MCP calls the tests make. A log that reports only the total
// cannot tell them apart, nor tell a change that made the *suite* cheaper from
// a run that happened to land on a faster machine. So each is counted and
// printed separately; see `Guard::report`.

/// Waits on the accessibility tree run since the current [`Guard`] was made.
static OPS: AtomicU64 = AtomicU64::new(0);
/// Nanoseconds spent inside those waits.
static OP_NANOS: AtomicU64 = AtomicU64::new(0);
/// UI Automation subtree queries run since then, and the nanoseconds spent
/// inside them — the *platform's* share of `OP_NANOS`. See `walked`.
static WALKS: AtomicU64 = AtomicU64::new(0);
static WALK_NANOS: AtomicU64 = AtomicU64::new(0);
/// Nanoseconds spent getting a UI Automation element for the viewer's window,
/// which is neither of the above and is reported on its own. See `UiaWindow`.
static WINDOW_NANOS: AtomicU64 = AtomicU64::new(0);
/// MCP tool calls made since then, polls included, and the nanoseconds spent
/// waiting for their replies. See [`McpViewer::call`].
static CALLS: AtomicU64 = AtomicU64::new(0);
static CALL_NANOS: AtomicU64 = AtomicU64::new(0);
/// The same, plus launch time and wall time, accumulated over every test this
/// process has run, for the `UIPROBE TOTAL` line.
static TOTAL_TESTS: AtomicU64 = AtomicU64::new(0);
static TOTAL_LAUNCH_NANOS: AtomicU64 = AtomicU64::new(0);
static TOTAL_OPS: AtomicU64 = AtomicU64::new(0);
static TOTAL_OP_NANOS: AtomicU64 = AtomicU64::new(0);
static TOTAL_WALKS: AtomicU64 = AtomicU64::new(0);
static TOTAL_WALK_NANOS: AtomicU64 = AtomicU64::new(0);
static TOTAL_WINDOW_NANOS: AtomicU64 = AtomicU64::new(0);
static TOTAL_CALLS: AtomicU64 = AtomicU64::new(0);
static TOTAL_CALL_NANOS: AtomicU64 = AtomicU64::new(0);
static TOTAL_NANOS: AtomicU64 = AtomicU64::new(0);

/// Zero the per-test counters and start the clock a `UIPROBE` line is measured
/// from. Every path that makes a [`Guard`] calls this immediately before
/// spawning the viewer, and nothing else does.
///
/// **Process-wide counters are sound here only because of [`UI_TEST_LOCK`].**
/// The instrumented calls go through UI Automation and the MCP endpoint, which
/// know nothing about the guard, so the counters cannot hang off one — but
/// every test holds that lock for its whole body, so exactly one guard is ever
/// alive and "the operations since the last reset" and "this test's
/// operations" are the same set.
fn begin_accounting() -> Instant {
    for counter in [
        &OPS,
        &OP_NANOS,
        &WALKS,
        &WALK_NANOS,
        &WINDOW_NANOS,
        &CALLS,
        &CALL_NANOS,
    ] {
        counter.store(0, Ordering::Relaxed);
    }
    Instant::now()
}

/// Run one wait on the accessibility tree, counting it and timing it.
///
/// **One call here is one `op`, however many subtree queries happen inside
/// it.** That keeps `ops` a deterministic fingerprint of suite *shape* rather
/// than of how a particular run went: a run that had to poll three times
/// reports the same `ops` as one that did not, and pays for it in `op_ms`
/// where the time actually went.
#[cfg(windows)]
fn measured<T>(op: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let out = op();
    OPS.fetch_add(1, Ordering::Relaxed);
    OP_NANOS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Run one UI Automation subtree query, counting it and timing it.
///
/// **A different counter from `measured`, asking a different question.** An
/// `op` is what a *test* asked for; a `walk` is what the *platform* was asked
/// to do to service it, and moves with the run. One op is one or many walks —
/// a wait that polls three times for the menu bar walks three times — so
/// `walks` is never a second spelling of `ops`.
///
/// Bracketing only the query, never the `sleep` between two of them, makes
/// `walk_ms` the platform's share and `op_ms − walk_ms` the suite's own
/// waiting — the difference between a tree query that is expensive and an app
/// that is slow to draw.
#[cfg(windows)]
fn walked<T>(query: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let out = query();
    WALKS.fetch_add(1, Ordering::Relaxed);
    WALK_NANOS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// The viewer's command line with the given arguments, not yet spawned.
///
/// Every test but the two that start on a saved layout passes
/// `--no-default-layout`: a developer who has saved a layout of their own to
/// `~/.sfm-explorer-default-layout.json` must not have this suite's panel
/// assertions fail on their machine.
///
/// The viewer's temporary directory is `scratch`, a directory of the test's
/// own, through the variables `std::env::temp_dir` reads on each platform: a
/// demo load writes its workspace there, and a viewer the test kills leaves
/// it there, to be deleted with the directory rather than left for the next
/// viewer's sweep of the system temporary directory.
fn command(args: &[&str], scratch: &std::path::Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_sfm-explorer"));
    cmd.args(args);
    for variable in ["TMP", "TEMP", "TMPDIR"] {
        cmd.env(variable, scratch);
    }
    cmd
}

/// Owns a launched `sfm-explorer` process, anything the test put on disk
/// outside its own directory, and the serialization lock for the test that
/// spawned it.
///
/// Fields drop in declaration order, and the order is the point: `child` is
/// killed (its window torn down), then `_layout_file` is put back, and only
/// then is `_lock` released and the next test free to launch. Both of the
/// things before the lock are shared with every other test — one desktop, and
/// one path in the developer's home directory — so releasing the lock while
/// either is still in flight hands the next test a machine that is not yet the
/// one it asked for.
struct Guard {
    /// When the viewer was spawned, and how long it took to become usable —
    /// the two halves of the `UIPROBE` line's `launch_ms`, filled in by
    /// [`McpViewer::launched`] or by `window_appears`. Neither owns anything,
    /// so neither takes part in the drop order described above.
    started: Instant,
    launch: Cell<Option<Duration>>,
    child: Child,
    /// The viewer's temporary directory ([`command`]), deleted once the
    /// viewer is killed, with any demo workspace it wrote.
    _temp_dir: tempfile::TempDir,
    /// The default layout file this test wrote, for the two tests that start
    /// the viewer on one. Held here so that it is restored *under* the lock:
    /// restored after the lock is released, it would race the next test's own
    /// `rename` of that one path, which fails with "Access is denied".
    _layout_file: Option<DefaultLayoutFile>,
    _lock: MutexGuard<'static, ()>,
}

impl Guard {
    /// Acquire the serialization lock, then launch the viewer under it with no
    /// MCP endpoint, for the smoke test that reads it through the platform.
    #[cfg(windows)]
    fn new() -> Self {
        let lock = ui_test_lock();
        let started = begin_accounting();
        let temp_dir = tempfile::tempdir().expect("a temporary directory");
        Guard {
            started,
            launch: Cell::new(None),
            child: command(&["--no-default-layout"], temp_dir.path())
                .spawn()
                .expect("failed to spawn sfm-explorer"),
            _temp_dir: temp_dir,
            _layout_file: None,
            _lock: lock,
        }
    }

    /// The viewer's process id.
    #[cfg(windows)]
    fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Print this test's `UIPROBE` line, and the running `UIPROBE TOTAL`.
    ///
    /// ```text
    /// UIPROBE test=file_menu_items launch_ms=369 window_ms=0 ops=0 op_ms=0 walks=0 walk_ms=0 calls=2 call_ms=12 total_ms=431
    /// UIPROBE TOTAL tests=20 launch_ms=10438 window_ms=16 ops=1 op_ms=35 walks=2 walk_ms=67 calls=54 call_ms=660 total_ms=13672 mean_launch_ms=521 mean_op_ms=35 mean_walk_ms=33 mean_call_ms=12
    /// ```
    ///
    /// `launch_ms` is the runner-speed yardstick: spawning a process, waiting
    /// for the GPU and for the viewer to become usable is work the suite cannot
    /// make cheaper, so `mean_launch_ms` moving between two runs means the
    /// *machine* moved. For the smoke test "usable" is the viewer's window
    /// becoming visible, which it does only once its UI Automation provider is
    /// registered; for an MCP test it is `get_widgets` listing the menu bar.
    ///
    /// `window_ms`, `ops`, `op_ms`, `walks` and `walk_ms` are the
    /// accessibility bridge's share, and are zero for every test but the
    /// Windows smoke test. `window_ms` is getting a UI Automation element for
    /// the viewer's window (see `UiaWindow::of`). `ops` is how many *waits* on
    /// the tree the tests made, which only a change to the tests moves; `walks`
    /// is how many UI Automation subtree queries serviced them, and `walk_ms`
    /// the time inside those calls — so `walk_ms` near `op_ms` says the
    /// platform's query is what costs, and a gap says the suite was waiting for
    /// the app to draw. `mean_walk_ms` is the price of one tree query, which
    /// against a tree size (see `window_appears`, which prints one) gives a
    /// per-node figure. See `walked`.
    ///
    /// `calls` and `call_ms` are the MCP tool calls a test made after the
    /// launch, polls included, and the time spent waiting for their replies.
    /// Each reply comes after at least one frame the viewer drew, so
    /// `mean_call_ms` is close to the price of a few frames.
    ///
    /// libtest offers no end-of-suite hook, so the `TOTAL` line is cumulative
    /// and re-printed after every test; the last one is the run's. That also
    /// means a run that aborts halfway still reports what it spent.
    ///
    /// Emitted from `Drop`, so a **panicking** test — every assertion failure
    /// here panics — reports too, which is when the numbers are most wanted.
    /// The test's name comes from its thread, which libtest names after it
    /// even under `--test-threads=1`. A guard whose viewer never became usable
    /// reports `launch_ms=0`.
    ///
    /// None of this reaches a green CI log without `--nocapture`: libtest
    /// captures a passing test's stdout and discards it. Both invocations of
    /// this suite pass the flag — the `ui-test` task in `pixi.toml` and its
    /// Linux override, which every `ui-test-*` CI job runs.
    fn report(&self) {
        let total = self.started.elapsed();
        let launch = self.launch.get().unwrap_or_default();
        let ops = OPS.load(Ordering::Relaxed);
        let op_nanos = OP_NANOS.load(Ordering::Relaxed);
        let walks = WALKS.load(Ordering::Relaxed);
        let walk_nanos = WALK_NANOS.load(Ordering::Relaxed);
        let window_nanos = WINDOW_NANOS.load(Ordering::Relaxed);
        let calls = CALLS.load(Ordering::Relaxed);
        let call_nanos = CALL_NANOS.load(Ordering::Relaxed);

        let add =
            |counter: &AtomicU64, value: u64| counter.fetch_add(value, Ordering::Relaxed) + value;
        let tests = add(&TOTAL_TESTS, 1);
        let launch_total = add(&TOTAL_LAUNCH_NANOS, launch.as_nanos() as u64);
        let ops_total = add(&TOTAL_OPS, ops);
        let op_nanos_total = add(&TOTAL_OP_NANOS, op_nanos);
        let walks_total = add(&TOTAL_WALKS, walks);
        let walk_nanos_total = add(&TOTAL_WALK_NANOS, walk_nanos);
        let window_nanos_total = add(&TOTAL_WINDOW_NANOS, window_nanos);
        let calls_total = add(&TOTAL_CALLS, calls);
        let call_nanos_total = add(&TOTAL_CALL_NANOS, call_nanos);
        let nanos_total = add(&TOTAL_NANOS, total.as_nanos() as u64);

        let ms = |nanos: u64| nanos / 1_000_000;
        let name = std::thread::current()
            .name()
            .unwrap_or("<unnamed>")
            .to_string();
        // Leading newline: under `--nocapture` libtest has already written
        // `test <name> ... ` and is waiting to finish that line with the
        // verdict, so without it both lines below start mid-line and `^UIPROBE`
        // matches only the `TOTAL` one.
        println!(
            "\nUIPROBE test={name} launch_ms={} window_ms={} ops={ops} op_ms={} walks={walks} \
             walk_ms={} calls={calls} call_ms={} total_ms={}",
            launch.as_millis(),
            ms(window_nanos),
            ms(op_nanos),
            ms(walk_nanos),
            ms(call_nanos),
            total.as_millis(),
        );
        // `checked_div`: a suite filtered down to tests that make no call of
        // one kind reports no mean for it rather than dividing by zero.
        println!(
            "UIPROBE TOTAL tests={tests} launch_ms={} window_ms={} ops={ops_total} op_ms={} \
             walks={walks_total} walk_ms={} calls={calls_total} call_ms={} total_ms={} \
             mean_launch_ms={} mean_op_ms={} mean_walk_ms={} mean_call_ms={}",
            ms(launch_total),
            ms(window_nanos_total),
            ms(op_nanos_total),
            ms(walk_nanos_total),
            ms(call_nanos_total),
            ms(nanos_total),
            ms(launch_total) / tests,
            ms(op_nanos_total).checked_div(ops_total).unwrap_or(0),
            ms(walk_nanos_total).checked_div(walks_total).unwrap_or(0),
            ms(call_nanos_total).checked_div(calls_total).unwrap_or(0),
        );
    }

    /// Wait up to `budget` for the app to exit on its own. Returns whether it
    /// did — `false` means it was still running when the budget ran out.
    fn wait_for_exit(&mut self, budget: Duration) -> bool {
        let deadline = Instant::now() + budget;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return true,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(100))
                }
                Ok(None) => return false,
                Err(e) => panic!("failed to poll the app process: {e}"),
            }
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.child.kill().ok();
        self.child.wait().ok();
        // Last, so `total_ms` covers the teardown the test also pays for.
        self.report();
    }
}

/// The viewer's apply timeout (`mcp::server::APPLY_TIMEOUT`): how long it waits
/// for its GUI thread before it answers a call with an error. The crate does
/// not export it, so it is repeated here, once, and the suite's other budgets
/// are sized from it. [`viewer_apply_timeout_matches_the_viewer`] fails when
/// the two differ.
const VIEWER_APPLY_TIMEOUT: Duration = Duration::from_secs(30);

/// [`VIEWER_APPLY_TIMEOUT`] is the viewer's `APPLY_TIMEOUT`, read from the
/// viewer's source, since the crate does not export the constant.
#[test]
fn viewer_apply_timeout_matches_the_viewer() {
    let server = include_str!("../src/mcp/server.rs");
    let definition = format!(
        "const APPLY_TIMEOUT: Duration = Duration::from_secs({});",
        VIEWER_APPLY_TIMEOUT.as_secs()
    );
    assert!(
        server.contains(&definition),
        "src/mcp/server.rs does not define `{definition}`; update VIEWER_APPLY_TIMEOUT"
    );
}

/// Budget for a launch, from the spawn until the viewer lists its menu bar:
/// four of the viewer's apply timeouts.
///
/// The first viewer of a CI job pays wgpu adapter and shader init on a cold
/// host (and, on Windows, a scan of the fresh binary), and it is the one that
/// is slow. Over 75 `ui-test-windows` jobs of 2026-12-13 to 2026-12-16 the
/// first launch took 1.3 to 3.4 s in 68, 3.8 to 5.3 s in two, 10 to 15 s in
/// four, and had not drawn a frame 69 s after the spawn in one, on a host whose
/// next launch took 21 s. That viewer began creating its GPU instance only 36 s
/// after the spawn: its GUI thread, which creates the window and the GPU device
/// before it draws, was slow, while the open of the file it was given ran on a
/// worker. Until the first frame every readiness poll waits out the viewer's
/// apply timeout, so the 60 s budget this replaces fitted two polls; four apply
/// timeouts are twice the time that failed. A viewer that never comes up
/// still fails within this budget plus one [`READ_TIMEOUT`].
const LAUNCH_TIMEOUT: Duration = VIEWER_APPLY_TIMEOUT.saturating_mul(4);

/// Budget for a widget to appear in, or change within, a listing or the
/// accessibility tree. Polls return as soon as the condition holds, so healthy
/// cases stay fast; only a genuine failure waits the full budget.
///
/// More than a nominal budget: a lookup straight after loading the demo scene
/// pays the scene renderer's wgpu pipeline init, which on a cold Windows CI
/// runner can take more than 5s.
const CONTENT_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a request waits for the viewer's reply on its socket.
///
/// Twice the viewer's own apply timeout ([`VIEWER_APPLY_TIMEOUT`]), after
/// which the viewer answers a call its GUI thread has not answered with an
/// error, so a slow frame meets the viewer's limit and its message rather than
/// this one. A viewer that never answers at all still fails the call within
/// this budget.
const READ_TIMEOUT: Duration = VIEWER_APPLY_TIMEOUT.saturating_mul(2);

/// How long a call, or a readiness poll of a launch, may take before it prints
/// a `UIPROBE SLOW` line.
///
/// On the hosted Windows runners, which draw through a software device, the
/// call that waits on the first frame to draw a scene just loaded has taken 5
/// to 9 s in passing runs and more than 10 s in failing ones. The line names
/// the test and the tool, so a log shows which call met a slow frame and how
/// slow it was.
const SLOW_CALL: Duration = Duration::from_secs(5);

/// Budget for the process to end after File > Quit.
///
/// The whole Quit test, launch and exit, takes 1 to 6 s on most hosts, and
/// the exit alone has taken more than 10 s on some hosted Windows runners.
const EXIT_TIMEOUT: Duration = Duration::from_secs(60);

// --- The smoke test: the accessibility tree, read through UI Automation ---

/// The viewer's window, as UI Automation sees it, and what a subtree query
/// against it needs.
///
/// The query is rooted at the window's own element, from `ElementFromHandle`,
/// so a `FindAllBuildCache(TreeScope_Subtree)` fetches the window and every
/// node beneath it in one cross-process call, with the two properties the test
/// reads (name and control type) cached on each node. The viewer runs a single
/// egui viewport, so its menus and popups are inside that one window.
#[cfg(windows)]
struct UiaWindow {
    root: windows::Win32::UI::Accessibility::IUIAutomationElement,
    everything: windows::Win32::UI::Accessibility::IUIAutomationCondition,
    request: windows::Win32::UI::Accessibility::IUIAutomationCacheRequest,
}

/// One node of a subtree query: its UI Automation control type and its name.
#[cfg(windows)]
type UiaNode = (
    windows::Win32::UI::Accessibility::UIA_CONTROLTYPE_ID,
    String,
);

#[cfg(windows)]
impl UiaWindow {
    /// The UI Automation element for `hwnd`, with a true condition and a cache
    /// request for name and control type ready for [`Self::walk`].
    ///
    /// Joins this thread to the multithreaded apartment, which is what UI
    /// Automation recommends for a client. libtest runs each test on a thread
    /// of its own, so the thread has no apartment yet; `S_FALSE`, for a thread
    /// already in the MTA, is a success too.
    fn of(hwnd: windows::Win32::Foundation::HWND) -> windows::core::Result<UiaWindow> {
        use windows::Win32::System::Com::{
            CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
        };
        use windows::Win32::UI::Accessibility::{
            CUIAutomation, IUIAutomation, UIA_ControlTypePropertyId, UIA_NamePropertyId,
        };
        let started = Instant::now();
        let window = unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
            let automation: IUIAutomation =
                CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)?;
            let request = automation.CreateCacheRequest()?;
            request.AddProperty(UIA_NamePropertyId)?;
            request.AddProperty(UIA_ControlTypePropertyId)?;
            UiaWindow {
                root: automation.ElementFromHandle(hwnd)?,
                everything: automation.CreateTrueCondition()?,
                request,
            }
        };
        WINDOW_NANOS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(window)
    }

    /// Every node in the window's subtree, the window itself included. One
    /// cross-process call, counted as one walk.
    fn walk(&self) -> windows::core::Result<Vec<UiaNode>> {
        use windows::Win32::UI::Accessibility::TreeScope_Subtree;
        walked(|| unsafe {
            let found =
                self.root
                    .FindAllBuildCache(TreeScope_Subtree, &self.everything, &self.request)?;
            (0..found.Length()?)
                .map(|i| {
                    let node = found.GetElement(i)?;
                    Ok((node.CachedControlType()?, node.CachedName()?.to_string()))
                })
                .collect()
        })
    }
}

/// Whether `nodes` holds a button named exactly `name`.
#[cfg(windows)]
fn has_button(nodes: &[UiaNode], name: &str) -> bool {
    use windows::Win32::UI::Accessibility::UIA_ButtonControlTypeId;
    nodes
        .iter()
        .any(|(kind, text)| *kind == UIA_ButtonControlTypeId && text == name)
}

/// The viewer's accessibility tree reaches UI Automation, with content in it.
///
/// The one test that checks the platform can read the viewer at all, which is
/// what a screen reader needs and what nothing inside the process can see. It
/// waits for the viewer's window, then polls a UI Automation subtree query of
/// that window until the menu bar's four buttons are in one snapshot, so a tree
/// that is published but empty fails here; the same snapshot must hold no
/// `View` button.
///
/// **Windows only, because the viewer's own accessibility logic is.** The
/// viewer creates its window hidden and shows it only after AccessKit has
/// registered its UI Automation provider (`sfm_explorer::run_with_args`), and that
/// ordering is what this checks. On macOS and Linux the AccessKit adapters are
/// egui-winit's, with no code of the viewer's around them. On every platform
/// the MCP tests already show that the tree has content, because
/// `get_widgets` reads the same AccessKit update the adapters publish.
#[cfg(windows)]
#[test]
fn window_appears() {
    let guard = Guard::new();
    let pid = guard.pid();

    // The window becomes visible only once the UI Automation provider is
    // registered, so that is where the launch ends.
    let deadline = Instant::now() + LAUNCH_TIMEOUT;
    let hwnd = loop {
        if let Some(&hwnd) = top_level_windows(pid).first() {
            break hwnd;
        }
        assert!(
            Instant::now() < deadline,
            "sfm-explorer never showed a window"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    guard.launch.set(Some(guard.started.elapsed()));

    let window = UiaWindow::of(hwnd)
        .unwrap_or_else(|e| panic!("no UI Automation element for the viewer's window: {e}"));
    let menu_bar = ["File", "Edit", "Go", "Panels"];
    let snapshot = measured(|| {
        let deadline = Instant::now() + CONTENT_TIMEOUT;
        loop {
            let last = match window.walk() {
                Ok(nodes) => {
                    let missing: Vec<&str> = menu_bar
                        .iter()
                        .copied()
                        .filter(|name| !has_button(&nodes, name))
                        .collect();
                    if missing.is_empty() {
                        break nodes;
                    }
                    format!("no {missing:?} button among {} nodes", nodes.len())
                }
                Err(e) => format!("the subtree query failed: {e}"),
            };
            assert!(
                Instant::now() < deadline,
                "the menu bar's buttons did not reach UI Automation: {last}"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    });
    assert!(
        !has_button(&snapshot, "View"),
        "UI Automation lists a View button in the menu bar"
    );
    report_tree_size(&window);
}

/// Print the `UIPROBE TREE` line: how big the tree a walk crosses actually is.
///
/// ```text
/// UIPROBE TREE nodes=52 walk_ms=31
/// ```
///
/// `mean_walk_ms` says what one tree query costs and says nothing about why,
/// because the two candidate whys — a tree with a lot of nodes in it, and a
/// platform that is slow per node — are indistinguishable without the
/// denominator. This is the denominator: `walk_ms / nodes` is the per-node
/// price.
///
/// Taken after `window_appears` has seen the menu bar, so the count is of a
/// published tree, and against the viewer's empty state. It is one more
/// [`UiaWindow::walk`], so it prices the same work the wait did, and counts the
/// window itself among the nodes.
#[cfg(windows)]
fn report_tree_size(window: &UiaWindow) {
    let started = Instant::now();
    let nodes = window.walk().map(|found| found.len());
    let walk = started.elapsed();
    match nodes {
        Ok(nodes) => println!("\nUIPROBE TREE nodes={nodes} walk_ms={}", walk.as_millis()),
        // Not an assertion: this line is a measurement the suite reports, and
        // a test named for whether the window appears must not start failing
        // over a second query of the tree inside it.
        Err(e) => println!(
            "\nUIPROBE TREE unavailable: {e} walk_ms={}",
            walk.as_millis()
        ),
    }
}

// --- Real OS input, aimed and read back over MCP (Windows) ---

/// Every visible, titled top-level window belonging to `pid`.
///
/// winit keeps helper windows of its own beside the UI — invisible and
/// untitled — so the filter is what picks out the window the human sees.
#[cfg(windows)]
fn top_level_windows(pid: u32) -> Vec<windows::Win32::Foundation::HWND> {
    use windows::core::BOOL;
    use windows::Win32::Foundation::{HWND, LPARAM, TRUE};
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowTextLengthW, GetWindowThreadProcessId, IsWindowVisible,
    };

    struct Wanted {
        pid: u32,
        found: Vec<HWND>,
    }

    unsafe extern "system" fn visit(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // Safe: `EnumWindows` below passes a pointer to a live `Wanted`, and
        // the enumeration finishes before that borrow ends.
        let wanted = unsafe { &mut *(lparam.0 as *mut Wanted) };
        let mut owner = 0u32;
        unsafe { GetWindowThreadProcessId(hwnd, Some(&mut owner)) };
        if owner == wanted.pid
            && unsafe { IsWindowVisible(hwnd) }.as_bool()
            && unsafe { GetWindowTextLengthW(hwnd) } > 0
        {
            wanted.found.push(hwnd);
        }
        TRUE
    }

    let mut wanted = Wanted {
        pid,
        found: Vec::new(),
    };
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut wanted as isize)) };
    wanted.found
}

/// Put the cursor on `(x, y)` and establish that a button pressed there will
/// reach the viewer, or panic saying what is in the way.
///
/// `SendInput` presses wherever the cursor is, on whatever window is under it,
/// and neither of those belongs to this process. The viewer has just launched,
/// something else on the desktop can be in front of it, the point can be
/// off-screen, and `SetCursorPos` can be clamped or refused outright — and from
/// inside the test all of those look the same as a broken context menu: the
/// widget lookup afterwards burns its full [`CONTENT_TIMEOUT`] and fails as if
/// the product had regressed.
///
/// So the aim is established before anything is pressed, and it is the *aim*
/// that is retried, never the assertion: a click that lands on the row and
/// opens no menu still fails, immediately and for the right reason.
#[cfg(windows)]
fn aim_at(pid: u32, x: i32, y: i32) {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetCursorPos, GetWindowThreadProcessId, SetCursorPos, SetForegroundWindow,
        SetWindowPos, WindowFromPoint, GA_ROOT, HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE,
        SWP_NOSIZE,
    };

    let mut last = "the viewer has no visible top-level window".to_string();
    for attempt in 0..20 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(150));
        }
        let Some(&hwnd) = top_level_windows(pid).first() else {
            continue;
        };
        // A window that is behind another still reports these screen
        // coordinates over MCP, so raising it is part of aiming rather
        // than a courtesy. Two calls, because the obvious one is not reliable:
        // `SetForegroundWindow` is refused whenever the caller is not already
        // the foreground process — which a test runner launched from a terminal
        // is not — and then the viewer stays behind it. `SetWindowPos` to
        // `HWND_TOPMOST` carries no such restriction: it changes Z order
        // without activating anything, which is all `WindowFromPoint` below
        // reads, and the left click the caller sends does the activating. The
        // check below is what decides, not either call.
        let _ = unsafe { SetForegroundWindow(hwnd) };
        let _ = unsafe {
            SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )
        };
        if let Err(e) = unsafe { SetCursorPos(x, y) } {
            last = format!("SetCursorPos({x}, {y}) failed: {e}");
            continue;
        }
        let mut at = POINT::default();
        if let Err(e) = unsafe { GetCursorPos(&mut at) } {
            last = format!("GetCursorPos failed: {e}");
            continue;
        }
        if (at.x, at.y) != (x, y) {
            last = format!(
                "the cursor went to ({}, {}) rather than ({x}, {y}); the point may be off-screen",
                at.x, at.y
            );
            continue;
        }
        let under = unsafe { GetAncestor(WindowFromPoint(POINT { x, y }), GA_ROOT) };
        let mut owner = 0u32;
        unsafe { GetWindowThreadProcessId(under, Some(&mut owner)) };
        if owner != pid {
            last = format!("({x}, {y}) is over process {owner}, not the viewer ({pid})");
            continue;
        }
        return;
    }
    panic!("could not aim at the viewer's own window: {last}");
}

/// Make this process per-monitor DPI aware, once, and panic if it is not.
///
/// `SetCursorPos`, `GetCursorPos` and `WindowFromPoint` take and return
/// coordinates in the calling process's DPI context. The viewer is per-monitor
/// aware (its manifest and `sfm_explorer::run_with_args` both say so), so the window
/// block's `inner_position` and a listing's `rect_px` are physical pixels. A
/// process that is not DPI aware sees a scaled display in logical pixels, and
/// its cursor would land at a fraction of the point it was given. Setting the
/// same awareness here makes the two processes' pixels the same pixels.
///
/// The call fails when the awareness is already set (by a manifest, or by an
/// earlier call), so its result is not what decides; the awareness read back
/// afterwards is.
#[cfg(windows)]
fn per_monitor_dpi_aware() {
    use windows::Win32::UI::HiDpi::{
        GetAwarenessFromDpiAwarenessContext, GetThreadDpiAwarenessContext,
        SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        DPI_AWARENESS_PER_MONITOR_AWARE,
    };
    static SET: std::sync::Once = std::sync::Once::new();
    SET.call_once(|| {
        let _ =
            unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    });
    let awareness = unsafe { GetAwarenessFromDpiAwarenessContext(GetThreadDpiAwarenessContext()) };
    assert_eq!(
        awareness, DPI_AWARENESS_PER_MONITOR_AWARE,
        "the test process is not per-monitor DPI aware, so its cursor coordinates \
         are not the viewer's physical pixels"
    );
}

/// A real right-click on the Scene panel's reconstruction row opens its context
/// menu.
///
/// Windows only, and driven by synthetic OS mouse input, because the defect
/// this guards lives *below* egui and nothing inside the viewer can see it:
/// `platform::windows::create_manager` turns on `EnableMouseInPointer` for
/// DirectManipulation, which routes every mouse button through `WM_POINTER` —
/// and winit 0.30 renders those as `Touch` events that egui's touch emulation
/// reads as the *primary* button. With that unhandled, no `secondary_clicked`
/// ever fires anywhere in the app: no context menu can open, and a right-click
/// on a tree row selects it like a left-click. A `click` over MCP goes into
/// egui's input directly and would pass;
/// [`the_reconstruction_rows_context_menu_lists_every_entry`] is that check,
/// and asserts on the menu's contents in detail.
///
/// The input is real and everything else goes over MCP. The point to press is
/// the window block's `inner_position` (the drawable area's corner on the
/// desktop) plus the centre of the `demo` label's `rect_px` in a listing of the
/// whole window, which is measured from that corner. Both are physical pixels,
/// and [`per_monitor_dpi_aware`] makes them the pixels `SetCursorPos` takes.
/// The menu is then read back with `get_widgets`, whose `owner.at_px` is the
/// point egui received the right button at, so the test also shows that the
/// press landed on the row it aimed at.
#[cfg(windows)]
#[test]
fn a_real_right_click_opens_the_reconstruction_rows_context_menu() {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEINPUT, MOUSE_EVENT_FLAGS,
    };

    // The return value is checked because `SendInput` is refused silently: UIPI
    // blocks injection into the session whenever the foreground window belongs
    // to a more privileged process, and the call then inserts nothing and
    // returns 0. Unchecked, the test would wait out its budget for a menu that
    // was never asked for and report it as a product failure.
    fn mouse_event(flags: MOUSE_EVENT_FLAGS) {
        let input = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: 0,
                    dy: 0,
                    mouseData: 0,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        let sent = unsafe { SendInput(&[input], std::mem::size_of::<INPUT>() as i32) };
        assert_eq!(
            sent,
            1,
            "SendInput inserted nothing: {}",
            windows::core::Error::from_thread()
        );
    }

    per_monitor_dpi_aware();
    let viewer = McpViewer::launch_demo();
    let pid = viewer.guard.pid();

    // The demo node's row is labelled "demo". Found in the Scene panel, so a
    // "demo" label elsewhere cannot be taken for it, and then read from a
    // listing of the whole window, whose rectangles are measured from the
    // drawable area's corner rather than from the panel's.
    let id = viewer.wait_for(
        json!({ "panel_name": "scene" }),
        "the demo row never appeared",
        |listing| find_widget(listing, "label", "demo").map(|label| label["widget"].clone()),
    );
    let listing = viewer.get_widgets(json!({}));
    let label = entries(&listing)
        .iter()
        .find(|widget| widget["widget"] == id)
        .unwrap_or_else(|| panic!("the demo label {id} is not in the window's listing"))
        .clone();
    let rect = label["rect_px"].clone();
    let window = viewer.ok("get_window_layout", json!({}))["window"].clone();
    let n = |value: &Value| value.as_i64().expect("a whole number of pixels") as i32;
    let origin = &window["inner_position"];
    assert!(
        origin.is_array(),
        "the window block has no inner_position to aim from: {window}"
    );
    let x = n(&origin[0]) + n(&rect[0]) + n(&rect[2]) / 2;
    let y = n(&origin[1]) + n(&rect[1]) + n(&rect[3]) / 2;
    // Where the aim came from, for a failure on a scaled or multi-monitor
    // desktop.
    println!(
        "\nright-click aim: scale_factor={} inner_position={origin} rect_px={rect} at=({x}, {y})",
        window["scale_factor"]
    );

    // Two moves with a pause: the app repaints on demand, and egui resolves a
    // click against the widget rects of the frame before it.
    for _ in 0..2 {
        aim_at(pid, x, y);
        std::thread::sleep(Duration::from_millis(250));
    }
    // A left click first, which both activates the window (a right-press on an
    // inactive one is swallowed by the activation) and selects the row, so the
    // menu has to open on a row whose selection just changed.
    mouse_event(MOUSEEVENTF_LEFTDOWN);
    std::thread::sleep(Duration::from_millis(120));
    mouse_event(MOUSEEVENTF_LEFTUP);
    std::thread::sleep(Duration::from_millis(400));

    // Aimed again: the pause above is long enough for the desktop to have
    // moved on, and the right-click is the one the assertion rests on.
    aim_at(pid, x, y);
    mouse_event(MOUSEEVENTF_RIGHTDOWN);
    std::thread::sleep(Duration::from_millis(120));
    mouse_event(MOUSEEVENTF_RIGHTUP);

    // Polled: the right button reaches the viewer through the OS, so no reply
    // waits for the frame that opens the menu.
    let menu = viewer.wait_for(
        json!({}),
        &format!(
            "the reconstruction row's context menu did not open on a right-click at ({x}, {y})"
        ),
        |listing| {
            listing["menus"].as_array()?.iter().find_map(|menu| {
                (menu["kind"] == "context_menu" && menu["owner"]["panel_name"] == "scene")
                    .then(|| menu.clone())
            })
        },
    );
    assert!(
        contains(&rect, &menu["owner"]["at_px"]),
        "the menu was opened at {} rather than on the demo label at {rect}",
        menu["owner"]["at_px"]
    );
    // A few entries, enough to say this is the reconstruction row's menu. The
    // MCP twin checks every entry and its state.
    for label in [
        "Select",
        "Zoom to Fit",
        "Bundle Adjust...",
        "Bake Transform",
        "Close",
    ] {
        assert!(
            menu_item(&menu, label).is_some(),
            "no {label:?} in the context menu: {menu}"
        );
    }
}

// --- Diagnostics ---

/// Diagnostic: print the whole window's `get_widgets` listing at the empty
/// state, as the MCP tests see it (run with `-- --ignored --nocapture`).
#[test]
#[ignore]
fn dump_widgets() {
    let viewer = McpViewer::launch();
    let listing = viewer.get_widgets(json!({}));
    println!(
        "{}",
        serde_json::to_string_pretty(&listing).expect("a listing is JSON")
    );
}

// --- Everything else: the viewer's own MCP endpoint ---

/// Print a `UIPROBE SLOW` line for a request that took [`SLOW_CALL`] or more:
/// a tool call, or with `launch` a readiness poll of [`McpViewer::launched`],
/// which is not counted among the calls and so would otherwise leave no trace
/// of how long the viewer took to answer.
fn report_if_slow(tool: &str, launch: bool, answered: bool, elapsed: Duration) {
    if elapsed < SLOW_CALL {
        return;
    }
    let test = std::thread::current()
        .name()
        .unwrap_or("<unnamed>")
        .to_string();
    let at = if launch { " at=launch" } else { "" };
    println!(
        "\nUIPROBE SLOW test={test} tool={tool}{at} answered={answered} call_ms={}",
        elapsed.as_millis(),
    );
}

/// A viewer with its MCP endpoint live, and the address it printed.
struct McpViewer {
    /// Held for its `Drop`, which kills the viewer and releases the
    /// serialization lock.
    guard: Guard,
    address: String,
}

impl McpViewer {
    /// Launch a viewer on an ephemeral port and wait until it lists its menu
    /// bar.
    ///
    /// `--mcp 0` rather than a fixed port, because a developer running this
    /// suite very likely has a viewer of their own on 8787 and a port
    /// collision is a fatal startup error by design.
    fn launch() -> McpViewer {
        McpViewer::launched(ui_test_lock(), None, &["--no-default-layout"])
    }

    /// The same, with the demo scene loaded: the command-line form of File >
    /// Load Demo Data…, which starts the same background load at the
    /// dialog's default point count. Returns once the load has landed and the
    /// node is in the scene, as `get_scene` lists it.
    fn launch_demo() -> McpViewer {
        let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", "--demo"]);
        viewer.wait_for_demo();
        viewer
    }

    /// Wait until the `demo` node the `--demo` load makes is in the scene.
    fn wait_for_demo(&self) {
        let deadline = Instant::now() + CONTENT_TIMEOUT;
        loop {
            let scene = self.call("get_scene", json!({}));
            if scene["structuredContent"]["scene"][0]["label"] == "demo" {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "the demo node never appeared: {scene}"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Put `contents` at `~/.sfm-explorer-default-layout.json` and launch the
    /// viewer on it, giving the file back when the test ends.
    ///
    /// Launched *without* `--no-default-layout`, so the file is read. Writing
    /// the file has to happen under the serialization lock — it is one file,
    /// and two tests writing it would each launch a viewer on the other's
    /// layout — and so does giving it back, which is why the guard owns it.
    fn launch_with_default_layout(contents: &str, args: &[&str]) -> McpViewer {
        let lock = ui_test_lock();
        let file = DefaultLayoutFile::written(contents);
        McpViewer::launched(lock, Some(file), args)
    }

    /// Spawn the viewer under a lock the caller has already taken, read the
    /// endpoint it prints, and wait until it is ready.
    ///
    /// Ready is `get_widgets` listing the menu bar's `File` button: the call
    /// is answered after a frame has been laid out, so a listing with the menu
    /// bar in it says the window exists and draws. No accessibility API is
    /// involved, so the launch costs a spawn and a first frame and nothing
    /// else. That point stops the `launch_ms` clock. One deadline,
    /// [`LAUNCH_TIMEOUT`] from the spawn, covers the endpoint line and the
    /// polls both.
    fn launched(
        lock: MutexGuard<'static, ()>,
        layout_file: Option<DefaultLayoutFile>,
        args: &[&str],
    ) -> McpViewer {
        let started = begin_accounting();
        let temp_dir = tempfile::tempdir().expect("a temporary directory");
        let mut cmd = command(&["--mcp", "0"], temp_dir.path());
        cmd.args(args);
        cmd.stdout(std::process::Stdio::piped());
        let mut child = cmd.spawn().expect("failed to spawn sfm-explorer");
        let stdout = child.stdout.take().expect("stdout was piped");
        // Owned by a guard before anything below can panic, so a viewer that
        // never becomes ready is still killed.
        let guard = Guard {
            started,
            launch: Cell::new(None),
            child,
            _temp_dir: temp_dir,
            _layout_file: layout_file,
            _lock: lock,
        };
        // Read the endpoint line off a thread: a viewer that died before
        // printing it must fail this test rather than block it forever.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::io::BufRead as _;
            let mut line = String::new();
            let _ = std::io::BufReader::new(stdout).read_line(&mut line);
            let _ = tx.send(line);
        });
        let deadline = started + LAUNCH_TIMEOUT;
        let line = rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("the viewer never printed its MCP endpoint");
        let address = line
            .trim()
            .rsplit_once("http://")
            .and_then(|(_, rest)| rest.strip_suffix("/mcp"))
            .unwrap_or_else(|| panic!("no endpoint in {line:?}"))
            .to_string();
        let viewer = McpViewer { guard, address };

        viewer.rpc(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"ui-test","version":"0"}}}"#,
        );
        // Not counted as calls: this is the launch. A request the viewer
        // answers with its apply timeout (no frame drawn yet) is asked again.
        // Its GUI thread drains the requests that timed out on its first
        // frame, so asking again costs nothing but the budget.
        let body = tool_body("get_widgets", json!({}));
        let mut polls = 0;
        loop {
            let asked = Instant::now();
            let reply = try_rpc(&viewer.address, &body);
            polls += 1;
            report_if_slow(
                "get_widgets",
                true,
                reply.as_ref().is_ok_and(|reply| reply["error"].is_null()),
                asked.elapsed(),
            );
            let last = match reply {
                Ok(response) => {
                    let listing = &response["result"]["structuredContent"];
                    if menu_bar_button(listing, "File").is_some() {
                        break;
                    }
                    response.to_string()
                }
                Err(error) => error,
            };
            assert!(
                Instant::now() < deadline,
                "the viewer never listed its menu bar in the {} s after its spawn \
                 ({polls} polls); the last reply was {last}",
                viewer.guard.started.elapsed().as_secs()
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        viewer
            .guard
            .launch
            .set(Some(viewer.guard.started.elapsed()));
        viewer
    }

    /// POST one JSON-RPC body and return the `result` object, panicking on a
    /// protocol error.
    fn rpc(&self, body: &str) -> Value {
        let parsed = try_rpc(&self.address, body).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(parsed["error"], Value::Null, "{parsed}");
        parsed["result"].clone()
    }

    /// Call one tool and return its result, refusal or not. Counted and timed
    /// for the `UIPROBE` line, a call that fails included, and reported on a
    /// `UIPROBE SLOW` line when it takes [`SLOW_CALL`] or more.
    ///
    /// Sent once, whatever the tool: the viewer waits its own apply timeout
    /// for a slow frame, and the GUI thread still applies a call whose caller
    /// has stopped waiting, so a second `click` would press twice.
    fn call(&self, name: &str, arguments: Value) -> Value {
        let started = Instant::now();
        let parsed = try_rpc(&self.address, &tool_body(name, arguments));
        let elapsed = started.elapsed();
        CALLS.fetch_add(1, Ordering::Relaxed);
        CALL_NANOS.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        report_if_slow(
            name,
            false,
            parsed
                .as_ref()
                .is_ok_and(|parsed| parsed["error"].is_null()),
            elapsed,
        );
        let parsed = parsed.unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(parsed["error"], Value::Null, "{parsed}");
        parsed["result"].clone()
    }

    /// Call one tool that must succeed, and return its `structuredContent`.
    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments.clone());
        assert_ne!(
            result["isError"],
            Value::Bool(true),
            "{name} {arguments}: {result}"
        );
        result["structuredContent"].clone()
    }

    fn get_widgets(&self, arguments: Value) -> Value {
        self.ok("get_widgets", arguments)
    }

    fn click(&self, arguments: Value) -> Value {
        self.ok("click", arguments)
    }

    /// Poll `get_widgets` with `arguments` until `found` returns something,
    /// and return that; panic with the last listing after [`CONTENT_TIMEOUT`].
    ///
    /// A refused call (a panel not laid out yet) counts as "not yet", so a
    /// test can wait for a panel as well as for something in it.
    fn wait_for<T>(
        &self,
        arguments: Value,
        what: &str,
        mut found: impl FnMut(&Value) -> Option<T>,
    ) -> T {
        let deadline = Instant::now() + CONTENT_TIMEOUT;
        loop {
            let result = self.call("get_widgets", arguments.clone());
            let last = if result["isError"] == Value::Bool(true) {
                result.to_string()
            } else {
                let listing = &result["structuredContent"];
                if let Some(value) = found(listing) {
                    return value;
                }
                listing.to_string()
            };
            assert!(
                Instant::now() < deadline,
                "{what}; the last get_widgets {arguments} replied {last}"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Click a menu bar button and return the menu it opened, from the
    /// click's reply.
    ///
    /// The reply is built after the frame in which a menu opened by the click
    /// appears, so the menu is asserted there rather than polled for.
    fn open_menu(&self, name: &str) -> Value {
        let bar = self.get_widgets(json!({}));
        let button = menu_bar_button(&bar, name)
            .unwrap_or_else(|| panic!("no {name} button in the menu bar: {bar}"));
        let reply = self.click(json!({ "widget": button["widget"] }));
        menu_owned_by(&reply, name)
            .cloned()
            .unwrap_or_else(|| panic!("clicking {name} opened no {name} menu: {reply}"))
    }

    /// Expand the 3D viewport's HUD, which starts collapsed to its gear, by
    /// clicking the gear once it is drawn.
    fn open_hud(&self) {
        let gear = self.wait_for(
            json!({ "panel_name": "viewer_3d" }),
            "the HUD's gear never appeared",
            |listing| find_widget(listing, "button", "\u{2699} Display controls").cloned(),
        );
        self.click(json!({ "widget": gear["widget"] }));
    }

    /// Call `screenshot` and return its content blocks.
    fn screenshot_blocks(&self, arguments: Value) -> Vec<Value> {
        let result = self.call("screenshot", arguments.clone());
        assert_ne!(
            result["isError"],
            Value::Bool(true),
            "{arguments}: {result}"
        );
        result["content"]
            .as_array()
            .expect("a content array")
            .clone()
    }

    /// Call `screenshot` and decode the PNG it handed back.
    fn screenshot(&self, arguments: Value) -> image::RgbaImage {
        decode_png(&self.screenshot_blocks(arguments))
    }

    /// The window's drawable area in physical pixels, as the viewer reports it.
    fn inner_size(&self) -> [u32; 2] {
        let layout = self.ok("get_window_layout", json!({}));
        let size = &layout["window"]["inner_size"];
        [
            size[0].as_u64().expect("a width") as u32,
            size[1].as_u64().expect("a height") as u32,
        ]
    }
}

/// A `tools/call` request body.
fn tool_body(name: &str, arguments: Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments },
    })
    .to_string()
}

/// POST one JSON-RPC body to `address` and return the whole parsed response.
///
/// Hand-written HTTP/1.1 for the reason `mcp::tests` writes its own: a POST
/// with a JSON body is a dozen lines, and an HTTP client dev-dependency would
/// buy nothing this needs. A free function rather than a method so a request
/// can be sent from a thread that does not wait for its reply.
fn try_rpc(address: &str, body: &str) -> Result<Value, String> {
    use std::io::{Read as _, Write as _};
    let mut stream = std::net::TcpStream::connect(address)
        .map_err(|e| format!("the endpoint is not listening: {e}"))?;
    stream
        .set_read_timeout(Some(READ_TIMEOUT))
        .map_err(|e| format!("a read timeout is not settable: {e}"))?;
    let request = format!(
        "POST /mcp HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("the request is not writable: {e}"))?;
    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .map_err(|e| format!("the response is not readable: {e}"))?;
    let response = String::from_utf8_lossy(&response).into_owned();
    let json = response
        .lines()
        .map(|line| line.strip_prefix("data: ").unwrap_or(line).trim())
        .find(|line| line.starts_with('{'))
        .ok_or_else(|| format!("no JSON in {response:?}"))?;
    serde_json::from_str(json).map_err(|e| format!("{e} in {json:?}"))
}

/// Decode the PNG in a screenshot's content blocks.
fn decode_png(blocks: &[Value]) -> image::RgbaImage {
    use base64::Engine as _;
    let encoded = blocks
        .iter()
        .find_map(|block| block["data"].as_str())
        .unwrap_or_else(|| panic!("no image block in {blocks:?}"));
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .expect("the image block is base64");
    image::load_from_memory(&bytes)
        .expect("the image block is a decodable PNG")
        .to_rgba8()
}

// --- Reading a listing ---
//
// Small lookups over the JSON `get_widgets`, `click` and `screenshot` return.
// A block is anything with a `widgets` array: a listing, a dialog or a menu.

/// The `widgets` array of a listing, a dialog or a menu.
fn entries(block: &Value) -> &[Value] {
    block["widgets"].as_array().map_or(&[], Vec::as_slice)
}

/// The first widget of `role` named exactly `name`.
///
/// The role is part of the question because names repeat across roles: the
/// HUD has a `Points` check box, a `Points` slider and a `Points` label, and
/// Track View has an `Edit` check box beside the menu bar's `Edit` button.
fn find_widget<'a>(block: &'a Value, role: &str, name: &str) -> Option<&'a Value> {
    entries(block)
        .iter()
        .find(|widget| widget["role"] == role && widget["name"] == name)
}

/// A menu bar button: a button whose `path` is its name alone.
fn menu_bar_button<'a>(listing: &'a Value, name: &str) -> Option<&'a Value> {
    find_widget(listing, "button", name).filter(|widget| widget["path"] == json!([name]))
}

/// The item of `menu` labelled `label`.
///
/// An item drawn with a keyboard shortcut carries it in its name after a space
/// (`Save Ctrl+S`, `Save ⌘S` on macOS), because AccessKit reads the button's
/// text and its shortcut text into one label. A shortcut has no space in it,
/// so the name is the label alone or the label, a space and one word — which
/// keeps `Save` from matching `Save As... Ctrl+Shift+S` or `Save As
/// Minimal...` without the test spelling a platform's shortcut.
fn menu_item<'a>(menu: &'a Value, label: &str) -> Option<&'a Value> {
    entries(menu).iter().find(|widget| {
        widget["name"].as_str().is_some_and(|name| {
            name == label
                || name
                    .strip_prefix(label)
                    .and_then(|rest| rest.strip_prefix(' '))
                    .is_some_and(|shortcut| !shortcut.is_empty() && !shortcut.contains(' '))
        })
    })
}

/// The open menu whose owner is named `owner`.
fn menu_owned_by<'a>(reply: &'a Value, owner: &str) -> Option<&'a Value> {
    reply["menus"]
        .as_array()?
        .iter()
        .find(|menu| menu["owner"]["name"] == owner)
}

/// The open dialog titled `title`.
fn dialog<'a>(reply: &'a Value, title: &str) -> Option<&'a Value> {
    reply["dialogs"]
        .as_array()?
        .iter()
        .find(|dialog| dialog["title"] == title)
}

/// Assert that `menu` holds exactly `items`, in that order, each enabled or
/// greyed as given.
///
/// Every item is listed whether it applies or not, which is what this checks
/// alongside the state: an action that vanishes when it does not apply reads
/// as unimplemented.
fn assert_menu(menu: &Value, items: &[(&str, bool)]) {
    let mut previous = None;
    for (label, enabled) in items {
        let item = menu_item(menu, label).unwrap_or_else(|| panic!("no {label:?} in {menu}"));
        assert_eq!(
            item["enabled"],
            *enabled,
            "{label:?} should be {}: {item}",
            if *enabled { "enabled" } else { "greyed" }
        );
        let index = entries(menu)
            .iter()
            .position(|widget| widget == item)
            .expect("the item is in the menu it was found in");
        assert!(
            previous.is_none_or(|previous| previous < index),
            "{label:?} is out of order in {menu}"
        );
        previous = Some(index);
    }
    assert_eq!(
        entries(menu).len(),
        items.len(),
        "the menu holds items this test does not name: {menu}"
    );
}

/// Every entry of the open context menu `menu`, in order, as one menu block:
/// the entries `menu` lists, then those that scrolling the menu to its end
/// brings into the window.
///
/// A context menu taller than the window scrolls, and a listing holds the
/// entries in the window, so on a display too short for the menu (CI's macOS
/// runner, for the reconstruction row's) the last entries are listed only
/// after a scroll. `target` is the `get_widgets` target `menu` was listed for.
/// The wheel is turned 3 lines, 120 points, at a time, less than the height of
/// any window the viewer opens, so no entry is passed over, until a listing
/// holds nothing new. A menu that fits takes one scroll, which moves nothing.
/// The menu's scroll bar is not an entry, and is left out.
fn whole_context_menu(viewer: &McpViewer, target: &Value, menu: &Value) -> Value {
    let is_entry = |widget: &&Value| widget["role"] != "scroll_bar";
    let mut listed: Vec<Value> = entries(menu).iter().filter(is_entry).cloned().collect();
    let mut shown: Vec<Value> = listed.clone();
    for _ in 0..20 {
        // The pointer goes over an entry near the middle of what is shown,
        // and not one that opens a submenu, which a hover would open.
        let over = shown
            .iter()
            .skip(shown.len() / 2)
            .chain(shown.iter())
            .find(|widget| widget["submenu"] != true)
            .unwrap_or_else(|| panic!("no plain entry to scroll over in {shown:?}"));
        viewer.ok(
            "scroll",
            json!({ "widget": over["widget"], "delta_lines": [0, -3] }),
        );
        let listing = viewer.get_widgets(target.clone());
        let now = listing["menus"]
            .as_array()
            .and_then(|menus| menus.iter().find(|menu| menu["kind"] == "context_menu"))
            .unwrap_or_else(|| panic!("the scroll closed the context menu: {listing}"));
        shown = entries(now).iter().filter(is_entry).cloned().collect();
        let new: Vec<Value> = shown
            .iter()
            .filter(|widget| listed.iter().all(|old| old["widget"] != widget["widget"]))
            .cloned()
            .collect();
        if new.is_empty() {
            let mut whole = menu.clone();
            whole["widgets"] = Value::Array(listed);
            return whole;
        }
        listed.extend(new);
    }
    panic!("the context menu was still showing new entries after 20 scrolls: {listed:?}");
}

/// Whether `[x, y]` lies inside the rectangle `[left, top, width, height]`.
fn contains(rect: &Value, point: &Value) -> bool {
    let n = |value: &Value| value.as_i64().expect("a whole number of pixels");
    let [left, top, width, height] = [0, 1, 2, 3].map(|i| n(&rect[i]));
    let [x, y] = [0, 1].map(|i| n(&point[i]));
    x >= left && x < left + width && y >= top && y < top + height
}

// --- Window and menu bar ---

/// The window opens at no less than its 800×600 logical minimum.
///
/// The minimum is `with_min_inner_size`, which the platform enforces on a
/// person's drag. A programmatic resize does not respect it on Windows (a
/// `set_window_layout` to 400×300 gets 400×300), so this cannot ask the viewer
/// to shrink and read back a clamp; it checks the size the window opens at, in
/// logical points so a scaled display does not change the answer.
#[test]
fn window_min_size() {
    let viewer = McpViewer::launch();
    let layout = viewer.ok("get_window_layout", json!({}));
    let logical = &layout["window"]["derived"]["inner_size_logical"];
    let width = logical[0].as_f64().expect("a width");
    let height = logical[1].as_f64().expect("a height");
    assert!(width >= 800.0, "width {width} < 800: {layout}");
    assert!(height >= 600.0, "height {height} < 600: {layout}");
}

/// The menu bar's top-level menus, and the one that is deliberately absent.
///
/// The display controls that made a View menu worth having moved into the
/// viewport HUD — see `specs/gui/viewport-hud.md` — so what is left is what is
/// app-global: what is loaded, what has been done to it, where to go, and which
/// panels are up.
#[test]
fn the_menu_bar_holds_file_edit_go_and_panels() {
    let viewer = McpViewer::launch();
    // One listing answers all five, the absence included: the listing that
    // finds no View button is the one that found the other four.
    let bar = viewer.get_widgets(json!({}));
    let tops: Vec<i64> = ["File", "Edit", "Go", "Panels"]
        .iter()
        .map(|name| {
            let button = menu_bar_button(&bar, name)
                .unwrap_or_else(|| panic!("no {name} button in the menu bar: {bar}"));
            button["rect_px"][1].as_i64().expect("a top edge")
        })
        .collect();
    assert!(
        tops.windows(2).all(|pair| pair[0] == pair[1]),
        "the four buttons are not in one row: tops {tops:?}"
    );
    assert!(
        find_widget(&bar, "button", "View").is_none(),
        "there is a View button: {bar}"
    );
}

/// The empty-state placeholder text is shown before any file is loaded.
#[test]
fn empty_state_placeholder_text() {
    let viewer = McpViewer::launch();
    viewer.wait_for(
        json!({ "panel_name": "viewer_3d" }),
        "the 3D viewer never showed 'No reconstruction loaded.'",
        |listing| find_widget(listing, "label", "No reconstruction loaded.").map(|_| ()),
    );
}

/// The File menu opens and lists every item, greyed where nothing is loaded.
///
/// With nothing loaded there is no node to save or close, so those items are
/// greyed, and they are still listed: an action that vanishes when it does not
/// apply reads as unimplemented. What each item does is covered headlessly.
#[test]
fn file_menu_items() {
    let viewer = McpViewer::launch();
    let menu = viewer.open_menu("File");
    assert_menu(
        &menu,
        &[
            ("Open...", true),
            ("Save", false),
            ("Save As...", false),
            ("Save As Minimal...", false),
            ("Save Patch...", false),
            ("Close All", false),
            ("Load Demo Data...", true),
            ("Quit", true),
        ],
    );
}

/// Track View's own toolbar lists *Load Patch...* and *Save Patch...* in both
/// modes: on the viewed point, and on the track after it is put on the bench.
/// Its header lists the *Colour Correction* check box in both, greyed and
/// clear, since the file holds the identity colour model and no image is
/// calibrated. On the bench track, a click on *Normal With Settings...* opens
/// its dialog, with `Run` available.
#[test]
fn track_view_lists_the_patch_file_actions_in_both_modes() {
    let viewer = seoul_bull_in_the_3d_viewer();
    let scene = viewer.ok("get_scene", json!({}));
    let label = scene["scene"][0]["label"]
        .as_str()
        .expect("a reconstruction label")
        .to_string();
    viewer.ok("select_point", json!({ "point": 275 }));
    viewer.ok("show_panel", json!({ "panel_name": "track_view" }));
    let panel = json!({ "panel_name": "track_view" });
    let actions = |listing: &Value| {
        let save = find_widget(listing, "button", "Save Patch...")?;
        let load = find_widget(listing, "button", "Load Patch...")?;
        let colour = find_widget(listing, "check_box", "Colour Correction")?;
        (save["enabled"] == true
            && load["enabled"] == true
            && colour["enabled"] == false
            && colour["toggled"] == false)
            .then_some(())
    };
    viewer.wait_for(
        panel.clone(),
        "Track View never listed its patch file actions on the viewed point",
        actions,
    );

    viewer.ok(
        "create_bench_track",
        json!({ "reconstruction_label": label, "point": 275 }),
    );
    let settings = viewer.wait_for(
        panel,
        "Track View never listed its actions on the bench track",
        |listing| {
            let edit = find_widget(listing, "check_box", "Edit")?;
            (edit["toggled"] == true).then_some(())?;
            actions(listing)?;
            find_widget(listing, "button", "Normal With Settings...")
                .filter(|button| button["enabled"] == true)
                .cloned()
        },
    );
    viewer.click(json!({ "widget": settings["widget"] }));
    viewer.wait_for(
        json!({}),
        "the dialog of the normal steps' settings never opened",
        |listing| {
            let dialog = dialog(listing, "Normal With Settings")?;
            let run = find_widget(dialog, "button", "Run")?;
            (run["enabled"] == true).then_some(())
        },
    );
}

/// The Edit menu opens, and its items are listed even when every one of them
/// is greyed.
///
/// With nothing loaded there is no node to undo in and nothing selected to
/// delete or move, so every item is disabled — which is the state this asserts
/// they are nonetheless *present* in. What they do, and when they are enabled,
/// is covered headlessly in `state/edits/tests.rs`.
#[test]
fn edit_menu_items() {
    let viewer = McpViewer::launch();
    let menu = viewer.open_menu("Edit");
    assert_menu(
        &menu,
        &[
            ("Undo", false),
            ("Redo", false),
            ("Delete Point", false),
            ("Delete Image", false),
            ("Move Camera", false),
            ("Cancel Camera Move", false),
            ("Switch Camera Model…", false),
        ],
    );
}

/// The File menu's three save items all apply to demo data.
///
/// The demo node is opened from the `demo.sfmr` its load wrote in a temporary
/// workspace, so it has a path as any opened file has: Save writes over that
/// file, Save As writes where the user chooses, and Save As Minimal writes a
/// copy. The demo node is selected when it is loaded, which is what the three
/// act on. What each item does is covered headlessly in `state/save/tests.rs`.
#[test]
fn file_menu_save_items_apply_to_the_demo_node() {
    let viewer = McpViewer::launch_demo();
    let menu = viewer.open_menu("File");
    for (label, enabled) in [
        ("Save", true),
        ("Save As...", true),
        ("Save As Minimal...", true),
    ] {
        let item = menu_item(&menu, label).unwrap_or_else(|| panic!("no {label:?} in {menu}"));
        assert_eq!(item["enabled"], enabled, "{label:?}: {item}");
    }
}

/// File > Quit exits the process.
///
/// Asserted on the child process rather than on the window: a menu item wired
/// to a command the event loop never reads leaves the window up, and only the
/// process exiting shows the item works.
#[test]
fn quit_menu_item_exits_the_process() {
    let mut viewer = McpViewer::launch();
    let menu = viewer.open_menu("File");
    let quit = menu_item(&menu, "Quit").unwrap_or_else(|| panic!("no Quit in {menu}"));
    // The viewer exits in the frame that delivers the click, so the reply may
    // never be written: the click is sent from a thread nobody waits on.
    let address = viewer.address.clone();
    let body = tool_body("click", json!({ "widget": quit["widget"] }));
    std::thread::spawn(move || try_rpc(&address, &body));

    assert!(
        viewer.guard.wait_for_exit(EXIT_TIMEOUT),
        "File > Quit did not exit the process within {EXIT_TIMEOUT:?}"
    );
}

// --- Panels ---

/// With a reconstruction loaded, one click on the viewport HUD's gear shows
/// its layer toggles, all checked. Also the end-to-end check that the HUD
/// reaches a real window; everything else about it is exercised headlessly in
/// `viewer_3d/hud/tests.rs`.
#[test]
fn hud_layer_toggles_are_present_and_checked_once_a_scene_is_loaded() {
    let viewer = McpViewer::launch_demo();
    viewer.open_hud();
    let layers = ["Points", "Camera Images", "Grid"];
    let hud = viewer.wait_for(
        json!({ "panel_name": "viewer_3d" }),
        "a HUD layer check box never appeared",
        |listing| {
            layers
                .iter()
                .all(|name| find_widget(listing, "check_box", name).is_some())
                .then(|| listing.clone())
        },
    );
    for name in layers {
        let layer = find_widget(&hud, "check_box", name).expect("found above");
        assert_eq!(
            layer["toggled"], true,
            "'{name}' should be checked by default: {layer}"
        );
    }
}

/// Clicking a HUD check box switches its option, *Grid* and the two for edges.
#[test]
fn toggle_hud_layer_checkbox() {
    let viewer = McpViewer::launch_demo();
    viewer.open_hud();
    let panel = json!({ "panel_name": "viewer_3d" });
    for (name, field, at_launch) in [
        ("Grid", "show_grid", true),
        ("Show all edges", "show_all_edges", false),
        (
            "Edge vertex annotations",
            "show_edge_vertex_annotations",
            true,
        ),
    ] {
        let check = viewer.wait_for(
            panel.clone(),
            &format!("the {name} check box never appeared"),
            |listing| find_widget(listing, "check_box", name).cloned(),
        );
        assert_eq!(check["toggled"], at_launch, "{name} at launch: {check}");

        let reply = viewer.click(json!({ "widget": check["widget"] }));
        assert_eq!(reply["hit"]["name"], name, "{reply}");

        let unswitched = format!("{name} is as it was after the click");
        viewer.wait_for(panel.clone(), &unswitched, |listing| {
            find_widget(listing, "check_box", name)
                .filter(|check| check["toggled"] == !at_launch)
                .map(|_| ())
        });
        let display = viewer.ok("get_viewer_3d_display", json!({}));
        assert_eq!(display["viewer_3d_display"][field], !at_launch, "{display}");
    }
}

/// The Scene panel reaches a real window: once the demo node is loaded
/// through File > Load Demo Data…, its reconstruction row and the Camera Images
/// group beneath it are listed. Everything else about the tree is exercised
/// headlessly in `scene_graph/tests.rs`.
///
/// **This is the one test that loads demo data through the File menu and its
/// dialog**, and it keeps that route rather than `--demo` on purpose: what it
/// asserts — that the node the load made, and its rows, appear in the Scene
/// panel — is what that menu route is for, so driving it here is what keeps
/// the route covered. Every other test asks for the node on the command line.
/// (`file_menu_items` asserts the item is *in* the menu, not that it works.)
#[test]
fn the_scene_panel_lists_the_loaded_reconstruction() {
    let viewer = McpViewer::launch();
    let menu = viewer.open_menu("File");
    let item = menu_item(&menu, "Load Demo Data...")
        .unwrap_or_else(|| panic!("no Load Demo Data... in {menu}"));
    let reply = viewer.click(json!({ "widget": item["widget"] }));
    let load_dialog =
        dialog(&reply, "Load Demo Data").unwrap_or_else(|| panic!("no demo dialog in {reply}"));
    let load = find_widget(load_dialog, "button", "Load")
        .unwrap_or_else(|| panic!("the demo dialog has no Load button: {load_dialog}"));
    let reply = viewer.click(json!({ "widget": load["widget"] }));
    assert!(
        dialog(&reply, "Load Demo Data").is_none(),
        "the demo dialog is still open after Load: {reply}"
    );

    // The demo scene is opened from its `demo.sfmr`, so it is labeled "demo",
    // and it has five cameras, so both strings are fixed by the fixture. The third is the row's
    // solo toggle: its own behaviour is headless (`scene_graph` tests), and what
    // only a real window can show is that a *third* glyph button squeezed onto
    // the row is still laid out. The node may take more frames to arrive than
    // the click's reply waited for, so this polls.
    viewer.wait_for(
        json!({ "panel_name": "scene" }),
        "the Scene panel never listed the loaded reconstruction",
        |listing| {
            (find_widget(listing, "label", "demo").is_some()
                && find_widget(listing, "label", "Camera Images (5)").is_some()
                && find_widget(listing, "button", "S Solo").is_some())
            .then_some(())
        },
    );
}

/// A right click on the Scene panel's reconstruction row opens its context
/// menu, owned by that row, with every entry in it.
///
/// The MCP twin of `a_real_right_click_opens_the_reconstruction_rows_context_menu`,
/// on all three platforms. That test proves a real right button reaches egui on
/// Windows; this one asserts on everything the menu holds: which row owns it,
/// every entry in order, which entries open a submenu, and which are greyed.
/// The menu is taller than the window on a short display, where it scrolls,
/// so the entries are read through `whole_context_menu`.
/// With one reconstruction loaded there is nothing to
/// align to, so `Align to` is a greyed entry rather than a submenu; the demo is
/// drawn in its own frame, so there is no transform to reset or bake. The demo
/// scene is an `embedded_patches` file with patch frames and photographs in a
/// workspace that names the `sfmtool` feature tool, so the whole-reconstruction
/// edits apply, *Convert to Embedded Patches* does not, *Switch SIFT Extraction
/// to sfmtool* is not there, and the demo holds no patch surfaces, so *Convert to
/// Patch Surfaces* applies and *Drop Patch Surfaces* does not, and it holds the
/// identity colour model, so *Calibrate Colour Model...* applies and *Calibrate
/// Images Not Calibrated...*, *Drop Colour Model* and *Clear Inconsistent
/// Colour*, which compares views through a calibrated model, do not. When each
/// entry is enabled is covered headlessly in `scene_graph/tests.rs`; this test
/// pins a few of them to show the listing reports egui's own state.
#[test]
fn the_reconstruction_rows_context_menu_lists_every_entry() {
    let viewer = McpViewer::launch_demo();
    let panel = json!({ "panel_name": "scene" });
    let label = viewer.wait_for(panel.clone(), "the demo row never appeared", |listing| {
        find_widget(listing, "label", "demo").cloned()
    });
    let rect = &label["rect_px"];
    let n = |i: usize| rect[i].as_i64().expect("a whole number of pixels");
    let at = json!([n(0) + n(2) / 2, n(1) + n(3) / 2]);

    let reply = viewer.click(json!({
        "panel_name": "scene", "at_px": at, "mouse_button": "right",
    }));
    // The row's click target is an unnamed rectangle under its label.
    assert_eq!(reply["hit"]["panel_name"], "scene", "{reply}");
    assert_eq!(reply["hit"]["name"], Value::Null, "{reply}");

    let menus = reply["menus"].as_array().expect("a menus array");
    assert_eq!(menus.len(), 1, "{reply}");
    let menu = &menus[0];
    assert_eq!(menu["kind"], "context_menu", "{menu}");
    let owner = &menu["owner"];
    assert_eq!(owner["panel_name"], "scene", "{owner}");
    assert_eq!(owner["widget"], reply["hit"]["widget"], "{owner}");
    assert!(
        contains(rect, &owner["at_px"]),
        "the menu was opened at {} rather than on the demo label at {rect}",
        owner["at_px"]
    );

    let menu = &whole_context_menu(&viewer, &panel, menu);
    assert_menu(
        menu,
        &[
            ("Select", true),
            ("Zoom to Fit", true),
            ("Align to", false),
            ("Reset Transform", false),
            ("Bake Transform", false),
            ("Scale to Median Measurement...", true),
            ("Tint", true),
            ("Bundle Adjust...", true),
            ("Retriangulate All Points", true),
            ("Refit All Points", true),
            ("Refine All Normals", true),
            ("Fill Surface Gaps...", false),
            ("Expand All Track Views...", true),
            ("Prune Covered Observations...", true),
            ("Add Images...", true),
            ("Sort Images by Name", false),
            ("Convert to Embedded Patches", false),
            ("Convert to Patch Surfaces", true),
            ("Drop Patch Surfaces", false),
            ("Calibrate Colour Model...", true),
            ("Calibrate Images Not Calibrated...", false),
            ("Drop Colour Model", false),
            ("Clear Inconsistent Colour", false),
            ("Close", true),
        ],
    );
    let submenus: Vec<&str> = entries(menu)
        .iter()
        .filter(|item| item["submenu"] == true)
        .filter_map(|item| item["name"].as_str())
        .collect();
    // `Retriangulate All Points` opens its choice of fit, and `Refine All
    // Normals` its choice of step, once each applies.
    assert_eq!(
        submenus,
        ["Tint", "Retriangulate All Points", "Refine All Normals"],
        "{menu}"
    );
}

/// The default layout file, moved aside for the length of a test and put back
/// afterwards.
///
/// The file is a real one in the developer's home directory — the whole point
/// of the feature is that the viewer reads it at startup — so a test that
/// writes one has to give theirs back, whatever the test does.
struct DefaultLayoutFile {
    path: std::path::PathBuf,
    saved: Option<std::path::PathBuf>,
}

impl DefaultLayoutFile {
    /// Put `contents` at `~/.sfm-explorer-default-layout.json`, preserving
    /// whatever was there.
    ///
    /// **The caller must already hold [`UI_TEST_LOCK`]**, and must keep holding
    /// it until this value is dropped — that is
    /// [`McpViewer::launch_with_default_layout`], which is the only caller. The
    /// file is one file: two tests writing it at once would each launch a
    /// viewer on the other's layout, and a restore outside the lock races the
    /// next test's own `rename` of it.
    fn written(contents: &str) -> Self {
        let home = std::env::home_dir().expect("a home directory");
        let path = home.join(".sfm-explorer-default-layout.json");
        let saved = path.exists().then(|| {
            let saved = home.join(".sfm-explorer-default-layout.json.ui-test-backup");
            std::fs::rename(&path, &saved).expect("move the developer's layout aside");
            saved
        });
        std::fs::write(&path, contents).expect("write a default layout file");
        DefaultLayoutFile { path, saved }
    }
}

impl Drop for DefaultLayoutFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).ok();
        if let Some(saved) = &self.saved {
            std::fs::rename(saved, &self.path).ok();
        }
    }
}

/// A layout saved to the default file comes back at the next start.
///
/// End to end, and only a real window can show it: the file is read in
/// `resumed`, between the window's creation and its first appearance. The
/// layout names the Action Log alone, so the panel's own toolbar — which the
/// stock grid keeps behind the Image Browser and never draws — is the evidence
/// that the file was read, and the 3D viewer, which the stock grid always
/// shows, is closed.
#[test]
fn a_saved_default_layout_is_loaded_at_startup() {
    let viewer = McpViewer::launch_with_default_layout(
        r#"{
  "sfm_explorer_layout": 2,
  "layout": {
    "main": {
      "tabs": ["action_log"],
      "active": "action_log"
    },
    "windows": []
  }
}
"#,
        &[],
    );

    viewer.wait_for(
        json!({ "panel_name": "action_log" }),
        "the Action Log's toolbar never appeared, so the saved layout was not loaded",
        |listing| find_widget(listing, "button", "Latest").map(|_| ()),
    );
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["viewer_3d"]["open"], false,
        "the 3D viewer is still docked, so the saved layout was not loaded: {layout}"
    );
}

/// The Edit History panel reaches a real window: with a node loaded it lists
/// that node's one version, the file as it was opened.
///
/// The panel is put in front by a default layout file naming it alone, as the
/// startup-load test above puts the Action Log there: the stock grid keeps the
/// Edit History tab behind the Image Browser, and a layout file puts the panel
/// in front from the viewer's first frame. Everything the panel decides is
/// exercised headlessly in `edit_history_panel/tests.rs`.
#[test]
fn the_edit_history_panel_lists_the_loaded_version() {
    // With `--demo`, so the node is there before the first query.
    let viewer = McpViewer::launch_with_default_layout(
        r#"{
  "sfm_explorer_layout": 2,
  "layout": {
    "main": {
      "tabs": ["edit_history"],
      "active": "edit_history"
    },
    "windows": []
  }
}
"#,
        &["--demo"],
    );

    // The demo node is labeled "demo" and has been through no edit, so both
    // strings are fixed by the fixture.
    viewer.wait_for(
        json!({ "panel_name": "edit_history" }),
        "the Edit History panel never listed the loaded version",
        |listing| {
            (find_widget(listing, "label", "1 version").is_some()
                && find_widget(
                    listing,
                    "label",
                    "demo has not been edited; its one version is the file as it was opened.",
                )
                .is_some())
            .then_some(())
        },
    );
}

// --- The MCP screenshot, against a real frame ---
//
// Everything else the MCP surface does is under headless test in
// `mcp::tests`, which is where it belongs: the command vocabulary takes no
// GPU and no window. `screenshot` is the exception — it is a picture of a
// frame that has actually been rendered and presented — so it is here, and
// what these assert is the size and decodability of the PNG rather than its
// pixels, since what the frame *looks* like is not a stable thing to assert.

/// The default screenshot is the window itself, read back off the presented
/// surface — which is what `COPY_SRC` on the swapchain buys — and a panel's
/// screenshot can carry the listing of the frame it is a picture of.
#[test]
fn a_screenshot_is_the_whole_window() {
    // With the demo loaded, so the Scene panel has a row to find in the
    // listing below.
    let viewer = McpViewer::launch_demo();

    let [width, height] = viewer.inner_size();
    let window = viewer.screenshot(json!({}));
    assert_eq!(
        (window.width(), window.height()),
        (width, height),
        "the picture is not the window's drawable area"
    );

    // A panel is a crop of that same frame, so it is smaller in both axes.
    let scene = viewer.screenshot(json!({ "panel_name": "scene" }));
    assert!(
        scene.width() < window.width() && scene.height() < window.height(),
        "the Scene panel's crop ({} × {}) is not inside the window ({} × {})",
        scene.width(),
        scene.height(),
        window.width(),
        window.height()
    );

    // `max_dimension` bounds the longer side, after the crop.
    let bounded = viewer.screenshot(json!({ "max_dimension": 320 }));
    assert_eq!(bounded.width().max(bounded.height()), 320);

    // `widgets: true` adds the listing of the same frame after the picture,
    // in the picture's pixels: the demo row's label is inside it.
    let blocks = viewer.screenshot_blocks(json!({ "panel_name": "scene", "widgets": true }));
    let picture = decode_png(&blocks);
    let listing: Value = blocks
        .iter()
        .skip_while(|block| block["type"] != "image")
        .find_map(|block| block["text"].as_str())
        .map(|text| serde_json::from_str(text).expect("the listing is JSON"))
        .unwrap_or_else(|| panic!("no listing after the picture: {blocks:?}"));
    let label = find_widget(&listing, "label", "demo")
        .unwrap_or_else(|| panic!("no demo label in the listing: {listing}"));
    let rect: Vec<i64> = (0..4)
        .map(|i| {
            label["rect_px"][i]
                .as_i64()
                .expect("a whole number of pixels")
        })
        .collect();
    assert!(
        rect[0] >= 0
            && rect[1] >= 0
            && rect[0] + rect[2] <= i64::from(picture.width())
            && rect[1] + rect[3] <= i64::from(picture.height()),
        "the demo label at {rect:?} is not inside the {} × {} picture",
        picture.width(),
        picture.height()
    );
}

/// The two pictures of the 3D viewport: the crop of the presented frame, with
/// the HUD over it, and the render target it was drawn from.
///
/// They are the same view and very nearly the same size — the crop is the tab
/// *body*, which egui_dock insets by its own margin before the viewport
/// allocates what is left — so what this asserts is that the render is inside
/// the crop and close to it, not that the two are identical.
#[test]
fn the_viewport_can_be_photographed_with_and_without_its_hud() {
    // The render target only exists once the viewport has something to draw:
    // with nothing loaded the panel shows its empty state and never sizes one.
    let viewer = McpViewer::launch_demo();

    let with_hud = viewer.screenshot(json!({ "panel_name": "viewer_3d" }));
    let without_hud = viewer.screenshot(json!({ "panel_name": "viewer_3d", "hud": false }));
    assert!(
        without_hud.width() <= with_hud.width() && without_hud.height() <= with_hud.height(),
        "the render ({} × {}) is not inside its panel's body ({} × {})",
        without_hud.width(),
        without_hud.height(),
        with_hud.width(),
        with_hud.height()
    );
    assert!(
        with_hud.width() - without_hud.width() < 64
            && with_hud.height() - without_hud.height() < 64,
        "the two pictures of the viewport are further apart than a body margin"
    );
}

/// A panel that is not drawn is refused rather than photographed, and the
/// refusal names the call that fixes it.
#[test]
fn a_panel_that_is_not_drawn_is_refused_by_a_real_viewer() {
    let viewer = McpViewer::launch();

    // Behind Track View in the stock grid.
    let behind = viewer.call("screenshot", json!({ "panel_name": "camera_intrinsics" }));
    assert_eq!(behind["isError"], Value::Bool(true), "{behind}");
    let message = behind["content"][0]["text"].as_str().expect("a refusal");
    assert!(
        message.contains("Track View") && message.contains("show_panel"),
        "{message}"
    );

    // Closed.
    viewer.call("hide_panel", json!({ "panel_name": "action_log" }));
    let closed = viewer.call("screenshot", json!({ "panel_name": "action_log" }));
    assert_eq!(closed["isError"], Value::Bool(true), "{closed}");
    let message = closed["content"][0]["text"].as_str().expect("a refusal");
    assert!(
        message.contains("closed") && message.contains("show_panel"),
        "{message}"
    );
}

/// The editing surface against a real viewer: an edit over the wire, the
/// version it made, the undo that takes it back, and the Action Log the human
/// beside the window is reading.
///
/// Here rather than only in `mcp::tests` for the one thing the headless tests
/// cannot show: that an edit applied inside a real frame reaches the window the
/// human is looking at, attributed to the agent, and that the history and the
/// log both know about it afterwards. What each edit *does* to a reconstruction
/// is asserted headlessly, over the same `AppState` calls.
#[test]
fn a_point_can_be_deleted_over_the_wire_and_undone() {
    let viewer = McpViewer::launch_demo();
    // `launch_demo` waited for the node.
    let label = "demo";

    let made = viewer.ok(
        "delete_point",
        json!({ "reconstruction_label": label, "point": 3 }),
    );
    assert_eq!(made["label"], format!("Deleted point 3 in {label}"));
    let serial = made["serial"]
        .as_str()
        .expect("a version serial")
        .to_string();

    let history = viewer.ok(
        "get_reconstruction_history",
        json!({ "reconstruction_label": label }),
    );
    let versions = history["versions"].as_array().expect("a version list");
    assert_eq!(versions.len(), 2, "{history}");
    assert_eq!(history["cursor"], Value::String(serial.clone()));
    assert_eq!(history["dirty"], true);
    assert_eq!(history["can_undo"], true);
    // The node was opened from its file, so the disk holds its first version.
    assert_eq!(history["disk_serial"], versions[0]["serial"]);

    let undone = viewer.ok("undo", json!({ "reconstruction_label": label }));
    assert_eq!(undone["cursor"], versions[0]["serial"]);
    assert_eq!(undone["dirty"], false);

    // Both rows are the agent's, in the words the human's own Edit menu would
    // have written.
    let log = viewer.ok("get_action_log", json!({ "actors": ["mcp"] }));
    let texts: Vec<String> = log["entries"]
        .as_array()
        .expect("a list of entries")
        .iter()
        .map(|entry| {
            assert_eq!(entry["actor"], "mcp", "{entry}");
            entry["text"].as_str().unwrap_or_default().to_string()
        })
        .collect();
    assert!(
        texts
            .iter()
            .any(|text| text.starts_with(&format!("Deleted point 3 in {label}"))),
        "{texts:?}"
    );
    assert!(
        texts.iter().any(|text| text.starts_with("Undo: ")),
        "{texts:?}"
    );
}

/// Taking a camera in hand, in a real window: the Edit menu and the lock's
/// release.
///
/// The one part of the Move Camera family a headless frame cannot reach. Every
/// decision it makes -- the snap, the pending pose, the dead band, the commit --
/// is asserted in `camera_lock/tests.rs`; what this asks is whether the menu
/// entry and the release reach a live viewport at all. The banner is painted
/// rather than built of widgets, so it is not in a widget listing and is
/// covered headlessly instead.
///
/// The pose is deliberately not moved here: the MCP input tools have no drag,
/// and moving the camera is what the headless tests cover. What a real window
/// can be asked, and is asked below, is whether the menu takes the camera in
/// hand and gives it back.
#[test]
fn taking_a_camera_in_hand_reaches_a_real_window() {
    let viewer = McpViewer::launch_demo();

    // The 3D viewer alone in the dock, so nothing but the viewport is under
    // the menu the test drives.
    viewer.ok(
        "set_window_layout",
        json!({
            "layout": { "main": { "tabs": ["viewer_3d"], "active": "viewer_3d" }, "windows": [] },
        }),
    );
    viewer.ok("set_view", json!({ "look_through": { "camera_image": 0 } }));

    let log_texts = || -> Vec<String> {
        let log = viewer.ok(
            "get_action_log",
            json!({ "since_revision": 0, "limit": 200 }),
        );
        log["entries"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|e| e["text"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let wait_for_line = |prefix: &str| {
        let deadline = Instant::now() + CONTENT_TIMEOUT;
        loop {
            let texts = log_texts();
            if texts.iter().any(|text| text.starts_with(prefix)) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "no '{prefix}' line; the log holds {texts:?}"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    };
    let click_item = |menu: &Value, label: &str| {
        let item = menu_item(menu, label).unwrap_or_else(|| panic!("no {label:?} in {menu}"));
        assert_eq!(item["enabled"], true, "{label:?} is greyed: {item}");
        viewer.click(json!({ "widget": item["widget"] }));
    };

    click_item(&viewer.open_menu("Edit"), "Move Camera");
    wait_for_line("Moving the camera of demo_0.jpg");

    // With a lock held the same entry commits rather than takes, and the entry
    // beside it gives the camera back.
    let menu = viewer.open_menu("Edit");
    assert!(
        menu_item(&menu, "Commit Camera Move").is_some(),
        "the held lock did not change Move Camera to Commit Camera Move: {menu}"
    );
    click_item(&menu, "Cancel Camera Move");
    wait_for_line("Cancelled the camera move of demo_0.jpg");
}

/// A `drag` reaches the 3D viewport of a real window: an unmodified left drag
/// across it orbits the camera about its target, so the position `get_scene`
/// reports moves and the distance to the target does not.
#[test]
fn a_drag_across_the_viewport_orbits_the_camera() {
    let viewer = McpViewer::launch_demo();
    viewer.ok(
        "set_window_layout",
        json!({
            "layout": { "main": { "tabs": ["viewer_3d"], "active": "viewer_3d" }, "windows": [] },
        }),
    );
    // `launch_demo` waited for the node, so the framing that follows its load
    // has happened and does not move the camera under the drag.
    viewer.ok("set_view", json!({ "fit": null }));
    let view = || viewer.ok("get_scene", json!({}))["view"].clone();
    let before = view();
    let size = &before["derived"]["viewport_px"];
    let [width, height] = [
        size[0].as_f64().expect("a viewport width"),
        size[1].as_f64().expect("a viewport height"),
    ];
    let [x, y] = [(width / 2.0).round(), (height / 2.0).round()];
    let path: Vec<[f64; 2]> = (0..5)
        .map(|i| [x - 80.0 + 40.0 * f64::from(i), y])
        .collect();

    let reply = viewer.ok(
        "drag",
        json!({ "panel_name": "viewer_3d", "path_px": path }),
    );
    assert_eq!(reply["at_px"], json!([x as i64 + 80, y as i64]), "{reply}");

    let after = view();
    let position = |view: &Value| -> Vec<f64> {
        view["position"]
            .as_array()
            .expect("a position")
            .iter()
            .map(|n| n.as_f64().expect("a number"))
            .collect()
    };
    let moved: f64 = position(&before)
        .iter()
        .zip(position(&after))
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let distance = before["target_distance"].as_f64().expect("a distance");
    assert!(
        moved > distance * 1e-3,
        "the camera did not move: {before} then {after}"
    );
    let after_distance = after["target_distance"].as_f64().expect("a distance");
    assert!(
        (after_distance - distance).abs() <= distance * 1e-6,
        "an orbit keeps the target distance: {distance} then {after_distance}"
    );
}

/// The eraser brush in a real window: the tool strip's button turns it on, a
/// `drag` across the middle of the seoul bull ground truth deletes the points
/// it passes over as one version, and the count in the Action Log entry is the
/// count the reconstruction lost.
#[test]
fn a_brush_stroke_deletes_the_points_it_passes_over() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr"
    );
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", path]);
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    let label = loop {
        let scene = viewer.call("get_scene", json!({}));
        if let Some(label) = scene["structuredContent"]["scene"][0]["label"].as_str() {
            break label.to_string();
        }
        assert!(
            Instant::now() < deadline,
            "the reconstruction never appeared: {scene}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    viewer.ok(
        "set_window_layout",
        json!({
            "layout": { "main": { "tabs": ["viewer_3d"], "active": "viewer_3d" }, "windows": [] },
        }),
    );
    // Through the first photograph the bull fills the middle of the viewport,
    // where the stroke below runs.
    viewer.ok("set_view", json!({ "look_through": { "camera_image": 0 } }));

    let brush = viewer.wait_for(
        json!({ "panel_name": "viewer_3d" }),
        "the tool strip's Eraser brush button never appeared",
        |listing| find_widget(listing, "radio_button", "Eraser brush").cloned(),
    );
    viewer.click(json!({ "widget": brush["widget"] }));
    let display = viewer.ok("get_viewer_3d_display", json!({}));
    assert_eq!(
        display["viewer_3d_display"]["tool"], "eraser_brush",
        "{display}"
    );

    let points = || -> i64 {
        let scene = viewer.ok("get_scene", json!({}));
        scene["scene"][0]["counts"]["points"]
            .as_i64()
            .unwrap_or_else(|| panic!("no point count: {scene}"))
    };
    let before = points();
    let view = viewer.ok("get_scene", json!({}))["view"].clone();
    let size = &view["derived"]["viewport_px"];
    let [width, height] = [
        size[0].as_f64().expect("a viewport width"),
        size[1].as_f64().expect("a viewport height"),
    ];
    let [x, y] = [(width / 2.0).round(), (height / 2.0).round()];
    let stroke: Vec<[f64; 2]> = (0..6)
        .map(|i| [x - 100.0 + 40.0 * f64::from(i), y])
        .collect();
    viewer.ok(
        "drag",
        json!({ "panel_name": "viewer_3d", "path_px": stroke }),
    );

    // The release waits for its last region read, a frame or two after the
    // drag's reply.
    let prefix = "Deleted ";
    let suffix = format!(" points in {label}");
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    let deleted = loop {
        let log = viewer.ok(
            "get_action_log",
            json!({ "since_revision": 0, "limit": 200 }),
        );
        let texts: Vec<String> = log["entries"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|e| e["text"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let found = texts.iter().find_map(|text| {
            let rest = text.strip_prefix(prefix)?;
            let (count, _) = rest.split_once(suffix.as_str())?;
            count.parse::<i64>().ok()
        });
        if let Some(count) = found {
            break count;
        }
        assert!(
            Instant::now() < deadline,
            "no '{prefix}N{suffix}' line; the log holds {texts:?}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert!(deleted > 1, "the stroke deleted {deleted} points");
    assert_eq!(
        before - points(),
        deleted,
        "the entry's count is not the points lost"
    );
}

/// A viewer on the seoul bull ground truth, with the 3D viewer the only panel
/// in the window.
fn seoul_bull_in_the_3d_viewer() -> McpViewer {
    in_the_3d_viewer(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr"
    ))
}

/// A viewer on the reconstruction at `path`, whose points it draws as surfels,
/// with the 3D viewer the only panel in the window.
fn in_the_3d_viewer(path: &str) -> McpViewer {
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", path]);
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    let scene = loop {
        let scene = viewer.call("get_scene", json!({}));
        if scene["structuredContent"]["scene"][0]["label"].is_string() {
            break scene["structuredContent"].clone();
        }
        assert!(
            Instant::now() < deadline,
            "the reconstruction never appeared: {scene}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(
        scene["scene"][0]["display"]["point_style"], "patches",
        "the file should open drawing its points as surfels: {scene}"
    );
    viewer.ok(
        "set_window_layout",
        json!({
            "layout": { "main": { "tabs": ["viewer_3d"], "active": "viewer_3d" }, "windows": [] },
        }),
    );
    viewer
}

/// The directory of the seoul bull dataset.
fn seoul_bull_dataset() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seoul_bull_sculpture")
}

/// The data of the reconstruction `file_name` of the seoul bull dataset, for a
/// test to change and write with [`saved_copy`].
fn seoul_bull_data(file_name: &str) -> SfmrData {
    read_sfmr(&seoul_bull_dataset().join(file_name)).expect("the ground truth reads")
}

/// Write `data` as `file_name` in a temporary directory, which is removed when
/// the guard is dropped, recording the seoul bull dataset's directory as its
/// workspace so the viewer finds the photographs. Returns the guard and the
/// file's path.
fn saved_copy(mut data: SfmrData, file_name: &str) -> (tempfile::TempDir, String) {
    data.metadata.workspace.absolute_path = seoul_bull_dataset()
        .canonicalize()
        .expect("the dataset is on disk")
        .display()
        .to_string();
    data.metadata.workspace.relative_path = String::new();
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join(file_name);
    write_sfmr(&path, &mut data).expect("the copy writes");
    let path = path.display().to_string();
    (dir, path)
}

/// Look at `point` through a photograph that sees it, so its surfel faces the
/// camera, from twice that distance, with the point in the middle of the
/// viewport. Returns `get_point`'s reply, the distance to the point, and the
/// middle of the viewport in the 3D viewer's pixels.
fn centre_on_point(viewer: &McpViewer, point: u64) -> (Value, f64, [f64; 2]) {
    let read = viewer.ok("get_point", json!({ "point": point }));
    let seen_in = read["track"][0]["camera_image_index"].clone();
    viewer.ok(
        "set_view",
        json!({ "look_through": { "camera_image": seen_in } }),
    );
    let on_point = viewer.ok("set_view", json!({ "point": point }))["view"].clone();
    let depth = on_point["target_distance"].as_f64().expect("a distance");
    let view = viewer.ok(
        "set_view",
        json!({
            "position": on_point["position"],
            "quaternion_wxyz": on_point["quaternion_wxyz"],
            "target_distance": 2.0 * depth,
        }),
    )["view"]
        .clone();

    // The viewport widget, which is the panel body less its margin.
    let size = view["derived"]["viewport_px"].clone();
    let listing = viewer.get_widgets(json!({ "panel_name": "viewer_3d" }));
    let viewport = entries(&listing)
        .iter()
        .find(|widget| {
            widget["sense"] == "click_and_drag"
                && widget["rect_px"][2] == size[0]
                && widget["rect_px"][3] == size[1]
        })
        .unwrap_or_else(|| panic!("no viewport widget of size {size} in {listing}"))
        .clone();
    let rect = &viewport["rect_px"];
    let n = |value: &Value| value.as_f64().expect("a number of pixels");
    let middle = [
        (n(&rect[0]) + n(&rect[2]) / 2.0).floor(),
        (n(&rect[1]) + n(&rect[3]) / 2.0).floor(),
    ];
    (read, depth, middle)
}

/// Alt+click on a point drawn as its patch surfel moves the orbit target onto
/// the surfel and selects nothing. The depth Alt+click unprojects comes from
/// the GPU's linear depth target, which only a real window draws: a surfel that
/// wrote no depth there left the target where it was.
///
/// The view is put through point 275 of the seoul bull ground truth, which
/// opens in the Patches style, with the point in the middle of the viewport at
/// depth `d` and the orbit target twice as far. An Alt+click in the middle
/// brings the target distance down to `d` and leaves no point selected, and a
/// click without Alt there then selects the point, which shows that its surfel
/// was what the Alt+click landed on.
#[test]
fn an_alt_click_on_a_surfel_moves_the_orbit_target_onto_it() {
    let viewer = seoul_bull_in_the_3d_viewer();
    const POINT: u64 = 275;
    let (point, depth, middle) = centre_on_point(&viewer, POINT);
    let n = |value: &Value| value.as_f64().expect("a number of pixels");
    viewer.click(json!({
        "panel_name": "viewer_3d",
        "at_px": middle,
        "modifiers": ["alt"],
    }));

    // The target eases there over about 200 ms. The surfel is the point's
    // patch, centred on the point and crossing the middle of the view there,
    // so the depth found is the point's to well within its half extent.
    let half_extent = n(&point["patch_frame"]["half_extent"][0]);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let view = viewer.ok("get_scene", json!({}))["view"].clone();
        let distance = n(&view["target_distance"]);
        if (distance - depth).abs() < half_extent / 4.0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the orbit target stayed at distance {distance}, not the surfel's {depth}: {view}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let scene = viewer.ok("get_scene", json!({}));
    assert!(
        scene["selection"]["point"].is_null(),
        "the Alt+click selected a point: {scene}"
    );

    viewer.click(json!({ "panel_name": "viewer_3d", "at_px": middle }));
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["point"]["index"], POINT,
        "the Alt+click did not land on the point's surfel: {scene}"
    );
}

/// A right-click in the 3D view opens the point menu on the point under the
/// click, read from the pick at the click's own pixel, not on the point the
/// pointer was last over.
///
/// The pointer is left over point 100 in the middle of the viewport, which a
/// left click there confirms by selecting it, and then taken out of the
/// window, so the viewport stops reading the pick under it and the last read
/// still names point 100. The view is put through point 275 in the same place,
/// and a right `click` moves the pointer back to the middle and presses a
/// frame later, which is too soon for the hover read to have caught up. The
/// menu must open on point 275 and select nothing (G3), so point 100 stays
/// selected; its *Edit on Bench* then puts point 275 on the bench, which
/// selects it.
#[test]
fn a_right_click_opens_the_point_menu_on_the_point_under_the_click() {
    let viewer = seoul_bull_in_the_3d_viewer();
    const BEFORE: u64 = 100;
    const POINT: u64 = 275;
    let (_, _, middle) = centre_on_point(&viewer, BEFORE);
    viewer.click(json!({ "panel_name": "viewer_3d", "at_px": middle }));
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["point"]["index"], BEFORE,
        "the left click did not land on point {BEFORE}'s surfel: {scene}"
    );
    viewer.ok("hover", json!({ "leave": true }));

    let (_, _, there) = centre_on_point(&viewer, POINT);
    assert_eq!(there, middle, "the viewport changed size");
    let reply = viewer.click(json!({
        "panel_name": "viewer_3d",
        "at_px": middle,
        "mouse_button": "right",
    }));
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["point"]["index"], BEFORE,
        "the right-click changed the selection: {scene}"
    );
    let menus = reply["menus"].as_array().expect("a menus array");
    assert_eq!(menus.len(), 1, "{reply}");
    assert_eq!(menus[0]["kind"], "context_menu", "{reply}");
    assert_eq!(menus[0]["owner"]["panel_name"], "viewer_3d", "{reply}");
    assert_eq!(
        menus[0]["owner"]["at_px"],
        json!([middle[0] as i64, middle[1] as i64]),
        "the menu did not open where the click landed: {reply}"
    );
    assert_menu(
        &menus[0],
        &[
            ("Edit on Bench", true),
            ("Retriangulate Point", true),
            ("New Measurement from Here", true),
            ("Save Patch...", true),
        ],
    );
    // `Retriangulate Point` opens its choice of fit.
    let submenus: Vec<&str> = entries(&menus[0])
        .iter()
        .filter(|item| item["submenu"] == true)
        .filter_map(|item| item["name"].as_str())
        .collect();
    assert_eq!(submenus, ["Retriangulate Point"], "{reply}");

    let edit = menu_item(&menus[0], "Edit on Bench")
        .unwrap_or_else(|| panic!("no Edit on Bench in {reply}"));
    viewer.click(json!({ "widget": edit["widget"] }));
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["point"]["index"], POINT,
        "the menu opened on another point than the one under the click: {scene}"
    );

    // File ▸ Save Patch... acts on the selected point, so with the menu
    // closed it is enabled there too.
    let file = viewer.open_menu("File");
    assert_menu(
        &file,
        &[
            ("Open...", true),
            ("Save", true),
            ("Save As...", true),
            ("Save As Minimal...", true),
            ("Save Patch...", true),
            ("Close All", true),
            ("Load Demo Data...", true),
            ("Quit", true),
        ],
    );
}

/// The camera model proposal's Drop per image row in a real window: on the
/// seoul bull ground truth whose `SFMTOOL_PINHOLE` camera varies all four
/// per-image parameters, a proposal of `SFMTOOL_FISHEYE` lists one check box
/// per parameter, the radial correction and the rolling-shutter rates ticked
/// and greyed since the target cannot carry them, the focal and the principal
/// point cleared and enabled; a click on `principal point` ticks it, and the
/// proposal then drops it too. Which boxes appear and when they are greyed is
/// covered headlessly in `intrinsics_detail/tests.rs`.
#[test]
fn the_proposals_drop_row_ticks_and_greys_what_the_target_cannot_carry() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr"
    );
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", path]);
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    let label = loop {
        let scene = viewer.call("get_scene", json!({}));
        if let Some(label) = scene["structuredContent"]["scene"][0]["label"].as_str() {
            break label.to_string();
        }
        assert!(
            Instant::now() < deadline,
            "the reconstruction never appeared: {scene}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    viewer.ok(
        "set_window_layout",
        json!({
            "layout": {
                "main": { "tabs": ["camera_intrinsics"], "active": "camera_intrinsics" },
                "windows": [],
            },
        }),
    );
    viewer.ok(
        "propose_camera_model",
        json!({
            "reconstruction_label": label,
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_FISHEYE",
        }),
    );
    let names = [
        "focal",
        "principal point",
        "radial correction",
        "rolling-shutter rates",
    ];
    let boxes = |listing: &Value| -> Option<Vec<Value>> {
        names
            .iter()
            .map(|name| find_widget(listing, "check_box", name).cloned())
            .collect()
    };
    let panel = json!({ "panel_name": "camera_intrinsics" });
    let found = viewer.wait_for(
        panel.clone(),
        "the proposal's Drop per image row never appeared",
        boxes,
    );
    let states: Vec<(bool, bool)> = found
        .iter()
        .map(|w| (w["toggled"] == true, w["enabled"] == true))
        .collect();
    assert_eq!(
        states,
        vec![(false, true), (false, true), (true, false), (true, false)],
        "{found:?}"
    );

    viewer.click(json!({ "widget": found[1]["widget"] }));
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    loop {
        let intrinsics = viewer.ok(
            "get_camera_intrinsics",
            json!({ "reconstruction_label": label, "camera_intrinsics_index": 0 }),
        );
        let drops = &intrinsics["proposed"]["request"]["drop_per_image_adjustments"];
        if *drops == json!(["principal_point", "radial_bspline", "rolling_shutter"]) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the click did not tick principal point: {drops}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

// --- Colour Model ---

/// A copy of the seoul bull ground truth that stores a calibrated colour model,
/// in a temporary directory that is removed when the guard is dropped. Every
/// image is calibrated with a record of zeros, and three points have a
/// view-direction term, so the Colour Model panel draws its *Images*,
/// *Cameras* and *Points* sections. The values are made up: no test that uses
/// the copy depends on them.
fn calibrated_copy() -> (tempfile::TempDir, String) {
    let mut data = seoul_bull_data("seoul_bull_sculpture_ground_truth_v01.sfmr");
    let points = data.metadata.point_count as usize;
    let images = data.metadata.image_count as usize;
    let cameras = data.metadata.camera_count as usize;

    let mut terms = ViewDirectionTermColumns::not_fitted(points);
    // A point at infinity can have no term.
    let finite = (0..points).filter(|&p| data.positions_xyzw[[p, 3]] != 0.0);
    let sizes = [0.1f32, 0.2, 0.6];
    for (point, size) in finite.zip(sizes) {
        terms.status[point] = ViewDirectionStatus::Fitted.code();
        terms.coefficients[[point, 0]] = size;
    }

    let mut model = ColourModelColumns::identity(images, cameras);
    model
        .image_status
        .fill(ColourImageStatus::Calibrated.code());
    model.calibration = Some(ColourCalibrationRecord {
        image_connected_sets: vec![0; images],
        point_count: points as u64,
        observation_count: data.metadata.observation_count as u64,
        held_out_leftover_stops_rgb: [0.1; 3],
        held_out_leftover_levels_rgb: Some([3.0; 3]),
        held_out_leftover_common_stops: 0.1,
        held_out_leftover_chromatic_stops: 0.1,
        held_out_view_spread_common_stops: None,
        held_out_view_spread_chromatic_stops: None,
        held_out_record_variance_ratio_common: None,
        held_out_record_variance_ratio_chromatic: None,
        options: StoredColourCalibrationOptions {
            min_observations: 3,
            min_texels: 20,
            trim_share: 0.8,
            max_rounds: 20,
            tolerance_stops: 0.003,
            sampler: ReadingSampler::Bilinear,
            anisotropic_threshold: None,
        },
        colour_test: None,
        view_direction_term: Some(ViewDirectionTermFigures {
            leftover_stops: 0.05,
            leftover_without_term_stops: 0.1,
            coefficient_spread_stops: 0.2,
            gain_noise_factor: 1.0,
            min_views: 4,
            point_count: sizes.len() as u64,
        }),
    });
    data.colour_model = Some(model);
    data.view_direction_terms = Some(terms);
    saved_copy(data, "seoul_bull_calibrated.sfmr")
}

/// A double-click on the Colour Model row in the Scene tree raises the Colour
/// Model panel, which starts behind Track View with its tab past the end of
/// the tab bar; the tab scrolls into view, and the panel draws. The demo
/// scene's colour model is the identity, so what it draws is its header.
#[test]
fn a_double_click_on_the_colour_model_row_raises_its_panel() {
    let viewer = McpViewer::launch_demo();
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["colour_model"],
        json!({ "open": true, "active": false }),
        "{layout}"
    );
    let row = viewer.wait_for(
        json!({ "panel_name": "scene" }),
        "the Scene tree never listed the Colour Model row",
        |listing| find_widget(listing, "button", "Colour Model not calibrated").cloned(),
    );
    let tab = |listing: &Value| find_widget(listing, "tab", "Colour Model").map(|_| ());
    let before = viewer.ok("get_widgets", json!({}));
    assert_eq!(tab(&before), None, "the bar has room for its tabs");
    viewer.click(json!({ "widget": row["widget"], "count": 2 }));
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["colour_model"],
        json!({ "open": true, "active": true }),
        "{layout}"
    );
    viewer.wait_for(
        json!({ "panel_name": "colour_model" }),
        "the Colour Model panel never drew its header",
        |listing| find_widget(listing, "label", "No image is calibrated.").map(|_| ()),
    );
    viewer.wait_for(json!({}), "the raised tab stayed out of view", tab);
}

/// *List in Track Table* in the Colour Model panel opens the Track Table in
/// front of the 3D viewer it is grouped with, on the points that have a
/// view-direction term. The raise is a layout operation, which a tab body
/// cannot make while the frame holds the dock, so only a whole window shows
/// that it happened.
///
/// The file it opens stores the calibrated model. A calibration here would be
/// most of the test's time, and under coverage instrumentation on a CI runner
/// it did not end within [`CONTENT_TIMEOUT`].
#[test]
fn list_in_track_table_brings_the_track_table_to_the_front() {
    let (_dir, path) = calibrated_copy();
    let viewer = in_the_3d_viewer(&path);
    viewer.ok("show_panel", json!({ "panel_name": "colour_model" }));
    // The sections above are folded, so that the Points section is in view.
    for section in ["Images", "Cameras"] {
        let title = viewer.wait_for(
            json!({ "panel_name": "colour_model" }),
            "the Colour Model panel never drew the calibrated model",
            |listing| find_widget(listing, "disclosure_triangle", section).cloned(),
        );
        // Folding Images slides the Cameras title up for a few frames, and the
        // click has to follow it.
        let reply = viewer.click(json!({ "widget": title["widget"] }));
        assert_eq!(
            reply["hit"]["widget"], title["widget"],
            "{section}: {reply}"
        );
    }
    let list = viewer.wait_for(
        json!({ "panel_name": "colour_model" }),
        "the Points section never offered its control",
        |listing| find_widget(listing, "button", "List in Track Table").cloned(),
    );
    let table = |viewer: &McpViewer| {
        viewer.ok("get_window_layout", json!({}))["panels"]["track_table"]["active"].clone()
    };
    assert_ne!(table(&viewer), true);
    viewer.click(json!({ "widget": list["widget"] }));
    assert_eq!(table(&viewer), true);
    let query = viewer.ok("get_track_table_query", json!({}));
    assert_eq!(
        query["track_table_query"]["bounds"],
        json!([{ "column": "view_direction_term_size_stops", "min": 0.0 }]),
        "{query}"
    );
}

// --- Annotation View ---

/// A copy of the seoul bull ground truth with two artificial distance
/// measurements, in a temporary directory that is removed when the guard is
/// dropped, recording the dataset's directory as its workspace so the viewer
/// finds the photographs. The endpoints are the keypoints of the first two
/// observations in image 0; whether they resolve does not matter to the tests
/// that use the copy, which are about the panel and its gestures.
fn measured_copy() -> (tempfile::TempDir, String) {
    let mut data = seoul_bull_data("seoul_bull_sculpture_ground_truth_v02.sfmr");
    let in_image_0: Vec<usize> = data
        .image_indexes
        .iter()
        .enumerate()
        .filter(|(_, &image)| image == 0)
        .map(|(row, _)| row)
        .take(2)
        .collect();
    let keypoints = data
        .keypoints_xy
        .as_ref()
        .expect("the ground truth stores its keypoints");
    let mut endpoints_xy = ndarray::Array3::<f32>::zeros((2, 2, 2));
    for (k, &row) in in_image_0.iter().enumerate() {
        for m in 0..2 {
            endpoints_xy[[m, k, 0]] = keypoints[[row, 0]];
            endpoints_xy[[m, k, 1]] = keypoints[[row, 1]];
        }
    }
    data.annotations.distance = Some(sfmtool_sfmr_format::DistanceAnnotationsData {
        distances: ndarray::Array1::from(vec![12.0f32, 30.0]),
        units: ndarray::Array1::from(vec![
            sfmtool_sfmr_format::LENGTH_UNIT_CM,
            sfmtool_sfmr_format::LENGTH_UNIT_CM,
        ]),
        image_indexes: ndarray::Array2::zeros((2, 2)),
        endpoints_xy,
        labels: vec!["first".to_string(), "second".to_string()],
    });
    data.annotations.set_metadata_counts(&mut data.metadata);
    saved_copy(data, "seoul_bull_measured.sfmr")
}

/// Wait until the scene holds a reconstruction with `count` distance
/// measurements, and return its label.
fn wait_for_measurements(viewer: &McpViewer, count: u64) -> String {
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    loop {
        let scene = viewer.call("get_scene", json!({}));
        let entry = &scene["structuredContent"]["scene"][0];
        if entry["annotation_counts"]["distance"].as_u64() == Some(count) {
            return entry["label"].as_str().expect("a label").to_string();
        }
        assert!(
            Instant::now() < deadline,
            "the measured reconstruction never appeared: {scene}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Annotation View opens from the Panels menu, in the stock layout's place
/// for it, showing its empty state with the reconstruction's measurements
/// listed.
#[test]
fn annotation_view_opens_from_the_panels_menu() {
    let (_dir, path) = measured_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    wait_for_measurements(&viewer, 2);
    viewer.ok("hide_panel", json!({ "panel_name": "annotation_view" }));
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"]["open"], false,
        "{layout}"
    );

    let menu = viewer.open_menu("Panels");
    let item = menu_item(&menu, "Annotation View")
        .unwrap_or_else(|| panic!("no Annotation View in {menu}"));
    viewer.click(json!({ "widget": item["widget"] }));
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"],
        json!({ "open": true, "active": true }),
        "{layout}"
    );
    viewer.wait_for(
        json!({ "panel_name": "annotation_view" }),
        "Annotation View never drew its empty state",
        |listing| {
            (find_widget(listing, "label", "No annotation selected").is_some()
                && entries(listing).iter().any(|widget| {
                    widget["name"]
                        .as_str()
                        .is_some_and(|name| name.starts_with("Distance #1  second  30 cm"))
                }))
            .then_some(())
        },
    );
}

/// A double-click on a distance in the Scene tree puts the
/// measurement on the bench, selects it and raises Annotation View on the
/// item, which draws its toolbar, with *Auto-Commit* ticked and no *Commit*
/// while the row holds the item, its header and its two endpoint blocks. Its
/// stored row is then deleted, *Commit* is offered, and a click on it adds the
/// item back as a new row.
#[test]
fn a_double_click_puts_a_measurement_on_the_bench_and_commit_writes_it() {
    let (_dir, path) = measured_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let label = wait_for_measurements(&viewer, 2);
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"]["active"], false,
        "Annotation View starts behind Track View: {layout}"
    );
    let row = viewer.wait_for(
        json!({ "panel_name": "scene" }),
        "the Scene tree never listed the measurement rows",
        |listing| {
            entries(listing)
                .iter()
                .find(|widget| {
                    widget["name"]
                        .as_str()
                        .is_some_and(|name| name.starts_with("Distance #0  first  12 cm"))
                })
                .cloned()
        },
    );
    viewer.click(json!({ "widget": row["widget"], "count": 2 }));

    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["annotation"],
        json!({
            "reconstruction_label": label,
            "annotation_kind": "distance",
            "annotation_index": 0,
        }),
        "{scene}"
    );
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"],
        json!({ "open": true, "active": true }),
        "{layout}"
    );
    let bench = viewer.ok("get_bench", json!({ "reconstruction_label": label }));
    assert_eq!(bench["focused_item"], "distance #0", "{bench}");
    assert_eq!(bench["items"][0]["kind"], "annotation", "{bench}");
    viewer.wait_for(
        json!({ "panel_name": "annotation_view" }),
        "Annotation View never drew the item",
        |listing| {
            (find_widget(listing, "label", "distance #0").is_some()
                && find_widget(listing, "text_input", "measurement label")
                    .is_some_and(|field| field["value"] == "first")
                && find_widget(listing, "check_box", "Auto-Commit").is_some()
                && find_widget(listing, "button", "Commit").is_none()
                && find_widget(listing, "combo_box", "endpoint A image").is_some()
                && find_widget(listing, "text_input", "endpoint A pixel x").is_some())
            .then_some(())
        },
    );

    // Delete the stored row; the item stays on the bench with no row to
    // replace, so Commit adds it back after the one row left.
    viewer.ok(
        "delete_annotation",
        json!({ "reconstruction_label": label, "annotation_kind": "distance", "annotation_index": 0 }),
    );
    wait_for_measurements(&viewer, 1);
    let commit = viewer.wait_for(
        json!({ "panel_name": "annotation_view" }),
        "Annotation View never offered Commit for an item with no row",
        |listing| {
            find_widget(
                listing,
                "label",
                "From no stored row: Commit adds it as a new row",
            )
            .and(find_widget(listing, "button", "Commit"))
            .cloned()
        },
    );
    viewer.click(json!({ "widget": commit["widget"] }));
    wait_for_measurements(&viewer, 2);
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["annotation"]["annotation_index"], 1,
        "{scene}"
    );
    let item = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": "distance #0" }),
    );
    assert_eq!(item["origin"], json!({ "annotation_index": 1 }), "{item}");
}

/// A copy of the seoul_bull ground truth storing two edges, in a temporary
/// directory, with the dataset recorded as its workspace: `ridge`, three
/// vertices in images 0 and 1, and `sill`, two vertices in image 2.
fn edged_copy() -> (tempfile::TempDir, String) {
    let mut data = seoul_bull_data("seoul_bull_sculpture_ground_truth_v02.sfmr");
    let vertex = |image: u32, x: f32, y: f32, right: bool| sfmtool_sfmr_format::EdgeVertex {
        image,
        xy: [x, y],
        tangent_xy: [0.6, 0.8],
        surface_left: true,
        surface_right: right,
    };
    data.annotations.edge = Some(sfmtool_sfmr_format::EdgeAnnotationsData::from_rows(&[
        sfmtool_sfmr_format::EdgeAnnotationRow {
            vertices: vec![
                vertex(0, 100.0, 200.0, false),
                vertex(0, 130.0, 240.0, false),
                vertex(1, 120.5, 250.25, true),
            ],
            label: "ridge".to_string(),
        },
        sfmtool_sfmr_format::EdgeAnnotationRow {
            vertices: vec![vertex(2, 60.0, 90.0, true), vertex(2, 90.0, 130.0, true)],
            label: "sill".to_string(),
        },
    ]));
    data.annotations.set_metadata_counts(&mut data.metadata);
    saved_copy(data, "seoul_bull_edged.sfmr")
}

/// The Scene tree lists a file's stored edges under an Annotations group, a
/// click on a row selects that edge and a Ctrl-click on it deselects it, and
/// the tools list the edges and read one as the file stores it.
#[test]
fn the_scene_tree_lists_the_stored_edges_and_a_click_selects_one() {
    let (_dir, path) = edged_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    let label = loop {
        let scene = viewer.call("get_scene", json!({}));
        let entry = &scene["structuredContent"]["scene"][0];
        if entry["annotation_counts"]["edge"].as_u64() == Some(2) {
            break entry["label"].as_str().expect("a label").to_string();
        }
        assert!(
            Instant::now() < deadline,
            "the edged reconstruction never appeared: {scene}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    let row = viewer.wait_for(
        json!({ "panel_name": "scene" }),
        "the Scene tree never listed the Annotations group and its rows",
        |listing| {
            find_widget(listing, "label", "Annotations (2)")?;
            find_widget(listing, "button", "Edge #0  ridge  3 vertices in 2 images")?;
            find_widget(listing, "button", "Edge #1  sill  2 vertices in 1 image").cloned()
        },
    );
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(scene["selection"]["annotation"], Value::Null, "{scene}");

    viewer.click(json!({ "widget": row["widget"] }));
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["annotation"],
        json!({
            "reconstruction_label": label,
            "annotation_kind": "edge",
            "annotation_index": 1,
        }),
        "{scene}"
    );
    assert_eq!(scene["selection"]["camera_image"], Value::Null, "{scene}");
    let log = viewer.ok("get_action_log", json!({}));
    assert!(
        log.to_string()
            .contains(&format!("Selected edge #1 in {label}")),
        "{log}"
    );

    viewer.click(json!({ "widget": row["widget"], "modifiers": ["command"] }));
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(scene["selection"]["annotation"], Value::Null, "{scene}");

    let listed = viewer.ok("list_annotations", json!({ "reconstruction_label": label }));
    assert_eq!(
        listed["annotation_counts"],
        json!({ "distance": 0, "edge": 2 }),
        "{listed}"
    );
    assert_eq!(listed["annotations"][0]["label"], "ridge", "{listed}");
    let one = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "annotation_kind": "edge", "annotation_index": 0 }),
    );
    // Both sides are flagged, and each has a patch at the pixel.
    let mut vertex = one["vertices"][2].clone();
    let fields = vertex.as_object_mut().expect("a vertex");
    let reading = ["position_unit", "resolution", "refusal"].map(|name| fields.remove(name));
    let [Some(unit), Some(resolution), Some(refusal)] = reading else {
        panic!("a vertex with no reading: {one}");
    };
    assert_eq!((unit, refusal), (json!("m"), Value::Null), "{one}");
    for side in ["left", "right"] {
        assert!(resolution[side]["resolution"].is_object(), "{one}");
    }
    assert_eq!(
        vertex,
        json!({
            "vertex": 2,
            "camera_image": 1,
            "camera_image_name": listed_image_name(&viewer, &label, 1),
            "pixel": [120.5, 250.25],
            "tangent": [0.6f32, 0.8f32],
            "surface_left": true,
            "surface_right": true,
        }),
        "{one}"
    );
}

/// A double-click on a stored edge's row puts the edge on the bench, where
/// the Scene tree lists its item under Bench Annotations, focused, with the
/// edge selected, and raises Annotation View on it, which draws the item's
/// toolbar and vertex rows. The row's menu holds *Edit on Bench*
/// and *Delete*; *Delete* deletes the stored edge, the item stays with no
/// row behind it, and `commit_bench_annotation` adds the edge back as a new
/// row, which one undo takes away again.
#[test]
fn a_double_click_puts_an_edge_on_the_bench_and_its_menu_deletes_it() {
    let (_dir, path) = edged_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let edge_count = |viewer: &McpViewer| {
        viewer.call("get_scene", json!({}))["structuredContent"]["scene"][0]["annotation_counts"]
            ["edge"]
            .as_u64()
    };
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    while edge_count(&viewer) != Some(2) {
        assert!(
            Instant::now() < deadline,
            "the edged reconstruction never appeared"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    let scene = viewer.ok("get_scene", json!({}));
    let label = scene["scene"][0]["label"]
        .as_str()
        .expect("a label")
        .to_string();
    let scene_panel = json!({ "panel_name": "scene" });
    let row = viewer.wait_for(
        scene_panel.clone(),
        "the Scene tree never listed the edge rows",
        |listing| find_widget(listing, "button", "Edge #1  sill  2 vertices in 1 image").cloned(),
    );
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"]["active"], false,
        "Annotation View starts behind Track View: {layout}"
    );

    viewer.click(json!({ "widget": row["widget"], "count": 2 }));
    let bench = viewer.ok("get_bench", json!({ "reconstruction_label": label }));
    assert_eq!(bench["focused_item"], "edge #1", "{bench}");
    assert_eq!(
        bench["items"],
        json!([{
            "item": "edge #1",
            "kind": "annotation",
            "focused": true,
            "annotation_kind": "edge",
            "origin": { "annotation_index": 1 },
            "label": "sill",
            "counts": { "vertices": 2, "camera_images": 1 },
        }]),
        "{bench}"
    );
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(
        scene["selection"]["annotation"]["annotation_index"], 1,
        "{scene}"
    );
    viewer.wait_for(
        scene_panel.clone(),
        "the Scene tree never listed the item under Bench Annotations",
        |listing| {
            find_widget(listing, "label", "Bench Annotations (1)")?;
            find_widget(listing, "button", "edge #1").cloned()
        },
    );
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"]["active"], true,
        "{layout}"
    );
    viewer.wait_for(
        json!({ "panel_name": "annotation_view" }),
        "Annotation View never drew the item",
        |listing| {
            // The stored row holds the item, so Auto-Commit hides Commit.
            find_widget(listing, "check_box", "Auto-Commit")?;
            find_widget(listing, "text_input", "annotation label")
                .filter(|field| field["value"] == "sill")?;
            find_widget(listing, "button", "Commit")
                .is_none()
                .then_some(())
        },
    );
    // The panel is too short to draw both vertices at once.
    wait_for_in_annotation_view(
        &viewer,
        "Annotation View never drew the item's last vertex",
        Toward::End,
        |listing| {
            entries(listing)
                .iter()
                .any(|widget| {
                    widget["name"]
                        .as_str()
                        .is_some_and(|name| name.starts_with("Vertex 1  "))
                })
                .then_some(())
        },
    );
    let log = viewer.ok("get_action_log", json!({}));
    assert!(
        log.to_string().contains("Put edge #1 on the bench"),
        "{log}"
    );

    // The row's menu, and its Delete.
    let reply = viewer.click(json!({ "widget": row["widget"], "mouse_button": "right" }));
    let menus = reply["menus"].as_array().expect("a menus array");
    assert_eq!(menus.len(), 1, "{reply}");
    assert_eq!(menus[0]["kind"], "context_menu", "{reply}");
    assert_menu(&menus[0], &[("Edit on Bench", true), ("Delete", true)]);
    let delete = menu_item(&menus[0], "Delete").unwrap_or_else(|| panic!("no Delete in {reply}"));
    viewer.click(json!({ "widget": delete["widget"] }));
    assert_eq!(edge_count(&viewer), Some(1));
    let listed = viewer.ok("list_annotations", json!({ "reconstruction_label": label }));
    assert_eq!(listed["annotations"][0]["label"], "ridge", "{listed}");
    assert_eq!(
        listed["annotations"].as_array().map(Vec::len),
        Some(1),
        "{listed}"
    );
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(scene["selection"]["annotation"], Value::Null, "{scene}");
    let item = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": "edge #1" }),
    );
    assert_eq!(item["origin"], Value::Null, "{item}");
    assert_eq!(item["focused"], true, "{item}");

    // The commit adds the edge back after the one row left.
    let committed = viewer.ok(
        "commit_bench_annotation",
        json!({ "reconstruction_label": label }),
    );
    assert_eq!(
        committed["annotation"],
        json!({ "annotation_kind": "edge", "annotation_index": 1, "replaced": false }),
        "{committed}"
    );
    viewer.wait_for(
        scene_panel,
        "the Scene tree never listed the committed edge",
        |listing| {
            find_widget(listing, "label", "Annotations (2)")?;
            find_widget(listing, "button", "Edge #1  sill  2 vertices in 1 image").cloned()
        },
    );
    viewer.ok("undo", json!({ "reconstruction_label": label }));
    assert_eq!(edge_count(&viewer), Some(1));
}

/// The name of camera image `index` of `label`, as `get_camera_image` gives
/// it.
fn listed_image_name(viewer: &McpViewer, label: &str, index: u64) -> String {
    let image = viewer.ok(
        "get_camera_image",
        json!({ "reconstruction_label": label, "camera_image": index }),
    );
    image["name"]
        .as_str()
        .unwrap_or_else(|| panic!("no name in {image}"))
        .to_string()
}

/// In Annotation View's edited mode, *Switch image…* on endpoint A opens
/// the popup of other photographs that show its place; a click on one of its
/// rows moves the endpoint there and, with *Auto-Commit* ticked, writes the
/// moved endpoint into the stored row in the same version.
#[test]
fn an_endpoint_switched_through_the_popup_is_committed() {
    let (_dir, path) = measured_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let label = wait_for_measurements(&viewer, 2);
    viewer.ok(
        "put_annotation_on_bench",
        json!({ "reconstruction_label": label, "annotation_kind": "distance", "annotation_index": 0 }),
    );
    viewer.ok("show_panel", json!({ "panel_name": "annotation_view" }));
    let before = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": "distance #0" }),
    );
    let from = before["vertices"][0]["camera_image_name"]
        .as_str()
        .expect("endpoint A's image")
        .to_string();
    let switch = viewer.wait_for(
        json!({ "panel_name": "annotation_view" }),
        "Annotation View never drew an enabled Switch image… for endpoint A",
        |listing| {
            find_widget(listing, "button", "Switch image\u{2026}")
                .filter(|button| button["enabled"] == true)
                .cloned()
        },
    );
    let reply = viewer.click(json!({ "widget": switch["widget"] }));
    let popup = menu_owned_by(&reply, "Switch image\u{2026}")
        .unwrap_or_else(|| panic!("Switch image… opened no popup: {reply}"));
    let row = entries(popup)
        .iter()
        .find(|widget| {
            widget["name"]
                .as_str()
                .is_some_and(|name| name.ends_with(".jpg"))
        })
        .unwrap_or_else(|| panic!("the popup lists no photograph: {popup}"))
        .clone();
    let image_name = row["name"].as_str().unwrap().to_string();
    viewer.click(json!({ "widget": row["widget"] }));

    let item = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": "distance #0" }),
    );
    let moved = &item["vertices"][0];
    assert_eq!(moved["camera_image_name"], image_name, "{item}");
    assert_ne!(moved["camera_image"], 0, "{item}");
    let history = viewer.ok(
        "get_reconstruction_history",
        json!({ "reconstruction_label": label }),
    );
    assert!(
        history.to_string().contains(&format!(
            "Moved endpoint A of distance #0 from {from} to {image_name} and committed \
             distance #0 in {label}"
        )),
        "{history}"
    );

    let stored = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "annotation_kind": "distance", "annotation_index": 0 }),
    );
    assert_eq!(
        stored["vertices"][0]["camera_image"], moved["camera_image"],
        "{stored}"
    );
    // The file holds the pixel as a float32.
    for c in 0..2 {
        let held = stored["vertices"][0]["pixel"][c].as_f64().unwrap();
        let set = moved["pixel"][c].as_f64().unwrap();
        assert!((held - set).abs() < 1e-3, "{stored} against {moved}");
    }
}

/// With a measurement item focused, a right-click on the photograph in Image
/// Detail offers *Set Endpoint A Here* and *Set Endpoint B Here*; choosing
/// the second moves endpoint B to the photograph shown, at the pixel
/// right-clicked, as one step, which *Auto-Commit* writes into the stored
/// row.
#[test]
fn an_endpoint_is_set_from_image_detail_s_menu() {
    let (_dir, path) = measured_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let label = wait_for_measurements(&viewer, 2);
    viewer.ok(
        "put_annotation_on_bench",
        json!({ "reconstruction_label": label, "annotation_kind": "distance", "annotation_index": 0 }),
    );
    // Image Detail in a column too narrow for its toolbar's one row, so the
    // photograph is small and well below the panel's top, and the pixel
    // right-clicked is away from the one in the middle of the picture: only an
    // exact aim sets it.
    viewer.ok(
        "set_window_layout",
        json!({
            "layout": {
                "main": {
                    "split": "left_right",
                    "fraction": 0.25,
                    "first": { "tabs": ["image_detail"], "active": "image_detail" },
                    "second": { "tabs": ["annotation_view"], "active": "annotation_view" },
                },
                "windows": [],
            },
        }),
    );
    let view = viewer.ok(
        "set_image_detail_view",
        json!({
            "reconstruction_label": label,
            "camera_image": 3,
            "pixel": [135.0, 240.0],
            "zoom": 16.0,
        }),
    );
    let image_name = view["image_detail_view"]["camera_image_name"]
        .as_str()
        .expect("the view names its photograph")
        .to_string();
    let drawn = DrawnPhotograph::wait_for(&viewer, 3);
    assert!(
        drawn.origin[1] > 60.0 * drawn.px_per_point,
        "the toolbar did not wrap: {drawn:?}"
    );
    let asked = [130.0, 246.0];

    let reply = viewer.click(json!({
        "panel_name": "image_detail", "at_px": drawn.panel_px(asked), "mouse_button": "right",
    }));
    let menu = reply["menus"]
        .as_array()
        .and_then(|menus| menus.iter().find(|menu| menu["kind"] == "context_menu"))
        .unwrap_or_else(|| panic!("the right-click opened no menu: {reply}"));
    for entry in ["Set Endpoint A Here", "Set Endpoint B Here"] {
        let item = menu_item(menu, entry).unwrap_or_else(|| panic!("no {entry} in {menu}"));
        assert_eq!(item["enabled"], true, "{entry} is greyed: {menu}");
    }
    let entry = menu_item(menu, "Set Endpoint B Here").expect("just found");
    viewer.click(json!({ "widget": entry["widget"] }));

    let item = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": "distance #0" }),
    );
    let b = &item["vertices"][1];
    assert_eq!(b["camera_image"], 3, "{item}");
    for (c, want) in asked.iter().enumerate() {
        let got = b["pixel"][c].as_f64().expect("a pixel");
        assert!(
            (got - want).abs() * drawn.px_per_photograph_px < 1.0,
            "endpoint B at {b} for {asked:?}, more than a panel pixel off: {drawn:?}"
        );
    }
    let history = viewer.ok(
        "get_reconstruction_history",
        json!({ "reconstruction_label": label }),
    );
    assert!(
        history.to_string().contains(&format!(
            "Moved endpoint B of distance #0 to {image_name} ("
        )),
        "{history}"
    );
    let stored = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "annotation_kind": "distance", "annotation_index": 0 }),
    );
    assert_eq!(
        stored["vertices"][1]["camera_image"], 3,
        "the stored row did not move: {stored}"
    );
}

/// Which way [`wait_for_in_annotation_view`] scrolls Annotation View.
#[derive(Clone, Copy)]
enum Toward {
    /// Toward the top: the toolbar, the header and endpoint A.
    Start,
    /// Toward the bottom: endpoint B and the result.
    End,
}

/// Poll Annotation View's widgets until `found` returns something, and
/// return that, scrolling its content `toward` one end between polls.
///
/// A listing holds only what is drawn in the visible part of the panel, and
/// how much of the content that is depends on the window's size, which
/// differs between platforms: the macOS runner's panel is 272×399 pixels,
/// too short for the toolbar, the header and both endpoint blocks. The
/// content is never wider than the panel, so each step scrolls 2 lines (80
/// points) up or down, and every part of the content's height is drawn on the
/// way. A scroll past an end stops there, and the polling goes on until
/// [`CONTENT_TIMEOUT`].
fn wait_for_in_annotation_view<T>(
    viewer: &McpViewer,
    what: &str,
    toward: Toward,
    mut found: impl FnMut(&Value) -> Option<T>,
) -> T {
    let panel = json!({ "panel_name": "annotation_view" });
    let lines = match toward {
        Toward::Start => [0.0, 2.0],
        Toward::End => [0.0, -2.0],
    };
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    loop {
        let result = viewer.call("get_widgets", panel.clone());
        let last = if result["isError"] == Value::Bool(true) {
            result.to_string()
        } else {
            let listing = &result["structuredContent"];
            if let Some(value) = found(listing) {
                return value;
            }
            let size = &listing["target"]["size_px"];
            let n = |i: usize| size[i].as_i64().expect("a whole number of pixels");
            viewer.ok(
                "scroll",
                json!({
                    "panel_name": "annotation_view",
                    "at_px": [n(0) / 2, n(1) / 2],
                    "delta_lines": lines,
                }),
            );
            listing.to_string()
        };
        assert!(
            Instant::now() < deadline,
            "{what}; the last get_widgets {panel} replied {last}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Right-click `pixel` of photograph `image` in Image Detail, which is first
/// made to show it magnified, and choose `entry` from the menu, which must be
/// enabled. The photograph's name comes back.
fn choose_in_image_detail(
    viewer: &McpViewer,
    label: &str,
    image: u64,
    pixel: [f64; 2],
    entry: &str,
) -> String {
    let view = viewer.ok(
        "set_image_detail_view",
        json!({
            "reconstruction_label": label,
            "camera_image": image,
            "pixel": pixel,
            "zoom": 16.0,
        }),
    );
    let image_name = view["image_detail_view"]["camera_image_name"]
        .as_str()
        .expect("the view names its photograph")
        .to_string();
    let at_px = DrawnPhotograph::wait_for(viewer, image).panel_px(pixel);
    let reply = viewer.click(json!({
        "panel_name": "image_detail", "at_px": at_px, "mouse_button": "right",
    }));
    let menu = reply["menus"]
        .as_array()
        .and_then(|menus| menus.iter().find(|menu| menu["kind"] == "context_menu"))
        .unwrap_or_else(|| panic!("the right-click opened no menu: {reply}"));
    let item = menu_item(menu, entry).unwrap_or_else(|| panic!("no {entry} in {menu}"));
    assert_eq!(item["enabled"], true, "{entry} is greyed: {menu}");
    viewer.click(json!({ "widget": item["widget"] }));
    image_name
}

/// A measurement made from Image Detail's menu: *New Measurement from Here*
/// puts a measurement item with endpoint A on the bench, adds it as a new
/// row, as *Auto-Commit* is ticked, and raises Annotation View on it, whose
/// block for B says how to place it; *Set Endpoint B Here* on another
/// photograph places B; and a distance typed into the header's field is set,
/// each written into the new row.
#[test]
fn a_measurement_is_made_from_image_detail_s_menu_and_auto_committed() {
    let (_dir, path) = measured_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let label = wait_for_measurements(&viewer, 2);
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"]["active"], false,
        "Annotation View starts behind Track View: {layout}"
    );

    let a_at = [135.0, 240.0];
    let a_image = choose_in_image_detail(&viewer, &label, 3, a_at, "New Measurement from Here");
    let bench = viewer.ok("get_bench", json!({ "reconstruction_label": label }));
    let item = bench["focused_item"]
        .as_str()
        .unwrap_or_else(|| panic!("nothing is focused: {bench}"))
        .to_string();
    let stem = a_image
        .rsplit_once('.')
        .map_or(a_image.as_str(), |(s, _)| s);
    assert!(
        item.starts_with(&format!("distance from {stem}@")),
        "{item}"
    );
    let layout = viewer.ok("get_window_layout", json!({}));
    assert_eq!(
        layout["panels"]["annotation_view"],
        json!({ "open": true, "active": true }),
        "{layout}"
    );
    assert_eq!(layout["panels"]["image_detail"]["active"], true, "{layout}");
    let history = viewer.ok(
        "get_reconstruction_history",
        json!({ "reconstruction_label": label }),
    );
    assert!(
        history.to_string().contains(&format!(
            "Put {item} on the bench and added distance #2 in {label}"
        )),
        "{history}"
    );
    wait_for_measurements(&viewer, 3);
    wait_for_in_annotation_view(
        &viewer,
        "Annotation View never drew the new item's unplaced endpoint B",
        Toward::End,
        |listing| {
            find_widget(
                listing,
                "label",
                "Right-click a pixel in Image Detail, or a point in the 3D view, and choose Set \
                 Endpoint B Here.",
            )
            .map(|_| ())
        },
    );

    let b_at = [100.0, 300.0];
    let b_image = choose_in_image_detail(&viewer, &label, 5, b_at, "Set Endpoint B Here");
    let got = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": item }),
    );
    for (side, image, at) in [(0, 3, a_at), (1, 5, b_at)] {
        let endpoint = &got["vertices"][side];
        assert_eq!(endpoint["camera_image"], image, "{got}");
        for (c, want) in at.iter().enumerate() {
            let pixel = endpoint["pixel"][c].as_f64().expect("a pixel");
            assert!((pixel - want).abs() < 4.0, "{endpoint} for {at:?}");
        }
    }
    let history = viewer.ok(
        "get_reconstruction_history",
        json!({ "reconstruction_label": label }),
    );
    assert!(
        history
            .to_string()
            .contains(&format!("Set endpoint B of {item} to {b_image} (")),
        "{history}"
    );

    let field = wait_for_in_annotation_view(
        &viewer,
        "Annotation View never drew the stated distance field",
        Toward::Start,
        |listing| find_widget(listing, "text_input", "measurement stated distance").cloned(),
    );
    viewer.ok(
        "type_text",
        json!({ "widget": field["widget"], "text": "42 cm" }),
    );
    viewer.ok("press_key", json!({ "key": "Enter" }));
    let got = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": item }),
    );
    assert_eq!(got["stated_distance"], 42.0, "{got}");

    let stored = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "annotation_kind": "distance", "annotation_index": 2 }),
    );
    assert_eq!(stored["vertices"][0]["camera_image"], 3, "{stored}");
    assert_eq!(stored["vertices"][1]["camera_image"], 5, "{stored}");
    assert_eq!(stored["stated_distance"], 42.0, "{stored}");
}

/// Where Image Detail draws its photograph, in the panel's pixels, which are
/// what `at_px` and `path_px` are in.
///
/// The picture is drawn in the panel's body, below a toolbar whose height
/// depends on how many rows it wraps to, and inside the dock's margin. The body
/// is itself a widget of the listing, so its place is read there and not worked
/// out from the panel's size.
#[derive(Debug)]
struct DrawnPhotograph {
    /// The body's top-left corner.
    origin: [f64; 2],
    /// The photograph pixel at that corner.
    corner: [f64; 2],
    /// Panel pixels per photograph pixel.
    px_per_photograph_px: f64,
    /// Panel pixels per egui point, the window's scale factor.
    px_per_point: f64,
}

impl DrawnPhotograph {
    /// Wait until Image Detail draws photograph `image`, and read where.
    ///
    /// The body is the unnamed widget that takes clicks and drags and has the
    /// size the view document reports, to the pixel its edges are rounded to. A
    /// listing and a view of two different layouts do not match, so they are
    /// read again.
    fn wait_for(viewer: &McpViewer, image: u64) -> DrawnPhotograph {
        let n = |value: &Value| value.as_f64().expect("a number");
        let layout = viewer.ok("get_window_layout", json!({}));
        let px_per_point = n(&layout["window"]["scale_factor"]);
        viewer.wait_for(
            json!({ "panel_name": "image_detail" }),
            &format!(
                "Image Detail never drew photograph {image} in a widget of the size its view reports"
            ),
            |listing| {
                let reply = viewer.ok("get_image_detail_view", json!({}));
                let view = &reply["image_detail_view"];
                if view["camera_image"] != image {
                    return None;
                }
                let size = [0, 1].map(|k| n(&view["panel_size_points"][k]) * px_per_point);
                let body = entries(listing).iter().find(|widget| {
                    widget["sense"] == "click_and_drag"
                        && widget["name"].is_null()
                        && (0..2).all(|k| (n(&widget["rect_px"][2 + k]) - size[k]).abs() <= 1.0)
                })?;
                let visible = &view["visible_rect_px"];
                Some(DrawnPhotograph {
                    origin: [0, 1].map(|k| n(&body["rect_px"][k])),
                    corner: [0, 1].map(|k| n(&visible[k])),
                    px_per_photograph_px: size[0] / (n(&visible[2]) - n(&visible[0])),
                    px_per_point,
                })
            },
        )
    }

    /// Where `pixel` of the photograph is drawn, to within the half pixel the
    /// listing rounds the body's edges by.
    fn panel_px(&self, pixel: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|k| self.origin[k] + (pixel[k] - self.corner[k]) * self.px_per_photograph_px)
    }
}

/// The focused edge item is adjusted in Image Detail: a drag of a vertex's mark
/// moves the vertex and one of its arrow's tip turns its tangent, a click on
/// the mark selects it for *Surface on right*, and *Remove Vertex* in the
/// mark's menu removes it.
#[test]
fn an_edge_on_the_bench_is_adjusted_in_image_detail() {
    let (_dir, path) = edged_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    let label = loop {
        let scene = viewer.call("get_scene", json!({}));
        let entry = &scene["structuredContent"]["scene"][0];
        if entry["annotation_counts"]["edge"].as_u64() == Some(2) {
            break entry["label"].as_str().expect("a label").to_string();
        }
        assert!(Instant::now() < deadline, "no edges appeared: {scene}");
        std::thread::sleep(Duration::from_millis(100));
    };
    viewer.ok(
        "put_annotation_on_bench",
        json!({ "reconstruction_label": label, "annotation_kind": "edge", "annotation_index": 0 }),
    );
    let vertex = || {
        let item = viewer.ok(
            "get_annotation",
            json!({ "reconstruction_label": label, "item": "edge #0" }),
        );
        item["vertices"][1].clone()
    };
    let pair = |value: &Value| [0, 1].map(|i| value[i].as_f64().expect("a number"));
    let start = pair(&vertex()["pixel"]);
    viewer.ok(
        "set_image_detail_view",
        json!({
            "reconstruction_label": label,
            "camera_image": 0,
            "pixel": start,
            "zoom": 4.0,
        }),
    );
    viewer.wait_for(
        json!({ "panel_name": "image_detail" }),
        "Image Detail never drew the side controls",
        |listing| find_widget(listing, "check_box", "Surface on right").map(|_| ()),
    );
    let at = |pixel: [f64; 2]| {
        let drawn = DrawnPhotograph::wait_for(&viewer, 0);
        (drawn.panel_px(pixel), drawn.px_per_point)
    };
    let drag = |from: [f64; 2], by: [f64; 2]| {
        let path: Vec<[f64; 2]> = (0..5)
            .map(|i| f64::from(i) / 4.0)
            .map(|t| [0, 1].map(|k| from[k] + t * by[k]))
            .collect();
        viewer.ok(
            "drag",
            json!({ "panel_name": "image_detail", "path_px": path }),
        );
    };

    let (mark, _) = at(start);
    drag(mark, [40.0, 0.0]);
    let moved = pair(&vertex()["pixel"]);
    assert!(
        moved[0] > start[0] + 1.0 && (moved[1] - start[1]).abs() < 1.0,
        "from {start:?} to {moved:?}"
    );
    assert_eq!(
        pair(&vertex()["tangent"]).map(|t| (t * 10.0).round()),
        [6.0, 8.0]
    );

    // The arrow's tip is 26 points along (0.6, 0.8); it is dragged to the
    // left of the mark.
    let (mark, scale) = at(moved);
    let tip = [mark[0] + 15.6 * scale, mark[1] + 20.8 * scale];
    drag(tip, [mark[0] - 80.0 - tip[0], mark[1] - tip[1]]);
    let tangent = pair(&vertex()["tangent"]);
    assert!(tangent[0] < -0.99 && tangent[1].abs() < 0.1, "{tangent:?}");
    assert_eq!(pair(&vertex()["pixel"]), moved);

    viewer.click(json!({ "panel_name": "image_detail", "at_px": mark }));
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(scene["selection"]["vertex"], 1, "{scene}");
    let toggle = viewer.wait_for(
        json!({ "panel_name": "image_detail" }),
        "Surface on right stayed greyed",
        |listing| {
            find_widget(listing, "check_box", "Surface on right")
                .filter(|check| check["enabled"] == true)
                .cloned()
        },
    );
    assert_eq!(toggle["toggled"], false, "{toggle}");
    viewer.click(json!({ "widget": toggle["widget"] }));
    assert_eq!(vertex()["surface_right"], true);

    let (mark, _) = at(moved);
    let reply = viewer.click(json!({
        "panel_name": "image_detail",
        "at_px": mark,
        "mouse_button": "right",
    }));
    let menu = &reply["menus"][0];
    let entry = menu_item(menu, "Remove Vertex 1").unwrap_or_else(|| panic!("{reply}"));
    viewer.click(json!({ "widget": entry["widget"] }));
    let log = viewer.ok("get_action_log", json!({})).to_string();
    for row in [
        "Moved vertex 1 of edge #0 to ",
        "Set the tangent of vertex 1 of edge #0 to ",
        "Set the sides of vertex 1 of edge #0 to left and right",
        "Removed vertex 1 of edge #0",
    ] {
        assert_eq!(log.matches(row).count(), 1, "{row}: {log}");
    }
    let scene = viewer.ok("get_scene", json!({}));
    assert_eq!(scene["selection"]["vertex"], Value::Null, "{scene}");
}

/// An edge of three vertices is drawn in Image Detail: *New Edge from Here*
/// ticks *Add vertices*, a drag from the pixel right-clicked adds the first
/// vertex, a click the second and a drag the third, and Escape clears the box.
/// Each vertex is stored by Auto-Commit from the second on.
#[test]
fn an_edge_is_drawn_in_image_detail() {
    let (_dir, path) = edged_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let deadline = Instant::now() + CONTENT_TIMEOUT;
    let label = loop {
        let scene = viewer.call("get_scene", json!({}));
        let entry = &scene["structuredContent"]["scene"][0];
        if entry["annotation_counts"]["edge"].as_u64() == Some(2) {
            break entry["label"].as_str().expect("a label").to_string();
        }
        assert!(Instant::now() < deadline, "no edges appeared: {scene}");
        std::thread::sleep(Duration::from_millis(100));
    };
    let start = [120.0, 200.0];
    choose_in_image_detail(&viewer, &label, 3, start, "New Edge from Here");
    let adding = |on: bool| {
        viewer.wait_for(
            json!({ "panel_name": "image_detail" }),
            &format!("Add vertices never became {on}"),
            |listing| {
                find_widget(listing, "check_box", "Add vertices")
                    .filter(|check| check["toggled"] == on)
                    .map(|_| ())
            },
        )
    };
    adding(true);

    // The hint's row moves the photograph, so its place is read again.
    let drag = |from: [f64; 2], by: [f64; 2]| {
        let at = DrawnPhotograph::wait_for(&viewer, 3).panel_px(from);
        let path: Vec<[f64; 2]> = (0..5)
            .map(|i| f64::from(i) / 4.0)
            .map(|t| [0, 1].map(|k| at[k] + t * by[k]))
            .collect();
        viewer.ok(
            "drag",
            json!({ "panel_name": "image_detail", "path_px": path }),
        );
    };
    let (second, third) = ([124.0, 200.0], [124.0, 203.0]);
    drag(start, [0.0, -60.0]);
    let at = DrawnPhotograph::wait_for(&viewer, 3).panel_px(second);
    viewer.click(json!({ "panel_name": "image_detail", "at_px": at }));
    drag(third, [-60.0, 0.0]);

    let stored = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "annotation_kind": "edge", "annotation_index": 2 }),
    );
    let vertices = stored["vertices"].as_array().expect("vertices");
    assert_eq!(vertices.len(), 3, "{stored}");
    let want = [
        (start, [0.0, -1.0]),
        (second, [1.0, 0.0]),
        (third, [-1.0, 0.0]),
    ];
    for (vertex, (pixel, tangent)) in vertices.iter().zip(want) {
        assert_eq!(vertex["camera_image"], 3, "{stored}");
        for k in 0..2 {
            let n = |key: &str| vertex[key][k].as_f64().expect("a number");
            assert!((n("pixel") - pixel[k]).abs() < 0.5, "{vertex}");
            assert!((n("tangent") - tangent[k]).abs() < 0.2, "{vertex}");
        }
    }
    viewer.ok("press_key", json!({ "key": "Escape" }));
    adding(false);
}

/// The focused measurement item's endpoints are handles in Image Detail: a
/// drag of endpoint A's mark moves it to the pixel under the release, as one
/// version. Image Detail's *Show all measurements*, *Show all edges* and *Edge
/// vertex annotations* check boxes each switch their option.
#[test]
fn an_endpoint_handle_is_dragged_in_image_detail() {
    let (_dir, path) = measured_copy();
    let viewer = McpViewer::launched(ui_test_lock(), None, &["--no-default-layout", &path]);
    let label = wait_for_measurements(&viewer, 2);
    viewer.ok(
        "put_annotation_on_bench",
        json!({ "reconstruction_label": label, "annotation_kind": "distance", "annotation_index": 0 }),
    );
    let item = viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": "distance #0" }),
    );
    let pixel_of = |item: &Value| -> [f64; 2] {
        let p = &item["vertices"][0]["pixel"];
        [p[0].as_f64().expect("x"), p[1].as_f64().expect("y")]
    };
    let a = pixel_of(&item);
    viewer.ok(
        "set_image_detail_view",
        json!({
            "reconstruction_label": label,
            "camera_image": 0,
            "pixel": a,
            "zoom": 4.0,
        }),
    );
    let drawn = DrawnPhotograph::wait_for(&viewer, 0);
    let [x, y] = drawn.panel_px(a);
    let path: Vec<[f64; 2]> = (0..5).map(|i| [x + 10.0 * f64::from(i), y]).collect();
    viewer.ok(
        "drag",
        json!({ "panel_name": "image_detail", "path_px": path }),
    );

    let moved = pixel_of(&viewer.ok(
        "get_annotation",
        json!({ "reconstruction_label": label, "item": "distance #0" }),
    ));
    assert!(
        (moved[0] - (a[0] + 40.0 / drawn.px_per_photograph_px)).abs() < 2.0
            && (moved[1] - a[1]).abs() < 2.0,
        "endpoint A from {a:?} to {moved:?}"
    );
    let history = viewer.ok(
        "get_reconstruction_history",
        json!({ "reconstruction_label": label }),
    );
    assert_eq!(
        history
            .to_string()
            .matches("Moved endpoint A of distance #0 to ")
            .count(),
        1,
        "one version: {history}"
    );

    for (name, field, at_launch) in [
        ("Show all measurements", "show_all_measurements", false),
        ("Show all edges", "show_all_edges", false),
        (
            "Edge vertex annotations",
            "show_edge_vertex_annotations",
            true,
        ),
    ] {
        let check = viewer.wait_for(
            json!({ "panel_name": "image_detail" }),
            &format!("Image Detail never drew its {name} check box"),
            |listing| find_widget(listing, "check_box", name).cloned(),
        );
        assert_eq!(check["toggled"], at_launch, "{check}");
        viewer.click(json!({ "widget": check["widget"] }));
        let display = viewer.ok("get_image_detail_display", json!({}));
        assert_eq!(
            display["image_detail_display"][field], !at_launch,
            "{display}"
        );
    }
}
