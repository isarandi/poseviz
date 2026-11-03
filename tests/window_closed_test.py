"""Closing the window: inside a `with` block the block ends and the program continues after
it; without one (or with on_close="hide") the producer continues and can read
`viz.window_closed`.

The visualizer process reports a closed window through `viz.window_closed_value`. The
scenarios set that flag directly in headless mode, so they need no display server; the
visualizer side (hiding the window, dispatching events) needs a real window and is not
covered here.

Run: python tests/window_closed_test.py   (re-launches itself under a timeout)
"""
import os
import subprocess
import sys

import numpy as np

JOINT_NAMES = ["l_wrist", "l_elbow"]
JOINT_EDGES = [[0, 1]]


def scenario():
    import poseviz

    scenario_with_block_ends()
    scenario_not_swallowed_by_except_exception()
    scenario_without_with_block_continues()
    scenario_hide_in_with_block()
    scenario_exit_without_with_block()
    scenario_nested()
    try:
        poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True, on_close="quit")
    except ValueError:
        pass
    else:
        fail("invalid on_close was accepted")
    print("OK: all window-close scenarios passed", flush=True)


def scenario_with_block_ends():
    import poseviz

    n_after_close = 0
    with poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True) as viz:
        for i in range(100):
            update(viz)
            if i == 10:
                simulate_close(viz)
            elif i > 10:
                n_after_close += 1
    # Reaching this line means that __exit__ suppressed WindowClosed
    if n_after_close != 0:
        fail(f"with block: {n_after_close} updates succeeded after the close")
    if not viz._closed:
        fail("with block: the visualizer was not closed at the end of the block")


def scenario_not_swallowed_by_except_exception():
    import poseviz

    n_swallowed = 0
    with poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True) as viz:
        for i in range(100):
            try:
                update(viz)
                if i == 10:
                    simulate_close(viz)
            except Exception:
                n_swallowed += 1
    if n_swallowed != 0:
        fail(f"except Exception swallowed WindowClosed {n_swallowed} times")


def scenario_without_with_block_continues():
    import poseviz

    viz = poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True)
    try:
        for i in range(30):
            update(viz)
            if i == 10:
                simulate_close(viz)
        if not viz.window_closed:
            fail("no with block: window_closed is False after the close")
    finally:
        viz.close()


def scenario_hide_in_with_block():
    import poseviz

    n_updates = 0
    with poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True, on_close="hide") as viz:
        for i in range(30):
            update(viz)
            n_updates += 1
            if i == 10:
                simulate_close(viz)
    if n_updates != 30:
        fail(f'on_close="hide": the block ended after {n_updates} of 30 updates')


def scenario_exit_without_with_block():
    import poseviz

    viz = poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True, on_close="exit")
    simulate_close(viz)
    try:
        update(viz)
    except poseviz.WindowClosed as e:
        if e.viz is not viz:
            fail('on_close="exit": WindowClosed names another PoseViz')
    else:
        fail('on_close="exit" without a with block: update did not raise')
    finally:
        viz.close()


def scenario_nested():
    import poseviz

    # Closing the outer window while inside the inner block must end both blocks: the inner
    # __exit__ must not suppress the WindowClosed of the outer PoseViz.
    reached_after_inner = False
    with poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True) as outer:
        with poseviz.PoseViz(JOINT_NAMES, JOINT_EDGES, headless=True) as inner:
            update(inner)
            simulate_close(outer)
            update(outer)
        reached_after_inner = True
    if reached_after_inner:
        fail("nested: the inner block suppressed the WindowClosed of the outer PoseViz")
    if not inner._closed or not outer._closed:
        fail("nested: not both visualizers were closed")


def update(viz):
    import deltacamera

    frame = np.zeros([120, 160, 3], np.uint8)
    poses = np.array([[[0, 100, 2000], [50, 0, 2000]]], np.float32)
    viz.update(frame=frame, poses=poses, camera=deltacamera.Camera.from_fov(55, frame.shape[:2]))


def simulate_close(viz):
    # What the visualizer process does when the user closes the window
    viz.window_closed_value.value = 1


def fail(message):
    print(f"FAIL: {message}", flush=True)
    os._exit(3)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        scenario()
        sys.exit(0)
    r = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "child"],
        timeout=300, capture_output=True, text=True,
    )
    sys.stdout.write(r.stdout[-2000:])
    sys.stderr.write(r.stderr[-1500:])
    ok = r.returncode == 0 and "OK: all window-close scenarios passed" in r.stdout
    print("PASS" if ok else f"FAIL (exit code {r.returncode})")
    sys.exit(0 if ok else 1)
