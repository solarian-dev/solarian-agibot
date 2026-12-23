"""The robot's ROS 2 side. The only module that imports ``rclpy``.

It runs on the robot's computer, in the environment the robot's SDK sets up:
its ROS 2 and its message packages sourced before ``solarian run-robot``.
Nothing else in the package needs ROS, so the sim and the tests run anywhere.
"""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_node: Any = None
_forked_from_ros = False

#: The deployment key naming the executor that spins this process's node; it
#: is process-wide, like the node, and a capture subprocess reads the same
#: deployment.
DEPLOYMENT_KEY = "agibot_ros_executor"
#: ``single``: rclpy's SingleThreadedExecutor, which rebuilds its wait set in
#: Python on every wake. ``events``: rclpy's experimental EventsExecutor
#: (ROS 2 Jazzy and later), whose wait loop is C++ and only the callbacks
#: Python. Measured on the A3's HDU (2026-12-22) with the arm state, the dual
#: H.265 camera and the audio capture: the same messages for 47 % of a core
#: with ``single``, 18 % with ``events``; the time is GIL time the rest of the
#: robot process waits for.
EXECUTORS = ("single", "events")


def _make_executor() -> Any:
    from solarian.utils.configs import load_deployment_config

    kind = load_deployment_config().get(DEPLOYMENT_KEY) or "single"
    if kind not in EXECUTORS:
        raise ValueError(f"{DEPLOYMENT_KEY}: {kind!r} in the deployment; use one of {', '.join(EXECUTORS)}")
    if kind == "events":
        try:
            from rclpy.experimental import EventsExecutor
        except ImportError:
            raise RuntimeError(
                f"{DEPLOYMENT_KEY}: events needs rclpy's EventsExecutor, from ROS 2 Jazzy on; "
                "this robot's ROS 2 has none, so set it to single"
            ) from None

        return EventsExecutor()
    from rclpy.executors import SingleThreadedExecutor

    return SingleThreadedExecutor()


def _after_fork_in_child() -> None:
    # The child inherits the parent's node but not the thread spinning it, and
    # FastDDS does not start again reliably in a fork: a fresh participant
    # there often never discovers the robot's services.
    global _lock, _node, _forked_from_ros
    _forked_from_ros = _node is not None
    _lock = threading.Lock()
    _node = None


os.register_at_fork(after_in_child=_after_fork_in_child)


def shared_node() -> Any:
    """This process's ROS node, spinning on a daemon thread.

    One per process, so every module that talks to the robot runs as a thread
    of the robot's process. Agibot asks for no more than two new nodes a
    second while the robot balances, because DDS discovery competes with its
    motion controller.

    Make a module's subscriptions, publishers and clients once and keep them
    for the life of the process. With the robot's own DDS profile (shared
    memory), destroying one that has seen traffic blocks for seconds while
    holding the GIL, which freezes every thread, the control loop included.
    """
    global _node
    with _lock:
        if _node is None:
            if _forked_from_ros:
                raise RuntimeError(
                    "This process was forked from one already running ROS 2, where it cannot "
                    "start again reliably. Run the module as a thread: execution: thread in its yaml."
                )
            import rclpy
            from rclpy.signals import SignalHandlerOptions

            if not rclpy.ok():
                # Ctrl-C is Solarian's: with rclpy's handler, ROS shuts down
                # before the modules' disconnect can release the robot.
                rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node(f"solarian_{os.getpid()}")
            executor = _make_executor()
            executor.add_node(node)
            logger.info("Agibot ROS 2 node %s spun by %s", node.get_name(), type(executor).__name__)

            def spin() -> None:
                # With a timeout: the executor holds the node while it waits,
                # and a subscription made from another thread blocks until
                # the wait ends, forever if nothing arrives.
                while rclpy.ok() and not stopping.is_set():
                    executor.spin_once(timeout_sec=0.1)

            stopping = threading.Event()
            spinner = threading.Thread(target=spin, name="ros", daemon=True)
            spinner.start()

            # Still spinning when C++ tears ROS down, the process aborts
            # ("terminate called without an active exception").
            @atexit.register
            def stop_spinning() -> None:
                stopping.set()
                spinner.join(timeout=1.0)

            _node = node
        return _node


def qos(*, reliable: bool, transient_local: bool = False, depth: int = 10) -> Any:
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if transient_local else DurabilityPolicy.VOLATILE,
    )


def now_msg() -> Any:
    return shared_node().get_clock().now().to_msg()


def call(
    client: Any, request: Any, header: Any, attempts: int = 8, timeout_s: float = 0.25, max_timeout_s: float = 2.0
) -> Any:
    """Call a service the way Agibot's examples do, re-sending until answered.

    A request between the robot's computers is sometimes lost, and the
    vendor's answer is to send it again with a fresh stamp. ``header`` is the
    request's header, whose ``stamp`` each attempt renews.

    An answer can also come late: a busy service, such as the X2's audio
    focus, takes seconds. So earlier requests stay pending and the first
    answer to any of them counts, and the wait doubles each attempt up to
    ``max_timeout_s``.
    """
    if not client.wait_for_service(timeout_sec=2.0):
        raise TimeoutError(f"the service {client.srv_name} is not available")
    futures = []
    wait = timeout_s
    try:
        for _ in range(attempts):
            header.stamp = now_msg()
            futures.append(client.call_async(request))
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                for future in futures:
                    if future.done():
                        return future.result()
                time.sleep(0.005)
            wait = min(2 * wait, max_timeout_s)
    finally:
        for future in futures:
            if not future.done():
                client.remove_pending_request(future)
    raise TimeoutError(f"{client.srv_name} did not answer in {attempts} attempts")
