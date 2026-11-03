import atexit
import ctypes
import dataclasses
import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
import traceback
import weakref
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Optional, TYPE_CHECKING

import deltacamera
import numpy as np
import poseviz.colors
import poseviz.draw2d
import poseviz.view_info
import simplepyutils as spu
from poseviz import messages
from poseviz.errors import VisualizerError, WindowClosed
from poseviz.shared_ring_buffer import SharedRingBuffer

logger = logging.getLogger(__name__)

# The undistortion waiter drops individually failing frames, but this many in
# a row while a sequence output is active means the output is silently losing
# frames, which must be surfaced to the caller.
CONSECUTIVE_DROPS_FATAL = 10

if TYPE_CHECKING:
    from poseviz import ViewInfo
else:
    from poseviz.view_info import ViewInfo

# Use spawn context to avoid CUDA fork issues (CUDA initialized in parent breaks forked children)
_mp_ctx = mp.get_context("spawn")

try:
    import torch.multiprocessing  # registers CUDA IPC pickle reducers
except ImportError:
    pass


class PoseViz(AbstractContextManager):
    def __init__(
        self,
        joint_names=None,
        joint_edges=None,
        camera_type="free",
        n_views=1,
        world_up=(0, -1, 0),
        ground_plane_height=-1000,
        downscale=None,
        downscale_main=None,
        viz_fps=100,
        queue_size=64,
        draw_detections=True,
        multicolor_detections=False,
        snap_to_cam_on_scene_change=True,
        high_quality=True,
        draw_2d_pose=False,
        show_camera_wireframe=True,
        show_field_of_view=True,
        mesh_opacity=1.0,
        resolution=(1280, 720),
        render_resolution=None,  # If set, renders at this resolution (can be larger than display)
        use_virtual_display=False,
        show_virtual_display=True,
        show_ground_plane=True,
        paused=False,
        camera_view_padding=0.2,
        body_model_faces=None,
        show_image=True,
        image_plane_distance=1000,
        out_video_path=None,
        out_fps=None,
        audio_path=None,
        max_pixels_per_frame=1920 * 1080,
        flying_mode="camera",
        headless=None,
        gpu_encode=None,
        fullscreen=False,
        gpu_frames=False,
        egl_device_index=None,
        latest_only=False,
        on_close=None,
    ):
        """The main class that creates a visualizer process, and provides an interface to update
        the visualization state.
        This class supports the Python **context manager** protocol to close the visualization at
        the end.

        Error handling: failures in the visualizer process that make a requested output
        impossible (starting/writing/finalizing the output video, saving the camera
        trajectory) are raised in the caller's process as ``poseviz.VisualizerError`` at
        the next API call (``update``, ``new_sequence_output``,
        ``finalize_sequence_output`` or ``close``), carrying the visualizer-side
        traceback. Purely visual per-frame hiccups do not raise; they are only logged
        (and escalate to an error only if they persist while a sequence output is
        active). If no output is requested, visualization stays best-effort and nothing
        raises except a failure of the visualizer process itself.

        Closing the window (close button or ESC): by default, inside a ``with`` block,
        the next API call raises ``poseviz.WindowClosed`` and the block ends; the
        program continues after it, and the buffered updates and the output video are
        finalized as usual. Without a ``with`` block, closing only hides the window, and
        the visualizer keeps consuming updates (and writing the output video, if any);
        ``window_closed`` tells the producer that it happened. ``on_close`` overrides
        this default.

        Args:
            joint_names (iterable of strings): Names of the human body joints that will be
                visualized. Left joints must start with 'l', right joints with 'r', mid-body joints
                with something else. Currently only the first character is inspected in each joint
                name, to color the left, right and middle part of the stick figure differently.
            joint_edges (iterable of int pairs): joint index pairs, describing the
                bone-connectivity of the stick  figure.
            camera_type (string): One of 'original', 'free' or 'bird' (experimental). 'original'
                forces the  view-camera (i.e. from which we see the visualization) to stay or move
                where the displayed camera  goes, typically so that we can see the scene through the
                recording camera from which the video was  recorded. 'free' means that the
                view-camera is free to be moved around by the user. 'bird' (  experimental) tries to
                automatically move to a nice location to be able to see both the person and  the
                recording camera from a third-person perspective.
            n_views (int): Initial number of camera views to allocate. The actual count
                adjusts dynamically based on how many ViewInfos are passed to
                ``update_multiview``. Shared-memory frame buffers are only allocated
                for the initial count; frames of views beyond it are transferred
                through the message queue, which is slower, so pass the maximum
                expected view count here for best performance.
            world_up (3-vector): The up vector in the world coordinate system in
                which the poses will be specified.
            ground_plane_height (float): The vertical position of the ground plane in the world
                coordinate system, along the up-vector.
            downscale (int): Image downscaling factor for non-main cameras. Defaults to 4.
            downscale_main (int): Image downscaling factor for the main camera. Falls back
                to ``downscale`` if set, otherwise 1 when ``high_quality`` is True or
                2 when False.
            viz_fps (int): Target frames-per-second of the visualization. If the updates come
                faster than  this, the visualizer will block and wait, to ensure that
                visualization does not
                happen faster than this FPS. Of course, if the speed of updates do not deliver this
                fps, the visualization will also be slower.
            queue_size (int): Size of the internal queue used to communicate with the
                visualizer process.
            draw_detections (bool): Whether to draw detection boxes on the images.
            multicolor_detections (bool): Whether to color each detection box with a different
            color.
                This is useful when tracking people with consistent person IDs, and has no effect
                if `draw_detections` is False.
            snap_to_cam_on_scene_change (bool): Whether to reinitialize the view camera to the
                original camera on each change of sequence (through a call to
                ```viz.reinit_camera_view()```).
            high_quality (bool): Whether to use high-resolution spheres and tubes for the
                skeletons (set to False for better speed).
            draw_2d_pose (bool): Whether to draw the 2D skeleton on the displayed camera image.
            show_camera_wireframe (bool): Whether to visualize each camera as a pyramid-like
            wireframe object.
            show_field_of_view (bool): Whether to visualize an extended pyramid shape indicating the
             field of view of the cameras. Recommended to turn off in multi-camera
                setups, as otherwise the visualization can get crowded.
            mesh_opacity (float): Opacity of the body meshes in (0, 1]. Below 1 the meshes
                are drawn translucent (alpha-blended, faces sorted back to front per frame,
                with the wireframe edges blended in the same pass).
            resolution ((int, int)): The resolution of the visualization window (width,
                height) pair.
            render_resolution ((int, int)): The resolution to render at, which can be larger
                than the window for high-resolution video output. If None, matches
                ``resolution``.
            use_virtual_display (bool): Whether to use a virtual display for visualization.
                There may be two reasons to do this. First, to allow higher-resolution visualization
                than the screen resolution. Windows that are larger than the display screen can be
                difficult to create under certain GUI managers like GNOME. Second, this can be a
                way to do off-screen rendering.
            show_virtual_display (bool): Whether to show the virtual display or to hide it (
                off-screen rendering). This has no effect if ```use_virtual_display``` is False.
            show_ground_plane (bool): Whether to visualize a checkerboard ground plane.
            paused (bool): Whether to start the visualization in paused state.
            camera_view_padding (float): When viewing the scence from a visualized camera position,
                it is often useful to also see beyond the edges of the video frame. The
                ```camera_view_padding```
                value adjusts what fraction of the frame size is applied as padding around it.
                Example with [```camera_view_padding=0```](/poseviz/images/padding_0.jpg) and [
                ```camera_view_padding=0.2```](/poseviz/images/padding_0.2.jpg)
            body_model_faces: Face array for the body mesh model (e.g., SMPL), shape (F, 3).
                If None, mesh visualization is disabled.
            show_image (bool): Whether to show the camera image as a textured quad in the
                3D scene.
            image_plane_distance (float): Distance in mm from the camera origin at which the
                image quad is placed.
            out_video_path: Path where the output video should be generated. (It can also be started
                later with ```new_sequence_output```). If None, no video will be generated for now.
            out_fps: 'frames per second' setting of the output video to be generated.
            audio_path: Path to the audio source file, which may also be a video file whose audio
                will be copied over to the output video.
            max_pixels_per_frame (int): Maximum number of pixels per frame for shared memory
                ring buffer allocation. Only used when ``gpu_frames`` is False.
            flying_mode (str): Controls arrow-key flying direction. ``'camera'``: forward/back
                follow the camera's look direction (tilted down = fly down).
                ``'horizontal'``: forward/back stay in the horizontal plane regardless of
                where the camera is looking.
            headless: Whether to render without a visible window. If None (default),
                auto-detected from the environment: on Linux, headless if neither DISPLAY
                nor WAYLAND_DISPLAY is set, otherwise windowed; on macOS and Windows,
                windowed. Headless rendering uses a
                standalone EGL context (no display server needed; works regardless of
                DISPLAY, and on hybrid-GPU machines it targets the NVIDIA card), with
                an invisible window as fallback if EGL is unavailable.
            gpu_encode (bool or None): Whether to encode the output video zero-copy from
                the rendered GL texture with NVENC. None (default) does so when possible
                (the OpenGL context is on an NVIDIA GPU and framepump has the needed
                NVENC backend; headless EGL rendering needs ``framepump[cuda]``)
                and otherwise reads the frames back and encodes them with
                ``framepump.VideoWriter``, logging why. True insists on the zero-copy
                path: starting a video output raises an error that lists the remedies
                if it cannot work (e.g. windowed mode on hybrid-GPU machines, where the
                display server runs on the integrated GPU). False always uses
                ``framepump.VideoWriter`` with CPU encoding.
            fullscreen (bool): Whether to start the window in fullscreen mode.
            gpu_frames (bool): Whether frames are GPU tensors instead of NumPy arrays.
                Accepts PyTorch CUDA tensors or any DLPack-compatible object (CuPy, JAX,
                etc.). Must be set at init time as it determines the frame transfer
                mechanism (CUDA IPC instead of shared memory ring buffers).
                Enables GPU-side image downscaling and undistortion.
            egl_device_index (int): EGL device index to use for the headless GL
                context. If None (default), the default EGL device is used, except
                that unless ``gpu_encode`` is False the devices are searched for an
                NVIDIA GPU.
                Only relevant in headless mode.
            latest_only (bool): For live streams. When the visualizer falls behind, it
                shows only the newest of the queued scene updates and skips the older
                ones (other messages keep their order), and it shows a new update as soon
                as it arrives instead of at the next ``viz_fps`` tick. Skipped updates
                are also missing from the output video. Combine with a small
                ``queue_size``, so that updates cannot pile up before the visualizer.
            on_close (str or None): What closing the window means for the producer.
                ``"exit"``: API calls raise ``poseviz.WindowClosed`` (a BaseException),
                which ends the ``with`` block of this PoseViz without an error.
                ``"hide"``: the window disappears, everything else continues.
                None (default): ``"exit"`` inside a ``with`` block, ``"hide"`` otherwise.
                Use ``"hide"`` in a ``with`` block when, e.g., a batch job must finish
                its output even if the user stops watching.
        """
        if on_close not in (None, "exit", "hide"):
            raise ValueError(f"on_close must be None, 'exit' or 'hide', not {on_close!r}")

        if headless is None:
            # DISPLAY/WAYLAND_DISPLAY only mean something on Linux; macOS and Windows
            # sessions draw windows without them (and never set them)
            headless = sys.platform.startswith('linux') and not (
                os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')
            )

        self.gpu_frames = gpu_frames
        self._closed = False
        self._warned_extra_views = False
        queue_size_post = 6
        queue_size_waiter = queue_size
        self.q_messages_pre = queue.Queue(queue_size_waiter)
        self.q_messages_post = _mp_ctx.JoinableQueue(queue_size_post)
        # Out-of-band resume signal: a Resume message would queue up behind
        # buffered UpdateScene messages that a paused renderer will not consume.
        self.resume_value = _mp_ctx.Value("i", 0)
        # Set by the visualizer when the user closes the window.
        self.window_closed_value = _mp_ctx.Value("i", 0)
        self._on_close = on_close
        self._in_context = False

        # Fault/report channel from the visualizer process: Fault messages are
        # raised as VisualizerError at the next API call, SequenceReports are
        # collected and returned by close(). See the class docstring.
        self.q_faults = _mp_ctx.Queue()
        self._pending_faults = []
        self._sequence_reports = []
        # Mutable holder so the waiter thread sees sequence-output state changes
        self._output_active = [False]

        if gpu_frames:
            self.frame_rings = []
        else:
            n_threads_undist = 12
            queue_size_undist = min(max(16, n_views), 2 * n_views)
            self.undistort_pool = spu.ThrottledPool(
                n_threads_undist, use_threads=True, task_buffer_size=queue_size_undist
            )
            # Slots that can be in flight at once: undistort task buffer, waiter
            # queue, the message in the waiter's hand, post queue, the renderer's
            # pending message and the one it currently displays.
            self.ringbuffer_size = (
                queue_size_undist + queue_size_waiter + queue_size_post + 4
            )
            self.frame_rings = [
                SharedRingBuffer(self.ringbuffer_size, max_pixels_per_frame * 3, np.uint8)
                for _ in range(n_views)
            ]
            self.ring_index = 0

        # Interpreter-exit guard: if the (daemon) visualizer process dies
        # while the parent still has unflushed frames in q_messages_post, the
        # mp.Queue feeder thread can never finish (the parent's own read fd
        # keeps the pipe open, so no EPIPE) and multiprocessing's exit
        # finalizer joins that feeder WITHOUT a timeout -> the parent would
        # hang forever at exit (typically when a fault was raised mid-update,
        # so close() was never reached). Cancelling the feeder join at exit is
        # always safe here: by that point either close() drained everything
        # (cancel is a no-op) or the data could never be delivered anyway.
        atexit.register(_cancel_queue_join_at_exit, weakref.ref(self))

        self.posedata_waiter_thread = threading.Thread(
            target=main_posedata_waiter,
            args=(
                self.q_messages_pre,
                self.q_messages_post,
                self._pending_faults,
                self._output_active,
                weakref.ref(self),
            ),
            daemon=True,
        )
        self.posedata_waiter_thread.start()

        self.downscale_main = downscale_main or downscale or (1 if high_quality else 2)
        self.downscale = downscale or 4
        self.snap_to_cam_on_scene_change = snap_to_cam_on_scene_change
        self.main_cam_value = _mp_ctx.Value("i", 0)

        self.visualizer_process = _mp_ctx.Process(
            target=_main_visualize,
            args=(
                self.q_messages_post,
                self.q_faults,
                joint_names,
                joint_edges,
                camera_type,
                n_views,
                world_up,
                ground_plane_height,
                viz_fps,
                draw_detections,
                multicolor_detections,
                snap_to_cam_on_scene_change,
                high_quality,
                draw_2d_pose,
                show_camera_wireframe,
                show_field_of_view,
                mesh_opacity,
                resolution,
                render_resolution,  # None means "match display resolution"
                use_virtual_display,
                show_virtual_display,
                show_ground_plane,
                self.main_cam_value,
                camera_view_padding,
                body_model_faces,
                show_image,
                image_plane_distance,
                self.frame_rings,
                flying_mode,
                headless,
                gpu_encode,
                fullscreen,
                paused,
                self.resume_value,
                egl_device_index,
                latest_only,
                self.window_closed_value,
            ),
            daemon=True,
        )
        self.visualizer_process.start()

        # NOTE: The >1080p workaround below shouldn't be needed since
        # the GL renderer handles window sizing properly via GLFW.
        # if resolution[1] > 1080:
        #     input("Move the window to be partially outside the screen, then press Enter...")
        #     os.system(
        #         "/usr/bin/xdotool search --name ^PoseViz$"
        #         f" windowsize {resolution[0]} {resolution[1]}"
        #     )

        if out_video_path is not None:
            self.new_sequence_output(out_video_path, out_fps, audio_source_path=audio_path)

    @property
    def window_closed(self) -> bool:
        """Whether the user has closed the visualizer window (close button or ESC)."""
        return bool(self.window_closed_value.value)

    def __enter__(self):
        """Context manager protocol. Inside the block, closing the window ends the block
        (unless ``on_close="hide"``)."""
        self._in_context = True
        return self

    def update(
        self,
        frame: np.ndarray,
        boxes=(),
        poses=(),
        camera: Optional[deltacamera.Camera] = None,
        poses_true=(),
        poses_alt=(),
        vertices=(),
        vertices_true=(),
        vertices_alt=(),
        viz_camera=None,
        viz_imshape=None,
        block=True,
        uncerts=None,
        uncerts_alt=None,
    ):
        """Update the visualization for a new timestep, assuming a single-camera setup.

        Args:
            frame (uint8): RGB image frame [H, W, 3], the image to be displayed on the camera.
            boxes (seq of np.ndarray): bounding boxes of the persons
            poses (seq of np.ndarray): the world
            camera (poseviz.Camera):
            poses_true (seq of np.ndarray):
            poses_alt (seq of np.ndarray):
            block (bool): decides what to do if the buffer queue is full because the visualizer
              is slower than the update calls. If true, the thread will block (wait). If false,
              the current update call is ignored (frame dropping).
        """
        if boxes is None or len(boxes) == 0:
            boxes = np.zeros((0, 4), np.float32)

        if uncerts is not None:
            vertices = [
                np.concatenate([v, uncert[..., np.newaxis]], axis=-1)
                for v, uncert in zip(vertices, uncerts)
            ]
        if uncerts_alt is not None:
            vertices_alt = [
                np.concatenate([v, uncert[..., np.newaxis]], axis=-1)
                for v, uncert in zip(vertices_alt, uncerts_alt)
            ]

        viewinfo = ViewInfo(
            frame,
            boxes,
            poses,
            camera,
            poses_true,
            poses_alt,
            vertices,
            vertices_true,
            vertices_alt,
        )
        self.update_multiview([viewinfo], viz_camera, viz_imshape, block=block)

    def update_multiview(
        self,
        view_infos: Sequence[ViewInfo],
        viz_camera: Optional[deltacamera.Camera] = None,
        viz_imshape=None,
        block: bool = True,
    ):
        """Update the visualization for a new timestep, with multi-view data.

        Args:
            view_infos: The view information for each view.
            viz_camera: The camera to be used for the visualization.
            viz_imshape: The shape of the image of the visualization camera.
            block: decides what to do if the buffer queue is full because the visualizer
              is slower than the update calls. If true, the thread will block (wait). If false,
              the current update call is ignored (frame dropping).
        """

        if len(view_infos) == 0:
            raise ValueError("view_infos must not be empty.")

        self._check_faults()

        # Check if we can enqueue before doing any work (non-blocking mode)
        if not block and self.q_messages_pre.full():
            return

        # Shallow-copy the container and each ViewInfo: the pipeline replaces
        # fields (frame, boxes, camera), which must not mutate the caller's data.
        view_infos = [dataclasses.replace(v) for v in view_infos]

        for i in range(len(view_infos)):
            if view_infos[i].frame is not None and view_infos[i].camera is None:
                raise ValueError(
                    f"View {i} has a frame but no camera. A camera is required to "
                    f"display a video frame."
                )
            if view_infos[i].boxes is None or len(view_infos[i].boxes) == 0:
                view_infos[i].boxes = np.zeros((0, 4), np.float32)

            d = (
                self.downscale_main
                if i == self.main_cam_value.value
                else self.downscale
            )
            if self.gpu_frames:
                if view_infos[i].frame is not None:
                    view_infos[i] = _ImmediateResult(
                        poseviz.view_info.gpu_downscale_and_undistort(view_infos[i], d)
                    )
                else:
                    view_infos[i] = _ImmediateResult(view_infos[i])
            else:
                if view_infos[i].frame is not None:
                    new_imshape = poseviz.draw2d.rounded_int_tuple(
                        np.array(view_infos[i].frame.shape[:2], np.float32) / d
                    )
                    n_pixels = new_imshape[0] * new_imshape[1]
                    if i < len(self.frame_rings):
                        max_pixels = self.frame_rings[i].max_elems // 3
                        if n_pixels > max_pixels:
                            raise ValueError(
                                f'Downscaled frame ({new_imshape[1]}x{new_imshape[0]} = '
                                f'{n_pixels} pixels) exceeds max_pixels_per_frame '
                                f'({max_pixels}). Pass a larger max_pixels_per_frame to '
                                f'PoseViz or increase the downscale factor.'
                            )
                        dst = self.frame_rings[i].get_slot(
                            self.ring_index, (new_imshape[0], new_imshape[1], 3)
                        )
                        ring_index = self.ring_index
                    else:
                        # Views beyond the preallocated ring buffers: fall back to
                        # sending the frame through the queue (slower, but works).
                        if not self._warned_extra_views:
                            logger.warning(
                                f"More views ({len(view_infos)}) than preallocated "
                                f"ring buffers ({len(self.frame_rings)}); extra views "
                                f"are sent without shared memory, which is slower. "
                                f"Pass a larger n_views to PoseViz for best "
                                f"performance."
                            )
                            self._warned_extra_views = True
                        dst = np.empty((new_imshape[0], new_imshape[1], 3), np.uint8)
                        ring_index = None
                    view_infos[i] = self.undistort_pool.apply_async(
                        poseviz.view_info.downscale_and_undistort_view_info,
                        (view_infos[i], dst, ring_index),
                    )
                else:
                    view_infos[i] = self.undistort_pool.apply_async(
                        lambda x: x, (view_infos[i],)
                    )
        if not self.gpu_frames:
            self.ring_index = (self.ring_index + 1) % self.ringbuffer_size

        self._put_pre(
            messages.UpdateScene(
                view_infos=view_infos, viz_camera=viz_camera, viz_imshape=viz_imshape
            )
        )

    def reinit_camera_view(self):
        """Waits until the current sequence has finished visualizing, then notifies PoseViz that
        a new sequence is now being visualized, so the view camera may need to be
        reinitialized.
        """
        self._put_pre(messages.ReinitCameraView())

    def pause(self):
        """Pauses the visualization once the already-buffered updates have been displayed."""
        self._put_pre(messages.Pause())

    def resume(self):
        """Resumes a paused visualization.

        This is signaled out-of-band (not through the message queue), because a paused
        visualizer does not consume buffered scene updates, which would make a queued
        resume message unreachable. Consequently, calling resume() while nothing is
        paused (and no pause is pending) cancels the next pause.
        """
        self.resume_value.value = 1

    def new_sequence_output(
        self,
        new_video_path: Optional[str] = None,
        fps: Optional[int] = None,
        new_camera_trajectory_path: Optional[str] = None,
        audio_source_path: Optional[str] = None,
    ):
        """Waits until the buffered information is visualized and then starts a new output video
        for the upcoming timesteps.

        Args:
            new_video_path: Path where the new video should be generated.
            fps: 'frames per second' setting of the new video to be generated
            new_camera_trajectory_path: Path where the camera trajectory should be saved.
        """
        self._check_faults()
        if new_video_path is not None or new_camera_trajectory_path is not None:
            self._output_active[0] = True
            self._put_pre(
                messages.StartSequence(
                    video_path=new_video_path,
                    fps=fps if fps is not None else 30,
                    camera_trajectory_path=new_camera_trajectory_path,
                    audio_source_path=audio_source_path,
                )
            )

    def finalize_sequence_output(self):
        """Notifies PoseViz that the current sequence is finished and the output video should be
        finalized.

        The finalization happens asynchronously, once the visualizer has consumed the
        buffered updates; errors from it are raised at a subsequent API call, at the
        latest in close().
        """
        self._check_faults()
        self._output_active[0] = False
        self._put_pre(messages.EndSequence())

    def close(self, raise_on_error=True):
        """Closes the visualization process and window.

        Waits until all buffered updates have been displayed (and written to the output
        video, if any). Idempotent, and robust to the visualizer process having died.

        Args:
            raise_on_error: Whether to raise a pending ``VisualizerError`` (e.g., a
                failed video output) after the shutdown has completed. The context
                manager exit passes False when the body already raised, so that the
                original exception is not masked.

        Returns:
            The list of ``poseviz.SequenceReport`` objects, one per output sequence of
            this session (video path, number of frames written, error if any).
        """
        if self._closed:
            return list(self._sequence_reports)
        self._closed = True

        if not self.gpu_frames:
            self.undistort_pool.finish()

        # A paused visualizer does not consume messages, so it would never see Quit.
        self.resume_value.value = 1

        while True:
            if not self.visualizer_process.is_alive():
                logger.error(
                    "Visualizer process is not running; skipping graceful shutdown."
                )
                try:
                    # Let an idle waiter thread exit; if the queue is full, the
                    # daemon waiter thread is simply abandoned.
                    self.q_messages_pre.put_nowait(messages.Quit())
                except queue.Full:
                    pass
                break
            try:
                self.q_messages_pre.put(messages.Quit(), timeout=1.0)
                break
            except queue.Full:
                continue

        self.visualizer_process.join()
        self.posedata_waiter_thread.join(timeout=5.0)
        # The child is gone: nothing can consume q_messages_post anymore. If it
        # exited cleanly the queue is empty and this is a no-op; if it crashed,
        # this prevents the feeder-join deadlock at interpreter exit.
        self.q_messages_post.cancel_join_thread()

        self._drain_fault_queue(timeout=0.25)
        exitcode = self.visualizer_process.exitcode
        if exitcode not in (0, None) and not self._pending_faults:
            self._pending_faults.append(
                messages.Fault(
                    seq_index=None,
                    context="visualizer process terminated unexpectedly",
                    error_type="ProcessDeath",
                    error_message=f"exit code {exitcode}",
                )
            )
        if raise_on_error and self._pending_faults:
            raise _fault_to_error(self._pending_faults.pop(0))
        return list(self._sequence_reports)

    def _put_pre(self, msg, block=True):
        """Enqueue a message for the visualizer, without ever blocking forever.

        A plain blocking put could hang indefinitely when the visualizer
        process has died (the waiter thread stops forwarding and the queue
        stays full). Instead: wait in 1-second slices, and between slices
        surface any pending fault / detect child death as a VisualizerError.
        """
        while True:
            self._check_faults()
            if not self.visualizer_process.is_alive():
                self._drain_fault_queue(timeout=0.25)
                if not self._pending_faults:
                    self._pending_faults.append(
                        messages.Fault(
                            seq_index=None,
                            context="visualizer process terminated unexpectedly",
                            error_type="ProcessDeath",
                            error_message=f"exit code {self.visualizer_process.exitcode}",
                        )
                    )
                raise _fault_to_error(self._pending_faults.pop(0))
            try:
                self.q_messages_pre.put(msg, timeout=1.0)
                return
            except queue.Full:
                if not block:
                    return
                continue

    def _check_faults(self):
        """Raise a VisualizerError if the visualizer has reported a failure, or
        WindowClosed if the window was closed and that should end the visualization.

        Each fault is raised exactly once; sequence reports are only collected.
        """
        if self.window_closed and self._on_close_mode() == "exit":
            raise WindowClosed(self)
        self._drain_fault_queue()
        if self._pending_faults:
            raise _fault_to_error(self._pending_faults.pop(0))

    def _drain_fault_queue(self, timeout=0.0):
        while True:
            try:
                if timeout:
                    item = self.q_faults.get(timeout=timeout)
                else:
                    item = self.q_faults.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, messages.SequenceReport):
                self._sequence_reports.append(item)
            else:
                self._pending_faults.append(item)

    def _on_close_mode(self):
        if self._on_close is not None:
            return self._on_close
        return "exit" if self._in_context else "hide"

    def __exit__(self, _exc_type, exc_val, _exc_tb):
        """Context manager protocol.

        Suppresses the WindowClosed of this PoseViz (not that of another one), so that
        the program continues after the block. A window close is a normal end, so
        pending errors (e.g. a failed video output) are still raised then.
        """
        self._in_context = False
        own_window_closed = isinstance(exc_val, WindowClosed) and exc_val.viz is self
        self.close(raise_on_error=_exc_type is None or own_window_closed)
        return own_window_closed


class _ImmediateResult:
    """Wraps a pre-computed value to match AsyncResult.get() interface."""

    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


def _cancel_queue_join_at_exit(viz_ref):
    viz = viz_ref()
    if viz is not None:
        try:
            viz.q_messages_post.cancel_join_thread()
        except Exception:
            pass


def _main_visualize_gl(q_messages, q_faults, *args, **kwargs):
    _terminate_on_parent_death()
    try:
        from poseviz.gl.renderer import PoseVizGLSide

        viz = PoseVizGLSide(q_messages, q_faults, *args, **kwargs)
        viz.run_loop()
    except Exception as e:
        # Report process-fatal failures to the producer before dying, so that
        # it can raise instead of silently losing the visualization.
        try:
            q_faults.put(
                messages.Fault(
                    seq_index=None,
                    context="running the visualizer process",
                    error_type=type(e).__name__,
                    error_message=str(e),
                    traceback_str=traceback.format_exc(),
                )
            )
        finally:
            raise


_main_visualize = _main_visualize_gl


def _fault_to_error(fault):
    msg = (
        f"Error in the visualizer process ({fault.context}): "
        f"{fault.error_type}: {fault.error_message}"
    )
    if fault.traceback_str:
        msg += f"\n--- Visualizer process traceback ---\n{fault.traceback_str.rstrip()}"
    return VisualizerError(msg)


def _terminate_on_parent_death():
    # Make sure the visualizer process is terminated when the parent process dies, for whatever reason
    if sys.platform.startswith("linux"):
        prctl = ctypes.CDLL("libc.so.6").prctl
        PR_SET_PDEATHSIG = 1
        prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    else:
        # No PR_SET_PDEATHSIG outside Linux (e.g. macOS): watch for the parent to be
        # gone (the process gets re-parented) and terminate then.
        parent_pid = os.getppid()

        def watch_parent():
            while os.getppid() == parent_pid:
                time.sleep(0.5)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=watch_parent, daemon=True).start()

    # ignore sigterm and sigint
    # without this, a single CTRL+C leaves the process hanging
    # signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def main_posedata_waiter(q_posedata_pre, q_posedata_post, fault_sink, output_active, viz_ref=None):
    import time

    def put_post(msg):
        """Forward to the visualizer; give up if the visualizer process died
        (a plain blocking put would wedge this thread forever on a full queue).
        Returns False if the message was abandoned."""
        while True:
            try:
                q_posedata_post.put(msg, timeout=1.0)
                return True
            except queue.Full:
                viz = viz_ref() if viz_ref is not None else None
                if viz is not None and not viz.visualizer_process.is_alive():
                    return False
                continue
    _t_get = 0.0
    _t_resolve = 0.0
    _t_put = 0.0
    _t_count = 0
    _t_last = time.perf_counter()
    consec_drops = 0
    drops_reported = False

    while True:
        t0 = time.perf_counter()
        msg = q_posedata_pre.get()
        t1 = time.perf_counter()
        if isinstance(msg, messages.UpdateScene):
            try:
                msg.view_infos = [v.get() for v in msg.view_infos]
            except Exception as e:
                # An exception in an undistort worker must not kill this thread:
                # that would silently stall the whole pipeline. Drop the frame.
                # But persistent drops while an output is being written mean the
                # output is silently missing frames: escalate to the producer.
                logger.exception("Error while preparing a frame update; dropping it.")
                consec_drops += 1
                if (
                    consec_drops >= CONSECUTIVE_DROPS_FATAL
                    and not drops_reported
                    and output_active[0]
                ):
                    drops_reported = True
                    fault_sink.append(
                        messages.Fault(
                            seq_index=None,
                            context=f"{consec_drops} consecutive frame updates "
                            f"dropped while a sequence output is active",
                            error_type=type(e).__name__,
                            error_message=str(e),
                            traceback_str=traceback.format_exc(),
                        )
                    )
                q_posedata_pre.task_done()
                continue
            consec_drops = 0
            drops_reported = False
        t2 = time.perf_counter()
        if not put_post(msg):
            q_posedata_pre.task_done()
            return
        t3 = time.perf_counter()
        q_posedata_pre.task_done()

        if isinstance(msg, messages.UpdateScene):
            _t_get += t1 - t0
            _t_resolve += t2 - t1
            _t_put += t3 - t2
            _t_count += 1
            if t3 - _t_last >= 0.5 and _t_count > 0:
                n = _t_count
                logger.debug(
                    f"[waiter] get={_t_get/n*1000:.1f}ms "
                    f"resolve={_t_resolve/n*1000:.1f}ms "
                    f"put={_t_put/n*1000:.1f}ms "
                    f"total={(_t_get+_t_resolve+_t_put)/n*1000:.1f}ms "
                    f"n={n} ({n/(t3-_t_last):.0f}fps)"
                )
                _t_get = _t_resolve = _t_put = 0.0
                _t_count = 0
                _t_last = t3

        if isinstance(msg, messages.Quit):
            return
