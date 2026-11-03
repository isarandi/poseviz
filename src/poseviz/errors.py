class VisualizerError(RuntimeError):
    """An error from the visualizer process, re-raised in the producer process.

    Raised by PoseViz API calls (update, new_sequence_output,
    finalize_sequence_output, close) when the visualizer reports that a
    requested output (video, camera trajectory) cannot be produced, or that the
    visualizer process itself failed. The message contains the original error
    and the visualizer-side traceback.
    """


class WindowClosed(BaseException):
    """The user closed the visualizer window, so the visualization scope ends.

    Raised by PoseViz API calls after the window was closed (close button or
    ESC), when ``on_close`` is ``"exit"``: by default, when the PoseViz is used
    as a context manager. The ``with`` block's ``__exit__`` suppresses it, so
    the program continues after the block.

    It derives from BaseException, like KeyboardInterrupt, so that the
    ``except Exception`` clauses of robust frame loops do not swallow it.
    """

    def __init__(self, viz):
        super().__init__("The PoseViz window was closed.")
        self.viz = viz
