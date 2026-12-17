"""SeqClue for Genexus. The original qpm_dropout_plugin.py entry point remains supported."""
from qpm_dropout_plugin import PLUGIN_AUTHOR, PLUGIN_NAME, main, run_plugin
from seqclue_pipeline import __version__

__author__ = PLUGIN_AUTHOR
__all__ = ["PLUGIN_NAME", "main", "run_plugin", "__version__"]

if __name__ == "__main__":
    import sys
    if (sys.argv[1:] in ([], ["--help"], ["-h"], ["--version"])
            or any(arg.split("=", 1)[0] in {"--csa", "--fleet", "--banks"} for arg in sys.argv[1:])):
        from run_plugin import main as unified_main
        unified_main()
    else:
        main()
