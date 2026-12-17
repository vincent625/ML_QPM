"""SeqClue for Genexus. The original qpm_dropout_plugin.py entry point remains supported."""
from qpm_dropout_plugin import PLUGIN_AUTHOR, PLUGIN_NAME, main, run_plugin

__author__ = PLUGIN_AUTHOR
__all__ = ["PLUGIN_NAME", "main", "run_plugin"]

if __name__ == "__main__":
    import sys
    if any(arg.split("=", 1)[0] in {"--csa", "--fleet"} for arg in sys.argv[1:]):
        from run_plugin import main as unified_main
        unified_main()
    else:
        main()
