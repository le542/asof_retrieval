# Point in time retrieval
# (this file marks `retrieval/` as a Python package)

import os

# pyserini.encode builds an OpenAI client at import time (pyserini/encode/_openai.py),
# and newer `openai` versions raise if no key is set. We never call OpenAI; this
# placeholder only lets `import pyserini.search` succeed. Child processes (the
# pyserini indexer in build_index.py) inherit it too.
os.environ.setdefault("OPENAI_API_KEY", "unused")

# Start pyserini's JVM with -Xrs so it leaves Ctrl+C to Python. Without it the JVM's
# own SIGINT handler kills the process immediately, Python's shutdown never runs, and
# the semaphore torch creates for the embedding model is reported as leaked
# ("resource_tracker: There appear to be 1 leaked semaphore objects"). pyserini only
# appends JVM options, so this must run before pyserini is imported, which is why it's here.
try:
    import jnius_config

    if not jnius_config.vm_running:
        jnius_config.add_options("-Xrs")
except ImportError:  # pyjnius comes with pyserini; scripts that don't search work without it
    pass
