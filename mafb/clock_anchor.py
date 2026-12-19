"""Print this process's clock anchor as a shell export line.

Run it once in a shell, before starting the runner, the fault proxies and
faults/process_stop.py from that shell, so they all write timestamps on one timeline
(see mafb/inference/clock.py):

    eval "$(python -m mafb.clock_anchor)"
"""

from mafb.inference import clock

if __name__ == "__main__":
    print(f"export {clock.ENV}={clock.anchor_string()}")
