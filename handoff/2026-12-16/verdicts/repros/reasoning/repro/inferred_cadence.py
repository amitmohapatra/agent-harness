"""Model-free: a cadence the model marks as assumed (inferred=['time']) is never confirmed."""
from trellis.harness import schedules as s
for when in ("0 * * * *", "*/5 * * * *", "0 9 * * 1"):
    print(when, "-> time put to the user:", s._assumed_time(when, {"time"}))
