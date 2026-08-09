"""
subtitles.py

Converts predicted text (with associated start/end frame or time) into a .srt subtitle
file. For a from-scratch learning project, the simplest approach is chunk-based: split
the input video into fixed-length windows (e.g., 3-second clips, matching GRID's own
clip length), run the model on each window separately, and write one subtitle entry per
window. This sidesteps needing word-level timing out of the CTC output.
"""

import datetime


def seconds_to_srt_timestamp(seconds):
    td = datetime.timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    millis = int((seconds - total_seconds) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(entries, out_path):
    """
    entries: list of dicts, each with keys 'start' (sec), 'end' (sec), 'text'
    """
    with open(out_path, "w") as f:
        for i, entry in enumerate(entries, start=1):
            start_ts = seconds_to_srt_timestamp(entry["start"])
            end_ts = seconds_to_srt_timestamp(entry["end"])
            f.write(f"{i}\n")
            f.write(f"{start_ts} --> {end_ts}\n")
            f.write(f"{entry['text']}\n\n")

    print(f"Subtitles written to {out_path}")
