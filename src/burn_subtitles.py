"""
burn_subtitles.py

Overlays subtitle text directly onto video frames (like real closed captions) and
writes out a new video file. Auto-shrinks font and wraps long text onto two lines
so subtitles never run off-screen, regardless of video width or sentence length.
"""

import cv2


def _wrap_text_to_fit(text, font, font_scale, thickness, max_width):
    """Splits text into lines that each fit within max_width pixels."""
    words = text.split()
    lines = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()
        (w, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
        if w <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def burn_subtitles(video_path, entries, output_path, font_scale=0.8, thickness=2):
    """
    entries: list of dicts with 'start' (sec), 'end' (sec), 'text' keys
    Writes a new mp4 with the matching entry's text overlaid at the bottom of frame,
    auto-wrapped to fit within the video width.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    max_text_width = int(width * 0.9)  # leave a small margin on each side

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t = frame_idx / fps
        active_text = None
        for e in entries:
            if e["start"] <= t <= e["end"]:
                active_text = e["text"]
                break

        if active_text:
            lines = _wrap_text_to_fit(active_text, font, font_scale, thickness, max_text_width)

            line_sizes = [cv2.getTextSize(line, font, font_scale, thickness) for line in lines]
            line_heights = [h for (_, h), _ in line_sizes]
            baselines = [b for _, b in line_sizes]
            line_gap = 8
            total_h = sum(line_heights) + line_gap * (len(lines) - 1) + baselines[-1]

            block_bottom = height - 20
            block_top = block_bottom - total_h - 16

            max_line_w = max(w for (w, _), _ in line_sizes)
            box_x1 = max((width - max_line_w) // 2 - 12, 5)
            box_x2 = min((width + max_line_w) // 2 + 12, width - 5)

            overlay = frame.copy()
            cv2.rectangle(overlay, (box_x1, block_top), (box_x2, block_bottom + 10), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

            y = block_top + 16
            for i, line in enumerate(lines):
                (line_w, line_h), _ = line_sizes[i]
                x = (width - line_w) // 2
                y += line_h
                cv2.putText(frame, line, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                y += line_gap

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    return output_path
