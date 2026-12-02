"""Checks the test-video generator itself. If these fail, the reader tests mean nothing."""

import numpy as np

import videogen as vg


def test_round_trip_keeps_every_frame_and_the_luma(tmp_path):
    luma = vg.luma_frames(np.arange(40))
    path = vg.write_video(tmp_path / "clip.mp4", luma)
    _, _, decoded = vg.decode_luma(path)
    assert decoded.shape == luma.shape and decoded.dtype == np.uint8
    error = np.abs(decoded.astype(int) - luma.astype(int))
    assert error.mean() < 3.0  # lossy codec; no range stretch


def test_timestamps_are_preserved(tmp_path):
    slots = np.arange(40)
    path = vg.write_video(tmp_path / "clip.mp4", vg.luma_frames(slots))
    t, _, _ = vg.decode_luma(path)
    np.testing.assert_allclose(t - t[0], slots / vg.FS, atol=1e-4)


def test_gaps_in_timestamps_survive(tmp_path):
    slots = np.setdiff1d(np.arange(40), [7, 8, 20])
    path = vg.write_video(tmp_path / "gappy.mp4", vg.luma_frames(slots), slots=slots)
    t, _, decoded = vg.decode_luma(path)
    assert len(decoded) == len(slots)
    np.testing.assert_allclose(t - t[0], (slots - slots[0]) / vg.FS, atol=1e-4)


def test_keyframes_follow_the_gop(tmp_path):
    path = vg.write_video(tmp_path / "clip.mp4", vg.luma_frames(np.arange(40)), gop=10)
    _, key, _ = vg.decode_luma(path)
    index = np.flatnonzero(key)
    assert index[0] == 0
    assert np.median(np.diff(index)) == 10