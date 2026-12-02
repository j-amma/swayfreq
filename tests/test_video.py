import warnings

import numpy as np
import pytest

import videogen as vg
from swayfreq import ROI, VideoSource
from swayfreq.io import video as video_module

N = 40
ROI_A = ROI(8, 40, 10, 50)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    luma = vg.luma_frames(np.arange(N))
    vg.write_video(path, luma)
    return path, luma


@pytest.fixture(scope="module")
def reference(clip):
    return vg.decode_luma(clip[0])


def test_info(clip):
    path, _ = clip
    info = VideoSource(path).info
    assert info.path == str(path)
    assert info.codec == "mpeg4"
    assert info.pix_fmt == "yuv420p"
    assert (info.width, info.height) == (64, 48)
    assert info.raw_luma is True
    assert info.declared_frames == N
    assert info.nominal_rate == pytest.approx(20.0, rel=0.1)


def test_whole_frame_equals_the_raw_y_plane(clip, reference):
    path, _ = clip
    t_ref, key_ref, y_ref = reference
    frames = VideoSource(path).read()
    assert frames.values.dtype == np.uint8 and frames.values.shape == (N, 48, 64)
    np.testing.assert_array_equal(frames.values, y_ref)
    np.testing.assert_allclose(frames.time, t_ref)
    np.testing.assert_array_equal(frames.keyframe, key_ref)
    assert frames.roi == ROI(0, 48, 0, 64)


def test_roi_crop(clip, reference):
    path, _ = clip
    frames = VideoSource(path).read(ROI_A)
    assert frames.values.shape == (N, *ROI_A.shape)
    np.testing.assert_array_equal(frames.values, reference[2][(slice(None), *ROI_A.slices)])
    assert frames.roi == ROI_A


def test_roi_may_be_a_sequence(clip):
    path, _ = clip
    assert VideoSource(path).read([8, 40, 10, 50], max_frames=2).roi == ROI_A


def test_decoded_luma_is_close_to_what_was_written(clip):
    path, luma = clip
    frames = VideoSource(path).read()
    assert np.abs(frames.values.astype(int) - luma.astype(int)).mean() < 3.0


def test_raw_path_gives_no_warning(clip):
    path, _ = clip
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        VideoSource(path).read(ROI_A, max_frames=2)


def test_max_frames(clip, reference):
    path, _ = clip
    frames = VideoSource(path).read(ROI_A, max_frames=7)
    assert frames.values.shape[0] == 7 and frames.time.shape == (7,)
    np.testing.assert_allclose(frames.time, reference[0][:7])


def test_frames_iterator(clip, reference):
    path, _ = clip
    t_ref, key_ref, y_ref = reference
    items = list(VideoSource(path).frames(ROI_A))
    assert len(items) == N
    time, key, image = items[3]
    assert time == pytest.approx(t_ref[3])
    assert key == key_ref[3]
    np.testing.assert_array_equal(image, y_ref[3][ROI_A.slices])


def test_gapped_timestamps(tmp_path):
    slots = np.setdiff1d(np.arange(30), [7, 8, 20])
    path = vg.write_video(tmp_path / "gappy.mp4", vg.luma_frames(slots), slots=slots)
    frames = VideoSource(path).read()
    assert frames.values.shape[0] == slots.size
    np.testing.assert_allclose(frames.time - frames.time[0], slots / vg.FS, atol=1e-4)


def test_roi_outside_the_frame_raises_before_decoding(clip):
    path, _ = clip
    with pytest.raises(ValueError):
        VideoSource(path).frames(ROI(0, 49, 0, 64))
    with pytest.raises(ValueError):
        VideoSource(path).read(ROI(0, 48, 0, 65))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoSource(tmp_path / "nope.mp4")


def test_bad_max_frames_raises(clip):
    path, _ = clip
    with pytest.raises(ValueError):
        VideoSource(path).read(max_frames=0)


def test_other_pixel_formats_fall_back_with_a_warning(clip, monkeypatch):
    path, _ = clip
    monkeypatch.setattr(video_module, "_RAW_Y_FORMATS", frozenset())
    source = VideoSource(path)
    assert source.info.raw_luma is False
    with pytest.warns(UserWarning, match="Y plane"):
        frames = source.read(ROI_A, max_frames=3)
    assert frames.values.shape == (3, *ROI_A.shape) and frames.values.dtype == np.uint8