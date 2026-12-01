import pytest
from scripts.sample_gpu_memory import parse_sample, peak_from_samples, main


def test_parse_sample_reads_the_mib_field():
    assert parse_sample("2026-12-01T10:00:00 21504") == 21504


def test_peak_from_samples_returns_the_maximum():
    assert peak_from_samples(["t 100", "t 21504", "t 300"]) == 21504


def test_peak_from_samples_ignores_blank_and_comment_lines():
    assert peak_from_samples(["# gpu 0", "", "t 7"]) == 7


def test_peak_from_samples_raises_on_an_empty_file():
    """A zero-sample file means the sampler never ran; silently reporting 0 would
    put a wrong VRAM figure in the README."""
    with pytest.raises(ValueError):
        peak_from_samples([])


def test_peak_from_samples_raises_on_a_header_only_file():
    with pytest.raises(ValueError):
        peak_from_samples(["# gpu 0 interval 10", ""])


def test_report_mode_prints_the_peak_and_the_sample_count(tmp_path, capsys):
    f = tmp_path / "samples.txt"
    f.write_text("# gpu 0 interval 10\n"
                 "2026-12-01T10:00:00 100\n"
                 "2026-12-01T10:00:10 21504\n"
                 "2026-12-01T10:00:20 300\n")
    main(["--report", str(f)])
    out = capsys.readouterr().out
    assert "PEAK_NVIDIA_SMI_MIB 21504" in out
    assert "SAMPLES 3" in out


def test_peak_from_samples_raises_on_a_failures_only_file():
    with pytest.raises(ValueError):
        peak_from_samples(["# gpu 0 interval 10",
                           "# poll-failed 2026-12-01T10:00:00 CalledProcessError: x"])


def test_peak_from_samples_mixed_file_counts_only_real_samples(tmp_path, capsys):
    f = tmp_path / "mixed.txt"
    f.write_text("# gpu 0 interval 10\n"
                 "2026-12-01T10:00:00 100\n"
                 "# poll-failed 2026-12-01T10:00:10 CalledProcessError: boom\n"
                 "2026-12-01T10:00:20 500\n"
                 "# poll-failed 2026-12-01T10:00:30 ValueError: bad\n")
    assert peak_from_samples(f.read_text().splitlines()) == 500
    main(["--report", str(f)])
    out = capsys.readouterr().out
    assert "SAMPLES 2" in out


def test_report_mode_prints_failures_and_span(tmp_path, capsys):
    f = tmp_path / "mixed.txt"
    f.write_text("# gpu 0 interval 10\n"
                 "2026-12-01T10:00:00 100\n"
                 "# poll-failed 2026-12-01T10:00:10 CalledProcessError: boom\n"
                 "2026-12-01T10:00:20 500\n")
    main(["--report", str(f)])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("PEAK_NVIDIA_SMI_MIB 500  # LOWER BOUND")
    assert "SAMPLES 2" in out
    assert "POLL_FAILURES 1" in out
    assert "SPAN 2026-12-01T10:00:00 2026-12-01T10:00:20" in out


def test_sampler_survives_a_failed_poll(tmp_path, monkeypatch):
    import scripts.sample_gpu_memory as m
    calls = {"n": 0}

    def fake(gpu):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("nvidia-smi hiccup")
        if calls["n"] == 3:
            raise KeyboardInterrupt  # stop the infinite loop
        return 42
    monkeypatch.setattr(m, "query_memory_used", fake)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    out = tmp_path / "o.txt"
    with pytest.raises(KeyboardInterrupt):
        m.sample_forever(str(out), 1, 0)
    lines = out.read_text().splitlines()
    assert lines[1].startswith("# poll-failed ") and "hiccup" in lines[1]
    assert lines[2].endswith(" 42")


def _report(tmp_path, capsys, text):
    f = tmp_path / "r.txt"
    f.write_text(text)
    main(["--report", str(f)])
    return capsys.readouterr().out


def test_report_clean_file_has_full_coverage_and_no_warning(tmp_path, capsys):
    out = _report(tmp_path, capsys, "# gpu 0 interval 10\n"
                  "2026-12-01T10:00:00 1\n2026-12-01T10:00:10 2\n2026-12-01T10:00:20 3\n")
    assert "EXPECTED_SAMPLES 3" in out
    assert "COVERAGE 100.0%" in out
    assert "POLL_FAILURES 0" in out
    assert "WARNING:" not in out
    assert "NOTE:" in out


def test_report_one_sample_two_failures_warns_loudly_but_exits_normally(tmp_path, capsys):
    out = _report(tmp_path, capsys, "# gpu 0 interval 10\n"
                  "2026-12-01T10:00:00 100\n"
                  "# poll-failed 2026-12-01T10:00:10 X: a\n"
                  "# poll-failed 2026-12-01T10:00:20 X: b\n")
    assert "SAMPLES 1" in out
    assert "EXPECTED_SAMPLES 3" in out
    assert "COVERAGE 33.3%" in out
    assert "SPAN 2026-12-01T10:00:00 2026-12-01T10:00:20" in out  # failures extend the span
    assert out.count("WARNING:") == 2


def test_report_low_coverage_without_failures_warns(tmp_path, capsys):
    out = _report(tmp_path, capsys, "# gpu 0 interval 10\n"
                  "2026-12-01T10:00:00 1\n2026-12-01T10:01:40 2\n")
    assert "POLL_FAILURES 0" in out
    assert "WARNING: MAX_GAP_SECONDS 100" in out


def test_report_note_states_both_directions_of_error(tmp_path, capsys):
    out = _report(tmp_path, capsys, "# gpu 0 interval 10\n2026-12-01T10:00:00 1\n")
    note = [l for l in out.splitlines() if l.startswith("NOTE:")][0]
    assert "whole-GPU" in note and "OVER-estimate" in note and "UNDER-estimate" in note


def test_sampler_flushes_every_sample_before_the_file_is_closed(tmp_path, monkeypatch):
    """Read the file through a separate handle while the sampler still holds it open.
    With flush() removed the data would sit in the buffer and this would see nothing."""
    import scripts.sample_gpu_memory as m
    out = tmp_path / "o.txt"
    seen = []

    def fake_sleep(_):
        seen.append(out.read_text())
        if len(seen) == 2:
            raise KeyboardInterrupt
    monkeypatch.setattr(m, "query_memory_used", lambda gpu: 42)
    monkeypatch.setattr(m.time, "sleep", fake_sleep)
    with pytest.raises(KeyboardInterrupt):
        m.sample_forever(str(out), 1, 0)
    assert seen[0].startswith("# gpu 0 interval 1") and seen[0].count(" 42\n") == 1
    assert seen[1].count(" 42\n") == 2


@pytest.mark.parametrize("bad", ["0", "-5"])
def test_nonpositive_interval_is_rejected(tmp_path, bad, capsys):
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "o.txt"), "--interval", bad])
    assert "--interval must be greater than 0" in capsys.readouterr().err


def test_report_drifting_but_healthy_file_does_not_warn(tmp_path, capsys):
    # period 11 s against a nominal 10 s: coverage ~91% but no gap near 2x.
    stamps = [f"2026-12-01T10:{(i * 11) // 60:02d}:{(i * 11) % 60:02d} 5" for i in range(30)]
    out = _report(tmp_path, capsys, "# gpu 0 interval 10\n" + "\n".join(stamps) + "\n")
    assert "WARNING:" not in out
    assert "MAX_GAP_SECONDS 11" in out
    assert "UNOBSERVED_SECONDS 0" in out


def test_report_one_big_gap_warns_and_reports_unobserved_seconds(tmp_path, capsys):
    out = _report(tmp_path, capsys, "# gpu 0 interval 10\n"
                  "2026-12-01T10:00:00 1\n2026-12-01T10:00:10 2\n"
                  "2026-12-01T10:10:10 3\n2026-12-01T10:10:20 4\n")
    assert "MAX_GAP_SECONDS 600" in out
    assert "UNOBSERVED_SECONDS 590" in out
    assert "WARNING: MAX_GAP_SECONDS 600" in out


def test_expect_span_seconds_warns_on_a_short_span(tmp_path, capsys):
    f = tmp_path / "s.txt"
    f.write_text("# gpu 0 interval 10\n2026-12-01T10:00:00 1\n2026-12-01T10:00:10 2\n"
                 "2026-12-01T10:00:20 3\n")
    main(["--report", str(f), "--expect-span-seconds", "7000"])
    out = capsys.readouterr().out
    assert "SPAN_SHORTFALL_SECONDS 6980" in out
    assert "WARNING: SPAN_SHORTFALL_SECONDS" in out


def test_expect_span_seconds_quiet_on_a_matching_span(tmp_path, capsys):
    f = tmp_path / "s.txt"
    f.write_text("# gpu 0 interval 10\n2026-12-01T10:00:00 1\n2026-12-01T10:00:10 2\n"
                 "2026-12-01T10:00:20 3\n")
    main(["--report", str(f), "--expect-span-seconds", "25"])
    out = capsys.readouterr().out
    assert "SPAN_SHORTFALL_SECONDS 5" in out
    assert "WARNING:" not in out
