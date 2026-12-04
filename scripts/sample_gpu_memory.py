"""Sample nvidia-smi GPU memory on an interval and report the peak of a sample file.

CS535 fork, Milestone 5. Run alongside a long GPU job; kill it (signal) when the job ends.

    python scripts/sample_gpu_memory.py --out FILE [--interval SECONDS] [--gpu INDEX]
    python scripts/sample_gpu_memory.py --report FILE

CAVEAT, READ BEFORE QUOTING A NUMBER: an nvidia-smi figure is a LOWER BOUND, not a true
peak. Polling misses short-lived maxima between samples. Milestone 4 measured nvidia-smi
reporting 15,607 MiB while torch's own max_memory_reserved reported 15,686 MiB for the
same run; a figure below torch's reserved counter cannot be a true peak. So never compare
this script's output against a torch-counter figure as though they measured the same
thing (they differ in method, and nvidia-smi also includes the CUDA context).

memory.used is WHOLE-GPU: it includes other processes and the CUDA context. So the figure
is an UNDER-estimate (polling misses short-lived maxima) and an OVER-estimate (it counts
memory this job never allocated) at the same time. Both, at once.

Sample file format: a `# gpu <index> interval <s>` header, then one `<iso8601> <mib>` line
per sample, flushed on every write so a killed sampler still leaves a complete file.
A failed or unparseable poll is recorded as a `# poll-failed <iso8601> <reason>` comment
line and sampling carries on. Report mode prints POLL_FAILURES and SPAN (first and last
sample timestamps) so a truncated or gappy run is visible; compare SPAN with the job's
real duration. Header and poll-failed lines are never counted as samples.
"""

import argparse
import datetime
import subprocess
import sys
import time


def parse_sample(line):
    """Return the MiB value (last whitespace-separated field) of a sample line."""
    return int(line.split()[-1])


def _sample_lines(lines):
    return [ln for ln in (l.strip() for l in lines) if ln and not ln.startswith("#")]


def peak_from_samples(lines):
    """Return the maximum MiB over the sample lines, skipping blank and comment lines.

    Raises ValueError if there are no samples: that means the sampler never ran, and
    silently returning 0 would put a wrong VRAM number in a report.
    """
    samples = _sample_lines(lines)
    if not samples:
        raise ValueError("no samples in file: the sampler never ran")
    return max(parse_sample(s) for s in samples)


def query_memory_used(gpu):
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
         "-i", str(gpu)],
        check=True, capture_output=True, text=True, timeout=30).stdout
    return int(out.strip().splitlines()[0])


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _failure_lines(lines):
    return [l for l in lines if l.strip().startswith("# poll-failed")]


def sample_forever(out_path, interval, gpu):
    failures = 0
    with open(out_path, "w") as f:
        f.write(f"# gpu {gpu} interval {interval}\n")
        f.flush()
        while True:
            stamp = _now()
            try:
                line = f"{stamp} {query_memory_used(gpu)}\n"
            except Exception as e:  # transient nvidia-smi failure: record, carry on
                failures += 1
                reason = " ".join(f"{type(e).__name__}: {e}".split())
                line = f"# poll-failed {stamp} {reason}\n"
                print(f"poll failed ({failures} so far): {reason}", file=sys.stderr)
            f.write(line)
            f.flush()
            time.sleep(interval)


NOTE = ("NOTE: nvidia-smi memory.used is whole-GPU (includes other processes and the CUDA "
        "context), so it can OVER-estimate this job; polling misses short-lived maxima, so it "
        "can also UNDER-estimate. It is a lower bound on the true peak of the whole GPU, "
        "not comparable to a torch counter.")
COVERAGE_WARN_PCT = 50.0
GAP_WARN_FACTOR = 3
UNOBSERVED_FACTOR = 2


def _header_interval(lines):
    for l in lines:
        t = l.split()
        if t[:2] == ["#", "gpu"] and "interval" in t:
            try:
                return float(t[t.index("interval") + 1])
            except (IndexError, ValueError):
                return None
    return None


def _timestamp(line):
    """Timestamp of a sample line or a poll-failed line."""
    t = line.split()
    return datetime.datetime.fromisoformat(t[2] if t[:2] == ["#", "poll-failed"] else t[0])


def report(path, expect_span_seconds=None):
    with open(path) as f:
        lines = f.read().splitlines()
    samples = _sample_lines(lines)
    failures = _failure_lines(lines)
    peak = peak_from_samples(lines)
    # Span covers failed polls too, so it shows when the failures happened.
    stamps = [_timestamp(l.strip()) for l in samples + failures]
    first, last = min(stamps), max(stamps)
    interval = _header_interval(lines)
    stamps.sort()
    gaps = [(b_ - a_).total_seconds() for a_, b_ in zip(stamps, stamps[1:])]
    max_gap = max(gaps) if gaps else 0.0
    span = (last - first).total_seconds()
    print(f"PEAK_NVIDIA_SMI_MIB {peak}  # LOWER BOUND, not a true peak; "
          "whole-GPU, includes other processes")
    print(f"SAMPLES {len(samples)}")
    warnings = []
    if interval and interval > 0:
        expected = int(span / interval) + 1
        coverage = 100.0 * len(samples) / expected
        # Gaps over 2x the interval are unwatched time; ordinary per-poll drift never makes one.
        unobserved = sum(g - interval for g in gaps if g > UNOBSERVED_FACTOR * interval)
        print(f"EXPECTED_SAMPLES {expected}")
        print(f"COVERAGE {coverage:.1f}%  # informational; drifts below 100% on a healthy run")
        print(f"MAX_GAP_SECONDS {max_gap:g}")
        print(f"UNOBSERVED_SECONDS {unobserved:g}")
        if max_gap > GAP_WARN_FACTOR * interval:
            warnings.append(f"MAX_GAP_SECONDS {max_gap:g} exceeds {GAP_WARN_FACTOR}x the "
                            f"{interval:g}s interval; {unobserved:g}s of the run went unobserved")
        if coverage < COVERAGE_WARN_PCT:
            warnings.append(f"COVERAGE {coverage:.1f}% is below {COVERAGE_WARN_PCT:g}%; "
                            f"only {len(samples)} of {expected} expected samples; "
                            "the peak may miss much of the run")
    else:
        print("EXPECTED_SAMPLES unknown")
        print("COVERAGE unknown")
        print(f"MAX_GAP_SECONDS {max_gap:g}")
        print("UNOBSERVED_SECONDS unknown")
        warnings.append("no usable interval in the file header; coverage cannot be checked")
    print(f"POLL_FAILURES {len(failures)}")
    print(f"SPAN {first.isoformat(timespec='seconds')} {last.isoformat(timespec='seconds')}")
    if expect_span_seconds is not None:
        shortfall = max(0.0, expect_span_seconds - span)
        print(f"SPAN_SHORTFALL_SECONDS {shortfall:g}")
        if shortfall > UNOBSERVED_FACTOR * (interval or 0):
            warnings.append(f"SPAN_SHORTFALL_SECONDS {shortfall:g}: observed span {span:g}s is "
                            f"shorter than the expected {expect_span_seconds:g}s; the sampler "
                            "may have stopped early")
    if failures:
        warnings.append(f"POLL_FAILURES {len(failures)}: nvidia-smi poll(s) failed; "
                        "the run was not fully observed")
    for w in warnings:
        print(f"WARNING: {w}")
    print(NOTE)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", help="sample file to write; samples until killed")
    p.add_argument("--interval", type=float, default=10.0, help="seconds (default 10)")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    p.add_argument("--expect-span-seconds", type=float, default=None,
                   help="with --report: the job's real duration, to detect a sampler that stopped early")
    p.add_argument("--report", help="print the peak and sample count of this file")
    args = p.parse_args(argv)
    if args.interval <= 0:
        p.error("--interval must be greater than 0 seconds")
    if args.report:
        report(args.report, args.expect_span_seconds)
    elif args.out:
        sample_forever(args.out, args.interval, args.gpu)
    else:
        p.error("one of --out or --report is required")


if __name__ == "__main__":
    sys.exit(main())
