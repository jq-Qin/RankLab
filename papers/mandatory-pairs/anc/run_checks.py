"""Reproduce the finite tests in Appendix A and compare with the reference records."""
import json
from pathlib import Path

import check_displacement
import check_examples
import check_geometry
import check_revision
import check_zero
import line_audit
import targeted


def run():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled (no -O option).")
    expected = json.loads(Path(__file__).with_name("expected.json").read_text("utf8"))

    def check(key, result):
        # JSON arrays represent both lists and tuples in the test outputs.
        actual = json.loads(json.dumps(result))
        if expected.pop(key) != actual:
            raise AssertionError(f"Reference mismatch for {key}: {actual!r}")
        summary = actual.get("counts", actual)
        if key == "quantiles":
            summary = {
                "zero_instances": actual["zero"]["instances"],
                "transitions": actual["sorted_cuts"]["transitions"],
                "median_worlds": sum(m["worlds"] for m in actual["median"]),
                "affine_tests": sum(m["assignments"] for m in actual["affine"]),
            }
        print(f"PASS {key} {summary}", flush=True)

    check("line", line_audit.main(False))
    check("comparisons", dict(comparison=targeted.cmpcheck(),
                              collapse=targeted.collapse(), linear=targeted.large()))
    check("geometry", check_geometry.main(False))
    check("displacement", check_displacement.main(False))
    check("examples", dict(examples=check_examples.check_examples(),
                           padding=check_examples.check_sizes()))
    check("zero", check_zero.run())
    check("quantiles", check_revision.run())
    assert not expected
    print("All seven groups match the reference records.")


if __name__ == "__main__":
    run()
