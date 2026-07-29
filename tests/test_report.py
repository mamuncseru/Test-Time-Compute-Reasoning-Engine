"""The report must be derived from the numbers, not written alongside them.

These tests exist because a report is the one artifact nobody re-reads
critically: if the prose says "search beats the larger model" while the table
says otherwise, the table is what is true and the prose is what gets quoted. So
the findings are asserted to *flip* when the underlying numbers flip.
"""

import pytest

from ttc.report import LIGHT, findings, render_html, render_markdown


def payload(best_acc=0.55, ref_acc=0.672, coverage=0.908, with_prm=True):
    curves = []
    for strat in ("self_consistency", "best_of_n[logprob]", "weighted_vote[logprob]"):
        for i, n in enumerate((1, 8, 64)):
            acc = 0.30 if n == 1 else (best_acc if strat == "self_consistency" and n == 64 else 0.40 + 0.02 * i)
            curves.append({
                "strategy": strat, "n": n, "accuracy": acc,
                "mean_tokens": 450.0 * n, "mean_compute": 450.0 * n,
                "coverage": coverage if n == 64 else 0.30 + 0.1 * i,
            })
    if with_prm:
        for n in (1, 8, 64):
            curves.append({
                "strategy": "best_of_n[prm]", "n": n,
                "accuracy": 0.30 if n == 1 else 0.50 + 0.05 * (n == 64),
                "mean_tokens": 450.0 * n, "mean_compute": 450.0 * n * 6,
                "coverage": coverage if n == 64 else 0.4,
            })
    return {
        "n_problems": 250,
        "verifier_weight": 15.4,
        "baselines": [
            {"model": "Qwen/Qwen2.5-0.5B-Instruct", "accuracy": 0.424, "mean_tokens": 428.0,
             "per_problem": [1.0] * 106 + [0.0] * 144},
            {"model": "Qwen/Qwen2.5-1.5B-Instruct", "accuracy": ref_acc, "mean_tokens": 397.0,
             "per_problem": [1.0] * 168 + [0.0] * 82},
        ],
        "auc": {"logprob": 0.7749, "prm": 0.9333, "prm_prod": 0.9377},
        "curves": curves,
        "comparisons": [],
    }


class TestFindingsAreDerived:
    def test_reports_failure_to_beat_the_larger_model(self):
        text = " ".join(findings(payload(best_acc=0.55, ref_acc=0.672)))
        assert "No strategy reached" in text
        assert "spending parameters beats spending inference compute" in text

    def test_reports_success_when_it_does_beat_it(self):
        """Same code path, opposite data — the claim must flip."""
        text = " ".join(findings(payload(best_acc=0.72, ref_acc=0.672)))
        assert "does beat a 3x larger model" in text
        assert "No strategy reached" not in text

    def test_quantifies_the_selection_gap(self):
        text = " ".join(findings(payload(best_acc=0.55, coverage=0.908)))
        assert "selection gap" in text
        assert "0.358" in text  # 0.908 - 0.550

    def test_notes_when_voting_beats_reranking(self):
        text = " ".join(findings(payload(best_acc=0.60, with_prm=False)))
        assert "voting beats verifier reranking" in text.lower()

    def test_reports_verifier_auc(self):
        text = " ".join(findings(payload()))
        assert "AUC" in text and "0.938" in text

    def test_survives_empty_payload(self):
        assert findings({"curves": [], "baselines": []})


class TestRendering:
    def test_markdown_has_the_key_sections(self):
        md = render_markdown(payload())
        for section in ("# Test-time compute", "## Baselines", "## Findings",
                        "## Accuracy vs. tokens", "## Verifier quality"):
            assert section in md

    def test_markdown_reports_both_currencies(self):
        md = render_markdown(payload())
        assert "Compute-eq" in md and "policy-token-equivalents" in md

    def test_html_is_self_contained(self):
        """A strict CSP blocks any external fetch; nothing may reference one."""
        h = render_html(payload())
        for bad in ("http://", "https://", "<script", "cdn.", "@import"):
            assert bad not in h, f"external or scripted reference: {bad}"

    def test_html_ships_a_table_view(self):
        """Required: three light-mode slots fail the 3:1 contrast check."""
        h = render_html(payload())
        assert "<table>" in h and "All measurements" in h

    def test_html_direct_labels_every_series(self):
        h = render_html(payload())
        assert h.count("series-label") >= 4

    def test_html_supports_both_themes(self):
        h = render_html(payload())
        assert "prefers-color-scheme: dark" in h
        assert '[data-theme="dark"]' in h

    def test_uses_the_validated_palette_in_order(self):
        h = render_html(payload())
        for i, hexv in enumerate(LIGHT):
            assert f"--s{i}: {hexv}" in h

    def test_chart_marks_the_ceiling_and_references(self):
        h = render_html(payload())
        assert "coverage ceiling" in h
        assert "greedy" in h

    def test_escapes_content(self):
        p = payload()
        p["baselines"][0]["model"] = "evil/<script>alert(1)</script>"
        assert "<script>alert" not in render_html(p)


def test_write_report(tmp_path):
    from ttc.report import write_report

    paths = write_report(payload(), tmp_path)
    assert all(v.exists() and v.stat().st_size > 500 for v in paths.values())


class TestBeamAndAdaptiveSections:
    def _with_beam(self):
        p = payload()
        p["beam"] = {
            "strategy": "beam[w4xe4]", "accuracy": 0.38,
            "mean_tokens": 38000.0, "mean_tokens_naive": 67000.0,
            "mean_gen_tokens": 4100.0, "mean_verifier_tokens": 33700.0,
            "unfinished": 0.05,
        }
        return p

    def test_beam_appears_in_findings_and_table(self):
        p = self._with_beam()
        assert "Beam search" in " ".join(findings(p))
        assert "beam[w4xe4]" in render_markdown(p)

    def test_beam_reports_both_currencies(self):
        """The 8x gap between cached and uncached must not be hidden."""
        md = render_markdown(self._with_beam())
        assert "38000" in md and "67000" in md

    def test_adaptive_chart_absent_without_data(self):
        from ttc.report import _adaptive_chart
        assert _adaptive_chart(payload()) == ""

    def test_adaptive_chart_renders_with_data(self):
        from ttc.report import _adaptive_chart
        p = payload()
        p["adaptive"] = {"sequential": [
            {"threshold": 0.6, "accuracy": 0.42, "mean_tokens": 2600.0, "mean_n": 6.0},
            {"threshold": 0.9, "accuracy": 0.51, "mean_tokens": 9000.0, "mean_n": 20.0},
        ]}
        svg = _adaptive_chart(p)
        assert "<svg" in svg and "Adaptive stopping" in svg and "Fixed budget" in svg
