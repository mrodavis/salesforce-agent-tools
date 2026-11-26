from sfagent import cli, evals


def test_eval_suite_passes():
    assert evals.main([]) == 0


def test_cli_ask_then_approve(tmp_path, monkeypatch, capsys):
    # One process holds one in-process mock org, so ask and decide share it here.
    from sfagent import service

    sf, org = service.mock_client(sleep=lambda s: None)
    monkeypatch.setattr(cli, "default_deps", lambda: service.Deps(llm=service.ScriptedLLM(), sf=sf))
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    assert cli.main(["ask", "Escalate the oldest high priority open case for Pier Nine Marine", "--id", "c1", "--today", "2026-11-26"]) == 0
    assert "status: awaiting_approval" in capsys.readouterr().out
    assert cli.main(["decide", "c1", "approve", "--reviewer", "lead"]) == 0
    out = capsys.readouterr().out
    assert "status: applied" in out and "applied: update_case" in out
