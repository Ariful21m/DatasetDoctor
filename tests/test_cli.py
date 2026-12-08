from datasetdoctor.cli import main


def test_demo_audit_and_fix_commands(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path / "d")]) == 0
    root = tmp_path / "d" / "coins-demo"
    assert (tmp_path / "d" / "report" / "report.html").exists()
    assert main(["audit", str(root), "--out", str(tmp_path / "r"), "--workers", "1"]) == 0
    assert main(["audit", str(root), "--out", str(tmp_path / "r"), "--workers", "1", "--strict"]) == 1
    assert main(["fix", str(root), "--out", str(tmp_path / "clean.csv"), "--workers", "1",
                 "--make-split", "0.7,0.15,0.15"]) == 0
    out = capsys.readouterr().out
    assert "Train/test leakage" in out and "Clean manifest" in out and "were not changed" in out
