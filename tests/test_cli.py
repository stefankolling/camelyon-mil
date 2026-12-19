import pytest

from camelyon_mil import cli


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    assert "extract" in capsys.readouterr().out


def test_extract_requires_a_set():
    with pytest.raises(SystemExit) as e:
        cli.main(["extract"])
    assert e.value.code == 2


def test_parser_accepts_the_pilot_flag():
    args = cli.build_parser().parse_args(["extract", "--set", "c16", "--pilot", "--workers", "3"])
    assert args.set == "c16" and args.pilot and args.workers == 3


@pytest.mark.parametrize("argv", [["extract", "--set", "c16", "--only"], ["qc-tissue", "--only"]])
def test_an_empty_only_is_refused(argv):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(argv)
    assert e.value.code == 2
