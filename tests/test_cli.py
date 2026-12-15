import pytest
import sys
import fire
from neuralcodec.cli import main


def test_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["neuralcodec", "--help"])
    with pytest.raises(fire.core.FireExit) as e:
        main()
    assert e.value.code == 0
