import logging

from drnb.log import log, log_verbosity


def test_verbose_context_restores_inheritance(monkeypatch):
    monkeypatch.setattr(log, "level", logging.NOTSET)
    with log_verbosity(verbose=True):
        assert log.level == logging.INFO
    assert log.level == logging.NOTSET
